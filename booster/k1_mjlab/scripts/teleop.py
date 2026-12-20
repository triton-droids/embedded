"""Drive a trained gated K1 policy by hand: walk at typed speeds, kick on demand.

A MuJoCo window shows one robot (and the ball); commands are typed in the
terminal while it runs:

  vx [vy [wz]]   walk: forward m/s, left m/s, turn rad/s
                 (vx in [-0.3, 1.0], vy in [-0.3, 0.3], wz in [-1.0, 1.0])
  s              stop (same as 0)
  k / kick       stop, stand for --settle seconds, then kick: the ball is
                 put where the clip's kick will meet it, and the clip plays
                 from its first frame; at its end the robot walks again
                 (standing, until you type a speed)
  q              quit

The kick part of the policy only ever started from standing still, so a kick
always begins with the robot stopped. Falls reset the robot.

On macOS MuJoCo's window needs mjpython, and mjpython needs to be told
where uv's Python library is (DYLD_LIBRARY_PATH):

    DYLD_LIBRARY_PATH=$(mjlab/.venv/bin/python -c \
        "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))") \
    PYTHONPATH=booster mjlab/.venv/bin/mjpython -m k1_mjlab.scripts.teleop \
        --checkpoint booster/policies/k1_kick.pt

Without --checkpoint it runs Booster's walking policy alone ('k' then plays
the clip with a kick part of 0: the robot stands through it).
"""

from __future__ import annotations

import argparse
import os
import queue
import threading

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper

from k1_mjlab.critic_only import load_booster_actor
from k1_mjlab.env_cfg import VX_RANGE, VY_RANGE, WZ_RANGE, make_k1_kick_env_cfg
from k1_mjlab.gated import GatedMLPModel
from k1_mjlab.kick import policy_clip
from k1_mjlab.rl_cfg import ACTION_STD, HIDDEN, KICK_OBS_GROUPS

RANGES = (VX_RANGE, VY_RANGE, WZ_RANGE)
HELP = "commands: 'vx [vy [wz]]' walk | 's' stop | 'k' kick | 'q' quit"


def make_env(device: str, clip_file: str | None = None) -> RslRlVecEnvWrapper:
    cfg = make_k1_kick_env_cfg(play=True, kick_probability=0.0, handoff_window_s=None, clip_file=clip_file)
    cfg.scene.num_envs = 1
    task = cfg.commands["task"]
    task.start_frames = (0, 0)  # a kick plays the whole clip
    task.aim_range = 0.0
    task.ball_offset_noise = 0.0
    # The velocity command is ours: never resampled, 0 at every reset.
    twist = cfg.commands["twist"]
    twist.resampling_time_range = (1.0e9, 1.0e9)
    twist.rel_standing_envs = 0.0
    twist.rel_forward_envs = 0.0
    twist.rel_world_envs = 0.0
    twist.init_velocity_prob = 0.0
    twist.ranges.lin_vel_x = twist.ranges.lin_vel_y = twist.ranges.ang_vel_z = (0.0, 0.0)
    return RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=device))


class Teleop:
    """The viewer's policy: applies typed commands, then runs the actor."""

    def __init__(self, env: RslRlVecEnvWrapper, actor: torch.nn.Module, settle_s: float):
        self.base = env.unwrapped
        self.actor = actor
        self.task = self.base.command_manager.get_term("task")
        self.twist = self.base.command_manager.get_term("twist")
        self.settle_steps = round(settle_s / self.base.step_dt)
        self.cmd = torch.zeros(3, device=self.base.device)
        self.countdown = -1  # steps until a requested kick starts
        self.was_kicking = False
        self.lines: queue.Queue[str] = queue.Queue()

    def read_terminal(self) -> None:
        print(HELP, flush=True)
        while True:
            try:
                self.lines.put(input("> "))
            except EOFError:
                self.lines.put("q")
                return

    def handle(self, line: str) -> None:
        words = line.strip().lower().split()
        if not words:
            return
        if words[0] in ("q", "quit", "exit"):
            print("bye", flush=True)
            os._exit(0)
        kicking = bool(self.task.is_kick[0]) or self.countdown >= 0
        if words[0] in ("k", "kick"):
            if kicking:
                print("already kicking", flush=True)
                return
            self.cmd.zero_()
            self.countdown = self.settle_steps
            print(f"stopping; kick in {self.settle_steps * self.base.step_dt:.1f} s", flush=True)
            return
        if words[0] in ("s", "stop"):
            words = ["0"]
        try:
            values = [float(w) for w in words[:3]]
        except ValueError:
            print(HELP, flush=True)
            return
        values += [0.0] * (3 - len(values))
        clamped = [min(max(v, lo), hi) for v, (lo, hi) in zip(values, RANGES)]
        if kicking:
            print("kicking; type the speed again after the kick", flush=True)
            return
        self.cmd = torch.tensor(clamped, device=self.base.device)
        print(f"walk vx {clamped[0]:+.2f} vy {clamped[1]:+.2f} wz {clamped[2]:+.2f}", flush=True)

    def start_kick(self) -> None:
        self.task.cfg.kick_probability = 1.0
        self.task._resample_command(torch.zeros(1, dtype=torch.long, device=self.base.device))
        self.task.cfg.kick_probability = 0.0
        print("kick!", flush=True)

    def __call__(self, obs) -> torch.Tensor:
        while not self.lines.empty():
            self.handle(self.lines.get())
        if self.countdown == 0:
            self.start_kick()
        if self.countdown >= 0:
            self.countdown -= 1
        kicking = bool(self.task.is_kick[0])
        if self.was_kicking and not kicking:
            print("kick done, walking (standing). type a speed", flush=True)
        self.was_kicking = kicking
        if not kicking:
            self.twist.vel_command_b[0] = self.cmd
        return self.actor(obs)

    def reset(self, dones=None) -> None:
        if dones is not None and bool(dones[0]):
            self.cmd.zero_()
            self.countdown = -1
            print("fell, reset; standing", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint", help="a Booster-K1-Kick checkpoint; default: Booster's walk only")
    parser.add_argument("--settle", type=float, default=1.0, help="seconds to stand before a kick")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--headless-steps", type=int, default=0, help="no window; run N steps (a test)")
    args = parser.parse_args()

    env = make_env(args.device, str(policy_clip(args.checkpoint)) if args.checkpoint else None)
    obs = env.get_observations()
    dist = {"class_name": "GaussianDistribution", "init_std": ACTION_STD, "std_type": "scalar"}
    actor = GatedMLPModel(obs, KICK_OBS_GROUPS, "actor", 20, hidden_dims=HIDDEN, activation="elu",
                          obs_normalization=False, distribution_cfg=dist).to(args.device)
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
        actor.load_state_dict(state["actor_state_dict"])
    else:
        load_booster_actor(actor)
    actor.eval()
    teleop = Teleop(env, actor, args.settle)

    if args.headless_steps:
        with torch.no_grad():
            for _ in range(args.headless_steps):
                obs, _, dones, _ = env.step(teleop(obs))
                teleop.reset(dones)
        return teleop

    from mjlab.viewer import NativeMujocoViewer

    threading.Thread(target=teleop.read_terminal, daemon=True).start()
    NativeMujocoViewer(env, teleop).run()
    env.close()
    os._exit(0)


if __name__ == "__main__":
    main()
