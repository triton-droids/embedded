"""Check that Booster's k1_walk.pt walks inside the mjlab K1 environment.

This is the test of the whole environment: if any observation value, joint
order, gain, scale or the filter were wrong, Booster's policy would stumble or
fall. It runs the policy (deterministic, no noise) through a fixed command
schedule in a few parallel copies of the environment and prints, per segment,
the commanded and measured velocity and whether any copy fell.

    PYTHONPATH=booster mjlab/.venv/bin/python -m k1_mjlab.scripts.check_walk
"""

from __future__ import annotations

import argparse
import sys

import torch

import k1_mjlab  # noqa: F401  (registers the tasks)
from k1_contract import CHECKPOINT
from k1_mjlab.env_cfg import make_k1_walk_env_cfg
from mjlab.envs import ManagerBasedRlEnv

# (seconds, (vx, vy, wz), label), as booster/k1_walk.py.
SCHEDULE = [
    (2.0, (0.0, 0.0, 0.0), "stand"),
    (5.0, (0.5, 0.0, 0.0), "vx 0.5"),
    (5.0, (1.0, 0.0, 0.0), "vx 1.0"),
    (4.0, (0.0, 0.3, 0.0), "vy 0.3"),
    (4.0, (0.3, 0.0, 1.0), "turn 1.0"),
    (2.0, (0.0, 0.0, 0.0), "stand"),
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    cfg = make_k1_walk_env_cfg()
    cfg.scene.num_envs = args.num_envs
    cfg.episode_length_s = 1e6  # no time-outs during the check
    cfg.commands["twist"].resampling_time_range = (1e9, 1e9)  # we set it
    cfg.commands["twist"].rel_standing_envs = 0.0
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    actor = torch.jit.load(str(CHECKPOINT), map_location=args.device).actor
    twist = env.command_manager.get_term("twist")
    robot = env.scene["robot"]

    obs, _ = env.reset()
    print(f"actor observation {tuple(obs['actor'].shape)}, "
          f"critic observation {tuple(obs['critic'].shape)}")
    fell = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    ok = True
    for seconds, cmd, label in SCHEDULE:
        steps = round(seconds / env.step_dt)
        lin, yaw = [], []
        for i in range(steps):
            twist.vel_command_b[:] = torch.tensor(cmd, device=env.device)
            with torch.no_grad():
                action = actor(obs["actor"])
            obs, _, terminated, _, _ = env.step(action)
            fell |= terminated
            if i >= steps // 4:  # skip the speed-up at the segment start
                lin.append(robot.data.root_link_lin_vel_b[:, :2].clone())
                yaw.append(robot.data.root_link_ang_vel_b[:, 2].clone())
        vx, vy = torch.stack(lin).mean(dim=(0, 1)).tolist()
        wz = torch.stack(yaw).mean().item()
        print(f"{label:9s} cmd={cmd}  measured vx={vx:+.2f} vy={vy:+.2f} "
              f"wz={wz:+.2f}  fell so far: {int(fell.sum())}/{env.num_envs}")
    if fell.any():
        print("FAIL: the policy fell; the environment does not match Booster's.")
        ok = False
    else:
        print("OK: no falls.")
    env.close()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
