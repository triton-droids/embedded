"""How well does a trained gated kick policy kick? One kick per env, measured.

Every env does one kick episode: the clip plays from its first frame on the
standing robot, hands off to walk mode, and the robot then walks (the
walk env's velocity commands) for --walk-seconds more. The actor acts deterministically (its mean
action). Reported over all envs:

  completed      the clip played to its end without a fall or a tracking
                 failure (kick terminations)
  walk after     of those, still up --walk-seconds after the handoff
  touched        the robot touched the ball during the kick
  ball speed     the ball's peak horizontal speed (m/s)
  ball travel    how far the ball ended up from where it was placed (m), and
                 the angle of that displacement from the clip's kick
                 direction (deg)
  root / joint   mean tracking errors over the kick: root position (m),
                 joint angle (rad, all 22 joints)
  strike foot    distance between the striking foot and the reference's at
                 the strike frame (m)

--baseline runs the same with the kick part of the actor at 0, i.e. Booster's
walking policy standing still through the clip: what training improved on.

    PYTHONPATH=booster mjlab/.venv/bin/python -m k1_mjlab.scripts.check_kick \
        --checkpoint runs/antioch/k1_kick/kick_v1/model_5000.pt
"""

from __future__ import annotations

import argparse

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper

from k1_mjlab.critic_only import load_booster_actor
from k1_mjlab.env_cfg import make_k1_kick_env_cfg
from k1_mjlab.gated import GatedMLPModel
from k1_mjlab.kick_clip import STRIKE_FOOT_BODY
from k1_mjlab.rl_cfg import ACTION_STD, HIDDEN, KICK_OBS_GROUPS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint")
    parser.add_argument("--baseline", action="store_true", help="kick part at 0 (Booster standing)")
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--walk-seconds", type=float, default=3.0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if not args.baseline and not args.checkpoint:
        parser.error("--checkpoint or --baseline")

    cfg = make_k1_kick_env_cfg(kick_probability=1.0, handoff_window_s=args.walk_seconds)
    cfg.scene.num_envs = args.num_envs
    cfg.commands["task"].start_frames = (0, 0)
    # One episode per env: no time limit before the handoff window ends.
    cfg.episode_length_s = 1e6
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=args.device))
    obs = env.get_observations()

    dist = {"class_name": "GaussianDistribution", "init_std": ACTION_STD, "std_type": "scalar"}
    actor = GatedMLPModel(obs, KICK_OBS_GROUPS, "actor", 20, hidden_dims=HIDDEN, activation="elu",
                          obs_normalization=False, distribution_cfg=dist).to(args.device)
    if args.baseline:
        load_booster_actor(actor)
    else:
        state = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
        actor.load_state_dict(state["actor_state_dict"])
    actor.eval()

    base = env.unwrapped
    task = base.command_manager.get_term("task")
    robot = base.scene["robot"]
    ball = base.scene["ball"]
    clip = task.clip
    foot_body = robot.body_names.index(STRIKE_FOOT_BODY[clip.foot])
    foot_ref = clip.tracked_bodies.index(STRIKE_FOOT_BODY[clip.foot])
    n, dev = args.num_envs, args.device

    alive = torch.ones(n, dtype=torch.bool, device=dev)  # this env's one episode is running
    kick_failed = torch.zeros(n, dtype=torch.bool, device=dev)
    walk_failed = torch.zeros(n, dtype=torch.bool, device=dev)
    finished = torch.zeros(n, dtype=torch.bool, device=dev)
    touched = torch.zeros(n, dtype=torch.bool, device=dev)
    peak_speed = torch.zeros(n, device=dev)
    root_err = torch.zeros(n, device=dev)
    joint_err = torch.zeros(n, device=dev)
    kick_steps = torch.zeros(n, device=dev)
    strike_err = torch.full((n,), float("nan"), device=dev)
    ball_start = ball.data.root_link_pos_w.clone()
    ball_end = ball_start.clone()
    kick_dir = task.clip.bearing_w + torch.atan2(
        2 * (task.align_quat[:, 0] * task.align_quat[:, 3]), 1 - 2 * task.align_quat[:, 3] ** 2
    )

    steps = clip.num_frames + round(args.walk_seconds / base.step_dt) + 5
    with torch.no_grad():
        for _ in range(steps):
            kicking = task.is_kick.clone()
            # Tracking errors on the state the observation shows.
            on = alive & kicking
            root_err += on * (task.ref_body_pos_w()[:, 0] - robot.data.root_link_pos_w).norm(dim=-1)
            joint_err += on * (task.ref_joint_pos() - robot.data.joint_pos).abs().mean(-1)
            kick_steps += on
            at_strike = on & (task.clip_t == clip.strike_frame)
            foot = robot.data.body_link_pos_w[:, foot_body]
            strike_err = torch.where(at_strike, (task.ref_body_pos_w()[:, foot_ref] - foot).norm(dim=-1), strike_err)

            obs, _, dones, extras = env.step(actor(obs))
            touched |= alive & task.ball_touched
            speed = ball.data.root_link_lin_vel_w[:, :2].norm(dim=-1)
            peak_speed = torch.where(alive, torch.maximum(peak_speed, speed), peak_speed)
            done = dones.bool() & alive
            # A done env was reset in this step: its ball is already re-placed.
            ball_end = torch.where((alive & ~done)[:, None], ball.data.root_link_pos_w, ball_end)
            timeout = extras["time_outs"].bool()
            kick_failed |= done & ~timeout & kicking
            walk_failed |= done & ~timeout & ~kicking
            finished |= done & timeout
            alive &= ~done
    env.close()

    completed = ~kick_failed
    travel = (ball_end - ball_start)[:, :2]
    dist_m = travel.norm(dim=-1)
    angle = torch.rad2deg(torch.atan2(travel[:, 1], travel[:, 0]) - kick_dir)
    angle = (angle + 180) % 360 - 180
    moved = dist_m > 0.05
    mean_kick = kick_steps.clamp(min=1)

    def pct(x):
        return f"{100 * x.float().mean():5.1f}%"

    print(f"{'baseline (Booster standing)' if args.baseline else args.checkpoint}, {n} envs")
    print(f"completed      {pct(completed)}")
    print(f"walk after     {pct(finished[completed]) if completed.any() else 'n/a'} "
          f"(up {args.walk_seconds:.0f} s after the handoff)")
    print(f"touched        {pct(touched)}")
    print(f"ball speed     {peak_speed.mean():.2f} m/s mean, {peak_speed.max():.2f} max")
    print(f"ball travel    {dist_m.mean():.2f} m mean; moved >5 cm in {pct(moved)}"
          + (f", direction {angle[moved].mean():+.1f} +- {angle[moved].std():.1f} deg from the kick's"
             if moved.sum() > 1 else ""))
    print(f"root error     {(root_err / mean_kick).mean():.3f} m")
    print(f"joint error    {(joint_err / mean_kick).mean():.3f} rad")
    ok = ~torch.isnan(strike_err)
    print(f"strike foot    {strike_err[ok].mean():.3f} m from the reference at frame {clip.strike_frame}"
          if ok.any() else "strike foot    n/a")


if __name__ == "__main__":
    main()
