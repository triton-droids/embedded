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
  aim            (kicks that touched the ball) each kick's aim is drawn in
                 +-15 deg and its target put 5 m out (paper Eq. 3). Shot
                 error: the closest the ball came to the target, from its
                 path so far and, if still rolling at the end, the path
                 predicted ahead (kick_rewards.predicted_miss). Success
                 within 0.5 m / 1.0 m (the paper's suc@0.5 / suc@1.0, i.e.
                 +-5.7 / +-11.3 deg at 5 m). Aim error: the ball's direction
                 minus the aimed one. Aim slope: least squares of the ball's
                 direction (from the clip's) on the aim; 1 = follows the aim
                 exactly, 0 = ignores it. A ball needs about --walk-seconds
                 4 or more to get near a 5 m target.

--baseline runs the same with the kick part of the actor at 0, i.e. Booster's
walking policy standing still through the clip: what training improved on.

--walk-vx V: walk, stop, kick instead of a kick from standing. Every env
walks --walk-s seconds at V m/s forward (and --walk-wz rad/s of turn), stops
(command 0) for --stop-s seconds, then kicks where it stands. Also reported:
  fell before    fell while walking or stopping, before the kick began
  speed at kick  the robot's horizontal speed when the kick began (m/s)

    PYTHONPATH=booster mjlab/.venv/bin/python -m k1_mjlab.scripts.check_kick \
        --checkpoint runs/antioch/k1_kick/kick_v1/model_5000.pt
"""

from __future__ import annotations

import argparse

import torch
from k1_contract import KICK_POLICY
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper

from k1_mjlab.critic_only import load_booster_actor
from k1_mjlab.env_cfg import make_k1_kick_env_cfg
from k1_mjlab.gated import GatedMLPModel
from k1_mjlab.kick import policy_clip
from k1_mjlab.kick_clip import STRIKE_FOOT_BODY
from k1_mjlab.kick_rewards import predicted_miss
from k1_mjlab.rl_cfg import ACTION_STD, HIDDEN, KICK_OBS_GROUPS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint", default=str(KICK_POLICY),
                        help="a gated kick policy (default policies/k1_kick.pt); its clip is read from it")
    parser.add_argument("--baseline", action="store_true", help="kick part at 0 (Booster standing)")
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--walk-seconds", type=float, default=3.0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--no-ball", action="store_true",
                        help="no ball to touch (the kick observations see a virtual one); ball rows n/a")
    parser.add_argument("--walk-vx", type=float, help="walk, stop, kick: forward speed (m/s)")
    parser.add_argument("--walk-wz", type=float, default=0.0, help="turn rate while walking (rad/s)")
    parser.add_argument("--walk-s", type=float, default=2.0, help="seconds of walking before the stop")
    parser.add_argument("--stop-s", type=float, default=0.0, help="seconds of stop before the kick")
    args = parser.parse_args()

    walk_kick = args.walk_vx is not None
    cfg = make_k1_kick_env_cfg(
        kick_probability=1.0,
        handoff_window_s=args.walk_seconds,
        walk_before_kick_s=(args.walk_s, args.walk_s) if walk_kick else None,
        stop_before_kick_s=(args.stop_s, args.stop_s),
        physical_ball=not args.no_ball,
        clip_file=None if args.baseline else str(policy_clip(args.checkpoint)),
    )
    cfg.scene.num_envs = args.num_envs
    cfg.commands["task"].start_frames = (0, 0)
    if walk_kick:  # one fixed command for every env, never re-drawn
        twist = cfg.commands["twist"]
        twist.ranges.lin_vel_x = (args.walk_vx, args.walk_vx)
        twist.ranges.lin_vel_y = (0.0, 0.0)
        twist.ranges.ang_vel_z = (args.walk_wz, args.walk_wz)
        twist.rel_standing_envs = twist.rel_forward_envs = 0.0
        twist.resampling_time_range = (1e9, 1e9)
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
    fell_before = torch.zeros(n, dtype=torch.bool, device=dev)
    speed_at_kick = torch.full((n,), float("nan"), device=dev)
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
    aim = task.aim_angle.clone()
    target = task.target_w[:, :2].clone()
    closest = torch.full((n,), float("inf"), device=dev)
    ball_vel_end = torch.zeros(n, 2, device=dev)

    before = (args.walk_s + args.stop_s) if walk_kick else 0.0
    steps = clip.num_frames + round((args.walk_seconds + before) / base.step_dt) + 5
    seen = task.kick_started.clone()  # kicks whose start is recorded
    with torch.no_grad():
        for _ in range(steps):
            kicking = task.is_kick.clone()
            started = task.kick_started.clone()
            new = alive & started & ~seen  # began in the last step: record where
            if new.any():
                ball_pos = ball.data.data.qpos[:, ball.data.indexing.free_joint_q_adr[:3]]
                ball_start = torch.where(new[:, None], ball_pos, ball_start)
                ball_end = torch.where(new[:, None], ball_pos, ball_end)
                q = task.align_quat
                yaw = task.clip.bearing_w + torch.atan2(2 * q[:, 0] * q[:, 3], 1 - 2 * q[:, 3] ** 2)
                kick_dir = torch.where(new, yaw, kick_dir)
                aim = torch.where(new, task.aim_angle, aim)
                target = torch.where(new[:, None], task.target_w[:, :2], target)
                v = robot.data.root_link_lin_vel_w[:, :2].norm(dim=-1)
                speed_at_kick = torch.where(new, v, speed_at_kick)
                seen |= new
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
            peak_speed = torch.where(alive & seen, torch.maximum(peak_speed, speed), peak_speed)
            done = dones.bool() & alive
            # A done env was reset in this step: its ball is already re-placed.
            ball_end = torch.where((alive & seen & ~done)[:, None], ball.data.root_link_pos_w, ball_end)
            rolling = alive & seen & ~done
            ball_vel_end = torch.where(rolling[:, None], ball.data.root_link_lin_vel_w[:, :2], ball_vel_end)
            gap = (ball.data.root_link_pos_w[:, :2] - target).norm(dim=-1)
            closest = torch.where(rolling & touched, torch.minimum(closest, gap), closest)
            timeout = extras["time_outs"].bool()
            kick_failed |= done & ~timeout & kicking
            fell_before |= done & ~timeout & ~started
            walk_failed |= done & ~timeout & ~kicking & started
            finished |= done & timeout
            alive &= ~done
    env.close()

    completed = seen & ~kick_failed & ~fell_before
    travel = (ball_end - ball_start)[:, :2]
    dist_m = travel.norm(dim=-1)
    angle = torch.rad2deg(torch.atan2(travel[:, 1], travel[:, 0]) - kick_dir)
    angle = (angle + 180) % 360 - 180
    moved = dist_m > 0.05
    mean_kick = kick_steps.clamp(min=1)

    def pct(x):
        return f"{100 * x.float().mean():5.1f}%"

    print(f"{'baseline (Booster standing)' if args.baseline else args.checkpoint}, {n} envs")
    if walk_kick:
        print(f"walk           vx {args.walk_vx:.2f} m/s, wz {args.walk_wz:.2f} rad/s for {args.walk_s:.1f} s, "
              f"stop {args.stop_s:.1f} s")
        print(f"fell before    {pct(fell_before)}")
        ok_v = ~torch.isnan(speed_at_kick)
        print(f"speed at kick  {speed_at_kick[ok_v].mean():.2f} m/s" if ok_v.any() else "speed at kick  n/a")
    print(f"completed      {pct(completed)}")
    print(f"walk after     {pct(finished[completed]) if completed.any() else 'n/a'} "
          f"(up {args.walk_seconds:.0f} s after the handoff)")
    print(f"touched        {pct(touched)}")
    print(f"ball speed     {peak_speed.mean():.2f} m/s mean, {peak_speed.max():.2f} max")
    print(f"ball travel    {dist_m.mean():.2f} m mean; moved >5 cm in {pct(moved)}"
          + (f", direction {angle[moved].mean():+.1f} +- {angle[moved].std():.1f} deg from the kick's"
             if moved.sum() > 1 else ""))
    shot = torch.minimum(closest, predicted_miss(ball_end, ball_vel_end, target))
    hit = touched & moved
    if hit.sum() > 1:
        achieved = torch.deg2rad(angle[hit])  # the ball's direction from the clip's
        aimed = aim[hit]
        aim_err = torch.rad2deg(achieved - aimed)
        a = aimed - aimed.mean()
        slope = float((a * (achieved - achieved.mean())).sum() / a.square().sum().clamp(min=1e-9))
        print(f"shot error     {shot[hit].median():.2f} m median, {shot[hit].mean():.2f} mean; "
              f"success {pct(shot[hit] < 0.5)} within 0.5 m, {pct(shot[hit] < 1.0)} within 1.0 m "
              f"(of kicks that moved the ball)")
        print(f"aim error      {aim_err.mean():+.1f} +- {aim_err.std():.1f} deg; "
              f"aim slope {slope:.2f} (aims {torch.rad2deg(aimed).min():+.0f}..{torch.rad2deg(aimed).max():+.0f} deg)")
    else:
        print("aim            n/a")
    print(f"root error     {(root_err / mean_kick).mean():.3f} m")
    print(f"joint error    {(joint_err / mean_kick).mean():.3f} rad")
    ok = ~torch.isnan(strike_err)
    print(f"strike foot    {strike_err[ok].mean():.3f} m from the reference at frame {clip.strike_frame}"
          if ok.any() else "strike foot    n/a")


if __name__ == "__main__":
    main()
