"""Kick success table: how often a kick policy stays up and hits the ball, by
the robot's state when the kick begins.

One row per --speeds entry, a fraction of the walk's top forward speed
(env_cfg VX_RANGE[1] = 1.0 m/s): 0 is "static" (stands --walk-s seconds),
0.25 / 0.5 / 1.0 walk straight ahead at that speed for a random time in
[--walk-s, --walk-s + --walk-jitter] s, drawn per kick. Then
the walk is stopped (command 0) for --stop-s seconds, as a person would
stop it by hand, and the kick begins (--stop-s 0: it begins while
walking). Each row is --num-envs envs, one kick each, the actor
deterministic (its mean action), the aim 0.

The jitter matters: the gait is periodic, so where in its step cycle the
robot is when told to stop decides how it stops. With --walk-jitter 0 every
env stops at the same gait phase, and the envs (which only differ in start
position and heading) are near copies of one run: kick_v1 at full speed
then stays up 14% in mjlab but 100% in plain MuJoCo, only because the two
sims reach a different phase at 2.0 s. With 1 s of jitter (two-plus step
cycles) both measure the average over phases: 84% vs 86%.

No ball by default: the kick observations see a virtual one where the real
one would be (kick.TaskModeCommandCfg.physical_ball), and only "no fall" is
measured. --ball puts a real ball there and adds the three ball columns.
Columns:

  no fall      still up from the kick's start until --after-s seconds after
               the clip ended. A fall is one of the walk's terminations
               (trunk tilted over 70 deg, trunk below 0.30 m); the kick's
               clip-tracking terminations are off, so a kick that loses the
               clip but stays up counts as up.
  hit ball     the robot touched the ball during the kick
  ball speed   the ball's peak horizontal speed, mean over hits (m/s)
  dir. error   |angle between the ball's travel and the clip's kick
               direction|, mean over balls that moved > 5 cm (deg): what the
               aim stage will train

Envs that fell before the kick began (the walk, not the kick) are left out
of the row and counted in its "fell_before". Also in the json and the
printout, not the table: "stance_error", how far the feet stood from the
clip's first frame when the kick began: |left-minus-right foot offset along
the heading, robot's minus clip's| (m), the mean over kicks that stayed up
and over kicks that fell.

--sim mujoco runs the same rows in plain MuJoCo (booster/k1_walk.py, the
sim2sim check) instead of mjlab: --runs-per-row single-env runs per row,
spread over --workers processes, no-fall only (no ball), the walk times
seeded. A fall uses mjlab's criteria (trunk tilt > 70 deg or trunk below
0.30 m).

--stance-gate: when the stop ends, the kick starts only once the feet stand
as in the clip's first frame; otherwise the robot re-steps (0.4 m/s for
0.6 s, slowing to 0 over 1 s, standing 1 s) and is checked again, up to 4
times (k1_mjlab/stance_gate.py). Reported: re-steps per kick (mean, max) and
the stance error at the kick. Both sims.

--video (mjlab only): also records env 0 of each row as
kick_table_<speed>.mp4, until its episode ends or 1.5 s after it falls. To
show the fall, falls don't end episodes then: the script checks the same
criteria itself.

Writes kick_table.json, kick_table.md and kick_table.png into --out.
--render JSON redraws the .md and .png from a saved kick_table.json.

    PYTHONPATH=booster mjlab/.venv/bin/python -m k1_mjlab.scripts.kick_table \\
        --stance-gate --out runs/kick_table/k1_kick
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

LABELS = {
    "title": "Kick success by state at kick start",
    "state": "State at kick start",
    "static": "Static",
    "speed": "{pct}% walking speed",
    "full": "Full-speed walking",
    "no_fall": "No fall",
    "hit": "Hit ball",
    "ball_speed": "Ball speed (m/s)",
    "dir_err": "Dir. error (deg)",
}


FALL_TERMS = ("fell_over", "trunk_too_low")  # the walk's fall terminations


def row_label(fraction: float) -> str:
    lab = LABELS
    if fraction == 0:
        return lab["static"]
    if fraction >= 1:
        return lab["full"]
    return lab["speed"].format(pct=round(100 * fraction))


def evaluate_row(args, fraction: float) -> dict:
    """One row: num_envs kicks at walk speed fraction * VX_RANGE[1]."""
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper

    from k1_mjlab.env_cfg import VX_RANGE, make_k1_kick_env_cfg
    from k1_mjlab.gated import GatedMLPModel
    from k1_mjlab.kick import policy_clip
    from k1_mjlab.rl_cfg import ACTION_STD, HIDDEN, KICK_OBS_GROUPS

    vx = fraction * VX_RANGE[1]
    cfg = make_k1_kick_env_cfg(
        kick_probability=1.0,
        handoff_window_s=args.after_s,
        walk_before_kick_s=(args.walk_s, args.walk_s + args.walk_jitter),
        stop_before_kick_s=(args.stop_s, args.stop_s),
        physical_ball=args.ball,
        clip_file=str(policy_clip(args.checkpoint)),
    )
    cfg.scene.num_envs = args.num_envs
    cfg.seed = args.seed
    task_cfg = cfg.commands["task"]
    task_cfg.aim_range = 0.0
    task_cfg.stance_gate = args.stance_gate
    twist = cfg.commands["twist"]  # one fixed command, never redrawn
    twist.ranges.lin_vel_x = (vx, vx)
    twist.ranges.lin_vel_y = (0.0, 0.0)
    twist.ranges.ang_vel_z = (0.0, 0.0)
    twist.rel_standing_envs = twist.rel_forward_envs = 0.0
    twist.init_velocity_prob = 0.0
    twist.resampling_time_range = (1e9, 1e9)
    # Only falls end an episode early: no clip-tracking terminations.
    for name in [k for k in cfg.terminations if k.startswith("kick_") and k != "kick_handoff_timeout"]:
        del cfg.terminations[name]
    cfg.episode_length_s = 1e6  # one episode per env; it ends at the handoff timeout

    if args.video:
        cfg.viewer.height, cfg.viewer.width = 480, 640
        for name in FALL_TERMS:  # checked below instead, so a fall can be filmed
            cfg.terminations.pop(name, None)
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=args.device,
                                               render_mode="rgb_array" if args.video else None))
    obs = env.get_observations()
    frames = []
    dist = {"class_name": "GaussianDistribution", "init_std": ACTION_STD, "std_type": "scalar"}
    actor = GatedMLPModel(obs, KICK_OBS_GROUPS, "actor", 20, hidden_dims=HIDDEN, activation="elu",
                          obs_normalization=False, distribution_cfg=dist).to(args.device)
    state = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    actor.load_state_dict(state["actor_state_dict"])
    actor.eval()

    base = env.unwrapped
    task = base.command_manager.get_term("task")
    robot = base.scene["robot"]
    ball = base.scene["ball"]
    q_adr = ball.data.indexing.free_joint_q_adr[:3]
    n, dev = args.num_envs, args.device

    alive = torch.ones(n, dtype=torch.bool, device=dev)
    started = torch.zeros(n, dtype=torch.bool, device=dev)
    fell = torch.zeros(n, dtype=torch.bool, device=dev)
    fell_before = torch.zeros(n, dtype=torch.bool, device=dev)
    hit = torch.zeros(n, dtype=torch.bool, device=dev)
    peak = torch.zeros(n, device=dev)
    speed_at_kick = torch.zeros(n, device=dev)
    ball_start = torch.zeros(n, 3, device=dev)
    ball_end = torch.zeros(n, 3, device=dev)
    kick_dir = torch.zeros(n, device=dev)
    stance_err = torch.zeros(n, device=dev)
    feet = [robot.body_names.index(b) for b in ("left_ankle_roll_link", "right_ankle_roll_link")]
    clip = task.clip
    cf = [clip.tracked_bodies.index(b) for b in ("left_ankle_roll_link", "right_ankle_roll_link")]

    def heading_dx(pos_l, pos_r, quat):  # (left - right) along the heading
        yaw = torch.atan2(2 * (quat[..., 0] * quat[..., 3] + quat[..., 1] * quat[..., 2]),
                          1 - 2 * (quat[..., 2] ** 2 + quat[..., 3] ** 2))
        d = pos_l - pos_r
        return torch.cos(yaw) * d[..., 0] + torch.sin(yaw) * d[..., 1]

    clip_dx = float(heading_dx(clip.body_pos_w[0, cf[0]], clip.body_pos_w[0, cf[1]], clip.body_quat_w[0, 0]))

    from k1_mjlab import stance_gate

    gate_s = stance_gate.MAX_RESTEPS * stance_gate.RESTEP_TOTAL_S if args.stance_gate else 0.0
    steps = round((args.walk_s + args.walk_jitter + args.stop_s + gate_s + args.after_s + 1.5) / base.step_dt) \
        + task.clip.num_frames + 10
    resteps = torch.zeros(n, device=dev)
    step = 0
    fell_at = torch.full((n,), -1, dtype=torch.long, device=dev)
    with torch.no_grad():
        for _ in range(steps):
            new = alive & task.kick_started & ~started  # began in the last step
            if new.any():
                pos = ball.data.data.qpos[:, q_adr]
                ball_start = torch.where(new[:, None], pos, ball_start)
                ball_end = torch.where(new[:, None], pos, ball_end)
                q = task.align_quat
                yaw = task.clip.bearing_w + torch.atan2(2 * q[:, 0] * q[:, 3], 1 - 2 * q[:, 3] ** 2)
                kick_dir = torch.where(new, yaw, kick_dir)
                v = robot.data.root_link_lin_vel_w[:, :2].norm(dim=-1)
                speed_at_kick = torch.where(new, v, speed_at_kick)
                body = robot.data.body_link_pos_w
                dx = heading_dx(body[:, feet[0]], body[:, feet[1]], robot.data.root_link_quat_w)
                stance_err = torch.where(new, (dx - clip_dx).abs(), stance_err)
                resteps = torch.where(new, task.resteps.float(), resteps)
                started |= new
            obs, _, dones, extras = env.step(actor(obs))
            if args.video:
                tilt = robot.data.projected_gravity_b[:, 2] > -math.cos(math.radians(70.0))
                down = (tilt | (robot.data.root_link_pos_w[:, 2] < 0.30)) & alive
                dones = dones.bool() | down
                fell_at = torch.where(down & (fell_at < 0), step, fell_at)
                if (bool(alive[0]) and not bool(dones[0])) or 0 <= step - int(fell_at[0]) < round(1.5 / base.step_dt):
                    frames.append(base.render())
            hit |= alive & started & task.ball_touched
            speed = ball.data.root_link_lin_vel_w[:, :2].norm(dim=-1)
            peak = torch.where(alive & started, torch.maximum(peak, speed), peak)
            done = dones.bool() & alive
            # A done env was reset in this step: keep its ball's last position.
            ball_end = torch.where((alive & started & ~done)[:, None], ball.data.root_link_pos_w, ball_end)
            falls = done & ~extras["time_outs"].bool()
            fell_before |= falls & ~started
            fell |= falls & started
            alive &= ~done
            step += 1
            if not alive.any() and not (args.video and 0 <= step - int(fell_at[0]) < round(1.5 / base.step_dt)):
                break
    env.close()
    if args.video:
        import imageio.v2 as imageio

        path = Path(args.out) / f"kick_table_{fraction:g}.mp4"
        imageio.mimwrite(path, frames, fps=round(1 / base.step_dt))
        print(f"wrote {path} (env 0 {'fell' if bool(fell[0] | fell_before[0]) else 'stayed up'})", flush=True)

    kicked = started & ~fell_before
    k = max(int(kicked.sum()), 1)
    travel = (ball_end - ball_start)[:, :2]
    moved = kicked & (travel.norm(dim=-1) > 0.05)
    angle = torch.rad2deg(torch.atan2(travel[:, 1], travel[:, 0]) - kick_dir)
    angle = ((angle + 180) % 360 - 180).abs()
    hits = kicked & hit

    def mean(x, mask):
        return float(x[mask].mean()) if mask.any() else float("nan")

    return {
        "fraction": fraction,
        "walk_vx": vx,
        "kicks": int(kicked.sum()),
        "fell_before": int(fell_before.sum()),
        "no_fall": float((kicked & ~fell).sum()) / k,
        "hit": float(hits.sum()) / k,
        "ball_speed": mean(peak, hits),
        "dir_error_deg": mean(angle, moved),
        "speed_at_kick": mean(speed_at_kick, kicked),
        "stance_error_up": mean(stance_err, kicked & ~fell),
        "stance_error_fell": mean(stance_err, kicked & fell),
        "resteps_mean": mean(resteps, kicked),
        "resteps_max": float(resteps[kicked].max()) if kicked.any() else float("nan"),
    }


_MJ = {}


def _mujoco_run(job) -> tuple[bool, float, int, float]:
    """One plain-MuJoCo kick: walk, stop, (stance gate,) kick, stand.
    (fell, speed at kick, re-steps, |stance error| at the kick)."""
    import math

    import k1_walk as K
    import numpy as np

    checkpoint, vx, walk_s, stop_s, after_s, gate = job
    if checkpoint not in _MJ:  # one sim and policy per worker
        model, data = K.make_sim(ball=True)
        policy = K.K1KickPolicy(checkpoint)
        policy.physical_ball = False
        _MJ[checkpoint] = (model, data, policy)
    model, data, policy = _MJ[checkpoint]
    K.reset_robot(model, data)
    policy.reset()
    tilt_limit = -math.cos(math.radians(70.0))

    def down() -> bool:
        return K.projected_gravity(data.qpos[3:7].astype(np.float32))[2] > tilt_limit or data.qpos[2] < 0.30

    for steps, cmd in ((round(walk_s / K.POLICY_DT), (vx, 0.0, 0.0)), (round(stop_s / K.POLICY_DT), (0.0, 0.0, 0.0))):
        for _ in range(steps):
            K.pd_step(model, data, policy.step(data, cmd))
    resteps, err = 0, float("nan")
    if gate:
        resteps, err = K.stance_gate_steps(model, data, policy)
    else:
        from k1_mjlab import stance_gate as G

        feet = [model.body(b).id for b in G.FEET]
        err = float(G.stance_error(data.xpos[feet[0]], data.xpos[feet[1]], data.qpos[3:7],
                                   G.clip_stance_dx(policy.clip)))
    speed = float(np.linalg.norm(data.qvel[:2]))
    if down():
        return True, speed, resteps, abs(err)
    policy.start_kick(model, data)
    for _ in range(policy.clip.num_frames + round(after_s / K.POLICY_DT)):
        K.pd_step(model, data, policy.step(data, (0.0, 0.0, 0.0)))
        if down():
            return True, speed, resteps, abs(err)
    return False, speed, resteps, abs(err)


def evaluate_row_mujoco(args, fraction: float) -> dict:
    """One row in plain MuJoCo: runs_per_row kicks, walk durations jittered."""
    import multiprocessing as mp
    import random

    from k1_mjlab.env_cfg import VX_RANGE

    vx = fraction * VX_RANGE[1]
    rng = random.Random(args.seed + round(1000 * fraction))
    jobs = [(args.checkpoint, vx, args.walk_s + args.walk_jitter * rng.random(), args.stop_s, args.after_s,
             args.stance_gate) for _ in range(args.runs_per_row)]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        results = pool.map(_mujoco_run, jobs, chunksize=4)
    fell = [r[0] for r in results]
    speeds = [r[1] for r in results]
    resteps = [r[2] for r in results]
    nan = float("nan")

    def mean(values):
        return sum(values) / len(values) if values else nan

    return {
        "fraction": fraction, "walk_vx": vx, "kicks": len(jobs), "fell_before": 0,
        "no_fall": 1.0 - sum(fell) / len(jobs), "hit": nan, "ball_speed": nan, "dir_error_deg": nan,
        "speed_at_kick": mean(speeds),
        "stance_error_up": mean([r[3] for r in results if not r[0]]),
        "stance_error_fell": mean([r[3] for r in results if r[0]]),
        "resteps_mean": mean(resteps), "resteps_max": float(max(resteps)),
    }


def render(result: dict, out: Path) -> None:
    """kick_table.md and kick_table.png from a result dict."""
    rows = result["rows"]
    with_ball = result.get("ball", True)

    def columns(lab):
        if not with_ball:
            return [lab["no_fall"]]
        return [lab["no_fall"], lab["hit"], lab["ball_speed"], lab["dir_err"]]

    def cells(r):
        if not with_ball:
            return [f"{100 * r['no_fall']:.1f}%"]
        return [f"{100 * r['no_fall']:.1f}%", f"{100 * r['hit']:.1f}%",
                "-" if math.isnan(r["ball_speed"]) else f"{r['ball_speed']:.2f}",
                "-" if math.isnan(r["dir_error_deg"]) else f"{r['dir_error_deg']:.1f}"]

    lab = LABELS
    cols = columns(lab)

    md = [f"{result['checkpoint']} ({result['num_envs']} envs per row, walk {result['walk_s']} s, "
          f"stop {result['stop_s']} s{', stance gate' if result.get('stance_gate') else ''}, "
          f"{'real ball' if with_ball else 'no ball'}, "
          f"{'plain MuJoCo' if result.get('sim') == 'mujoco' else 'mjlab'})", "",
          "| " + " | ".join([lab["state"], *cols]) + " |", "|" + "---|" * (len(cols) + 1)]
    for r in rows:
        md.append("| " + " | ".join([row_label(r["fraction"]), *cells(r)]) + " |")
    (out / "kick_table.md").write_text("\n".join(md) + "\n")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    table = [[row_label(r["fraction"]), *cells(r)] for r in rows]

    widths = [0.34, 0.15, 0.15, 0.18, 0.18][: len(cols) + 1]
    widths = [w / sum(widths) for w in widths]
    fig, ax = plt.subplots(figsize=(3.2 + 1.5 * len(cols), 0.36 * (len(rows) + 1) + 0.4), dpi=150)
    fig.patch.set_facecolor("#1e1e1e")
    ax.axis("off")
    t = ax.table(cellText=table, colLabels=[lab["state"], *cols], loc="center",
                 cellLoc="right", colLoc="right", colWidths=widths)
    t.auto_set_font_size(False)
    t.set_fontsize(11)
    t.scale(1, 1.7)
    for (i, j), c in t.get_celld().items():
        c.set_edgecolor("#3a3a3a")
        c.visible_edges = "B"
        c.set_facecolor("#1e1e1e")
        c.get_text().set_color("white")
        if j == 0:
            c.get_text().set_horizontalalignment("left")
        if i == 0:
            c.get_text().set_fontweight("bold")
    sim = "plain MuJoCo" if result.get("sim") == "mujoco" else "mjlab"
    ax.set_title(f"{lab['title']}  -  {Path(result['checkpoint']).name}, {sim}", color="#bbbbbb", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "kick_table.png", facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--checkpoint", default=None,
                   help="a gated kick policy (default policies/k1_kick.pt); its clip is read from it")
    p.add_argument("--speeds", type=float, nargs="+", default=[0.0, 0.25, 0.5, 1.0],
                   help="walk speed at kick start, fractions of the top forward speed")
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--walk-s", type=float, default=2.0, help="seconds of walking (or standing) before the kick")
    p.add_argument("--stop-s", type=float, default=1.0, help="seconds of stop between the walk and the kick")
    p.add_argument("--ball", action="store_true", help="a real ball, and the ball columns")
    p.add_argument("--sim", choices=("mjlab", "mujoco"), default="mjlab",
                   help="mujoco: plain MuJoCo (k1_walk.py), no-fall only")
    p.add_argument("--walk-jitter", type=float, default=1.0,
                   help="each kick walks a random time in [--walk-s, --walk-s + this] s, so the "
                        "stop lands at different gait phases (0: every env stops at the same phase)")
    p.add_argument("--stance-gate", action="store_true",
                   help="re-step until the feet stand as in the clip before kicking (k1_mjlab/stance_gate.py)")
    p.add_argument("--video", action="store_true", help="mjlab: record env 0 of each row")
    p.add_argument("--runs-per-row", type=int, default=200, help="--sim mujoco: runs per row")
    p.add_argument("--workers", type=int, default=8, help="--sim mujoco: processes")
    p.add_argument("--after-s", type=float, default=1.0, help="seconds after the clip that still count")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None, help="cuda:0 if available, else cpu")
    p.add_argument("--out", default="runs/kick_table", help="output directory")
    p.add_argument("--render", metavar="JSON", help="only redraw .md/.png from a saved kick_table.json")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.render:
        render(json.loads(Path(args.render).read_text()), out)
        print(f"wrote {out}/kick_table.md, {out}/kick_table.png")
        return
    if not args.checkpoint:
        from k1_contract import KICK_POLICY

        args.checkpoint = str(KICK_POLICY)
    if args.sim == "mujoco" and args.ball:
        p.error("--sim mujoco measures no-fall only (no --ball)")
    if args.device is None:
        import torch

        args.device = "cuda:0" if torch.cuda.is_available() else "cpu"

    rows = []
    for fraction in args.speeds:
        r = evaluate_row_mujoco(args, fraction) if args.sim == "mujoco" else evaluate_row(args, fraction)
        rows.append(r)
        ball = (f"hit {100 * r['hit']:5.1f}%  ball {r['ball_speed']:.2f} m/s  "
                f"dir err {r['dir_error_deg']:.1f} deg  " if args.ball else "")
        print(f"{row_label(fraction):22s} no fall {100 * r['no_fall']:5.1f}%  {ball}"
              f"(kicks {r['kicks']}, fell before {r['fell_before']}, speed at kick {r['speed_at_kick']:.2f} m/s, "
              f"stance error up {r['stance_error_up']:.3f} / fell {r['stance_error_fell']:.3f} m"
              + (f", re-steps mean {r['resteps_mean']:.2f} max {r['resteps_max']:.0f}" if args.stance_gate else "")
              + ")",
              flush=True)
    result = {"checkpoint": args.checkpoint, "num_envs": args.num_envs, "walk_s": args.walk_s,
              "stop_s": args.stop_s, "after_s": args.after_s, "seed": args.seed, "ball": args.ball, "sim": args.sim,
              "stance_gate": args.stance_gate,
              "rows": rows}
    (out / "kick_table.json").write_text(json.dumps(result, indent=2))
    render(result, out)
    print(f"wrote {out}/kick_table.json, .md, .png")


if __name__ == "__main__":
    main()
