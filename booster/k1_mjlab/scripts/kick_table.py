"""Kick success table: how often a kick policy stays up and hits the ball, by
the robot's state when the kick begins.

One row per --speeds entry, a fraction of the walk's top forward speed
(env_cfg VX_RANGE[1] = 1.0 m/s): 0 is "static" (stands --walk-s seconds),
0.25 / 0.5 / 1.0 walk --walk-s seconds straight ahead at that speed. Then
the walk is stopped (command 0) for --stop-s seconds, as a person would
stop it by hand, and the kick begins (--stop-s 0: it begins while
walking). Each row is --num-envs envs, one kick each, the actor
deterministic (its mean action), the aim 0.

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

Writes kick_table.json, kick_table.md and kick_table.png into --out.
--render JSON redraws the .md and .png from a saved kick_table.json, e.g. in
Chinese on a computer that has a CJK font (--lang zh; the PNG falls back to
English where there is none, as on Antioch).

    PYTHONPATH=booster mjlab/.venv/bin/python -m k1_mjlab.scripts.kick_table \\
        --checkpoint booster/policies/k1_kick_v1.pt --out runs/kick_table/kick_v1
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

LABELS = {
    "en": {
        "title": "Kick success by state at kick start",
        "state": "State at kick start",
        "static": "Static",
        "speed": "{pct}% walking speed",
        "full": "Full-speed walking",
        "no_fall": "No fall",
        "hit": "Hit ball",
        "ball_speed": "Ball speed (m/s)",
        "dir_err": "Dir. error (deg)",
    },
    "zh": {
        "title": "Kick 开始时状态与成功率",
        "state": "Kick 开始时状态",
        "static": "静止",
        "speed": "{pct}% 行走速度",
        "full": "全速行走",
        "no_fall": "不摔倒",
        "hit": "击中球",
        "ball_speed": "球速 (m/s)",
        "dir_err": "方向误差 (°)",
    },
}
CJK_FONTS = ("PingFang SC", "Hiragino Sans GB", "Noto Sans CJK SC", "WenQuanYi Zen Hei",
             "Arial Unicode MS", "Microsoft YaHei", "SimHei")


def row_label(fraction: float, lang: str) -> str:
    lab = LABELS[lang]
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
    from k1_mjlab.rl_cfg import ACTION_STD, HIDDEN, KICK_OBS_GROUPS

    vx = fraction * VX_RANGE[1]
    cfg = make_k1_kick_env_cfg(
        kick_probability=1.0,
        handoff_window_s=args.after_s,
        walk_before_kick_s=(args.walk_s, args.walk_s),
        stop_before_kick_s=(args.stop_s, args.stop_s),
        physical_ball=args.ball,
    )
    cfg.scene.num_envs = args.num_envs
    cfg.seed = args.seed
    task_cfg = cfg.commands["task"]
    task_cfg.aim_range = 0.0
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

    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=args.device))
    obs = env.get_observations()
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

    steps = round((args.walk_s + args.stop_s + args.after_s) / base.step_dt) + task.clip.num_frames + 10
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
                started |= new
            obs, _, dones, extras = env.step(actor(obs))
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
            if not alive.any():
                break
    env.close()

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
    }


def render(result: dict, out: Path, lang: str) -> None:
    """kick_table.md and kick_table.png from a result dict."""
    rows = result["rows"]
    header_lang = lang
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

    lab = LABELS[lang]
    cols = columns(lab)

    md = [f"{result['checkpoint']} ({result['num_envs']} envs per row, walk {result['walk_s']} s, "
          f"stop {result['stop_s']} s, {'real ball' if with_ball else 'no ball'})", "",
          "| " + " | ".join([lab["state"], *cols]) + " |", "|" + "---|" * (len(cols) + 1)]
    for r in rows:
        md.append("| " + " | ".join([row_label(r["fraction"], lang), *cells(r)]) + " |")
    (out / "kick_table.md").write_text("\n".join(md) + "\n")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    if lang == "zh":
        have = {f.name for f in font_manager.fontManager.ttflist}
        font = next((f for f in CJK_FONTS if f in have), None)
        if font is None:  # no CJK font here: English labels in the PNG
            header_lang = "en"
        else:
            plt.rcParams["font.family"] = font
    lab = LABELS[header_lang]
    cols = columns(lab)
    table = [[row_label(r["fraction"], header_lang), *cells(r)] for r in rows]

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
    ax.set_title(f"{lab['title']}  -  {Path(result['checkpoint']).name}", color="#bbbbbb", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "kick_table.png", facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--checkpoint", help="a gated kick checkpoint (actor_state_dict)")
    p.add_argument("--speeds", type=float, nargs="+", default=[0.0, 0.25, 0.5, 1.0],
                   help="walk speed at kick start, fractions of the top forward speed")
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--walk-s", type=float, default=2.0, help="seconds of walking (or standing) before the kick")
    p.add_argument("--stop-s", type=float, default=1.0, help="seconds of stop between the walk and the kick")
    p.add_argument("--ball", action="store_true", help="a real ball, and the ball columns")
    p.add_argument("--after-s", type=float, default=1.0, help="seconds after the clip that still count")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None, help="cuda:0 if available, else cpu")
    p.add_argument("--out", default="runs/kick_table", help="output directory")
    p.add_argument("--lang", choices=("en", "zh"), default="en")
    p.add_argument("--render", metavar="JSON", help="only redraw .md/.png from a saved kick_table.json")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.render:
        render(json.loads(Path(args.render).read_text()), out, args.lang)
        print(f"wrote {out}/kick_table.md, {out}/kick_table.png")
        return
    if not args.checkpoint:
        p.error("--checkpoint (or --render)")
    if args.device is None:
        import torch

        args.device = "cuda:0" if torch.cuda.is_available() else "cpu"

    rows = []
    for fraction in args.speeds:
        r = evaluate_row(args, fraction)
        rows.append(r)
        ball = (f"hit {100 * r['hit']:5.1f}%  ball {r['ball_speed']:.2f} m/s  "
                f"dir err {r['dir_error_deg']:.1f} deg  " if args.ball else "")
        print(f"{row_label(fraction, 'en'):22s} no fall {100 * r['no_fall']:5.1f}%  {ball}"
              f"(kicks {r['kicks']}, fell before {r['fell_before']}, speed at kick {r['speed_at_kick']:.2f} m/s, "
              f"stance error up {r['stance_error_up']:.3f} / fell {r['stance_error_fell']:.3f} m)",
              flush=True)
    result = {"checkpoint": args.checkpoint, "num_envs": args.num_envs, "walk_s": args.walk_s,
              "stop_s": args.stop_s, "after_s": args.after_s, "seed": args.seed, "ball": args.ball,
              "rows": rows}
    (out / "kick_table.json").write_text(json.dumps(result, indent=2))
    render(result, out, args.lang)
    print(f"wrote {out}/kick_table.json, .md, .png")


if __name__ == "__main__":
    main()
