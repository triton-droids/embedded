"""Watch get-up checkpoints: an mp4 grid of attempts from the start pool, headless.

Rolls a checkpoint out from pool starts (one 10 s episode each, half face down, half
face up when the pool has both), renders a few of them side by side and labels each
clip with its start side and when it first stood. Also prints the success rate over all
rolled-out envs. Runs without a display (EGL on Linux / Antioch, CGL on macOS), unlike
mjlab's play script, whose video needs its viewer running.

  # newest checkpoint of the newest get-up run
  mjlab/.venv/bin/python -m humanoid_mjlab.scripts.getup_video --checkpoint latest
  # one checkpoint
  mjlab/.venv/bin/python -m humanoid_mjlab.scripts.getup_video \\
      --checkpoint logs/rsl_rl/humanoid_getup/<run>/model_2000.pt
  # training progress: every 1000th checkpoint of a run (and its last), same starts
  mjlab/.venv/bin/python -m humanoid_mjlab.scripts.getup_video --run latest --every 1000
  # no policy (zero action): what the starts look like
  mjlab/.venv/bin/python -m humanoid_mjlab.scripts.getup_video --agent zero

Videos go to <run>/videos/getup_<checkpoint>.mp4 (--output-dir to change), each with a
getup_<checkpoint>_rewards.png: reward per second of each reward group and in total, and
the share of attempts in stage 2 and on both feet, over the episode. The start
pool comes from $GETUP_START_POOL or runs/getup_start_pool.pt, as in training.
"""

import argparse
import os
import platform
import re
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", {"Linux": "egl", "Darwin": "cgl"}.get(platform.system(), "glfw"))

import imageio.v2 as imageio  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_rl_cfg, load_runner_cls  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

import humanoid_mjlab.tasks  # noqa: E402, F401  (registers the tasks)
from humanoid_mjlab.tasks.getup import assist as aid, mdp  # noqa: E402
from humanoid_mjlab.tasks.getup.env_cfg import make_getup_env_cfg  # noqa: E402
from humanoid_mjlab.tasks.getup.multi_critic import group_matrix  # noqa: E402
from humanoid_mjlab.tasks.getup.rl_cfg import REWARD_GROUPS  # noqa: E402

TASK = "Mjlab-Getup-Flat-Humanoid"
LOG_ROOT = Path("logs/rsl_rl/humanoid_getup")
SIDE_NAMES = {mdp.FACE_DOWN: "face down", mdp.FACE_UP: "face up", mdp.OTHER_SIDE: "other"}


# ----------------------------------------------------------------------------- checkpoints
def _iteration(path: Path) -> int:
    return int(re.fullmatch(r"model_(\d+)\.pt", path.name).group(1))


def run_dir(name: str) -> Path:
    """'latest' (newest run under logs/rsl_rl/humanoid_getup) or a run directory/name."""
    if name == "latest":
        runs = sorted(p for p in LOG_ROOT.glob("*") if any(p.glob("model_*.pt")))
        if not runs:
            raise FileNotFoundError(f"no get-up run with checkpoints under {LOG_ROOT}")
        return runs[-1]
    path = Path(name)
    return path if path.is_dir() else LOG_ROOT / name


def checkpoints(run: Path, every: int | None) -> list[Path]:
    models = sorted(run.glob("model_*.pt"), key=_iteration)
    if not models:
        raise FileNotFoundError(f"no model_*.pt in {run}")
    if every is None:
        return [models[-1]]
    picked = [m for m in models if _iteration(m) % every == 0]
    return picked if picked[-1] == models[-1] else picked + [models[-1]]


def actor_inputs(model: Path) -> int:
    """Actor input size of a checkpoint: 60 for v1/v2 (absolute actions), 61 with beta."""
    state = torch.load(model, map_location="cpu", weights_only=False)["actor_state_dict"]
    return next(v.shape[1] for k, v in state.items() if k.endswith("weight") and v.dim() == 2)


# ----------------------------------------------------------------------------- rollout
def rollout(env, wrapped, policy, steps: int, clips: list[int], seed: int):
    """One episode from pool starts. Returns qpos per clip and frame, start side, first
    stand time (s, inf if never) and standing at the end, for every env, and a timeline
    (per step, mean over all envs): reward per second of each multi-critic group, and the
    share of envs standing on both feet and in stage 2."""
    torch.manual_seed(seed)  # same pool starts for every checkpoint
    wrapped.reset()
    obs = wrapped.get_observations()
    stand_params = env.cfg.metrics["standing_at_end"].params
    side = mdp.start_side(env)
    first_stand = torch.full((env.num_envs,), float("inf"), device=env.device)
    frames = [env.sim.data.qpos[clips].cpu().numpy()]
    groups = group_matrix(env.reward_manager.active_terms, REWARD_GROUPS).to(env.device)
    post = env.cfg.metrics["both_feet_at_end"].params
    timeline = {**{g: [] for g in REWARD_GROUPS}, "total": [], "both feet": [], "stage 2": []}
    # no_grad, not inference_mode: env buffers made in inference mode cannot be reset in
    # place afterwards, and the env is reused for the next checkpoint.
    with torch.no_grad():
        for step in range(1, steps + 1):
            obs, _, _, _ = wrapped.step(policy(obs))
            standing = mdp.standing_on_feet(env, **stand_params).bool()
            first_stand = torch.where(standing & first_stand.isinf(), step * env.step_dt, first_stand)
            frames.append(env.sim.data.qpos[clips].cpu().numpy())
            rate = env.reward_manager.term_rewards / env.step_dt  # [N, terms], per second
            for g, value in zip(REWARD_GROUPS, (rate @ groups).mean(dim=0).tolist()):
                timeline[g].append(value)
            timeline["total"].append(rate.sum(dim=1).mean().item())
            timeline["both feet"].append(mdp.both_feet_on_ground(env, **post).mean().item())
            timeline["stage 2"].append(mdp.stage2(env, post["min_height"]).float().mean().item())
    return np.stack(frames, axis=1), side.cpu(), first_stand.cpu(), standing.cpu(), timeline


def plot_timeline(timeline: dict, step_dt: float, title: str, path: Path) -> None:
    """Rewards per group and the share of attempts up, over the episode, in one PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.arange(1, len(timeline["total"]) + 1) * step_dt
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, height_ratios=(2, 1))
    for name in (*REWARD_GROUPS, "total"):
        top.plot(t, timeline[name], label=name, lw=2.2 if name == "total" else 1.4)
    top.axhline(0.0, color="0.6", lw=0.8)
    top.set_ylabel("reward per second\n(mean over attempts)")
    top.legend(loc="upper left", ncol=4, frameon=False)
    top.set_title(title)
    for name in ("stage 2", "both feet"):
        bottom.plot(t, timeline[name], label=name)
    bottom.set_ylim(-0.02, 1.02)
    bottom.set_ylabel("share of attempts")
    bottom.set_xlabel("time in episode (s)")
    bottom.legend(loc="lower right", frameon=False)
    for ax in (top, bottom):
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def pick_clips(side: torch.Tensor, count: int) -> list[int]:
    """Half face down, half face up (as far as the starts allow), then any others."""
    down = (side == mdp.FACE_DOWN).nonzero().flatten().tolist()
    up = (side == mdp.FACE_UP).nonzero().flatten().tolist()
    picked = down[: (count + 1) // 2] + up[: count // 2]
    rest = [i for i in range(len(side)) if i not in picked]
    return sorted(picked + rest[: count - len(picked)])


# ----------------------------------------------------------------------------- rendering
class ClipRenderer:
    """Renders recorded qpos with a camera that follows the torso."""

    def __init__(self, env, size: int):
        self.m = env.sim.mj_model
        self.m.stat.extent = 2.0  # the mjlab scene leaves it 0, which breaks the camera near plane
        self.m.vis.map.znear, self.m.vis.map.zfar = 0.01, 50.0
        self.d = mujoco.MjData(self.m)
        self.renderer = mujoco.Renderer(self.m, size, size)
        free = next(j for j in range(self.m.njnt) if self.m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE)
        self.root = self.m.jnt_qposadr[free]
        self.size = size

    def frame(self, qpos: np.ndarray, lookat_xy: np.ndarray) -> np.ndarray:
        self.d.qpos[:] = qpos
        mujoco.mj_kinematics(self.m, self.d)
        cam = mujoco.MjvCamera()
        cam.azimuth, cam.elevation, cam.distance = 135.0, -20.0, 2.2
        cam.lookat[:] = [lookat_xy[0], lookat_xy[1], 0.35]
        self.renderer.update_scene(self.d, cam)
        return self.renderer.render()

    def video(self, qpos: np.ndarray, labels: list[str], title: str, cols: int) -> list[np.ndarray]:
        n, frames, _ = qpos.shape
        rows = -(-n // cols)
        # Smoothed torso xy for the camera, so a fall or a roll does not shake the view.
        xy = qpos[:, :, self.root : self.root + 2].copy()
        for t in range(1, frames):
            xy[:, t] = 0.9 * xy[:, t - 1] + 0.1 * xy[:, t]
        out = []
        s = self.size
        for t in range(frames):
            sheet = np.zeros((rows * s, cols * s, 3), np.uint8)
            for k in range(n):
                r, c = divmod(k, cols)
                sheet[r * s : (r + 1) * s, c * s : (c + 1) * s] = self.frame(qpos[k, t], xy[k, t])
            image = Image.fromarray(sheet)
            draw = ImageDraw.Draw(image)
            for k, label in enumerate(labels):
                r, c = divmod(k, cols)
                draw.text((c * s + 6, r * s + 6), label, fill=(255, 255, 255))
            draw.text((6, rows * s - 16), f"{title}  t={t * 0.02:4.1f}s", fill=(255, 255, 0))
            out.append(np.asarray(image))
        return out


# ----------------------------------------------------------------------------- main
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", help="model_*.pt path, or 'latest'")
    p.add_argument("--run", help="run directory or name ('latest'): its last checkpoint, or see --every")
    p.add_argument("--every", type=int, help="with --run: every checkpoint whose iteration is a multiple of this")
    p.add_argument("--agent", choices=["policy", "zero"], default="policy", help="zero: no checkpoint, zero action")
    p.add_argument("--clips", type=int, default=6, help="attempts shown in the video (grid of 3 per row)")
    p.add_argument("--num-envs", type=int, default=256, help="attempts rolled out for the success rate")
    p.add_argument("--seconds", type=float, default=None, help="default: the whole episode (10 s)")
    p.add_argument("--size", type=int, default=320, help="pixels per clip")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output-dir", type=Path, help="default: <run>/videos (zero agent: runs/videos)")
    p.add_argument("--beta", type=float, default=aid.BETA_MIN, help="action bound for beta checkpoints (default: the final one)")
    p.add_argument("--pull-force", type=float, default=0.0, help="N on the torso for beta checkpoints (default: none)")
    args = p.parse_args()

    if args.agent == "zero":
        models: list[Path | None] = [None]
        out_dir = args.output_dir or Path("runs/videos")
    else:
        if args.checkpoint and args.checkpoint != "latest":
            models = [Path(args.checkpoint)]
        else:
            models = checkpoints(run_dir(args.run or "latest"), args.every)
        out_dir = args.output_dir or models[-1].parent / "videos"
    out_dir.mkdir(parents=True, exist_ok=True)

    # v1/v2 checkpoints (60 actor inputs) need the env without the HoST aids.
    assist = models[0] is None or actor_inputs(models[0]) == 61
    env_cfg = make_getup_env_cfg(assist=assist)
    env_cfg.curriculum = {}  # evaluation: the aids stay where --beta / --pull-force put them
    env_cfg.scene.num_envs = max(args.num_envs, args.clips)
    env_cfg.seed = args.seed
    env = ManagerBasedRlEnv(env_cfg, device=args.device)
    if assist:
        aid.set_assist(env, force=args.pull_force, beta=args.beta)
        print(f"beta {args.beta}, pull force {args.pull_force} N")
    agent_cfg = load_rl_cfg(TASK)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    # Stop one step before the time-out, which would reset the env inside the last step.
    steps = env.max_episode_length - 1
    if args.seconds is not None:
        steps = min(steps, round(args.seconds / env.step_dt))

    runner = None
    if args.agent == "policy":
        runner = (load_runner_cls(TASK) or MjlabOnPolicyRunner)(wrapped, asdict(agent_cfg), device=args.device)
    renderer = None
    # The start side is known after the reset; pick the clips from a first reset.
    torch.manual_seed(args.seed)
    wrapped.reset()
    clips = pick_clips(mdp.start_side(env).cpu(), args.clips)

    for model in models:
        if runner is not None:
            runner.load(str(model), load_cfg={"actor": True}, strict=True, map_location=args.device)
            policy = runner.get_inference_policy(device=args.device)
            name = model.stem
        else:
            zeros = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
            policy = lambda obs: zeros  # noqa: E731
            name = "zero_action"
        qpos, side, first_stand, standing, timeline = rollout(env, wrapped, policy, steps, clips, args.seed)

        rates = {"all": standing.float().mean().item()}
        for code in (mdp.FACE_DOWN, mdp.FACE_UP):
            started = side == code
            if started.any():
                rates[SIDE_NAMES[code]] = standing[started].float().mean().item()
        stood = first_stand[first_stand.isfinite()]
        summary = "  ".join(f"{k} {v:.0%}" for k, v in rates.items())
        timing = f"median time to stand {stood.median():.1f} s" if len(stood) else "never stood"
        print(f"{name}: standing at the end ({len(standing)} attempts): {summary}; {timing}")

        labels = []
        for i in clips:
            t = first_stand[i].item()
            result = f"stood at {t:.1f}s" if np.isfinite(t) else "did not stand"
            end = "standing at end" if standing[i] else "down at end"
            labels.append(f"{SIDE_NAMES[int(side[i])]}: {result}, {end}")
        renderer = renderer or ClipRenderer(env, args.size)
        frames = renderer.video(qpos, labels, f"{name}  ({summary})", cols=min(3, len(clips)))
        path = out_dir / f"getup_{name}.mp4"
        imageio.mimwrite(path, frames, fps=round(1 / env.step_dt), codec="libx264", quality=7, macro_block_size=1)
        print(f"  video: {path}")
        chart = out_dir / f"getup_{name}_rewards.png"
        plot_timeline(timeline, env.step_dt, f"{name}: rewards and progress over the episode ({summary})", chart)
        print(f"  rewards: {chart}")
    env.close()


if __name__ == "__main__":
    main()
