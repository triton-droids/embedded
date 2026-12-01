"""Generate the get-up start pool: fallen poses already at rest on the floor.

Drops the robot with the get-up "drop" reset (random orientation and joint angles,
in the air), holds the sampled joint pose, keeps the states that came to rest and did
not end up standing, and saves them for the get-up task's reset (tasks/getup/start_pool.py).
Settings default to the START_POOL_* constants in tasks/getup/env_cfg.py.

  mjlab/.venv/bin/python -m humanoid_mjlab.scripts.make_getup_start_pool            # GPU: seconds
  mjlab/.venv/bin/python -m humanoid_mjlab.scripts.make_getup_start_pool --size 256 --num-envs 64

Writes the pool (default runs/getup_start_pool.pt, or $GETUP_START_POOL) and, unless
--preview 0, a PNG next to it with a few random pool states rendered.
"""

import argparse
import json
import platform
import os
import time
from pathlib import Path

# Headless rendering for the preview: EGL on Linux (Antioch), CGL on macOS.
os.environ.setdefault("MUJOCO_GL", {"Linux": "egl", "Darwin": "cgl"}.get(platform.system(), "glfw"))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.utils.lab_api.math import quat_apply_inverse  # noqa: E402

from humanoid_mjlab.tasks.getup import env_cfg as getup  # noqa: E402
from humanoid_mjlab.tasks.getup.start_pool import generate_start_pool, pool_file  # noqa: E402


def lying_side(quat: torch.Tensor) -> list[str]:
    """Which body side faces down, from gravity in the root frame (+X forward, +Z up)."""
    gravity = quat_apply_inverse(quat, torch.tensor([0.0, 0.0, -1.0]).expand(len(quat), 3))
    names = ["face down", "face up", "on its left side", "on its right side", "head down", "upright-ish"]
    axis = gravity.abs().argmax(dim=1)
    sign = torch.gather(gravity, 1, axis[:, None]).squeeze(1) > 0
    # The axis that points most nearly down names the side on the floor: gravity along
    # +X (forward) = front down, -X = back down; +Y (left) = left side down, -Y = right;
    # +Z (up) = head down, -Z = still upright.
    out = []
    for a, s in zip(axis.tolist(), sign.tolist()):
        if a == 0:
            out.append(names[0] if s else names[1])
        elif a == 1:
            out.append(names[2] if s else names[3])
        else:
            out.append(names[4] if s else names[5])
    return out


def render_preview(env, pool: dict, count: int, path: Path, seed: int) -> None:
    """Render `count` random pool states into one PNG (4 per row)."""
    from PIL import Image

    m = env.sim.mj_model
    m.stat.extent = 2.0  # the mjlab scene leaves it 0, which breaks the camera near plane
    m.vis.map.znear, m.vis.map.zfar = 0.01, 50.0
    d = mujoco.MjData(m)
    free = next(j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE)
    free_adr = m.jnt_qposadr[free]
    joint_adr = [m.jnt_qposadr[m.joint("robot/" + name).id] for name in pool["joint_names"]]
    renderer = mujoco.Renderer(m, 260, 260)
    pick = np.random.default_rng(seed).choice(len(pool["joint_pos"]), count, replace=False)
    tiles = []
    for i in pick:
        d.qpos[:] = m.qpos0
        d.qpos[free_adr : free_adr + 3] = pool["root_pos"][i].numpy()
        d.qpos[free_adr + 3 : free_adr + 7] = pool["root_quat"][i].numpy()
        d.qpos[joint_adr] = pool["joint_pos"][i].numpy()
        mujoco.mj_forward(m, d)
        cam = mujoco.MjvCamera()
        cam.azimuth, cam.elevation, cam.distance = 135.0, -30.0, 1.9
        cam.lookat[:] = [d.qpos[free_adr], d.qpos[free_adr + 1], 0.2]
        renderer.update_scene(d, cam)
        tiles.append(renderer.render())
    cols = 4
    rows = -(-len(tiles) // cols)
    sheet = np.full((rows * 260, cols * 260, 3), 255, np.uint8)
    for k, tile in enumerate(tiles):
        r, c = divmod(k, cols)
        sheet[r * 260 : (r + 1) * 260, c * 260 : (c + 1) * 260] = tile
    Image.fromarray(sheet).save(path)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--size", type=int, default=getup.START_POOL_SIZE)
    p.add_argument("--num-envs", type=int, default=4096, help="robots dropped per round")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output", type=Path, default=None, help="default: $GETUP_START_POOL or runs/getup_start_pool.pt")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--preview", type=int, default=12, help="random states to render next to the pool (0: none)")
    args = p.parse_args()
    output = args.output or pool_file()
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    cfg = getup.make_getup_env_cfg(start_pool=False)  # drop reset
    cfg.scene.num_envs = args.num_envs
    cfg.seed = args.seed
    env = ManagerBasedRlEnv(cfg, device=args.device)
    start = time.monotonic()
    pool = generate_start_pool(
        env,
        args.size,
        rest_joint_speed=getup.START_POOL_REST_JOINT_SPEED,
        rest_root_speed=getup.START_POOL_REST_ROOT_SPEED,
        rest_hold_s=getup.START_POOL_REST_HOLD_S,
        settle_timeout_s=getup.START_POOL_SETTLE_TIMEOUT_S,
        max_height=getup.START_POOL_MAX_HEIGHT,
        max_upright=getup.START_POOL_MAX_UPRIGHT,
    )
    pool["settings"] = {k: v for k, v in vars(getup).items() if k.startswith("START_POOL_") or k.startswith("RESET_")}
    pool["seed"] = args.seed
    torch.save(pool, output)

    height = pool["root_pos"][:, 2]
    sides = lying_side(pool["root_quat"])
    s = pool["stats"]
    summary = {
        "pool": str(output),
        "states": len(height),
        "seconds": round(time.monotonic() - start, 1),
        "dropped": s["dropped"],
        "kept_fraction": round(s["kept"] / s["dropped"], 3),
        "discarded_standing": s["standing"],
        "discarded_not_at_rest": s["not_at_rest"],
        "torso_height_m": {"min": round(float(height.min()), 3), "median": round(float(height.median()), 3), "max": round(float(height.max()), 3)},
        "lying": {name: round(sides.count(name) / len(sides), 3) for name in sorted(set(sides))},
    }
    if args.preview:
        preview = output.with_suffix(".png")
        try:  # the pool is saved already; a machine without headless GL only loses the picture
            render_preview(env, pool, min(args.preview, len(height)), preview, args.seed)
            summary["preview"] = str(preview)
        except Exception as error:  # noqa: BLE001
            summary["preview"] = f"not rendered: {type(error).__name__}: {error}"
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
