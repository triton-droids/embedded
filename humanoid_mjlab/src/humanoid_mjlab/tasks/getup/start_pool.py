"""Get-up start-state pool: fallen poses that have already come to rest on the floor.

Without a pool every episode starts with the robot dropped from the air, and the first
~1 s is spent falling (nothing the policy does matters then). With a pool, an episode
starts on the floor:

1. generate_start_pool() (once, scripts/make_getup_start_pool.py): drop the robot with
   the random "drop" reset of env_cfg.py, hold the sampled joint pose with the PD
   controllers, wait until it is at rest, drop states that ended up standing, and keep
   the rest until the pool is full;
2. reset_from_start_pool() (every reset, an mjlab event): pick a random pool state,
   turn it by a random yaw, shift it by a random xy offset, and write it into the sim.

A state is the root height and orientation plus all 22 joint angles (the 18 motors and
the 4 passive ankle joints, so the four-bar stays closed). Velocities are not stored:
states are at rest by construction and restored with zero velocity. The pool also keeps
the 18 PD targets the robot came to rest under ("motor_target"): under gravity a resting
joint sits slightly off its target, so the state is exactly at rest only with those
targets. Training does not use them (the policy sets its own targets from the first
step); they let checks reproduce the resting state.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import torch
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul

from humanoid_mjlab.robot.model import EMBEDDED

POOL_FORMAT = 1
DEFAULT_POOL_FILE = EMBEDDED / "runs" / "getup_start_pool.pt"


def pool_file() -> Path:
    """Pool used for training: $GETUP_START_POOL, else runs/getup_start_pool.pt."""
    return Path(os.environ.get("GETUP_START_POOL", DEFAULT_POOL_FILE))


# ----------------------------------------------------------------------------- generation
def hold_current_pose(env) -> torch.Tensor:
    """Raw actions whose joint targets equal the current motor joint angles.

    JointPositionAction sets target = offset + scale * action, so the action that
    targets the current angle q is (q - offset) / scale.
    """
    term = env.action_manager.get_term("joint_pos")
    q = env.scene["robot"].data.joint_pos[:, term.target_ids]
    return (q - term.offset) / term.scale


def _uprightness(robot) -> torch.Tensor:
    return -robot.data.projected_gravity_b[:, 2]


def generate_start_pool(
    env,
    size: int,
    *,
    rest_joint_speed: float,
    rest_root_speed: float,
    rest_hold_s: float,
    settle_timeout_s: float,
    max_height: float,
    max_upright: float,
    log=print,
) -> dict:
    """Collect `size` resting fallen states from an env that uses the drop reset.

    Each round resets all envs, holds the sampled joint pose and steps for at most
    settle_timeout_s. An env is captured the first step it has been at rest for
    rest_hold_s (every joint slower than rest_joint_speed, root slower than
    rest_root_speed); it is kept if it did not end up standing (torso height below
    max_height and uprightness below max_upright). Envs that never come to rest are
    dropped.
    """
    robot = env.scene["robot"]
    n = env.num_envs
    hold_steps = max(1, round(rest_hold_s / env.step_dt))
    max_steps = round(settle_timeout_s / env.step_dt)
    origins = env.scene.env_origins
    kept = {"root_pos": [], "root_quat": [], "joint_pos": [], "motor_target": []}
    term = env.action_manager.get_term("joint_pos")
    stats = {"rounds": 0, "dropped": 0, "captured": 0, "standing": 0, "not_at_rest": 0, "kept": 0}
    total = 0
    while total < size:
        env.reset()
        hold = hold_current_pose(env)  # the drop reset sampled these joint angles
        target = term.offset + term.scale * hold  # absolute PD targets while settling
        calm = torch.zeros(n, dtype=torch.long, device=env.device)
        done = torch.zeros(n, dtype=torch.bool, device=env.device)
        for _ in range(max_steps):
            env.step(hold)
            joint_speed = robot.data.joint_vel.abs().max(dim=1).values
            root_speed = robot.data.root_link_lin_vel_w.norm(dim=1)
            at_rest = (joint_speed < rest_joint_speed) & (root_speed < rest_root_speed)
            calm = torch.where(at_rest, calm + 1, torch.zeros_like(calm))
            new = (calm >= hold_steps) & ~done
            if new.any():
                height = robot.data.root_link_pos_w[:, 2]
                standing = (height >= max_height) | (_uprightness(robot) >= max_upright)
                keep = new & ~standing
                stats["captured"] += int(new.sum())
                stats["standing"] += int((new & standing).sum())
                kept["root_pos"].append((robot.data.root_link_pos_w - origins)[keep].clone())
                kept["root_quat"].append(robot.data.root_link_quat_w[keep].clone())
                kept["joint_pos"].append(robot.data.joint_pos[keep].clone())
                kept["motor_target"].append(target[keep].clone())
                total += int(keep.sum())
                done |= new
            if done.all():
                break
        stats["rounds"] += 1
        stats["dropped"] += n
        stats["not_at_rest"] += int((~done).sum())
        log(
            f"round {stats['rounds']}: {total}/{size} states "
            f"(this round: {int(done.sum())}/{n} at rest)"
        )
    stats["kept"] = total  # before trimming to `size`
    pool = {k: torch.cat(v)[:size].cpu() for k, v in kept.items()}
    pool["joint_names"] = list(robot.joint_names)
    pool["motor_names"] = list(term.target_names)
    pool["format"] = POOL_FORMAT
    pool["stats"] = stats
    return pool


# ----------------------------------------------------------------------------- loading
_CACHE: dict[tuple[str, str], dict] = {}


def load_start_pool(path: Path, device: str, joint_names: list[str]) -> dict:
    """Load (once per path and device) and check a pool file."""
    key = (str(Path(path).resolve()), str(device))
    if key in _CACHE:
        return _CACHE[key]
    if not Path(path).exists():
        raise FileNotFoundError(
            f"get-up start pool {path} not found. Generate it with\n"
            "  mjlab/.venv/bin/python -m humanoid_mjlab.scripts.make_getup_start_pool\n"
            "or point GETUP_START_POOL at an existing pool file."
        )
    raw = torch.load(path, map_location="cpu", weights_only=False)
    if raw.get("format") != POOL_FORMAT:
        raise ValueError(f"{path}: pool format {raw.get('format')}, expected {POOL_FORMAT}")
    if list(raw["joint_names"]) != list(joint_names):
        raise ValueError(f"{path}: joint order differs from the robot; regenerate the pool")
    pool = {k: raw[k].to(device) for k in ("root_pos", "root_quat", "joint_pos", "motor_target")}
    _CACHE[key] = pool
    return pool


# ----------------------------------------------------------------------------- reset event
def yaw_rotated(quat: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """World-frame yaw turn of (w, x, y, z) orientations: q' = q_yaw * q."""
    zero = torch.zeros_like(yaw)
    return quat_mul(quat_from_euler_xyz(zero, zero, yaw), quat)


def reset_from_start_pool(
    env,
    env_ids: torch.Tensor | None,
    xy_range: tuple[float, float] = (-0.2, 0.2),
    yaw_range: tuple[float, float] = (-math.pi, math.pi),
) -> None:
    """mjlab reset event: start each env from a random resting pool state.

    Turning a resting pose about the vertical axis or shifting it on the flat floor
    keeps it at rest, so yaw and xy are randomized; height, tilt and joints are not.
    """
    robot = env.scene["robot"]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    pool = load_start_pool(pool_file(), env.device, list(robot.joint_names))
    k = len(env_ids)
    pick = torch.randint(len(pool["joint_pos"]), (k,), device=env.device)

    pos = env.scene.env_origins[env_ids].clone()
    pos[:, :2] += torch.empty(k, 2, device=env.device).uniform_(*xy_range)
    pos[:, 2] += pool["root_pos"][pick, 2]
    yaw = torch.empty(k, device=env.device).uniform_(*yaw_range)
    quat = yaw_rotated(pool["root_quat"][pick], yaw)
    zero_twist = torch.zeros(k, 6, device=env.device)
    robot.write_root_state_to_sim(torch.cat([pos, quat, zero_twist], dim=1), env_ids=env_ids)

    joint_pos = pool["joint_pos"][pick]
    robot.write_joint_state_to_sim(joint_pos, torch.zeros_like(joint_pos), env_ids=env_ids)
