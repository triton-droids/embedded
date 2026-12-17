"""Speed curriculum for walk, stop, kick episodes.

The walk before a kick goes from slow and straight to fast and turning. The
velocity command's three numbers (vx, vy, wz) always span the walk's full
ranges (env_cfg VX_RANGE, VY_RANGE, WZ_RANGE); what the level changes is how
they are distributed in them. Each number is drawn as

    sign * u**p * limit,   u uniform in [0, 1]

(sign: + or - in proportion to the two sides of its range; limit: that side's
end). p > 1 piles the draws up near 0 (slow), p = 1 is uniform, p < 1 piles
them up near the limit (fast); the mean magnitude is limit / (p + 1). SPEED_LEVELS
gives p for the linear speeds (vx, vy) and for the turn rate (wz) at each
level; turning is off (wz = 0) at the first level.

To keep what earlier levels taught, a share (REPLAY) of each level's episodes
draws its command at an earlier level, picked uniformly. Before every level
comes the standing kick (kick_v1's training): at every level a share
(STANDING) of the episodes stands still (command 0) until the kick, so the
kick from standing is not bent towards the one from walking.

Every ``window`` started kicks the level is judged: if at most
``max_fail_rate`` of them failed, the next level begins. A kick fails if its
episode ends terminated (not timed out) after the kick started: a fall or
lost tracking during the kick, or a fall in the walk after it. Falls in the
walk before the kick are Booster's walk, not the kick, and are not counted.

The level only goes up. Its state lives on the task mode command
(kick.TaskModeCommand: speed_level, level_kicks, level_fails), and is logged
as Curriculum/kick_speed/{level, fail_rate}.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

# (p for vx and vy, p for wz or None: no turning), slow and straight first.
SPEED_LEVELS = (
    (4.0, None),  # mean |v| 20% of the limit, no turning
    (2.0, 4.0),   # 33%, turning 20%
    (1.0, 2.0),   # uniform, turning 33%
    (0.5, 1.0),   # 67%, turning uniform
    (0.5, 0.5),   # 67%, turning 67%: fast and turning
)
REPLAY = 0.3  # share of commands drawn at an earlier level
STANDING = 0.2  # share of episodes standing still (command 0) until the kick


def _draw(lo: float, hi: float, p: torch.Tensor) -> torch.Tensor:
    """sign * u**p * limit for each p (see the module docstring)."""
    n, dev = len(p), p.device
    span = hi - lo
    positive = torch.rand(n, device=dev) < (hi / span if span > 0 else 1.0)
    magnitude = torch.rand(n, device=dev) ** p
    return torch.where(positive, magnitude * hi, magnitude * lo)


def sample_walk_commands(task, n: int) -> torch.Tensor:
    """n velocity commands (vx, vy, wz) at the task's speed level."""
    dev = task.device
    twist = task._env.command_manager.get_term(task.cfg.velocity_command_name)
    ranges = twist.cfg.ranges
    level = torch.full((n,), task.speed_level, dtype=torch.long, device=dev)
    if task.speed_level > 0:  # replay: some commands from an earlier level
        replay = torch.rand(n, device=dev) < REPLAY
        earlier = torch.randint(0, task.speed_level, (n,), device=dev)
        level = torch.where(replay, earlier, level)
    p_lin = torch.tensor([lv[0] for lv in SPEED_LEVELS], device=dev)[level]
    p_turn = torch.tensor([lv[1] or 1.0 for lv in SPEED_LEVELS], device=dev)[level]
    turning = torch.tensor([lv[1] is not None for lv in SPEED_LEVELS], device=dev)[level]
    cmd = torch.stack([
        _draw(*ranges.lin_vel_x, p_lin),
        _draw(*ranges.lin_vel_y, p_lin),
        _draw(*ranges.ang_vel_z, p_turn) * turning,
    ], dim=1)
    standing = torch.rand(n, device=dev) < STANDING
    return cmd * ~standing.unsqueeze(1)


def kick_speed(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | slice,
    task_name: str = "task",
    window: int = 4000,
    max_fail_rate: float = 0.05,
) -> dict[str, torch.Tensor]:
    task = env.command_manager.get_term(task_name)
    if not hasattr(task, "last_fail_rate"):
        task.last_fail_rate = float("nan")

    # Outcomes of the episodes ending now (this runs before their reset).
    terminated = getattr(env, "reset_terminated", None)
    if terminated is not None:
        started = task.kick_started[env_ids]
        task.level_kicks += int(started.sum())
        task.level_fails += int((started & terminated[env_ids]).sum())

    if task.level_kicks >= window:
        task.last_fail_rate = task.level_fails / task.level_kicks
        task.level_kicks = task.level_fails = 0
        if task.last_fail_rate <= max_fail_rate and task.speed_level < len(SPEED_LEVELS) - 1:
            task.speed_level += 1

    return {
        "level": torch.tensor(float(task.speed_level)),
        "fail_rate": torch.tensor(task.last_fail_rate),
    }
