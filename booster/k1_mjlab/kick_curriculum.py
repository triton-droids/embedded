"""Speed curriculum for walk, stop, kick episodes.

The walking speed before a kick starts slow and opens up as the kicks
succeed: the walk's velocity ranges (env_cfg VX_RANGE, VY_RANGE, WZ_RANGE)
are scaled by the current level, one of SPEED_LEVELS. Every ``window``
started kicks the level is judged: if at most ``max_fail_rate`` of them
failed, the next level begins. A kick fails if its episode ends terminated
(not timed out) after the kick started: a fall or lost tracking during the
kick, or a fall in the walk after it. Falls in the walk before the kick are
Booster's walk, not the kick, and are not counted.

The level only goes up. Its state lives on the task mode command
(kick.TaskModeCommand: speed_level, level_kicks, level_fails), and is logged
as Curriculum/kick_speed/{level, fail_rate}.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

SPEED_LEVELS = (0.25, 0.5, 0.75, 1.0)


def set_speed_level(env: ManagerBasedRlEnv, task, twist, levels) -> None:
    """Scale the walk's velocity ranges to the task's current level."""
    f = levels[task.speed_level]
    vx, vy, wz = task.base_speed_ranges
    ranges = twist.cfg.ranges
    ranges.lin_vel_x = (vx[0] * f, vx[1] * f)
    ranges.lin_vel_y = (vy[0] * f, vy[1] * f)
    ranges.ang_vel_z = (wz[0] * f, wz[1] * f)


def kick_speed(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | slice,
    task_name: str = "task",
    command_name: str = "twist",
    levels: tuple[float, ...] = SPEED_LEVELS,
    window: int = 4000,
    max_fail_rate: float = 0.05,
) -> dict[str, torch.Tensor]:
    task = env.command_manager.get_term(task_name)
    twist = env.command_manager.get_term(command_name)
    if not hasattr(task, "base_speed_ranges"):  # first call: the full ranges
        r = twist.cfg.ranges
        task.base_speed_ranges = (r.lin_vel_x, r.lin_vel_y, r.ang_vel_z)
        task.last_fail_rate = float("nan")
        set_speed_level(env, task, twist, levels)

    # Outcomes of the episodes ending now (this runs before their reset).
    terminated = getattr(env, "reset_terminated", None)
    if terminated is not None:
        started = task.kick_started[env_ids]
        task.level_kicks += int(started.sum())
        task.level_fails += int((started & terminated[env_ids]).sum())

    if task.level_kicks >= window:
        task.last_fail_rate = task.level_fails / task.level_kicks
        task.level_kicks = task.level_fails = 0
        if task.last_fail_rate <= max_fail_rate and task.speed_level < len(levels) - 1:
            task.speed_level += 1
            set_speed_level(env, task, twist, levels)

    return {
        "level": torch.tensor(levels[task.speed_level]),
        "fail_rate": torch.tensor(task.last_fail_rate),
    }
