"""Vectorized GPU LIPM / Divergent Component of Motion (DCM) rewards.

Translates the analytical linear inverted pendulum physics from the ROS 2
LIPM MPC controller (`lipm_mpc.py`) into batched PyTorch operations with zero
runtime optimizer (lsq_linear / QP) overhead, keeping 4096-env GPU throughput
intact.

All spatial calculations assume the mjlab root frame (+X forward, +Y left, +Z up).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from humanoid_mjlab.gait import (
    GAIT_CYCLE_PERIOD_S,
    GAIT_STANCE_FRACTION,
    left_support_weight,
    support_schedule,
    swing_progress,
)

STEP_PERIOD_S = GAIT_CYCLE_PERIOD_S / 2.0


@dataclass(frozen=True)
class LipmDcmConfig:
    gravity: float = 9.81
    com_height: float = 0.64
    step_period: float = STEP_PERIOD_S
    capture_gain: float = 1.0
    nominal_stance_width: float = 0.22
    force_threshold: float = 20.0
    capture_std: float = 0.14
    foothold_std: float = 0.10


def lipm_omega(com_height: float = 0.64, gravity: float = 9.81) -> float:
    """Return LIPM natural frequency omega = sqrt(g / z_c) [rad/s]."""
    if com_height <= 0.0 or gravity <= 0.0:
        raise ValueError("com_height and gravity must be positive")
    return math.sqrt(gravity / com_height)


def root_yaw_wxyz(quat_wxyz: torch.Tensor) -> torch.Tensor:
    """Extract heading yaw [rad] from wxyz quaternions of shape (..., 4)."""
    w, x, y, z = quat_wxyz.unbind(dim=-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def world_to_heading_xy(vec_xy: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """Rotate horizontal world vectors (..., 2) into heading frame (+X fwd, +Y left)."""
    c = torch.cos(yaw)
    s = torch.sin(yaw)
    vx, vy = vec_xy.unbind(dim=-1)
    return torch.stack((c * vx + s * vy, -s * vx + c * vy), dim=-1)


def instantaneous_dcm(
    com_pos_xy: torch.Tensor, com_vel_xy: torch.Tensor, omega: float
) -> torch.Tensor:
    """Compute instantaneous DCM / capture point xi = c + c_dot / omega."""
    return com_pos_xy + com_vel_xy / omega


def desired_capture_offset(
    cmd_vel_xy: torch.Tensor,
    actual_vel_xy: torch.Tensor,
    omega: float,
    step_period: float = STEP_PERIOD_S,
    capture_gain: float = 1.0,
) -> torch.Tensor:
    """Desired foothold offset relative to CoM in heading frame:

        p* = 0.5 * v_cmd * T + (k_dcm / omega) * (v_actual - v_cmd)

    Reduces to the exact zero-step capture point `v_actual / omega` when `v_cmd == 0`,
    and to symmetric Raibert stepping `0.5 * v_cmd * T` when tracking `v_cmd`.
    """
    return 0.5 * step_period * cmd_vel_xy + (capture_gain / omega) * (
        actual_vel_xy - cmd_vel_xy
    )


def _foot_state(env, sensor_name: str, force_threshold: float):
    robot = env.scene["robot"]
    sensor = env.scene[sensor_name]
    data = robot.data

    yaw = root_yaw_wxyz(data.root_link_quat_w)
    root_xy = data.root_link_pos_w[:, :2]
    site_idx = [robot.site_names.index(f"{side}_foot") for side in ("left", "right")]
    foot_xy_w = data.site_pos_w[:, site_idx, :2]
    feet_h = world_to_heading_xy(foot_xy_w - root_xy.unsqueeze(1), yaw.unsqueeze(1))

    force = sensor.data.force
    if force is not None:
        order = [sensor.primary_names.index(f"{side}_foot_link") for side in ("left", "right")]
        loaded = force[:, order, 2].abs() > force_threshold
    else:
        found = sensor.data.found
        order = [sensor.primary_names.index(f"{side}_foot_link") for side in ("left", "right")]
        loaded = found[:, order] > 0
    return data.root_link_lin_vel_b[:, :2], feet_h, loaded


def _schedule(env, command_name: str):
    command = env.command_manager.get_command(command_name)
    phase = env.command_manager.get_term(command_name).gait_phase
    moving = command.abs().sum(dim=-1) > 0.0
    return command, phase, moving, support_schedule(phase, moving)


def lipm_dcm_capture(
    env,
    sensor_name: str = "feet_ground_contact",
    command_name: str = "twist",
    com_height: float = 0.64,
    capture_std: float = 0.14,
    force_threshold: float = 20.0,
) -> torch.Tensor:
    """Scheduled stance capture target, blended through double support.

    Root position/velocity approximate the CoM. A score is awarded only when
    measured loading matches the planned support, including during standing.
    """
    omega = lipm_omega(com_height)
    vel_b, feet_h, loaded = _foot_state(env, sensor_name, force_threshold)
    cmd, phase, moving, expected = _schedule(env, command_name)
    xi_rel = vel_b / omega
    mid_feet = feet_h.mean(dim=1)

    # Targets associated with each stance foot, using the common step interval.
    sagittal = STEP_PERIOD_S / (2.0 * math.sinh(0.5 * omega * STEP_PERIOD_S))
    target_x = feet_h[:, :, 0] + sagittal * cmd[:, :1]
    target_y = 0.5 * feet_h[:, :, 1] + 0.5 * STEP_PERIOD_S * cmd[:, 1:2]
    targets = torch.stack((target_x, target_y), dim=-1)
    left_weight = left_support_weight(phase).unsqueeze(-1)
    target = left_weight * targets[:, 0] + (1.0 - left_weight) * targets[:, 1]
    target = torch.where(moving.unsqueeze(-1), target, mid_feet)
    score = torch.exp(-(xi_rel - target).square().sum(dim=-1) / capture_std**2)
    return torch.where((loaded == expected).all(dim=-1), score, torch.zeros_like(score))


class _SwingPlan:
    """Per-environment lift-off/landing XY, latched in world coordinates.

    Stored on the environment, never globally: vectorized resets, stopped commands
    and skipped/restarted phases invalidate the affected feet independently.
    """

    def __init__(self, feet_xy: torch.Tensor):
        self.start = feet_xy.clone()
        self.landing = feet_xy.clone()
        self.active = torch.zeros(feet_xy.shape[:2], dtype=torch.bool, device=feet_xy.device)
        self.progress = torch.zeros_like(self.active, dtype=feet_xy.dtype)
        self.episode_step = None


def scheduled_foothold_targets(
    env,
    command_name: str = "twist",
    com_height: float = 0.64,
    capture_gain: float = 1.0,
    nominal_stance_width: float = 0.22,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return world XY trajectory, per-foot progress and scheduled swing mask.

    Latch the LIPM landing target at lift-off. Predict commanded body translation
    over the remaining swing, then add the capture/stance-width offset. Smoothstep
    connects the measured lift-off position to that fixed landing point. Vertical
    clearance remains the responsibility of the existing clearance rewards.
    """
    cmd, phase, moving, expected = _schedule(env, command_name)
    robot = env.scene["robot"]
    data = robot.data
    indices = [robot.site_names.index(f"{side}_foot") for side in ("left", "right")]
    feet_xy = data.site_pos_w[:, indices, :2]
    progress = swing_progress(phase)
    swing = ~expected
    key = "_lipm_swing_plans"
    plans = getattr(env, key, None)
    if plans is None:
        plans = {}
        setattr(env, key, plans)
    # Separate plans for independently configured reward terms.
    plan_key = (command_name, com_height, capture_gain, nominal_stance_width)
    if plan_key not in plans:
        plans[plan_key] = _SwingPlan(feet_xy)
    plan = plans[plan_key]
    restart = progress < plan.progress
    episode_step = getattr(env, "episode_length_buf", None)
    if episode_step is not None and plan.episode_step is not None:
        restart = restart | (episode_step < plan.episode_step).unsqueeze(-1)
    begin = swing & (~plan.active | restart)

    offset = desired_capture_offset(
        cmd[:, :2], data.root_link_lin_vel_b[:, :2], lipm_omega(com_height),
        step_period=STEP_PERIOD_S, capture_gain=capture_gain,
    )
    remaining = (1.0 - progress) * (1.0 - GAIT_STANCE_FRACTION) * GAIT_CYCLE_PERIOD_S
    local = offset.unsqueeze(1) + remaining.unsqueeze(-1) * cmd[:, None, :2]
    side = feet_xy.new_tensor([1.0, -1.0])
    local[:, :, 1] += side * (0.5 * nominal_stance_width)
    yaw = root_yaw_wxyz(data.root_link_quat_w).unsqueeze(-1)
    c, s = torch.cos(yaw), torch.sin(yaw)
    world_offset = torch.stack(
        (c * local[:, :, 0] - s * local[:, :, 1],
         s * local[:, :, 0] + c * local[:, :, 1]), dim=-1,
    )
    landing = data.root_link_pos_w[:, None, :2] + world_offset
    plan.start = torch.where(begin.unsqueeze(-1), feet_xy, plan.start)
    plan.landing = torch.where(begin.unsqueeze(-1), landing, plan.landing)
    plan.active = swing.clone()
    plan.progress = progress.clone()
    if episode_step is not None:
        plan.episode_step = episode_step.clone()
    blend = progress.square() * (3.0 - 2.0 * progress)
    target = torch.lerp(plan.start, plan.landing, blend.unsqueeze(-1))
    return torch.where(swing.unsqueeze(-1), target, feet_xy), progress, swing


def lipm_swing_foothold(
    env,
    sensor_name: str = "feet_ground_contact",
    command_name: str = "twist",
    com_height: float = 0.64,
    capture_gain: float = 1.0,
    nominal_stance_width: float = 0.22,
    foothold_std: float = 0.12,
    force_threshold: float = 20.0,
) -> torch.Tensor:
    """Track the scheduled XY swing; emphasize placement near touchdown.

    Incorrect contact states never earn this reward. Standing and scheduled
    double support have no swing target; the capture reward handles those phases.
    """
    target, progress, swing = scheduled_foothold_targets(
        env, command_name, com_height, capture_gain, nominal_stance_width,
    )
    _, _, loaded = _foot_state(env, sensor_name, force_threshold)
    robot = env.scene["robot"]
    indices = [robot.site_names.index(f"{side}_foot") for side in ("left", "right")]
    feet_xy = robot.data.site_pos_w[:, indices, :2]
    score = torch.exp(-(feet_xy - target).square().sum(dim=-1) / foothold_std**2)
    per_foot = score * progress.square() * swing
    correct_support = (loaded == ~swing).all(dim=-1)
    return torch.where(correct_support, per_foot.sum(dim=-1), torch.zeros_like(score[:, 0]))
