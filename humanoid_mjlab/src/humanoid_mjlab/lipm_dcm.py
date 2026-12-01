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


@dataclass(frozen=True)
class LipmDcmConfig:
    gravity: float = 9.81
    com_height: float = 0.64
    step_period: float = 0.50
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
    step_period: float = 0.50,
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


def lipm_dcm_capture(
    env,
    sensor_name: str = "feet_ground_contact",
    command_name: str = "twist",
    com_height: float = 0.64,
    step_period: float = 0.50,
    capture_std: float = 0.14,
    force_threshold: float = 20.0,
    command_threshold: float = 0.05,
) -> torch.Tensor:
    """Reward keeping the LIPM DCM within the feasible stance capture region.

    - Standing command with both feet loaded: keeps the zero-step capture point
      near the midpoint of both soles.
    - Single support while walking: keeps the sagittal DCM aligned with the
      periodic LIPM mid-step offset over the stance foot and prevents lateral
      overshoot away from the stance-to-midline corridor.
    """
    omega = lipm_omega(com_height)
    vel_b, feet_h, loaded = _foot_state(env, sensor_name, force_threshold)
    cmd = env.command_manager.get_command(command_name)
    cmd_xy = cmd[:, :2]
    xi_rel = vel_b / omega  # CoM xy is ~0 in root heading frame

    # Double support / standing target: midpoint between left and right soles.
    mid_feet = 0.5 * (feet_h[:, 0] + feet_h[:, 1])
    stand_err2 = (xi_rel - mid_feet).square().sum(dim=-1)
    stand_score = torch.exp(-stand_err2 / (capture_std**2))

    # Single support target relative to the loaded stance foot.
    left_stance = loaded[:, 0] & ~loaded[:, 1]
    right_stance = ~loaded[:, 0] & loaded[:, 1]
    single_support = left_stance | right_stance
    stance_foot = torch.where(left_stance.unsqueeze(-1), feet_h[:, 0], feet_h[:, 1])

    # Periodic mid-step sagittal DCM ahead of stance foot: v * T / (2 * sinh(omega * T / 2)).
    sagittal_mid_offset = step_period / (2.0 * math.sinh(0.5 * omega * step_period))
    desired_rel_x = stance_foot[:, 0] + sagittal_mid_offset * cmd_xy[:, 0]
    # Laterally, keep the DCM between the stance foot and the torso midline.
    desired_rel_y = 0.5 * stance_foot[:, 1] + (step_period * 0.5) * cmd_xy[:, 1]
    desired_xi = torch.stack((desired_rel_x, desired_rel_y), dim=-1)
    ss_err2 = (xi_rel - desired_xi).square().sum(dim=-1)
    ss_score = torch.exp(-ss_err2 / (capture_std**2))

    cmd_mag = torch.norm(cmd[:, :2], dim=-1) + torch.abs(cmd[:, 2])
    is_standing = (cmd_mag <= command_threshold) & loaded[:, 0] & loaded[:, 1]
    return torch.where(
        is_standing,
        stand_score,
        torch.where(single_support, ss_score, torch.zeros_like(ss_score)),
    )


def lipm_swing_foothold(
    env,
    sensor_name: str = "feet_ground_contact",
    command_name: str = "twist",
    com_height: float = 0.64,
    step_period: float = 0.50,
    capture_gain: float = 1.0,
    nominal_stance_width: float = 0.22,
    foothold_std: float = 0.12,
    force_threshold: float = 20.0,
    command_threshold: float = 0.05,
) -> torch.Tensor:
    """Guide the swing foot toward the capture-feasible LIPM foothold during SS."""
    omega = lipm_omega(com_height)
    vel_b, feet_h, loaded = _foot_state(env, sensor_name, force_threshold)
    cmd = env.command_manager.get_command(command_name)
    cmd_xy = cmd[:, :2]

    left_stance = loaded[:, 0] & ~loaded[:, 1]
    right_stance = ~loaded[:, 0] & loaded[:, 1]
    single_support = left_stance | right_stance

    swing_foot = torch.where(left_stance.unsqueeze(-1), feet_h[:, 1], feet_h[:, 0])
    # In +Y left frame, right swing sits at -w/2 and left swing at +w/2.
    lateral_sign = torch.where(left_stance, -1.0, 1.0)
    target_offset = desired_capture_offset(
        cmd_xy, vel_b, omega, step_period=step_period, capture_gain=capture_gain
    )
    target_xy = torch.stack(
        (
            target_offset[:, 0],
            target_offset[:, 1] + lateral_sign * (0.5 * nominal_stance_width),
        ),
        dim=-1,
    )
    err2 = (swing_foot - target_xy).square().sum(dim=-1)
    score = torch.exp(-err2 / (foothold_std**2))

    cmd_mag = torch.norm(cmd[:, :2], dim=-1) + torch.abs(cmd[:, 2])
    active = single_support & (cmd_mag > command_threshold)
    return torch.where(active, score, torch.zeros_like(score))
