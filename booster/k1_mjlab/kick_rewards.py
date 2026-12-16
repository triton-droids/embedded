"""Kick-mode tracking rewards and terminations (paper Table III, Stage 2).

Stage 2 of arXiv 2609.38852 trains the kick environments on motion tracking
only: the shooting terms (ball to target, ball speed, ...) stay at weight 0.
The paper's nine tracking terms, all exp(-e^2 / sigma^2), with its weights
(the group scale 2x is applied in env_cfg):

  global root pos.        1.0   reference root vs robot root, world
  global root orient.     0.5   angle between the two root orientations
  relative body pos.      1.0   tracked bodies, reference moved onto the
  relative body orient.   1.0     robot's root (BeyondMimic's "relative")
  global body lin. vel.   1.0   tracked bodies, world
  global body ang. vel.   1.0
  global feet lin. vel.   1.0   both ankles, world
  strike joint null-space 1.0   see below
  strike leg null-space   1.0   see below

The paper gives no sigmas and no definitions beyond these names. The first
six are exactly BeyondMimic's terms (mjlab tasks/tracking), so they use
BeyondMimic's sigmas (0.3 m, 0.4 rad, 0.3 m, 0.4 rad, 1.0 m/s, 3.14 rad/s).
The two "strike" terms are our reading, flagged as such: the striking leg
tracked more tightly than the whole body, once in joint space (its six joint
angles, sigma 0.3 rad) and once in body space (its hip, knee and ankle
positions relative to the root, sigma 0.15 m).

Every function reads the clip playback from TaskModeCommand (kick.py) and is
gated to kick mode in env_cfg, so its value in loco mode does not matter.

Terminations: the paper does not list its training terminations. We use
BeyondMimic's (mjlab tracking): the root more than 0.25 m above or below the
reference, the root's tilt (gravity's z in the root frame) off by more than
0.8, a foot more than 0.25 m above or below the reference. Gated to kick mode.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.utils.lab_api.math import quat_apply_inverse, quat_error_magnitude

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

    from k1_mjlab.kick import TaskModeCommand

# (weight, sigma) per term, Table III weights.
TRACKING_TERMS = {
    "root_pos": (1.0, 0.3),
    "root_ori": (0.5, 0.4),
    "body_pos": (1.0, 0.3),
    "body_ori": (1.0, 0.4),
    "body_lin_vel": (1.0, 1.0),
    "body_ang_vel": (1.0, 3.14),
    "feet_lin_vel": (1.0, 1.0),
    "strike_joint": (1.0, 0.3),
    "strike_leg": (1.0, 0.15),
}


def _task(env: ManagerBasedRlEnv, command_name: str) -> TaskModeCommand:
    return env.command_manager.get_term(command_name)


def _robot(env: ManagerBasedRlEnv, task: TaskModeCommand):
    return env.scene[task.cfg.robot_name].data


def _exp(sq_error: torch.Tensor, std: float) -> torch.Tensor:
    return torch.exp(-sq_error / std**2)


def track_root_pos(env, std: float, command_name: str = "task") -> torch.Tensor:
    task = _task(env, command_name)
    err = task.ref_body_pos_w()[:, 0] - _robot(env, task).root_link_pos_w
    return _exp(err.square().sum(-1), std)


def track_root_ori(env, std: float, command_name: str = "task") -> torch.Tensor:
    task = _task(env, command_name)
    err = quat_error_magnitude(task.ref_body_quat_w()[:, 0], _robot(env, task).root_link_quat_w)
    return _exp(err.square(), std)


def track_body_pos(env, std: float, command_name: str = "task") -> torch.Tensor:
    task = _task(env, command_name)
    ref, _ = task.ref_body_relative()
    robot = _robot(env, task).body_link_pos_w[:, task.robot_body_ids]
    return _exp((ref - robot).square().sum(-1).mean(-1), std)


def track_body_ori(env, std: float, command_name: str = "task") -> torch.Tensor:
    task = _task(env, command_name)
    _, ref = task.ref_body_relative()
    robot = _robot(env, task).body_link_quat_w[:, task.robot_body_ids]
    return _exp(quat_error_magnitude(ref, robot).square().mean(-1), std)


def track_body_lin_vel(env, std: float, command_name: str = "task") -> torch.Tensor:
    task = _task(env, command_name)
    robot = _robot(env, task).body_link_lin_vel_w[:, task.robot_body_ids]
    return _exp((task.ref_body_vel_w() - robot).square().sum(-1).mean(-1), std)


def track_body_ang_vel(env, std: float, command_name: str = "task") -> torch.Tensor:
    task = _task(env, command_name)
    robot = _robot(env, task).body_link_ang_vel_w[:, task.robot_body_ids]
    return _exp((task.ref_body_vel_w(angular=True) - robot).square().sum(-1).mean(-1), std)


def track_feet_lin_vel(env, std: float, command_name: str = "task") -> torch.Tensor:
    task = _task(env, command_name)
    feet = task.clip.feet_body_ids
    robot = _robot(env, task).body_link_lin_vel_w[:, task.robot_body_ids[feet]]
    return _exp((task.ref_body_vel_w()[:, feet] - robot).square().sum(-1).mean(-1), std)


def track_strike_joint(env, std: float, command_name: str = "task") -> torch.Tensor:
    task = _task(env, command_name)
    ids = task.clip.strike_joint_ids
    err = task.ref_joint_pos()[:, ids] - _robot(env, task).joint_pos[:, ids]
    return _exp(err.square().mean(-1), std)


def track_strike_leg(env, std: float, command_name: str = "task") -> torch.Tensor:
    task = _task(env, command_name)
    ids = task.clip.strike_body_ids
    ref, _ = task.ref_body_relative()
    robot = _robot(env, task).body_link_pos_w[:, task.robot_body_ids[ids]]
    return _exp((ref[:, ids] - robot).square().sum(-1).mean(-1), std)


TRACKING_FUNCS = {
    "root_pos": track_root_pos,
    "root_ori": track_root_ori,
    "body_pos": track_body_pos,
    "body_ori": track_body_ori,
    "body_lin_vel": track_body_lin_vel,
    "body_ang_vel": track_body_ang_vel,
    "feet_lin_vel": track_feet_lin_vel,
    "strike_joint": track_strike_joint,
    "strike_leg": track_strike_leg,
}


# --- Terminations (gated to kick mode in env_cfg) ---------------------------


def bad_root_height(env, threshold: float = 0.25, command_name: str = "task") -> torch.Tensor:
    task = _task(env, command_name)
    err = task.ref_body_pos_w()[:, 0, 2] - _robot(env, task).root_link_pos_w[:, 2]
    return err.abs() > threshold


def bad_root_tilt(env, threshold: float = 0.8, command_name: str = "task") -> torch.Tensor:
    task = _task(env, command_name)
    robot = _robot(env, task)
    ref = quat_apply_inverse(task.ref_body_quat_w()[:, 0], robot.gravity_vec_w)
    return (ref[:, 2] - robot.projected_gravity_b[:, 2]).abs() > threshold


def bad_feet_height(env, threshold: float = 0.25, command_name: str = "task") -> torch.Tensor:
    task = _task(env, command_name)
    feet = task.clip.feet_body_ids
    ref, _ = task.ref_body_relative()
    robot = _robot(env, task).body_link_pos_w[:, task.robot_body_ids[feet]]
    return ((ref[:, feet, 2] - robot[..., 2]).abs() > threshold).any(-1)


def handoff_timeout(env, command_name: str = "task") -> torch.Tensor:
    """True once the clip ended ``handoff_window_s`` ago (a time-out: the
    value of the walking state it stops in is bootstrapped, not zeroed)."""
    task = _task(env, command_name)
    if task.cfg.handoff_window_s is None:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    steps = round(task.cfg.handoff_window_s / env.step_dt)
    # Terminations run before the command's update in a step, so the
    # counter is one behind the loco steps already taken (-1 = no handoff).
    return task.handoff_steps + 1 >= steps
