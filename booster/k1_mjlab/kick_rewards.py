"""Kick-mode rewards and terminations (paper Table III, Stages 2 and 3).

Stage 2 of arXiv 2609.38852 trains the kick environments on motion tracking
only: the shooting terms (ball to target, ball speed, ...) stay at weight 0.
Stage 3 adds the shooting terms (further below), ramped up from 0.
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
from mjlab.utils.lab_api.math import (
    quat_apply,
    quat_apply_inverse,
    quat_error_magnitude,
)

from k1_mjlab.ball import BALL_CONTACT_SENSOR
from k1_mjlab.kick_clip import ANKLE_TO_TOE, STRIKE_FOOT_BODY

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


# --- Shooting (paper Stage 3; gated to kick mode in env_cfg) ----------------
#
# The paper lists its shooting terms by name and weight only (Table III); the
# definitions below are ours. Five of its eleven terms (the user's choice):
#
#   ball to target       20  after the touch: exp(-|target - ball|^2 / sigma^2),
#                            sigma 2.5 m (the target is 5 m out, so the ball
#                            earns more the further it rolls the right way)
#   ball velocity        10  after the touch: the ball's speed towards the
#                            target, clipped to [0, max_speed], / max_speed
#   predicted to target   5  after the touch: where the ball will roll if it
#                            keeps its direction and slows at ROLL_DECEL;
#                            exp(-d^2 / sigma^2), d the closest that path
#                            comes to the target (the success metric, early)
#   contact orientation   4  while the robot touches the ball: cosine between
#                            the strike foot's horizontal velocity and the
#                            ball-to-target direction, clipped at 0
#   ball proximity        2  before the touch, from PROXIMITY_LEAD steps
#                            before the clip's strike: exp(-|toe - ball|^2 /
#                            sigma^2), sigma 0.15 m (the toe as in kick_clip)
#
# Weights are the paper's, times the shooting group scale 0.5 (env_cfg), and
# ramp up from 0 (shooting_ramp). "After the touch" uses ball_touched, which
# the command updates after the reward is computed, so it starts one step
# after the first contact.

# name: (weight, params)
SHOOTING_TERMS = {
    "ball_to_target": (20.0, {"std": 2.5}),
    "ball_velocity": (10.0, {"max_speed": 4.0}),
    "predicted_to_target": (5.0, {"std": 1.0}),
    "contact_orientation": (4.0, {}),
    "ball_proximity": (2.0, {"std": 0.15}),
}
# Rolling slow-down of the simulated ball on the floor (m/s^2), as one
# constant. Measured (2026-12-20, mjlab's model, ball rolling without slip):
# from 1 / 2 / 3 m/s it rolls 3.2 / 8.8 / 18.3 m, i.e. v^2 / (2 s) = 0.16 /
# 0.23 / 0.25. 0.22 fits a 2 m/s ball; a ball that leaves the foot sliding
# rolls about 40% less than this predicts until it grips (v -> 5/7 v).
ROLL_DECEL = 0.22
PROXIMITY_LEAD = 15  # policy steps (0.3 s) before the clip's strike frame
MIN_BALL_SPEED = 0.05  # m/s; slower counts as not moving (no direction)


def _to_target(task: TaskModeCommand) -> tuple[torch.Tensor, torch.Tensor]:
    """Horizontal vector from the ball to the target, and its unit vector."""
    delta = (task.target_w - task.ball_position())[:, :2]
    return delta, delta / delta.norm(dim=-1, keepdim=True).clamp(min=1e-6)


def shoot_ball_to_target(env, std: float, command_name: str = "task") -> torch.Tensor:
    task = _task(env, command_name)
    delta, _ = _to_target(task)
    return task.ball_touched * _exp(delta.square().sum(-1), std)


def shoot_ball_velocity(env, max_speed: float, command_name: str = "task") -> torch.Tensor:
    task = _task(env, command_name)
    _, unit = _to_target(task)
    toward = (task.ball_velocity()[:, :2] * unit).sum(-1)
    return task.ball_touched * toward.clamp(0.0, max_speed) / max_speed


def predicted_miss(ball: torch.Tensor, vel: torch.Tensor, target: torch.Tensor,
                   decel: float = ROLL_DECEL) -> torch.Tensor:
    """Closest the ball's predicted path comes to the target (horizontal).

    The path: straight on along vel, for vel^2 / (2 decel) metres, then the
    ball stops. A ball slower than MIN_BALL_SPEED stays where it is.
    """
    ball, vel, target = ball[:, :2], vel[:, :2], target[:, :2]
    speed = vel.norm(dim=-1)
    unit = vel / speed.unsqueeze(-1).clamp(min=MIN_BALL_SPEED)
    length = torch.where(speed > MIN_BALL_SPEED, speed.square() / (2 * decel), 0.0)
    along = ((target - ball) * unit).sum(-1).clamp(min=0.0)
    along = torch.minimum(along, length)
    return (target - (ball + along.unsqueeze(-1) * unit)).norm(dim=-1)


def shoot_predicted_to_target(env, std: float, command_name: str = "task") -> torch.Tensor:
    task = _task(env, command_name)
    miss = predicted_miss(task.ball_position(), task.ball_velocity(), task.target_w)
    return task.ball_touched * _exp(miss.square(), std)


def _strike_foot(env, task: TaskModeCommand) -> int:
    robot = env.scene[task.cfg.robot_name]
    return robot.body_names.index(STRIKE_FOOT_BODY[task.clip.foot])


def shoot_contact_orientation(env, command_name: str = "task") -> torch.Tensor:
    task = _task(env, command_name)
    sensor = env.scene[BALL_CONTACT_SENSOR]
    contact = sensor.data.force_history.norm(dim=-1).amax(dim=(1, 2)) > 0.0
    foot_vel = _robot(env, task).body_link_lin_vel_w[:, _strike_foot(env, task), :2]
    foot_dir = foot_vel / foot_vel.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    _, unit = _to_target(task)
    return contact * (foot_dir * unit).sum(-1).clamp(min=0.0)


def shoot_ball_proximity(env, std: float, command_name: str = "task") -> torch.Tensor:
    task = _task(env, command_name)
    robot = _robot(env, task)
    foot = _strike_foot(env, task)
    toe = robot.body_link_pos_w[:, foot] + quat_apply(
        robot.body_link_quat_w[:, foot],
        torch.tensor([ANKLE_TO_TOE, 0.0, 0.0], device=env.device).expand(env.num_envs, 3),
    )
    near = (toe - task.ball_position()).square().sum(-1)
    window = task.clip_t >= task.clip.strike_frame - PROXIMITY_LEAD
    return (window & ~task.ball_touched) * _exp(near, std)


SHOOTING_FUNCS = {
    "ball_to_target": shoot_ball_to_target,
    "ball_velocity": shoot_ball_velocity,
    "predicted_to_target": shoot_predicted_to_target,
    "contact_orientation": shoot_contact_orientation,
    "ball_proximity": shoot_ball_proximity,
}


class shooting_ramp:
    """Curriculum: the shooting terms' weights grow linearly from 0 to their
    full value over ``ramp_steps`` env steps (common_step_counter; one PPO
    iteration is num_steps_per_env of them), as the paper's Stage 3."""

    def __init__(self, cfg, env):
        self.terms = {name: env.reward_manager.get_term_cfg(name) for name in cfg.params["weights"]}

    def __call__(self, env, env_ids, weights: dict[str, float], ramp_steps: int):
        del env_ids
        scale = min(1.0, env.common_step_counter / ramp_steps)
        for name, term in self.terms.items():
            term.weight = weights[name] * scale
        return {"scale": torch.tensor(scale)}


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
