"""The observation and action of k1_walk.pt as mjlab terms.

mjlab normally builds an observation from many small terms (angular velocity,
gravity, joint angles, ...), and stacks history per term: ten angular
velocities, then ten gravity vectors, and so on. Booster's policy wants the
opposite layout: ten whole frames, oldest first, each frame holding all 69
values. So the whole frame is a single term here (``booster_frame``) with
``history_length=10``; stacking one term gives exactly Booster's layout.

The joint values inside a frame are in Booster's policy order (POLICY_JOINTS),
not mjlab's joint order (the XML order). Both functions below convert.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from k1_contract import (
    ACTION_FILTER,
    ACTION_SCALE,
    ARM_FIX_OFFSET,
    CLIP,
    DOF_VEL_SCALE,
    JOINTS,
    POLICY_JOINTS,
)
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv

FRAME_SIZE = 3 + 3 + 3 + 3 * len(POLICY_JOINTS)  # 69


def _policy_joint_ids(entity: Entity, device) -> torch.Tensor:
    """mjlab joint index of each policy joint, in policy order."""
    names = list(entity.joint_names)
    assert names == JOINTS, f"K1 joint order changed: {names}"
    return torch.tensor([names.index(n) for n in POLICY_JOINTS], device=device)


def booster_frame(env: ManagerBasedRlEnv, command_name: str = "twist") -> torch.Tensor:
    """One 69-value frame of k1_walk.pt's observation (k1_contract.py)."""
    robot: Entity = env.scene["robot"]
    ids = _policy_joint_ids(robot, env.device)
    data = robot.data
    command = env.command_manager.get_command(command_name)
    assert command is not None
    frame = torch.cat(
        [
            data.root_link_ang_vel_b,
            data.projected_gravity_b,
            command[:, :3],
            (data.joint_pos - data.default_joint_pos)[:, ids],
            data.joint_vel[:, ids] * DOF_VEL_SCALE,
            env.action_manager.get_term("joint_pos").raw_action,
        ],
        dim=1,
    )
    return frame.clamp(-CLIP, CLIP)


def trunk_height(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Trunk height above the (flat) ground, for the critic."""
    robot: Entity = env.scene["robot"]
    return robot.data.root_link_pos_w[:, 2:3]


@dataclass(kw_only=True)
class BoosterWalkActionCfg(ActionTermCfg):
    """k1_walk.pt's 20 actions, turned into targets for all 22 joints."""

    def build(self, env: ManagerBasedRlEnv) -> BoosterWalkAction:
        return BoosterWalkAction(self, env)


class BoosterWalkAction(ActionTerm):
    """target = default + 0.25 * action (policy order mapped to joints), with
    the right-elbow offset, then low-pass filtered once per policy step.

    The two head joints get no action: their target stays the default pose,
    held by their PD gains, as on the robot.
    """

    cfg: BoosterWalkActionCfg
    _entity: Entity

    def __init__(self, cfg: BoosterWalkActionCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg=cfg, env=env)
        self._ids = _policy_joint_ids(self._entity, self.device)
        self._elbow = JOINTS.index("right_elbow_pitch_joint")
        n = len(POLICY_JOINTS)
        self._raw = torch.zeros(self.num_envs, n, device=self.device)
        default = self._entity.data.default_joint_pos
        self._filtered = default.clone()

    @property
    def action_dim(self) -> int:
        return len(POLICY_JOINTS)

    @property
    def raw_action(self) -> torch.Tensor:
        return self._raw

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw[:] = actions.clamp(-CLIP, CLIP)
        offset = torch.zeros_like(self._filtered)
        offset[:, self._ids] = self._raw * ACTION_SCALE
        offset[:, self._elbow] -= ARM_FIX_OFFSET * ACTION_SCALE
        target = self._entity.data.default_joint_pos + offset
        self._filtered += ACTION_FILTER * (target - self._filtered)

    def apply_actions(self) -> None:
        self._entity.set_joint_position_target(self._filtered)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self._raw[env_ids] = 0.0
        self._filtered[env_ids] = self._entity.data.default_joint_pos[env_ids]


# --- Rewards borrowed from Booster's booster_gym (envs/t1.py, T1 walking).
# Each is a cost (positive value, negative weight) unless said otherwise. Their
# targets are calibrated to Booster's K1 walk in env_cfg.py (reward_audit).


def _foot_ids(robot: Entity, foot_bodies: tuple[str, ...]) -> list[int]:
    ids, names = robot.find_bodies(foot_bodies, preserve_order=True)
    assert tuple(names) == tuple(foot_bodies), names
    return list(ids)


def _roll_yaw(quat_wxyz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    w, x, y, z = quat_wxyz.unbind(-1)
    roll = torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, yaw


def _wrap(angle: torch.Tensor) -> torch.Tensor:
    return torch.remainder(angle + torch.pi, 2 * torch.pi) - torch.pi


def trunk_height_l2(env: ManagerBasedRlEnv, target: float) -> torch.Tensor:
    """(trunk height - target)^2: neither crouch nor stand up straight."""
    robot: Entity = env.scene["robot"]
    return torch.square(robot.data.root_link_pos_w[:, 2] - target)


def lin_vel_z_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Vertical trunk velocity squared: no bouncing."""
    robot: Entity = env.scene["robot"]
    return torch.square(robot.data.root_link_lin_vel_w[:, 2])


def torque_tiredness(env: ManagerBasedRlEnv, effort_limit: torch.Tensor) -> torch.Tensor:
    """sum (torque / limit)^2, each joint capped at 1: stay away from the limits."""
    robot: Entity = env.scene["robot"]
    ratio = robot.data.qfrc_actuator / effort_limit.to(env.device)
    return torch.square(ratio).clamp(max=1.0).sum(dim=1)


def positive_power(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Mechanical power the motors put in, sum max(torque * velocity, 0) (W)."""
    robot: Entity = env.scene["robot"]
    return (robot.data.qfrc_actuator * robot.data.joint_vel).clamp(min=0.0).sum(dim=1)


def feet_distance(env: ManagerBasedRlEnv, foot_bodies: tuple[str, ...], min_distance: float) -> torch.Tensor:
    """How much closer than ``min_distance`` the feet are sideways (trunk-yaw
    frame), capped at 0.1 m: do not cross or clip the feet."""
    robot: Entity = env.scene["robot"]
    ids = _foot_ids(robot, foot_bodies)
    left, right = robot.data.body_link_pos_w[:, ids[0], :2], robot.data.body_link_pos_w[:, ids[1], :2]
    _, yaw = _roll_yaw(robot.data.root_link_quat_w)
    delta = left - right
    lateral = (-torch.sin(yaw) * delta[:, 0] + torch.cos(yaw) * delta[:, 1]).abs()
    return (min_distance - lateral).clamp(min=0.0, max=0.1)


def feet_roll_l2(env: ManagerBasedRlEnv, foot_bodies: tuple[str, ...]) -> torch.Tensor:
    """Sum of foot roll angles squared: keep the soles flat sideways."""
    robot: Entity = env.scene["robot"]
    roll, _ = _roll_yaw(robot.data.body_link_quat_w[:, _foot_ids(robot, foot_bodies)])
    return torch.square(roll).sum(dim=1)


def feet_yaw_diff_l2(env: ManagerBasedRlEnv, foot_bodies: tuple[str, ...]) -> torch.Tensor:
    """(right foot yaw - left foot yaw)^2: feet point the same way."""
    robot: Entity = env.scene["robot"]
    _, yaw = _roll_yaw(robot.data.body_link_quat_w[:, _foot_ids(robot, foot_bodies)])
    return torch.square(_wrap(yaw[:, 1] - yaw[:, 0]))
