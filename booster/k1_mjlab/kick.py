"""Task mode and the kick observations, gated by it (arXiv 2609.38852's design).

Every env is in one mode: walk (loco) or kick. The mode decides two things:

1. Observations. The kick observations exist in every step and keep their
   width, but are multiplied by ``is_kick``: in loco mode they are exactly 0.
   The walk observation (Booster's 690 numbers) is on in both modes. The paper
   zeros it in kick mode; we keep it so a kick starts from a robot that can
   still stand and walk.
2. Rewards (phase 2): every reward term is multiplied by the indicator of the
   mode it was written for, a hard 0 in the other mode.

Kick observations (no history; the reference is given at FUTURE_FRAMES, i.e.
now and 0.1, 0.2, 0.3 s ahead, so the policy sees the swing coming; past the
clip's end the last frame repeats):

  actor  (KICK_ACTOR_DIM = 129)
    ref_joint_pos   20 x 4  reference joint position minus default, policy
                            order, at each of FUTURE_FRAMES
    ref_ori_b        6 x 4  reference root orientation seen from the robot's
                            root (first two columns of the rotation matrix),
                            at each of FUTURE_FRAMES
    ref_joint_vel   20      reference joint velocity now, x 0.1 (Booster's scale)
    ball_pos_b       3      ball position in the robot's root frame
    aim              2      aim angle / 45 deg, and a reserved 0 (as the paper)
  critic (KICK_CRITIC_DIM = 138): the actor's 129, plus what only the
    simulator knows exactly
    ball_vel_b       3  ball velocity in the robot's root frame
    target_pos_b     2  target position, horizontal, in the robot's root frame
    ref_pos_b        3  reference root position seen from the robot's root
    progress         1  time into the kick clip / clip length. Critic only:
                        the returns depend on how much of the clip is left,
                        while the actor reads the timing from the future
                        frames (DeepMimic and ASAP give a phase because they
                        give no reference frames).
  mode (MODE_DIM = 2): one-hot [loco, kick], in both modes, never gated

In kick mode the walk frame's velocity command is set to 0: the robot is not
asked to walk while it kicks.

Phase 1 (now): the mode, the gating and the widths are real; the kick content
buffers stay 0 because there is no ball and no kick clip yet, and
``kick_probability`` is 0, so every env walks. Phase 2 fills the buffers from a
ball entity and a retargeted K1 kick clip.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from k1_contract import POLICY_JOINTS
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

AIM_REF = math.radians(45.0)  # aim angle that maps to 1.0, as in the paper
FUTURE_FRAMES = (0, 5, 10, 15)  # policy steps ahead (50 Hz): 0, 0.1, 0.2, 0.3 s

# (name, width) in the order they are concatenated. The tests and the gated
# network read the widths from here.
KICK_ACTOR_TERMS = (
    ("ref_joint_pos", len(POLICY_JOINTS) * len(FUTURE_FRAMES)),
    ("ref_ori_b", 6 * len(FUTURE_FRAMES)),
    ("ref_joint_vel", len(POLICY_JOINTS)),
    ("ball_pos_b", 3),
    ("aim", 2),
)
KICK_CRITIC_EXTRA_TERMS = (
    ("ball_vel_b", 3),
    ("target_pos_b", 2),
    ("ref_pos_b", 3),
    ("progress", 1),
)
KICK_ACTOR_DIM = sum(w for _, w in KICK_ACTOR_TERMS)
KICK_CRITIC_DIM = KICK_ACTOR_DIM + sum(w for _, w in KICK_CRITIC_EXTRA_TERMS)
MODE_DIM = 2
# The paper's reward group scales for kick mode (Sec. III / Table III).
KICK_GROUP_SCALE = {"tracking": 2.0, "shooting": 0.5, "other": 1.0}


@dataclass(kw_only=True)
class TaskModeCommandCfg(CommandTermCfg):
    kick_probability: float = 0.0
    """Chance that an episode is a kick. 0 in phase 1: everyone walks."""
    aim_range: float = math.radians(15.0)
    """Aim angle drawn uniformly in [-aim_range, aim_range], as in the paper."""
    # One mode per episode: drawn at reset, never re-drawn in between.
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)
    velocity_command_name: str = "twist"
    """The walk's velocity command, zeroed in kick mode. It must come before
    this term in cfg.commands, so this term runs after it each step."""

    def build(self, env: ManagerBasedRlEnv) -> TaskModeCommand:
        return TaskModeCommand(self, env)


class TaskModeCommand(CommandTerm):
    """Holds each env's mode and the kick quantities the observations read."""

    cfg: TaskModeCommandCfg

    def __init__(self, cfg: TaskModeCommandCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        n, dev = self.num_envs, self.device
        self.is_kick = torch.zeros(n, dtype=torch.bool, device=dev)
        self.aim_angle = torch.zeros(n, device=dev)
        # Has the foot touched the ball this episode? Stays False until phase
        # 2 adds the ball; the kick's alive reward is cut 10x before it.
        self.ball_touched = torch.zeros(n, dtype=torch.bool, device=dev)
        # Kick content, filled in phase 2. Zeros until then.
        self.buffers = {
            name: torch.zeros(n, width, device=dev)
            for name, width in KICK_ACTOR_TERMS + KICK_CRITIC_EXTRA_TERMS
            if name != "aim"
        }

    @property
    def command(self) -> torch.Tensor:
        """One-hot mode, [1, 0] = loco and [0, 1] = kick."""
        kick = self.is_kick.float().unsqueeze(1)
        return torch.cat([1.0 - kick, kick], dim=1)

    def kick_value(self, name: str) -> torch.Tensor:
        if name == "aim":
            aim = self.aim_angle.unsqueeze(1) / AIM_REF
            return torch.cat([aim, torch.zeros_like(aim)], dim=1)
        return self.buffers[name]

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        draw = torch.rand(len(env_ids), device=self.device)
        self.is_kick[env_ids] = draw < self.cfg.kick_probability
        aim = torch.empty(len(env_ids), device=self.device).uniform_(
            -self.cfg.aim_range, self.cfg.aim_range
        )
        self.aim_angle[env_ids] = torch.where(self.is_kick[env_ids], aim, 0.0)
        self.ball_touched[env_ids] = False
        self._zero_velocity_command()

    def _update_command(self, env_ids: torch.Tensor | None) -> None:
        # The velocity term may have re-drawn or re-aimed its command this step.
        self._zero_velocity_command()
        # phase 2: advance the clip, read the ball

    def _zero_velocity_command(self) -> None:
        twist = self._env.command_manager.get_term(self.cfg.velocity_command_name)
        twist.vel_command_b[self.is_kick] = 0.0

    def _update_metrics(self) -> None:
        pass


# --- Observation terms --------------------------------------------------------


def _mode(env: ManagerBasedRlEnv, command_name: str) -> TaskModeCommand:
    return env.command_manager.get_term(command_name)


def task_mode(env: ManagerBasedRlEnv, command_name: str = "task") -> torch.Tensor:
    """One-hot [loco, kick]. Never gated: the policy must always know its mode."""
    return _mode(env, command_name).command


def gated_kick_obs(
    env: ManagerBasedRlEnv, name: str, command_name: str = "task"
) -> torch.Tensor:
    """One kick quantity times is_kick: exactly 0 in loco mode (the hard gate)."""
    mode = _mode(env, command_name)
    return mode.kick_value(name) * mode.is_kick.float().unsqueeze(1)


# --- Kick reward terms (gated to kick mode in env_cfg) -----------------------


def kick_alive(
    env: ManagerBasedRlEnv, pre_contact_scale: float = 0.1, command_name: str = "task"
) -> torch.Tensor:
    """1 per step alive, but only ``pre_contact_scale`` before the ball is
    touched: the paper's fix for a policy that learns to stand still, since
    standing safely would otherwise already earn the full alive reward."""
    touched = _mode(env, command_name).ball_touched
    return torch.where(touched, 1.0, pre_contact_scale)
