"""HoST's two training aids for get-up, with their shared curriculum.

From HoST (Huang et al., RSS 2025; github.com/Sage-PhysicalAI/HoST, envs/base/host_ground.py
and envs/g1/g1_config_ground.py):

- Pull force: an upward force on the torso while it is fairly upright (HoST: projected
  gravity z < -0.8), so the robot gets to taste the task reward early. HoST applies
  2 x 100 N to its G1 (the comment explains the doubling: an extra keyframe torso link).
  Scaled by mass to this robot (32.5 kg against mjlab's 33.3 kg G1): 195 N.
- Action bound beta: actions are increments on the current joint angles,
  target = q + beta * a, with beta per env starting at 1.0 and floored at 0.25. The
  policy sees beta (with +-0.025 noise) in its observation.

Both are relaxed together by one rule, at reset (HoST update_force_curriculum): if the mean
end-of-episode height of the envs being reset is above the threshold, those envs lose
20% of the initial force (100 N -> 0 in five steps) and 0.02 of beta. HoST measures the
head above the feet with threshold 0.9 m for a 1.0 m target; here the torso above the
feet with 0.9 x the task target. Not copied: HoST's first 30 steps with no actuation,
which let its robots fall into a pose; ours start at rest from the start pool.

One AssistState per env, created on first use and kept on the env object.
"""

from dataclasses import dataclass

import torch
from mjlab.envs.mdp.actions.actions import RelativeJointPositionAction, RelativeJointPositionActionCfg

from humanoid_mjlab.tasks.getup import mdp

PULL_FORCE_N = 195.0  # HoST: 200 N on a 33 kg G1; this robot weighs 32.5 kg
PULL_FORCE_STEP_N = PULL_FORCE_N / 5  # HoST: 20 of its 100 per curriculum step
PULL_MIN_UPRIGHT = 0.8  # torso cos(tilt) above this for the force to act (HoST: g_z < -0.8)
BETA_INIT = 1.0  # rad per unit action (HoST control.action_scale)
BETA_STEP = 0.02
BETA_MIN = 0.25
BETA_OBS_NOISE = 0.05  # HoST: beta + (rand - 0.5) * 0.05 in the observation


@dataclass
class AssistState:
    force: torch.Tensor  # N per env, upward on the torso
    beta: torch.Tensor  # rad per unit action, per env


def assist_state(env) -> AssistState:
    state = getattr(env, "_getup_assist", None)
    if state is None:
        n, device = env.num_envs, env.device
        state = AssistState(
            force=torch.full((n,), PULL_FORCE_N, device=device),
            beta=torch.full((n,), BETA_INIT, device=device),
        )
        env._getup_assist = state
    return state


def set_assist(env, force: float, beta: float) -> None:
    """Fix the aids for every env (evaluation: no force, the final beta)."""
    state = assist_state(env)
    state.force[:] = force
    state.beta[:] = beta


# ----------------------------------------------------------------------------- curriculum
def assist_curriculum(env, env_ids, feet_bodies: tuple[str, ...], threshold: float) -> dict:
    """Curriculum term, run at reset on the episodes' final states (HoST reset_idx ->
    update_force_curriculum): relax force and beta for the reset envs if their mean
    torso-above-feet height is above `threshold`. Envs that never stepped (the first
    reset) are left out. Returns the mean force and beta for the log."""
    state = assist_state(env)
    if isinstance(env_ids, slice) or env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    ran = env_ids[env.episode_length_buf[env_ids] > 0]
    if len(ran) > 0:
        robot = env.scene["robot"]
        feet = [robot.body_names.index(name) for name in feet_bodies]
        height = mdp._torso_above_feet(env, feet)[ran]
        if height.mean() > threshold:
            state.force[ran] = (state.force[ran] - PULL_FORCE_STEP_N).clamp(min=0.0)
            state.beta[ran] = (state.beta[ran] - BETA_STEP).clamp(min=BETA_MIN)
    return {"pull_force_n": state.force.mean(), "beta": state.beta.mean()}


# ----------------------------------------------------------------------------- pull force
def apply_pull_force(env, env_ids, body_name: str, min_upright: float) -> None:
    """Step event: write the upward force on the torso for the next policy step, where
    the torso is upright enough (HoST checks this on every physics step; here once per
    policy step, 20 ms)."""
    del env_ids  # step events act on every env
    robot = env.scene["robot"]
    body = robot.body_names.index(body_name)
    upright = -robot.data.projected_gravity_b[:, 2] > min_upright
    force = torch.zeros(env.num_envs, 1, 3, device=env.device)
    force[:, 0, 2] = assist_state(env).force * upright
    robot.write_external_wrench_to_sim(force, torch.zeros_like(force), body_ids=[body])


# ----------------------------------------------------------------------------- beta
def assist_beta(env, noise: float = BETA_OBS_NOISE) -> torch.Tensor:
    """Observation: this env's beta, with uniform noise of width `noise` (HoST)."""
    beta = assist_state(env).beta.unsqueeze(1)
    return beta + (torch.rand_like(beta) - 0.5) * noise


@dataclass(kw_only=True)
class BetaRelativeJointPositionActionCfg(RelativeJointPositionActionCfg):
    """target = current joint angle + beta * action (HoST), then clipped to absolute
    joint bounds. `scale` stays 1: beta is the scale, per env."""

    target_bounds: dict[str, tuple[float, float]]

    def build(self, env):
        return BetaRelativeJointPositionAction(self, env)


class BetaRelativeJointPositionAction(RelativeJointPositionAction):
    cfg: BetaRelativeJointPositionActionCfg

    def __init__(self, cfg: BetaRelativeJointPositionActionCfg, env):
        super().__init__(cfg, env)
        self._env_ref = env
        lo = torch.full((self.action_dim,), -torch.inf, device=self.device)
        hi = torch.full((self.action_dim,), torch.inf, device=self.device)
        for i, name in enumerate(self.target_names):
            if name in cfg.target_bounds:
                lo[i], hi[i] = cfg.target_bounds[name]
        self._lo, self._hi = lo, hi

    def process_actions(self, actions: torch.Tensor) -> None:
        super().process_actions(actions)
        self._processed_actions = self._processed_actions * assist_state(self._env_ref).beta.unsqueeze(1)

    def apply_actions(self) -> None:
        current = self._entity.data.joint_pos[:, self._target_ids]
        target = torch.clamp(current + self._processed_actions, self._lo, self._hi)
        self._entity.set_joint_position_target(target, joint_ids=self._target_ids)


def pull_force_fraction(env) -> torch.Tensor:
    """Critic observation: this env's pull force as a fraction of the initial one."""
    return (assist_state(env).force / PULL_FORCE_N).unsqueeze(1)
