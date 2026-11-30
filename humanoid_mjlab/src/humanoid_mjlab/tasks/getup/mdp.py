"""Get-up MDP pieces: observations for the critic and reward terms.

All functions take the env as first argument and return one value per env
(shape [num_envs]) or, for observations, [num_envs, dim]. env_cfg.py wires them
into the managers with weights and parameters.

Heights are the root (torso origin) z. On the flat plane the env origin is at
z = 0, so root z is the torso height above the floor.
"""

import torch


# ----------------------------------------------------------------------------- helpers
def _root_height(env) -> torch.Tensor:
    return env.scene["robot"].data.root_link_pos_w[:, 2]


def _uprightness(env) -> torch.Tensor:
    """cos(torso tilt): 1 upright, 0 lying, -1 upside down (= -gravity z in the body frame)."""
    return -env.scene["robot"].data.projected_gravity_b[:, 2]


def _feet_only_on_ground(env, feet_sensor: str, body_sensor: str) -> torch.Tensor:
    """True where at least one sole touches the ground and no other body does."""
    feet = env.scene[feet_sensor].data.found
    others = env.scene[body_sensor].data.found
    return (feet > 0).any(dim=1) & ~(others > 0).any(dim=1)


# ----------------------------------------------------------------------------- critic observations
def root_height(env) -> torch.Tensor:
    """Torso height above the floor (privileged: the real robot has no direct reading)."""
    return _root_height(env).unsqueeze(1)


def ground_contacts(env, feet_sensor: str, body_sensor: str) -> torch.Tensor:
    """[left sole, right sole, any other body] touching the ground, as 0/1."""
    feet = (env.scene[feet_sensor].data.found > 0).float()
    others = (env.scene[body_sensor].data.found > 0).any(dim=1, keepdim=True).float()
    return torch.cat([feet, others], dim=1)


# ----------------------------------------------------------------------------- rewards
def torso_height(env, lying_height: float, standing_height: float) -> torch.Tensor:
    """0 at lying_height or below, 1 at standing_height or above, linear between.

    Linear (not exp) so there is a gradient all the way from the floor up.
    """
    progress = (_root_height(env) - lying_height) / (standing_height - lying_height)
    return progress.clamp(0.0, 1.0)


def upright(env) -> torch.Tensor:
    """cos(torso tilt), clipped at 0: lying and upside down both score 0."""
    return _uprightness(env).clamp(min=0.0)


def standing_on_feet(
    env, feet_sensor: str, body_sensor: str, min_height: float, min_upright: float
) -> torch.Tensor:
    """1 while the robot stands: only the soles on the ground, torso high and upright."""
    ok = _feet_only_on_ground(env, feet_sensor, body_sensor)
    ok &= _root_height(env) > min_height
    ok &= _uprightness(env) > min_upright
    return ok.float()


def body_ground_contact(env, body_sensor: str, min_height: float) -> torch.Tensor:
    """1 if any non-foot body touches the ground after the torso has risen above min_height.

    Lying on the floor is expected at the start; only touching down again once up is
    penalized (knees, hands or the torso catching a fall).
    """
    others = (env.scene[body_sensor].data.found > 0).any(dim=1)
    return (others & (_root_height(env) > min_height)).float()
