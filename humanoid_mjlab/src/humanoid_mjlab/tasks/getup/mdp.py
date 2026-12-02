"""Get-up MDP pieces: observations for the critic, reward terms and training metrics.

All functions take the env as first argument and return one value per env
(shape [num_envs]) or, for observations, [num_envs, dim]. env_cfg.py wires them
into the managers with weights and parameters.

Heights are the root (torso origin) z. On the flat plane the env origin is at
z = 0, so root z is the torso height above the floor.
"""

import math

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


# ----------------------------------------------------------------------------- metrics
# Logged per episode under Episode_Metrics/ (TensorBoard); no effect on training.
# Wired in env_cfg.py: standing_at_end (success rate), stood_up (stood at any point)
# and time_to_stand (this class).
FACE_DOWN, FACE_UP, OTHER_SIDE = 0, 1, -1
START_SIDES = {FACE_DOWN: "face_down", FACE_UP: "face_up"}


def start_side(env) -> torch.Tensor:
    """FACE_DOWN when gravity in the root frame points mostly along +X (forward: front
    on the floor), FACE_UP along -X, else OTHER_SIDE. Same convention as
    make_getup_start_pool.lying_side."""
    gravity_x = env.scene["robot"].data.projected_gravity_b[:, 0]
    side = torch.full_like(gravity_x, OTHER_SIDE, dtype=torch.long)
    side[gravity_x > 0.7] = FACE_DOWN
    side[gravity_x < -0.7] = FACE_UP
    return side


class TimeToStand:
    """Metric: seconds from the episode start until the robot first stands
    (standing_on_feet), or the elapsed episode time if it never does.

    On each reset it also logs the end-of-episode standing rate per start side,
    Episode_Metrics/standing_at_end_face_down and ..._face_up: the metrics manager only
    averages over all envs, so this term writes those two entries itself. Episodes whose
    first step it did not see (rsl_rl starts the first ones at a random length) or that
    started on a side are left out of the split.
    """

    def __init__(self, cfg, env):
        self._env = env
        n, device = env.num_envs, env.device
        self.first_stand_s = torch.full((n,), math.inf, device=device)
        self.standing = torch.zeros(n, dtype=torch.bool, device=device)
        self.side = torch.full((n,), OTHER_SIDE, dtype=torch.long, device=device)

    def __call__(
        self, env, feet_sensor: str, body_sensor: str, min_height: float, min_upright: float
    ) -> torch.Tensor:
        self.standing = standing_on_feet(
            env, feet_sensor, body_sensor, min_height, min_upright
        ).bool()
        first_step = env.episode_length_buf == 1
        self.side = torch.where(first_step, start_side(env), self.side)
        elapsed = env.episode_length_buf.float() * env.step_dt
        first_stand = self.standing & torch.isinf(self.first_stand_s)
        self.first_stand_s = torch.where(first_stand, elapsed, self.first_stand_s)
        return torch.minimum(self.first_stand_s, elapsed)

    def reset(self, env_ids=None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        log = self._env.extras.setdefault("log", {})
        side, standing = self.side[env_ids], self.standing[env_ids]
        for code, name in START_SIDES.items():
            started = side == code
            if started.any():
                log[f"Episode_Metrics/standing_at_end_{name}"] = standing[started].float().mean()
        self.first_stand_s[env_ids] = math.inf
        self.standing[env_ids] = False
        self.side[env_ids] = OTHER_SIDE
