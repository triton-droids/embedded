"""Get-up MDP pieces: observations for the critic, reward terms and training metrics.

All functions take the env as first argument and return one value per env
(shape [num_envs]) or, for observations, [num_envs, dim]. env_cfg.py wires them
into the managers with weights and parameters.

Heights are the root (torso origin) z unless stated: on the flat plane the env origin
is at z = 0, so root z is the torso height above the floor. The task reward instead uses
the torso height above the feet (_torso_above_feet).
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
# After HoST (Huang et al., RSS 2025, github.com/Sage-PhysicalAI/HoST, host_ground.py):
# a multiplicative task reward, regularization, and post-task rewards that switch on per
# env once the torso is high (stage 2). HoST's style rewards are not used.
def _tolerance(x: torch.Tensor, lower: float, margin: float, value_at_margin: float) -> torch.Tensor:
    """HoST's tolerance with bounds (lower, inf): 1 at or above `lower`, below it a
    Gaussian that equals `value_at_margin` at `margin` below `lower`."""
    distance = (lower - x).clamp(min=0.0) / margin
    scale = math.sqrt(-2.0 * math.log(value_at_margin))
    return torch.exp(-0.5 * (distance * scale) ** 2)


def _torso_above_feet(env, feet_body_ids: list[int]) -> torch.Tensor:
    """Torso origin height minus the mean height of the two foot bodies. Unlike the
    height above the floor it does not grow when the robot jumps: the feet rise too
    (HoST measures the head above the feet for the same reason)."""
    data = env.scene["robot"].data
    feet_z = data.body_link_pos_w[:, feet_body_ids, 2].mean(dim=1)
    return data.root_link_pos_w[:, 2] - feet_z


class task_height_upright:
    """Task reward, stage 1 and 2: tolerance(torso above feet) * tolerance(uprightness).

    Product, as HoST's task group: rising without turning upright, or turning upright on
    the floor, scores little; both together score 1.
    """

    def __init__(self, cfg, env):
        robot = env.scene["robot"]
        self.feet = [robot.body_names.index(name) for name in cfg.params["feet_bodies"]]

    def __call__(
        self,
        env,
        feet_bodies: tuple[str, ...],
        height_target: float,
        height_margin: float,
        height_value_at_margin: float,
        upright_target: float,
        upright_margin: float,
        upright_value_at_margin: float,
    ) -> torch.Tensor:
        del feet_bodies  # resolved in __init__
        height = _tolerance(
            _torso_above_feet(env, self.feet), height_target, height_margin, height_value_at_margin
        )
        upright = _tolerance(_uprightness(env), upright_target, upright_margin, upright_value_at_margin)
        return height * upright


def stage2(env, min_height: float) -> torch.Tensor:
    """Stage 2 (nearly standing): torso origin above min_height. Per env and per step."""
    return _root_height(env) > min_height


def both_feet_on_ground(env, feet_sensor: str, body_sensor: str, min_height: float) -> torch.Tensor:
    """Post-task (stage 2 only): 1 while both soles, and nothing else, touch the ground."""
    feet = (env.scene[feet_sensor].data.found > 0).all(dim=1)
    others = (env.scene[body_sensor].data.found > 0).any(dim=1)
    return (feet & ~others & stage2(env, min_height)).float()


def crouch_pose(
    env, asset_cfg, joint_coef: float, tilt_coef: float, min_height: float
) -> torch.Tensor:
    """Post-task (stage 2 only): how close the robot is to the crouch it hands to the
    walking policy, from all motor joint angles and the torso tilt:
    exp(-joint_coef * sum (q - q_crouch)^2) * exp(-tilt_coef * |gravity_xy in torso frame|^2).
    The crouch torso is upright (tilt 0), so the tilt part is HoST's target_orientation.
    """
    data = env.scene[asset_cfg.name].data
    ids = asset_cfg.joint_ids
    joint_error = (data.joint_pos[:, ids] - data.default_joint_pos[:, ids]).square().sum(dim=1)
    tilt = data.projected_gravity_b[:, :2].square().sum(dim=1)
    pose = torch.exp(-joint_coef * joint_error) * torch.exp(-tilt_coef * tilt)
    return pose * stage2(env, min_height).float()


def joint_power(env, asset_cfg) -> torch.Tensor:
    """HoST regu_joint_power: sum |joint velocity| * |actuator torque| (W)."""
    data = env.scene[asset_cfg.name].data
    # qfrc_actuator: actuator torque in joint space, same order as joint_vel.
    velocity = data.joint_vel[:, asset_cfg.joint_ids].abs()
    torque = data.qfrc_actuator[:, asset_cfg.joint_ids].abs()
    return (velocity * torque).sum(dim=1)


def joint_tracking_error(env, asset_cfg) -> torch.Tensor:
    """HoST regu_joint_tracking_error: sum (joint target - joint angle)^2 over the
    commanded joints: large when the policy asks for more than the motors can follow."""
    data = env.scene[asset_cfg.name].data
    ids = asset_cfg.joint_ids
    return (data.joint_pos_target[:, ids] - data.joint_pos[:, ids]).square().sum(dim=1)


def standing_on_feet(
    env, feet_sensor: str, body_sensor: str, min_height: float, min_upright: float
) -> torch.Tensor:
    """1 while the robot stands: only the soles on the ground (one is enough), torso high
    and upright. Used by the metrics (success = this at the end of the episode)."""
    ok = _feet_only_on_ground(env, feet_sensor, body_sensor)
    ok &= _root_height(env) > min_height
    ok &= _uprightness(env) > min_upright
    return ok.float()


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


def stage2_fraction(env, min_height: float) -> torch.Tensor:
    """Metric: 1 while in stage 2 (averaged over the episode: the time share spent there)."""
    return stage2(env, min_height).float()
