"""Walking-specific MDP pieces: velocity commands with a gait clock, and reward,
observation and schedule functions.

env_cfg.py only wires these into the managers; the behaviour lives here. The gait
schedule constants sit here because the command class reads them when it advances
the clock; env_cfg.py re-exports them next to the other walking settings.
"""

from dataclasses import dataclass

import torch
from mjlab.tasks.velocity.mdp import (
    UniformVelocityCommand,
    UniformVelocityCommandCfg,
    feet_air_time,
)

# Gait timing and support settings.
GAIT_CYCLE_PERIOD_S = 1.0  # full left/right cycle: two steps per second
GAIT_STANCE_FRACTION = 0.6  # each foot: 0.6 s stance, 0.4 s swing at this period
FOOT_CONTACT_FORCE_THRESHOLD_N = 20.0  # provisional vertical support-force threshold


# internal walking clock. In current 1 cycle, it would go 
# 0-> 0.25 -> 0.5 -> 0.75 -> back to 0
class FixedVelocityCommand(UniformVelocityCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.gait_phase = torch.zeros(self.num_envs, device=self.device)

    def compute(
        self, dt: float | torch.Tensor, env_ids: torch.Tensor | None = None
    ) -> None:
        # Advance using the command held during the elapsed interval, before
        # the parent potentially resamples it. Zero commands hold the phase.
        ids = slice(None) if env_ids is None else env_ids
        moving = self.command[ids].abs().sum(dim=-1) > 0.0
        self.gait_phase[ids] = (
            self.gait_phase[ids] + moving * dt / GAIT_CYCLE_PERIOD_S
        ) % 1.0
        super().compute(dt, env_ids)

    def reset(self, env_ids: torch.Tensor | slice | None) -> dict[str, float]:
        extras = super().reset(env_ids)
        self.gait_phase[env_ids] = 0.0
        return extras

    def create_gui(self, *args, **kwargs) -> None:
        """No joystick: mjlab's viewer sliders crash when a command range is zero."""


@dataclass(kw_only=True)
class FixedVelocityCommandCfg(UniformVelocityCommandCfg):
    def build(self, env) -> FixedVelocityCommand:
        return FixedVelocityCommand(self, env)


class NavigationVelocityCommand(FixedVelocityCommand):
    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        # Include zero-forward turns and exact straight walking in the training mix.
        pivot = torch.rand(len(env_ids), device=self.device) < self.cfg.pivot_fraction
        pivot &= ~(self.is_forward_env[env_ids] | self.is_standing_env[env_ids])
        self.vel_command_b[env_ids[pivot], 0] = 0.0


@dataclass(kw_only=True)
class NavigationVelocityCommandCfg(FixedVelocityCommandCfg):
    pivot_fraction: float = 0.2

    def build(self, env) -> NavigationVelocityCommand:
        return NavigationVelocityCommand(self, env)


def expected_support_mask(env, command_name: str = "twist") -> torch.Tensor:
    """Return expected stance as bool [num_envs, 2], ordered left then right.

    True means stance; False means swing. This describes the desired schedule,
    not measured ground contact. A zero movement command requests both feet down.
    """
    command = env.command_manager.get_term(command_name)
    phase = command.gait_phase
    stance = torch.stack(
        (
            phase < GAIT_STANCE_FRACTION,
            (phase + 0.5) % 1.0 < GAIT_STANCE_FRACTION,
        ),
        dim=-1,
    )
    standing = command.command.abs().sum(dim=-1) == 0.0
    return stance | standing.unsqueeze(-1)


def gait_clock_observation(env, command_name: str = "twist") -> torch.Tensor:
    """Read the shared phase as [sin(2*pi*phase), cos(2*pi*phase)]."""
    phase = env.command_manager.get_term(command_name).gait_phase
    angle = 2.0 * torch.pi * phase
    return torch.stack((torch.sin(angle), torch.cos(angle)), dim=-1)


def _loaded_foot_mask(env, sensor_name: str, force_threshold: float) -> torch.Tensor:
    """Threshold world vertical force magnitude, explicitly ordered left/right."""
    sensor = env.scene[sensor_name]
    force = sensor.data.force
    assert force is not None
    order = [sensor.primary_names.index(f"{side}_foot_link") for side in ("left", "right")]
    return force[:, order, 2].abs() > force_threshold


def support_tracking(
    env,
    sensor_name: str = "feet_ground_contact",
    command_name: str = "twist",
    force_threshold: float = FOOT_CONTACT_FORCE_THRESHOLD_N,
) -> torch.Tensor:
    """Fraction of feet whose measured loading matches the desired stance mask."""
    expected = expected_support_mask(env, command_name)
    loaded = _loaded_foot_mask(env, sensor_name, force_threshold)
    return (loaded == expected).float().mean(dim=-1)


def loaded_swing_penalty(
    env,
    sensor_name: str = "feet_ground_contact",
    command_name: str = "twist",
    force_threshold: float = FOOT_CONTACT_FORCE_THRESHOLD_N,
) -> torch.Tensor:
    """Count loaded feet scheduled to swing; register with a negative weight."""
    expected = expected_support_mask(env, command_name)
    loaded = _loaded_foot_mask(env, sensor_name, force_threshold)
    return (loaded & ~expected).float().sum(dim=-1)


def track_planar_velocity(env, std: float, command_name: str):
    command = env.command_manager.get_command(command_name)
    actual = env.scene["robot"].data.root_link_lin_vel_b[:, :2]
    return torch.exp(-(command[:, :2] - actual).square().sum(dim=1) / std**2)


def track_yaw_rate(env, std: float, command_name: str):
    command = env.command_manager.get_command(command_name)
    actual = env.scene["robot"].data.root_link_ang_vel_b[:, 2]
    return torch.exp(-(command[:, 2] - actual).square() / std**2)


def single_support_air_time(
    env,
    sensor_name,
    threshold_min=0.05,
    threshold_max=0.5,
    command_name=None,
    command_threshold=0.5,
):
    """Reward a timed foot swing only while the other foot supports the robot."""
    reward = feet_air_time(
        env,
        sensor_name=sensor_name,
        threshold_min=threshold_min,
        threshold_max=threshold_max,
        command_name=command_name,
        command_threshold=command_threshold,
    )
    contact = env.scene[sensor_name].data.found
    assert contact is not None
    exactly_one_grounded = (contact > 0).sum(dim=1) == 1
    return reward * exactly_one_grounded


def touchdown_air_time(
    env,
    sensor_name,
    target_air_time=0.4,
    max_air_time=0.6,
    command_name=None,
    command_threshold=0.5,
):
    """Score each landing once by its swing time: min(air_time, max) - target.

    Short swings score negative, so longer swings always improve the reward.
    The cap keeps a foot held up indefinitely from scoring more.
    """
    sensor = env.scene[sensor_name]
    landed = sensor.compute_first_contact(env.step_dt)
    air_time = sensor.data.last_air_time.clamp(max=max_air_time)
    reward = torch.sum((air_time - target_air_time) * landed, dim=1)
    if command_name is not None:
        command = env.command_manager.get_command(command_name)
        total = torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
        reward = reward * (total > command_threshold)
    return reward
