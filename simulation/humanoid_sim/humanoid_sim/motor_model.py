"""ROS-independent simulated motor bank with the CAN backend's command rules.

The real backend (``motor_control_hybrid/python_can_node.py``) is the reference
for which commands are admitted, when they expire and how estop behaves. This
module reproduces those rules in joint coordinates and converts the active
command of each joint into an MIT-style torque law for MuJoCo:

    tau = kp * (q_ref - q) + kd * (dq_ref - dq) + tau_ff

The law is evaluated by MuJoCo at every physics step (see ``world.py``), which
approximates the motor driver's own high-rate PD loop. It is a behavioral model
of the command interface, not an identified actuator model: there is no current
loop, friction model, backlash, CAN latency or thermal derating.

All times are host monotonic seconds supplied by the caller, so the rules can be
unit tested without ROS or wall-clock sleeps.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

# MotorCommand.msg mode constants. Duplicated so this module needs no ROS import.
MODE_VELOCITY = 0
MODE_POSITION = 1
MODE_MOTION = 2
MODE_ENABLE = 3
MODE_DISABLE = 4

# Peak torques by registry model when max_torque_nm is null (RobStride datasheets).
DEFAULT_PEAK_TORQUE_NM = {'rs-02': 17.0, 'rs-03': 60.0, 'rs-04': 120.0}
FALLBACK_PEAK_TORQUE_NM = 60.0
# Output no-load speed at 48 V (robstride.com product pages, +-10 %): RS02 410 rpm, RS03 195 rpm, RS04 200 rpm.
# Rated points on the same pages: RS02 6 N.m @ 100 rpm, RS03 20 N.m @ 100 rpm, RS04 40 N.m @ 50 rpm.
NO_LOAD_SPEED_RAD_S = {'rs-02': 410 * 2 * math.pi / 60, 'rs-03': 195 * 2 * math.pi / 60,
                       'rs-04': 200 * 2 * math.pi / 60}


def speed_torque_range(peak: float, no_load_speed: float, motor_speed: float) -> tuple[float, float]:
    """Torque range (lower, upper) a motor can produce at ``motor_speed`` (motor output coordinates).

    Motoring (torque along the motion) follows a straight torque-speed line from ``peak`` at stall to zero at
    the no-load speed, which stays above the datasheet rated points; braking (torque against the motion) keeps
    the full peak. Beyond the no-load speed the motor cannot drive further in that direction at all.
    """
    if not math.isfinite(no_load_speed) or no_load_speed <= 0.0:
        return -peak, peak
    available = peak * min(1.0, max(0.0, 1.0 - abs(motor_speed) / no_load_speed))
    return (-peak, available) if motor_speed >= 0.0 else (-available, peak)


@dataclass
class JointLimits:
    """Per-joint settings read from the motor registry, in joint coordinates."""

    lower: float
    upper: float
    kp: float
    kd: float
    max_torque: float
    max_velocity: float
    # Motor output no-load speed (rad/s) for the torque-speed limit; inf = no limit.
    no_load_speed: float = math.inf
    # Registry ankle_mapping (four-bar): the motor law runs in motor coordinates, see ankle_linkage.py.
    ankle_mapping: dict | None = None


@dataclass
class MotorSetpoint:
    """Torque-law inputs for one physics step. Zero gains mean a limp motor."""

    kp: float = 0.0
    kd: float = 0.0
    q_ref: float = 0.0
    dq_ref: float = 0.0
    tau_ff: float = 0.0


@dataclass
class _JointState:
    enabled: bool = False
    # Set by a command timeout; only an explicit ENABLE clears it.
    inhibited: bool = False
    mode: int = MODE_DISABLE
    deadline: float = math.inf
    kp: float = 0.0
    kd: float = 0.0
    q_target: float = 0.0
    dq_target: float = 0.0
    tau_ff: float = 0.0
    # POSITION mode moves this reference toward q_target at position_speed.
    q_ref: float = 0.0
    position_speed: float = 0.0
    motion_received: bool = False
    events: list = field(default_factory=list)


def limits_from_registry(params: dict, ankle_linkage: bool = True) -> dict[str, JointLimits]:
    """Build joint limits from the ``ros__parameters`` block of motors.yaml.

    Unlike the CAN backend this does not require ``hardware_verified``: no
    hardware is touched in simulation. With ``ankle_linkage`` a joint's
    ``ankle_mapping`` is kept, and the simulator drives that joint through the
    four-bar like the real motor (see ankle_linkage.py); otherwise the ankle
    motor acts directly on the joint.
    """
    motors = params.get('motors') or {}
    if not motors:
        raise ValueError('Motor registry is empty')
    max_velocity = float(params.get('MAX_VEL_RAD_S', 4.5))
    limits = {}
    for name, cfg in motors.items():
        torque = cfg.get('max_torque_nm')
        if torque is None:
            torque = DEFAULT_PEAK_TORQUE_NM.get(str(cfg.get('model')), FALLBACK_PEAK_TORQUE_NM)
        limits[name] = JointLimits(
            lower=float(cfg.get('min_position', -math.inf)),
            upper=float(cfg.get('max_position', math.inf)),
            kp=float(cfg.get('kp', 0.0)),
            kd=float(cfg.get('kd', 0.0)),
            max_torque=float(torque),
            max_velocity=float(cfg.get('max_vel_rad_s', max_velocity)),
            no_load_speed=float(NO_LOAD_SPEED_RAD_S.get(str(cfg.get('model')), math.inf)),
            ankle_mapping=dict(cfg['ankle_mapping']) if ankle_linkage and cfg.get('ankle_mapping') else None,
        )
    return limits


class MotorBank:
    """Command admission, expiry and estop for a set of simulated motors.

    Mirrors python_can_node:
      * Non-disable commands need a valid source stamp no older than
        ``command_timeout_s`` and, when set, an unexpired ``valid_until``.
      * Each admitted command sets a deadline; on expiry the joint is disabled
        and inhibited until a fresh explicit ENABLE.
      * Estop disables every joint and drops commands; clearing estop does not
        re-enable anything.
      * Motion commands to disabled joints are ignored.
    """

    def __init__(self, limits: dict[str, JointLimits], command_timeout_s: float = 0.5,
                 velocity_mode_kd: float = 2.0, allow_torque_only_motion: bool = False,
                 future_tolerance_s: float = 0.01) -> None:
        if command_timeout_s <= 0.0:
            raise ValueError('command_timeout_s must be positive')
        if future_tolerance_s < 0.0:
            raise ValueError('future_tolerance_s must be non-negative')
        # How far a command stamp may lead this process's ROS clock. Under
        # simulated time a commander on another host can receive /clock sooner
        # than a loaded simulator process applies it to its own clock.
        self.future_tolerance_s = float(future_tolerance_s)
        self.limits = dict(limits)
        self.joint_names = list(limits)
        self.command_timeout_s = float(command_timeout_s)
        self.velocity_mode_kd = float(velocity_mode_kd)
        self.allow_torque_only_motion = bool(allow_torque_only_motion)
        self.estop_active = False
        self._joints = {name: _JointState() for name in self.joint_names}

    # ------------------------------------------------------------------ state
    def is_enabled(self, joint: str) -> bool:
        return self._joints[joint].enabled

    def mode(self, joint: str) -> int:
        return self._joints[joint].mode

    def motion_ready(self, now_mono_s: float, min_remaining_s: float = 0.0) -> bool:
        """Every joint has an enabled, unexpired closed-loop motion command."""
        return (not self.estop_active and bool(self._joints) and all(
            state.enabled and state.mode == MODE_MOTION and state.motion_received
            and (state.kp > 0 or state.kd > 0 or self.allow_torque_only_motion)
            and state.deadline > now_mono_s + min_remaining_s
            for state in self._joints.values()))

    def readiness_failure(self, now_mono_s: float) -> str:
        if self.estop_active:
            return 'estop active'
        for name, state in self._joints.items():
            if state.inhibited:
                return f'command expired for {name}'
            if not state.enabled:
                return f'disabled joint {name}'
            if state.deadline <= now_mono_s:
                return f'command expired for {name}'
            if state.mode != MODE_MOTION or not state.motion_received:
                return f'no motion command for {name}'
            if state.kp <= 0 and state.kd <= 0 and not self.allow_torque_only_motion:
                return f'zero motion gain for {name}'
        return 'ready'

    def pop_events(self) -> list[str]:
        """Return and clear human-readable state changes for logging."""
        events = []
        for name in self.joint_names:
            events.extend(self._joints[name].events)
            self._joints[name].events.clear()
        return events

    # ---------------------------------------------------------------- inputs
    def set_estop(self, active: bool) -> None:
        self.estop_active = bool(active)
        if self.estop_active:
            for name in self.joint_names:
                self.disable(name)

    def submit(self, joint_names, modes, positions, velocities, torques, kps, kds,
               stamp_s: float, valid_until_s: float, now_ros_s: float,
               now_mono_s: float) -> list[str]:
        """Admit one MotorCommand. Returns joints rejected for a stale stamp or non-finite values.

        Args:
            joint_names: MotorCommand.joint_name.
            modes: One broadcast mode, one mode per joint, or empty (velocity).
            positions, velocities, torques, kps, kds: Per-joint arrays; missing
                kp/kd entries fall back to the registry value.
            stamp_s: header.stamp in ROS seconds.
            valid_until_s: valid_until in ROS seconds, 0 for none.
            now_ros_s: Current ROS time in seconds.
            now_mono_s: Current host monotonic time in seconds.
        """
        if self.estop_active or not joint_names:
            return []
        age = now_ros_s - stamp_s
        source_valid = stamp_s > 0 and -self.future_tolerance_s <= age < self.command_timeout_s
        deadline = now_mono_s + self.command_timeout_s - max(0.0, age)
        if valid_until_s != 0:
            source_valid = source_valid and valid_until_s > now_ros_s and valid_until_s > stamp_s
            deadline = min(deadline, now_mono_s + valid_until_s - now_ros_s)

        if len(modes) == 1:
            modes = [modes[0]] * len(joint_names)
        elif len(modes) == 0:
            modes = [MODE_VELOCITY] * len(joint_names)

        rejected = []
        for i, joint in enumerate(joint_names):
            if joint not in self._joints:
                continue
            mode = int(modes[i]) if i < len(modes) else MODE_VELOCITY
            if mode == MODE_DISABLE:
                self.disable(joint)
                continue
            if not source_valid:
                rejected.append(joint)
                continue
            values = [_value_at(array, i, 0.0) for array in (positions, velocities, torques, kps, kds)]
            if not all(math.isfinite(value) for value in values):
                rejected.append(joint)
                continue
            limits = self.limits[joint]
            state = self._joints[joint]
            if mode == MODE_ENABLE:
                if not state.enabled:
                    state.events.append(f'Enabled {joint}')
                state.enabled = True
                state.motion_received = False
                state.inhibited = False
                # The real driver enables in an idle, zero-gain state.
                state.mode = MODE_MOTION
                state.kp = state.kd = state.tau_ff = state.dq_target = 0.0
                state.deadline = deadline
                continue
            if not state.enabled or state.inhibited:
                continue

            state.mode = mode
            state.deadline = deadline
            position = _value_at(positions, i, state.q_target)
            velocity = _value_at(velocities, i, 0.0)
            state.kp = max(0.0, _value_at(kps, i, limits.kp))
            state.kd = max(0.0, _value_at(kds, i, limits.kd))
            if mode == MODE_VELOCITY:
                state.dq_target = _clip(velocity, -limits.max_velocity, limits.max_velocity)
                state.tau_ff = 0.0
            elif mode == MODE_POSITION:
                state.q_target = _clip(position, limits.lower, limits.upper)
                speed = abs(velocity) if velocity else 0.5
                state.position_speed = min(speed, limits.max_velocity)
                state.dq_target = 0.0
                state.tau_ff = 0.0
            elif mode == MODE_MOTION:
                state.motion_received = True
                state.q_target = _clip(position, limits.lower, limits.upper)
                state.q_ref = state.q_target
                state.dq_target = _clip(velocity, -limits.max_velocity, limits.max_velocity)
                state.tau_ff = _clip(_value_at(torques, i, 0.0),
                                     -limits.max_torque, limits.max_torque)
        return rejected

    # ----------------------------------------------------------------- update
    def expire(self, now_mono_s: float) -> None:
        """Disable and inhibit joints whose command deadline has passed."""
        for name in self.joint_names:
            state = self._joints[name]
            if state.enabled and now_mono_s >= state.deadline:
                self.disable(name)
                state.inhibited = True
                state.events.append(f'Command timeout for {name}; explicit enable required')

    def setpoint(self, joint: str, q: float, dt: float) -> MotorSetpoint:
        """Return the torque-law inputs for one physics step of length dt."""
        state = self._joints[joint]
        if not state.enabled:
            return MotorSetpoint()
        if state.mode == MODE_VELOCITY:
            kd = state.kd if state.kd > 0.0 else self.velocity_mode_kd
            return MotorSetpoint(kp=0.0, kd=kd, q_ref=q, dq_ref=state.dq_target)
        if state.mode == MODE_POSITION:
            error = state.q_target - state.q_ref
            step = min(abs(error), state.position_speed * dt)
            state.q_ref += math.copysign(step, error)
            return MotorSetpoint(kp=state.kp, kd=state.kd, q_ref=state.q_ref)
        return MotorSetpoint(kp=state.kp, kd=state.kd, q_ref=state.q_target,
                             dq_ref=state.dq_target, tau_ff=state.tau_ff)

    def seed_reference(self, joint: str, q: float) -> None:
        """Start POSITION-mode ramps from the measured position, not zero."""
        state = self._joints[joint]
        if state.mode != MODE_POSITION:
            state.q_ref = q

    def disable(self, joint: str) -> None:
        state = self._joints[joint]
        if state.enabled:
            state.events.append(f'Disabled {joint}')
        state.enabled = False
        state.motion_received = False
        state.mode = MODE_DISABLE
        state.deadline = math.inf
        state.kp = state.kd = state.tau_ff = state.dq_target = 0.0


def _value_at(values, index: int, default: float) -> float:
    if index < len(values):
        return float(values[index])
    return default


def _clip(value: float, lower: float, upper: float) -> float:
    return min(max(value, lower), upper)
