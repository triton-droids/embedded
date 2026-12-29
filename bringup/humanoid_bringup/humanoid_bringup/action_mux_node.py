"""Generic ActionMux node aggregating cross-platform outputs into HighLevelAction.

Collects the generic perception, obstacle avoidance, gaze tracking, behavior tree,
and safety topics:
  - /ball_chase/cmd_vel      (geometry_msgs/TwistStamped)
  - /platform/gaze_target    (platform_interfaces/GazeTarget)
  - /task_bt/head_yaw_rad    (std_msgs/Float32, fallback when GazeTarget is absent)
  - /walk/kick               (std_msgs/String, one-shot kick request)
  - /mode_manager/request    (std_msgs/String, one-shot mode/kick request)
  - /safety/estop            (std_msgs/Bool, latched TRANSIENT_LOCAL)
  - /safety/status, /platform/status (is the robot falling? only with estop_damping 'on_fall')

Publishes a single unified, deadline-stamped command stream:
  - /platform/high_level_action (platform_interfaces/HighLevelAction)

Safety & freshness invariants:
  - Zero platform SDK imports (strictly generic layer).
  - Fail-closed on /safety/estop: forces zero velocity, clears kicks, and requests
    MODE_DAMPING regardless of upstream cmd_vel or BT outputs. With estop_damping 'on_fall'
    the platform adapter's own estop mode (kPrepare) holds the robot up instead: MODE_DAMPING
    follows only once it falls or an operator asks for it, and then until the estop is released.
  - Fail-closed on stale cmd_vel: forces zero velocity when cmd_vel exceeds timeout.
  - Ages and the publish timer run on the steady clock: the system clock may jump.
  - Monotonic valid_until: upstream GazeTarget.valid_until may be tightened to the
    mux's action deadline, never extended.
"""
from __future__ import annotations

import math
import time
from typing import Optional

import rclpy
from rclpy.clock import Clock, ClockType
from builtin_interfaces.msg import Time
from diagnostic_msgs.msg import DiagnosticArray
from geometry_msgs.msg import TwistStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool, Float32, String

from platform_interfaces.msg import GameCompliance, GazeTarget, HighLevelAction, PlatformStatus


def time_to_ns(stamp: Time) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def ns_to_time(ns: int) -> Time:
    clamped = max(0, int(ns))
    return Time(sec=clamped // 1_000_000_000, nanosec=clamped % 1_000_000_000)


def tighten_valid_until_ns(upstream_ns: int, local_deadline_ns: int) -> int:
    """Intermediate hops may shorten valid_until, never extend it."""
    if upstream_ns <= 0:
        return int(local_deadline_ns)
    return min(int(upstream_ns), int(local_deadline_ns))


def map_kick_string(raw: str) -> tuple[int, int]:
    """Map legacy /walk/kick string tokens to (kick_type, kick_foot)."""
    token = raw.strip().lower()
    if token in ('left_foot', 'left', 'kick_left'):
        return HighLevelAction.KICK_KICK, HighLevelAction.FOOT_LEFT
    if token in ('right_foot', 'right', 'kick_right'):
        return HighLevelAction.KICK_KICK, HighLevelAction.FOOT_RIGHT
    if token == 'pass_left':
        return HighLevelAction.KICK_PASS, HighLevelAction.FOOT_LEFT
    if token == 'pass_right':
        return HighLevelAction.KICK_PASS, HighLevelAction.FOOT_RIGHT
    if token == 'pass':
        return HighLevelAction.KICK_PASS, HighLevelAction.FOOT_AUTO
    if token in ('kick', 'auto'):
        return HighLevelAction.KICK_KICK, HighLevelAction.FOOT_AUTO
    return HighLevelAction.KICK_NONE, HighLevelAction.FOOT_AUTO


FALL_CHECK = 'humanoid_safety/fall_detection'


def fall_detected(msg: DiagnosticArray) -> Optional[bool]:
    """Whether humanoid_safety sees the robot past its fall angle; None if not in the message.

    An invalid orientation also trips that check, but says nothing about a fall: healthy is False.
    """
    for status in msg.status:
        if status.name == FALL_CHECK:
            values = {item.key: item.value for item in status.values}
            return values.get('active') == 'True' and values.get('healthy') == 'True'
    return None


def map_mode_request_string(raw: str) -> tuple[int, tuple[int, int]]:
    """Map /mode_manager/request tokens to (mode_request, (kick_type, kick_foot))."""
    token = raw.strip().lower()
    mode_map = {
        'damping': HighLevelAction.MODE_DAMPING,
        'damp': HighLevelAction.MODE_DAMPING,
        'prepare': HighLevelAction.MODE_PREPARE,
        'stand': HighLevelAction.MODE_STAND,
        'walk': HighLevelAction.MODE_WALK,
        'getup': HighLevelAction.MODE_GETUP,
        'get_up': HighLevelAction.MODE_GETUP,
        'disable': HighLevelAction.MODE_DISABLE,
        'disabled': HighLevelAction.MODE_DISABLE,
    }
    if token in mode_map:
        return mode_map[token], (HighLevelAction.KICK_NONE, HighLevelAction.FOOT_AUTO)
    if token in ('kick_left', 'kick_right'):
        return HighLevelAction.MODE_NONE, map_kick_string(token)
    return HighLevelAction.MODE_NONE, (HighLevelAction.KICK_NONE, HighLevelAction.FOOT_AUTO)


class ActionMuxNode(Node):
    """Aggregate generic control/gaze/kick/mode topics into /platform/high_level_action."""

    def __init__(self) -> None:
        super().__init__('action_mux_node')

        self.declare_parameter('cmd_vel_topic', '/ball_chase/cmd_vel')
        self.declare_parameter('gaze_topic', '/platform/gaze_target')
        self.declare_parameter('head_yaw_fallback_topic', '/task_bt/head_yaw_rad')
        self.declare_parameter('walk_kick_topic', '/walk/kick')
        self.declare_parameter('mode_request_topic', '/mode_manager/request')
        self.declare_parameter('estop_topic', '/safety/estop')
        self.declare_parameter('require_estop_signal', True)
        self.declare_parameter('estop_damping', 'always')  # 'always' or 'on_fall'
        self.declare_parameter('output_topic', '/platform/high_level_action')
        self.declare_parameter('base_frame', 'base_footprint')
        self.declare_parameter('publish_rate_hz', 20.0)
        self.declare_parameter('action_lifetime_s', 0.25)
        self.declare_parameter('cmd_vel_timeout_s', 0.30)
        self.declare_parameter('gaze_timeout_s', 0.30)
        self.declare_parameter('fallback_yaw_timeout_s', 0.30)
        self.declare_parameter('request_timeout_s', 0.50)

        self._game_enabled = self.declare_parameter('enable_game_compliance', False).value
        game_topic = self.declare_parameter('game_compliance_topic', '/game/compliance').value
        timeout = self.declare_parameter('game_compliance_timeout_s', 1.0).value
        self._game_required = self.declare_parameter('require_game_compliance_signal', True).value
        self._game_timeout_ns = int(timeout * 1e9)
        self._game: Optional[GameCompliance] = None
        self._game_rx_ns = 0
        if self._game_enabled and self._game_timeout_ns <= 0:
            raise ValueError('game_compliance_timeout_s must be positive')

        self._base_frame = str(self.get_parameter('base_frame').value)
        self._require_estop_signal = bool(self.get_parameter('require_estop_signal').value)
        estop_damping = str(self.get_parameter('estop_damping').value)
        if estop_damping not in ('always', 'on_fall'):
            raise ValueError(f"estop_damping must be 'always' or 'on_fall', got {estop_damping!r}")
        self._damp_on_fall_only = estop_damping == 'on_fall'
        rate_hz = float(self.get_parameter('publish_rate_hz').value)
        self._action_lifetime_ns = int(float(self.get_parameter('action_lifetime_s').value) * 1e9)
        self._cmd_vel_timeout_ns = int(float(self.get_parameter('cmd_vel_timeout_s').value) * 1e9)
        self._gaze_timeout_ns = int(float(self.get_parameter('gaze_timeout_s').value) * 1e9)
        self._fallback_yaw_timeout_ns = int(
            float(self.get_parameter('fallback_yaw_timeout_s').value) * 1e9
        )
        self._request_timeout_ns = int(float(self.get_parameter('request_timeout_s').value) * 1e9)

        if rate_hz <= 0.0 or self._action_lifetime_ns <= 0:
            raise ValueError('publish_rate_hz and action_lifetime_s must be positive')

        qos_cmd = QoSProfile(
            depth=2,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        qos_estop = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )

        self._pub = self.create_publisher(
            HighLevelAction, str(self.get_parameter('output_topic').value), qos_cmd
        )
        self._cmd_vel_sub = self.create_subscription(
            TwistStamped, str(self.get_parameter('cmd_vel_topic').value), self._on_cmd_vel, qos_cmd
        )
        self._gaze_sub = self.create_subscription(
            GazeTarget, str(self.get_parameter('gaze_topic').value), self._on_gaze, qos_cmd
        )
        fallback_topic = str(self.get_parameter('head_yaw_fallback_topic').value)
        self._fallback_sub = (
            self.create_subscription(Float32, fallback_topic, self._on_fallback_yaw, qos_cmd)
            if fallback_topic
            else None
        )
        self._kick_sub = self.create_subscription(
            String, str(self.get_parameter('walk_kick_topic').value), self._on_kick, qos_cmd
        )
        self._mode_sub = self.create_subscription(
            String, str(self.get_parameter('mode_request_topic').value), self._on_mode_req, qos_cmd
        )
        self._estop_sub = self.create_subscription(
            Bool, str(self.get_parameter('estop_topic').value), self._on_estop, qos_estop
        )
        self._game_sub = (
            self.create_subscription(GameCompliance, game_topic, self._on_game_compliance, qos_estop)
            if self._game_enabled
            else None
        )

        self._fall_subs = [
            self.create_subscription(DiagnosticArray, '/safety/status', self._on_safety_status,
                                     QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT)),
            self.create_subscription(PlatformStatus, '/platform/status', self._on_platform_status,
                                     QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT)),
        ] if self._damp_on_fall_only else []

        # Latest cached inputs.
        self._fall_check = False       # humanoid_safety: past the fall angle.
        self._platform_fallen = False  # The platform's own fall detection.
        self._limp = False             # Damping for the rest of this estop.
        # _estop starts as None (unknown) and fails closed when require_estop_signal=True
        # until an explicit /safety/estop=False message arrives.
        self._estop: Optional[bool] = None
        self._cmd_vel: Optional[tuple[float, float, float]] = None
        self._cmd_vel_rx_ns: int = 0
        self._gaze: Optional[GazeTarget] = None
        self._gaze_rx_ns: int = 0
        self._fallback_yaw: Optional[float] = None
        self._fallback_yaw_rx_ns: int = 0

        # One-shot latched requests consumed on publish
        self._pending_kick_type: int = HighLevelAction.KICK_NONE
        self._pending_kick_foot: int = HighLevelAction.FOOT_AUTO
        self._pending_kick_rx_ns: int = 0
        self._pending_mode_req: int = HighLevelAction.MODE_NONE
        self._pending_mode_rx_ns: int = 0

        self.published_count: int = 0
        self._timer = self.create_timer(1.0 / rate_hz, self._on_tick,
                                        clock=Clock(clock_type=ClockType.STEADY_TIME))

    def _now_ns(self) -> int:
        """Steady time, for the age of the inputs."""
        return time.monotonic_ns()

    def _ros_now_ns(self) -> int:
        """ROS time, for the stamps and deadlines in messages."""
        return int(self.get_clock().now().nanoseconds)

    def _is_estopped(self) -> bool:
        if self._estop is True:
            return True
        if self._estop is None and self._require_estop_signal:
            return True
        return False

    def _on_game_compliance(self, msg: GameCompliance) -> None:
        self._game = msg
        self._game_rx_ns = self._now_ns()

    def _apply_game_gate(self, action: HighLevelAction, now_ns: int, ros_ns: int) -> None:
        game = self._game
        if game is None and not self._game_required:
            return
        expiry = time_to_ns(game.valid_until) if game is not None else 0
        age = now_ns - self._game_rx_ns
        if game is None or age > self._game_timeout_ns or (expiry and expiry < ros_ns):
            # A fresh stop must still reach the adapter after the old permission expires.
            game = GameCompliance()
        else:
            deadline = min(time_to_ns(action.valid_until), ros_ns + self._game_timeout_ns - age)
            deadline = tighten_valid_until_ns(expiry, deadline)
            action.valid_until = ns_to_time(deadline)
            if action.gaze_valid:
                action.gaze.valid_until = ns_to_time(
                    tighten_valid_until_ns(time_to_ns(action.gaze.valid_until), deadline)
                )
        if not game.motion_allowed:
            action.vx = action.vy = action.wz = 0.0
            if action.mode_request == HighLevelAction.MODE_WALK:
                action.mode_request = HighLevelAction.MODE_NONE
        if not game.kick_allowed:
            action.kick_type = HighLevelAction.KICK_NONE
            action.kick_foot = HighLevelAction.FOOT_AUTO
        if not game.head_allowed:
            action.gaze_valid = False
        if not game.getup_allowed and action.mode_request == HighLevelAction.MODE_GETUP:
            action.mode_request = HighLevelAction.MODE_NONE

    def _on_estop(self, msg: Bool) -> None:
        self._estop = bool(msg.data)
        if not self._estop:
            self._limp = False
        else:
            self._pending_kick_type = HighLevelAction.KICK_NONE
            self._pending_kick_foot = HighLevelAction.FOOT_AUTO
            self._pending_mode_req = HighLevelAction.MODE_NONE

    def _on_safety_status(self, msg: DiagnosticArray) -> None:
        fallen = fall_detected(msg)
        if fallen is not None:
            self._fall_check = fallen

    def _on_platform_status(self, msg: PlatformStatus) -> None:
        self._platform_fallen = bool(msg.fallen)

    def _on_cmd_vel(self, msg: TwistStamped) -> None:
        vx = float(msg.twist.linear.x)
        vy = float(msg.twist.linear.y)
        wz = float(msg.twist.angular.z)
        if not (math.isfinite(vx) and math.isfinite(vy) and math.isfinite(wz)):
            return
        self._cmd_vel = (vx, vy, wz)
        self._cmd_vel_rx_ns = self._now_ns()

    def _on_gaze(self, msg: GazeTarget) -> None:
        self._gaze = msg
        self._gaze_rx_ns = self._now_ns()

    def _on_fallback_yaw(self, msg: Float32) -> None:
        val = float(msg.data)
        if not math.isfinite(val):
            return
        self._fallback_yaw = val
        self._fallback_yaw_rx_ns = self._now_ns()

    def _on_kick(self, msg: String) -> None:
        if self._is_estopped():
            return
        kick_type, kick_foot = map_kick_string(msg.data)
        if kick_type != HighLevelAction.KICK_NONE:
            self._pending_kick_type = kick_type
            self._pending_kick_foot = kick_foot
            self._pending_kick_rx_ns = self._now_ns()

    def _on_mode_req(self, msg: String) -> None:
        mode_req, (kick_type, kick_foot) = map_mode_request_string(msg.data)
        if self._is_estopped():
            # Letting go is the one request an estop does not block.
            if self._estop is True and mode_req in (HighLevelAction.MODE_DAMPING,
                                                    HighLevelAction.MODE_DISABLE):
                self._limp = True
            return
        now_ns = self._now_ns()
        if mode_req != HighLevelAction.MODE_NONE:
            self._pending_mode_req = mode_req
            self._pending_mode_rx_ns = now_ns
        if kick_type != HighLevelAction.KICK_NONE:
            self._pending_kick_type = kick_type
            self._pending_kick_foot = kick_foot
            self._pending_kick_rx_ns = now_ns

    def build_action(self, now_ns: Optional[int] = None) -> HighLevelAction:
        """Assemble a HighLevelAction snapshot and consume one-shot requests."""
        t_ns = self._now_ns() if now_ns is None else int(now_ns)
        ros_ns = self._ros_now_ns() if now_ns is None else self._ros_now_ns() + t_ns - self._now_ns()
        deadline_ns = ros_ns + self._action_lifetime_ns

        action = HighLevelAction()
        action.header.stamp = ns_to_time(ros_ns)
        action.header.frame_id = self._base_frame
        action.valid_until = ns_to_time(deadline_ns)

        if self._is_estopped():
            action.velocity_valid = True
            action.vx = 0.0
            action.vy = 0.0
            action.wz = 0.0
            action.gaze_valid = False
            action.kick_type = HighLevelAction.KICK_NONE
            action.kick_foot = HighLevelAction.FOOT_AUTO
            if self._estop is True and (not self._damp_on_fall_only or self._fall_check
                                        or self._platform_fallen):
                self._limp = True
            # Only request MODE_DAMPING on confirmed /safety/estop=True;
            # while estop status is still unknown (None at startup), hold zero
            # velocity without forcing a standing robot into limp damping mode.
            action.mode_request = (
                HighLevelAction.MODE_DAMPING
                if self._limp
                else HighLevelAction.MODE_NONE
            )
            self._pending_kick_type = HighLevelAction.KICK_NONE
            self._pending_mode_req = HighLevelAction.MODE_NONE
            return action

        # 1. Velocity (fail-closed zero when stale)
        action.velocity_valid = True
        if self._cmd_vel is not None and (t_ns - self._cmd_vel_rx_ns) <= self._cmd_vel_timeout_ns:
            action.vx, action.vy, action.wz = (
                float(self._cmd_vel[0]),
                float(self._cmd_vel[1]),
                float(self._cmd_vel[2]),
            )
        else:
            action.vx = 0.0
            action.vy = 0.0
            action.wz = 0.0

        # 2. GazeTarget (prefer structured /platform/gaze_target; fallback to /task_bt/head_yaw_rad)
        gaze_used = False
        if (
            self._gaze is not None
            and self._gaze.mode != GazeTarget.MODE_NONE
            and (t_ns - self._gaze_rx_ns) <= self._gaze_timeout_ns
        ):
            upstream_vu_ns = time_to_ns(self._gaze.valid_until)
            if upstream_vu_ns == 0 or ros_ns <= upstream_vu_ns:
                gaze_msg = GazeTarget()
                gaze_msg.header = self._gaze.header
                gaze_msg.valid_until = ns_to_time(
                    tighten_valid_until_ns(upstream_vu_ns, deadline_ns)
                )
                gaze_msg.mode = self._gaze.mode
                gaze_msg.gaze_yaw_rad = float(self._gaze.gaze_yaw_rad)
                gaze_msg.gaze_pitch_rad = float(self._gaze.gaze_pitch_rad)
                gaze_msg.max_yaw_speed_rad_s = float(self._gaze.max_yaw_speed_rad_s)
                gaze_msg.max_pitch_speed_rad_s = float(self._gaze.max_pitch_speed_rad_s)
                gaze_msg.target_point = self._gaze.target_point
                action.gaze_valid = True
                action.gaze = gaze_msg
                gaze_used = True

        if (
            not gaze_used
            and self._fallback_yaw is not None
            and (t_ns - self._fallback_yaw_rx_ns) <= self._fallback_yaw_timeout_ns
        ):
            gaze_msg = GazeTarget()
            gaze_msg.header = action.header
            gaze_msg.valid_until = action.valid_until
            gaze_msg.mode = GazeTarget.MODE_ANGLES
            gaze_msg.gaze_yaw_rad = float(self._fallback_yaw)
            gaze_msg.gaze_pitch_rad = 0.0
            action.gaze_valid = True
            action.gaze = gaze_msg

        # 3. One-shot kick request
        if (
            self._pending_kick_type != HighLevelAction.KICK_NONE
            and (t_ns - self._pending_kick_rx_ns) <= self._request_timeout_ns
        ):
            action.kick_type = self._pending_kick_type
            action.kick_foot = self._pending_kick_foot
        self._pending_kick_type = HighLevelAction.KICK_NONE
        self._pending_kick_foot = HighLevelAction.FOOT_AUTO

        # 4. One-shot mode request
        if (
            self._pending_mode_req != HighLevelAction.MODE_NONE
            and (t_ns - self._pending_mode_rx_ns) <= self._request_timeout_ns
        ):
            action.mode_request = self._pending_mode_req
        self._pending_mode_req = HighLevelAction.MODE_NONE

        # Consume blocked one-shots too. The estop path already returned above.
        if self._game_enabled:
            self._apply_game_gate(action, t_ns, ros_ns)
        return action

    def _on_tick(self) -> None:
        action = self.build_action()
        self._pub.publish(action)
        self.published_count += 1


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ActionMuxNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
