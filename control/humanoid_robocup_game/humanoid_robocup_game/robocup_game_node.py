"""Universal ROS 2 RoboCup HSL GameController & team-communication node.

Zero platform SDK imports: interacts exclusively via `platform_interfaces` and
standard ROS 2 topics (`/game/compliance`, `/platform/status`, `/odom`,
`/vision/ball_3d_position`).

Design invariants:
  - Steady-clock (`ClockType.STEADY_TIME` / `time.monotonic()`) timeouts and timers
    so NTP/chrony system-clock jumps never falsely expire GC links or compliance.
  - Publishes `/game/compliance` (`platform_interfaces/msg/GameCompliance`) with
    TRANSIENT_LOCAL QoS and a ROS-time `valid_until` deadline.
  - Enforces the RoboCup HSL 12,000-message team budget via `BudgetPacer` and
    `ComplianceDecision.allow_team_tx` before emitting any UDP team broadcast.
"""

from __future__ import annotations

from dataclasses import asdict, replace
import math
import time
from typing import Optional

from builtin_interfaces.msg import Time
from geometry_msgs.msg import PointStamped
from nav_msgs.msg import Odometry
from platform_interfaces.msg import GameCompliance, PlatformStatus
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

from humanoid_robocup_game.gc_data import (
    CONTROL_PORT,
    STATUS_PORT,
    ControlData,
    status_from_localization,
)
from humanoid_robocup_game.referee_gate import (
    LOC_RESET_NONE,
    ComplianceDecision,
    RefereeGate,
    ComplianceConfig,
)
from humanoid_robocup_game.team_comm import TeamComm
from humanoid_robocup_game.team_msg import BudgetPacer, TeamMessage, remaining_game_seconds
from humanoid_robocup_game.udp import GameControllerLink, TeamLink


DEFAULTS = {
    'team_number': 1,
    'player_number': 1,
    'enable_udp': True,
    'gc_port': CONTROL_PORT,
    'gc_return_port': STATUS_PORT,
    'gc_bind_ip': '',
    'gc_timeout_s': 3.0,
    'fail_closed_on_gc_lost': True,
    'ball_standoff_radius_m': 0.75,
    'compliance_topic': '/game/compliance',
    'compliance_lifetime_s': 1.0,
    'publish_rate_hz': 10.0,
    'status_return_rate_hz': 1.0,
    'platform_status_topic': '/platform/status',
    'odom_topic': '/odom',
    'ball_topic': '/vision/ball_3d_position',
    'enable_team_comm': False,
    'team_broadcast_ip': '255.255.255.255',
    'team_bind_host': '',
    'team_port': 0,
    'team_send_port': 0,
    'team_max_rate_hz': 2.0,
}


def _ns_to_time(ns: int) -> Time:
    clamped = max(0, int(ns))
    return Time(sec=clamped // 1_000_000_000, nanosec=clamped % 1_000_000_000)


def _yaw_from_quat(x: float, y: float, z: float, w: float) -> float:
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def decision_to_msg(
    decision: ComplianceDecision,
    *,
    stamp_ns: int,
    valid_until_ns: int,
    frame_id: str = 'field',
) -> GameCompliance:
    """Convert a pure-Python ComplianceDecision into a ROS 2 GameCompliance message."""
    msg = GameCompliance(**asdict(decision))
    msg.header.stamp = _ns_to_time(stamp_ns)
    msg.header.frame_id = frame_id
    msg.valid_until = _ns_to_time(valid_until_ns)
    return msg


class RoboCupGameNode(Node):
    """Universal ROS 2 bridge for HSL GameController compliance and team broadcast."""

    def __init__(self, **kwargs) -> None:
        super().__init__('robocup_game_node', **kwargs)

        self.declare_parameters('', list(DEFAULTS.items()))

        self._team_number = int(self.get_parameter('team_number').value)
        self._player_number = int(self.get_parameter('player_number').value)
        self._compliance_lifetime_ns = int(
            float(self.get_parameter('compliance_lifetime_s').value) * 1e9
        )
        publish_rate_hz = float(self.get_parameter('publish_rate_hz').value)
        status_return_rate_hz = float(self.get_parameter('status_return_rate_hz').value)
        status_return_rate_hz = min(2., max(0.5, status_return_rate_hz))
        timeout = self.get_parameter('gc_timeout_s').value
        if not 1 <= self._team_number <= 254:
            raise ValueError('team_number must be 1..254')
        if not all(math.isfinite(v) and v > 0 for v in (timeout, publish_rate_hz,
                                                        self._compliance_lifetime_ns)):
            raise ValueError('GC timeout, publish rate and lifetime must be positive and finite')

        gate_cfg = ComplianceConfig(
            fail_closed_on_gc_lost=bool(self.get_parameter('fail_closed_on_gc_lost').value),
            ball_standoff_radius_m=float(self.get_parameter('ball_standoff_radius_m').value),
        )
        self.gate = RefereeGate(
            self._team_number,
            self._player_number,
            gc_timeout_s=float(self.get_parameter('gc_timeout_s').value),
            config=gate_cfg,
        )
        self.team_comm = TeamComm(
            self._player_number,
            pacer=BudgetPacer(
                max_rate_hz=float(self.get_parameter('team_max_rate_hz').value),
            ),
        )

        self._gc_link: Optional[GameControllerLink] = None
        if bool(self.get_parameter('enable_udp').value):
            self._gc_link = GameControllerLink(
                team_number=self._team_number,
                control_port=int(self.get_parameter('gc_port').value),
                status_port=int(self.get_parameter('gc_return_port').value),
                bind_host=str(self.get_parameter('gc_bind_ip').value),
            )

        self._team_link: Optional[TeamLink] = None
        if self._gc_link and self.get_parameter('enable_team_comm').value:
            port_param = int(self.get_parameter('team_port').value)
            send_port_param = int(self.get_parameter('team_send_port').value)
            self._team_link = TeamLink(
                self._team_number,
                broadcast=str(self.get_parameter('team_broadcast_ip').value),
                port=port_param if port_param > 0 else None,
                bind_host=str(self.get_parameter('team_bind_host').value),
                send_port=send_port_param if send_port_param > 0 else None,
            )

        qos_compliance = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        qos_sensor = QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT)

        self._compliance_pub = self.create_publisher(
            GameCompliance,
            str(self.get_parameter('compliance_topic').value),
            qos_compliance,
        )
        self._status_sub = self.create_subscription(
            PlatformStatus,
            str(self.get_parameter('platform_status_topic').value),
            self._on_platform_status,
            qos_sensor,
        )
        odom_topic = self.get_parameter('odom_topic').value
        if odom_topic:
            self.create_subscription(Odometry, odom_topic, self._on_odom, qos_sensor)
        ball_topic = str(self.get_parameter('ball_topic').value)
        self._ball_sub = (
            self.create_subscription(PointStamped, ball_topic, self._on_ball, qos_sensor)
            if ball_topic
            else None
        )

        # Cached robot state for GC v4 status return packets and optional team broadcasts.
        self._fallen: bool = False
        self._pose_m_rad: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._ball_rel_m: Optional[tuple[float, float]] = None
        self._ball_rx_s: Optional[float] = None
        self._pending_loc_reset: int = LOC_RESET_NONE
        self.published_count: int = 0

        self.return_timer = self.create_timer(
            1.0 / status_return_rate_hz, self._return_status,
            clock=Clock(clock_type=ClockType.STEADY_TIME),
        )
        self.publish_timer = self.create_timer(
            1.0 / publish_rate_hz,
            self._on_tick,
            clock=Clock(clock_type=ClockType.STEADY_TIME),
        )
        # Publish an initial fail-closed/initial compliance state immediately.
        self.publish_compliance(self.gate.last_decision)

    def _now_s(self) -> float:
        return time.monotonic()

    def _ros_now_ns(self) -> int:
        return int(self.get_clock().now().nanoseconds)

    def _on_platform_status(self, msg: PlatformStatus) -> None:
        self._fallen = bool(msg.fallen)

    def _on_odom(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        if not all(math.isfinite(v) for v in (p.x, p.y, q.x, q.y, q.z, q.w)):
            return
        self._pose_m_rad = (float(p.x), float(p.y), _yaw_from_quat(q.x, q.y, q.z, q.w))

    def _on_ball(self, msg: PointStamped) -> None:
        x, y = float(msg.point.x), float(msg.point.y)
        if not (math.isfinite(x) and math.isfinite(y)):
            return
        self._ball_rel_m = (x, y)
        self._ball_rx_s = self._now_s()

    def build_compliance_msg(self, decision: ComplianceDecision) -> GameCompliance:
        ros_ns = self._ros_now_ns()
        return decision_to_msg(
            decision,
            stamp_ns=ros_ns,
            valid_until_ns=ros_ns + self._compliance_lifetime_ns,
        )

    def publish_compliance(self, decision: ComplianceDecision) -> GameCompliance:
        msg = self.build_compliance_msg(decision)
        self._compliance_pub.publish(msg)
        self.published_count += 1
        return msg

    def inject_control_data(self, ctrl: ControlData, now: float):
        """Queue the most recent placement for exactly one periodic publication."""
        decision, events = self.gate.on_control(now, ctrl)
        if decision.loc_reset_event != LOC_RESET_NONE:
            self._pending_loc_reset = decision.loc_reset_event
        return decision, events

    def build_compliance(self, now: float) -> GameCompliance:
        decision, _ = self.gate.on_tick(now)
        msg = self.build_compliance_msg(replace(decision, loc_reset_event=self._pending_loc_reset))
        self._pending_loc_reset = LOC_RESET_NONE
        return msg

    def maybe_send_team_message(
        self,
        msg: TeamMessage,
        *,
        now_s: Optional[float] = None,
    ) -> Optional[bytes]:
        """Gate and pace an outgoing TeamMessage strictly under the HSL 12,000 budget."""
        t = self._now_s() if now_s is None else float(now_s)
        decision, _ = self.gate.on_tick(t)
        data = self.gate.tracker.data
        if not decision.allow_team_tx or data is None or self.gate.tracker.message_budget is None:
            return None
        rem_s = remaining_game_seconds(data.secs_remaining, data.first_half)
        payload = self.team_comm.outgoing(
            t,
            msg,
            budget=self.gate.tracker.message_budget,
            counts=self.gate.tracker.budget_counts,
            remaining_s=rem_s,
            robots=self.gate.tracker.active_teammates,
        )
        if payload is not None and self._team_link is not None:
            self._team_link.send(payload)
        return payload

    def _return_status(self) -> None:
        t = self._now_s()
        decision, _ = self.gate.on_tick(t)
        if not self._gc_link or not decision.gc_connected:
            return
        age = None if self._ball_rx_s is None else max(0., t - self._ball_rx_s)
        status = status_from_localization(self._player_number, self._team_number, self._fallen,
                                          self._pose_m_rad, self._ball_rel_m, age)
        try:
            self._gc_link.send_status(status)
        except OSError as exc:
            self.get_logger().warning(f'GC return failed: {exc}', throttle_duration_sec=5.)

    def _on_tick(self) -> None:
        t = self._now_s()
        if self._gc_link:
            try:
                for ctrl in self._gc_link.poll():
                    self.inject_control_data(ctrl, t)
            except OSError as exc:
                self.get_logger().warning(f'GC poll failed: {exc}', throttle_duration_sec=5.)
        msg = self.build_compliance(t)
        self._compliance_pub.publish(msg)
        self.published_count += 1
        if self._team_link:
            try:
                for payload, _ in self._team_link.poll():
                    self.team_comm.incoming(t, payload)
                # No side confidence or field-frame ball can be inferred from odometry alone.
                report = TeamMessage(self._player_number, self._pose_m_rad, pose_sigma=2.55,
                                     side_confidence=0., ball_xy=None, fallen=self._fallen,
                                     is_goalkeeper=msg.is_goalkeeper, localized=False)
                self.maybe_send_team_message(report, now_s=t)
            except OSError as exc:
                self.get_logger().warning(f'Team UDP failed: {exc}', throttle_duration_sec=5.)

    def destroy_node(self) -> bool:
        if self._gc_link is not None:
            self._gc_link.close()
            self._gc_link = None
        if self._team_link is not None:
            self._team_link.close()
            self._team_link = None
        return super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = RoboCupGameNode()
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
