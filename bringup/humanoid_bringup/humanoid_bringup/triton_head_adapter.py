"""Triton head adapter translating platform_interfaces/GazeTarget -> STS3215 servo targets.

When Triton migrates off legacy track_node (opt-in via use_gaze_interface:=true),
this node becomes the sole publisher of /head/servo_target_rad and /head/tilt_target_rad,
keeping STS3215 mechanical envelope clamping (+/-1.7453 rad), axis polarity conversion,
and MCU watchdog release semantics (stop publishing on expired valid_until) isolated
in the Triton platform layer.
"""
from __future__ import annotations

import math

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

from platform_interfaces.msg import GazeTarget
from std_msgs.msg import Float32

STS3215_MAX_MECH_RAD = 1.7453


def clamp(val: float, lo: float, hi: float) -> float:
    if not math.isfinite(val):
        return 0.0
    return max(lo, min(hi, val))


def is_expired(sec: int, nanosec: int, now_ns: int) -> bool:
    if sec == 0 and nanosec == 0:
        return False
    return now_ns > int(sec) * 1_000_000_000 + int(nanosec)


class TritonHeadAdapterNode(Node):
    """Translate REP-103 GazeTarget (+yaw left, +pitch down) to Triton STS3215 angles."""

    def __init__(self) -> None:
        super().__init__('triton_head_adapter')

        self.declare_parameter('gaze_topic', '/platform/gaze_target')
        self.declare_parameter('yaw_command_topic', '/head/servo_target_rad')
        self.declare_parameter('pitch_command_topic', '/head/tilt_target_rad')
        # REP-103 -> Triton servo sign/offset:
        #   yaw:   REP-103 +Z left matches Triton /head/servo_target_rad (+1.0)
        #   pitch: REP-103 +Y down vs Triton neck_pitch_joint +X up (-1.0 by default, configurable)
        self.declare_parameter('yaw_sign', 1.0)
        self.declare_parameter('pitch_sign', -1.0)
        self.declare_parameter('yaw_offset_rad', 0.0)
        self.declare_parameter('pitch_offset_rad', 0.0)
        self.declare_parameter('yaw_min_rad', -1.65)
        self.declare_parameter('yaw_max_rad', 1.65)
        self.declare_parameter('pitch_min_rad', -1.00)
        self.declare_parameter('pitch_max_rad', 0.75)

        self._yaw_sign = float(self.get_parameter('yaw_sign').value)
        self._pitch_sign = float(self.get_parameter('pitch_sign').value)
        self._yaw_offset = float(self.get_parameter('yaw_offset_rad').value)
        self._pitch_offset = float(self.get_parameter('pitch_offset_rad').value)
        self._yaw_min = max(-STS3215_MAX_MECH_RAD, float(self.get_parameter('yaw_min_rad').value))
        self._yaw_max = min(STS3215_MAX_MECH_RAD, float(self.get_parameter('yaw_max_rad').value))
        self._pitch_min = max(-STS3215_MAX_MECH_RAD, float(self.get_parameter('pitch_min_rad').value))
        self._pitch_max = min(STS3215_MAX_MECH_RAD, float(self.get_parameter('pitch_max_rad').value))
        if self._yaw_min >= self._yaw_max or self._pitch_min >= self._pitch_max:
            raise ValueError('Invalid Triton head adapter angle limits')

        qos = QoSProfile(
            depth=2,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        self._yaw_pub = self.create_publisher(
            Float32, str(self.get_parameter('yaw_command_topic').value), qos
        )
        self._pitch_pub = self.create_publisher(
            Float32, str(self.get_parameter('pitch_command_topic').value), qos
        )
        self._gaze_sub = self.create_subscription(
            GazeTarget, str(self.get_parameter('gaze_topic').value), self._on_gaze, qos
        )
        self.dropped_expired = 0
        self.dropped_invalid = 0
        self.forwarded = 0

    def _on_gaze(self, msg: GazeTarget) -> None:
        if msg.mode != GazeTarget.MODE_ANGLES:
            return
        raw_yaw = float(msg.gaze_yaw_rad)
        raw_pitch = float(msg.gaze_pitch_rad)
        if not (math.isfinite(raw_yaw) and math.isfinite(raw_pitch)):
            # Drop non-finite commands instead of clamping NaN to 0.0 (which snaps head to center).
            self.dropped_invalid += 1
            return
        now_ns = self.get_clock().now().nanoseconds
        if is_expired(msg.valid_until.sec, msg.valid_until.nanosec, now_ns):
            # Stop publishing so the head MCU watchdog releases the servo safely.
            self.dropped_expired += 1
            return
        yaw_cmd = clamp(
            self._yaw_sign * raw_yaw + self._yaw_offset,
            self._yaw_min,
            self._yaw_max,
        )
        pitch_cmd = clamp(
            self._pitch_sign * raw_pitch + self._pitch_offset,
            self._pitch_min,
            self._pitch_max,
        )
        self._yaw_pub.publish(Float32(data=float(yaw_cmd)))
        self._pitch_pub.publish(Float32(data=float(pitch_cmd)))
        self.forwarded += 1


def main(args=None) -> None:
    rclpy.init(args=args)
    node = TritonHeadAdapterNode()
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
