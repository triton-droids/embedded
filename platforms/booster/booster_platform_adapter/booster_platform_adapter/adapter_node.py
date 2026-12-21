"""Booster K1/T1 ROS 2 platform adapter skeleton node.

Subscribes to unified generic-layer outputs:
  - /platform/high_level_action (platform_interfaces/HighLevelAction)
  - /platform/gaze_target       (platform_interfaces/GazeTarget)

Translates them (with valid_until deadline checks and platform_caps clamping)
into Booster SDK calls via BoosterSdkInterface (stubbed by default, no
booster_robotics_sdk dependency).

Forwards Booster native sensor topics to unified REP-105 generic-layer topics:
  - rt/imu/data      -> /imu/data (and optionally /imu/data_raw)
  - rt/odom          -> /odom
  - rt/joint_states  -> /joint_states
  - rt/tf            -> /tf

Publishes unified platform status:
  - /platform/status (platform_interfaces/PlatformStatus)
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Optional

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
import yaml

from nav_msgs.msg import Odometry
from platform_interfaces.msg import GazeTarget, HighLevelAction, PlatformStatus
from sensor_msgs.msg import Imu, JointState
from tf2_msgs.msg import TFMessage

from .sdk_stub import BoosterSdkInterface, BoosterSdkStub

_VALID_MODELS = ('booster_k1', 'booster_t1')

_KICK_TYPE_NAMES = {
    HighLevelAction.KICK_NONE: 'none',
    HighLevelAction.KICK_KICK: 'kick',
    HighLevelAction.KICK_PASS: 'pass',
}

_FOOT_NAMES = {
    HighLevelAction.FOOT_AUTO: 'auto',
    HighLevelAction.FOOT_LEFT: 'left',
    HighLevelAction.FOOT_RIGHT: 'right',
}

_MODE_TO_BOOSTER = {
    HighLevelAction.MODE_DAMPING: ('kDamping', PlatformStatus.STATE_DAMPING),
    HighLevelAction.MODE_PREPARE: ('kPrepare', PlatformStatus.STATE_PREPARE),
    HighLevelAction.MODE_STAND: ('kWalking', PlatformStatus.STATE_STAND),
    HighLevelAction.MODE_WALK: ('kWalking', PlatformStatus.STATE_WALK),
    HighLevelAction.MODE_DISABLE: ('kDamping', PlatformStatus.STATE_DAMPING),
}

_DEFAULT_CAPS = {
    'locomotion': {'max_vx_m_s': 1.0, 'max_vy_m_s': 0.3, 'max_wz_rad_s': 1.0},
    'head': {
        'yaw_min_rad': -1.0,
        'yaw_max_rad': 1.0,
        'pitch_min_rad': -0.3,
        'pitch_max_rad': 0.8,
    },
}


def default_caps_path(platform_model: str) -> Optional[Path]:
    """Locate platforms/booster/platform_caps_{k1,t1}.yaml by walking parent directories."""
    suffix = 'k1' if platform_model == 'booster_k1' else 't1'
    rel = Path('platforms') / 'booster' / f'platform_caps_{suffix}.yaml'
    here = Path(__file__).resolve()
    for parent in (here.parent, *here.parents):
        candidate = parent / rel
        if candidate.is_file():
            return candidate
    cwd_candidate = Path.cwd() / rel
    if cwd_candidate.is_file():
        return cwd_candidate
    return None


def load_caps(platform_model: str, caps_file: str = '') -> dict[str, Any]:
    """Load platform_caps YAML, falling back to conservative defaults if unavailable."""
    path = Path(caps_file) if caps_file else default_caps_path(platform_model)
    if path is not None and path.is_file():
        data = yaml.safe_load(path.read_text(encoding='utf-8'))
        if isinstance(data, dict):
            return data
    return dict(_DEFAULT_CAPS)


def clamp(value: float, low: float, high: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return max(low, min(high, value))


def is_stamp_expired(valid_until_sec: int, valid_until_nanosec: int, now_ns: int) -> bool:
    """Return True if a non-zero valid_until deadline has already passed."""
    if valid_until_sec == 0 and valid_until_nanosec == 0:
        return False
    deadline_ns = int(valid_until_sec) * 1_000_000_000 + int(valid_until_nanosec)
    return now_ns > deadline_ns


class BoosterAdapterNode(Node):
    """Platform adapter skeleton translating platform_interfaces <-> Booster SDK/topics."""

    def __init__(self, sdk: Optional[BoosterSdkInterface] = None) -> None:
        super().__init__('booster_adapter_node')

        self.declare_parameter('platform_model', 'booster_k1')
        self.declare_parameter('caps_file', '')
        self.declare_parameter('dry_run', True)
        self.declare_parameter('action_topic', '/platform/high_level_action')
        self.declare_parameter('gaze_topic', '/platform/gaze_target')
        self.declare_parameter('status_topic', '/platform/status')
        self.declare_parameter('command_timeout_s', 0.30)
        self.declare_parameter('status_rate_hz', 10.0)
        self.declare_parameter('mirror_imu_raw', True)

        # Booster native topics -> unified generic-layer topics
        self.declare_parameter('booster_imu_topic', 'rt/imu/data')
        self.declare_parameter('booster_odom_topic', 'rt/odom')
        self.declare_parameter('booster_joint_states_topic', 'rt/joint_states')
        self.declare_parameter('booster_tf_topic', 'rt/tf')
        self.declare_parameter('out_imu_topic', '/imu/data')
        self.declare_parameter('out_imu_raw_topic', '/imu/data_raw')
        self.declare_parameter('out_odom_topic', '/odom')
        self.declare_parameter('out_joint_states_topic', '/joint_states')
        self.declare_parameter('out_tf_topic', '/tf')

        model = str(self.get_parameter('platform_model').value).strip().lower()
        if model not in _VALID_MODELS:
            raise ValueError(f'platform_model must be one of {_VALID_MODELS}, got {model!r}')
        self.platform_model = model
        self.dry_run = bool(self.get_parameter('dry_run').value)
        self.command_timeout_s = float(self.get_parameter('command_timeout_s').value)
        self.caps: Mapping[str, Any] = load_caps(
            model, str(self.get_parameter('caps_file').value).strip()
        )
        self.sdk: BoosterSdkInterface = sdk or BoosterSdkStub(
            logger=lambda msg: self.get_logger().info(msg)
        )

        self._state = PlatformStatus.STATE_STAND
        self._fallen = False
        self._estop_active = False
        self._last_vel_rx_ns: Optional[int] = None
        self._velocity_active = False
        self._actions_received = 0
        self._actions_expired = 0

        cmd_qos = QoSProfile(
            depth=2,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        self._action_sub = self.create_subscription(
            HighLevelAction,
            str(self.get_parameter('action_topic').value),
            self._on_action,
            cmd_qos,
        )
        self._gaze_sub = self.create_subscription(
            GazeTarget,
            str(self.get_parameter('gaze_topic').value),
            self._on_gaze,
            cmd_qos,
        )
        self._status_pub = self.create_publisher(
            PlatformStatus,
            str(self.get_parameter('status_topic').value),
            cmd_qos,
        )

        # Sensor relays: rt/* -> unified REP-105 topics
        self._imu_pub = self.create_publisher(
            Imu, str(self.get_parameter('out_imu_topic').value), qos_profile_sensor_data
        )
        self._imu_raw_pub = (
            self.create_publisher(
                Imu, str(self.get_parameter('out_imu_raw_topic').value), qos_profile_sensor_data
            )
            if bool(self.get_parameter('mirror_imu_raw').value)
            else None
        )
        self._odom_pub = self.create_publisher(
            Odometry, str(self.get_parameter('out_odom_topic').value), 10
        )
        self._joint_pub = self.create_publisher(
            JointState, str(self.get_parameter('out_joint_states_topic').value), 10
        )
        self._tf_pub = self.create_publisher(
            TFMessage, str(self.get_parameter('out_tf_topic').value), 10
        )

        self._rt_imu_sub = self.create_subscription(
            Imu,
            str(self.get_parameter('booster_imu_topic').value),
            self._on_rt_imu,
            qos_profile_sensor_data,
        )
        self._rt_odom_sub = self.create_subscription(
            Odometry,
            str(self.get_parameter('booster_odom_topic').value),
            self._on_rt_odom,
            qos_profile_sensor_data,
        )
        self._rt_joint_sub = self.create_subscription(
            JointState,
            str(self.get_parameter('booster_joint_states_topic').value),
            self._on_rt_joint_states,
            qos_profile_sensor_data,
        )
        self._rt_tf_sub = self.create_subscription(
            TFMessage,
            str(self.get_parameter('booster_tf_topic').value),
            self._on_rt_tf,
            10,
        )

        rate_hz = max(1.0, float(self.get_parameter('status_rate_hz').value))
        self._timer = self.create_timer(1.0 / rate_hz, self._on_timer)

        self.get_logger().info(
            f'BoosterAdapterNode ready (platform_model={self.platform_model}, '
            f'dry_run={self.dry_run}, action_topic={self.get_parameter("action_topic").value})'
        )

    # ------------------------------------------------------------------ limits
    def _clamp_velocity(self, vx: float, vy: float, wz: float) -> tuple[float, float, float]:
        loco = self.caps.get('locomotion', _DEFAULT_CAPS['locomotion'])
        max_vx = float(loco.get('max_vx_m_s') or 1.0)
        max_vy = float(loco.get('max_vy_m_s') or 0.0)
        max_wz = float(loco.get('max_wz_rad_s') or 1.0)
        return (
            clamp(vx, -max_vx, max_vx),
            clamp(vy, -max_vy, max_vy),
            clamp(wz, -max_wz, max_wz),
        )

    def _clamp_head(self, pitch: float, yaw: float) -> tuple[float, float]:
        head = self.caps.get('head', _DEFAULT_CAPS['head'])
        yaw_min = float(head.get('yaw_min_rad', -1.0))
        yaw_max = float(head.get('yaw_max_rad', 1.0))
        pitch_min = float(head.get('pitch_min_rad', -0.3))
        pitch_max = float(head.get('pitch_max_rad', 0.8))
        return clamp(pitch, pitch_min, pitch_max), clamp(yaw, yaw_min, yaw_max)

    # --------------------------------------------------------------- commands
    def _dispatch_gaze(self, gaze: GazeTarget, now_ns: int) -> None:
        if gaze.mode == GazeTarget.MODE_NONE:
            return
        if is_stamp_expired(gaze.valid_until.sec, gaze.valid_until.nanosec, now_ns):
            self.get_logger().warn('Dropped expired GazeTarget (valid_until passed)')
            return
        if gaze.mode == GazeTarget.MODE_ANGLES:
            pitch, yaw = self._clamp_head(float(gaze.gaze_pitch_rad), float(gaze.gaze_yaw_rad))
            self.sdk.rotate_head(pitch, yaw)
        elif gaze.mode == GazeTarget.MODE_POINT_3D:
            pt = gaze.target_point
            frame = pt.header.frame_id or 'odom'
            self.sdk.rotate_head_to_point(frame, float(pt.point.x), float(pt.point.y), float(pt.point.z))

    def _on_gaze(self, msg: GazeTarget) -> None:
        now_ns = self.get_clock().now().nanoseconds
        self._dispatch_gaze(msg, now_ns)

    def _on_action(self, msg: HighLevelAction) -> None:
        now_ns = self.get_clock().now().nanoseconds
        self._actions_received += 1

        # DAMPING / DISABLE are always permitted even if valid_until expired.
        is_safe_stop = msg.mode_request in (
            HighLevelAction.MODE_DAMPING,
            HighLevelAction.MODE_DISABLE,
        )
        if not is_safe_stop and is_stamp_expired(msg.valid_until.sec, msg.valid_until.nanosec, now_ns):
            self._actions_expired += 1
            self.get_logger().warn(
                'Dropped expired HighLevelAction (valid_until passed); sending zero Move()'
            )
            self._velocity_active = False
            self.sdk.move(0.0, 0.0, 0.0)
            return

        if msg.mode_request == HighLevelAction.MODE_GETUP:
            self._state = PlatformStatus.STATE_GETUP
            self.sdk.get_up()
        elif msg.mode_request in _MODE_TO_BOOSTER:
            booster_mode, next_state = _MODE_TO_BOOSTER[msg.mode_request]
            self._state = next_state
            self.sdk.change_mode(booster_mode)

        if msg.velocity_valid and not is_safe_stop:
            vx, vy, wz = self._clamp_velocity(float(msg.vx), float(msg.vy), float(msg.wz))
            self._last_vel_rx_ns = now_ns
            self._velocity_active = abs(vx) > 1e-4 or abs(vy) > 1e-4 or abs(wz) > 1e-4
            if self._velocity_active and self._state == PlatformStatus.STATE_STAND:
                self._state = PlatformStatus.STATE_WALK
            self.sdk.move(vx, vy, wz)

        if msg.gaze_valid:
            self._dispatch_gaze(msg.gaze, now_ns)

        if msg.kick_type in (HighLevelAction.KICK_KICK, HighLevelAction.KICK_PASS) and not is_safe_stop:
            self._state = PlatformStatus.STATE_KICK
            self.sdk.visual_kick(
                _KICK_TYPE_NAMES[msg.kick_type],
                _FOOT_NAMES.get(msg.kick_foot, 'auto'),
                float(msg.kick_direction_rad),
                float(msg.kick_ball_speed_m_s),
            )

    # ----------------------------------------------------------- sensor relay
    def _on_rt_imu(self, msg: Imu) -> None:
        # TODO(booster_robotics_sdk): verify Booster rt/imu/data frame_id matches REP-105 imu_link.
        self._imu_pub.publish(msg)
        if self._imu_raw_pub is not None:
            self._imu_raw_pub.publish(msg)

    def _on_rt_odom(self, msg: Odometry) -> None:
        # TODO(booster_robotics_sdk): normalize child_frame_id (trunk -> base_footprint/base_link).
        self._odom_pub.publish(msg)

    def _on_rt_joint_states(self, msg: JointState) -> None:
        self._joint_pub.publish(msg)

    def _on_rt_tf(self, msg: TFMessage) -> None:
        # TODO(booster_robotics_sdk): normalize Booster frame names to REP-105 chain
        # (odom -> base_footprint -> base_link -> ... -> camera_*_optical_frame).
        self._tf_pub.publish(msg)

    # -------------------------------------------------------- watchdog & status
    def _on_timer(self) -> None:
        now = self.get_clock().now()
        now_ns = now.nanoseconds
        if (
            self._velocity_active
            and self._last_vel_rx_ns is not None
            and (now_ns - self._last_vel_rx_ns) * 1e-9 > self.command_timeout_s
        ):
            self._velocity_active = False
            if self._state == PlatformStatus.STATE_WALK:
                self._state = PlatformStatus.STATE_STAND
            self.get_logger().warn('Velocity command watchdog expired; zeroing Move()')
            self.sdk.move(0.0, 0.0, 0.0)

        status = PlatformStatus()
        status.header.stamp = now.to_msg()
        status.header.frame_id = 'base_link'
        status.platform_name = self.platform_model
        status.state = self._state
        status.fallen = self._fallen
        status.estop_active = self._estop_active
        status.ready_for_commands = (
            not self._fallen
            and not self._estop_active
            and self._state
            in (
                PlatformStatus.STATE_STAND,
                PlatformStatus.STATE_WALK,
                PlatformStatus.STATE_PREPARE,
            )
        )
        status.battery_percentage = -1.0  # TODO(booster_robotics_sdk): populate from rt/low_state
        status.battery_voltage_v = 0.0
        status.fault_reason = ''
        self._status_pub.publish(status)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = BoosterAdapterNode()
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
