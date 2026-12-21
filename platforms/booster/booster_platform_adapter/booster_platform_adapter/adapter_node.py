"""Booster K1/T1 ROS 2 platform adapter node.

Supports three SDK backends:
  - `stub`       (default when dry_run:=true): zero-dependency dry-run stub logging SDK calls
  - `python_sdk` (`booster_robotics_sdk_python` B1LocoClient FastDDS RPC)
  - `ros2_rpc`   (`booster_msgs/msg/RpcReqMsg` on `LocoApiTopicReq`, matching robocup_demo)
  - `auto`       (when dry_run:=false: tries `python_sdk`, then `ros2_rpc`)

Subscribes to unified generic-layer outputs:
  - /platform/high_level_action (platform_interfaces/HighLevelAction)
  - /platform/gaze_target       (platform_interfaces/GazeTarget)

Forwards Booster native sensor topics to unified REP-105 generic-layer topics:
  - rt/imu/data      -> /imu/data (and optionally /imu/data_raw)
  - rt/odom          -> /odom
  - rt/joint_states  -> /joint_states
  - rt/tf            -> /tf

Optionally subscribes to Booster native status topics (when `booster_interface` is installed):
  - rt/fall_down     (booster_interface/msg/FallDownState) -> PlatformStatus.fallen / state
  - rt/battery_state (booster_interface/msg/BatteryState)  -> PlatformStatus.battery_*

Publishes unified platform status:
  - /platform/status (platform_interfaces/PlatformStatus)
"""
from __future__ import annotations

import importlib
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

from .sdk_protocol import (
    FallDownStateCode,
    GetUpVersion,
    TOPIC_BATTERY_STATE,
    TOPIC_FALL_DOWN,
    TOPIC_KICK_REFERENCE,
    TOPIC_ROS_IMU,
    TOPIC_ROS_JOINT_STATES,
    TOPIC_ROS_ODOM,
    TOPIC_TF,
    VisualKickVersion,
)
from .sdk_real import BoosterPythonSdkClient, BoosterRos2RpcClient
from .sdk_stub import BoosterSdkInterface, BoosterSdkStub

_VALID_MODELS = ('booster_k1', 'booster_t1')
_VALID_BACKENDS = ('auto', 'stub', 'python_sdk', 'ros2_rpc')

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


def point_in_base_to_gaze_angles(x: float, y: float, z: float) -> Optional[tuple[float, float]]:
    """Convert a 3D point in REP-103 base_link (+X fwd, +Y left, +Z up) to (pitch, yaw).

    REP-103 right-handed conventions (matching Booster K1/T1 head axes):
      - yaw   around +Z: +left, -right
      - pitch around +Y: +down, -up
    """
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        return None
    horiz = math.hypot(x, y)
    if horiz < 1e-6 and abs(z) < 1e-6:
        return None
    yaw = math.atan2(y, x)
    pitch = math.atan2(-z, horiz)
    return pitch, yaw


class BoosterAdapterNode(Node):
    """Platform adapter translating platform_interfaces <-> Booster SDK/topics."""

    def __init__(self, sdk: Optional[BoosterSdkInterface] = None) -> None:
        super().__init__('booster_adapter_node')

        self.declare_parameter('platform_model', 'booster_k1')
        self.declare_parameter('caps_file', '')
        self.declare_parameter('dry_run', True)
        self.declare_parameter('sdk_backend', 'auto')
        self.declare_parameter('sdk_domain_id', 0)
        self.declare_parameter('network_interface', '')
        self.declare_parameter('robot_name', '')
        self.declare_parameter('use_soccer_mode', False)
        self.declare_parameter('visual_kick_version', 'v1')
        self.declare_parameter('get_up_version', 'v1')
        self.declare_parameter('base_frame', 'base_link')

        self.declare_parameter('action_topic', '/platform/high_level_action')
        self.declare_parameter('gaze_topic', '/platform/gaze_target')
        self.declare_parameter('status_topic', '/platform/status')
        self.declare_parameter('command_timeout_s', 0.30)
        self.declare_parameter('status_rate_hz', 10.0)
        self.declare_parameter('mirror_imu_raw', True)

        # Booster native topics -> unified generic-layer topics
        self.declare_parameter('booster_imu_topic', TOPIC_ROS_IMU)
        self.declare_parameter('booster_odom_topic', TOPIC_ROS_ODOM)
        self.declare_parameter('booster_joint_states_topic', TOPIC_ROS_JOINT_STATES)
        self.declare_parameter('booster_tf_topic', TOPIC_TF)
        self.declare_parameter('booster_fall_down_topic', TOPIC_FALL_DOWN)
        self.declare_parameter('booster_battery_topic', TOPIC_BATTERY_STATE)
        self.declare_parameter('booster_kick_topic', TOPIC_KICK_REFERENCE)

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
        self.use_soccer_mode = bool(self.get_parameter('use_soccer_mode').value)
        self.base_frame = str(self.get_parameter('base_frame').value).strip() or 'base_link'
        self.command_timeout_s = float(self.get_parameter('command_timeout_s').value)
        self.caps: Mapping[str, Any] = load_caps(
            model, str(self.get_parameter('caps_file').value).strip()
        )

        self.sdk_backend_name = self._resolve_backend_name()
        self.sdk: BoosterSdkInterface = sdk or self._create_sdk_client(self.sdk_backend_name)

        self._state = PlatformStatus.STATE_STAND
        self._fallen = False
        self._estop_active = False
        self._battery_percentage = -1.0
        self._battery_voltage_v = 0.0
        self._fault_reason = ''
        self._last_vel_rx_ns: Optional[int] = None
        self._velocity_active = False
        self._actions_received = 0
        self._actions_expired = 0

        # Optional TF2 buffer for 3D GazeTarget -> (pitch, yaw) projection
        self._tf_buffer = None
        self._tf_listener = None
        try:
            from tf2_ros import Buffer, TransformListener
            self._tf_buffer = Buffer()
            self._tf_listener = TransformListener(self._tf_buffer, self)
        except ImportError:
            pass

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

        # Sensor relays: rt/* -> unified REP-105 topics.
        # Publish IMU as RELIABLE+VOLATILE so it satisfies both RELIABLE subscribers
        # (e.g. humanoid_safety/safety_node) and BEST_EFFORT subscribers (track_node, vio_localizer).
        imu_pub_qos = QoSProfile(
            depth=5,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        self._imu_pub = self.create_publisher(
            Imu, str(self.get_parameter('out_imu_topic').value), imu_pub_qos
        )
        self._imu_raw_pub = (
            self.create_publisher(
                Imu, str(self.get_parameter('out_imu_raw_topic').value), imu_pub_qos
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

        self._fall_down_sub = None
        self._battery_sub = None
        self._setup_optional_booster_status_subs()

        rate_hz = max(1.0, float(self.get_parameter('status_rate_hz').value))
        self._timer = self.create_timer(1.0 / rate_hz, self._on_timer)

        self.get_logger().info(
            f'BoosterAdapterNode ready (platform_model={self.platform_model}, '
            f'dry_run={self.dry_run}, sdk_backend={self.sdk_backend_name}, '
            f'action_topic={self.get_parameter("action_topic").value})'
        )

    # --------------------------------------------------------- backend factory
    def _resolve_backend_name(self) -> str:
        requested = str(self.get_parameter('sdk_backend').value).strip().lower()
        if requested not in _VALID_BACKENDS:
            raise ValueError(f'sdk_backend must be one of {_VALID_BACKENDS}, got {requested!r}')
        if self.dry_run:
            return 'stub'
        return requested

    def _create_sdk_client(self, backend: str) -> BoosterSdkInterface:
        if backend == 'stub':
            return BoosterSdkStub(logger=lambda msg: self.get_logger().info(msg))

        vk_str = str(self.get_parameter('visual_kick_version').value).strip().lower()
        gu_str = str(self.get_parameter('get_up_version').value).strip().lower()
        vk_ver = VisualKickVersion.kV2 if vk_str == 'v2' else VisualKickVersion.kV1
        gu_ver = GetUpVersion.kV2 if gu_str == 'v2' else GetUpVersion.kV1
        if gu_ver == GetUpVersion.kV2 and self.platform_model != 'booster_k1':
            self.get_logger().warn('GetUpVersion.kV2 is K1-only in Booster SDK; falling back to kV1')
            gu_ver = GetUpVersion.kV1

        domain_id = int(self.get_parameter('sdk_domain_id').value)
        iface = str(self.get_parameter('network_interface').value).strip()
        robot_name = str(self.get_parameter('robot_name').value).strip()
        kick_topic = str(self.get_parameter('booster_kick_topic').value).strip()

        def _make_python_sdk() -> BoosterPythonSdkClient:
            return BoosterPythonSdkClient(
                domain_id=domain_id,
                network_interface=iface,
                robot_name=robot_name,
                visual_kick_version=vk_ver,
                get_up_version=gu_ver,
                ros_node=self,
                kick_topic=kick_topic,
                logger=lambda m: self.get_logger().info(m),
                warn_logger=lambda m: self.get_logger().warn(m),
            )

        def _make_ros2_rpc() -> BoosterRos2RpcClient:
            return BoosterRos2RpcClient(
                ros_node=self,
                robot_name=robot_name,
                visual_kick_version=vk_ver,
                get_up_version=gu_ver,
                kick_topic=kick_topic,
                logger=lambda m: self.get_logger().info(m),
                warn_logger=lambda m: self.get_logger().warn(m),
            )

        if backend == 'python_sdk':
            return _make_python_sdk()
        if backend == 'ros2_rpc':
            return _make_ros2_rpc()

        # auto: try native booster_robotics_sdk_python first, then robocup_demo booster_msgs RPC
        errors: list[str] = []
        for name, factory in (('python_sdk', _make_python_sdk), ('ros2_rpc', _make_ros2_rpc)):
            try:
                client = factory()
                self.sdk_backend_name = name
                return client
            except RuntimeError as exc:
                errors.append(f'{name}: {exc}')
        raise RuntimeError(
            'dry_run:=false requested real Booster SDK backend, but none is installed:\n  - '
            + '\n  - '.join(errors)
        )

    def _setup_optional_booster_status_subs(self) -> None:
        """Subscribe to rt/fall_down and rt/battery_state when booster_interface is installed."""
        try:
            bi_msgs = importlib.import_module('booster_interface.msg')
        except ImportError:
            return
        fall_cls = getattr(bi_msgs, 'FallDownState', None)
        if fall_cls is not None:
            self._fall_down_sub = self.create_subscription(
                fall_cls,
                str(self.get_parameter('booster_fall_down_topic').value),
                self._on_fall_down_msg,
                qos_profile_sensor_data,
            )
        bat_cls = getattr(bi_msgs, 'BatteryState', None)
        if bat_cls is not None:
            self._battery_sub = self.create_subscription(
                bat_cls,
                str(self.get_parameter('booster_battery_topic').value),
                self._on_battery_msg,
                qos_profile_sensor_data,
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

    def _mode_mapping(self) -> dict[int, tuple[str, int]]:
        walk_mode = 'kSoccer' if self.use_soccer_mode else 'kWalking'
        return {
            HighLevelAction.MODE_DAMPING: ('kDamping', PlatformStatus.STATE_DAMPING),
            HighLevelAction.MODE_PREPARE: ('kPrepare', PlatformStatus.STATE_PREPARE),
            HighLevelAction.MODE_STAND: (walk_mode, PlatformStatus.STATE_STAND),
            HighLevelAction.MODE_WALK: (walk_mode, PlatformStatus.STATE_WALK),
            HighLevelAction.MODE_DISABLE: ('kDamping', PlatformStatus.STATE_DAMPING),
        }

    # --------------------------------------------------------------- commands
    def _project_gaze_point_to_angles(self, point_stamped: Any) -> Optional[tuple[float, float]]:
        frame = (point_stamped.header.frame_id or '').strip()
        x = float(point_stamped.point.x)
        y = float(point_stamped.point.y)
        z = float(point_stamped.point.z)
        if frame == self.base_frame:
            return point_in_base_to_gaze_angles(x, y, z)
        if not frame or self._tf_buffer is None:
            return None
        try:
            tf = self._tf_buffer.lookup_transform(
                self.base_frame, frame, rclpy.time.Time()
            )
            t = tf.transform.translation
            q = tf.transform.rotation
            # Rotate vector (x, y, z) by quaternion q and add translation t.
            tx = 2.0 * (q.y * z - q.z * y)
            ty = 2.0 * (q.z * x - q.x * z)
            tz = 2.0 * (q.x * y - q.y * x)
            rx = x + q.w * tx + (q.y * tz - q.z * ty) + t.x
            ry = y + q.w * ty + (q.z * tx - q.x * tz) + t.y
            rz = z + q.w * tz + (q.x * ty - q.y * tx) + t.z
            return point_in_base_to_gaze_angles(rx, ry, rz)
        except Exception:
            return None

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
            projected = self._project_gaze_point_to_angles(gaze.target_point)
            if projected is not None:
                pitch, yaw = self._clamp_head(projected[0], projected[1])
                self.sdk.rotate_head(pitch, yaw)
            else:
                pt = gaze.target_point
                frame = pt.header.frame_id or 'odom'
                self.sdk.rotate_head_to_point(
                    frame, float(pt.point.x), float(pt.point.y), float(pt.point.z)
                )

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

        mode_map = self._mode_mapping()
        if msg.mode_request == HighLevelAction.MODE_GETUP:
            self._state = PlatformStatus.STATE_GETUP
            self.sdk.get_up()
        elif msg.mode_request in mode_map:
            booster_mode, next_state = mode_map[msg.mode_request]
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
        self._imu_pub.publish(msg)
        if self._imu_raw_pub is not None:
            self._imu_raw_pub.publish(msg)

    def _on_rt_odom(self, msg: Odometry) -> None:
        self._odom_pub.publish(msg)

    def _on_rt_joint_states(self, msg: JointState) -> None:
        self._joint_pub.publish(msg)

    def _on_rt_tf(self, msg: TFMessage) -> None:
        self._tf_pub.publish(msg)

    def _on_fall_down_msg(self, msg: Any) -> None:
        """Map booster_interface/msg/FallDownState to unified PlatformStatus fields."""
        code = int(getattr(msg, 'fall_down_state', FallDownStateCode.IS_READY))
        if code == FallDownStateCode.IS_FALLING:
            self._fallen = True
            self._state = PlatformStatus.STATE_FALLING
        elif code == FallDownStateCode.HAS_FALLEN:
            self._fallen = True
            self._state = PlatformStatus.STATE_FALLEN
        elif code == FallDownStateCode.IS_GETTING_UP:
            self._fallen = True
            self._state = PlatformStatus.STATE_GETUP
        else:
            self._fallen = False
            if self._state in (
                PlatformStatus.STATE_FALLING,
                PlatformStatus.STATE_FALLEN,
                PlatformStatus.STATE_GETUP,
            ):
                self._state = PlatformStatus.STATE_STAND

    def _on_battery_msg(self, msg: Any) -> None:
        """Map booster_interface/msg/BatteryState to unified PlatformStatus fields."""
        soc = getattr(msg, 'soc', None)
        voltage = getattr(msg, 'voltage', None)
        if soc is not None and math.isfinite(float(soc)):
            self._battery_percentage = clamp(float(soc), 0.0, 100.0)
        if voltage is not None and math.isfinite(float(voltage)):
            self._battery_voltage_v = max(0.0, float(voltage))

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
        status.header.frame_id = self.base_frame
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
        status.battery_percentage = float(self._battery_percentage)
        status.battery_voltage_v = float(self._battery_voltage_v)
        status.fault_reason = self._fault_reason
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
