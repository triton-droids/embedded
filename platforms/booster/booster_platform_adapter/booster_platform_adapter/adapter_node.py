"""Booster K1/T1 ROS 2 platform adapter node.

Supports three SDK backends:
  - `stub`       (default when dry_run:=true): zero-dependency dry-run stub logging SDK calls
  - `python_sdk` (`booster_robotics_sdk_python` B1LocoClient FastDDS RPC)
  - `ros2_rpc`   (`booster_msgs/msg/RpcReqMsg` on `LocoApiTopicReq`, matching robocup_demo)
  - `auto`       (when dry_run:=false: tries `python_sdk`, then `ros2_rpc`)

Subscribes to unified generic-layer outputs:
  - /platform/high_level_action (platform_interfaces/HighLevelAction)
  - /platform/gaze_target       (platform_interfaces/GazeTarget)
  - /safety/estop               (std_msgs/Bool, RELIABLE + TRANSIENT_LOCAL)

Forwards Booster native sensor topics to unified REP-105 generic-layer topics:
  - rt/imu/data      -> /imu/data (and optionally /imu/data_raw)
  - rt/low_state     -> fallback /imu/data when rt/imu/data is absent (requires booster_interface)
  - rt/odom          -> /odom (and broadcasts odom -> base_link TF when rt/tf omits it)
  - rt/joint_states  -> /joint_states
  - rt/tf, rt/tf_static -> /tf, /tf_static (normalizing Booster `trunk` -> `base_link`)
  - static TF        -> base_link -> base_footprint (REP-105 ground projection for BT/avoidance)

Optionally subscribes to Booster native status topics (when `booster_interface` is installed):
  - rt/fall_down     (booster_interface/msg/FallDownState) -> PlatformStatus.fallen / state
  - rt/battery_state (booster_interface/msg/BatteryState)  -> PlatformStatus.battery_*

Publishes unified platform & BT compatibility status:
  - /platform/status     (platform_interfaces/PlatformStatus)
  - /mode_manager/state  (std_msgs/String JSON, TRANSIENT_LOCAL, for task_bt_node)
  - /walk/status         (std_msgs/String JSON, for task_bt_node kick/standing checks)
"""
from __future__ import annotations

from collections import deque
import importlib
import json
import math
from pathlib import Path
import signal
import threading
import time
from typing import Any, Callable, Mapping, Optional

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
import yaml

from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from platform_interfaces.msg import GazeTarget, HighLevelAction, PlatformStatus
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Bool, String
from tf2_msgs.msg import TFMessage

from .sdk_protocol import (
    FallDownStateCode,
    GetUpVersion,
    RobotMode,
    TOPIC_BATTERY_STATE,
    TOPIC_FALL_DOWN,
    TOPIC_KICK_REFERENCE,
    TOPIC_LOW_STATE,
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
_VALID_TRI_MODES = ('auto', 'true', 'false')
_VALID_ESTOP_MODES = ('kDamping', 'kPrepare')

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

_DEFAULT_BASE_HEIGHT_M = {
    'booster_k1': 0.50,
    'booster_t1': 0.65,
}

_STATE_TO_BT_MODE = {
    PlatformStatus.STATE_DAMPING: 'damping',
    PlatformStatus.STATE_PREPARE: 'prepare',
    PlatformStatus.STATE_STAND: 'stand',
    PlatformStatus.STATE_WALK: 'walk',
    PlatformStatus.STATE_KICK: 'kick',
    PlatformStatus.STATE_FALLING: 'falling',
    PlatformStatus.STATE_FALLEN: 'fallen',
    PlatformStatus.STATE_GETUP: 'getup',
    PlatformStatus.STATE_FAULT: 'fault',
    PlatformStatus.STATE_ESTOP: 'estop',
    PlatformStatus.STATE_UNKNOWN: 'unknown',
}


def default_caps_path(platform_model: str) -> Optional[Path]:
    """Locate platform_caps_{k1,t1}.yaml from installed share dir first, then repo tree."""
    suffix = 'k1' if platform_model == 'booster_k1' else 't1'
    filename = f'platform_caps_{suffix}.yaml'

    # 1. Installed package share directory (works in isolated Booster installs).
    try:
        from ament_index_python.packages import get_package_share_directory

        share_candidate = (
            Path(get_package_share_directory('booster_platform_adapter')) / 'config' / filename
        )
        if share_candidate.is_file():
            return share_candidate
    except Exception:
        pass

    # 2. Source-tree fallbacks.
    rel = Path('platforms') / 'booster' / filename
    here = Path(__file__).resolve()
    for parent in (here.parent, *here.parents):
        candidate = parent / rel
        if candidate.is_file():
            return candidate
    cwd_candidate = Path.cwd() / rel
    if cwd_candidate.is_file():
        return cwd_candidate
    return None


def _resolve_caps_path(platform_model: str, caps_file: str = '') -> Optional[Path]:
    """Resolve explicit caps_file or default platform_caps_{k1,t1}.yaml."""
    raw = (caps_file or '').strip()
    if raw:
        direct = Path(raw)
        if direct.is_file():
            return direct
        basename = direct.name
        try:
            from ament_index_python.packages import get_package_share_directory

            share_candidate = (
                Path(get_package_share_directory('booster_platform_adapter')) / 'config' / basename
            )
            if share_candidate.is_file():
                return share_candidate
        except Exception:
            pass
        here = Path(__file__).resolve()
        for parent in (here.parent, *here.parents):
            for candidate in (parent / raw, parent / 'platforms' / 'booster' / basename):
                if candidate.is_file():
                    return candidate
        raise FileNotFoundError(
            f'Explicit booster caps_file {raw!r} not found in cwd, installed share/config, or repo tree'
        )
    return default_caps_path(platform_model)


def load_caps(platform_model: str, caps_file: str = '') -> dict[str, Any]:
    """Load platform_caps YAML; fail fast if an explicit caps_file cannot be found."""
    path = _resolve_caps_path(platform_model, caps_file)
    if path is not None and path.is_file():
        data = yaml.safe_load(path.read_text(encoding='utf-8'))
        if isinstance(data, dict):
            return data
    return {
        'locomotion': dict(_DEFAULT_CAPS['locomotion']),
        'head': dict(_DEFAULT_CAPS['head']),
    }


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


def effective_deadline_ns(
    valid_until_sec: int,
    valid_until_nanosec: int,
    now_ns: int,
    max_lifetime_s: float,
) -> int:
    """Cap an action's effective deadline to now + max_lifetime_s."""
    max_cap_ns = now_ns + int(max(0.05, float(max_lifetime_s)) * 1_000_000_000)
    if valid_until_sec == 0 and valid_until_nanosec == 0:
        return max_cap_ns
    upstream_ns = int(valid_until_sec) * 1_000_000_000 + int(valid_until_nanosec)
    return min(upstream_ns, max_cap_ns)


def _norm_topic(name: str) -> str:
    return name.strip().lstrip('/')


def _normalize_frame(frame_id: str, trunk_frame: str, base_frame: str) -> str:
    stripped = (frame_id or '').strip()
    if trunk_frame and stripped.lstrip('/') == trunk_frame.lstrip('/'):
        return base_frame
    return stripped


def rpy_to_quaternion(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    """Convert ZYX Euler (roll, pitch, yaw) in radians to quaternion (x, y, z, w)."""
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    qw = cr * cp * cy + sr * sp * sy
    return qx, qy, qz, qw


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


class _SdkDispatcher:
    """Non-blocking single-worker SDK RPC dispatcher with coalescing & estop preemption."""

    def __init__(
        self,
        sdk: BoosterSdkInterface,
        async_enabled: bool,
        warn_logger: Optional[Callable[[str], None]] = None,
        warn_throttle_s: float = 2.0,
    ) -> None:
        self._sdk = sdk
        self.async_enabled = bool(async_enabled)
        self._warn = warn_logger
        self._warn_throttle_s = max(0.0, float(warn_throttle_s))
        self._last_warn_by_key: dict[str, float] = {}
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._stop = False
        self._busy = False
        self._priority_queue: deque[Callable[[], Any]] = deque()
        self._discrete_queue: deque[Callable[[], Any]] = deque()
        self._latest_move: Optional[tuple[float, float, float]] = None
        self._latest_head: Optional[Callable[[], Any]] = None
        self._thread: Optional[threading.Thread] = None
        if self.async_enabled:
            self._thread = threading.Thread(
                target=self._worker_loop,
                name='booster-sdk-worker',
                daemon=True,
            )
            self._thread.start()

    def _warn_throttled(self, key: str, msg: str) -> None:
        if self._warn is None:
            return
        now = time.monotonic()
        last = self._last_warn_by_key.get(key, -1e9)
        if now - last >= self._warn_throttle_s:
            self._last_warn_by_key[key] = now
            self._warn(msg)

    def _safe_run(self, fn: Callable[[], Any]) -> None:
        try:
            fn()
        except Exception as exc:
            self._warn_throttled(type(exc).__name__, f'Booster SDK call failed: {exc}')

    def _has_work_locked(self) -> bool:
        return bool(
            self._priority_queue
            or self._discrete_queue
            or self._latest_move is not None
            or self._latest_head is not None
        )

    def _worker_loop(self) -> None:
        while True:
            with self._cond:
                while not self._stop and not self._has_work_locked():
                    self._cond.wait(timeout=0.1)
                if self._stop and not self._has_work_locked():
                    return
                self._busy = True
                if self._priority_queue:
                    task = self._priority_queue.popleft()
                elif self._discrete_queue:
                    task = self._discrete_queue.popleft()
                elif self._latest_move is not None:
                    vx, vy, vyaw = self._latest_move
                    self._latest_move = None
                    task = lambda vx=vx, vy=vy, vyaw=vyaw: self._sdk.move(vx, vy, vyaw)
                elif self._latest_head is not None:
                    task = self._latest_head
                    self._latest_head = None
                else:
                    self._busy = False
                    continue

            self._safe_run(task)

            with self._cond:
                self._busy = False
                if not self._has_work_locked():
                    self._cond.notify_all()

    def dispatch_move(self, vx: float, vy: float, vyaw: float) -> None:
        if not self.async_enabled:
            self._safe_run(lambda: self._sdk.move(vx, vy, vyaw))
            return
        with self._cond:
            if self._stop:
                return
            self._latest_move = (float(vx), float(vy), float(vyaw))
            self._cond.notify()

    def dispatch_head(self, fn: Callable[[], Any]) -> None:
        if not self.async_enabled:
            self._safe_run(fn)
            return
        with self._cond:
            if self._stop:
                return
            self._latest_head = fn
            self._cond.notify()

    def dispatch_discrete(self, fn: Callable[[], Any]) -> None:
        if not self.async_enabled:
            self._safe_run(fn)
            return
        with self._cond:
            if self._stop:
                return
            self._discrete_queue.append(fn)
            self._cond.notify()

    def preempt_safe_stop(
        self,
        stop_kick: bool,
        mode_task: Optional[Callable[[], Any]],
    ) -> None:
        tasks: list[Callable[[], Any]] = [lambda: self._sdk.move(0.0, 0.0, 0.0)]
        if stop_kick:
            tasks.append(self._sdk.stop_visual_kick)
        if mode_task is not None:
            tasks.append(mode_task)

        if not self.async_enabled:
            for fn in tasks:
                self._safe_run(fn)
            return
        with self._cond:
            if self._stop:
                return
            self._latest_move = None
            self._latest_head = None
            self._discrete_queue.clear()
            for fn in tasks:
                self._priority_queue.append(fn)
            self._cond.notify()

    def flush(self, timeout_s: float = 1.0) -> bool:
        if not self.async_enabled:
            return True
        with self._cond:
            return self._cond.wait_for(
                lambda: not self._busy and not self._has_work_locked(),
                timeout=max(0.0, float(timeout_s)),
            )

    def close(self, timeout_s: float = 1.0) -> None:
        if not self.async_enabled or self._thread is None:
            return
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        self._thread.join(timeout=max(0.0, float(timeout_s)))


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
        self.declare_parameter('base_footprint_frame', 'base_footprint')
        self.declare_parameter('odom_frame', 'odom')
        self.declare_parameter('trunk_frame', 'trunk')
        self.declare_parameter('base_height_m', -1.0)
        self.declare_parameter('publish_odom_tf', True)
        self.declare_parameter('publish_base_footprint_tf', True)

        # Safety & concurrency controls
        self.declare_parameter('estop_topic', '/safety/estop')
        self.declare_parameter('require_estop_mode', 'auto')
        self.declare_parameter('estop_mode', 'kDamping')
        self.declare_parameter('async_sdk_dispatch', 'auto')
        self.declare_parameter('gaze_dedup_window_s', 0.15)
        self.declare_parameter('kick_duration_s', 1.5)
        self.declare_parameter('max_action_lifetime_s', 1.0)
        self.declare_parameter('restamp_imu_to_local_clock', False)

        self.declare_parameter('action_topic', '/platform/high_level_action')
        self.declare_parameter('gaze_topic', '/platform/gaze_target')
        self.declare_parameter('status_topic', '/platform/status')
        self.declare_parameter('publish_mode_state', True)
        self.declare_parameter('mode_state_topic', '/mode_manager/state')
        self.declare_parameter('publish_walk_status', True)
        self.declare_parameter('walk_status_topic', '/walk/status')
        self.declare_parameter('command_timeout_s', 0.30)
        self.declare_parameter('status_rate_hz', 10.0)
        self.declare_parameter('mirror_imu_raw', True)

        # Booster native topics -> unified generic-layer topics
        # Optional prefix override (e.g. '/' rewrites default 'rt/X' -> '/X' across all native topics).
        self.declare_parameter('booster_topic_prefix', '')
        self.declare_parameter('booster_imu_topic', TOPIC_ROS_IMU)
        self.declare_parameter('booster_low_state_topic', TOPIC_LOW_STATE)
        self.declare_parameter('booster_odom_topic', TOPIC_ROS_ODOM)
        self.declare_parameter('booster_joint_states_topic', TOPIC_ROS_JOINT_STATES)
        self.declare_parameter('booster_tf_topic', TOPIC_TF)
        self.declare_parameter('booster_tf_static_topic', 'rt/tf_static')
        self.declare_parameter('booster_fall_down_topic', TOPIC_FALL_DOWN)
        self.declare_parameter('booster_battery_topic', TOPIC_BATTERY_STATE)
        self.declare_parameter('booster_kick_topic', TOPIC_KICK_REFERENCE)

        self.declare_parameter('out_imu_topic', '/imu/data')
        self.declare_parameter('out_imu_raw_topic', '/imu/data_raw')
        self.declare_parameter('out_odom_topic', '/odom')
        self.declare_parameter('out_joint_states_topic', '/joint_states')
        self.declare_parameter('out_tf_topic', '/tf')
        self.declare_parameter('out_tf_static_topic', '/tf_static')

        model = str(self.get_parameter('platform_model').value).strip().lower()
        if model not in _VALID_MODELS:
            raise ValueError(f'platform_model must be one of {_VALID_MODELS}, got {model!r}')
        self.platform_model = model
        self.dry_run = bool(self.get_parameter('dry_run').value)
        self.use_soccer_mode = bool(self.get_parameter('use_soccer_mode').value)
        self.base_frame = str(self.get_parameter('base_frame').value).strip() or 'base_link'
        self._base_footprint_frame = (
            str(self.get_parameter('base_footprint_frame').value).strip() or 'base_footprint'
        )
        self._odom_frame = str(self.get_parameter('odom_frame').value).strip() or 'odom'
        self._trunk_frame = str(self.get_parameter('trunk_frame').value).strip()
        raw_height = float(self.get_parameter('base_height_m').value)
        self._base_height_m = (
            raw_height if raw_height >= 0.0 else _DEFAULT_BASE_HEIGHT_M.get(model, 0.50)
        )
        self._publish_odom_tf = bool(self.get_parameter('publish_odom_tf').value)
        self._publish_base_footprint_tf = bool(
            self.get_parameter('publish_base_footprint_tf').value
        )
        self._restamp_imu = bool(self.get_parameter('restamp_imu_to_local_clock').value)
        self.command_timeout_s = float(self.get_parameter('command_timeout_s').value)
        self._gaze_dedup_window_s = max(0.0, float(self.get_parameter('gaze_dedup_window_s').value))
        self._kick_duration_s = max(0.1, float(self.get_parameter('kick_duration_s').value))
        self._max_action_lifetime_s = max(
            0.05, float(self.get_parameter('max_action_lifetime_s').value)
        )

        estop_mode = str(self.get_parameter('estop_mode').value).strip()
        if estop_mode not in _VALID_ESTOP_MODES:
            raise ValueError(f'estop_mode must be one of {_VALID_ESTOP_MODES}, got {estop_mode!r}')
        self._estop_mode = estop_mode

        req_estop_mode = str(self.get_parameter('require_estop_mode').value).strip().lower()
        if req_estop_mode not in _VALID_TRI_MODES:
            raise ValueError(
                f'require_estop_mode must be one of {_VALID_TRI_MODES}, got {req_estop_mode!r}'
            )
        self._require_estop = (not self.dry_run) if req_estop_mode == 'auto' else (
            req_estop_mode == 'true'
        )

        async_mode = str(self.get_parameter('async_sdk_dispatch').value).strip().lower()
        if async_mode not in _VALID_TRI_MODES:
            raise ValueError(
                f'async_sdk_dispatch must be one of {_VALID_TRI_MODES}, got {async_mode!r}'
            )
        async_enabled = (sdk is None) if async_mode == 'auto' else (async_mode == 'true')

        caps_file_param = str(self.get_parameter('caps_file').value).strip()
        self._caps_source_path = _resolve_caps_path(model, caps_file_param)
        self.caps: Mapping[str, Any] = load_caps(model, caps_file_param)

        self.sdk_backend_name = self._resolve_backend_name()
        self.sdk: BoosterSdkInterface = sdk or self._create_sdk_client(self.sdk_backend_name)
        self._dispatcher = _SdkDispatcher(
            self.sdk,
            async_enabled=async_enabled,
            warn_logger=lambda m: self.get_logger().warn(m),
        )

        self._mode_cache_lock = threading.Lock()
        self._estop_received: Optional[bool] = None
        self._estop_active = self._is_estopped()
        self._state = (
            PlatformStatus.STATE_ESTOP if self._estop_active else PlatformStatus.STATE_STAND
        )
        self._fallen = False
        self._battery_percentage = -1.0
        self._battery_voltage_v = 0.0
        self._fault_reason = ''
        self._last_vel_rx_ns: Optional[int] = None
        self._vel_deadline_ns: Optional[int] = None
        self._velocity_active = False
        self._last_direct_gaze_rx_ns: Optional[int] = None
        self._last_rt_imu_rx_ns: Optional[int] = None
        self._last_tf_odom_to_base_ns: Optional[int] = None
        self._kick_active_since_ns: Optional[int] = None
        self._kicks_completed: int = 0
        self._last_sent_booster_mode: Optional[str] = None
        self._actions_received = 0
        self._actions_expired = 0
        self._shutdown_done = False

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
        latched_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        tf_static_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self._static_tf_map: dict[str, TransformStamped] = {}
        self._estop_sub = self.create_subscription(
            Bool,
            str(self.get_parameter('estop_topic').value),
            self._on_estop,
            latched_qos,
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
        self._mode_state_pub = (
            self.create_publisher(
                String,
                str(self.get_parameter('mode_state_topic').value),
                latched_qos,
            )
            if bool(self.get_parameter('publish_mode_state').value)
            else None
        )
        self._walk_status_pub = (
            self.create_publisher(
                String,
                str(self.get_parameter('walk_status_topic').value),
                5,
            )
            if bool(self.get_parameter('publish_walk_status').value)
            else None
        )

        # Sensor relays: rt/* -> unified REP-105 topics (with self-loop protection).
        imu_pub_qos = QoSProfile(
            depth=5,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        self._topic_prefix = str(self.get_parameter('booster_topic_prefix').value).strip()
        in_imu = self._apply_topic_prefix(str(self.get_parameter('booster_imu_topic').value))
        out_imu = str(self.get_parameter('out_imu_topic').value)
        out_imu_raw = str(self.get_parameter('out_imu_raw_topic').value)
        self._imu_pub = self.create_publisher(Imu, out_imu, imu_pub_qos)
        self._imu_raw_pub = (
            self.create_publisher(Imu, out_imu_raw, imu_pub_qos)
            if bool(self.get_parameter('mirror_imu_raw').value)
            else None
        )
        in_odom = self._apply_topic_prefix(str(self.get_parameter('booster_odom_topic').value))
        out_odom = str(self.get_parameter('out_odom_topic').value)
        self._odom_pub = self.create_publisher(Odometry, out_odom, 10)

        in_joints = self._apply_topic_prefix(
            str(self.get_parameter('booster_joint_states_topic').value)
        )
        out_joints = str(self.get_parameter('out_joint_states_topic').value)
        self._joint_pub = self.create_publisher(JointState, out_joints, 10)

        in_tf = self._apply_topic_prefix(str(self.get_parameter('booster_tf_topic').value))
        out_tf = str(self.get_parameter('out_tf_topic').value)
        self._tf_pub = self.create_publisher(TFMessage, out_tf, 10)

        in_tf_static = self._apply_topic_prefix(
            str(self.get_parameter('booster_tf_static_topic').value)
        )
        out_tf_static = str(self.get_parameter('out_tf_static_topic').value)
        self._tf_static_pub = self.create_publisher(TFMessage, out_tf_static, tf_static_qos)

        self._rt_imu_sub = self._create_guarded_relay_sub(
            Imu, in_imu, (out_imu, out_imu_raw), self._on_rt_imu, qos_profile_sensor_data
        )
        self._rt_odom_sub = self._create_guarded_relay_sub(
            Odometry, in_odom, (out_odom,), self._on_rt_odom, qos_profile_sensor_data
        )
        self._rt_joint_sub = self._create_guarded_relay_sub(
            JointState, in_joints, (out_joints,), self._on_rt_joint_states, qos_profile_sensor_data
        )
        self._rt_tf_sub = self._create_guarded_relay_sub(
            TFMessage, in_tf, (out_tf,), self._on_rt_tf, 10
        )
        self._rt_tf_static_sub = self._create_guarded_relay_sub(
            TFMessage, in_tf_static, (out_tf_static,), self._on_rt_tf_static, tf_static_qos
        )

        self._fall_down_sub = None
        self._battery_sub = None
        self._low_state_sub = None
        self._setup_optional_booster_status_subs()

        # Publish static base_link -> base_footprint TF so BT & avoidance can always
        # resolve base_footprint without creating multi-parent TF conflicts.
        if self._publish_base_footprint_tf and self._base_footprint_frame != self.base_frame:
            self._publish_static_base_footprint()

        rate_hz = max(1.0, float(self.get_parameter('status_rate_hz').value))
        self._timer = self.create_timer(1.0 / rate_hz, self._on_timer)

        loco_caps = self.caps.get('locomotion') or {}
        self.get_logger().info(
            f'BoosterAdapterNode ready (platform_model={self.platform_model}, '
            f'dry_run={self.dry_run}, sdk_backend={self.sdk_backend_name}, '
            f'require_estop={self._require_estop}, async_sdk={async_enabled}, '
            f'caps={self._caps_source_path or "builtin_defaults"} '
            f'[vx<={loco_caps.get("max_vx_m_s")}, vy<={loco_caps.get("max_vy_m_s")}, '
            f'wz<={loco_caps.get("max_wz_rad_s")}], '
            f'action_topic={self.get_parameter("action_topic").value})'
        )

    def _apply_topic_prefix(self, topic: str) -> str:
        raw = topic.strip()
        if not self._topic_prefix or not raw:
            return raw
        stripped = raw[3:] if raw.startswith('rt/') else raw.lstrip('/')
        prefix = self._topic_prefix.rstrip('/')
        return f'/{stripped}' if not prefix else f'{prefix}/{stripped}'

    def _create_guarded_relay_sub(
        self,
        msg_type: Any,
        in_topic: str,
        out_topics: tuple[str, ...],
        callback: Callable[[Any], None],
        qos: Any,
    ) -> Any:
        norm_in = _norm_topic(in_topic)
        if not norm_in or any(norm_in == _norm_topic(out) for out in out_topics if out):
            self.get_logger().warn(
                f'Skipping self-looping sensor relay {in_topic!r} -> {out_topics}'
            )
            return None
        return self.create_subscription(msg_type, in_topic, callback, qos)

    def _publish_merged_static_tfs(self, transforms: list[TransformStamped]) -> None:
        for tf in transforms:
            if tf.child_frame_id:
                self._static_tf_map[tf.child_frame_id] = tf
        if self._static_tf_map:
            self._tf_static_pub.publish(TFMessage(transforms=list(self._static_tf_map.values())))

    def _publish_static_base_footprint(self) -> None:
        tf = TransformStamped()
        tf.header.stamp = self.get_clock().now().to_msg()
        tf.header.frame_id = self.base_frame
        tf.child_frame_id = self._base_footprint_frame
        tf.transform.translation.z = -float(self._base_height_m)
        tf.transform.rotation.w = 1.0
        self._publish_merged_static_tfs([tf])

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
            except Exception as exc:
                errors.append(f'{name}: {exc}')
        raise RuntimeError(
            'dry_run:=false requested real Booster SDK backend, but none could initialize:\n  - '
            + '\n  - '.join(errors)
        )

    def _setup_optional_booster_status_subs(self) -> None:
        """Subscribe to rt/fall_down, rt/battery_state, and rt/low_state when booster_interface exists."""
        try:
            bi_msgs = importlib.import_module('booster_interface.msg')
        except ImportError:
            return
        fall_cls = getattr(bi_msgs, 'FallDownState', None)
        if fall_cls is not None:
            self._fall_down_sub = self.create_subscription(
                fall_cls,
                self._apply_topic_prefix(str(self.get_parameter('booster_fall_down_topic').value)),
                self._on_fall_down_msg,
                qos_profile_sensor_data,
            )
        bat_cls = getattr(bi_msgs, 'BatteryState', None)
        if bat_cls is not None:
            self._battery_sub = self.create_subscription(
                bat_cls,
                self._apply_topic_prefix(str(self.get_parameter('booster_battery_topic').value)),
                self._on_battery_msg,
                qos_profile_sensor_data,
            )
        low_cls = getattr(bi_msgs, 'LowState', None)
        if low_cls is not None:
            self._low_state_sub = self.create_subscription(
                low_cls,
                self._apply_topic_prefix(str(self.get_parameter('booster_low_state_topic').value)),
                self._on_low_state_msg,
                qos_profile_sensor_data,
            )

    def flush_sdk_dispatch(self, timeout_s: float = 1.0) -> bool:
        """Wait until queued async SDK commands have completed."""
        return self._dispatcher.flush(timeout_s=timeout_s)

    # ------------------------------------------------------------------ safety
    def _is_estopped(self) -> bool:
        if self._estop_received is True:
            return True
        if self._estop_received is None and self._require_estop:
            return True
        return False

    def _clear_mode_cache(self) -> None:
        with self._mode_cache_lock:
            self._last_sent_booster_mode = None

    def _make_change_mode_task(self, booster_mode: str) -> Callable[[], Any]:
        def _run() -> Any:
            try:
                res = self.sdk.change_mode(booster_mode)
            except Exception:
                self._clear_mode_cache()
                raise
            if isinstance(res, str) and 'returned error code' in res:
                self._clear_mode_cache()
            else:
                with self._mode_cache_lock:
                    self._last_sent_booster_mode = booster_mode
            return res

        return _run

    def _send_change_mode(self, booster_mode: str, *, deduplicate: bool = False) -> bool:
        """Send ChangeMode; deduplicate only on continuous safe-stop/estop paths."""
        if deduplicate:
            with self._mode_cache_lock:
                if booster_mode == self._last_sent_booster_mode:
                    return False
                self._last_sent_booster_mode = booster_mode
        self._dispatcher.dispatch_discrete(self._make_change_mode_task(booster_mode))
        return True

    def _trigger_safe_stop(self, target_mode: str, reason: str) -> None:
        was_kicking = self._kick_active_since_ns is not None
        self._velocity_active = False
        self._vel_deadline_ns = None
        self._kick_active_since_ns = None
        mode_task: Optional[Callable[[], Any]] = None
        with self._mode_cache_lock:
            if self._last_sent_booster_mode != target_mode:
                self._last_sent_booster_mode = target_mode
                mode_task = self._make_change_mode_task(target_mode)
        self._dispatcher.preempt_safe_stop(stop_kick=was_kicking, mode_task=mode_task)
        self.get_logger().warn(
            f'Booster safe-stop triggered ({reason}): Move(0,0,0)'
            + (', VisualKick(False)' if was_kicking else '')
            + (f', ChangeMode({target_mode})' if mode_task else '')
        )

    def _on_estop(self, msg: Bool) -> None:
        active = bool(msg.data)
        prev_confirmed = self._estop_received is True
        self._estop_received = active
        self._estop_active = self._is_estopped()
        if active:
            self._state = PlatformStatus.STATE_ESTOP
            self._fault_reason = 'safety_estop'
            with self._mode_cache_lock:
                already_in_estop_mode = self._last_sent_booster_mode == self._estop_mode
            if not prev_confirmed or not already_in_estop_mode:
                self._trigger_safe_stop(self._estop_mode, reason='/safety/estop=True')
        else:
            if self._fault_reason == 'safety_estop':
                self._fault_reason = ''
            if self._state == PlatformStatus.STATE_ESTOP:
                with self._mode_cache_lock:
                    last_mode = self._last_sent_booster_mode
                if last_mode == 'kDamping':
                    self._state = PlatformStatus.STATE_DAMPING
                elif last_mode == 'kPrepare':
                    self._state = PlatformStatus.STATE_PREPARE
                else:
                    self._state = PlatformStatus.STATE_STAND

    # ------------------------------------------------------------------ limits
    def _clamp_velocity(self, vx: float, vy: float, wz: float) -> tuple[float, float, float]:
        loco = self.caps.get('locomotion') or {}

        def _cap(key: str) -> float:
            raw = loco.get(key)
            if raw is None:
                return 0.0
            val = float(raw)
            return val if math.isfinite(val) and val >= 0.0 else 0.0

        max_vx = _cap('max_vx_m_s')
        max_vy = _cap('max_vy_m_s')
        max_wz = _cap('max_wz_rad_s')
        return (
            clamp(vx, -max_vx, max_vx),
            clamp(vy, -max_vy, max_vy),
            clamp(wz, -max_wz, max_wz),
        )

    def _clamp_head(self, pitch: float, yaw: float) -> tuple[float, float]:
        head = self.caps.get('head') or {}
        defaults = _DEFAULT_CAPS['head']

        def _bound(key: str) -> float:
            raw = head.get(key)
            if raw is None:
                return float(defaults[key])
            val = float(raw)
            return val if math.isfinite(val) else float(defaults[key])

        yaw_min = _bound('yaw_min_rad')
        yaw_max = _bound('yaw_max_rad')
        pitch_min = _bound('pitch_min_rad')
        pitch_max = _bound('pitch_max_rad')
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
        if self._is_estopped():
            return
        if gaze.mode == GazeTarget.MODE_NONE:
            return
        if is_stamp_expired(gaze.valid_until.sec, gaze.valid_until.nanosec, now_ns):
            self.get_logger().warn('Dropped expired GazeTarget (valid_until passed)')
            return
        if gaze.mode == GazeTarget.MODE_ANGLES:
            pitch, yaw = self._clamp_head(float(gaze.gaze_pitch_rad), float(gaze.gaze_yaw_rad))
            self._dispatcher.dispatch_head(lambda p=pitch, y=yaw: self.sdk.rotate_head(p, y))
        elif gaze.mode == GazeTarget.MODE_POINT_3D:
            projected = self._project_gaze_point_to_angles(gaze.target_point)
            if projected is not None:
                pitch, yaw = self._clamp_head(projected[0], projected[1])
                self._dispatcher.dispatch_head(lambda p=pitch, y=yaw: self.sdk.rotate_head(p, y))
            else:
                pt = gaze.target_point
                frame = pt.header.frame_id or 'odom'
                x, y, z = float(pt.point.x), float(pt.point.y), float(pt.point.z)
                self._dispatcher.dispatch_head(
                    lambda f=frame, x=x, y=y, z=z: self.sdk.rotate_head_to_point(f, x, y, z)
                )

    def _on_gaze(self, msg: GazeTarget) -> None:
        now_ns = self.get_clock().now().nanoseconds
        if self._is_estopped():
            return
        self._last_direct_gaze_rx_ns = now_ns
        self._dispatch_gaze(msg, now_ns)

    def _on_action(self, msg: HighLevelAction) -> None:
        now_ns = self.get_clock().now().nanoseconds
        self._actions_received += 1

        # DAMPING / DISABLE are always permitted even if valid_until expired.
        is_safe_stop = msg.mode_request in (
            HighLevelAction.MODE_DAMPING,
            HighLevelAction.MODE_DISABLE,
        )

        # Direct /safety/estop fail-closed gate overrides all non-safe-stop actions.
        if self._is_estopped():
            self._estop_active = True
            self._state = PlatformStatus.STATE_ESTOP
            # Only forward MODE_DAMPING when estop was explicitly confirmed True
            # (never collapse a standing robot during startup while estop is still None).
            if is_safe_stop and self._estop_received is True:
                mode_map = self._mode_mapping()
                booster_mode, _ = mode_map[msg.mode_request]
                if self._velocity_active or self._kick_active_since_ns is not None:
                    self._trigger_safe_stop(booster_mode, reason='action_safe_stop_while_estopped')
                else:
                    self._send_change_mode(booster_mode, deduplicate=True)
            return

        if not is_safe_stop and is_stamp_expired(msg.valid_until.sec, msg.valid_until.nanosec, now_ns):
            self._actions_expired += 1
            self.get_logger().warn(
                'Dropped expired HighLevelAction (valid_until passed); sending zero Move()'
            )
            self._velocity_active = False
            self._vel_deadline_ns = None
            self._dispatcher.dispatch_move(0.0, 0.0, 0.0)
            return

        mode_map = self._mode_mapping()
        is_getup = msg.mode_request == HighLevelAction.MODE_GETUP
        is_kick = msg.kick_type in (HighLevelAction.KICK_KICK, HighLevelAction.KICK_PASS)

        if is_safe_stop:
            booster_mode, next_state = mode_map[msg.mode_request]
            self._state = next_state
            if self._velocity_active or self._kick_active_since_ns is not None:
                self._trigger_safe_stop(booster_mode, reason='HighLevelAction_safe_stop')
            else:
                self._send_change_mode(booster_mode, deduplicate=True)
            return

        if is_getup:
            self._velocity_active = False
            self._vel_deadline_ns = None
            self._clear_mode_cache()
            if self._kick_active_since_ns is not None:
                self._kick_active_since_ns = None
                self._dispatcher.dispatch_discrete(self.sdk.stop_visual_kick)
            self._state = PlatformStatus.STATE_GETUP
            self._dispatcher.dispatch_discrete(self.sdk.get_up)
        elif msg.mode_request in mode_map:
            booster_mode, next_state = mode_map[msg.mode_request]
            if self._kick_active_since_ns is not None:
                self._kick_active_since_ns = None
                self._dispatcher.dispatch_discrete(self.sdk.stop_visual_kick)
            self._state = next_state
            # Explicit non-estop mode requests are never deduplicated away so
            # recovery retries after firmware mode changes always reach the SDK.
            self._send_change_mode(booster_mode, deduplicate=False)

        # Velocity dispatch: suppress zero Move() during active VisualKick and on
        # GetUp/Kick trigger frames so ActionMuxNode does not cancel them.
        if msg.velocity_valid and not is_getup and not is_kick:
            vx, vy, wz = self._clamp_velocity(float(msg.vx), float(msg.vy), float(msg.wz))
            nonzero = abs(vx) > 1e-4 or abs(vy) > 1e-4 or abs(wz) > 1e-4
            if self._kick_active_since_ns is not None:
                if not nonzero:
                    pass  # Hold kick undisturbed on zero-velocity mux ticks
                else:
                    self._kick_active_since_ns = None
                    self._kicks_completed += 1
                    self._dispatcher.dispatch_discrete(self.sdk.stop_visual_kick)
                    self._last_vel_rx_ns = now_ns
                    self._vel_deadline_ns = effective_deadline_ns(
                        msg.valid_until.sec,
                        msg.valid_until.nanosec,
                        now_ns,
                        self._max_action_lifetime_s,
                    )
                    self._velocity_active = True
                    self._state = PlatformStatus.STATE_WALK
                    self._dispatcher.dispatch_move(vx, vy, wz)
            else:
                self._last_vel_rx_ns = now_ns
                self._vel_deadline_ns = effective_deadline_ns(
                    msg.valid_until.sec,
                    msg.valid_until.nanosec,
                    now_ns,
                    self._max_action_lifetime_s,
                )
                self._velocity_active = nonzero
                if self._velocity_active and self._state == PlatformStatus.STATE_STAND:
                    self._state = PlatformStatus.STATE_WALK
                elif not self._velocity_active and self._state == PlatformStatus.STATE_WALK:
                    self._state = PlatformStatus.STATE_STAND
                self._dispatcher.dispatch_move(vx, vy, wz)

        if msg.gaze_valid:
            direct_fresh = (
                self._last_direct_gaze_rx_ns is not None
                and (now_ns - self._last_direct_gaze_rx_ns) * 1e-9 <= self._gaze_dedup_window_s
            )
            if not direct_fresh:
                self._dispatch_gaze(msg.gaze, now_ns)

        if is_kick:
            self._velocity_active = False
            self._vel_deadline_ns = None
            self._kick_active_since_ns = now_ns
            self._state = PlatformStatus.STATE_KICK
            k_type = _KICK_TYPE_NAMES[msg.kick_type]
            k_foot = _FOOT_NAMES.get(msg.kick_foot, 'auto')
            k_dir = float(msg.kick_direction_rad)
            k_spd = float(msg.kick_ball_speed_m_s)
            self._dispatcher.dispatch_discrete(
                lambda kt=k_type, kf=k_foot, kd=k_dir, ks=k_spd: self.sdk.visual_kick(
                    kt, kf, kd, ks
                )
            )

    # ----------------------------------------------------------- sensor relay
    def _publish_imu(self, msg: Imu) -> None:
        out = msg
        if self._restamp_imu:
            out = Imu()
            out.header = msg.header
            out.header.stamp = self.get_clock().now().to_msg()
            if not out.header.frame_id:
                out.header.frame_id = self.base_frame
            out.orientation = msg.orientation
            out.orientation_covariance = msg.orientation_covariance
            out.angular_velocity = msg.angular_velocity
            out.angular_velocity_covariance = msg.angular_velocity_covariance
            out.linear_acceleration = msg.linear_acceleration
            out.linear_acceleration_covariance = msg.linear_acceleration_covariance
        self._imu_pub.publish(out)
        if self._imu_raw_pub is not None:
            self._imu_raw_pub.publish(out)

    def _on_rt_imu(self, msg: Imu) -> None:
        self._last_rt_imu_rx_ns = self.get_clock().now().nanoseconds
        self._publish_imu(msg)

    def _on_low_state_msg(self, msg: Any) -> None:
        """Fallback LowState.imu_state -> sensor_msgs/Imu when rt/imu/data is absent."""
        now = self.get_clock().now()
        now_ns = now.nanoseconds
        if self._last_rt_imu_rx_ns is not None and (now_ns - self._last_rt_imu_rx_ns) * 1e-9 < 0.5:
            return
        imu_state = getattr(msg, 'imu_state', None)
        if imu_state is None:
            return
        rpy = getattr(imu_state, 'rpy', None)
        gyro = getattr(imu_state, 'gyro', None)
        acc = getattr(imu_state, 'acc', None)
        if rpy is None or gyro is None or acc is None or len(rpy) < 3 or len(gyro) < 3 or len(acc) < 3:
            return
        imu = Imu()
        imu.header.stamp = now.to_msg()
        imu.header.frame_id = self.base_frame
        qx, qy, qz, qw = rpy_to_quaternion(float(rpy[0]), float(rpy[1]), float(rpy[2]))
        imu.orientation.x = qx
        imu.orientation.y = qy
        imu.orientation.z = qz
        imu.orientation.w = qw
        imu.angular_velocity.x = float(gyro[0])
        imu.angular_velocity.y = float(gyro[1])
        imu.angular_velocity.z = float(gyro[2])
        imu.linear_acceleration.x = float(acc[0])
        imu.linear_acceleration.y = float(acc[1])
        imu.linear_acceleration.z = float(acc[2])
        self._imu_pub.publish(imu)
        if self._imu_raw_pub is not None:
            self._imu_raw_pub.publish(imu)

    def _on_rt_odom(self, msg: Odometry) -> None:
        self._odom_pub.publish(msg)
        if not self._publish_odom_tf:
            return
        now = self.get_clock().now()
        now_ns = now.nanoseconds
        if (
            self._last_tf_odom_to_base_ns is not None
            and (now_ns - self._last_tf_odom_to_base_ns) * 1e-9 < 1.0
        ):
            return
        tf = TransformStamped()
        tf.header.stamp = (
            msg.header.stamp
            if (msg.header.stamp.sec != 0 or msg.header.stamp.nanosec != 0)
            else now.to_msg()
        )
        tf.header.frame_id = (msg.header.frame_id or '').strip() or self._odom_frame
        tf.child_frame_id = self.base_frame
        tf.transform.translation.x = float(msg.pose.pose.position.x)
        tf.transform.translation.y = float(msg.pose.pose.position.y)
        tf.transform.translation.z = float(msg.pose.pose.position.z)
        q = msg.pose.pose.orientation
        q_norm = math.sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w)
        if q_norm > 1e-6:
            tf.transform.rotation.x = float(q.x / q_norm)
            tf.transform.rotation.y = float(q.y / q_norm)
            tf.transform.rotation.z = float(q.z / q_norm)
            tf.transform.rotation.w = float(q.w / q_norm)
        else:
            tf.transform.rotation.w = 1.0
        self._tf_pub.publish(TFMessage(transforms=[tf]))

    def _on_rt_joint_states(self, msg: JointState) -> None:
        self._joint_pub.publish(msg)

    def _remap_tf_message(self, msg: TFMessage, track_odom: bool = False) -> TFMessage:
        if not msg.transforms:
            return msg
        out = TFMessage()
        now_ns = self.get_clock().now().nanoseconds if track_odom else 0
        for tf in msg.transforms:
            new_parent = _normalize_frame(tf.header.frame_id, self._trunk_frame, self.base_frame)
            new_child = _normalize_frame(tf.child_frame_id, self._trunk_frame, self.base_frame)
            if track_odom and new_parent == self._odom_frame and new_child == self.base_frame:
                self._last_tf_odom_to_base_ns = now_ns
            if new_parent != tf.header.frame_id or new_child != tf.child_frame_id:
                remapped = TransformStamped()
                remapped.header = tf.header
                remapped.header.frame_id = new_parent
                remapped.child_frame_id = new_child
                remapped.transform = tf.transform
                out.transforms.append(remapped)
            else:
                out.transforms.append(tf)
        return out

    def _on_rt_tf(self, msg: TFMessage) -> None:
        self._tf_pub.publish(self._remap_tf_message(msg, track_odom=True))

    def _on_rt_tf_static(self, msg: TFMessage) -> None:
        remapped = self._remap_tf_message(msg, track_odom=False)
        if remapped.transforms:
            self._publish_merged_static_tfs(list(remapped.transforms))

    def _on_fall_down_msg(self, msg: Any) -> None:
        """Map booster_interface/msg/FallDownState to unified PlatformStatus fields."""
        code = int(getattr(msg, 'fall_down_state', FallDownStateCode.IS_READY))
        if code == FallDownStateCode.IS_FALLING:
            self._fallen = True
            self._kick_active_since_ns = None
            self._clear_mode_cache()
            self._state = PlatformStatus.STATE_FALLING
        elif code == FallDownStateCode.HAS_FALLEN:
            self._fallen = True
            self._kick_active_since_ns = None
            self._clear_mode_cache()
            self._state = PlatformStatus.STATE_FALLEN
        elif code == FallDownStateCode.IS_GETTING_UP:
            self._fallen = True
            self._clear_mode_cache()
            self._state = PlatformStatus.STATE_GETUP
        else:
            self._fallen = False
            if self._state in (
                PlatformStatus.STATE_FALLING,
                PlatformStatus.STATE_FALLEN,
                PlatformStatus.STATE_GETUP,
            ):
                self._state = (
                    PlatformStatus.STATE_ESTOP if self._is_estopped() else PlatformStatus.STATE_STAND
                )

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
        self._estop_active = self._is_estopped()

        # Velocity command watchdog: trigger on either receive timeout or capped valid_until.
        if self._velocity_active and self._last_vel_rx_ns is not None:
            rx_expired = (now_ns - self._last_vel_rx_ns) * 1e-9 > self.command_timeout_s
            deadline_expired = self._vel_deadline_ns is not None and now_ns > self._vel_deadline_ns
            if rx_expired or deadline_expired:
                self._velocity_active = False
                self._vel_deadline_ns = None
                if self._state == PlatformStatus.STATE_WALK:
                    self._state = PlatformStatus.STATE_STAND
                self.get_logger().warn('Velocity command watchdog expired; zeroing Move()')
                self._dispatcher.dispatch_move(0.0, 0.0, 0.0)

        # Auto-stop VisualKick and exit STATE_KICK after kick_duration_s.
        if (
            self._kick_active_since_ns is not None
            and (now_ns - self._kick_active_since_ns) * 1e-9 >= self._kick_duration_s
        ):
            self._kick_active_since_ns = None
            self._kicks_completed += 1
            self._dispatcher.dispatch_discrete(self.sdk.stop_visual_kick)
            if self._state == PlatformStatus.STATE_KICK:
                self._state = (
                    PlatformStatus.STATE_ESTOP if self._estop_active else PlatformStatus.STATE_STAND
                )

        if self._estop_active:
            self._state = PlatformStatus.STATE_ESTOP

        ready = (
            not self._fallen
            and not self._estop_active
            and self._state
            in (
                PlatformStatus.STATE_STAND,
                PlatformStatus.STATE_WALK,
                PlatformStatus.STATE_PREPARE,
            )
        )

        status = PlatformStatus()
        status.header.stamp = now.to_msg()
        status.header.frame_id = self.base_frame
        status.platform_name = self.platform_model
        status.state = self._state
        status.fallen = self._fallen
        status.estop_active = self._estop_active
        status.ready_for_commands = ready
        status.battery_percentage = float(self._battery_percentage)
        status.battery_voltage_v = float(self._battery_voltage_v)
        status.fault_reason = self._fault_reason
        self._status_pub.publish(status)

        if self._mode_state_pub is not None:
            bt_mode = _STATE_TO_BT_MODE.get(self._state, 'unknown')
            self._mode_state_pub.publish(
                String(
                    data=json.dumps(
                        {'mode': bt_mode, 'nav': 'navigate', 'platform': self.platform_model},
                        separators=(',', ':'),
                    )
                )
            )

        if self._walk_status_pub is not None:
            standing = (
                not self._fallen
                and not self._estop_active
                and self._kick_active_since_ns is None
                and not self._velocity_active
                and self._state in (PlatformStatus.STATE_STAND, PlatformStatus.STATE_WALK)
            )
            self._walk_status_pub.publish(
                String(
                    data=json.dumps(
                        {
                            'standing': standing,
                            'kick': 'active' if self._kick_active_since_ns is not None else '',
                            'kicks': self._kicks_completed,
                        },
                        separators=(',', ':'),
                    )
                )
            )

    def destroy_node(self) -> bool:
        if not self._shutdown_done:
            self._shutdown_done = True
            try:
                was_kicking = self._kick_active_since_ns is not None
                self._kick_active_since_ns = None
                self._velocity_active = False
                self._dispatcher.preempt_safe_stop(stop_kick=was_kicking, mode_task=None)
                self._dispatcher.flush(timeout_s=0.5)
            except Exception:
                pass
            finally:
                self._dispatcher.close(timeout_s=0.5)
        return super().destroy_node()


def main(args=None) -> None:
    # Disable rclpy's default SIGINT handler so we can flush Move(0,0,0) while the
    # ROS 2 context is still open (essential for ros2_rpc transport on Ctrl-C).
    stop_event = threading.Event()

    def _on_signal(_signum: int, _frame: Any) -> None:
        stop_event.set()

    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    prev_sigint = signal.signal(signal.SIGINT, _on_signal)
    prev_sigterm = signal.signal(signal.SIGTERM, _on_signal)
    node: Optional[BoosterAdapterNode] = None
    try:
        node = BoosterAdapterNode()
        while rclpy.ok() and not stop_event.is_set():
            rclpy.spin_once(node, timeout_sec=0.05)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
