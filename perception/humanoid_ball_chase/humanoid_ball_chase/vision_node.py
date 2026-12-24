#!/usr/bin/env python3
"""Synchronized RGB-D ball perception and conservative chase commands.

The node keeps three responsibilities deliberately separate:

* decode one exactly time-synchronized color/depth/CameraInfo frame;
* publish the detected pixel center and camera-optical 3D point in the same
  convention as ``humanoid_vision``;
* transform that point at the image timestamp into ``base_frame`` and publish a
  bounded ``TwistStamped`` request.

The command is only a request.  This node assumes no locomotion consumer, does
not send servo commands, and does not claim that the bundled tracking policy can
consume ``cmd_vel``.  Every loss, stale frame, frame mismatch, invalid sample, or
TF failure removes the target immediately.  A transition out of tracking also
publishes a zero command immediately, and the 20 Hz timer continues publishing
zero while the target stays invalid.
"""

import json
import math
import threading
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import rclpy
from rclpy._rclpy_pybind11 import RCLError
from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped, TwistStamped
from message_filters import ApproximateTimeSynchronizer, Subscriber, TimeSynchronizer
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, Imu, JointState
from std_msgs.msg import Float32, String
from tf2_ros import Buffer, TransformListener

from humanoid_ball_chase import core, kick, world_model
from humanoid_ball_chase.clock_step import ClockStep
from humanoid_ball_chase.depth_projection import (
    DepthColorCalibration,
    parse_extrinsics_msg,
    try_import_extrinsics_msg,
)
from humanoid_ball_chase.last_ball import LastBall
from humanoid_ball_chase.sensor_thread import SensorThread, take
from humanoid_ball_chase.tracking.tracker import BallTracker, COASTING, LOST, NO_TRACK, TRACKING


class _FrameRejected(Exception):
    """Expected malformed input or TF failure; it must invalidate the target."""

    def __init__(self, reason: str, perception_ok: bool) -> None:
        super().__init__(reason)
        self.reason = reason
        self.perception_ok = perception_ok


@dataclass(frozen=True)
class _Target:
    """One accepted ball observation and the command derived at its stamp."""

    stamp_sec: float
    frame_id: str
    receipt_monotonic: float
    u: float
    v: float
    optical: Tuple[float, float, float]
    base: Tuple[float, float, float]
    vx: float
    wz: float
    detection_confidence: Optional[float] = None


class BallChaseVision(Node):
    """Detect one ball in synchronized RGB-D frames and publish bounded chase.

    RGB is decoded as ``rgb8``.  Aligned depth accepts only ``16UC1``
    (millimetres) or ``32FC1`` (metres).  The color, depth, and CameraInfo
    headers must have identical stamps and identical frame IDs.  A CameraInfo
    frame is required for every detection; intrinsics are not cached across
    frames because a cached calibration would hide a stream mismatch.
    """

    TARGET_TIMEOUT_S = 0.35
    FUTURE_TOLERANCE_S = 0.01
    CONTROL_RATE_HZ = 20.0
    TF_TIMEOUT_S = 0.10

    RGB_TOPIC = "/camera/camera/color/image_raw"
    DEPTH_TOPIC = "/camera/camera/depth/image_rect_raw"
    ALIGNED_DEPTH_TOPIC = "/camera/camera/aligned_depth_to_color/image_raw"
    CAMERA_INFO_TOPIC = "/camera/camera/color/camera_info"
    DEPTH_CAMERA_INFO_TOPIC = "/camera/camera/depth/camera_info"
    EXTRINSICS_TOPIC = "/camera/camera/extrinsics/depth_to_color"
    TARGET_CENTER_TOPIC = "/vision/target_center"
    BALL_3D_TOPIC = "/vision/ball_3d_position"
    ROI_HINT_TOPIC = "/vision/ball_roi_hint"
    CMD_VEL_TOPIC = "/ball_chase/cmd_vel"
    HEAD_TARGET_TOPIC = "/ball_chase/head_target"
    # Test hook: treat frames as "no ball" for the given seconds (emulates an occlusion).
    BLIND_TOPIC = "/ball_chase/debug/blind"
    STATUS_TOPIC = "/ball_chase/status"

    def __init__(self) -> None:
        super().__init__("ball_chase_vision")

        self.declare_parameter("base_frame", "base_link")
        self.declare_parameter("stop_distance", 0.5)
        self.declare_parameter("max_speed", 0.2)
        self.declare_parameter("max_yaw_rate", 0.5)
        # Hysteresis once stopped at the ball, so detection noise does not keep
        # the walking controller stepping: walk again only when the ball is
        # resume_margin beyond stop_distance; within it, no yaw for a heading
        # error up to yaw_deadband_rad, widened to yaw_deadband_hold_rad once
        # aligned. 0 / 0 / 0 is the previous behaviour.
        self.declare_parameter("resume_margin", 0.08)
        self.declare_parameter("yaw_deadband_rad", 0.05)
        self.declare_parameter("yaw_deadband_hold_rad", 0.12)
        self._chase_stopped = False
        self._chase_aligned = False
        # football_yolo: built-in TensorRT/ONNX YOLO (ball = class 0); isaac: detections
        # from the Isaac ROS pipeline (scripts/run_isaac_yolo.sh), chasing target_class_id.
        self.declare_parameter("detector", "football_yolo")
        self.declare_parameter("detections_topic", "/isaac_yolo/detections")
        self.declare_parameter("target_class_id", 0)
        self.declare_parameter("detection_wait_s", 0.3)
        self.declare_parameter("align_depth", False)
        self.declare_parameter("require_depth", True)
        self.declare_parameter("restamp_image_to_local_clock", False)
        # An odom transform up to this much older than the image is used as is, instead of
        # dropping the frame (s). 0: the transform must reach the image stamp.
        self.declare_parameter("odom_tf_max_lag_s", 0.0)
        # Take /tf and the IMU on a thread of their own (sensor_thread.py), for boards that
        # publish them at hundreds of hertz. tf_ignored_frames: comma-separated leaf frames.
        self.declare_parameter("sensor_thread", False)
        self.declare_parameter("tf_ignored_frames", "")
        self.declare_parameter("rgb_topic", self.RGB_TOPIC)
        self.declare_parameter("depth_topic", "")
        self.declare_parameter("camera_info_topic", self.CAMERA_INFO_TOPIC)
        self.declare_parameter("depth_camera_info_topic", self.DEPTH_CAMERA_INFO_TOPIC)
        self.declare_parameter("extrinsics_topic", self.EXTRINSICS_TOPIC)
        self.declare_parameter("depth_sync_slop_s", 0.05)
        self.declare_parameter("roi_hint_topic", self.ROI_HINT_TOPIC)
        # football_yolo on the CPU: a smaller-input model for the area around the last ball
        # ('' = always the whole image), and the most images searched per second (0 = no limit).
        self.declare_parameter("near_model_path", "")
        self.declare_parameter("max_detection_rate_hz", 0.0)
        self.declare_parameter("roi_zoom_enable", False)
        self.declare_parameter("roi_zoom_scale", 2.0)
        # isaac: keep the instance nearest the previous target; re-pick the nearest one after this gap.
        self.declare_parameter("target_reacquire_s", 1.0)
        self.declare_parameter("model_path", "")  # empty: default; bare file name: bundled in assets/
        self.declare_parameter("confidence", 0.30)
        self.declare_parameter("device", "cpu")  # cpu: ONNX Runtime; gpu: TensorRT engine
        self.declare_parameter('target_timeout_s', 0.35)
        # No new camera frame for this long: command zero at once. target_timeout_s and the
        # tracker's coasting allow for slow inference and missed balls, not for a dead camera.
        self.declare_parameter('image_timeout_s', 0.5)
        # Ball world model: track the ball in odom_frame (needs odom -> base TF),
        # keep chasing a briefly unseen ball, chase a moving ball slightly ahead.
        # false = the stateless per-frame chase.
        self.declare_parameter('world_model', True)
        self.declare_parameter('odom_frame', 'odom')
        # Depth hits the ball's front surface; the center is one radius further (0 = off).
        self.declare_parameter('ball_radius', 0.10)
        # Monocular apparent-size ranging + stereo fusion (for >5 m far-field balls and depth dropouts).
        self.declare_parameter('mono_size_fallback', True)
        self.declare_parameter('ball_diameter_m', 0.19)
        self.declare_parameter('mono_min_box_px', 6.0)
        self.declare_parameter('mono_max_depth_m', 16.0)
        self.declare_parameter('stereo_fuse_min_m', 3.5)
        self.declare_parameter('stereo_max_depth_m', 6.0)
        self.declare_parameter('mono_box_scale', 1.0)
        self.declare_parameter('mono_auto_calibrate', True)
        self.declare_parameter('measurement_sigma_m', 0.03)
        self.declare_parameter('measurement_sigma_per_m', 0.01)
        self.declare_parameter('measurement_sigma_per_m2', 0.008)
        self.declare_parameter('measurement_sigma_per_rad_s', 0.04)
        self.declare_parameter('partial_sigma_scale', 2.0)
        self.declare_parameter('imu_topic', '/imu/data_raw')
        self.declare_parameter('head_lead_time_s', 0.15)
        self.declare_parameter('coast_speed_scale', world_model.PlanConfig.coast_speed_scale)
        self.declare_parameter('coast_turn_only_std_m', world_model.PlanConfig.coast_turn_only_std)
        self.declare_parameter('lead_time_s', world_model.PlanConfig.lead_s)
        self.declare_parameter('lead_speed', world_model.PlanConfig.lead_speed)
        self.declare_parameter('intercept_max_s', world_model.PlanConfig.intercept_max_s)
        # Kick (world model only): near a still ball line a foot up, stand, request /walk/kick.
        self.declare_parameter('kick', False)
        self.declare_parameter('shoot', False)
        self.declare_parameter('shoot_goal_frame', 'world')
        self.declare_parameter('shoot_goal_x_m', 0.35)
        self.declare_parameter('shoot_goal_y_m', 1.8)
        self.declare_parameter('kick_walk_status_timeout_s', 1.5)
        tracker_defaults = world_model.tracker_config()
        tracker_cfg = world_model.tracker_config(**{
            k: self.declare_parameter(f'tracker.{k}', v).value for k, v in vars(tracker_defaults).items()})
        self.world_model = bool(self.get_parameter('world_model').value)
        self.odom_frame = str(self.get_parameter('odom_frame').value).strip()
        self.ball_radius = float(self.get_parameter('ball_radius').value)
        self._sigma0 = float(self.get_parameter('measurement_sigma_m').value)
        self._sigma_per_m = float(self.get_parameter('measurement_sigma_per_m').value)
        self._sigma_per_m2 = float(self.get_parameter('measurement_sigma_per_m2').value)
        self._sigma_per_rad_s = float(self.get_parameter('measurement_sigma_per_rad_s').value)
        self._partial_sigma_scale = float(self.get_parameter('partial_sigma_scale').value)
        self._head_lead_s = max(0.0, float(self.get_parameter('head_lead_time_s').value))
        self._imu_topic = str(self.get_parameter('imu_topic').value).strip()
        self._plan_cfg = world_model.PlanConfig(
            lead_s=float(self.get_parameter('lead_time_s').value),
            lead_speed=float(self.get_parameter('lead_speed').value),
            intercept_max_s=float(self.get_parameter('intercept_max_s').value),
            coast_speed_scale=float(self.get_parameter('coast_speed_scale').value),
            coast_turn_only_std=float(self.get_parameter('coast_turn_only_std_m').value))
        self._friction = tracker_cfg.friction
        self._tracker_cfg = tracker_cfg
        self._tracker = BallTracker(tracker_cfg)
        # Simulated time pauses and jumps by design; only the host's own clock is watched.
        self._clock_step = None if self.get_parameter('use_sim_time').value else ClockStep()
        self._plan = world_model.NONE
        self.kick_enabled = bool(self.get_parameter('kick').value) and self.world_model
        self.shoot_enabled = bool(self.get_parameter('shoot').value)
        if self.shoot_enabled and not self.kick_enabled:
            raise ValueError('shoot requires kick=true and world_model=true')
        self._shoot_frame = str(self.declare_parameter('shoot_control_frame', 'base_footprint').value).strip()
        if self.shoot_enabled and not self._shoot_frame:
            raise ValueError('shoot_control_frame must be nonempty')
        from .shoot import GoalShot
        self._kick = GoalShot() if self.shoot_enabled else kick.KickApproach()
        self._walk = kick.WalkState()
        self._walk_timeout = float(self.get_parameter('kick_walk_status_timeout_s').value)
        # The ball for the kick (odom xy, std): from fresh sightings until it is closer than
        # kick_freeze_m, then frozen. Next to the feet the robot's legs hide it, partial views
        # read several cm short and made the tracker think it rolled; odom carries the rest.
        self.declare_parameter('kick_freeze_m', 0.45)
        self._kick_freeze = float(self.get_parameter('kick_freeze_m').value)
        if self.shoot_enabled:
            self._kick_freeze = max(self._kick_freeze, 0.70)
        self._kick_anchor = None
        self._kick_frozen = False
        self._last_ball = LastBall()
        if not 0.0 <= self.ball_radius < 0.5 or not self.odom_frame:
            raise ValueError('need 0 <= ball_radius < 0.5 and a non-empty odom_frame')
        self.TARGET_TIMEOUT_S = float(self.get_parameter('target_timeout_s').value)
        if not math.isfinite(self.TARGET_TIMEOUT_S) or not 0 < self.TARGET_TIMEOUT_S <= 2.0:
            raise ValueError('target_timeout_s must be in (0, 2] seconds')
        self._image_timeout = float(self.get_parameter('image_timeout_s').value)
        if not math.isfinite(self._image_timeout) or self._image_timeout <= 0:
            raise ValueError('image_timeout_s must be positive')
        self._last_image_rx = None  # receipt (monotonic) of the newest camera frame
        self._detector = None
        detector = self.get_parameter('detector').value
        from .depth_projection import MonocularDepthConfig
        mono_cfg = MonocularDepthConfig(
            enabled=bool(self.get_parameter('mono_size_fallback').value),
            ball_diameter_m=float(self.get_parameter('ball_diameter_m').value),
            box_scale=float(self.get_parameter('mono_box_scale').value),
            min_box_px=float(self.get_parameter('mono_min_box_px').value),
            z_max_m=float(self.get_parameter('mono_max_depth_m').value),
            stereo_fuse_min_m=float(self.get_parameter('stereo_fuse_min_m').value),
            stereo_max_m=float(self.get_parameter('stereo_max_depth_m').value),
            auto_calibrate_scale=bool(self.get_parameter('mono_auto_calibrate').value),
        )
        if detector == 'football_yolo':
            from .football_detector import FootballDetector
            self._detector = FootballDetector(self.get_parameter('model_path').value or None,
                                              confidence=float(self.get_parameter('confidence').value),
                                              device=str(self.get_parameter('device').value),
                                              mono_size_cfg=mono_cfg,
                                              ball_radius_m=self.ball_radius,
                                              near_model_path=str(self.get_parameter('near_model_path').value) or None)
            if getattr(self._detector, 'fallback_reason', None):
                self.get_logger().warning(
                    f'Football detector fell back to CPU ONNXRuntime ({self._detector.fallback_reason})')
            self.get_logger().info(
                f'Football detector on {self._detector.device}'
                + (f' ({self._detector.engine_path.name})' if self._detector.engine_path else ''))
        elif detector == 'isaac':
            from .isaac_detections import IsaacDetectionSource
            self._detector = IsaacDetectionSource(
                self, str(self.get_parameter('detections_topic').value),
                int(self.get_parameter('target_class_id').value),
                float(self.get_parameter('detection_wait_s').value),
                reacquire_s=float(self.get_parameter('target_reacquire_s').value),
                mono_size_cfg=mono_cfg,
                ball_radius_m=self.ball_radius)
            self.get_logger().info(
                f"Isaac ROS detections from {self.get_parameter('detections_topic').value}, "
                f"class {self._detector.class_id}")
        elif detector != 'orange_test':
            raise ValueError('detector must be football_yolo, isaac or orange_test')

        self.base_frame = str(self.get_parameter("base_frame").value).strip()
        self.stop_distance = float(self.get_parameter("stop_distance").value)
        self.max_speed = float(self.get_parameter("max_speed").value)
        self.max_yaw_rate = float(self.get_parameter("max_yaw_rate").value)
        self.resume_margin = float(self.get_parameter("resume_margin").value)
        self.yaw_deadband = float(self.get_parameter("yaw_deadband_rad").value)
        self.yaw_deadband_hold = float(self.get_parameter("yaw_deadband_hold_rad").value)

        limits = {
            "stop_distance": self.stop_distance,
            "max_speed": self.max_speed,
            "max_yaw_rate": self.max_yaw_rate,
            "resume_margin": self.resume_margin,
            "yaw_deadband_rad": self.yaw_deadband,
            "yaw_deadband_hold_rad": self.yaw_deadband_hold,
        }
        for name, value in limits.items():
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        if not self.base_frame:
            raise ValueError("base_frame must be a non-empty TF frame")
        if self.yaw_deadband_hold < self.yaw_deadband or self.yaw_deadband_hold >= core.HEADING_GATE_RAD:
            raise ValueError("need yaw_deadband_rad <= yaw_deadband_hold_rad < HEADING_GATE_RAD")

        self._align_depth = bool(self.get_parameter("align_depth").value)
        self._require_depth = bool(self.get_parameter("require_depth").value)
        self._restamp_image = bool(self.get_parameter("restamp_image_to_local_clock").value)
        self._odom_tf_max_lag_s = max(0.0, float(self.get_parameter("odom_tf_max_lag_s").value))
        self._depth_sync_slop_s = max(0.0, float(self.get_parameter("depth_sync_slop_s").value))
        self._roi_zoom_enable = bool(self.get_parameter("roi_zoom_enable").value)
        self._roi_zoom_scale = float(self.get_parameter("roi_zoom_scale").value)
        self._rgb_topic = str(self.get_parameter("rgb_topic").value).strip() or self.RGB_TOPIC
        explicit_depth = str(self.get_parameter("depth_topic").value).strip()
        if explicit_depth.lower() == "none":
            self._depth_topic = ""
            self._require_depth = False
        else:
            self._depth_topic = explicit_depth or (
                self.ALIGNED_DEPTH_TOPIC if self._align_depth else self.DEPTH_TOPIC
            )
        self._camera_info_topic = str(self.get_parameter("camera_info_topic").value).strip() or self.CAMERA_INFO_TOPIC
        self._depth_camera_info_topic = (
            str(self.get_parameter("depth_camera_info_topic").value).strip()
            or self.DEPTH_CAMERA_INFO_TOPIC
        )
        self._extrinsics_topic = str(self.get_parameter("extrinsics_topic").value).strip()
        self._roi_hint_topic = str(self.get_parameter("roi_hint_topic").value).strip() or self.ROI_HINT_TOPIC
        self._depth_camera_info: Optional[CameraInfo] = None
        self._extrinsics_cd: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._latest_depth_msg: Optional[Image] = None
        self._latest_depth_rx_s: float = -math.inf
        self._last_roi_hint_uv: Optional[Tuple[float, float]] = None

        self._bridge = CvBridge()
        self._lock = threading.Lock()

        # All state below is guarded by _lock.  The timer and the synchronized
        # image callback run in different callback groups so a slow detector
        # cannot stop the 20 Hz zero-command watchdog.
        self._target: Optional[_Target] = None
        self._valid = False
        self._command_publish_fault = False
        self._command_publish_failures = 0
        self._perception_ok = False
        self._reason = "startup"
        self._last_log_monotonic = 0.0
        self._last_logged_reason = ""

        self._tf_buffer = Buffer()
        use_sensor_thread = bool(self.get_parameter("sensor_thread").value)
        self._tf_listener = None if use_sensor_thread else TransformListener(self._tf_buffer, self)
        self._sensor_thread: Optional[SensorThread] = None
        self._timer_group = MutuallyExclusiveCallbackGroup()

        # A reliable publisher remains compatible with best-effort subscribers
        # such as humanoid_vision's track_node.  Depth one keeps commands fresh.
        point_qos = QoSProfile(depth=2)
        command_qos = QoSProfile(depth=2)
        self._target_publisher = self.create_publisher(
            PointStamped, self.TARGET_CENTER_TOPIC, point_qos)
        self._ball_publisher = self.create_publisher(
            PointStamped, self.BALL_3D_TOPIC, point_qos)
        self._command_publisher = self.create_publisher(
            TwistStamped, self.CMD_VEL_TOPIC, command_qos)
        # Pixel for the head trackers: the detection when seen, the prediction while coasting.
        self._head_publisher = self.create_publisher(
            PointStamped, self.HEAD_TARGET_TOPIC, point_qos)
        self._roi_hint_publisher = self.create_publisher(
            PointStamped, self._roi_hint_topic, point_qos)
        self._blind_until = 0.0
        self.create_subscription(Float32, self.BLIND_TOPIC, self._on_blind, 2)
        self._imu_angular_speed = 0.0
        self._imu_received_s = -math.inf
        if use_sensor_thread:
            ignored = str(self.get_parameter("tf_ignored_frames").value).split(",")
            self._sensor_thread = SensorThread(
                f"{self.get_name()}_sensors", self._tf_buffer, [f.strip() for f in ignored],
                self._imu_topic, self._on_imu, self._keep_camera_alive)
        elif self._imu_topic:
            self.create_subscription(
                Imu, self._imu_topic, self._on_imu,
                QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT))
        self._status_publisher = self.create_publisher(
            String, self.STATUS_TOPIC, command_qos)
        if self.kick_enabled:
            self._kick_publisher = self.create_publisher(String, '/walk/kick', 2)
            self.create_subscription(String, '/walk/status', self._on_walk_status, 2)

        # Sensor-data QoS (best effort, depth 2) matches the camera streams.
        sensor_qos = QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT)
        # With a limited detection rate the worker takes the newest images itself, instead of
        # this node waking up for, and decoding, every image of the camera.
        self._camera_subs = None
        if (use_sensor_thread and not self._require_depth and not self._restamp_image
                and float(self.get_parameter("max_detection_rate_hz").value) > 0.0):
            newest = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
            self._camera_subs = {
                topic: self._sensor_thread.node.create_subscription(kind, topic, lambda _: None, newest)
                for kind, topic in ((Image, self._rgb_topic), (CameraInfo, self._camera_info_topic),
                                    (Image, self._depth_topic),
                                    (CameraInfo, self._depth_camera_info_topic)) if topic}
            self._camera_lock = threading.Lock()
            self._newest_info: Optional[CameraInfo] = None
        else:
            self._color_subscriber = Subscriber(
                self, Image, self._rgb_topic, qos_profile=sensor_qos)
            self._info_subscriber = Subscriber(
                self, CameraInfo, self._camera_info_topic, qos_profile=sensor_qos)
            self.create_subscription(
                CameraInfo, self._depth_camera_info_topic, self._on_depth_camera_info, sensor_qos)
        extrinsics_cls = try_import_extrinsics_msg() if self._extrinsics_topic else None
        if extrinsics_cls is not None:
            self.create_subscription(
                extrinsics_cls, self._extrinsics_topic, self._on_extrinsics,
                QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE))
        if self._require_depth:
            self._depth_subscriber = Subscriber(
                self, Image, self._depth_topic, qos_profile=sensor_qos)
            if not self._align_depth and self._depth_sync_slop_s > 0.0:
                self._synchronizer = ApproximateTimeSynchronizer(
                    [self._color_subscriber, self._depth_subscriber,
                     self._info_subscriber],
                    queue_size=10,
                    slop=self._depth_sync_slop_s)
            else:
                self._synchronizer = TimeSynchronizer(
                    [self._color_subscriber, self._depth_subscriber,
                     self._info_subscriber],
                    queue_size=10)
            self._synchronizer.registerCallback(self._on_frame)
        elif self._camera_subs is None:
            # Optional-depth mode (e.g. Booster K1 stereo / RGB cameras): sync RGB + CameraInfo
            # and pair the newest cached depth frame if fresh; otherwise fall back to mono sizing.
            if self._depth_topic:
                self.create_subscription(Image, self._depth_topic, self._on_optional_depth, sensor_qos)
            self._synchronizer = ApproximateTimeSynchronizer(
                [self._color_subscriber, self._info_subscriber],
                queue_size=10,
                slop=max(self._depth_sync_slop_s, 0.05))
            self._synchronizer.registerCallback(self._on_rgb_info_frame)

        self._foot_geometry = None
        self._foot_status = None
        if self.shoot_enabled:
            from .foot_geometry import FootGeometry
            path = str(self.declare_parameter('shoot_urdf_path', '').value)
            axis = str(self.declare_parameter('shoot_base_forward_axis', 'positive_y').value)
            self._foot_geometry = FootGeometry(path, axis)
            self.create_subscription(JointState, '/joint_states', self._on_kick_joints,
                                     QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
        self._timer = self.create_timer(
            1.0 / self.CONTROL_RATE_HZ, self._control_tick,
            callback_group=self._timer_group)
        # Inference must not leave old images queued in the ROS callbacks.
        # One worker consumes only the newest synchronized RGB-D sample.
        self._pending_lock = threading.Lock()
        self._pending = None
        self._current_receipt_ros_stamp = None
        self._frame_ready = threading.Event()
        self._worker_stop = threading.Event()
        self._worker = threading.Thread(target=self._inference_loop, daemon=True)
        self._worker.start()
        if self._sensor_thread is not None:
            self._sensor_thread.start()

        self.get_logger().info(
            "BallChaseVision ready: exact RGB/depth/CameraInfo sync; "
            f"base_frame={self.base_frame}, stop_distance={self.stop_distance:.2f} m, "
            f"max_speed={self.max_speed:.2f} m/s, "
            f"max_yaw_rate={self.max_yaw_rate:.2f} rad/s; "
            "cmd_vel is a request and no locomotion consumer is assumed. "
            + (f"World model on: tracking in {self.odom_frame}, friction {self._friction:.2f}/s."
               if self.world_model else "World model off: stateless per-frame chase."))

    # ------------------------------------------------------------------ input
    def _clock_s(self) -> float:
        """Seconds on the host monotonic clock for receipt ages, timeouts and holds."""
        return time.monotonic()

    def _watch_clock(self) -> None:
        """After the system clock was set, drop what was timed on the old one."""
        step = self._clock_step.poll() if self._clock_step is not None else 0.0
        if step == 0.0:
            return
        if step < 0.0:
            # tf2 ignores transforms older than what it holds; static ones survive the clear.
            self._tf_buffer.clear()
        with self._lock:
            self._tracker = BallTracker(self._tracker_cfg)
            self._last_ball = LastBall()
            self._invalidate_locked("system_clock_set", False)
        self.get_logger().warning(f"The system clock was set by {step:+.1f} s; looking for the ball afresh")

    def _take_camera(self) -> None:
        """Take the newest image, with its depth and calibration, as the pending frame."""
        with self._camera_lock:
            new = {topic: take(sub) for topic, sub in self._camera_subs.items()}
            if new.get(self._depth_camera_info_topic) is not None:
                self._on_depth_camera_info(new[self._depth_camera_info_topic])
            if new.get(self._depth_topic) is not None:
                self._on_optional_depth(new[self._depth_topic])
            if new[self._camera_info_topic] is not None:
                self._newest_info = new[self._camera_info_topic]
            color, info = new[self._rgb_topic], self._newest_info
            if color is None or info is None:
                return
            stamps = self._stamp_ns(color.header.stamp), self._stamp_ns(info.header.stamp)
            if None not in stamps and abs(stamps[0] - stamps[1]) <= max(self._depth_sync_slop_s, 0.05) * 1e9:
                self._on_rgb_info_frame(color, info)

    def _keep_camera_alive(self) -> None:
        """While a detection takes long, look for images here: the camera has not stalled."""
        if self._camera_subs is None:
            return
        if (self._last_image_rx is None
                or self._clock_s() - self._last_image_rx > 0.6 * self._image_timeout):
            self._take_camera()

    def _on_optional_depth(self, msg: Image) -> None:
        with self._lock:
            self._latest_depth_msg = msg
            self._latest_depth_rx_s = self._clock_s()

    def _on_rgb_info_frame(self, color_msg: Image, info_msg: CameraInfo) -> None:
        now_s = self._clock_s()
        depth_msg = None
        with self._lock:
            cand = self._latest_depth_msg
            age_s = now_s - self._latest_depth_rx_s
        if cand is not None and age_s <= max(self._depth_sync_slop_s, 0.15):
            c_ns = self._stamp_ns(color_msg.header.stamp)
            d_ns = self._stamp_ns(cand.header.stamp)
            max_skew_ns = int(round(max(self._depth_sync_slop_s, 0.10) * 1e9))
            if c_ns is not None and d_ns is not None and abs(d_ns - c_ns) <= max_skew_ns:
                depth_msg = cand
        self._on_frame(color_msg, depth_msg, info_msg)

    def _on_frame(self, color_msg: Image, depth_msg: Optional[Image],
                  info_msg: CameraInfo) -> None:
        receipt_ros_stamp = self.get_clock().now().to_msg() if self._restamp_image else None
        with self._pending_lock:
            self._last_image_rx = self._clock_s()
            self._pending = (color_msg, depth_msg, info_msg, self._last_image_rx, receipt_ros_stamp)
            self._frame_ready.set()

    def _inference_loop(self):
        rate = float(self.get_parameter("max_detection_rate_hz").value)
        period = 1.0 / rate if rate > 0.0 else 0.0
        next_start = 0.0
        while not self._worker_stop.is_set():
            # Wait before taking the pending frame, so that it is the newest one.
            wait = next_start - time.monotonic()
            if wait > 0.0 and self._worker_stop.wait(wait):
                break
            if self._camera_subs is not None:
                try:
                    self._take_camera()
                except Exception:
                    if self.context.ok():
                        raise
                    break
                self._frame_ready.wait(0.01)
            else:
                self._frame_ready.wait(0.1)
            with self._pending_lock:
                pending = self._pending
                self._pending = None
                self._frame_ready.clear()
            if pending is not None and not self._worker_stop.is_set():
                next_start = time.monotonic() + period
                self._current_receipt_ros_stamp = pending[4]
                try:
                    self._process_frame(*pending[:3], receipt=pending[3])
                finally:
                    self._current_receipt_ros_stamp = None

    def _process_frame(self, color_msg: Image, depth_msg: Optional[Image],
                       info_msg: CameraInfo, receipt=None) -> None:
        """Validate, detect, publish, and transform one synchronized frame.

        Any expected malformed-message, detector, or TF exception invalidates
        the current target.  Keeping the old command alive after a rejection
        would be unsafe because the old command may point at a different ball.
        """
        receipt = self._clock_s() if receipt is None else receipt
        receipt_ros_stamp = self._current_receipt_ros_stamp
        self._watch_clock()
        try:
            if not self._require_depth and depth_msg is not None:
                if not self._optional_depth_is_compatible(color_msg, depth_msg):
                    depth_msg = None
            stamp_ns, frame_id = self._validate_headers(
                color_msg, depth_msg, info_msg)
            if self._restamp_image:
                stamp_msg = receipt_ros_stamp if receipt_ros_stamp is not None else self.get_clock().now().to_msg()
                stamp_ns = self._stamp_ns(stamp_msg)
            else:
                stamp_msg = color_msg.header.stamp
                if self._clock_step is not None:
                    age_s = (self.get_clock().now().nanoseconds - stamp_ns) * 1e-9
                    behind_s = self._clock_step.correction(
                        age_s, self.TARGET_TIMEOUT_S, self.FUTURE_TOLERANCE_S)
                    if behind_s != 0.0:
                        stamp_ns += int(round(behind_s * 1e9))
                        stamp_msg = Time(nanoseconds=stamp_ns).to_msg()
            stamp_sec = stamp_ns * 1e-9
            self._check_timing(stamp_sec, receipt)

            rgb = self._decode_rgb(color_msg)
            k = self._camera_matrix(info_msg, color_msg, rgb)
            if depth_msg is not None:
                depth_cal = self._resolve_depth_calibration(color_msg, depth_msg, k)
                depth_m = self._decode_depth(depth_msg, color_msg, rgb, depth_cal)
            else:
                depth_cal = None
                depth_m = None

            try:
                if self._clock_s() < self._blind_until:
                    raise _FrameRejected("debug_blind", True)
                u, v, x, y, z = self._detect(rgb, depth_m, k, color_msg, depth_cal)
            except _FrameRejected as miss:
                if self.world_model and miss.perception_ok:
                    self._world_miss(stamp_sec, frame_id, stamp_msg, k)
                raise
            # Stereo depth hits the front surface (+ball_radius -> center); monocular
            # size and fused estimates already represent the sphere center directly.
            if not getattr(self._detector, 'last_depth_is_center', False):
                x, y, z = (float(c) for c in world_model.ball_center((x, y, z), self.ball_radius))
            self._check_timing(stamp_sec, receipt)

            self._publish_vision(color_msg, u, v, x, y, z, stamp_override=stamp_msg)
            rotation, position = self._lookup_camera_transform(
                frame_id, stamp_msg)
            self._check_timing(stamp_sec, receipt)

            if self.world_model:
                self._world_hit(stamp_sec, frame_id, stamp_msg, (x, y, z), u, v)
                vx = wz = 0.0  # The 20 Hz timer derives commands from the tracker.
            else:
                vx, wz = self._chase_command((x, y, z), rotation, position)
            self._accept_color_frame(
                stamp_sec, frame_id, receipt, u, v, (x, y, z),
                rotation, position, vx, wz)
        except _FrameRejected as exc:
            self._reject(exc.reason, exc.perception_ok)
        except Exception as exc:  # Defensive: a malformed frame must never drive.
            self._reject(
                f"unexpected_frame_error:{type(exc).__name__}",
                perception_ok=False)

    def _reject(self, reason: str, perception_ok: bool) -> None:
        """Drop the per-frame target. Without the world model this also stops at once;
        with it the timer keeps following the tracker, which coasts and then goes LOST."""
        if self.world_model:
            with self._lock:
                self._invalidate_locked(reason, perception_ok)
        else:
            self._invalidate(reason, perception_ok)

    def _on_depth_camera_info(self, msg: CameraInfo) -> None:
        if msg.width > 0 and msg.height > 0 and len(msg.k) == 9:
            k = np.asarray(msg.k, dtype=np.float64).reshape(3, 3)
            if np.isfinite(k).all() and k[0, 0] > 0.0 and k[1, 1] > 0.0:
                with self._lock:
                    self._depth_camera_info = msg

    def _on_extrinsics(self, msg) -> None:
        parsed = parse_extrinsics_msg(msg)
        if parsed is not None:
            with self._lock:
                self._extrinsics_cd = parsed

    def _publish_roi_hint(self, stamp, frame_id: str, u: float, v: float) -> None:
        if not (math.isfinite(u) and math.isfinite(v)):
            return
        self._last_roi_hint_uv = (float(u), float(v))
        msg = PointStamped()
        msg.header.stamp = stamp
        msg.header.frame_id = frame_id
        msg.point.x, msg.point.y, msg.point.z = float(u), float(v), 0.0
        try:
            self._roi_hint_publisher.publish(msg)
        except RCLError:
            pass

    def _on_blind(self, msg: Float32) -> None:
        seconds = float(msg.data)
        if math.isfinite(seconds) and 0.0 <= seconds <= 30.0:
            self._blind_until = self._clock_s() + seconds
            self.get_logger().warning(f"Debug: ignoring detections for {seconds:.1f} s")

    def _on_imu(self, msg: Imu) -> None:
        wx = float(msg.angular_velocity.x)
        wy = float(msg.angular_velocity.y)
        wz = float(msg.angular_velocity.z)
        if not (math.isfinite(wx) and math.isfinite(wy) and math.isfinite(wz)):
            return
        speed = math.sqrt(wx * wx + wy * wy + wz * wz)
        now_s = self._clock_s()
        with self._lock:
            self._imu_angular_speed = speed
            self._imu_received_s = now_s

    def _current_angular_speed(self) -> float:
        now_s = self._clock_s()
        with self._lock:
            if now_s - self._imu_received_s <= 0.2:
                return self._imu_angular_speed
        return 0.0

    # ------------------------------------------------------------- world model
    def _world_hit(self, stamp_sec: float, frame_id: str, stamp,
                   center_optical, u: float, v: float) -> None:
        """Feed one detection (ball center, camera optical) to the odom tracker."""
        # The head aims at the pixel and needs no transform: aim even when odom is late.
        self._publish_head_target(stamp, frame_id, u, v)
        self._publish_roi_hint(stamp, frame_id, u, v)
        rotation, position = self._lookup_odom_transform(self.odom_frame, frame_id, stamp)
        center = np.asarray(center_optical, dtype=np.float64)
        point_odom = rotation @ center + position
        score = self._detector.last_confidence if self._detector is not None else 1.0
        partial = bool(getattr(self._detector, 'last_partial', False)) if self._detector is not None else False
        omega = self._current_angular_speed()
        bearing_odom = point_odom[:2] - position[:2]
        radial_sigma = getattr(self._detector, 'last_depth_sigma_m', None) if self._detector is not None else None
        meas = world_model.measurement(
            point_odom, float(np.linalg.norm(center)), score or 1.0,
            self._sigma0, self._sigma_per_m,
            bearing_odom=bearing_odom,
            sigma_per_m2=self._sigma_per_m2,
            angular_speed_rad_s=omega,
            sigma_per_rad_s=self._sigma_per_rad_s,
            partial=partial,
            partial_sigma_scale=self._partial_sigma_scale,
            radial_sigma_override_m=radial_sigma,
        )
        with self._lock:
            self._tracker.step(stamp_sec, [meas])
            if self.shoot_enabled:
                sigma = math.sqrt(max(float(meas.R[0, 0]), float(meas.R[1, 1]), 0.0))
                self._last_ball.observe(stamp_sec, point_odom[:2], sigma,
                                        1.0 if score is None else float(score))

    def _world_miss(self, stamp_sec: float, frame_id: str, stamp, k: np.ndarray) -> None:
        """A good frame without the ball: let the tracker coast and aim the head at the prediction."""
        with self._lock:
            self._tracker.step(stamp_sec, [])
            out = self._tracker.peek(stamp_sec + self._head_lead_s)
            last_xy = (self._last_ball.point if self.shoot_enabled
                       and self._last_ball.usable(stamp_sec) else None)
        if last_xy is None and (out is None or out.status != COASTING):
            return
        try:
            rotation, position = self._lookup_odom_transform(frame_id, self.odom_frame, stamp)
        except _FrameRejected:
            return
        xy = last_xy if last_xy is not None else out.x[:2]
        ball = rotation @ np.array([xy[0], xy[1], self.ball_radius]) + position
        u, v = world_model.look_pixel(ball, k)
        self._publish_head_target(stamp, frame_id, u, v)
        self._publish_roi_hint(stamp, frame_id, u, v)

    def _publish_head_target(self, stamp, frame_id: str, u: float, v: float) -> None:
        msg = PointStamped()
        msg.header.stamp = stamp
        msg.header.frame_id = frame_id
        msg.point.x, msg.point.y = float(u), float(v)
        try:
            self._head_publisher.publish(msg)
        except RCLError:
            pass  # Head aiming is best effort; the chase command path has its own fault latch.

    def _on_kick_joints(self, msg: JointState) -> None:
        stamp = self._stamp_ns(msg.header.stamp)
        self._foot_geometry.observe(msg.name, msg.position, (stamp or 0)*1e-9, self._clock_s())

    def _foot_xy(self, now_ros):
        if self._foot_geometry is None:
            return None
        point = self._foot_geometry.point_base(now_ros, self._clock_s())
        if point is None:
            self._foot_status = {'reason': self._foot_geometry.reason}
            return None
        rotation, position = self._lookup_transform(self._shoot_frame, 'base_link', None, 'foot_tf')
        foot = rotation @ point + position
        self._foot_status = {'frame_id': self._shoot_frame, 'point': foot.tolist(),
                             'checked_at': now_ros, 'reason': 'ok'}
        return float(foot[0]), float(foot[1])

    def _on_walk_status(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
        except ValueError:
            return
        with self._lock:
            self._walk = kick.WalkState(bool(data.get('standing', False)), data.get('kick'),
                                        int(data.get('kicks', 0) or 0), self._clock_s())

    def _kick_decision(self, out, rotation, position, now_ros: float):
        """Kick approach on the ball's estimated position (not the lead point), or None."""
        if not self.kick_enabled:
            return None
        with self._lock:
            walk = self._walk
        if self._clock_s() - walk.stamp > self._walk_timeout:
            walk = kick.WalkState()  # no walking controller status: never request a kick
        if self.shoot_enabled and self._kick.state in ('kick', 'done', 'fault'):
            # Visual target admission is no longer relevant after a request.
            # This route only observes completion or holds, never re-requests.
            return self._kick.update(now_ros, None, None, 0.0, math.inf, walk)
        def to_base(xy):
            p = rotation @ np.array([xy[0], xy[1], self.ball_radius]) + position
            return float(p[0]), float(p[1])

        ball = pos_std = speed = None
        if self._kick.state in ('chase', 'cooldown'):
            self._kick_frozen = False
        if out is not None and out.status in (TRACKING, COASTING):
            ball = to_base(out.x[:2])
            pos_std = math.sqrt(max(out.P[0, 0], out.P[1, 1], 0.0))
            speed = float(math.hypot(out.x[2], out.x[3]))
            if not self._kick_frozen and now_ros - out.last_seen <= self._plan_cfg.fresh_s:
                self._kick_anchor = (np.array(out.x[:2], float), pos_std)
                self._shot_anchor_seen = out.last_seen
                self._shot_anchor_stationary = speed is not None and speed <= 0.12 and pos_std <= 0.12
        engaged = self._kick.state in ('stage', 'around', 'align', 'approach', 'settle', 'kick')
        if engaged and self._kick_anchor is not None:
            anchor_base = to_base(self._kick_anchor[0])
            if math.hypot(*anchor_base) < self._kick_freeze:
                self._kick_frozen = True
            if self._kick_frozen:
                # A still ball: where it was seen last from a good distance, moved by odometry.
                ball, pos_std, speed = anchor_base, self._kick_anchor[1], 0.0
        if self.shoot_enabled:
            if ball is None and self._kick_anchor is not None and getattr(self, '_shot_anchor_stationary', False) and now_ros - getattr(self, '_shot_anchor_seen', -math.inf) < 20.0:
                ball, pos_std, speed = to_base(self._kick_anchor[0]), self._kick_anchor[1], 0.0
            # Keep watching through the close approach. The far navigation anchor
            # must never authorize a kick without a close, actual image sighting.
            with self._lock:
                last = self._last_ball
                usable = last.usable(now_ros)
                seen_base = to_base(last.point) if usable else None
                approaching = self._kick.state in ('approach', 'settle', 'kick')
                if approaching and ((ball is not None and math.hypot(*ball) <= .40)
                                    or (seen_base is not None and math.hypot(*seen_base) <= .40)):
                    last.near = True
                if last.near and usable and now_ros - last.stamp <= self._plan_cfg.fresh_s and math.hypot(*seen_base) <= .40:
                    last.close_seen = True
                if last.near:
                    if last.close_seen and usable:
                        ball, pos_std, speed = seen_base, last.std, 0.0
                    else:
                        return kick.KickDecision(True, state='observe')
            goal_rotation, goal_position = self._lookup_transform(
                self._shoot_frame, str(self.get_parameter('shoot_goal_frame').value), None, 'shoot_goal_tf')
            goal_point = goal_rotation @ np.array([
                float(self.get_parameter('shoot_goal_x_m').value),
                float(self.get_parameter('shoot_goal_y_m').value),self.ball_radius]) + goal_position
            goal = (float(goal_point[0]),float(goal_point[1]))
            foot_xy = self._foot_xy(now_ros)
            if foot_xy is None and self._kick.state in ('approach', 'settle'):
                return kick.KickDecision(True, state='foot_unavailable')
            d = self._kick.update(now_ros, ball, goal, speed or 0.0,
                                 pos_std if pos_std is not None else math.inf, walk, foot_xy=foot_xy)
        else:
            d = self._kick.update(now_ros, ball, speed or 0.0, pos_std if pos_std is not None else math.inf, walk)
        if d.kick_foot:
            try:
                self._kick_publisher.publish(String(data=d.kick_foot))
                self.get_logger().info(f'Kick: {d.kick_foot} (ball at {ball[0]:.2f}, {ball[1]:.2f} m)')
            except RCLError:
                pass
        return d if d.active else None

    def _world_command(self, out, now_ros: float) -> Tuple[float, float, "world_model.ChasePlan", str]:
        """Command from a tracker estimate: chase its point in base_frame at the current pose."""
        chase = world_model.plan(out, self._friction, self._plan_cfg, now_ros)
        if chase.mode == "none" and not (self.kick_enabled and self._kick.state != 'chase'):
            if self.kick_enabled:
                if not self.shoot_enabled:
                    self._kick.update(now_ros, None, 0.0, math.inf, kick.WalkState())
            return 0.0, 0.0, chase, "no_confirmed_ball"
        try:
            motion_frame = self._shoot_frame if self.shoot_enabled else self.base_frame
            rotation, position = self._lookup_transform(
                motion_frame, self.odom_frame, None, "odom_tf")
            decision = self._kick_decision(out, rotation, position, now_ros)
            if decision is not None:
                return decision.vx, decision.wz, chase, "kick"
            if chase.mode == "none":
                return 0.0, 0.0, chase, "no_confirmed_ball"
            robot_xy = -(rotation.T @ position)[:2]
            chase = world_model.plan(
                out, self._friction, self._plan_cfg, now_ros,
                robot_xy=robot_xy, robot_speed=self.max_speed)
            point = rotation @ np.array([chase.point_odom[0], chase.point_odom[1], self.ball_radius]) + position
            vx, wz = self._chase_command(point, np.eye(3), np.zeros(3))
        except _FrameRejected as exc:
            return 0.0, 0.0, chase, exc.reason
        return vx * chase.speed_scale, wz, chase, "ok"

    def _optional_depth_is_compatible(self, color_msg: Image, depth_msg: Image) -> bool:
        """Return True if an optional cached depth frame can be paired with color_msg."""
        c_ns = self._stamp_ns(color_msg.header.stamp)
        d_ns = self._stamp_ns(depth_msg.header.stamp)
        if c_ns is None or d_ns is None or c_ns <= 0 or d_ns <= 0:
            return False
        max_skew_ns = int(round(max(self._depth_sync_slop_s, 0.05) * 1e9))
        if abs(d_ns - c_ns) > max_skew_ns:
            return False
        c_frame = (color_msg.header.frame_id or '').strip()
        d_frame = (depth_msg.header.frame_id or '').strip()
        if not c_frame or not d_frame:
            return False
        if self._align_depth and d_frame != c_frame:
            return False
        return True

    def _validate_headers(self, color_msg: Image, depth_msg: Optional[Image],
                          info_msg: CameraInfo) -> Tuple[int, str]:
        """Validate stamps and frame IDs for aligned, native RGB-D, or RGB-only streams."""
        color_stamp = self._stamp_ns(color_msg.header.stamp)
        info_stamp = self._stamp_ns(info_msg.header.stamp)
        if any(stamp is None or stamp <= 0 for stamp in (color_stamp, info_stamp)):
            raise _FrameRejected("invalid_image_stamp", False)
        if color_stamp != info_stamp:
            if self._require_depth:
                raise _FrameRejected("timestamp_mismatch", False)
            max_info_skew_ns = int(round(max(self._depth_sync_slop_s, 0.05) * 1e9))
            if abs(color_stamp - info_stamp) > max_info_skew_ns:
                raise _FrameRejected("timestamp_mismatch", False)

        frame_id = color_msg.header.frame_id
        if not frame_id or not frame_id.strip():
            raise _FrameRejected("empty_frame_id", False)
        if info_msg.header.frame_id != frame_id:
            raise _FrameRejected("frame_mismatch", False)

        if depth_msg is None:
            if self._require_depth:
                raise _FrameRejected("missing_depth", False)
            return color_stamp, frame_id

        depth_stamp = self._stamp_ns(depth_msg.header.stamp)
        if depth_stamp is None or depth_stamp <= 0:
            raise _FrameRejected("invalid_image_stamp", False)
        if self._require_depth and (self._align_depth or self._depth_sync_slop_s <= 0.0):
            if depth_stamp != color_stamp:
                raise _FrameRejected("timestamp_mismatch", False)
        else:
            max_skew_ns = int(round(max(self._depth_sync_slop_s, 0.05) * 1e9))
            if abs(depth_stamp - color_stamp) > max_skew_ns:
                raise _FrameRejected("timestamp_mismatch", False)

        depth_frame = depth_msg.header.frame_id
        if not depth_frame or not depth_frame.strip():
            raise _FrameRejected("empty_frame_id", False)
        if depth_frame != frame_id and self._align_depth:
            raise _FrameRejected("frame_mismatch", False)
        return color_stamp, frame_id

    def _resolve_depth_calibration(
        self, color_msg: Image, depth_msg: Image, k_color: np.ndarray
    ) -> DepthColorCalibration:
        """Build aligned or native ``DepthColorCalibration`` using TF2 or extrinsics."""
        color_frame = color_msg.header.frame_id
        depth_frame = depth_msg.header.frame_id
        if depth_frame == color_frame:
            return DepthColorCalibration.aligned(k_color, color_msg.width, color_msg.height)
        with self._lock:
            d_info = self._depth_camera_info
            ext = self._extrinsics_cd
        if (d_info is None or d_info.width != depth_msg.width
                or d_info.height != depth_msg.height
                or (d_info.header.frame_id and d_info.header.frame_id != depth_frame)):
            raise _FrameRejected("frame_mismatch", False)
        k_depth = np.asarray(d_info.k, dtype=np.float64).reshape(3, 3)
        if not np.isfinite(k_depth).all() or k_depth[0, 0] <= 0.0 or k_depth[1, 1] <= 0.0:
            raise _FrameRejected("invalid_depth_camera_info", False)
        try:
            r_cd, t_cd = self._lookup_transform(color_frame, depth_frame, None, "depth_color_tf")
        except _FrameRejected:
            if ext is None:
                raise _FrameRejected("frame_mismatch", False)
            r_cd, t_cd = ext
        return DepthColorCalibration(
            k_color=k_color,
            color_width=int(color_msg.width),
            color_height=int(color_msg.height),
            k_depth=k_depth,
            depth_width=int(depth_msg.width),
            depth_height=int(depth_msg.height),
            r_color_from_depth=r_cd,
            t_color_from_depth=t_cd,
        )

    @staticmethod
    def _stamp_ns(stamp) -> Optional[int]:
        """Convert a builtin_interfaces stamp to integer nanoseconds."""
        if stamp.sec < 0 or stamp.nanosec >= 1_000_000_000:
            return None
        return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)

    def _check_timing(self, stamp_sec: float, receipt: float) -> None:
        """Enforce source-age, receipt-age, and future-stamp limits."""
        now_ros = self.get_clock().now().nanoseconds * 1e-9
        source_age = now_ros - stamp_sec
        if source_age < -self.FUTURE_TOLERANCE_S:
            raise _FrameRejected("future_image_stamp", False)
        if source_age > self.TARGET_TIMEOUT_S:
            raise _FrameRejected("stale_image_stamp", False)
        if self._clock_s() - receipt > self.TARGET_TIMEOUT_S:
            raise _FrameRejected("stale_receipt", False)

    def _decode_rgb(self, msg: Image) -> np.ndarray:
        """Decode one color image as HxWx3 uint8 RGB."""
        if msg.width <= 0 or msg.height <= 0:
            raise _FrameRejected("invalid_rgb_dimensions", False)
        if str(msg.encoding).lower() == "nv12":
            import cv2
            arr = np.frombuffer(msg.data, dtype=np.uint8)
            if arr.size != msg.width * msg.height * 3 // 2:
                raise _FrameRejected("invalid_nv12_buffer", False)
            rgb = cv2.cvtColor(
                arr.reshape(msg.height * 3 // 2, msg.width),
                cv2.COLOR_YUV2RGB_NV12,
            )
            return rgb
        try:
            rgb = np.asarray(
                self._bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8"))
        except Exception as exc:
            raise _FrameRejected(
                f"rgb_decode_failed:{type(exc).__name__}", False) from exc
        if (rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3
                or rgb.shape[0] != msg.height or rgb.shape[1] != msg.width):
            raise _FrameRejected("invalid_rgb_buffer", False)
        return rgb

    def _decode_depth(self, msg: Image, color_msg: Image,
                      rgb: np.ndarray, depth_cal: Optional[DepthColorCalibration] = None) -> np.ndarray:
        """Decode aligned or native depth and normalize it to metres as float32."""
        if msg.encoding not in ("16UC1", "32FC1"):
            raise _FrameRejected("unsupported_depth_encoding", False)
        aligned = depth_cal is None or depth_cal.is_aligned
        expected_w = color_msg.width if aligned else depth_cal.depth_width
        expected_h = color_msg.height if aligned else depth_cal.depth_height
        if msg.width != expected_w or msg.height != expected_h:
            raise _FrameRejected("depth_size_mismatch", False)
        try:
            raw = np.asarray(
                self._bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough"))
        except Exception as exc:
            raise _FrameRejected(
                f"depth_decode_failed:{type(exc).__name__}", False) from exc
        if raw.shape != (expected_h, expected_w):
            raise _FrameRejected("depth_size_mismatch", False)
        if msg.encoding == "16UC1":
            if raw.dtype != np.uint16:
                raise _FrameRejected("invalid_depth_dtype", False)
            depth_m = raw.astype(np.float32) * np.float32(0.001)
        else:
            if raw.dtype != np.float32:
                raise _FrameRejected("invalid_depth_dtype", False)
            depth_m = raw
        return depth_m

    @staticmethod
    def _camera_matrix(info_msg: CameraInfo, color_msg: Image,
                       rgb: np.ndarray) -> np.ndarray:
        """Return a validated 3x3 intrinsic matrix for the color image."""
        if (info_msg.width != color_msg.width
                or info_msg.height != color_msg.height
                or rgb.shape[1] != color_msg.width
                or rgb.shape[0] != color_msg.height):
            raise _FrameRejected("camera_info_size_mismatch", False)
        try:
            k = np.asarray(info_msg.k, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise _FrameRejected("invalid_camera_info", False) from exc
        if k.size != 9 or not np.isfinite(k).all():
            raise _FrameRejected("invalid_camera_info", False)
        k = k.reshape(3, 3)
        if k[0, 0] <= 0.0 or k[1, 1] <= 0.0:
            raise _FrameRejected("invalid_camera_focal_length", False)
        return k

    # -------------------------------------------------------------- perception
    def _detect(self, rgb: np.ndarray, depth_m: np.ndarray, k: np.ndarray,
                color_msg: Image, depth_cal: Optional[DepthColorCalibration] = None
                ) -> Tuple[float, float, float, float, float]:
        """Run the shared detector and validate its five-tuple result."""
        use_cal = None if (depth_cal is None or depth_cal.is_aligned) else depth_cal
        try:
            if self._detector is None:
                detected = core.detect_ball(rgb, depth_m, k, depth_cal=use_cal)
            elif getattr(self._detector, 'needs_stamp', False):
                detected = self._detector.detect(
                    rgb, depth_m, k, color_msg.header.stamp, depth_cal=use_cal)
            else:
                if use_cal is None and not self._roi_zoom_enable:
                    detected = self._detector.detect(rgb, depth_m, k)
                else:
                    detected = self._detector.detect(
                        rgb, depth_m, k, depth_cal=use_cal,
                        roi_hint_uv=self._last_roi_hint_uv,
                        roi_zoom_enable=self._roi_zoom_enable,
                        roi_zoom_scale=self._roi_zoom_scale)
        except Exception as exc:
            raise _FrameRejected(
                f"detection_error:{type(exc).__name__}", True) from exc
        if detected is None:
            raise _FrameRejected("detection_failed", True)
        try:
            u, v, x, y, z = (float(value) for value in detected)
        except (TypeError, ValueError) as exc:
            raise _FrameRejected("invalid_detection_tuple", True) from exc
        values = np.array([u, v, x, y, z], dtype=np.float64)
        if not np.isfinite(values).all():
            raise _FrameRejected("nonfinite_detection", True)
        if not (0.0 <= u < color_msg.width and 0.0 <= v < color_msg.height):
            raise _FrameRejected("detection_outside_image", True)
        if z <= 0.0:
            raise _FrameRejected("nonpositive_depth", True)
        return u, v, x, y, z

    def _publish_vision(self, color_msg: Image, u: float, v: float,
                        x: float, y: float, z: float, stamp_override=None) -> None:
        """Publish pixel and camera-optical coordinates with the color header."""
        stamp = stamp_override if stamp_override is not None else color_msg.header.stamp
        center = PointStamped()
        center.header.stamp = stamp
        center.header.frame_id = color_msg.header.frame_id
        center.point.x = float(u)
        center.point.y = float(v)
        center.point.z = 0.0
        self._target_publisher.publish(center)

        point = PointStamped()
        point.header.stamp = stamp
        point.header.frame_id = color_msg.header.frame_id
        point.point.x = float(x)
        point.point.y = float(y)
        point.point.z = float(z)
        self._ball_publisher.publish(point)

    # --------------------------------------------------------------------- TF
    def _lookup_camera_transform(self, camera_frame: str, stamp
                                 ) -> Tuple[np.ndarray, np.ndarray]:
        """Look up base<-camera at the image stamp (or latest when restamping cross-board clocks)."""
        if self._restamp_image:
            return self._lookup_transform(self.base_frame, camera_frame, None, "tf")
        return self._lookup_transform(self.base_frame, camera_frame, stamp, "tf")

    def _lookup_odom_transform(self, target: str, source: str, stamp
                               ) -> Tuple[np.ndarray, np.ndarray]:
        """The transform at the image stamp or, when it is late, the latest one no more
        than odom_tf_max_lag_s older than the image."""
        try:
            return self._lookup_transform(target, source, stamp, "odom_tf")
        except _FrameRejected:
            if self._odom_tf_max_lag_s <= 0.0:
                raise
            try:
                latest = self._tf_buffer.lookup_transform(target, source, Time())
            except Exception:
                latest = None
            latest_ns = None if latest is None else self._stamp_ns(latest.header.stamp)
            stamp_ns = self._stamp_ns(stamp)
            if latest_ns is None or stamp_ns is None:
                raise
            lag_s = (stamp_ns - latest_ns) * 1e-9
            if not 0.0 <= lag_s <= self._odom_tf_max_lag_s:
                self.get_logger().warning(
                    f"{target} <- {source} is {lag_s:.2f} s behind the image; frame dropped",
                    throttle_duration_sec=2.0)
                raise
            return self._lookup_transform(target, source, latest.header.stamp, "odom_tf")

    def _lookup_transform(self, target: str, source: str, stamp, name: str
                          ) -> Tuple[np.ndarray, np.ndarray]:
        """target<-source rotation and translation; stamp None = latest, without waiting."""
        try:
            if stamp is None:
                transform = self._tf_buffer.lookup_transform(target, source, Time())
            else:
                transform = self._tf_buffer.lookup_transform(
                    target, source, Time.from_msg(stamp),
                    timeout=Duration(seconds=self.TF_TIMEOUT_S))
        except Exception as exc:
            raise _FrameRejected(
                f"{name}_lookup_failed:{type(exc).__name__}", True) from exc

        try:
            translation = transform.transform.translation
            rotation = transform.transform.rotation
            position = np.array(
                [translation.x, translation.y, translation.z],
                dtype=np.float64)
            rotation_matrix = self._quaternion_matrix(
                rotation.x, rotation.y, rotation.z, rotation.w)
        except (TypeError, ValueError) as exc:
            raise _FrameRejected("invalid_tf_transform", True) from exc
        if not np.isfinite(position).all() or not np.isfinite(
                rotation_matrix).all():
            raise _FrameRejected("nonfinite_tf_transform", True)
        return rotation_matrix, position

    @staticmethod
    def _quaternion_matrix(qx: float, qy: float, qz: float,
                           qw: float) -> np.ndarray:
        """Convert a normalized quaternion to a rotation matrix using numpy."""
        quaternion = np.array([qx, qy, qz, qw], dtype=np.float64)
        if not np.isfinite(quaternion).all():
            raise ValueError("non-finite quaternion")
        norm = float(np.linalg.norm(quaternion))
        if norm < 1e-9:
            raise ValueError("zero quaternion")
        x, y, z, w = quaternion / norm
        return np.array([
            [1.0 - 2.0 * (y * y + z * z),
             2.0 * (x * y - z * w),
             2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w),
             1.0 - 2.0 * (x * x + z * z),
             2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w),
             2.0 * (y * z + x * w),
             1.0 - 2.0 * (x * x + y * y)],
        ], dtype=np.float64)

    # ----------------------------------------------------------------- control
    def _chase_command(self, point_optical: Tuple[float, float, float],
                       rotation: np.ndarray, position: np.ndarray
                       ) -> Tuple[float, float]:
        """Call the shared controller and enforce the node's safety envelope."""
        point = np.array(point_optical, dtype=np.float64)
        try:
            stopped = self._chase_stopped
            stop = self.stop_distance + (self.resume_margin if stopped else 0.0)
            deadband = (self.yaw_deadband_hold if self._chase_aligned else self.yaw_deadband) if stopped else 0.0
            command = core.chase_command(
                point, rotation, position,
                stop_distance=stop,
                max_speed=self.max_speed,
                max_yaw_rate=self.max_yaw_rate,
                yaw_deadband_rad=deadband)
            vx, wz = command
            vx = float(vx)
            wz = float(wz)
            self._chase_stopped = vx == 0.0
            self._chase_aligned = self._chase_stopped and wz == 0.0
        except Exception as exc:
            raise _FrameRejected(
                f"chase_error:{type(exc).__name__}", True) from exc
        if not math.isfinite(vx) or not math.isfinite(wz):
            raise _FrameRejected("nonfinite_chase_command", True)
        vx = float(np.clip(vx, -self.max_speed, self.max_speed))
        wz = float(np.clip(wz, -self.max_yaw_rate, self.max_yaw_rate))
        return vx, wz

    def _accept_color_frame(self, stamp_sec: float, frame_id: str,
                            receipt: float, u: float, v: float,
                            optical: Tuple[float, float, float],
                            rotation: np.ndarray, position: np.ndarray,
                            vx: float, wz: float) -> None:
        """Store a target after rechecking freshness at commit time."""
        self._check_timing(stamp_sec, receipt)
        base_point = np.asarray(rotation, dtype=np.float64) @ np.asarray(
            optical, dtype=np.float64) + np.asarray(position, dtype=np.float64)
        if not np.isfinite(base_point).all():
            raise _FrameRejected("nonfinite_base_point", True)
        target = _Target(
            stamp_sec=stamp_sec,
            frame_id=frame_id,
            receipt_monotonic=receipt,
            u=u,
            v=v,
            optical=(float(optical[0]), float(optical[1]), float(optical[2])),
            base=(float(base_point[0]), float(base_point[1]),
                  float(base_point[2])),
            vx=vx,
            wz=wz,
            detection_confidence=(self._detector.last_confidence
                                  if self._detector is not None else None))

        with self._lock:
            if self._command_publish_fault:
                return  # Fresh detections cannot clear a command transport fault.
            was_tracking = self._valid and self._target is not None
            self._target = target
            self._valid = True
            self._perception_ok = True
            self._reason = "ok"
        if not was_tracking:
            self.get_logger().info(
                "Tracking ball at base "
                f"({target.base[0]:.2f}, {target.base[1]:.2f}, "
                f"{target.base[2]:.2f}) m; "
                f"vx={target.vx:.2f} m/s, wz={target.wz:.2f} rad/s")

    # -------------------------------------------------------------- invalidation
    def _invalidate(self, reason: str, perception_ok: bool) -> None:
        """Drop the target immediately and stop a previously moving command."""
        with self._lock:
            was_tracking = self._invalidate_locked(reason, perception_ok)
            if was_tracking:
                self._publish_zero_now()

    def _invalidate_locked(self, reason: str, perception_ok: bool,
                           log: bool = True) -> bool:
        was_tracking = self._valid and self._target is not None
        reason_changed = reason != self._last_logged_reason
        now = self._clock_s()

        self._valid = False
        self._perception_ok = bool(perception_ok)
        self._reason = reason
        self._target = None

        # Rate-limit repeated failures of the same kind (for example a blank
        # image at camera rate), but always report a transition out of tracking.
        if log and (was_tracking or (reason_changed
                                     and now - self._last_log_monotonic > 5.0)):
            self._last_log_monotonic = now
            self._last_logged_reason = reason
            self.get_logger().warning(
                f"Ball chase target invalidated: {reason}")
        return was_tracking

    # ------------------------------------------------------------------- timer
    def _publish_zero_now(self) -> None:
        """Publish one current-stamped zero command, best effort."""
        try:
            command = TwistStamped()
            command.header.stamp = self.get_clock().now().to_msg()
            command.header.frame_id = self.base_frame
            self._command_publisher.publish(command)
        except RCLError as error:
            self._record_command_publish_failure(error)

    def _record_command_publish_failure(self, error) -> None:
        # Called with _lock held by control/invalidation; never acquire it recursively.
        self._command_publish_fault = True
        self._command_publish_failures += 1
        self._invalidate_locked('command_publish_failed_restart_required', False)
        self.get_logger().error(f'Chase command publication failed; zero request latched: {error}',
                                throttle_duration_sec=5.0)

    def _control_tick(self) -> None:
        """Publish one current-stamped command and status at a nominal 20 Hz."""
        self._watch_clock()
        now = self.get_clock().now()
        now_ros = now.nanoseconds * 1e-9
        now_monotonic = self._clock_s()
        image_stalled = (self._last_image_rx is not None
                         and now_monotonic - self._last_image_rx > self._image_timeout)

        with self._lock:
            if image_stalled and self._valid:
                self._invalidate_locked("image_stream_stalled", False)
            if self._valid and self._target is not None:
                target = self._target
                source_age = now_ros - target.stamp_sec
                receipt_age = now_monotonic - target.receipt_monotonic
                if source_age < -self.FUTURE_TOLERANCE_S:
                    self._invalidate_locked("future_image_stamp", False)
                elif source_age > self.TARGET_TIMEOUT_S:
                    self._invalidate_locked("stale_image_stamp", False)
                elif receipt_age > self.TARGET_TIMEOUT_S:
                    self._invalidate_locked("stale_receipt", False)

            out = self._tracker.peek(now_ros) if self.world_model else None

        world = None
        if self.world_model:
            # TF lookup outside the lock: the inference worker must not wait on it.
            if image_stalled:  # no coasting and no kick request on a dead camera
                vx, wz, chase, reason = 0.0, 0.0, world_model.NONE, "image_stream_stalled"
            else:
                vx, wz, chase, reason = self._world_command(out, now_ros)
            world = self._world_status(out, chase, reason, now_ros)
        with self._lock:
            if self.world_model:
                if self._command_publish_fault:
                    vx = wz = 0.0
            elif self._valid and self._target is not None:
                vx = self._target.vx
                wz = self._target.wz
            else:
                vx = 0.0
                wz = 0.0

            status = self._status_locked(now_ros, now_monotonic, vx, wz)
            if world is not None:
                status["world_model"] = world
                chasing = world["chase"] != "none" and not self._command_publish_fault
                status["state"] = world["chase"] if chasing else world["status"]
                status["tracking"] = chasing
                status["lost"] = not chasing

            command = TwistStamped()
            command.header.stamp = now.to_msg()
            command.header.frame_id = self.base_frame
            command.twist.linear.x = float(vx)
            command.twist.angular.z = float(wz)
            try:
                self._command_publisher.publish(command)
            except RCLError as error:
                self._record_command_publish_failure(error)
                status = self._status_locked(now_ros, now_monotonic, 0.0, 0.0)

        try:
            payload = json.dumps(status, separators=(",", ":"),
                                 allow_nan=False)
        except (TypeError, ValueError):
            payload = json.dumps({
                "state": "lost",
                "perception": False,
                "tracking": False,
                "lost": True,
                "command": {"linear_x": 0.0, "angular_z": 0.0},
                "locomotion_consumer_assumed": False,
                "note": "status serialization failed; command is zero",
            }, separators=(",", ":"))
        try:
            self._status_publisher.publish(String(data=payload))
        except RCLError as error:
            self.get_logger().error(f'Chase diagnostics publication failed: {error}',
                                    throttle_duration_sec=5.0)

    def _ball_in_robot_frame(self, out):
        """The tracked ball as [ahead, left] of base_frame's origin on the floor (m), its heading
        only: the trunk's tilt does not matter. None without a confirmed ball or a transform."""
        if out is None or out.status not in (TRACKING, COASTING):
            return None
        try:
            rotation, position = self._lookup_transform(
                self.odom_frame, self.base_frame, None, "odom_tf")
        except _FrameRejected:
            return None
        yaw = math.atan2(rotation[1, 0], rotation[0, 0])
        dx, dy = float(out.x[0]) - position[0], float(out.x[1]) - position[1]
        c, s = math.cos(yaw), math.sin(yaw)
        return [float(c * dx + s * dy), float(c * dy - s * dx)]

    def _world_status(self, out, chase, reason: str, now_ros: float) -> dict:
        def floats(values):
            return [float(v) for v in values]
        return {
            "status": world_model.STATUS_NAMES[out.status if out is not None else NO_TRACK],
            "frame_id": self.odom_frame,
            "position": floats(out.x[:2]) if out is not None else None,
            "position_robot": self._ball_in_robot_frame(out),
            "velocity": floats(out.x[2:]) if out is not None else None,
            "position_std_m": (float(math.sqrt(max(out.P[0, 0], out.P[1, 1])))
                               if out is not None else None),
            "since_seen_s": float(now_ros - out.last_seen) if out is not None else None,
            "confidence": float(out.confidence) if out is not None else 0.0,
            "chase": chase.mode,
            "chase_point": floats(chase.point_odom) if chase.point_odom is not None else None,
            "lead": chase.lead,
            "speed_scale": chase.speed_scale,
            "reason": reason,
            "kick": self._kick.status() if self.kick_enabled else None,
            "kick_control_frame": self._shoot_frame if self.shoot_enabled else self.base_frame,
            "last_foot_admission": self._foot_status if self.shoot_enabled else None,
            "final_ball": self._last_ball.status(now_ros) if self.shoot_enabled else None,
        }

    def _status_locked(self, now_ros: float, now_monotonic: float,
                       vx: float, wz: float) -> dict:
        """Build a JSON-serializable status snapshot while holding the lock."""
        tracking = self._valid and self._target is not None
        perception = bool(self._perception_ok)
        target = self._target if tracking else None
        lost = not tracking
        state = "tracking" if tracking else "lost"

        detail = {
            "ok": perception,
            "reason": self._reason if not tracking else "ok",
            "frame_id": target.frame_id if target is not None else "",
            "source_age_s": (now_ros - target.stamp_sec
                             if target is not None else None),
            "receipt_age_s": (now_monotonic - target.receipt_monotonic
                              if target is not None else None),
        }
        if target is not None:
            target_json = {
                "frame_id": target.frame_id,
                "pixel": {"x": target.u, "y": target.v},
                "optical_m": {"x": target.optical[0],
                              "y": target.optical[1],
                              "z": target.optical[2]},
                "base_m": {"x": target.base[0],
                           "y": target.base[1],
                           "z": target.base[2]},
            }
        else:
            target_json = None

        return {
            "state": state,
            "command_publish_fault": self._command_publish_fault,
            "command_publish_failures": self._command_publish_failures,
            "perception": perception,
            "perception_detail": detail,
            "tracking": tracking,
            "lost": lost,
            "target": target_json,
            "command": {"linear_x": float(vx), "angular_z": float(wz)},
            "locomotion_consumer_assumed": False,
            "detector": "football_yolo" if self._detector is not None else "orange_test",
            "detection_confidence": target.detection_confidence if target is not None else None,
            "hardware_output": False,
            "note": ("cmd_vel is a request; no locomotion consumer is assumed "
                     "and no servo command is published."),
        }

    # ----------------------------------------------------------------- shutdown
    def stop(self) -> None:
        """Best-effort final zero command for a clean shutdown."""
        self._worker_stop.set()
        self._frame_ready.set()
        self._worker.join(timeout=2.0)
        with self._lock:
            self._invalidate_locked("shutdown", False, log=False)
        self._publish_zero_now()

    def destroy_node(self):
        self.stop()
        if self._sensor_thread is not None:
            self._sensor_thread.stop()
            self._sensor_thread = None
        return super().destroy_node()


def main(args=None) -> None:
    """Run BallChaseVision until shutdown and stop commands on exit."""
    rclpy.init(args=args)
    node: Optional[BallChaseVision] = None
    executor: Optional[MultiThreadedExecutor] = None
    try:
        node = BallChaseVision()
        # Separate executor threads let the 20 Hz watchdog continue while the
        # synchronized frame callback performs detection and TF lookup.
        executor = MultiThreadedExecutor(num_threads=4)
        executor.add_node(node)
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        # Stop and wait for callbacks before destroying publishers or looking
        # up more TF.  The final zero command is then the last command sent.
        if executor is not None:
            executor.shutdown()
        if node is not None:
            node.stop()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
