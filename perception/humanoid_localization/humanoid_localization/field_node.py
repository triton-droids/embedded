"""field_localizer: global pose on the soccer field from VIO motion and detected field landmarks.

Subscribes
  /localization/odom                 nav_msgs/Odometry from vio_localizer (motion model; never modified)
  /isaac_yolo/detections             vision_msgs/Detection2DArray, td-perception classes, network pixels
                                     (raw image pixels with detections_in_network_coords:=false); BEST_EFFORT
  /vision/field_seg_mask             sensor_msgs/Image mono8 (0 bg, 1 field, 2 line) in raw optical image
                                     orientation; field-line points as a separate, timestamp-compensated update
  depth_topic, camera_info_topic     aligned depth (uint16 mm or 32FC1 m) and intrinsics, matched by stamp
  TF base_frame -> camera frame      head kinematics at the image stamp
  /localization/global_reset         std_msgs/String: own_half | reentry | field | {"x":..,"y":..,"yaw":..}
                                     | {"dx":..,"dy":..} (test: shift the belief)
  /initialpose                       geometry_msgs/PoseWithCovarianceStamped (field frame)

Publishes
  /localization/global_pose          geometry_msgs/PoseWithCovarianceStamped, frame ``field``, base_frame pose
  /localization/global_status        std_msgs/String JSON, 1 Hz
  /localization/field_features       geometry_msgs/PoseArray, last projected observations (base_frame)
  TF field -> world (odom frame of /localization/odom), REP-105 map -> odom style

``/localization/odom`` describes ``odom_child_frame`` (floating_base). Its heading
and the camera TF's base frame can differ by a fixed yaw (``base_yaw_offset``,
+pi/2 in the football scene where base_link x is the body's +y).
"""
from __future__ import annotations

import bisect
from collections import deque
import json
import math
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Pose, PoseArray, PoseWithCovarianceStamped, TransformStamped
from nav_msgs.msg import Odometry
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformBroadcaster, TransformException, TransformListener

from .depth_projection import (
    DepthColorCalibration,
    parse_extrinsics_msg,
    sample_depth_in_color_roi,
    try_import_extrinsics_msg,
)
from .feature_projection import (ProjectionConfig, extract_line_points_from_seg_mask, level_from_base, project,
                                 reference_pixel)
from .field_model import LANDMARK_CLASSES, load_field
from .fusion import quat_to_matrix, rot_z, transform
from .mcl import FieldMcl, MclConfig, wrap

NETWORK_SIZE = 640
ODOM_MATCH_S = 0.1   # max distance from an image stamp to the odometry used for it


def _skew(a):
    return np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])


def slerp_rotation(ra: np.ndarray, rb: np.ndarray, alpha: float) -> np.ndarray:
    """Rotation alpha of the way from ra to rb along the geodesic (ra at 0, rb at 1)."""
    rel = ra.T @ rb
    ang = math.acos(max(-1.0, min(1.0, 0.5 * (float(np.trace(rel)) - 1.0))))
    if ang < 1e-9:
        return np.array(ra, dtype=float)
    if math.pi - ang < 1e-6:  # axis ill-defined at 180 deg: take the nearer end
        return np.array(ra if alpha < 0.5 else rb, dtype=float)
    axis = np.array([rel[2, 1] - rel[1, 2], rel[0, 2] - rel[2, 0], rel[1, 0] - rel[0, 1]]) / (2.0 * math.sin(ang))
    kx = _skew(axis)
    a = alpha * ang
    return ra @ (np.eye(3) + math.sin(a) * kx + (1.0 - math.cos(a)) * (kx @ kx))


def interpolate_odom(a, b, stamp_s):
    """Odometry entry (stamp, x, y, yaw, attitude) at stamp_s between entries a and b:
    linear position, shortest-arc yaw, geodesic attitude."""
    span = b[0] - a[0]
    alpha = 0.0 if span <= 0 else min(max((stamp_s - a[0]) / span, 0.0), 1.0)
    x = a[1] + alpha * (b[1] - a[1])
    y = a[2] + alpha * (b[2] - a[2])
    yaw = float(wrap(a[3] + alpha * float(wrap(b[3] - a[3]))))
    return (stamp_s, x, y, yaw, slerp_rotation(np.asarray(a[4], float), np.asarray(b[4], float), alpha))


def then_to_now(then, now, xy: np.ndarray) -> np.ndarray:
    """Level-frame points (K, 2) seen at odometry pose ``then`` -> level frame at ``now``."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    c1, s1 = math.cos(then[3]), math.sin(then[3])
    c0, s0 = math.cos(now[3]), math.sin(now[3])
    wx = then[1] + c1 * xy[:, 0] - s1 * xy[:, 1] - now[1]
    wy = then[2] + s1 * xy[:, 0] + c1 * xy[:, 1] - now[2]
    return np.stack([c0 * wx + s0 * wy, -s0 * wx + c0 * wy], axis=1)


def _stamp_ns(stamp) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def network_to_image(cx, cy, bw, bh, width, height, network=NETWORK_SIZE):
    scale = min(network / width, network / height)
    pad_x, pad_y = (network - width * scale) / 2.0, (network - height * scale) / 2.0
    return (cx - pad_x) / scale, (cy - pad_y) / scale, bw / scale, bh / scale


def _yaw_quat(yaw):
    return math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)  # w, x, y, z


class FieldLocalizer(Node):
    def __init__(self):
        super().__init__('field_localizer')
        defaults = {
            'field_config': 'kidsize',
            'odom_topic': '/localization/odom',
            'detections_topic': '/isaac_yolo/detections',
            'detections_in_network_coords': True,   # False: bbox already in raw image pixels
            'seg_mask_topic': '/vision/field_seg_mask',
            'use_line_seg': True,
            'max_line_points': 48,
            'line_max_range_m': 3.5,
            'line_grid_cell_m': 0.15,
            'line_sandwich_radius': 2,
            'align_depth': False,
            'depth_topic': '',
            'camera_info_topic': '/camera/camera/color/camera_info',
            'depth_camera_info_topic': '/camera/camera/depth/camera_info',
            'extrinsics_topic': '/camera/camera/extrinsics/depth_to_color',
            'field_frame': 'field',
            'odom_frame': 'world',          # frame of /localization/odom
            'base_frame': 'base_link',
            'base_yaw_offset': 0.0,
            'base_height_m': 0.72,
            'own_goal_side': -1,          # own goal at -x (-1) or +x (+1)
            'initial_mode': 'pose',        # pose | own_half | candidates
            'initial_x': -2.0, 'initial_y': 0.0, 'initial_yaw': 0.0,
            'initial_sigma_xy': 0.1, 'initial_sigma_yaw': 0.05,
            'candidates': [0.0],          # flat [x, y, yaw, ...]; empty -> re-entry points
            'num_particles': 400,
            'p_outlier': 0.15,
            'max_range_m': 5.0,
            'min_score': 0.4,
            'pitch_sigma_deg': 1.0,
            'bearing_sigma_deg': 1.5,
            'use_depth': True,
            'trust_yaw': True,
            'max_injection': 0.25,
            'publish_tf': True,
            'publish_rate_hz': 20.0,
            'tf_timeout_s': 0.05,
            'odom_history_s': 3.0,
            'odom_gap_s': 0.3,
            'seed': -1,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        p = {name: self.get_parameter(name).value for name in defaults}
        if not str(p['depth_topic']).strip():
            p['depth_topic'] = (
                '/camera/camera/aligned_depth_to_color/image_raw'
                if bool(p['align_depth']) else '/camera/camera/depth/image_rect_raw'
            )
        self.p = p
        self.field = load_field(str(p['field_config']))
        self.mcl = FieldMcl(self.field, MclConfig(
            num_particles=int(p['num_particles']), p_outlier=float(p['p_outlier']),
            max_range_m=float(p['max_range_m']), trust_yaw=bool(p['trust_yaw']),
            max_injection=float(p['max_injection']), line_max_range_m=float(p['line_max_range_m']),
            seed=None if int(p['seed']) < 0 else int(p['seed'])))
        self.proj = ProjectionConfig(max_range_m=float(p['max_range_m']),
                                     pitch_sigma_rad=math.radians(float(p['pitch_sigma_deg'])),
                                     bearing_sigma_rad=math.radians(float(p['bearing_sigma_deg'])),
                                     use_depth=bool(p['use_depth']))
        self.side = -1.0 if int(p['own_goal_side']) < 0 else 1.0
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.tf_pub = TransformBroadcaster(self) if p['publish_tf'] else None
        self.pose_pub = self.create_publisher(PoseWithCovarianceStamped, '/localization/global_pose', 2)
        self.status_pub = self.create_publisher(String, '/localization/global_status', 2)
        self.features_pub = self.create_publisher(PoseArray, '/localization/field_features', 2)
        self.create_subscription(Odometry, p['odom_topic'], self._on_odom, qos_profile_sensor_data)
        # BEST_EFFORT matches both BEST_EFFORT (ball_detection_node) and RELIABLE (Isaac) publishers.
        best_effort = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        try:
            from vision_msgs.msg import Detection2DArray
            self.create_subscription(Detection2DArray, p['detections_topic'], self._on_detections, best_effort)
        except ImportError:
            self.get_logger().warn(
                'vision_msgs not installed; field_localizer running without Detection2DArray '
                '(motion update from odom + optional seg_mask still active)'
            )
        if bool(p['use_line_seg']) and str(p['seg_mask_topic']).strip():
            self.create_subscription(Image, p['seg_mask_topic'], self._on_seg_mask, best_effort)
        self.create_subscription(Image, p['depth_topic'], self._on_depth, best_effort)
        self.create_subscription(CameraInfo, p['camera_info_topic'], self._on_info, best_effort)
        self.create_subscription(CameraInfo, p['depth_camera_info_topic'], self._on_depth_info, best_effort)
        extrinsics_cls = try_import_extrinsics_msg() if str(p['extrinsics_topic']).strip() else None
        if extrinsics_cls is not None:
            self.create_subscription(extrinsics_cls, p['extrinsics_topic'], self._on_extrinsics, 2)
        self.create_subscription(String, '/localization/global_reset', self._on_reset, 2)
        self.create_subscription(PoseWithCovarianceStamped, '/initialpose', self._on_initialpose, 2)
        self.create_timer(1.0 / float(p['publish_rate_hz']), self._publish)
        self.create_timer(1.0, self._publish_status)
        self.odom = deque()          # (stamp_s, x, y, base_yaw, attitude 3x3 of base_frame)
        self.depth = {}              # stamp_ns -> (depth metres array, frame_id)
        self.info = None
        self.depth_info = None
        self.extrinsics_cd = None
        self.counts = {c: 0 for c in LANDMARK_CLASSES}
        self.counts_window = {c: 0 for c in LANDMARK_CLASSES}
        self.dropped = {'no_tf': 0, 'no_odom': 0, 'no_info': 0, 'projection': 0, 'score': 0,
                        'seg_format': 0, 'seg_no_odom': 0, 'seg_no_tf': 0}
        self.last_line_points = 0
        self.updates = 0
        self.update_ms = deque(maxlen=50)
        self.last_feature_stamp = None
        self._last_update_s = None
        self.last_stamp = None
        self._reset(str(p['initial_mode']))

    # -- initialization ------------------------------------------------------
    def _reentry_poses(self):
        hl, hw = self.field.half_length, self.field.half_width
        poses = []
        for x in (0.25, 0.5, 0.75):        # along the own-half touch lines, facing into the field
            for sy in (-1.0, 1.0):
                poses.append((self.side * x * hl, sy * hw, -sy * math.pi / 2, 0.3, math.radians(10)))
        return poses

    def _own_region(self):
        hl = self.field.half_length + 0.5
        return (-hl, 0.3) if self.side < 0 else (-0.3, hl)

    def _reset(self, mode: str, pose=None):
        p = self.p
        if mode == 'pose' or pose is not None:
            x, y, yaw = pose if pose is not None else (p['initial_x'], p['initial_y'], p['initial_yaw'])
            self.mcl.initialize_pose(float(x), float(y), float(yaw),
                                     float(p['initial_sigma_xy']), float(p['initial_sigma_yaw']))
        elif mode == 'candidates':
            flat = [float(v) for v in p['candidates']]
            cands = [(flat[i], flat[i + 1], flat[i + 2], 0.3, math.radians(10)) for i in range(0, len(flat) - 2, 3)]
            self.mcl.initialize_poses(cands or self._reentry_poses(), uniform_fraction=0.2,
                                      region=self._own_region())
        elif mode == 'own_half':
            # Placed somewhere in the own half: half the particles around a kickoff-style placement
            # (facing the opponent goal, heading +-20 deg), half on the touch-line reentry poses.
            hl = self.field.half_length
            yaw = 0.0 if self.side < 0 else math.pi
            reentry = self._reentry_poses()
            kickoff = [(self.side * hl / 2, 0.0, yaw, hl / 2, math.radians(20))] * len(reentry)
            self.mcl.initialize_poses(kickoff + reentry, uniform_fraction=0.2, region=self._own_region())
        elif mode == 'reentry':
            self.mcl.initialize_poses(self._reentry_poses(), uniform_fraction=0.1, region=self._own_region())
        elif mode == 'field':
            self.mcl.initialize_uniform()
        else:
            self.get_logger().error(f'Unknown reset mode {mode!r}')
            return
        self.get_logger().info(f'Field localization reset: {mode if pose is None else pose}')

    def _on_reset(self, msg: String):
        text = msg.data.strip()
        if text.startswith('{'):
            d = json.loads(text)
            if 'dx' in d or 'dy' in d:  # TEST: shift the belief (a kidnap the filter is not told about)
                self.mcl.shift(d.get('dx', 0.0), d.get('dy', 0.0), d.get('dyaw', 0.0))
                self.get_logger().warning(f'Field belief shifted by {d} (test)')
            else:
                self._reset('pose', (d['x'], d['y'], d.get('yaw', 0.0)))
        else:
            self._reset(text)

    def _on_initialpose(self, msg: PoseWithCovarianceStamped):
        q = msg.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self._reset('pose', (msg.pose.pose.position.x, msg.pose.pose.position.y, yaw))

    # -- motion --------------------------------------------------------------
    def _on_odom(self, msg: Odometry):
        q, t = msg.pose.pose.orientation, msg.pose.pose.position
        try:
            r = quat_to_matrix((q.w, q.x, q.y, q.z)) @ rot_z(float(self.p['base_yaw_offset']))
        except ValueError:
            return
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        yaw = math.atan2(r[1, 0], r[0, 0])
        if self.odom:
            s0, x0, y0, yaw0, _ = self.odom[-1]
            if stamp <= s0:
                return
            dx, dy = t.x - x0, t.y - y0
            c, s = math.cos(yaw0), math.sin(yaw0)
            gap = stamp - s0
            self.mcl.predict(c * dx + s * dy, -s * dx + c * dy, float(wrap(yaw - yaw0)),
                             gap_s=gap if gap > float(self.p['odom_gap_s']) else 0.0)
        self.odom.append((stamp, t.x, t.y, yaw, r))
        while self.odom and self.odom[0][0] < stamp - float(self.p['odom_history_s']):
            self.odom.popleft()
        self.last_stamp = msg.header.stamp

    def _odom_at(self, stamp_s):
        """Odometry at stamp_s: interpolated between the bracketing entries when both are within
        ODOM_MATCH_S, else the nearest entry within ODOM_MATCH_S (buffer edges), else None."""
        if not self.odom:
            return None
        stamps = [o[0] for o in self.odom]   # ascending: _on_odom drops out-of-order stamps
        i = bisect.bisect_left(stamps, stamp_s)
        if i < len(stamps) and stamps[i] == stamp_s:
            return self.odom[i]
        if 0 < i < len(stamps):
            a, b = self.odom[i - 1], self.odom[i]
            if stamp_s - a[0] < ODOM_MATCH_S and b[0] - stamp_s < ODOM_MATCH_S:
                return interpolate_odom(a, b, stamp_s)
        near = [self.odom[j] for j in (i - 1, i) if 0 <= j < len(stamps)]
        best = min(near, key=lambda o: abs(o[0] - stamp_s))
        return best if abs(best[0] - stamp_s) < ODOM_MATCH_S else None

    def _update_dt(self, stamp_s: float) -> float:
        """Time since the previous MCL update (landmarks and lines share one clock). The clock
        only moves forward, so a late, older message neither rewinds it nor double counts time."""
        if self._last_update_s is None:
            dt = 1 / 15
        else:
            dt = max(stamp_s - self._last_update_s, 0.0)
        if self._last_update_s is None or stamp_s > self._last_update_s:
            self._last_update_s = stamp_s
        return dt

    def _level_from_cam(self, cam_frame: str, stamp_msg, then):
        """4x4 camera optical -> level frame at the image stamp (head TF + base attitude), or None."""
        try:
            tf = self.tf_buffer.lookup_transform(self.p['base_frame'], cam_frame, Time.from_msg(stamp_msg),
                                                 timeout=Duration(seconds=float(self.p['tf_timeout_s'])))
        except TransformException:
            return None
        rq, tt = tf.transform.rotation, tf.transform.translation
        base_from_cam = transform(quat_to_matrix((rq.w, rq.x, rq.y, rq.z)), (tt.x, tt.y, tt.z))
        level = np.eye(4)
        level[:3, :3] = level_from_base(then[4])
        return level @ base_from_cam

    # -- camera --------------------------------------------------------------
    def _on_info(self, msg: CameraInfo):
        self.info = msg

    def _on_depth_info(self, msg: CameraInfo):
        if msg.width > 0 and msg.height > 0 and len(msg.k) == 9:
            self.depth_info = msg

    def _on_extrinsics(self, msg):
        parsed = parse_extrinsics_msg(msg)
        if parsed is not None:
            self.extrinsics_cd = parsed

    def _on_depth(self, msg: Image):
        if msg.encoding == '16UC1':
            d = np.frombuffer(msg.data, dtype=np.uint16).reshape(msg.height, msg.width).astype(np.float32) * 1e-3
        elif msg.encoding == '32FC1':
            d = np.frombuffer(msg.data, dtype=np.float32).reshape(msg.height, msg.width)
        else:
            return
        self.depth[_stamp_ns(msg.header.stamp)] = (d, msg.header.frame_id)
        while len(self.depth) > 20:
            self.depth.pop(next(iter(self.depth)))

    def _nearest_depth(self, target_ns: int, tolerance_ns: int = 60_000_000):
        exact = self.depth.get(target_ns)
        if exact is not None:
            return exact
        if not self.depth or bool(self.p['align_depth']):
            return None
        key = min(self.depth, key=lambda c: abs(c - target_ns))
        return self.depth[key] if abs(key - target_ns) <= tolerance_ns else None

    def _depth_color_cal(self, k_color: np.ndarray, w: int, h: int, color_frame: str,
                         depth_arr: np.ndarray, depth_frame: str):
        if (not depth_frame or depth_frame == color_frame) and depth_arr.shape == (h, w):
            return DepthColorCalibration.aligned(k_color, w, h)
        if self.depth_info is None or depth_arr.shape != (int(self.depth_info.height), int(self.depth_info.width)):
            return None
        kd = np.asarray(self.depth_info.k, dtype=float).reshape(3, 3)
        try:
            tf = self.tf_buffer.lookup_transform(color_frame, depth_frame, Time())
            rq, tt = tf.transform.rotation, tf.transform.translation
            r_cd = quat_to_matrix((rq.w, rq.x, rq.y, rq.z))
            t_cd = np.array([tt.x, tt.y, tt.z], dtype=float)
        except (TransformException, ValueError):
            if self.extrinsics_cd is None:
                return None
            r_cd, t_cd = self.extrinsics_cd
        return DepthColorCalibration(
            k_color=k_color, color_width=w, color_height=h,
            k_depth=kd, depth_width=int(self.depth_info.width), depth_height=int(self.depth_info.height),
            r_color_from_depth=r_cd, t_color_from_depth=t_cd,
        )

    def _on_detections(self, msg):
        t0 = time.perf_counter()
        if self.info is None:
            self.dropped['no_info'] += 1
            return
        stamp_s = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        then, now = self._odom_at(stamp_s), (self.odom[-1] if self.odom else None)
        if then is None or now is None:
            self.dropped['no_odom'] += 1
            return
        cam_frame = msg.header.frame_id or self.info.header.frame_id
        level_from_cam = self._level_from_cam(cam_frame, msg.header.stamp, then)
        if level_from_cam is None:
            self.dropped['no_tf'] += 1
            return
        k = np.asarray(self.info.k, dtype=float).reshape(3, 3)
        w, h = int(self.info.width), int(self.info.height)
        depth_entry = self._nearest_depth(_stamp_ns(msg.header.stamp))
        depth = depth_cal = None
        if depth_entry is not None:
            depth, depth_frame = depth_entry
            depth_cal = self._depth_color_cal(k, w, h, cam_frame, depth, depth_frame)
        in_network = bool(self.p['detections_in_network_coords'])
        observations = []
        for det in msg.detections:
            if not det.results:
                continue
            hyp = det.results[0].hypothesis
            try:
                cls = int(hyp.class_id)
            except ValueError:
                continue
            if cls not in LANDMARK_CLASSES:
                continue
            if hyp.score < float(self.p['min_score']):
                self.dropped['score'] += 1
                continue
            b = det.bbox
            if in_network:
                cx, cy, bw, bh = network_to_image(b.center.position.x, b.center.position.y,
                                                  b.size_x, b.size_y, w, h)
            else:
                cx, cy, bw, bh = b.center.position.x, b.center.position.y, b.size_x, b.size_y
            u, v = reference_pixel(cls, cx, cy, bw, bh)
            dm = None
            if depth is not None and depth_cal is not None:
                if depth_cal.is_aligned:
                    iu, iv = int(round(min(max(u, 0), w - 1))), int(round(min(max(v - 2, 0), h - 1)))
                    patch = depth[max(iv - 2, 0):iv + 3, max(iu - 2, 0):iu + 3]
                    valid = patch[(patch > 0.1) & np.isfinite(patch)]
                    dm = float(np.median(valid)) if valid.size else None
                else:
                    rx = max(2.0, 2.0 * float(k[0, 0]) / float(depth_cal.k_depth[0, 0]))
                    ry = max(2.0, 2.0 * float(k[1, 1]) / float(depth_cal.k_depth[1, 1]))
                    v_ref = min(max(v - ry, 0.0), float(h - 1))
                    dm = sample_depth_in_color_roi(
                        depth, u - rx, v_ref - ry, u + rx, v_ref + ry,
                        depth_cal, z_min=0.1, z_max=10.0, min_samples=1,
                    )
            obs = project(cls, u, v, k, level_from_cam, -float(self.p['base_height_m']), depth_m=dm,
                          image_height=h, box_bottom=cy + bh / 2, score=float(hyp.score), config=self.proj)
            if obs is None:
                self.dropped['projection'] += 1
                continue
            # Observation at the image stamp -> current base frame (latency compensation).
            lx, ly = then_to_now(then, now, obs.xy)[0]
            obs.range_m, obs.bearing = math.hypot(lx, ly), math.atan2(ly, lx)
            observations.append(obs)
            self.counts[cls] += 1
            self.counts_window[cls] += 1
        if observations:
            dt = self._update_dt(stamp_s)
            self.mcl.update(observations, dt=dt)
            self.updates += 1
            self.last_feature_stamp = msg.header.stamp
            self.update_ms.append((time.perf_counter() - t0) * 1e3)
            self._publish_features(msg.header.stamp, observations)

    def _on_seg_mask(self, msg: Image):
        """Field-line points from the segmentation mask: an MCL update of its own, at the mask's
        stamp (odometry + head TF at that stamp), compensated to the current base pose."""
        if not bool(self.p['use_line_seg']) or self.info is None:
            return
        h_m, w_m, step = int(msg.height), int(msg.width), int(msg.step)
        if msg.encoding != 'mono8' or h_m <= 0 or w_m <= 0 or step < w_m or len(msg.data) < h_m * step:
            self.dropped['seg_format'] += 1
            return
        stamp_s = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        then, now = self._odom_at(stamp_s), (self.odom[-1] if self.odom else None)
        if then is None or now is None:
            self.dropped['seg_no_odom'] += 1
            return
        cam_frame = msg.header.frame_id or self.info.header.frame_id
        level_from_cam = self._level_from_cam(cam_frame, msg.header.stamp, then)
        if level_from_cam is None:
            self.dropped['seg_no_tf'] += 1
            return
        mask = np.frombuffer(msg.data, dtype=np.uint8, count=h_m * step).reshape(h_m, step)[:, :w_m]
        pts, sigmas = extract_line_points_from_seg_mask(
            mask, np.asarray(self.info.k, dtype=float).reshape(3, 3), level_from_cam,
            -float(self.p['base_height_m']), int(self.info.width), int(self.info.height),
            max_points=int(self.p['max_line_points']), line_max_range_m=float(self.p['line_max_range_m']),
            sandwich_radius=int(self.p['line_sandwich_radius']), grid_cell_m=float(self.p['line_grid_cell_m']),
            config=self.proj)
        self.last_line_points = len(pts)
        if not len(pts):
            return
        pts_now = then_to_now(then, now, pts)
        dt = self._update_dt(stamp_s)
        self.mcl.update([], line_points=pts_now, line_sigmas=sigmas, dt=dt)

    def _publish_features(self, stamp, observations):
        out = PoseArray()
        out.header.stamp = stamp
        out.header.frame_id = self.p['base_frame']
        for o in observations:
            pose = Pose()
            pose.position.x, pose.position.y = map(float, o.xy)
            pose.position.z = float(o.cls)  # class id, for debugging views
            pose.orientation.w = 1.0
            out.poses.append(pose)
        self.features_pub.publish(out)

    # -- output --------------------------------------------------------------
    def _publish(self):
        if not self.odom or self.last_stamp is None:
            return
        est = self.mcl.estimate()
        self.estimate = est
        x, y, yaw = (float(v) for v in est.pose)
        msg = PoseWithCovarianceStamped()
        msg.header.stamp = self.last_stamp
        msg.header.frame_id = self.p['field_frame']
        msg.pose.pose.position.x, msg.pose.pose.position.y = x, y
        o = msg.pose.pose.orientation
        o.w, o.x, o.y, o.z = _yaw_quat(yaw)
        cov = np.zeros((6, 6))
        cov[0, 0], cov[0, 1], cov[1, 0], cov[1, 1] = est.covariance[0, 0], est.covariance[0, 1], est.covariance[1, 0], est.covariance[1, 1]
        cov[0, 5] = cov[5, 0] = est.covariance[0, 2]
        cov[1, 5] = cov[5, 1] = est.covariance[1, 2]
        cov[5, 5] = est.covariance[2, 2]
        cov[2, 2] = cov[3, 3] = cov[4, 4] = 1e6  # z, roll, pitch: not estimated here
        msg.pose.covariance = [float(v) for v in cov.reshape(-1)]
        self.pose_pub.publish(msg)
        if self.tf_pub is not None:
            # field -> odom-world: T_field_base * inv(T_world_base); planar, base_frame heading.
            _, ox, oy, oyaw, _ = self.odom[-1]
            dyaw = yaw - oyaw
            c, s = math.cos(dyaw), math.sin(dyaw)
            tf = TransformStamped()
            tf.header.stamp = self.last_stamp
            tf.header.frame_id = self.p['field_frame']
            tf.child_frame_id = self.p['odom_frame']
            tf.transform.translation.x = x - (c * ox - s * oy)
            tf.transform.translation.y = y - (s * ox + c * oy)
            r = tf.transform.rotation
            r.w, r.x, r.y, r.z = _yaw_quat(dyaw)
            self.tf_pub.sendTransform(tf)

    def _publish_status(self):
        est = getattr(self, 'estimate', None) or self.mcl.estimate()
        now = self.get_clock().now()
        age = (None if self.last_feature_stamp is None
               else round((now - Time.from_msg(self.last_feature_stamp)).nanoseconds * 1e-9, 2))
        status = {
            'status': est.status,
            'pose': [round(float(v), 3) for v in est.pose],
            'sigma_xy': round(float(math.sqrt(max(est.covariance[0, 0], est.covariance[1, 1]))), 3),
            'sigma_yaw_deg': round(math.degrees(math.sqrt(est.covariance[2, 2])), 2),
            'cluster_mass': round(est.cluster_mass, 3), 'mirror_mass': round(est.mirror_mass, 3),
            'ess': round(est.ess, 1), 'match_rate': round(self.mcl.match_rate, 3),
            'injected': self.mcl.injected, 'updates': self.updates,
            'last_feature_age_s': age,
            'features_last_s': {str(c): n for c, n in self.counts_window.items() if n},
            'features_total': {str(c): n for c, n in self.counts.items() if n},
            'dropped': self.dropped,
            'update_ms_p50': round(float(np.median(self.update_ms)), 2) if self.update_ms else None,
            'line_updates': int(self.mcl.line_updates),
            'last_line_points': int(self.last_line_points),
            'line_match_rate': round(float(self.mcl.line_match_rate), 3),
            'last_landmark_age_s': round(float(self.mcl.last_landmark_age_s), 2),
        }
        self.counts_window = {c: 0 for c in LANDMARK_CLASSES}
        self.status_pub.publish(String(data=json.dumps(status)))


def main(args=None):
    rclpy.init(args=args)
    node = FieldLocalizer()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
