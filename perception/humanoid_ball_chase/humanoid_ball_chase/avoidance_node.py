"""ROS 2 integration for the ball-chase obstacle-avoidance pipeline.

This node is the sole final command publisher when enabled.  It treats the
vision command as an upper bound, publishes zero on stale input, and does not
replace the existing safety or mode-management layers.
"""
from __future__ import annotations

import math
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped, TwistStamped
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformException, TransformListener

from .depth_projection import (
    DepthColorCalibration,
    parse_extrinsics_msg,
    sample_depth_values_in_color_roi,
    try_import_extrinsics_msg,
)
from .isaac_detections import network_to_image, stamp_ns
from .obstacle_avoidance import (
    AvoidArbiter,
    AvoidFollower,
    DetourPlanner,
    RobotObstacleTracker,
    merge_obstacle_grids,
)


def _quat_matrix(q):
    x, y, z, w = map(float, (q.x, q.y, q.z, q.w))
    norm = x*x + y*y + z*z + w*w
    if not math.isfinite(norm) or norm < 1e-12:
        raise ValueError('invalid quaternion')
    scale = 2.0 / norm
    return np.array([
        [1-scale*(y*y+z*z), scale*(x*y-z*w), scale*(x*z+y*w)],
        [scale*(x*y+z*w), 1-scale*(x*x+z*z), scale*(y*z-x*w)],
        [scale*(x*z-y*w), scale*(y*z+x*w), 1-scale*(x*x+y*y)],
    ])


def _identity_orientation(q) -> bool:
    return (abs(q.x) < 1e-8 and abs(q.y) < 1e-8 and abs(q.z) < 1e-8
            and abs(abs(q.w) - 1.0) < 1e-8)


class BallChaseAvoidance(Node):
    """Fuse route-A/B obstacle sources and arbitrate a bounded chase command."""

    def __init__(self):
        super().__init__('ball_chase_avoidance')
        defaults = {
            'mode': 'A',
            'odom_topic': '/odom',
            'odom_frame': 'odom',
            'base_frame': 'base_link',
            'auto_floating_base_yaw': True,
            'base_yaw_offset_rad': 0.0,
            'detections_topic': '/isaac_yolo/detections',
            'align_depth': False,
            'depth_topic': '',
            'camera_info_topic': '/camera/camera/color/camera_info',
            'depth_camera_info_topic': '/camera/camera/depth/camera_info',
            'extrinsics_topic': '/camera/camera/extrinsics/depth_to_color',
            'local_costmap_topic': '/local_costmap/costmap',
            'robot_class_id': 2,
            'map_resolution': 0.10,
            'field_length_m': 9.0,
            'field_width_m': 6.0,
            'robot_radius_m': 0.42,
            'fallback_radius_m': 0.30,
            'ball_clear_radius_m': 0.24,
            'max_speed': 0.20,
            'max_yaw_rate': 0.50,
            'command_timeout_s': 0.30,
            'stop_dist_m': 0.22,
            'slow_dist_m': 0.60,
            'control_rate_hz': 20.0,
            'tf_timeout_s': 0.05,
            'odom_timeout_s': 0.50,
            'ball_timeout_s': 1.50,
            'external_timeout_s': 1.50,
            'require_external_costmap': True,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        self.p = {name: self.get_parameter(name).value for name in defaults}
        if not str(self.p['depth_topic']).strip():
            self.p['depth_topic'] = (
                '/camera/camera/aligned_depth_to_color/image_raw'
                if bool(self.p['align_depth']) else '/camera/camera/depth/image_rect_raw'
            )
        self.mode = str(self.p['mode']).lower()
        if self.mode not in ('a', 'b', 'stvl'):
            raise ValueError("mode must be A, B or stvl")
        numeric = ('map_resolution', 'field_length_m', 'field_width_m',
                   'robot_radius_m', 'fallback_radius_m', 'ball_clear_radius_m',
                   'max_speed', 'max_yaw_rate', 'command_timeout_s', 'stop_dist_m',
                   'slow_dist_m', 'control_rate_hz', 'tf_timeout_s',
                   'odom_timeout_s', 'ball_timeout_s', 'external_timeout_s')
        if (not all(math.isfinite(float(self.p[name])) for name in numeric)
                or not math.isfinite(float(self.p['base_yaw_offset_rad']))
                or min(float(self.p[name]) for name in numeric) <= 0.0
                or float(self.p['slow_dist_m']) <= float(self.p['stop_dist_m'])):
            raise ValueError('invalid avoidance geometry, limits or timeout')

        self.tracker = RobotObstacleTracker()
        self.detour_planner = DetourPlanner()
        self.follower = AvoidFollower()
        self.arbiter = AvoidArbiter()
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self._direct = (0.0, 0.0)
        self._direct_receipt = -math.inf
        self._odom = None
        self._odom_receipt = -math.inf
        self._ball = None
        self._ball_receipt = -math.inf
        self._camera_info = None
        self._depth_camera_info = None
        self._extrinsics_cd = None
        self._depth = {}
        self._last_cam_odom = None
        self._external = None
        self._external_receipt = -math.inf
        self._last_stale_warn = -math.inf
        self._map = self._default_field_map()

        self.command_pub = self.create_publisher(TwistStamped, '/ball_chase/cmd_vel', 2)
        self.track_grid_pub = self.create_publisher(OccupancyGrid, '/obstacles/track_grid', 2)
        self.create_subscription(TwistStamped, '/ball_chase/cmd_vel_direct', self._on_direct, 2)
        self.create_subscription(Odometry, str(self.p['odom_topic']), self._on_odom, 2)
        self.create_subscription(
            PointStamped, '/vision/ball_3d_position', self._on_ball, qos_profile_sensor_data)
        map_qos = QoSProfile(depth=2, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(OccupancyGrid, '/ball_chase/map', self._on_map, map_qos)
        if self.mode in ('b', 'stvl'):
            self.create_subscription(
                OccupancyGrid, str(self.p['local_costmap_topic']), self._on_external, 2)
        if self.mode in ('a', 'b'):
            from vision_msgs.msg import Detection2DArray
            self.create_subscription(
                Detection2DArray, str(self.p['detections_topic']), self._on_detections,
                qos_profile_sensor_data)
            self.create_subscription(
                Image, str(self.p['depth_topic']), self._on_depth, qos_profile_sensor_data)
            self.create_subscription(
                CameraInfo, str(self.p['camera_info_topic']), self._on_camera_info,
                qos_profile_sensor_data)
            self.create_subscription(
                CameraInfo, str(self.p['depth_camera_info_topic']), self._on_depth_camera_info,
                qos_profile_sensor_data)
            extrinsics_cls = try_import_extrinsics_msg() if str(self.p['extrinsics_topic']).strip() else None
            if extrinsics_cls is not None:
                self.create_subscription(
                    extrinsics_cls, str(self.p['extrinsics_topic']), self._on_extrinsics, 2)
        self.create_timer(1.0 / float(self.p['control_rate_hz']), self._tick)

    def _clock_s(self):
        return time.monotonic()

    def _default_field_map(self):
        resolution = float(self.p['map_resolution'])
        width = max(3, int(math.ceil(float(self.p['field_length_m']) / resolution)) + 2)
        height = max(3, int(math.ceil(float(self.p['field_width_m']) / resolution)) + 2)
        msg = OccupancyGrid()
        msg.header.frame_id = str(self.p['odom_frame'])
        msg.info.resolution = resolution
        msg.info.width, msg.info.height = width, height
        msg.info.origin.position.x = -width * resolution / 2.0
        msg.info.origin.position.y = -height * resolution / 2.0
        msg.info.origin.orientation.w = 1.0
        # Leave the fallback grid open (no synthetic walls around odom origin,
        # which is the robot's boot pose rather than field centre).
        cells = np.zeros((height, width), dtype=np.int8)
        msg.data = cells.reshape(-1).tolist()
        return msg

    def _on_direct(self, msg):
        vx, wz = float(msg.twist.linear.x), float(msg.twist.angular.z)
        if math.isfinite(vx) and math.isfinite(wz):
            self._direct = (vx, wz)
            self._direct_receipt = self._clock_s()

    def _on_odom(self, msg):
        if msg.header.frame_id != self._map.header.frame_id:
            return
        q, p = msg.pose.pose.orientation, msg.pose.pose.position
        yaw = math.atan2(2.0 * (q.w*q.z + q.x*q.y),
                         1.0 - 2.0 * (q.y*q.y + q.z*q.z))
        if bool(self.p['auto_floating_base_yaw']) and msg.child_frame_id == 'floating_base':
            yaw += math.pi / 2.0
        yaw += float(self.p['base_yaw_offset_rad'])
        yaw = math.atan2(math.sin(yaw), math.cos(yaw))
        if np.isfinite([p.x, p.y, yaw]).all():
            self._odom = (float(p.x), float(p.y), float(yaw))
            self._odom_receipt = self._clock_s()

    def _transform(self, target, source, stamp):
        """Non-blocking TF lookup at ``stamp`` with latest-TF fallback."""
        zero = Duration(seconds=0.0)
        try:
            tf = self.tf_buffer.lookup_transform(target, source, Time.from_msg(stamp), timeout=zero)
        except TransformException:
            tf = self.tf_buffer.lookup_transform(target, source, Time(), timeout=zero)
        matrix = np.eye(4)
        matrix[:3, :3] = _quat_matrix(tf.transform.rotation)
        t = tf.transform.translation
        matrix[:3, 3] = (t.x, t.y, t.z)
        return matrix

    def _transform_or_latest(self, target, source, stamp):
        return self._transform(target, source, stamp)

    def _on_ball(self, msg):
        source = msg.header.frame_id.strip()
        if not source:
            return
        try:
            transform = self._transform(self._map.header.frame_id, source, msg.header.stamp)
        except (TransformException, ValueError):
            return
        point = transform @ np.array([msg.point.x, msg.point.y, msg.point.z, 1.0])
        if np.isfinite(point).all():
            self._ball = (float(point[0]), float(point[1]))
            self._ball_receipt = self._clock_s()

    def _on_map(self, msg):
        info, q = msg.info, msg.info.origin.orientation
        if (not msg.header.frame_id or info.width < 1 or info.height < 1
                or info.width * info.height > 250000 or info.resolution <= 0.0
                or len(msg.data) != info.width * info.height or not _identity_orientation(q)):
            return
        try:
            cells = np.asarray(msg.data, dtype=np.int16)
        except (TypeError, ValueError, OverflowError):
            return
        if np.any(cells < -1) or np.any(cells > 100):
            return
        self._map = msg
        if self._odom is not None and msg.header.frame_id != str(self.p['odom_frame']):
            self._odom = None
            self._odom_receipt = -math.inf

    def _on_external(self, msg):
        self._external = msg
        self._external_receipt = self._clock_s()

    def _on_camera_info(self, msg):
        if msg.width > 0 and msg.height > 0 and len(msg.k) == 9:
            k = np.asarray(msg.k, dtype=float).reshape(3, 3)
            if np.isfinite(k).all() and k[0, 0] > 0.0 and k[1, 1] > 0.0:
                self._camera_info = msg

    def _on_depth_camera_info(self, msg):
        if msg.width > 0 and msg.height > 0 and len(msg.k) == 9:
            k = np.asarray(msg.k, dtype=float).reshape(3, 3)
            if np.isfinite(k).all() and k[0, 0] > 0.0 and k[1, 1] > 0.0:
                self._depth_camera_info = msg

    def _on_extrinsics(self, msg):
        parsed = parse_extrinsics_msg(msg)
        if parsed is not None:
            self._extrinsics_cd = parsed

    def _on_depth(self, msg):
        try:
            if msg.encoding == '16UC1':
                depth = np.frombuffer(msg.data, dtype=np.uint16).reshape(msg.height, msg.width)
            elif msg.encoding == '32FC1':
                metres = np.frombuffer(msg.data, dtype=np.float32).reshape(msg.height, msg.width)
                depth = metres.astype(np.float32) * 1000.0
            else:
                return
        except (ValueError, TypeError):
            return
        self._depth[stamp_ns(msg.header.stamp)] = (depth, msg.header.frame_id, msg.header.stamp)
        while len(self._depth) > 20:
            self._depth.pop(next(iter(self._depth)))

    def _nearest_depth(self, target_ns: int, tolerance_ns: int = 50_000_000):
        if not self._depth:
            return None
        key = min(self._depth, key=lambda candidate: abs(candidate - target_ns))
        return self._depth[key] if abs(key - target_ns) <= tolerance_ns else None

    def _depth_color_cal(self, color_info: CameraInfo, color_frame: str,
                         depth_shape: tuple[int, int], depth_frame: str, stamp):
        kc = np.asarray(color_info.k, dtype=np.float64).reshape(3, 3)
        if (not depth_frame or depth_frame == color_frame) and depth_shape == (int(color_info.height), int(color_info.width)):
            return DepthColorCalibration.aligned(kc, int(color_info.width), int(color_info.height))
        d_info = self._depth_camera_info
        if d_info is None or depth_shape != (int(d_info.height), int(d_info.width)):
            return None
        kd = np.asarray(d_info.k, dtype=np.float64).reshape(3, 3)
        try:
            t_cd = self._transform(color_frame, depth_frame, stamp)
            r_cd, t_vec = t_cd[:3, :3], t_cd[:3, 3]
        except (TransformException, ValueError):
            if self._extrinsics_cd is None:
                return None
            r_cd, t_vec = self._extrinsics_cd
        return DepthColorCalibration(
            k_color=kc, color_width=int(color_info.width), color_height=int(color_info.height),
            k_depth=kd, depth_width=int(d_info.width), depth_height=int(d_info.height),
            r_color_from_depth=r_cd, t_color_from_depth=t_vec,
        )

    def _on_detections(self, msg):
        info = self._camera_info
        if info is None:
            return
        frame = msg.header.frame_id or info.header.frame_id
        if not frame:
            return
        try:
            odom_from_cam = self._transform(self._map.header.frame_id, frame, msg.header.stamp)
            cam_from_odom = np.linalg.inv(odom_from_cam)
        except (TransformException, ValueError, np.linalg.LinAlgError):
            return
        self._last_cam_odom = cam_from_odom
        k = np.asarray(info.k, dtype=float).reshape(3, 3)
        width, height = int(info.width), int(info.height)
        depth_entry = self._nearest_depth(stamp_ns(msg.header.stamp))
        depth_arr = depth_cal = None
        if depth_entry is not None:
            depth_arr, depth_frame, depth_stamp = depth_entry
            depth_cal = self._depth_color_cal(info, frame, depth_arr.shape[:2], depth_frame, depth_stamp)
        observations = []
        for detection in msg.detections:
            if not detection.results:
                continue
            hypothesis = detection.results[0].hypothesis
            try:
                cls = int(hypothesis.class_id)
            except (TypeError, ValueError):
                continue
            if cls != int(self.p['robot_class_id']):
                continue
            box = detection.bbox
            u, v, bw, bh = network_to_image(
                box.center.position.x, box.center.position.y,
                box.size_x, box.size_y, width, height)
            depth_arg = None
            if depth_arr is not None and depth_cal is not None:
                if depth_cal.is_aligned:
                    depth_arg = depth_arr
                else:
                    vals_m = sample_depth_values_in_color_roi(
                        depth_arr.astype(np.float64) * 1e-3,
                        u - 0.5 * bw, v - 0.5 * bh,
                        u + 0.5 * bw, v + 0.5 * bh,
                        depth_cal, z_min=0.10, z_max=10.0,
                    )
                    if vals_m.size:
                        depth_arg = vals_m * 1000.0
            projected = self.tracker.project_robot_detection(
                u, v, bw, bh, width, height, k, odom_from_cam, depth_arg)
            if projected is not None:
                observations.append(projected)
        # Track expiry uses the same receipt clock as command watchdogs.  Image
        # stamps remain the source for TF/depth synchronization only.
        stamp = self._clock_s()
        self.tracker.update(stamp, observations, cam_from_odom, k, width, height)
        self._publish_track_grid()

    def _map_cells(self):
        return np.asarray(self._map.data, dtype=np.int8).reshape(
            self._map.info.height, self._map.info.width)

    def _track_cells(self):
        info = self._map.info
        return self.tracker.rasterize(
            info.width, info.height, info.resolution,
            (info.origin.position.x, info.origin.position.y))

    def _publish_track_grid(self):
        if self.mode not in ('a', 'b'):
            return
        msg = OccupancyGrid()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self._map.header.frame_id
        msg.info = self._map.info
        msg.data = self._track_cells().reshape(-1).tolist()
        self.track_grid_pub.publish(msg)

    def _aligned_external_cells(self, now: float):
        msg = self._external
        if msg is None or (now - self._external_receipt) > float(self.p['external_timeout_s']):
            return None
        info, base = msg.info, self._map.info
        if (not msg.header.frame_id or info.width < 1 or info.height < 1
                or info.resolution <= 0.0
                or len(msg.data) != info.width * info.height
                or not _identity_orientation(info.origin.orientation)):
            return None
        source = np.asarray(msg.data, dtype=np.int16).reshape(info.height, info.width)
        aligned = np.zeros((base.height, base.width), dtype=np.int8)
        rows, cols = np.nonzero(source >= 50)
        if not rows.size:
            return aligned
        world_x = info.origin.position.x + (cols + 0.5) * info.resolution
        world_y = info.origin.position.y + (rows + 0.5) * info.resolution
        if msg.header.frame_id != self._map.header.frame_id:
            try:
                tf = self._transform_or_latest(
                    self._map.header.frame_id, msg.header.frame_id, msg.header.stamp)
            except (TransformException, ValueError):
                return None
            pts = np.column_stack((world_x, world_y, np.zeros_like(world_x)))
            transformed = pts @ tf[:3, :3].T + tf[:3, 3]
            world_x, world_y = transformed[:, 0], transformed[:, 1]
        target_x = np.floor((world_x - base.origin.position.x) / base.resolution).astype(int)
        target_y = np.floor((world_y - base.origin.position.y) / base.resolution).astype(int)
        valid = ((target_x >= 0) & (target_x < base.width)
                 & (target_y >= 0) & (target_y < base.height))
        aligned[target_y[valid], target_x[valid]] = np.clip(
            source[rows[valid], cols[valid]], 0, 100).astype(np.int8)
        return aligned

    def _tick(self):
        now = self._clock_s()
        if self.mode in ('a', 'b') and self._camera_info is not None and self._last_cam_odom is not None:
            info = self._camera_info
            self.tracker.update(now, [], self._last_cam_odom,
                                np.asarray(info.k).reshape(3, 3), info.width, info.height)
            self._publish_track_grid()

        direct_age = now - self._direct_receipt
        odom = (self._odom if (self._odom is not None
                               and (now - self._odom_receipt) <= float(self.p['odom_timeout_s']))
                else None)
        ball = (self._ball if (self._ball is not None
                               and (now - self._ball_receipt) <= float(self.p['ball_timeout_s']))
                else None)
        external = self._aligned_external_cells(now) if self.mode in ('b', 'stvl') else None

        # Fail closed when odometry is absent/stale, or in Route B / STVL modes
        # when the local costmap is absent/stale and direct wants forward motion.
        costmap_missing = (
            self.mode in ('b', 'stvl')
            and bool(self.p['require_external_costmap'])
            and external is None
            and self._direct[0] > 0.0
        )
        if costmap_missing and (now - self._last_stale_warn) >= 2.0:
            self.get_logger().warn(
                f'Local costmap ({self.p["local_costmap_topic"]}) missing/stale in mode={self.mode}; '
                'failing closed (zero cmd_vel).')
            self._last_stale_warn = now
        fail_closed = (odom is None) or costmap_missing

        avoid_cmd, avoid_age = (0.0, 0.0), math.inf
        blocked, nearest = False, math.inf
        if not fail_closed and odom is not None:
            base = self._map_cells()
            extras, protected = [], []
            if self.mode in ('a', 'b'):
                protected.append(self._track_cells())
            if external is not None:
                extras.append(external)
            info = self._map.info
            merged = merge_obstacle_grids(
                base, extras, info.resolution,
                (info.origin.position.x, info.origin.position.y),
                ball_xy=ball,
                ball_clear_radius_m=float(self.p['ball_clear_radius_m']),
                protected_grids=protected)
            if ball is not None:
                blocked, nearest = self.tracker.corridor_status(
                    odom[:2], ball,
                    external_grid=[merged],
                    resolution=info.resolution,
                    origin_xy=(info.origin.position.x, info.origin.position.y))
                route, _ = self.detour_planner.plan(
                    merged, info.resolution,
                    (info.origin.position.x, info.origin.position.y),
                    odom[:2], ball, blocked,
                    robot_radius=float(self.p['robot_radius_m']),
                    fallback_radius=float(self.p['fallback_radius_m']),
                    approach_snap=True)
                avoid_cmd = self.follower.compute(
                    *odom, route, max_speed=float(self.p['max_speed']),
                    max_yaw_rate=float(self.p['max_yaw_rate']))
                avoid_age = 0.0
            elif self._direct[0] > 0.0:
                probe_goal = (odom[0] + 1.5 * math.cos(odom[2]),
                              odom[1] + 1.5 * math.sin(odom[2]))
                _, nearest = self.tracker.corridor_status(
                    odom[:2], probe_goal,
                    external_grid=[merged],
                    resolution=info.resolution,
                    origin_xy=(info.origin.position.x, info.origin.position.y))

        if fail_closed:
            vx, wz = 0.0, 0.0
        else:
            vx, wz, _ = self.arbiter.arbitrate(
                self._direct, avoid_cmd, direct_age, avoid_age, blocked, nearest,
                max_speed=float(self.p['max_speed']), max_yaw_rate=float(self.p['max_yaw_rate']),
                timeout_s=float(self.p['command_timeout_s']),
                stop_dist_m=float(self.p['stop_dist_m']), slow_dist_m=float(self.p['slow_dist_m']))
        command = TwistStamped()
        command.header.stamp = self.get_clock().now().to_msg()
        command.header.frame_id = str(self.p['base_frame'])
        command.twist.linear.x, command.twist.angular.z = float(vx), float(wz)
        self.command_pub.publish(command)


def main(args=None):
    rclpy.init(args=args)
    node = BallChaseAvoidance()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
