"""Masked RGB-D obstacle cloud and lightweight temporal costmap publisher."""
from __future__ import annotations

import math
import time

import numpy as np
import rclpy
from builtin_interfaces.msg import Time as TimeMsg
from geometry_msgs.msg import PointStamped
from nav_msgs.msg import OccupancyGrid
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
from tf2_ros import Buffer, TransformException, TransformListener
from vision_msgs.msg import Detection2DArray

from .depth_projection import (
    DepthColorCalibration,
    parse_extrinsics_msg,
    try_import_extrinsics_msg,
)
from .isaac_detections import network_to_image, stamp_ns
from .obstacle_avoidance import BallDepthMasker, TemporalVoxelGrid


def _quat_matrix(q) -> np.ndarray:
    x, y, z, w = map(float, (q.x, q.y, q.z, q.w))
    norm = x*x + y*y + z*z + w*w
    if not math.isfinite(norm) or norm < 1e-12:
        raise ValueError('invalid quaternion')
    s = 2.0 / norm
    return np.array([
        [1-s*(y*y+z*z), s*(x*y-z*w), s*(x*z+y*w)],
        [s*(x*y+z*w), 1-s*(x*x+z*z), s*(y*z-x*w)],
        [s*(x*z-y*w), s*(y*z+x*w), 1-s*(x*x+y*y)],
    ])


def _pack_pointcloud2(points_xyz, stamp: TimeMsg, frame_id: str) -> PointCloud2:
    """Pack finite ``(x, y, z)`` float32 points into a compact PointCloud2."""
    try:
        points = np.asarray(points_xyz, dtype=np.float32).reshape(-1, 3)
    except (TypeError, ValueError, OverflowError):
        points = np.empty((0, 3), dtype=np.float32)
    points = np.ascontiguousarray(points[np.isfinite(points).all(axis=1)], dtype='<f4')
    msg = PointCloud2()
    msg.header.stamp = stamp
    msg.header.frame_id = str(frame_id)
    msg.height = 1
    msg.width = int(points.shape[0])
    msg.fields = [
        PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
    ]
    msg.is_bigendian = False
    msg.point_step = 12
    msg.row_step = msg.point_step * msg.width
    msg.data = points.tobytes()
    msg.is_dense = True
    return msg


class DepthObstacleNode(Node):
    """Convert aligned depth into a ball-masked cloud and optional odom costmap."""

    def __init__(self) -> None:
        super().__init__('ball_chase_depth_obstacles')
        defaults = {
            'odom_frame': 'odom',
            'base_frame': 'base_footprint',
            'align_depth': False,
            'depth_topic': '',
            'camera_info_topic': '/camera/camera/color/camera_info',
            'depth_camera_info_topic': '/camera/camera/depth/camera_info',
            'extrinsics_topic': '/camera/camera/extrinsics/depth_to_color',
            'detections_topic': '/isaac_yolo/detections',
            'ball_3d_topic': '/vision/ball_3d_position',
            'cloud_topic': '/obstacles/depth_points',
            'costmap_topic': '/local_costmap/costmap',
            'ball_class_id': 0,
            'ball_score_threshold': 0.25,
            'ball_mask': True,
            'ball_hold_s': 0.85,
            'sync_wait_wall_s': 0.045,
            'stride': 4,
            'min_range_m': 0.50,
            'max_range_m': 3.0,
            'self_body_radius_m': 0.52,
            'cloud_rate_hz': 10.0,
            'publish_cloud': True,
            'publish_local_costmap': False,
            'voxel_size': 0.06,
            'voxel_decay_s': 2.5,
            'min_obstacle_height_m': 0.08,
            'max_obstacle_height_m': 0.95,
            'mark_threshold': 2,
            'costmap_resolution': 0.05,
            'costmap_size_m': 6.0,
            'tf_timeout_s': 0.05,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        self.p = {name: self.get_parameter(name).value for name in defaults}
        if not str(self.p['depth_topic']).strip():
            self.p['depth_topic'] = (
                '/camera/camera/aligned_depth_to_color/image_raw'
                if bool(self.p['align_depth']) else '/camera/camera/depth/image_rect_raw'
            )
        positive = ('ball_hold_s', 'stride', 'max_range_m', 'cloud_rate_hz',
                    'voxel_size', 'voxel_decay_s', 'max_obstacle_height_m',
                    'mark_threshold', 'costmap_resolution', 'costmap_size_m', 'tf_timeout_s')
        if (not all(math.isfinite(float(self.p[name])) and float(self.p[name]) > 0.0
                    for name in positive)
                or float(self.p['sync_wait_wall_s']) < 0.0
                or float(self.p['min_range_m']) < 0.0
                or float(self.p['max_range_m']) <= float(self.p['min_range_m'])
                or float(self.p['max_obstacle_height_m']) <=
                   float(self.p['min_obstacle_height_m'])):
            raise ValueError('invalid depth-obstacle parameters')

        self.masker = BallDepthMasker(hold_s=float(self.p['ball_hold_s']))
        self.grid = TemporalVoxelGrid(
            resolution=float(self.p['costmap_resolution']),
            width_m=float(self.p['costmap_size_m']),
            height_m=float(self.p['costmap_size_m']),
            voxel_size=float(self.p['voxel_size']),
            voxel_decay_s=float(self.p['voxel_decay_s']),
            min_obstacle_height_m=float(self.p['min_obstacle_height_m']),
            max_obstacle_height_m=float(self.p['max_obstacle_height_m']),
            mark_threshold=int(self.p['mark_threshold']),
            min_range_m=float(self.p['min_range_m']),
            max_range_m=float(self.p['max_range_m']),
            self_body_radius_m=float(self.p['self_body_radius_m']),
            stride=int(self.p['stride']))
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self._camera_info = None
        self._depth_camera_info = None
        self._extrinsics_cd = None
        self._depth_cache = {}
        self._boxes = {}
        self._pending = {}
        self._last_detection_wall = -math.inf
        self._last_cloud_wall = -math.inf

        self.cloud_pub = self.create_publisher(
            PointCloud2, str(self.p['cloud_topic']), qos_profile_sensor_data)
        self.costmap_pub = self.create_publisher(OccupancyGrid, str(self.p['costmap_topic']), 2)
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
        if bool(self.p['ball_mask']):
            self.create_subscription(
                Detection2DArray, str(self.p['detections_topic']), self._on_detections,
                qos_profile_sensor_data)
            self.create_subscription(
                PointStamped, str(self.p['ball_3d_topic']), self._on_ball_point,
                qos_profile_sensor_data)
        self.create_timer(0.005, self._flush_pending)

    def _transform(self, target: str, source: str, stamp) -> np.ndarray:
        """Non-blocking TF lookup at ``stamp`` with latest-TF fallback.

        Using a zero timeout avoids deadlocking the single-threaded rclpy
        executor when an image stamp slightly leads the latest TF sample.
        """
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

    @staticmethod
    def _decode_depth(msg: Image) -> np.ndarray | None:
        try:
            if msg.encoding == '16UC1':
                return np.frombuffer(msg.data, dtype=np.uint16).reshape(msg.height, msg.width)
            if msg.encoding == '32FC1':
                metres = np.frombuffer(msg.data, dtype=np.float32).reshape(msg.height, msg.width)
                return metres.astype(np.float32) * 1000.0
        except (TypeError, ValueError):
            return None
        return None

    def _on_camera_info(self, msg: CameraInfo) -> None:
        if msg.width > 0 and msg.height > 0 and len(msg.k) == 9:
            k = np.asarray(msg.k, dtype=float).reshape(3, 3)
            if np.isfinite(k).all() and k[0, 0] > 0.0 and k[1, 1] > 0.0:
                self._camera_info = msg

    def _on_depth_camera_info(self, msg: CameraInfo) -> None:
        if msg.width > 0 and msg.height > 0 and len(msg.k) == 9:
            k = np.asarray(msg.k, dtype=float).reshape(3, 3)
            if np.isfinite(k).all() and k[0, 0] > 0.0 and k[1, 1] > 0.0:
                self._depth_camera_info = msg

    def _on_extrinsics(self, msg) -> None:
        parsed = parse_extrinsics_msg(msg)
        if parsed is not None:
            self._extrinsics_cd = parsed

    def _resolve_depth_info(self, depth_frame: str, depth_shape: tuple[int, int]):
        dh, dw = depth_shape
        for cand in (self._depth_camera_info, self._camera_info):
            if cand is None:
                continue
            if int(cand.width) == dw and int(cand.height) == dh:
                if not depth_frame or not cand.header.frame_id or cand.header.frame_id == depth_frame:
                    return cand
        return None

    def _depth_color_cal(self, color_info: CameraInfo, depth_info: CameraInfo,
                         color_frame: str, depth_frame: str, stamp) -> DepthColorCalibration | None:
        kc = np.asarray(color_info.k, dtype=np.float64).reshape(3, 3)
        if not depth_frame or depth_frame == color_frame:
            return DepthColorCalibration.aligned(kc, int(color_info.width), int(color_info.height))
        kd = np.asarray(depth_info.k, dtype=np.float64).reshape(3, 3)
        try:
            t_cd = self._transform(color_frame, depth_frame, stamp)
            r_cd, t_vec = t_cd[:3, :3], t_cd[:3, 3]
        except (TransformException, ValueError):
            if self._extrinsics_cd is None:
                return None
            r_cd, t_vec = self._extrinsics_cd
        return DepthColorCalibration(
            k_color=kc, color_width=int(color_info.width), color_height=int(color_info.height),
            k_depth=kd, depth_width=int(depth_info.width), depth_height=int(depth_info.height),
            r_color_from_depth=r_cd, t_color_from_depth=t_vec,
        )

    def _on_depth(self, msg: Image) -> None:
        depth = self._decode_depth(msg)
        if depth is None:
            return
        key = stamp_ns(msg.header.stamp)
        self._depth_cache[key] = (depth, msg.header.frame_id, msg.header.stamp)
        while len(self._depth_cache) > 30:
            self._depth_cache.pop(next(iter(self._depth_cache)))
        now = time.monotonic()
        isaac_active = bool(self.p['ball_mask']) and (now - self._last_detection_wall <= 2.0)
        if isaac_active and float(self.p['sync_wait_wall_s']) > 0.0 and self._nearest_boxes(key, 5_000_000) is None:
            self._pending[key] = (now + float(self.p['sync_wait_wall_s']), msg, depth)
        else:
            self._process_depth(msg, depth)

    def _nearest_boxes(self, target_ns: int, tolerance_ns: int = 40_000_000):
        if not self._boxes:
            return None
        key = min(self._boxes, key=lambda candidate: abs(candidate - target_ns))
        return self._boxes[key][1] if abs(key - target_ns) <= tolerance_ns else None

    def _flush_pending(self) -> None:
        now = time.monotonic()
        ready = [key for key, (deadline, _, _) in self._pending.items()
                 if self._nearest_boxes(key, 5_000_000) is not None or now >= deadline]
        for key in ready:
            _, msg, depth = self._pending.pop(key)
            self._process_depth(msg, depth)
        cutoff = now - 2.0
        self._boxes = {key: value for key, value in self._boxes.items() if value[0] >= cutoff}

    def _nearest_depth(self, target_ns: int, tolerance_ns: int = 150_000_000):
        if not self._depth_cache:
            return None
        key = min(self._depth_cache, key=lambda candidate: abs(candidate - target_ns))
        return self._depth_cache[key] if abs(key - target_ns) <= tolerance_ns else None

    def _on_detections(self, msg: Detection2DArray) -> None:
        self._last_detection_wall = time.monotonic()
        info = self._camera_info
        if info is None:
            return
        boxes = []
        for detection in msg.detections:
            if not detection.results:
                continue
            hypothesis = detection.results[0].hypothesis
            try:
                class_id = int(hypothesis.class_id)
                score = float(hypothesis.score)
            except (TypeError, ValueError, OverflowError):
                continue
            if class_id != int(self.p['ball_class_id']) or score < float(self.p['ball_score_threshold']):
                continue
            box = detection.bbox
            boxes.append(network_to_image(
                box.center.position.x, box.center.position.y, box.size_x, box.size_y,
                int(info.width), int(info.height)))
        key = stamp_ns(msg.header.stamp)
        self._boxes[key] = (time.monotonic(), boxes)
        frame = msg.header.frame_id or info.header.frame_id
        nearest = self._nearest_depth(key)
        if boxes and frame:
            try:
                transform = self._transform(str(self.p['odom_frame']), frame, msg.header.stamp)
            except (TransformException, ValueError):
                transform = None
            if transform is not None:
                depth_mm = None
                depth_cal = None
                if nearest is not None:
                    d_arr, d_frame, d_stamp = nearest
                    d_info = self._resolve_depth_info(d_frame, d_arr.shape[:2])
                    if d_info is not None:
                        depth_cal = self._depth_color_cal(info, d_info, frame, d_frame, d_stamp)
                        if depth_cal is not None:
                            depth_mm = d_arr
                self.masker.observe(
                    key * 1e-9, boxes, int(info.width), int(info.height),
                    np.asarray(info.k).reshape(3, 3), transform,
                    depth_mm=depth_mm, depth_cal=depth_cal)
        matched = [p_key for p_key in list(self._pending) if abs(p_key - key) <= 5_000_000]
        for p_key in matched:
            _, depth_msg, depth = self._pending.pop(p_key)
            self._process_depth(depth_msg, depth)

    def _on_ball_point(self, msg: PointStamped) -> None:
        source = msg.header.frame_id.strip()
        if not source:
            return
        try:
            transform = self._transform(str(self.p['odom_frame']), source, msg.header.stamp)
        except (TransformException, ValueError):
            return
        point = transform @ np.array([msg.point.x, msg.point.y, msg.point.z, 1.0])
        self.masker.observe_point(stamp_ns(msg.header.stamp) * 1e-9, point[:3])

    def _process_depth(self, msg: Image, depth: np.ndarray) -> None:
        depth_frame = msg.header.frame_id
        d_info = self._resolve_depth_info(depth_frame, depth.shape[:2])
        frame = depth_frame or (d_info.header.frame_id if d_info is not None else '')
        if d_info is None or not frame or depth.shape != (int(d_info.height), int(d_info.width)):
            return
        try:
            odom_from_cam = self._transform(str(self.p['odom_frame']), frame, msg.header.stamp)
            odom_from_base = self._transform(
                str(self.p['odom_frame']), str(self.p['base_frame']), msg.header.stamp)
            cam_from_odom = np.linalg.inv(odom_from_cam)
        except (TransformException, ValueError, np.linalg.LinAlgError):
            return
        key = stamp_ns(msg.header.stamp)
        boxes = self._nearest_boxes(key) or []
        k_depth = np.asarray(d_info.k, dtype=float).reshape(3, 3)
        depth_cal = None
        if boxes and self._camera_info is not None:
            color_frame = self._camera_info.header.frame_id or frame
            depth_cal = self._depth_color_cal(self._camera_info, d_info, color_frame, frame, msg.header.stamp)
            if depth_cal is None and frame != color_frame:
                boxes = []  # Cannot map color boxes without depth->color extrinsics.
        masked = (self.masker.mask_depth(key * 1e-9, depth, k_depth, cam_from_odom, boxes, depth_cal=depth_cal)
                  if bool(self.p['ball_mask']) else depth)
        robot_xy = tuple(odom_from_base[:2, 3])
        points = self.grid.extract_points_cam(masked, k_depth, odom_from_cam, robot_xy)
        now = time.monotonic()
        if (bool(self.p['publish_cloud'])
                and now - self._last_cloud_wall >= 1.0 / float(self.p['cloud_rate_hz'])):
            self.cloud_pub.publish(_pack_pointcloud2(points, msg.header.stamp, frame))
            self._last_cloud_wall = now
        if bool(self.p['publish_local_costmap']):
            stamp_s = key * 1e-9
            self.grid.update(stamp_s, masked, k_depth, odom_from_cam, robot_xy)
            grid, origin = self.grid.to_grid(stamp_s, robot_xy)
            costmap = OccupancyGrid()
            costmap.header.stamp = msg.header.stamp
            costmap.header.frame_id = str(self.p['odom_frame'])
            costmap.info.resolution = float(self.p['costmap_resolution'])
            costmap.info.width = int(grid.shape[1])
            costmap.info.height = int(grid.shape[0])
            costmap.info.origin.position.x, costmap.info.origin.position.y = origin
            costmap.info.origin.orientation.w = 1.0
            costmap.data = grid.reshape(-1).tolist()
            self.costmap_pub.publish(costmap)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = DepthObstacleNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
