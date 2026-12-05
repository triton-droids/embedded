#!/usr/bin/env python3
"""Lightweight ROS 2 helper nodes for Stage 1 obstacle benchmark inside the Jetson container.

Entrypoints (selected via CLI subcommand):
  gt-tf-relay       Forward /bench/gt/tf -> /tf for GT-pose ablation runs.
  cuvslam-bridge    Convert /visual_slam/tracking/odometry + /imu/data_raw -> TF odom->base_footprint.
  depth-preprocess  Optional YOLO ball-bbox depth masking + fast stride-downsampled PointCloud2 for STVL.
  yolo-robot-grid   Route A / C0 baseline: YOLO class 2 (robot) ground+depth projection + tracking -> OccupancyGrid.
  grid-recorder     Subscribe to costmap, GT scene, YOLO detections, cuVSLAM odom + timing jitter -> JSONL log.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, Imu, PointCloud2, PointField
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage
from tf2_ros import Buffer, TransformBroadcaster, TransformException, TransformListener
from vision_msgs.msg import Detection2DArray


NETWORK_SIZE = 640
CLASS_BALL = '0'
CLASS_ROBOT = '2'


def _quat_to_mat(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1e-12:
        return np.eye(3)
    x, y, z, w = qx / n, qy / n, qz / n, qw / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=float)


def _mat_to_quat_xyzw(R: np.ndarray) -> tuple[float, float, float, float]:
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    q = np.array([x, y, z, w], dtype=float)
    q /= np.linalg.norm(q)
    if q[3] < 0.0:
        q = -q
    return float(q[0]), float(q[1]), float(q[2]), float(q[3])


def _tf_to_mat(tf_msg: TransformStamped) -> np.ndarray:
    T = np.eye(4, dtype=float)
    t = tf_msg.transform.translation
    r = tf_msg.transform.rotation
    T[:3, :3] = _quat_to_mat(r.x, r.y, r.z, r.w)
    T[:3, 3] = [t.x, t.y, t.z]
    return T


def _pose_to_mat(pose) -> np.ndarray:
    T = np.eye(4, dtype=float)
    p, r = pose.position, pose.orientation
    T[:3, :3] = _quat_to_mat(r.x, r.y, r.z, r.w)
    T[:3, 3] = [p.x, p.y, p.z]
    return T


def _stamp_s(stamp) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


def _network_to_image(cx: float, cy: float, bw: float, bh: float, width: int, height: int) -> tuple[float, float, float, float]:
    scale = min(NETWORK_SIZE / width, NETWORK_SIZE / height)
    pad_x = (NETWORK_SIZE - width * scale) / 2.0
    pad_y = (NETWORK_SIZE - height * scale) / 2.0
    return (cx - pad_x) / scale, (cy - pad_y) / scale, bw / scale, bh / scale


class GtTfRelayNode(Node):
    """Relay /bench/gt/tf -> /tf for GT-pose ablation runs."""

    def __init__(self) -> None:
        super().__init__('gt_tf_relay')
        self._pub = self.create_publisher(TFMessage, '/tf', 50)
        self.create_subscription(TFMessage, '/bench/gt/tf', self._on_tf, 50)

    def _on_tf(self, msg: TFMessage) -> None:
        self._pub.publish(msg)


class CuvslamOdomBridgeNode(Node):
    """Fuse cuVSLAM rig odometry + body IMU attitude into TF odom -> base_footprint."""

    def __init__(self) -> None:
        super().__init__('cuvslam_odom_bridge')
        self.declare_parameter('vo_topic', '/visual_slam/tracking/odometry')
        self.declare_parameter('imu_topic', '/imu/data_raw')
        self.declare_parameter('max_speed_m_s', 2.5)
        self._max_speed = float(self.get_parameter('max_speed_m_s').value)

        self._tf_buf = Buffer(cache_time=Duration(seconds=10.0))
        self._tf_listener = TransformListener(self._tf_buf, self)
        self._tf_pub = TransformBroadcaster(self)

        self._imu_q0_inv: np.ndarray | None = None
        self._last_imu_R: np.ndarray | None = None
        self._prev_vo: tuple[float, np.ndarray, np.ndarray] | None = None  # (t, T_vo_rig, T_fp_rig)
        self._pos = np.zeros(2, dtype=float)
        self._yaw = 0.0
        self._initialized = False

        self.create_subscription(Imu, self.get_parameter('imu_topic').value, self._on_imu, qos_profile_sensor_data)
        self.create_subscription(Odometry, self.get_parameter('vo_topic').value, self._on_vo, qos_profile_sensor_data)

    def _on_imu(self, msg: Imu) -> None:
        q = msg.orientation
        R_world_body = _quat_to_mat(q.x, q.y, q.z, q.w)
        # Body forward is +Y in MuJoCo body frame; ROS base_link forward is +X (body +Y).
        yaw_body = math.atan2(R_world_body[1, 1], R_world_body[0, 1])
        if self._imu_q0_inv is None:
            c, s = math.cos(-yaw_body), math.sin(-yaw_body)
            self._imu_q0_inv = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            self._yaw = 0.0
        else:
            R_rel = self._imu_q0_inv @ R_world_body
            self._yaw = math.atan2(R_rel[1, 1], R_rel[0, 1])
        self._last_imu_R = R_world_body
        # Publish continuous odom -> base_footprint at IMU rate so TF lookups never starve.
        self._broadcast(msg.header.stamp)

    def _on_vo(self, msg: Odometry) -> None:
        t = _stamp_s(msg.header.stamp)
        T_vo_rig = _pose_to_mat(msg.pose.pose)
        try:
            tf_fp_rig = self._tf_buf.lookup_transform(
                'base_footprint', 'stereo_rig', Time.from_msg(msg.header.stamp), Duration(seconds=0.05)
            )
        except TransformException:
            try:
                tf_fp_rig = self._tf_buf.lookup_transform('base_footprint', 'stereo_rig', Time())
            except TransformException:
                return
        T_fp_rig = _tf_to_mat(tf_fp_rig)

        if self._prev_vo is not None:
            t_prev, T_vo_prev, T_fp_prev = self._prev_vo
            dt = t - t_prev
            if 0.005 < dt < 0.5:
                # Displacement of base_footprint in prev footprint frame:
                # T_fp_prev_to_curr = T_fp_prev @ inv(T_vo_prev) @ T_vo_rig @ inv(T_fp_rig)
                T_delta = T_fp_prev @ np.linalg.inv(T_vo_prev) @ T_vo_rig @ np.linalg.inv(T_fp_rig)
                dx_local, dy_local = float(T_delta[0, 3]), float(T_delta[1, 3])
                step_dist = math.hypot(dx_local, dy_local)
                if step_dist / dt <= self._max_speed:
                    c, s = math.cos(self._yaw), math.sin(self._yaw)
                    self._pos[0] += c * dx_local - s * dy_local
                    self._pos[1] += s * dx_local + c * dy_local
        self._prev_vo = (t, T_vo_rig, T_fp_rig)
        self._initialized = True
        self._broadcast(msg.header.stamp)

    def _broadcast(self, stamp) -> None:
        tf = TransformStamped()
        tf.header.stamp = stamp
        tf.header.frame_id = 'odom'
        tf.child_frame_id = 'base_footprint'
        tf.transform.translation.x = float(self._pos[0])
        tf.transform.translation.y = float(self._pos[1])
        tf.transform.translation.z = 0.0
        tf.transform.rotation.z = math.sin(self._yaw * 0.5)
        tf.transform.rotation.w = math.cos(self._yaw * 0.5)
        self._tf_pub.sendTransform(tf)


class DepthPreprocessNode(Node):
    """Mask optional YOLO ball boxes out of depth and emit downsampled PointCloud2 for STVL."""

    def __init__(self) -> None:
        super().__init__('depth_preprocess')
        self.declare_parameter('ball_mask', True)
        self.declare_parameter('ball_margin_px', 28)
        self.declare_parameter('stride', 4)
        self.declare_parameter('min_range_m', 0.35)
        self.declare_parameter('max_range_m', 3.0)
        self.declare_parameter('cloud_rate_hz', 10.0)
        self.declare_parameter('publish_cloud', True)
        self.declare_parameter('publish_filtered_depth', True)
        self.declare_parameter('ball_score_thresh', 0.25)

        self._ball_mask = bool(self.get_parameter('ball_mask').value)
        self._margin = int(self.get_parameter('ball_margin_px').value)
        self._stride = max(1, int(self.get_parameter('stride').value))
        self._min_z = float(self.get_parameter('min_range_m').value)
        self._max_z = float(self.get_parameter('max_range_m').value)
        self._min_cloud_dt = 1.0 / max(1.0, float(self.get_parameter('cloud_rate_hz').value))
        self._pub_cloud = bool(self.get_parameter('publish_cloud').value)
        self._pub_depth = bool(self.get_parameter('publish_filtered_depth').value)
        self._ball_thresh = float(self.get_parameter('ball_score_thresh').value)

        self._info: CameraInfo | None = None
        self._ball_boxes: deque[tuple[float, list[tuple[float, float, float, float]]]] = deque(maxlen=30)
        self._depths: deque[tuple[float, np.ndarray]] = deque(maxlen=15)
        self._last_cloud_t = -1e9
        self._uv_cache: tuple[int, int, int, np.ndarray, np.ndarray] | None = None

        # 3D odom-frame ball tracker for TF-reprojected depth masking across pan & dropouts
        self._tf_buf = Buffer(cache_time=Duration(seconds=10.0))
        self._tf_listener = TransformListener(self._tf_buf, self)
        self._ball_pos_odom: np.ndarray | None = None
        self._ball_vel_odom: np.ndarray = np.zeros(3, dtype=float)
        self._ball_last_seen_s: float = -1e9
        self._ball_radius_m = 0.10
        self._ball_pad_m = 0.12
        self._ball_hold_s = 1.00
        self._pending_depths: deque[tuple[float, float, Image]] = deque(maxlen=6)
        self._sync_wait_wall_s = 0.045  # wait up to 45 ms wall time for same-stamp YOLO (~17 ms)

        self._cloud_pub = self.create_publisher(PointCloud2, '/bench/depth_points', qos_profile_sensor_data)
        self._depth_pub = self.create_publisher(Image, '/bench/depth_filtered/image_raw', 5)
        self._info_pub = self.create_publisher(CameraInfo, '/bench/depth_filtered/camera_info', 5)

        self.create_subscription(CameraInfo, '/camera/camera/color/camera_info', self._on_info, 10)
        self.create_subscription(
            Image, '/camera/camera/aligned_depth_to_color/image_raw', self._on_depth, 10
        )
        if self._ball_mask:
            self.create_subscription(Detection2DArray, '/isaac_yolo/detections', self._on_det, 10)
            self.create_timer(0.01, self._flush_pending_depths)

    def _on_info(self, msg: CameraInfo) -> None:
        self._info = msg

    def _lookup_odom_cam(self, stamp) -> np.ndarray | None:
        try:
            tf = self._tf_buf.lookup_transform(
                'odom', 'camera_color_optical_frame', Time.from_msg(stamp), Duration(seconds=0.05)
            )
            return _tf_to_mat(tf)
        except TransformException:
            try:
                tf = self._tf_buf.lookup_transform('odom', 'camera_color_optical_frame', Time())
                return _tf_to_mat(tf)
            except TransformException:
                return None

    def _nearest_depth_arr(self, stamp_s: float) -> np.ndarray | None:
        best, best_dt = None, 0.15
        for ts, arr in self._depths:
            dt = abs(stamp_s - ts)
            if dt <= best_dt:
                best_dt, best = dt, arr
        return best

    def _on_det(self, msg: Detection2DArray) -> None:
        boxes = []
        for det in msg.detections:
            if not det.results:
                continue
            hyp = det.results[0].hypothesis
            if str(hyp.class_id) == CLASS_BALL and float(hyp.score) >= self._ball_thresh:
                b = det.bbox
                boxes.append((float(b.center.position.x), float(b.center.position.y), float(b.size_x), float(b.size_y)))
        t_det = _stamp_s(msg.header.stamp)
        self._ball_boxes.append((t_det, boxes))
        if not boxes or self._info is None:
            self._flush_pending_depths()
            return
        T_oc = self._lookup_odom_cam(msg.header.stamp)
        if T_oc is None:
            return
        w, h = int(self._info.width), int(self._info.height)
        fx, fy = float(self._info.k[0]), float(self._info.k[4])
        cx, cy = float(self._info.k[2]), float(self._info.k[5])
        R_oc, p_oc = T_oc[:3, :3], T_oc[:3, 3]
        depth_mm = self._nearest_depth_arr(t_det)

        best_p, best_d = None, 1e9
        for bx, by, bw, bh in boxes:
            u, v, iw, ih = _network_to_image(bx, by, bw, bh, w, h)
            ray_c = np.array([(u - cx) / fx, (v - cy) / fy, 1.0], dtype=float)
            p_depth = None
            if depth_mm is not None and depth_mm.shape == (h, w):
                x0 = max(0, int(math.floor(u - 0.25 * iw)))
                x1 = min(w, int(math.ceil(u + 0.25 * iw)) + 1)
                y0 = max(0, int(math.floor(v - 0.25 * ih)))
                y1 = min(h, int(math.ceil(v + 0.25 * ih)) + 1)
                patch = depth_mm[y0:y1, x0:x1]
                valid = patch[(patch >= 250) & (patch <= 6000)]
                if valid.size >= 3:
                    z_m = float(np.median(valid)) * 1e-3
                    p_c = ray_c * z_m
                    p_c = p_c * (1.0 + self._ball_radius_m / max(1e-6, float(np.linalg.norm(p_c))))
                    p_depth = p_oc + R_oc @ p_c
            p_ground = None
            ray_o = R_oc @ ray_c
            if ray_o[2] < -1e-4 and p_oc[2] > self._ball_radius_m + 0.05:
                s_hit = (p_oc[2] - self._ball_radius_m) / (-ray_o[2])
                if 0.2 <= s_hit * float(np.linalg.norm(ray_c)) <= 6.0:
                    p_ground = p_oc + s_hit * ray_o
            if p_depth is not None and p_ground is not None:
                cand = 0.6 * p_depth + 0.4 * p_ground if float(np.linalg.norm(p_depth[:2] - p_ground[:2])) <= 0.45 else p_ground
            elif p_ground is not None:
                cand = p_ground
            elif p_depth is not None:
                cand = p_depth
            else:
                continue
            cand[2] = self._ball_radius_m
            dist = float(np.linalg.norm(cand[:2] - p_oc[:2]))
            if dist < best_d:
                best_d, best_p = dist, cand

        if best_p is not None:
            dt = t_det - self._ball_last_seen_s
            if self._ball_pos_odom is not None and 0.005 < dt <= 0.6:
                raw_v = (best_p - self._ball_pos_odom) / dt
                spd = float(np.linalg.norm(raw_v[:2]))
                if spd > 3.0:
                    raw_v[:2] *= 3.0 / spd
                raw_v[2] = 0.0
                self._ball_vel_odom = 0.6 * self._ball_vel_odom + 0.4 * raw_v
                self._ball_pos_odom = 0.35 * self._ball_pos_odom + 0.65 * best_p
            else:
                self._ball_pos_odom = best_p.copy()
                self._ball_vel_odom = np.zeros(3, dtype=float)
            self._ball_last_seen_s = t_det
        # Flush any buffered depth frames whose YOLO stamp just arrived!
        self._flush_pending_depths()

    def _has_det_for_stamp(self, stamp_s: float) -> bool:
        for t, _ in self._ball_boxes:
            if abs(stamp_s - t) < 0.005:
                return True
        return False

    def _flush_pending_depths(self) -> None:
        now_wall = time.monotonic()
        while self._pending_depths:
            stamp_s, rx_wall, msg = self._pending_depths[0]
            if self._has_det_for_stamp(stamp_s) or (now_wall - rx_wall) >= self._sync_wait_wall_s:
                self._pending_depths.popleft()
                self._process_depth(msg)
            else:
                break

    def _latest_ball_boxes(self, stamp_s: float) -> list[tuple[float, float, float, float]]:
        best = None
        best_dt = 0.08
        for t, boxes in self._ball_boxes:
            dt = abs(stamp_s - t)
            if dt <= best_dt:
                best_dt = dt
                best = boxes
        return best or []

    def _on_depth(self, msg: Image) -> None:
        if self._info is None or msg.encoding != '16UC1':
            return
        h, w = int(msg.height), int(msg.width)
        depth_mm = np.frombuffer(msg.data, dtype=np.uint16).reshape(h, w)
        stamp_s = _stamp_s(msg.header.stamp)
        self._depths.append((stamp_s, depth_mm.copy()))
        if self._ball_mask and not self._has_det_for_stamp(stamp_s):
            self._pending_depths.append((stamp_s, time.monotonic(), msg))
            return
        self._process_depth(msg)

    def _process_depth(self, msg: Image) -> None:
        if self._info is None:
            return
        h, w = int(msg.height), int(msg.width)
        depth_mm = np.frombuffer(msg.data, dtype=np.uint16).reshape(h, w)
        stamp_s = _stamp_s(msg.header.stamp)

        if self._ball_mask:
            copied = False
            boxes = self._latest_ball_boxes(stamp_s)
            if boxes:
                depth_mm = depth_mm.copy()
                copied = True
                for cx, cy, bw, bh in boxes:
                    u, v, iw, ih = _network_to_image(cx, cy, bw, bh, w, h)
                    x0 = max(0, int(math.floor(u - iw * 0.5)) - self._margin)
                    x1 = min(w, int(math.ceil(u + iw * 0.5)) + self._margin)
                    y0 = max(0, int(math.floor(v - ih * 0.5)) - self._margin)
                    y1 = min(h, int(math.ceil(v + ih * 0.5)) + self._margin)
                    depth_mm[y0:y1, x0:x1] = 0

            # TF-reprojected 3D odom ball mask (compensates head pan & holds 0.5 s through dropouts)
            if self._ball_pos_odom is not None:
                dt = stamp_s - self._ball_last_seen_s
                if -0.20 <= dt <= self._ball_hold_s:
                    T_oc = self._lookup_odom_cam(msg.header.stamp)
                    if T_oc is not None:
                        T_co = np.linalg.inv(T_oc)
                        dt_pred = max(0.0, min(dt, 0.35))
                        p_odom = self._ball_pos_odom + self._ball_vel_odom * dt_pred
                        p_cam = T_co[:3, :3] @ p_odom + T_co[:3, 3]
                        z = float(p_cam[2])
                        if 0.20 < z < 6.0:
                            fx, fy = float(self._info.k[0]), float(self._info.k[4])
                            cx, cy = float(self._info.k[2]), float(self._info.k[5])
                            u = fx * float(p_cam[0]) / z + cx
                            v = fy * float(p_cam[1]) / z + cy
                            spd = float(np.linalg.norm(self._ball_vel_odom[:2]))
                            world_r = self._ball_radius_m + self._ball_pad_m + spd * max(0.0, dt)
                            r_px = max(24, int(math.ceil(max(fx, fy) * world_r / z)))
                            x0 = max(0, int(math.floor(u)) - r_px)
                            x1 = min(w, int(math.ceil(u)) + r_px + 1)
                            y0 = max(0, int(math.floor(v)) - r_px)
                            y1 = min(h, int(math.ceil(v)) + r_px + 1)
                            if x0 < x1 and y0 < y1:
                                if not copied:
                                    depth_mm = depth_mm.copy()
                                    copied = True
                                depth_mm[y0:y1, x0:x1] = 0

        if self._pub_depth:
            out_img = Image()
            out_img.header = msg.header
            out_img.height = h
            out_img.width = w
            out_img.encoding = '16UC1'
            out_img.is_bigendian = 0
            out_img.step = w * 2
            out_img.data = depth_mm.tobytes()
            self._depth_pub.publish(out_img)
            info_out = CameraInfo()
            info_out.header = msg.header
            info_out.height = self._info.height
            info_out.width = self._info.width
            info_out.distortion_model = self._info.distortion_model
            info_out.d = self._info.d
            info_out.k = self._info.k
            info_out.r = self._info.r
            info_out.p = self._info.p
            self._info_pub.publish(info_out)

        if self._pub_cloud and (stamp_s - self._last_cloud_t >= self._min_cloud_dt - 1e-4 or stamp_s < self._last_cloud_t):
            self._last_cloud_t = stamp_s
            self._publish_cloud(depth_mm, msg.header)

    def _publish_cloud(self, depth_mm: np.ndarray, header) -> None:
        h, w = depth_mm.shape
        s = self._stride
        sub = depth_mm[::s, ::s]
        z = sub.astype(np.float32) * 1e-3
        valid = (z >= self._min_z) & (z <= self._max_z)
        if not np.any(valid):
            pts = np.zeros((0, 3), dtype=np.float32)
        else:
            if self._uv_cache is None or self._uv_cache[:3] != (h, w, s):
                us = np.arange(0, w, s, dtype=np.float32)
                vs = np.arange(0, h, s, dtype=np.float32)
                uu, vv = np.meshgrid(us, vs)
                self._uv_cache = (h, w, s, uu, vv)
            _, _, _, uu, vv = self._uv_cache
            fx = float(self._info.k[0])
            fy = float(self._info.k[4])
            cx = float(self._info.k[2])
            cy = float(self._info.k[5])
            zv = z[valid]
            xv = (uu[valid] - cx) * zv / fx
            yv = (vv[valid] - cy) * zv / fy
            pts = np.stack((xv, yv, zv), axis=-1).astype(np.float32)

        pc = PointCloud2()
        pc.header = header
        pc.height = 1
        pc.width = int(pts.shape[0])
        pc.fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
        ]
        pc.is_bigendian = False
        pc.point_step = 12
        pc.row_step = 12 * pc.width
        pc.is_dense = True
        pc.data = pts.tobytes()
        self._cloud_pub.publish(pc)


@dataclass
class _RobotTrack:
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    radius: float = 0.28
    last_seen: float = 0.0


class YoloRobotGridNode(Node):
    """C0 Baseline / Route A: project YOLO robot detections to odom, track, and rasterize 6x6 m grid."""

    def __init__(self) -> None:
        super().__init__('yolo_robot_grid')
        self.declare_parameter('grid_size_m', 6.0)
        self.declare_parameter('resolution', 0.05)
        self.declare_parameter('robot_score_thresh', 0.25)
        self.declare_parameter('robot_radius_m', 0.25)
        self.declare_parameter('ttl_out_of_fov_s', 2.0)
        self.declare_parameter('ttl_in_fov_s', 0.5)
        self.declare_parameter('output_topic', '/local_costmap/costmap')

        self._size_m = float(self.get_parameter('grid_size_m').value)
        self._res = float(self.get_parameter('resolution').value)
        self._cells = int(round(self._size_m / self._res))
        self._thresh = float(self.get_parameter('robot_score_thresh').value)
        self._radius = float(self.get_parameter('robot_radius_m').value)
        self._ttl_out = float(self.get_parameter('ttl_out_of_fov_s').value)
        self._ttl_in = float(self.get_parameter('ttl_in_fov_s').value)

        self._tf_buf = Buffer(cache_time=Duration(seconds=10.0))
        self._tf_listener = TransformListener(self._tf_buf, self)
        self._info: CameraInfo | None = None
        self._depths: deque[tuple[float, np.ndarray]] = deque(maxlen=15)
        self._tracks: list[_RobotTrack] = []
        self._last_stamp = None

        qos = QoSProfile(depth=2, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self._pub = self.create_publisher(OccupancyGrid, self.get_parameter('output_topic').value, qos)
        self.create_subscription(CameraInfo, '/camera/camera/color/camera_info', self._on_info, qos_profile_sensor_data)
        self.create_subscription(
            Image, '/camera/camera/aligned_depth_to_color/image_raw', self._on_depth, qos_profile_sensor_data
        )
        self.create_subscription(Detection2DArray, '/isaac_yolo/detections', self._on_det, 10)
        self.create_timer(0.1, self._publish_grid)

    def _on_info(self, msg: CameraInfo) -> None:
        self._info = msg

    def _on_depth(self, msg: Image) -> None:
        if msg.encoding != '16UC1':
            return
        arr = np.frombuffer(msg.data, dtype=np.uint16).reshape(int(msg.height), int(msg.width)).copy()
        self._depths.append((_stamp_s(msg.header.stamp), arr))

    def _nearest_depth(self, t: float) -> np.ndarray | None:
        best = None
        best_dt = 0.2
        for ts, arr in self._depths:
            dt = abs(t - ts)
            if dt <= best_dt:
                best_dt = dt
                best = arr
        return best

    def _on_det(self, msg: Detection2DArray) -> None:
        if self._info is None:
            return
        t = _stamp_s(msg.header.stamp)
        self._last_stamp = msg.header.stamp
        try:
            tf_odom_cam = self._tf_buf.lookup_transform(
                'odom', 'camera_color_optical_frame', Time.from_msg(msg.header.stamp), Duration(seconds=0.05)
            )
        except TransformException:
            try:
                tf_odom_cam = self._tf_buf.lookup_transform('odom', 'camera_color_optical_frame', Time())
            except TransformException:
                return
        T_odom_cam = _tf_to_mat(tf_odom_cam)
        R_oc, p_oc = T_odom_cam[:3, :3], T_odom_cam[:3, 3]
        K = np.asarray(self._info.k, dtype=float).reshape(3, 3)
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        w, h = int(self._info.width), int(self._info.height)
        depth_mm = self._nearest_depth(t)

        obs_xy: list[tuple[float, float, float]] = []
        for det in msg.detections:
            if not det.results:
                continue
            hyp = det.results[0].hypothesis
            if str(hyp.class_id) != CLASS_ROBOT or float(hyp.score) < self._thresh:
                continue
            b = det.bbox
            u, v, bw, bh = _network_to_image(
                float(b.center.position.x), float(b.center.position.y), float(b.size_x), float(b.size_y), w, h
            )
            # Ground-ray projection from box bottom-center (unless clipped by bottom image edge).
            v_bot = v + 0.5 * bh
            ground_xy = None
            if v_bot < h - 3.0:
                ray_cam = np.array([(u - cx) / fx, (v_bot - cy) / fy, 1.0])
                ray_odom = R_oc @ ray_cam
                if ray_odom[2] < -1e-3 and p_oc[2] > 0.1:
                    s_hit = p_oc[2] / (-ray_odom[2])
                    p_hit = p_oc + s_hit * ray_odom
                    dist = math.hypot(p_hit[0] - p_oc[0], p_hit[1] - p_oc[1])
                    if 0.25 <= dist <= 5.5:
                        ground_xy = (float(p_hit[0]), float(p_hit[1]), dist)

            # Median valid depth in inner box region.
            depth_xy = None
            if depth_mm is not None:
                x0 = max(0, int(u - 0.25 * bw))
                x1 = min(w, int(u + 0.25 * bw) + 1)
                y0 = max(0, int(v - 0.25 * bh))
                y1 = min(h, int(v + 0.25 * bh) + 1)
                patch = depth_mm[y0:y1, x0:x1]
                valid = patch[(patch >= 300) & (patch <= 5500)]
                if valid.size >= 5:
                    z_m = float(np.median(valid)) * 1e-3
                    ray_c = np.array([(u - cx) / fx, (v - cy) / fy, 1.0]) * z_m
                    p_d = p_oc + R_oc @ ray_c
                    dist_d = math.hypot(p_d[0] - p_oc[0], p_d[1] - p_oc[1])
                    depth_xy = (float(p_d[0]), float(p_d[1]), dist_d)

            if ground_xy is not None and depth_xy is not None and abs(depth_xy[2] - ground_xy[2]) <= 0.25 * ground_xy[2]:
                px = 0.5 * (ground_xy[0] + depth_xy[0])
                py = 0.5 * (ground_xy[1] + depth_xy[1])
            elif ground_xy is not None:
                px, py = ground_xy[0], ground_xy[1]
            elif depth_xy is not None:
                px, py = depth_xy[0], depth_xy[1]
            else:
                continue
            rad = self._radius if bh >= 0.7 * bw else max(self._radius, 0.35)
            obs_xy.append((px, py, rad))

        # Associate observations with existing tracks (greedy nearest neighbor within 0.65 m).
        used = set()
        for px, py, rad in obs_xy:
            best_idx, best_d = None, 0.65
            for i, tr in enumerate(self._tracks):
                if i in used:
                    continue
                d = math.hypot(px - tr.x, py - tr.y)
                if d < best_d:
                    best_d, best_idx = d, i
            if best_idx is not None:
                tr = self._tracks[best_idx]
                dt = max(0.02, t - tr.last_seen)
                tr.vx = 0.6 * tr.vx + 0.4 * ((px - tr.x) / dt)
                tr.vy = 0.6 * tr.vy + 0.4 * ((py - tr.y) / dt)
                tr.x, tr.y = 0.35 * tr.x + 0.65 * px, 0.35 * tr.y + 0.65 * py
                tr.radius = max(0.22, 0.5 * tr.radius + 0.5 * rad)
                tr.last_seen = t
                used.add(best_idx)
            else:
                self._tracks.append(_RobotTrack(x=px, y=py, radius=rad, last_seen=t))

        # Prune stale tracks using faster expiry inside camera FOV.
        T_cam_odom = np.linalg.inv(T_odom_cam)
        kept = []
        for tr in self._tracks:
            age = t - tr.last_seen
            p_c = T_cam_odom[:3, :3] @ np.array([tr.x, tr.y, 0.4]) + T_cam_odom[:3, 3]
            in_fov = False
            if 0.4 < p_c[2] < 4.5:
                tu = fx * p_c[0] / p_c[2] + cx
                tv = fy * p_c[1] / p_c[2] + cy
                in_fov = (20.0 <= tu <= w - 20.0) and (20.0 <= tv <= h - 20.0)
            ttl = self._ttl_in if in_fov else self._ttl_out
            if age <= ttl:
                kept.append(tr)
        self._tracks = kept

    def _publish_grid(self) -> None:
        try:
            tf_base = self._tf_buf.lookup_transform('odom', 'base_footprint', Time())
        except TransformException:
            return
        bx = float(tf_base.transform.translation.x)
        by = float(tf_base.transform.translation.y)
        ox = bx - 0.5 * self._size_m
        oy = by - 0.5 * self._size_m

        grid = np.zeros((self._cells, self._cells), dtype=np.int8)
        for tr in self._tracks:
            cx_i = int(math.floor((tr.x - ox) / self._res))
            cy_i = int(math.floor((tr.y - oy) / self._res))
            r_cells = int(math.ceil(tr.radius / self._res))
            for dy in range(-r_cells, r_cells + 1):
                gy = cy_i + dy
                if not (0 <= gy < self._cells):
                    continue
                for dx in range(-r_cells, r_cells + 1):
                    gx = cx_i + dx
                    if 0 <= gx < self._cells and (dx * dx + dy * dy) * (self._res * self._res) <= tr.radius * tr.radius:
                        grid[gy, gx] = 100

        msg = OccupancyGrid()
        msg.header.stamp = self._last_stamp if self._last_stamp is not None else self.get_clock().now().to_msg()
        msg.header.frame_id = 'odom'
        msg.info.resolution = self._res
        msg.info.width = self._cells
        msg.info.height = self._cells
        msg.info.origin.position.x = ox
        msg.info.origin.position.y = oy
        msg.info.origin.orientation.w = 1.0
        msg.data = grid.reshape(-1).tolist()
        self._pub.publish(msg)


class GridRecorderNode(Node):
    """Record costmap metrics, YOLO latency/counts, cuVSLAM rate, and 200 Hz timer jitter to JSONL."""

    def __init__(self, out_path: Path) -> None:
        super().__init__('bench_grid_recorder')
        self.declare_parameter('costmap_topic', '/local_costmap/costmap')
        self._out_path = out_path
        self._out_path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = self._out_path.open('w', encoding='utf-8')

        self._latest_gt: dict | None = None
        self._gt_count = 0
        self._costmap_count = 0
        self._yolo_count = 0
        self._yolo_ball_count = 0
        self._yolo_robot_count = 0
        self._yolo_latencies_ms: list[float] = []
        self._vo_count = 0
        self._last_probe_ns: int | None = None
        self._jitter_ms: list[float] = []
        self._probe_period_ms = 5.0  # 200 Hz wall-time scheduling probe

        self._tf_buf = Buffer(cache_time=Duration(seconds=10.0))
        self._tf_listener = TransformListener(self._tf_buf, self)

        qos_cm = QoSProfile(depth=2, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(OccupancyGrid, self.get_parameter('costmap_topic').value, self._on_costmap, qos_cm)
        self.create_subscription(String, '/bench/gt/scene', self._on_gt, 20)
        self.create_subscription(Detection2DArray, '/isaac_yolo/detections', self._on_yolo, 20)
        self.create_subscription(Odometry, '/visual_slam/tracking/odometry', self._on_vo, qos_profile_sensor_data)
        self._last_cm_stamp = -1.0

        # Wall-clock jitter probe thread (200 Hz steady time, independent of /clock)
        import threading
        self._probe_stop = threading.Event()
        self._probe_thread = threading.Thread(target=self._probe_loop, daemon=True)
        self._probe_thread.start()

    def _probe_loop(self) -> None:
        period_s = self._probe_period_ms * 1e-3
        nxt = time.monotonic() + period_s
        while not self._probe_stop.is_set():
            now = time.monotonic()
            sleep_s = nxt - now
            if sleep_s > 0.0:
                time.sleep(sleep_s)
            actual = time.monotonic()
            self._jitter_ms.append(abs((actual - nxt) * 1e3))
            nxt += period_s
            if actual - nxt > 0.05:
                nxt = actual + period_s

    def _on_gt(self, msg: String) -> None:
        self._gt_count += 1
        try:
            self._latest_gt = json.loads(msg.data)
        except json.JSONDecodeError:
            return

    def _on_yolo(self, msg: Detection2DArray) -> None:
        self._yolo_count += 1
        for det in msg.detections:
            if not det.results:
                continue
            cid = str(det.results[0].hypothesis.class_id)
            if cid == CLASS_BALL:
                self._yolo_ball_count += 1
            elif cid == CLASS_ROBOT:
                self._yolo_robot_count += 1
        # Measure sim-clock delay from image stamp to detection receipt.
        now_s = self.get_clock().now().nanoseconds * 1e-9
        img_s = _stamp_s(msg.header.stamp)
        if 0.0 <= now_s - img_s < 5.0:
            self._yolo_latencies_ms.append((now_s - img_s) * 1e3)

    def _on_vo(self, _msg: Odometry) -> None:
        self._vo_count += 1

    def _on_costmap(self, msg: OccupancyGrid) -> None:
        t = _stamp_s(msg.header.stamp)
        if abs(t - self._last_cm_stamp) < 1e-6:
            return
        self._last_cm_stamp = t
        self._costmap_count += 1
        if self._latest_gt is None:
            return

        w, h = int(msg.info.width), int(msg.info.height)
        res = float(msg.info.resolution)
        ox, oy = float(msg.info.origin.position.x), float(msg.info.origin.position.y)
        arr = np.asarray(msg.data, dtype=np.int16).reshape(h, w)
        # Nav2 OccupancyGrid uses 0..100 (99=inscribed, 100=lethal; -1=unknown).
        occ_ys, occ_xs = np.nonzero(arr >= 90)
        occ_pts = np.stack((ox + (occ_xs + 0.5) * res, oy + (occ_ys + 0.5) * res), axis=-1) if occ_xs.size else np.zeros((0, 2))

        gt = self._latest_gt
        # Score each GT obstacle
        obs_scores = []
        for ob in gt.get('obstacles', []):
            gx, gy = ob['odom_xy']
            lx, ly, _ = ob['obb_lwh']
            yaw = ob['odom_yaw']
            rad = 0.5 * math.hypot(lx, ly) + 0.10
            if occ_pts.shape[0] > 0:
                dx = occ_pts[:, 0] - gx
                dy = occ_pts[:, 1] - gy
                c, s = math.cos(-yaw), math.sin(-yaw)
                lx_p = c * dx - s * dy
                ly_p = s * dx + c * dy
                inside = (np.abs(lx_p) <= 0.5 * lx + 0.10) & (np.abs(ly_p) <= 0.5 * ly + 0.10)
                hits = int(np.count_nonzero(inside))
            else:
                hits = 0
            obs_scores.append({
                'id': ob['id'],
                'state': ob['state'],
                'visible': ob['visible'],
                'odom_xy': ob['odom_xy'],
                'hits': hits,
                'dist_m': round(math.hypot(gx - gt['base_odom'][0], gy - gt['base_odom'][1]), 3),
            })

        # Ball false-positive check (ball footprint inflated by 0.10 m, excluding pixels overlapping any obstacle)
        ball = gt.get('ball', {})
        ball_hits = 0
        if ball and occ_pts.shape[0] > 0:
            bx, by = ball['odom_xyz'][0], ball['odom_xyz'][1]
            r_ball = float(ball.get('radius', 0.10)) + 0.10
            d_ball = np.hypot(occ_pts[:, 0] - bx, occ_pts[:, 1] - by)
            in_ball = d_ball <= r_ball
            # Exclude cells that are legitimately inside a nearby GT obstacle footprint.
            for ob in gt.get('obstacles', []):
                gx, gy = ob['odom_xy']
                lx, ly, _ = ob['obb_lwh']
                yaw = ob['odom_yaw']
                c, s = math.cos(-yaw), math.sin(-yaw)
                dx = occ_pts[:, 0] - gx
                dy = occ_pts[:, 1] - gy
                in_ob = (np.abs(c * dx - s * dy) <= 0.5 * lx + 0.08) & (np.abs(s * dx + c * dy) <= 0.5 * ly + 0.08)
                in_ball &= ~in_ob
            ball_hits = int(np.count_nonzero(in_ball))

        # Ground false-positive count (occupied cells > 0.25 m from any obstacle, ball, and field goalposts/boards)
        fp_cells = 0
        if occ_pts.shape[0] > 0:
            near_any = np.zeros(occ_pts.shape[0], dtype=bool)
            for ob in gt.get('obstacles', []):
                gx, gy = ob['odom_xy']
                rad = 0.5 * math.hypot(ob['obb_lwh'][0], ob['obb_lwh'][1]) + 0.25
                near_any |= (np.hypot(occ_pts[:, 0] - gx, occ_pts[:, 1] - gy) <= rad)
            if ball:
                bx, by = ball['odom_xyz'][0], ball['odom_xyz'][1]
                near_any |= (np.hypot(occ_pts[:, 0] - bx, occ_pts[:, 1] - by) <= 0.25)
            # Exclude field border boards & goalposts (field x in [-4.5, 4.5], y in [-3, 3]; in odom: x = field_x + 2, y = field_y).
            # In odom frame (origin at world (0,0) facing +Y): odom_x in [-2.0, 6.0], odom_y in [-2.8, 2.8] is clear pitch interior.
            inside_pitch = (occ_pts[:, 0] > -1.5) & (occ_pts[:, 0] < 6.0) & (np.abs(occ_pts[:, 1]) < 2.7)
            fp_cells = int(np.count_nonzero(inside_pitch & (~near_any)))

        # Ghost zone check for B1 (where opp_moving_0 pauses around world (0.15, 1.35) -> odom (1.35, -0.15))
        ghost_hits = 0
        if gt.get('scenario') == 'B1' and occ_pts.shape[0] > 0:
            # In odom frame (+x along world +Y, +y along world -X): world (0.15, 1.35) -> odom (1.35, -0.15)
            d_ghost = np.hypot(occ_pts[:, 0] - 1.35, occ_pts[:, 1] - (-0.15))
            ghost_hits = int(np.count_nonzero(d_ghost <= 0.35))

        rec = {
            'stamp_s': round(t, 4),
            'gt_stamp_s': gt.get('stamp_s'),
            'total_occ': int(occ_xs.size),
            'total_cells': int(w * h),
            'fp_cells': fp_cells,
            'ball_visible': bool(ball.get('visible', False)),
            'ball_hits': ball_hits,
            'ghost_hits': ghost_hits,
            'obstacles': obs_scores,
        }
        self._fp.write(json.dumps(rec) + '\n')
        if self._costmap_count % 10 == 0:
            self._fp.flush()
            self._write_summary_sidecar()

    def _build_summary(self) -> dict:
        return {
            'type': 'summary',
            'gt_msgs': self._gt_count,
            'costmap_msgs': self._costmap_count,
            'yolo_msgs': self._yolo_count,
            'yolo_ball_dets': self._yolo_ball_count,
            'yolo_robot_dets': self._yolo_robot_count,
            'yolo_latency_p50_ms': round(float(np.median(self._yolo_latencies_ms)), 2) if self._yolo_latencies_ms else None,
            'yolo_latency_p95_ms': round(float(np.percentile(self._yolo_latencies_ms, 95)), 2) if self._yolo_latencies_ms else None,
            'vo_msgs': self._vo_count,
            'probe_samples': len(self._jitter_ms),
            'probe_jitter_p50_ms': round(float(np.median(self._jitter_ms)), 3) if self._jitter_ms else None,
            'probe_jitter_p99_ms': round(float(np.percentile(self._jitter_ms, 99)), 3) if self._jitter_ms else None,
            'probe_jitter_max_ms': round(float(np.max(self._jitter_ms)), 3) if self._jitter_ms else None,
        }

    def _write_summary_sidecar(self) -> None:
        sidecar = self._out_path.with_suffix('.summary.json')
        sidecar.write_text(json.dumps(self._build_summary()), encoding='utf-8')

    def write_summary_and_close(self) -> None:
        self._probe_stop.set()
        summary = self._build_summary()
        self._write_summary_sidecar()
        self._fp.write(json.dumps(summary) + '\n')
        self._fp.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('role', choices=['gt-tf-relay', 'cuvslam-bridge', 'depth-preprocess', 'yolo-robot-grid', 'grid-recorder'])
    parser.add_argument('--out', type=Path, default=Path('/tmp/bench_trace.jsonl'))
    args, ros_args = parser.parse_known_args()

    rclpy.init(args=ros_args)
    if args.role == 'gt-tf-relay':
        node = GtTfRelayNode()
    elif args.role == 'cuvslam-bridge':
        node = CuvslamOdomBridgeNode()
    elif args.role == 'depth-preprocess':
        node = DepthPreprocessNode()
    elif args.role == 'yolo-robot-grid':
        node = YoloRobotGridNode()
    else:
        node = GridRecorderNode(args.out)

    import signal
    def _handle_term(_sig, _frame):
        raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM, _handle_term)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if isinstance(node, GridRecorderNode):
            node.write_summary_and_close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
