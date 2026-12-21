#!/usr/bin/env python3
"""Isaac ROS dual-pass ROI crop & global+ROI detection merger nodes.

Designed to run either as installed ``humanoid_ball_chase`` console scripts OR
directly via ``python3 /workspaces/humanoid/.../isaac_roi_node.py`` inside the
Isaac ROS 4.6 container (using only stdlib + numpy + rclpy + ROS messages).

Two lightweight roles:
  * ``isaac_roi_merger``: synchronizes ``/isaac_yolo/global/detections`` and
    ``/isaac_yolo/roi/detections``, maps both into full-image coordinates using
    the active ROI window (from ``roi_camera_info`` or static ``CropNode``
    parameters), deduplicates with class-aware IoU NMS, and publishes merged
    ``vision_msgs/Detection2DArray`` on ``/isaac_yolo/detections`` in the exact
    640x640 letterbox convention expected by downstream consumers.
  * ``isaac_roi_crop``: dynamic 3D-prior / horizon ROI cropper for
    ``roi_mode:=dynamic`` (uses ``/vision/ball_roi_hint`` with horizon fallback
    and stamps the exact crop ``RegionOfInterest`` into ``roi/camera_info``).
"""
from __future__ import annotations

import collections
import math
import os
import sys
import time
from typing import Optional

import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

# Support direct execution inside the Isaac container without colcon install.
if __package__ in (None, ''):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from humanoid_ball_chase.roi_zoom import (
        NETWORK_SIZE,
        DetectionBox,
        RoiWindow,
        compute_roi_window,
        image_to_network,
        merge_detections_nms,
        network_to_image,
        roi_network_box_to_image,
    )
else:
    from .roi_zoom import (
        NETWORK_SIZE,
        DetectionBox,
        RoiWindow,
        compute_roi_window,
        image_to_network,
        merge_detections_nms,
        network_to_image,
        roi_network_box_to_image,
    )


def _stamp_ns(stamp) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def _extract_boxes(msg: Detection2DArray) -> list[tuple[str, float, float, float, float, float]]:
    out = []
    for det in msg.detections:
        if not det.results:
            continue
        hyp = det.results[0].hypothesis
        score = float(hyp.score)
        if not math.isfinite(score):
            continue
        b = det.bbox
        out.append((
            str(hyp.class_id),
            score,
            float(b.center.position.x),
            float(b.center.position.y),
            float(b.size_x),
            float(b.size_y),
        ))
    return out


class IsaacRoiMergerNode(Node):
    """Merge global and ROI Isaac YOLO detections onto ``/isaac_yolo/detections``."""

    def __init__(self) -> None:
        super().__init__('isaac_roi_merger')
        self.declare_parameter('global_detections_topic', '/isaac_yolo/global/detections')
        self.declare_parameter('roi_detections_topic', '/isaac_yolo/roi/detections')
        self.declare_parameter('output_detections_topic', '/isaac_yolo/detections')
        self.declare_parameter('camera_info_topic', '/camera/camera/color/camera_info')
        self.declare_parameter('roi_camera_info_topic', '/isaac_yolo/roi/camera_info')
        self.declare_parameter('image_width', 1280)
        self.declare_parameter('image_height', 720)
        self.declare_parameter('roi_x', 320)
        self.declare_parameter('roi_y', 122)
        self.declare_parameter('roi_width', 640)
        self.declare_parameter('roi_height', 360)
        self.declare_parameter('network_size', NETWORK_SIZE)
        self.declare_parameter('nms_iou', 0.45)
        self.declare_parameter('sync_wait_s', 0.035)
        self.declare_parameter('output_coordinate_space', 'network')  # 'network' | 'image'

        self._img_w = int(self.get_parameter('image_width').value)
        self._img_h = int(self.get_parameter('image_height').value)
        self._static_roi = RoiWindow(
            x=int(self.get_parameter('roi_x').value),
            y=int(self.get_parameter('roi_y').value),
            width=int(self.get_parameter('roi_width').value),
            height=int(self.get_parameter('roi_height').value),
            source='horizon',
        )
        self._network_size = int(self.get_parameter('network_size').value)
        self._nms_iou = float(self.get_parameter('nms_iou').value)
        self._sync_wait_s = max(0.0, float(self.get_parameter('sync_wait_s').value))
        self._output_space = str(self.get_parameter('output_coordinate_space').value).strip().lower()
        if self._output_space not in ('network', 'image'):
            raise ValueError(f"output_coordinate_space must be 'network' or 'image', got {self._output_space!r}")

        self._global_buf: collections.OrderedDict[int, tuple[float, Detection2DArray]] = collections.OrderedDict()
        self._roi_buf: collections.OrderedDict[int, tuple[float, Detection2DArray]] = collections.OrderedDict()
        self._roi_by_stamp: collections.OrderedDict[int, RoiWindow] = collections.OrderedDict()
        self._latest_roi: RoiWindow = self._static_roi

        self._pub = self.create_publisher(
            Detection2DArray,
            str(self.get_parameter('output_detections_topic').value),
            10,
        )
        self.create_subscription(
            Detection2DArray,
            str(self.get_parameter('global_detections_topic').value),
            self._on_global,
            10,
        )
        self.create_subscription(
            Detection2DArray,
            str(self.get_parameter('roi_detections_topic').value),
            self._on_roi,
            10,
        )
        self.create_subscription(
            CameraInfo,
            str(self.get_parameter('camera_info_topic').value),
            self._on_color_info,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            CameraInfo,
            str(self.get_parameter('roi_camera_info_topic').value),
            self._on_roi_info,
            qos_profile_sensor_data,
        )
        self.create_timer(0.02, self._flush_pending)

    def _on_color_info(self, msg: CameraInfo) -> None:
        if msg.width > 0 and msg.height > 0:
            self._img_w = int(msg.width)
            self._img_h = int(msg.height)

    def _on_roi_info(self, msg: CameraInfo) -> None:
        if msg.roi.width > 0 and msg.roi.height > 0:
            win = RoiWindow(
                x=int(msg.roi.x_offset),
                y=int(msg.roi.y_offset),
                width=int(msg.roi.width),
                height=int(msg.roi.height),
                source='dynamic',
            )
            self._latest_roi = win
            self._roi_by_stamp[_stamp_ns(msg.header.stamp)] = win
            while len(self._roi_by_stamp) > 40:
                self._roi_by_stamp.popitem(last=False)

    def _on_global(self, msg: Detection2DArray) -> None:
        key = _stamp_ns(msg.header.stamp)
        if key in self._roi_buf:
            _, roi_msg = self._roi_buf.pop(key)
            self._publish_merged(msg, roi_msg)
            return
        self._global_buf[key] = (time.monotonic(), msg)
        while len(self._global_buf) > 30:
            self._global_buf.popitem(last=False)

    def _on_roi(self, msg: Detection2DArray) -> None:
        key = _stamp_ns(msg.header.stamp)
        if key in self._global_buf:
            _, global_msg = self._global_buf.pop(key)
            self._publish_merged(global_msg, msg)
            return
        self._roi_buf[key] = (time.monotonic(), msg)
        while len(self._roi_buf) > 30:
            self._roi_buf.popitem(last=False)

    def _flush_pending(self) -> None:
        now = time.monotonic()
        expired_global = [k for k, (t, _) in self._global_buf.items() if now - t >= self._sync_wait_s]
        for k in expired_global:
            _, g_msg = self._global_buf.pop(k)
            self._publish_merged(g_msg, None)
        cutoff = now - max(0.25, self._sync_wait_s * 4.0)
        for k in [k for k, (t, _) in self._roi_buf.items() if t < cutoff]:
            self._roi_buf.pop(k, None)

    def _publish_merged(
        self, global_msg: Detection2DArray, roi_msg: Optional[Detection2DArray]
    ) -> None:
        key = _stamp_ns(global_msg.header.stamp)
        w, h = self._img_w, self._img_h
        roi = self._roi_by_stamp.get(key, self._latest_roi)

        g_boxes = [
            DetectionBox(
                cid,
                score,
                *network_to_image(cx, cy, bw, bh, w, h, network=self._network_size),
            )
            for cid, score, cx, cy, bw, bh in _extract_boxes(global_msg)
        ]
        r_boxes: list[DetectionBox] = []
        if roi_msg is not None:
            for cid, score, cx, cy, bw, bh in _extract_boxes(roi_msg):
                u, v, bw_i, bh_i = roi_network_box_to_image(
                    cx, cy, bw, bh, roi, w, h, network=self._network_size
                )
                r_boxes.append(DetectionBox(class_id=cid, score=score, u=u, v=v, bw=bw_i, bh=bh_i))

        merged = merge_detections_nms(g_boxes, r_boxes, iou_threshold=self._nms_iou)

        out = Detection2DArray()
        out.header = global_msg.header
        for det_box in merged:
            item = Detection2D()
            item.header = global_msg.header
            if self._output_space == 'network':
                cx, cy, bw, bh = image_to_network(
                    det_box.u, det_box.v, det_box.bw, det_box.bh, w, h, network=self._network_size
                )
            else:
                cx, cy, bw, bh = det_box.u, det_box.v, det_box.bw, det_box.bh
            item.bbox.center.position.x = float(cx)
            item.bbox.center.position.y = float(cy)
            item.bbox.size_x = float(bw)
            item.bbox.size_y = float(bh)
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = det_box.class_id
            hyp.hypothesis.score = float(det_box.score)
            item.results.append(hyp)
            out.detections.append(item)
        self._pub.publish(out)


class IsaacRoiCropNode(Node):
    """Dynamic 3D-prior / horizon ROI cropper feeding the Isaac ROI YOLO branch."""

    def __init__(self) -> None:
        super().__init__('isaac_roi_crop')
        self.declare_parameter('image_topic', '/camera/camera/color/image_raw')
        self.declare_parameter('camera_info_topic', '/camera/camera/color/camera_info')
        self.declare_parameter('roi_hint_topic', '/vision/ball_roi_hint')
        self.declare_parameter('output_image_topic', '/isaac_yolo/roi/image_raw')
        self.declare_parameter('output_camera_info_topic', '/isaac_yolo/roi/camera_info')
        self.declare_parameter('crop_width', 640)
        self.declare_parameter('crop_height', 360)
        self.declare_parameter('horizon_u_ratio', 0.50)
        self.declare_parameter('horizon_v_ratio', 0.42)
        self.declare_parameter('roi_hint_timeout_s', 1.5)

        self._crop_w = int(self.get_parameter('crop_width').value)
        self._crop_h = int(self.get_parameter('crop_height').value)
        self._horizon_u = float(self.get_parameter('horizon_u_ratio').value)
        self._horizon_v = float(self.get_parameter('horizon_v_ratio').value)
        self._hint_timeout = float(self.get_parameter('roi_hint_timeout_s').value)

        self._hint_uv: Optional[tuple[float, float]] = None
        self._hint_mono = -math.inf
        self._camera_info: Optional[CameraInfo] = None

        # Isaac ROS DnnImageEncoderNode subscribes with RELIABLE QoS; publish RELIABLE
        # so dynamic ROI crops are accepted without QoS incompatibility drops.
        self._img_pub = self.create_publisher(
            Image, str(self.get_parameter('output_image_topic').value), 5
        )
        self._info_pub = self.create_publisher(
            CameraInfo, str(self.get_parameter('output_camera_info_topic').value), 5
        )
        self.create_subscription(
            PointStamped, str(self.get_parameter('roi_hint_topic').value),
            self._on_hint, qos_profile_sensor_data,
        )
        self.create_subscription(
            CameraInfo, str(self.get_parameter('camera_info_topic').value),
            self._on_info, qos_profile_sensor_data,
        )
        self.create_subscription(
            Image, str(self.get_parameter('image_topic').value),
            self._on_image, qos_profile_sensor_data,
        )

    def _on_hint(self, msg: PointStamped) -> None:
        self._hint_uv = (float(msg.point.x), float(msg.point.y))
        self._hint_mono = time.monotonic()

    def _on_info(self, msg: CameraInfo) -> None:
        self._camera_info = msg

    def _on_image(self, msg: Image) -> None:
        w, h = int(msg.width), int(msg.height)
        if w <= 0 or h <= 0 or msg.step <= 0:
            return
        bpp = msg.step // w
        if bpp <= 0 or len(msg.data) < h * msg.step:
            return
        prior = self._hint_uv if (time.monotonic() - self._hint_mono <= self._hint_timeout) else None
        roi = compute_roi_window(
            w, h,
            prior_uv=prior,
            crop_width=self._crop_w,
            crop_height=self._crop_h,
            horizon_u_ratio=self._horizon_u,
            horizon_v_ratio=self._horizon_v,
        )
        buf = np.frombuffer(msg.data, dtype=np.uint8).reshape(h, msg.step)
        cropped = np.ascontiguousarray(buf[roi.y:roi.y + roi.height, roi.x * bpp:(roi.x + roi.width) * bpp])

        out_img = Image()
        out_img.header = msg.header
        out_img.height = roi.height
        out_img.width = roi.width
        out_img.encoding = msg.encoding
        out_img.is_bigendian = msg.is_bigendian
        out_img.step = roi.width * bpp
        out_img.data = cropped.tobytes()

        out_info = CameraInfo()
        out_info.header = msg.header
        out_info.width = roi.width
        out_info.height = roi.height
        if self._camera_info is not None:
            k = list(self._camera_info.k)
            if len(k) == 9:
                k[2] -= float(roi.x)
                k[5] -= float(roi.y)
                out_info.k = k
        out_info.roi.x_offset = roi.x
        out_info.roi.y_offset = roi.y
        out_info.roi.width = roi.width
        out_info.roi.height = roi.height
        out_info.roi.do_rectify = False

        self._info_pub.publish(out_info)
        self._img_pub.publish(out_img)


def main_merger(args=None) -> None:
    rclpy.init(args=args)
    node = IsaacRoiMergerNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def main_crop(args=None) -> None:
    rclpy.init(args=args)
    node = IsaacRoiCropNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    role = 'merger'
    forwarded = []
    for i, arg in enumerate(sys.argv[1:]):
        if arg == '--role' and i + 2 <= len(sys.argv[1:]):
            role = sys.argv[1:][i + 1]
        elif i > 0 and sys.argv[1:][i - 1] == '--role':
            continue
        else:
            forwarded.append(arg)
    if role == 'crop':
        main_crop(forwarded)
    else:
        main_merger(forwarded)
