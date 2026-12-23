#!/usr/bin/env python3
"""Lightweight local JPEG->RGB8 decompressor for Booster K1 ROSNet relay.

Subscribes to /boostercamera/head/raw/rgb/compressed (BEST_EFFORT) streamed
from K1 over Wi-Fi and republishes standard sensor_msgs/Image (rgb8) on
/boostercamera/head/raw/rgb preserving the exact original stamp and frame_id.
"""
import argparse
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage, Image


class K1LocalDecompress(Node):
    def __init__(self, in_topic: str, out_topic: str) -> None:
        super().__init__("k1_local_decompress")
        qos = QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT)
        self._pub = self.create_publisher(Image, out_topic, qos)
        self._sub = self.create_subscription(CompressedImage, in_topic, self._on_msg, qos)
        self._count = 0

    def _on_msg(self, msg: CompressedImage) -> None:
        buf = np.frombuffer(msg.data, dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None:
            return
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        out = Image()
        out.header = msg.header
        out.height, out.width = rgb.shape[:2]
        out.encoding = "rgb8"
        out.is_bigendian = 0
        out.step = out.width * 3
        out.data = rgb.tobytes()
        self._pub.publish(out)
        self._count += 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Local K1 JPEG->RGB8 decompressor")
    parser.add_argument("--in-topic", default="/boostercamera/head/raw/rgb/compressed")
    parser.add_argument("--out-topic", default="/boostercamera/head/raw/rgb")
    args, ros_args = parser.parse_known_args()
    rclpy.init(args=ros_args)
    node = K1LocalDecompress(args.in_topic, args.out_topic)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
