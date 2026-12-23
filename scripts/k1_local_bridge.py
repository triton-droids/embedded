#!/usr/bin/env python3
"""Single-peer local ingress bridge for Booster K1 ROSNet offload.

Architecture:
- Connects to K1 over Wi-Fi on a SINGLE ROS 2 participant (in_domain=42).
  Zero local compute topics ever leak back over Wi-Fi, and K1 only unicasts
  one copy of each sensor stream instead of replicating to 10+ local nodes.
- Re-publishes all K1 sensor streams onto the local workstation's isolated
  LOCALHOST bus (out_domain=0) while:
    1) decompressing /boostercamera/head/raw/rgb/compressed -> rgb8 Image
       on /boostercamera/head/raw/rgb;
    2) restamping ALL sensor headers uniformly to the local workstation clock
       so safety_node (imu_future_tolerance_s=0.01) and ball_chase_vision TF
       lookups (head_booster_stereo_rgb_link -> base_link -> odom) have zero
       cross-host clock skew!
"""
import argparse
import threading
import cv2
import numpy as np
import rclpy
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from nav_msgs.msg import Odometry
from geometry_msgs.msg import TransformStamped
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, Imu, JointState
from tf2_msgs.msg import TFMessage


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-peer K1 ROSNet -> local ROS 2 bridge")
    parser.add_argument("--in-domain", type=int, default=42)
    parser.add_argument("--out-domain", type=int, default=0)
    parser.add_argument(
        "--publish-odom-tf",
        action="store_true",
        help="Also broadcast odom->trunk TF from /odom and static trunk->base_link (for standalone vision/hud mode).",
    )
    args, _ = parser.parse_known_args()

    in_ctx = Context()
    in_ctx.init(domain_id=args.in_domain)
    out_ctx = Context()
    out_ctx.init(domain_id=args.out_domain)

    in_node = Node("k1_local_bridge_in", context=in_ctx)
    out_node = Node("k1_local_bridge_out", context=out_ctx)

    sub_be = QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT)
    pub_be = QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT)
    rel_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
    tf_qos = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE)
    tf_static_qos = QoSProfile(
        depth=10,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
    )

    pub_imu = out_node.create_publisher(Imu, "/imu/data", rel_qos)
    pub_odom = out_node.create_publisher(Odometry, "/odom", rel_qos)
    pub_joints = out_node.create_publisher(JointState, "/joint_states", rel_qos)
    pub_tf = out_node.create_publisher(TFMessage, "/tf", tf_qos)
    pub_tf_static = out_node.create_publisher(TFMessage, "/tf_static", tf_static_qos)
    pub_rgb = out_node.create_publisher(Image, "/boostercamera/head/raw/rgb", pub_be)
    pub_info = out_node.create_publisher(CameraInfo, "/boostercamera/head/raw/rgb/camera_info", rel_qos)
    pub_dinfo = out_node.create_publisher(CameraInfo, "/boostercamera/head/depth/camera_info", rel_qos)

    lock = threading.Lock()
    latest_info: CameraInfo | None = None
    static_tfs: dict[str, object] = {}

    def now_msg():
        return out_node.get_clock().now().to_msg()

    def on_imu(msg: Imu) -> None:
        msg.header.stamp = now_msg()
        pub_imu.publish(msg)

    def on_odom(msg: Odometry) -> None:
        stamp = now_msg()
        msg.header.stamp = stamp
        pub_odom.publish(msg)
        if args.publish_odom_tf:
            tf_msg = TransformStamped()
            tf_msg.header.stamp = stamp
            tf_msg.header.frame_id = msg.header.frame_id or "odom"
            tf_msg.child_frame_id = msg.child_frame_id or "trunk"
            tf_msg.transform.translation.x = msg.pose.pose.position.x
            tf_msg.transform.translation.y = msg.pose.pose.position.y
            tf_msg.transform.translation.z = msg.pose.pose.position.z
            tf_msg.transform.rotation = msg.pose.pose.orientation
            pub_tf.publish(TFMessage(transforms=[tf_msg]))

    def on_joints(msg: JointState) -> None:
        msg.header.stamp = now_msg()
        pub_joints.publish(msg)

    def on_tf(msg: TFMessage) -> None:
        stamp = now_msg()
        for t in msg.transforms:
            t.header.stamp = stamp
        pub_tf.publish(msg)

    def on_tf_static(msg: TFMessage) -> None:
        with lock:
            for t in msg.transforms:
                static_tfs[f"{t.header.frame_id}->{t.child_frame_id}"] = t
            if args.publish_odom_tf and "trunk->base_link" not in static_tfs:
                t_bl = TransformStamped()
                t_bl.header.frame_id = "trunk"
                t_bl.child_frame_id = "base_link"
                t_bl.transform.rotation.w = 1.0
                static_tfs["trunk->base_link"] = t_bl
            out = TFMessage(transforms=list(static_tfs.values()))
        pub_tf_static.publish(out)

    def on_info(msg: CameraInfo) -> None:
        nonlocal latest_info
        with lock:
            latest_info = msg

    def on_dinfo(msg: CameraInfo) -> None:
        msg.header.stamp = now_msg()
        pub_dinfo.publish(msg)

    def on_rgb_jpeg(msg: CompressedImage) -> None:
        buf = np.frombuffer(msg.data, dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None:
            return
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        stamp = now_msg()
        out = Image()
        out.header.stamp = stamp
        out.header.frame_id = msg.header.frame_id or "head_booster_stereo_rgb_link"
        out.height, out.width = rgb.shape[:2]
        out.encoding = "rgb8"
        out.is_bigendian = 0
        out.step = out.width * 3
        out.data = rgb.tobytes()
        pub_rgb.publish(out)
        with lock:
            info = latest_info
        if info is not None:
            info_out = CameraInfo(
                header=out.header,
                height=info.height,
                width=info.width,
                distortion_model=info.distortion_model,
                d=info.d,
                k=info.k,
                r=info.r,
                p=info.p,
                binning_x=info.binning_x,
                binning_y=info.binning_y,
                roi=info.roi,
            )
            pub_info.publish(info_out)

    in_node.create_subscription(Imu, "/imu/data", on_imu, sub_be)
    in_node.create_subscription(Odometry, "/odom", on_odom, sub_be)
    in_node.create_subscription(JointState, "/joint_states", on_joints, sub_be)
    in_node.create_subscription(TFMessage, "/tf", on_tf, sub_be)
    in_node.create_subscription(TFMessage, "/tf_static", on_tf_static, tf_static_qos)
    in_node.create_subscription(CameraInfo, "/boostercamera/head/raw/rgb/camera_info", on_info, sub_be)
    in_node.create_subscription(CameraInfo, "/boostercamera/head/depth/camera_info", on_dinfo, sub_be)
    in_node.create_subscription(CompressedImage, "/boostercamera/head/raw/rgb/compressed", on_rgb_jpeg, sub_be)

    print(
        f"[k1_local_bridge] Bridging K1 domain {args.in_domain} -> local domain {args.out_domain} "
        "(single Wi-Fi peer, JPEG->RGB8, local clock restamp)",
        flush=True,
    )
    exec_ = SingleThreadedExecutor(context=in_ctx)
    exec_.add_node(in_node)
    try:
        exec_.spin()
    except KeyboardInterrupt:
        pass
    finally:
        exec_.shutdown()
        in_node.destroy_node()
        out_node.destroy_node()
        in_ctx.try_shutdown()
        out_ctx.try_shutdown()


if __name__ == "__main__":
    main()
