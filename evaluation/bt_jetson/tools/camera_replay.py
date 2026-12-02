#!/usr/bin/env python3
"""Simulated D435 for the real-stack test: replays recorded color/depth/CameraInfo.

Loads a rosbag2 recording of
  /camera/camera/color/image_raw
  /camera/camera/aligned_depth_to_color/image_raw
  /camera/camera/color/camera_info
  /tf, /tf_static
into memory, keeps the frames whose three headers share one stamp, and
republishes them in a loop at rate_hz with the current time as the stamp
(the three headers stay identical, as the vision node requires).

TF while replaying (the robot itself stands still on emulated motors):
  world -> odom -> base_footprint     identity, static
  base_footprint -> base_link         first value in the recording, static
  base_link -> camera optical frame   the recorded value for each frame
so the ball appears where the recording had it relative to the camera.
"""
import bisect

import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.serialization import deserialize_message
from rosbag2_py import ConverterOptions, SequentialReader, StorageOptions
from sensor_msgs.msg import CameraInfo, Image
from tf2_msgs.msg import TFMessage
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

COLOR = '/camera/camera/color/image_raw'
DEPTH = '/camera/camera/aligned_depth_to_color/image_raw'
INFO = '/camera/camera/color/camera_info'


def stamp_ns(header):
    return header.stamp.sec * 1_000_000_000 + header.stamp.nanosec


def tf(parent, child, src=None):
    t = TransformStamped()
    t.header.frame_id = parent
    t.child_frame_id = child
    if src is None:
        t.transform.rotation.w = 1.0
    else:
        t.transform = src.transform
    return t


class CameraReplay(Node):
    def __init__(self):
        super().__init__('camera_replay')
        bag = self.declare_parameter('bag', '').value
        self.rate = float(self.declare_parameter('rate_hz', 30.0).value)
        max_frames = int(self.declare_parameter('max_frames', 1200).value)
        # Publish each recorded frame `repeat` times (new stamps): the simulator renders
        # at 6 Hz of simulated time, the D435 streams at 30 Hz; 5 keeps the ball's speed.
        self.repeat = max(1, int(self.declare_parameter('repeat', 5).value))
        self.k = 0
        # Camera stall injection: every dropout_every_s, publish nothing for dropout_s
        # (USB hiccup / driver restart), so the tree also sees the ball lost and found.
        self.drop_every = float(self.declare_parameter('dropout_every_s', 60.0).value)
        self.drop_len = float(self.declare_parameter('dropout_s', 6.0).value)
        self.t0 = None
        self.base = self.declare_parameter('base_frame', 'base_link').value
        self.footprint = self.declare_parameter('base_footprint_frame', 'base_footprint').value

        reader = SequentialReader()
        reader.open(StorageOptions(uri=bag), ConverterOptions('', ''))
        types = {COLOR: Image, DEPTH: Image, INFO: CameraInfo, '/tf': TFMessage,
                 '/tf_static': TFMessage}
        color, depth, info = {}, {}, {}
        cam_tf = []        # (stamp_ns, TransformStamped base->camera)
        foot_tf = None
        while reader.has_next():
            topic, data, _ = reader.read_next()
            if topic not in types:
                continue
            msg = deserialize_message(data, types[topic])
            if topic == COLOR:
                color[stamp_ns(msg.header)] = msg
            elif topic == DEPTH:
                depth[stamp_ns(msg.header)] = msg
            elif topic == INFO:
                info[stamp_ns(msg.header)] = msg
            else:
                for t in msg.transforms:
                    if t.header.frame_id == self.base and 'optical' in t.child_frame_id:
                        cam_tf.append((stamp_ns(t.header), t))
                    elif (t.header.frame_id == self.footprint and t.child_frame_id == self.base
                          and foot_tf is None):
                        foot_tf = t
        stamps = sorted(set(color) & set(depth) & set(info))[:max_frames]
        if not stamps:
            raise RuntimeError(f'no synchronized color/depth/info frames in {bag}')
        cam_tf.sort(key=lambda x: x[0])
        tf_stamps = [s for s, _ in cam_tf]
        self.frames = []
        for s in stamps:
            i = bisect.bisect_left(tf_stamps, s)
            i = min(max(i, 0), len(cam_tf) - 1) if cam_tf else None
            self.frames.append((color[s], depth[s], info[s],
                                cam_tf[i][1] if i is not None else None))
        self.cam_frame = self.frames[0][0].header.frame_id
        self.get_logger().info(
            f'{len(self.frames)} frames from {bag} ({self.frames[0][0].width}x'
            f'{self.frames[0][0].height}), camera frame {self.cam_frame}, '
            f'{len(cam_tf)} camera TFs, replay at {self.rate:.1f} Hz, each frame x{self.repeat}')

        self.static = StaticTransformBroadcaster(self)
        statics = [tf('world', 'odom'), tf('odom', self.footprint)]
        statics.append(tf(self.footprint, self.base, foot_tf) if foot_tf
                       else tf(self.footprint, self.base))
        now = self.get_clock().now().to_msg()
        for t in statics:
            t.header.stamp = now
        self.static.sendTransform(statics)
        self.tfb = TransformBroadcaster(self)
        self.pub_c = self.create_publisher(Image, COLOR, qos_profile_sensor_data)
        self.pub_d = self.create_publisher(Image, DEPTH, qos_profile_sensor_data)
        self.pub_i = self.create_publisher(CameraInfo, INFO, qos_profile_sensor_data)
        self.i = 0
        self.loops = 0
        self.create_timer(1.0 / self.rate, self.tick)

    def tick(self):
        now_s = self.get_clock().now().nanoseconds * 1e-9
        self.t0 = now_s if self.t0 is None else self.t0
        if self.drop_every > 0 and (now_s - self.t0) % self.drop_every > self.drop_every - self.drop_len:
            return
        c, d, info, cam = self.frames[self.i]
        now = self.get_clock().now().to_msg()
        if cam is not None:
            t = tf(self.base, cam.child_frame_id, cam)
        else:
            t = tf(self.base, self.cam_frame)
        t.header.stamp = now
        self.tfb.sendTransform(t)
        for msg in (c, d, info):
            msg.header.stamp = now
        self.pub_c.publish(c)
        self.pub_d.publish(d)
        self.pub_i.publish(info)
        self.k += 1
        if self.k < self.repeat:
            return
        self.k = 0
        self.i += 1
        if self.i >= len(self.frames):
            self.i = 0
            self.loops += 1
            if self.loops % 5 == 0:
                self.get_logger().info(f'replay loop {self.loops}')


def main():
    rclpy.init()
    node = CameraReplay()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
