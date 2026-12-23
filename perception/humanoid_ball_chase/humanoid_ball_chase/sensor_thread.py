"""TF and IMU intake on a thread of its own, for boards that publish them at hundreds of hertz.

In the vision node's own executor each /tf and IMU message competes with the frames and the
timer. When the CPU is short the /tf queue fills and every transform arrives seconds late.
Here a small node with its own executor takes them undecoded: transforms that only concern
ignored child frames are dropped, and the IMU is decoded at most imu_max_rate_hz times a second.
"""
import struct
import threading
import time

from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Imu
from tf2_msgs.msg import TFMessage


def only_ignored(data: bytes, ignored: tuple) -> bool:
    """True if every transform of a serialized TFMessage names an ignored frame.

    The ignored frames must be leaves (nobody's parent), so each name appears at most once
    per transform. CDR: a 4-byte header, whose second byte is the byte order, then the count.
    """
    if not ignored or len(data) < 8:
        return False
    count = struct.unpack_from('<I' if data[1] & 1 else '>I', data, 4)[0]
    return count > 0 and sum(data.count(name) for name in ignored) >= count


class SensorThread:
    """Fills tf_buffer, and calls on_imu, from a separate node and thread."""

    def __init__(self, name, tf_buffer, ignored_frames=(), imu_topic='', on_imu=None,
                 imu_max_rate_hz=100.0):
        self._buffer = tf_buffer
        # In CDR a string is its length (with the final zero), its bytes and that zero.
        self._ignored = tuple(struct.pack('<I', len(f) + 1) + f.encode() + b'\0'
                              for f in ignored_frames if f)
        self._on_imu = on_imu
        self._imu_period_s = 1.0 / imu_max_rate_hz
        self._imu_next_s = 0.0
        self.node = Node(name, use_global_arguments=False)
        self.node.create_subscription(TFMessage, '/tf', self._tf, QoSProfile(depth=100), raw=True)
        self.node.create_subscription(
            TFMessage, '/tf_static', self._tf_static,
            QoSProfile(depth=100, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        if imu_topic and on_imu is not None:
            self.node.create_subscription(
                Imu, imu_topic, self._imu,
                QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT), raw=True)
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self.node)
        self._thread = threading.Thread(target=self._spin, name=name, daemon=True)
        self._thread.start()

    def _spin(self):
        try:
            self._executor.spin()
        except ExternalShutdownException:
            pass

    def _tf(self, data):
        if only_ignored(data, self._ignored):
            return
        for transform in deserialize_message(data, TFMessage).transforms:
            self._buffer.set_transform(transform, 'default_authority')

    def _tf_static(self, msg):
        for transform in msg.transforms:
            self._buffer.set_transform_static(transform, 'default_authority')

    def _imu(self, data):
        now = time.monotonic()
        if now >= self._imu_next_s:
            self._imu_next_s = now + self._imu_period_s
            self._on_imu(deserialize_message(data, Imu))

    def stop(self):
        self._executor.shutdown()
        self._thread.join(timeout=2.0)
        self.node.destroy_node()
