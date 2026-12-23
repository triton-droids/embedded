"""TF and IMU intake on a thread of its own, for boards that publish them at hundreds of hertz.

In the vision node's own executor each /tf and IMU message competes with the frames and the
timer. When the CPU is short the /tf queue fills and every transform arrives seconds late.
Here a thread takes them itself, POLL_HZ times a second and undecoded, from a small node that no
executor spins: rclpy rebuilds its wait set in Python on every wake-up, so waiting for each of
500 messages a second costs more than using them. Every transform is kept, except those that only
concern ignored child frames; of the IMU the newest message is.
"""
import struct
import threading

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


def take(subscription):
    """The next message queued for a subscription that no executor spins, or None."""
    with subscription.handle:
        taken = subscription.handle.take_message(subscription.msg_type, subscription.raw)
    return None if taken is None else taken[0]


class SensorThread:
    """Fills tf_buffer, and calls on_imu and on_poll, from a separate node and thread."""

    POLL_HZ = 50.0

    def __init__(self, name, tf_buffer, ignored_frames=(), imu_topic='', on_imu=None, on_poll=None):
        self._buffer = tf_buffer
        # In CDR a string is its length (with the final zero), its bytes and that zero.
        self._ignored = tuple(struct.pack('<I', len(f) + 1) + f.encode() + b'\0'
                              for f in ignored_frames if f)
        self._on_imu = on_imu
        self._on_poll = on_poll
        self.node = Node(name, use_global_arguments=False)
        self._tf_sub = self.node.create_subscription(
            TFMessage, '/tf', lambda _: None, QoSProfile(depth=200), raw=True)
        self._static_sub = self.node.create_subscription(
            TFMessage, '/tf_static', lambda _: None,
            QoSProfile(depth=100, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self._imu_sub = None
        if imu_topic and on_imu is not None:
            self._imu_sub = self.node.create_subscription(
                Imu, imu_topic, lambda _: None,
                QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT), raw=True)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)

    def start(self):
        self._thread.start()

    def _run(self):
        while not self._stop.wait(1.0 / self.POLL_HZ):
            try:
                self._poll()
            except Exception:
                if self.node.context.ok():
                    raise
                return  # the context was shut down under the thread

    def _poll(self):
        while (msg := take(self._static_sub)) is not None:
            for transform in msg.transforms:
                self._buffer.set_transform_static(transform, 'default_authority')
        while (data := take(self._tf_sub)) is not None:
            if not only_ignored(data, self._ignored):
                for transform in deserialize_message(data, TFMessage).transforms:
                    self._buffer.set_transform(transform, 'default_authority')
        if self._imu_sub is not None and (data := take(self._imu_sub)) is not None:
            self._on_imu(deserialize_message(data, Imu))
        if self._on_poll is not None:
            self._on_poll()

    def stop(self):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self.node.destroy_node()
