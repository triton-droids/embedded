"""safety_node as a process: estop latch, reset, IMU loss, diagnostics and shutdown over ROS."""
import json
import math
import os
import signal
import subprocess
import time

import pytest

rclpy = pytest.importorskip('rclpy')
from diagnostic_msgs.msg import DiagnosticArray  # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy  # noqa: E402
from sensor_msgs.msg import Imu  # noqa: E402
from std_msgs.msg import Bool, String  # noqa: E402
from std_srvs.srv import Trigger  # noqa: E402

NODE = os.environ.get('SAFETY_NODE', '')
pytestmark = pytest.mark.skipif(not NODE, reason='SAFETY_NODE not set: run through colcon test')
LATCHED = QoSProfile(depth=2, reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.TRANSIENT_LOCAL)


class Rig:
    """Publishes a 200 Hz IMU and records what safety_node says."""

    def __init__(self, *params):
        self.node = rclpy.create_node('safety_node_test')
        self.tilt, self.sending, self.count = 0.0, True, 0
        self.estops, self.states, self.arrays = [], [], []
        self.imu = self.node.create_publisher(Imu, '/imu/data_raw', 10)
        self.node.create_timer(0.005, self._send)
        self.node.create_subscription(Bool, '/safety/estop',
                                      lambda m: self.estops.append(m.data), LATCHED)
        self.node.create_subscription(
            String, '/safety/supervisor_state', lambda m: self.states.append(json.loads(m.data)),
            QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
        self.node.create_subscription(DiagnosticArray, '/safety/status', self.arrays.append, 2)
        self.reset_client = self.node.create_client(Trigger, '/safety/reset')
        args = [item for p in params for item in ('-p', p)]
        self.process = subprocess.Popen([NODE, '--ros-args', *args])

    def _send(self):
        if not self.sending:
            return
        self.count += 1
        msg = Imu()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.orientation.x = math.sin(self.tilt / 2)
        msg.orientation.w = math.cos(self.tilt / 2)
        msg.angular_velocity.x = 1.0 + 1e-3 * (self.count % 7)
        self.imu.publish(msg)

    def wait(self, condition, timeout=5.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=0.02)
            if condition():
                return True
        return False

    def reset(self):
        assert self.reset_client.wait_for_service(5.0)
        future = self.reset_client.call_async(Trigger.Request())
        assert self.wait(future.done)
        return future.result()

    def close(self):
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()
        self.node.destroy_node()


@pytest.fixture
def rig():
    rclpy.init()
    rigs = []

    def start(*params):
        rigs.append(Rig(*params))
        return rigs[-1]

    yield start
    for item in rigs:
        item.close()
    rclpy.shutdown()


def healthy(rig):
    return rig.wait(lambda: rig.states and not rig.states[-1]['latched']
                    and all(c['healthy'] for c in rig.states[-1]['checks']))


def test_fall_latches_until_reset(rig):
    r = rig('status_publisher:=external')
    assert healthy(r) and r.estops == [False]
    r.tilt = 1.0
    assert r.wait(lambda: r.estops[-1])
    assert r.wait(lambda: r.states[-1]['latched'])
    assert r.states[-1]['reason'].startswith('fall_detection: roll=+57.3deg')
    refused = r.reset()
    assert not refused.success and refused.message.startswith('reset blocked: fall_detection')
    r.tilt = 0.0
    r.wait(lambda: False, 0.3)
    assert r.estops[-1], 'upright again does not clear the latch'
    assert r.reset().success
    assert r.wait(lambda: r.estops == [False, True, False])


@pytest.mark.parametrize('signum', [signal.SIGINT, signal.SIGTERM])
def test_shutdown_leaves_a_latched_estop(rig, signum):
    r = rig('status_publisher:=external')
    assert healthy(r)
    r.process.send_signal(signum)
    assert r.wait(lambda: r.estops == [False, True])
    assert r.process.wait(5.0) == 0


def test_imu_loss_and_no_imu_at_all(rig):
    r = rig('status_publisher:=external', 'startup_grace_s:=1.0')
    assert healthy(r)
    r.sending = False
    assert r.wait(lambda: r.estops[-1], 1.0)
    assert r.wait(lambda: 'imu_freshness: IMU age=' in r.states[-1]['reason'])


def test_startup_grace(rig):
    r = rig('startup_grace_s:=0.5')
    r.sending = False
    assert r.wait(lambda: r.estops == [False, True])


def test_inline_diagnostics(rig):
    r = rig()
    assert r.wait(lambda: r.arrays and r.arrays[-1].status[0].message == 'all safety checks clear')
    status = r.arrays[-1].status
    assert [s.name for s in status] == ['humanoid_safety/' + name for name in (
        'supervisor', 'fall_detection', 'imu_freshness', 'imu_stuck')]
    assert {v.key: v.value for v in status[1].values} == {
        'active': 'False', 'healthy': 'True', 'clearable': 'True'}


def test_bad_configuration_fails_loudly(rig):
    r = rig('motor_feedback_enabled:=true', 'motor_config_file:=/nonexistent.yaml')
    assert r.process.wait(5.0) == 1
    r = rig('status_publisher:=nowhere')
    assert r.process.wait(5.0) == 1
