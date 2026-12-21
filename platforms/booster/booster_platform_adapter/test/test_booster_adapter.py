"""Unit tests and live launch smoke test for booster_platform_adapter."""
from __future__ import annotations

import os
import signal
import subprocess
import time
from pathlib import Path

import pytest

rclpy = pytest.importorskip('rclpy')
platform_msgs = pytest.importorskip('platform_interfaces.msg')
from nav_msgs.msg import Odometry
from platform_interfaces.msg import GazeTarget, HighLevelAction, PlatformStatus
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Imu, JointState
from tf2_msgs.msg import TFMessage

from booster_platform_adapter.adapter_node import (
    BoosterAdapterNode,
    is_stamp_expired,
    load_caps,
)
from booster_platform_adapter.sdk_stub import BoosterSdkStub


def test_is_stamp_expired():
    assert is_stamp_expired(0, 0, 10_000_000_000) is False
    assert is_stamp_expired(10, 0, 9_999_999_999) is False
    assert is_stamp_expired(10, 0, 10_000_000_000) is False
    assert is_stamp_expired(10, 0, 10_000_000_001) is True


def test_load_caps_k1_and_t1():
    k1 = load_caps('booster_k1')
    t1 = load_caps('booster_t1')
    assert k1['platform_id'] == 'booster_k1'
    assert k1['head']['yaw_min_rad'] == pytest.approx(-1.012)
    assert t1['platform_id'] == 'booster_t1'
    assert t1['size_class'] == 'large'


def test_adapter_dispatches_actions_clamps_and_enforces_valid_until():
    rclpy.init()
    try:
        stub = BoosterSdkStub()
        node = BoosterAdapterNode(sdk=stub)
        try:
            now_ns = node.get_clock().now().nanoseconds

            # 1. Valid HighLevelAction with velocity > cap, gaze > cap, kick, mode=WALK
            action = HighLevelAction()
            action.header.frame_id = 'base_footprint'
            future_ns = now_ns + 5_000_000_000
            action.valid_until.sec = future_ns // 1_000_000_000
            action.valid_until.nanosec = future_ns % 1_000_000_000
            action.velocity_valid = True
            action.vx = 5.0   # clamped to 1.0
            action.vy = -2.0  # clamped to -0.3
            action.wz = 3.0   # clamped to 1.0
            action.gaze_valid = True
            action.gaze.mode = GazeTarget.MODE_ANGLES
            action.gaze.gaze_yaw_rad = 3.0     # clamped to 1.012
            action.gaze.gaze_pitch_rad = -3.0  # clamped to -0.314
            action.kick_type = HighLevelAction.KICK_KICK
            action.kick_foot = HighLevelAction.FOOT_RIGHT
            action.kick_direction_rad = 0.2
            action.kick_ball_speed_m_s = 4.0
            action.mode_request = HighLevelAction.MODE_WALK

            node._on_action(action)

            apis = [c.api for c in stub.calls]
            assert apis == ['ChangeMode', 'Move', 'RotateHead', 'VisualKick']
            assert stub.calls[0].args['mode'] == 'kWalking'
            assert stub.calls[1].args == {'vx': pytest.approx(1.0), 'vy': pytest.approx(-0.3), 'vyaw': pytest.approx(1.0)}
            assert stub.calls[2].args['pitch'] == pytest.approx(-0.314)
            assert stub.calls[2].args['yaw'] == pytest.approx(1.012)
            assert stub.calls[3].args['kick_type'] == 'kick'
            assert stub.calls[3].args['foot'] == 'right'

            # 2. Expired HighLevelAction must be rejected and fail-closed to Move(0, 0, 0)
            stub.calls.clear()
            expired = HighLevelAction()
            expired.valid_until.sec = 1
            expired.valid_until.nanosec = 0
            expired.velocity_valid = True
            expired.vx = 0.5
            expired.kick_type = HighLevelAction.KICK_PASS
            node._on_action(expired)
            assert len(stub.calls) == 1
            assert stub.calls[0].api == 'Move'
            assert stub.calls[0].args == {'vx': 0.0, 'vy': 0.0, 'vyaw': 0.0}

            # 3. MODE_DAMPING must be accepted even when valid_until is expired
            stub.calls.clear()
            damp = HighLevelAction()
            damp.valid_until.sec = 1
            damp.mode_request = HighLevelAction.MODE_DAMPING
            node._on_action(damp)
            assert [c.api for c in stub.calls] == ['ChangeMode']
            assert stub.calls[0].args['mode'] == 'kDamping'

            # 4. MODE_GETUP + 3D GazeTarget
            stub.calls.clear()
            getup = HighLevelAction()
            getup.mode_request = HighLevelAction.MODE_GETUP
            getup.gaze_valid = True
            getup.gaze.mode = GazeTarget.MODE_POINT_3D
            getup.gaze.target_point.header.frame_id = 'odom'
            getup.gaze.target_point.point.x = 2.5
            node._on_action(getup)
            assert [c.api for c in stub.calls] == ['GetUp', 'RotateHead']
            assert stub.calls[1].args['frame_id'] == 'odom'
        finally:
            node.destroy_node()
    finally:
        rclpy.shutdown()


def test_adapter_relays_booster_rt_topics():
    rclpy.init()
    try:
        stub = BoosterSdkStub()
        adapter = BoosterAdapterNode(sdk=stub)
        probe = rclpy.create_node('booster_relay_probe')
        received = {'imu': 0, 'imu_raw': 0, 'odom': 0, 'joints': 0, 'tf': 0}
        try:
            probe.create_subscription(
                Imu, '/imu/data', lambda _: received.__setitem__('imu', received['imu'] + 1),
                qos_profile_sensor_data,
            )
            probe.create_subscription(
                Imu, '/imu/data_raw', lambda _: received.__setitem__('imu_raw', received['imu_raw'] + 1),
                qos_profile_sensor_data,
            )
            probe.create_subscription(Odometry, '/odom', lambda _: received.__setitem__('odom', received['odom'] + 1), 10)
            probe.create_subscription(JointState, '/joint_states', lambda _: received.__setitem__('joints', received['joints'] + 1), 10)
            probe.create_subscription(TFMessage, '/tf', lambda _: received.__setitem__('tf', received['tf'] + 1), 10)

            imu_pub = probe.create_publisher(Imu, 'rt/imu/data', 10)
            odom_pub = probe.create_publisher(Odometry, 'rt/odom', 10)
            joint_pub = probe.create_publisher(JointState, 'rt/joint_states', 10)
            tf_pub = probe.create_publisher(TFMessage, 'rt/tf', 10)

            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and any(v == 0 for v in received.values()):
                imu_pub.publish(Imu())
                odom_pub.publish(Odometry())
                joint_pub.publish(JointState(name=['aahead_yaw_joint'], position=[0.1]))
                tf_pub.publish(TFMessage())
                rclpy.spin_once(adapter, timeout_sec=0.05)
                rclpy.spin_once(probe, timeout_sec=0.05)

            assert all(v >= 1 for v in received.values()), f'Missing relayed topics: {received}'
        finally:
            probe.destroy_node()
            adapter.destroy_node()
    finally:
        rclpy.shutdown()


def test_booster_launch_smoke_fake_high_level_action():
    """Launch booster_adapter.launch.py, publish a fake HighLevelAction, and verify
    the adapter prints the planned Booster SDK calls."""
    env = os.environ.copy()
    env['ROS_DOMAIN_ID'] = '97'
    env['ROS_LOCALHOST_ONLY'] = '1'

    proc = subprocess.Popen(
        [
            'ros2', 'launch', 'booster_platform_adapter', 'booster_adapter.launch.py',
            'platform_model:=booster_k1', 'dry_run:=true', 'log_level:=info',
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        start_new_session=True,
    )

    output = ''
    try:
        # Run a short isolated sender process in the same ROS_DOMAIN_ID=97 so
        # this test does not depend on parent-process domain state.
        sender_code = (
            'import time, rclpy\n'
            'from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy\n'
            'from platform_interfaces.msg import GazeTarget, HighLevelAction, PlatformStatus\n'
            'rclpy.init()\n'
            'node = rclpy.create_node("booster_smoke_sender")\n'
            'qos = QoSProfile(depth=2, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE)\n'
            'got_status = []\n'
            'node.create_subscription(PlatformStatus, "/platform/status", lambda m: got_status.append(m), qos)\n'
            'pub = node.create_publisher(HighLevelAction, "/platform/high_level_action", qos)\n'
            't0 = time.monotonic()\n'
            'while time.monotonic() - t0 < 8.0 and not got_status:\n'
            '    rclpy.spin_once(node, timeout_sec=0.1)\n'
            'assert got_status, "Did not receive /platform/status from booster_adapter_node"\n'
            'assert got_status[-1].platform_name == "booster_k1"\n'
            'msg = HighLevelAction()\n'
            'msg.header.frame_id = "base_footprint"\n'
            'msg.velocity_valid = True\n'
            'msg.vx = 0.45\n'
            'msg.vy = 0.10\n'
            'msg.wz = -0.25\n'
            'msg.gaze_valid = True\n'
            'msg.gaze.mode = GazeTarget.MODE_ANGLES\n'
            'msg.gaze.gaze_yaw_rad = 0.35\n'
            'msg.gaze.gaze_pitch_rad = 0.15\n'
            'msg.kick_type = HighLevelAction.KICK_KICK\n'
            'msg.kick_foot = HighLevelAction.FOOT_LEFT\n'
            'msg.kick_direction_rad = 0.05\n'
            'msg.kick_ball_speed_m_s = 3.0\n'
            'msg.mode_request = HighLevelAction.MODE_WALK\n'
            'for _ in range(3):\n'
            '    pub.publish(msg)\n'
            '    rclpy.spin_once(node, timeout_sec=0.1)\n'
            'getup = HighLevelAction()\n'
            'getup.mode_request = HighLevelAction.MODE_GETUP\n'
            'pub.publish(getup)\n'
            'for _ in range(5):\n'
            '    rclpy.spin_once(node, timeout_sec=0.1)\n'
            'node.destroy_node()\n'
            'rclpy.shutdown()\n'
        )
        sender = subprocess.run(
            ['python3', '-c', sender_code],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert sender.returncode == 0, f'Sender failed:\nSTDOUT:{sender.stdout}\nSTDERR:{sender.stderr}'
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGINT)
        except ProcessLookupError:
            pass
        try:
            output, _ = proc.communicate(timeout=8)
        except subprocess.TimeoutExpired:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            output, _ = proc.communicate(timeout=5)

    assert '[BOOSTER_SDK_STUB] B1LocoClient::ChangeMode(mode=kWalking)' in output, output
    assert '[BOOSTER_SDK_STUB] B1LocoClient::Move(vx=0.450, vy=0.100, vyaw=-0.250)' in output, output
    assert '[BOOSTER_SDK_STUB] B1LocoClient::RotateHead(pitch=0.150, yaw=0.350)' in output, output
    assert '[BOOSTER_SDK_STUB] B1LocoClient::VisualKick + rt/kick_ball(type=kick, foot=left' in output, output
    assert '[BOOSTER_SDK_STUB] B1LocoClient::GetUp()' in output, output
