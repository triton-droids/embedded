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
    point_in_base_to_gaze_angles,
)
from booster_platform_adapter.sdk_protocol import (
    FallDownStateCode,
    GetUpVersion,
    LocoApiId,
    RobotMode,
    VisualKickVersion,
    build_change_mode_body,
    build_get_up_body,
    build_move_body,
    build_rotate_head_body,
    build_rpc_header,
    build_visual_kick_body,
    loco_api_req_topic,
)
from booster_platform_adapter.sdk_real import BoosterPythonSdkClient, BoosterRos2RpcClient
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


def test_sdk_protocol_wire_format_matches_upstream():
    import json

    assert int(LocoApiId.kChangeMode) == 2000
    assert int(LocoApiId.kMove) == 2001
    assert int(LocoApiId.kRotateHead) == 2004
    assert int(LocoApiId.kGetUp) == 2008
    assert int(LocoApiId.kShoot) == 2024
    assert int(LocoApiId.kVisualKick) == 2038

    assert int(RobotMode.kDamping) == 0
    assert int(RobotMode.kPrepare) == 1
    assert int(RobotMode.kWalking) == 2
    assert int(RobotMode.kCustom) == 3
    assert int(RobotMode.kSoccer) == 4

    assert loco_api_req_topic() == 'LocoApiTopicReq'
    assert loco_api_req_topic('k1_01') == 'LocoApiTopic/k1_01Req'
    assert json.loads(build_rpc_header(LocoApiId.kMove)) == {'api_id': 2001}
    assert json.loads(build_change_mode_body(RobotMode.kSoccer)) == {'mode': 4}
    assert json.loads(build_move_body(0.5, -0.1, 0.2)) == {'vx': 0.5, 'vy': -0.1, 'vyaw': 0.2}
    assert json.loads(build_rotate_head_body(0.25, -0.4)) == {'pitch': 0.25, 'yaw': -0.4}
    assert json.loads(build_get_up_body(GetUpVersion.kV2)) == {'version': 1}
    assert json.loads(build_visual_kick_body(True, VisualKickVersion.kV1)) == {'start': True, 'version': 0}


def test_booster_python_sdk_client_with_mock_sdk_module():
    """Verify exact B1LocoClient / ChannelFactory call signatures against a mock SDK."""
    from types import SimpleNamespace

    calls = []

    class FakeFactory:
        def Init(self, *args):
            calls.append(('ChannelFactory.Init', args))

    class FakeClient:
        def Init(self, *args):
            calls.append(('B1LocoClient.Init', args))

        def ChangeMode(self, mode):
            calls.append(('ChangeMode', mode))
            return 0

        def MoveCommand(self, vx, vy, vyaw):
            calls.append(('MoveCommand', (vx, vy, vyaw)))
            return 0

        def RotateHead(self, pitch, yaw):
            calls.append(('RotateHead', (pitch, yaw)))
            return 0

        def VisualKick(self, start, version):
            calls.append(('VisualKick', (start, version)))
            return 0

        def GetUp(self, *args):
            calls.append(('GetUp', args))
            return 0

    fake_sdk = SimpleNamespace(
        ChannelFactory=SimpleNamespace(Instance=lambda: FakeFactory()),
        B1LocoClient=FakeClient,
        RobotMode=SimpleNamespace(kDamping=0, kPrepare=1, kWalking=2, kCustom=3, kSoccer=4),
        VisualKickVersion=SimpleNamespace(kV1=0, kV2=1),
        GetUpVersion=SimpleNamespace(kV1=0, kV2=1),
    )

    client = BoosterPythonSdkClient(
        domain_id=0,
        network_interface='eth0',
        robot_name='k1_01',
        sdk_module=fake_sdk,
    )
    client.change_mode('kWalking')
    client.move(0.4, 0.1, -0.2)
    client.rotate_head(0.2, -0.3)
    client.visual_kick('kick', 'right', 0.05, 3.0)
    client.get_up()

    assert ('ChannelFactory.Init', (0, 'eth0')) in calls
    assert ('B1LocoClient.Init', ('k1_01',)) in calls
    assert ('ChangeMode', 2) in calls
    assert ('MoveCommand', (0.4, 0.1, -0.2)) in calls
    assert ('RotateHead', (0.2, -0.3)) in calls
    assert ('VisualKick', (True, 0)) in calls
    assert ('GetUp', ()) in calls


def test_booster_ros2_rpc_client_publishes_exact_rpc_req_msgs():
    import json

    published = []

    class FakeRpcReqMsg:
        def __init__(self):
            self.uuid = ''
            self.header = ''
            self.body = ''

    class FakePub:
        def publish(self, msg):
            published.append(msg)

    class FakeNode:
        def __init__(self):
            self.created_topics = []

        def create_publisher(self, msg_cls, topic, qos):
            self.created_topics.append(topic)
            return FakePub()

    node = FakeNode()
    client = BoosterRos2RpcClient(ros_node=node, rpc_msg_cls=FakeRpcReqMsg)
    assert node.created_topics == ['LocoApiTopicReq']

    client.change_mode('kPrepare')
    client.move(0.3, 0.0, 0.1)
    client.rotate_head(0.15, 0.25)
    client.visual_kick('kick', 'left', 0.0, 2.5)
    client.get_up()

    assert len(published) == 5
    decoded = [(json.loads(m.header)['api_id'], json.loads(m.body)) for m in published]
    assert decoded == [
        (2000, {'mode': 1}),
        (2001, {'vx': 0.3, 'vy': 0.0, 'vyaw': 0.1}),
        (2004, {'pitch': 0.15, 'yaw': 0.25}),
        (2038, {'start': True, 'version': 0}),
        (2008, {'version': 0}),
    ]
    assert all(len(m.uuid) == 32 for m in published)


def test_point_in_base_gaze_projection_and_booster_status_callbacks():
    import math
    from types import SimpleNamespace

    # Point straight ahead and down (x=1, y=0, z=-1) -> yaw=0, pitch=+pi/4 (REP-103 +Y down)
    pitch, yaw = point_in_base_to_gaze_angles(1.0, 0.0, -1.0)
    assert yaw == pytest.approx(0.0, abs=1e-6)
    assert pitch == pytest.approx(math.pi / 4.0, abs=1e-6)

    # Point left (x=1, y=1, z=0) -> yaw=+pi/4, pitch=0
    pitch, yaw = point_in_base_to_gaze_angles(1.0, 1.0, 0.0)
    assert yaw == pytest.approx(math.pi / 4.0, abs=1e-6)
    assert pitch == pytest.approx(0.0, abs=1e-6)

    rclpy.init()
    try:
        stub = BoosterSdkStub()
        node = BoosterAdapterNode(sdk=stub)
        try:
            # 3D GazeTarget directly in base_link projects to RotateHead(pitch, yaw)
            gaze = GazeTarget()
            gaze.mode = GazeTarget.MODE_POINT_3D
            gaze.target_point.header.frame_id = 'base_link'
            gaze.target_point.point.x = 1.0
            gaze.target_point.point.y = 0.0
            gaze.target_point.point.z = -1.0
            node._on_gaze(gaze)
            assert stub.calls[-1].api == 'RotateHead'
            assert stub.calls[-1].args['pitch'] == pytest.approx(math.pi / 4.0, abs=1e-4)
            assert stub.calls[-1].args['yaw'] == pytest.approx(0.0, abs=1e-4)

            # FallDownState & BatteryState map into PlatformStatus fields
            node._on_fall_down_msg(SimpleNamespace(fall_down_state=int(FallDownStateCode.HAS_FALLEN)))
            assert node._fallen is True
            assert node._state == PlatformStatus.STATE_FALLEN

            node._on_fall_down_msg(SimpleNamespace(fall_down_state=int(FallDownStateCode.IS_READY)))
            assert node._fallen is False
            assert node._state == PlatformStatus.STATE_STAND

            node._on_battery_msg(SimpleNamespace(soc=82.5, voltage=49.3))
            assert node._battery_percentage == pytest.approx(82.5)
            assert node._battery_voltage_v == pytest.approx(49.3)
        finally:
            node.destroy_node()
    finally:
        rclpy.shutdown()

