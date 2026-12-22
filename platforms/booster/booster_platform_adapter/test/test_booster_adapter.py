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
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from platform_interfaces.msg import GazeTarget, HighLevelAction, PlatformStatus
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Bool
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


def test_load_caps_k1_and_t1(monkeypatch, tmp_path):
    k1 = load_caps('booster_k1')
    t1 = load_caps('booster_t1')
    assert k1['platform_id'] == 'booster_k1'
    assert k1['head']['yaw_min_rad'] == pytest.approx(-1.012)
    assert t1['platform_id'] == 'booster_t1'
    assert t1['size_class'] == 'large'

    # Bare filename resolves from installed share/config regardless of cwd; missing file raises!
    monkeypatch.chdir(tmp_path)
    slow = load_caps('booster_k1', 'platform_caps_k1_slow.yaml')
    assert slow['locomotion']['max_vx_m_s'] == pytest.approx(0.30)
    assert slow['locomotion']['max_vy_m_s'] == pytest.approx(0.10)
    assert slow['locomotion']['max_wz_rad_s'] == pytest.approx(0.50)

    with pytest.raises(FileNotFoundError):
        load_caps('booster_k1', 'does_not_exist_caps.yaml')


def test_adapter_dispatches_actions_clamps_and_enforces_valid_until():
    rclpy.init()
    try:
        stub = BoosterSdkStub()
        node = BoosterAdapterNode(sdk=stub)
        try:
            now_ns = node.get_clock().now().nanoseconds

            # 1. Valid HighLevelAction with velocity > cap, gaze > cap, mode=WALK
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
            action.mode_request = HighLevelAction.MODE_WALK

            node._on_action(action)

            apis = [c.api for c in stub.calls]
            assert apis == ['ChangeMode', 'Move', 'RotateHead']
            assert stub.calls[0].args['mode'] == 'kWalking'
            assert stub.calls[1].args == {'vx': pytest.approx(1.0), 'vy': pytest.approx(-0.3), 'vyaw': pytest.approx(1.0)}
            assert stub.calls[2].args['pitch'] == pytest.approx(-0.314)
            assert stub.calls[2].args['yaw'] == pytest.approx(1.012)

            # 1b. Kick suppresses Move() on same frame (even with velocity_valid=True)
            stub.calls.clear()
            kick_act = HighLevelAction()
            kick_act.valid_until = action.valid_until
            kick_act.velocity_valid = True
            kick_act.vx = 0.0
            kick_act.kick_type = HighLevelAction.KICK_KICK
            kick_act.kick_foot = HighLevelAction.FOOT_RIGHT
            kick_act.kick_direction_rad = 0.2
            kick_act.kick_ball_speed_m_s = 4.0
            node._on_action(kick_act)
            assert [c.api for c in stub.calls] == ['VisualKick']
            assert stub.calls[0].args['kick_type'] == 'kick'
            assert stub.calls[0].args['foot'] == 'right'
            assert node._state == PlatformStatus.STATE_KICK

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

            # 3. MODE_DAMPING accepted even when valid_until expired; repeated 20Hz calls are edge-triggered
            stub.calls.clear()
            damp = HighLevelAction()
            damp.valid_until.sec = 1
            damp.mode_request = HighLevelAction.MODE_DAMPING
            node._on_action(damp)
            assert [c.api for c in stub.calls] == ['Move', 'StopVisualKick', 'ChangeMode']
            assert stub.calls[-1].args['mode'] == 'kDamping'

            stub.calls.clear()
            for _ in range(10):
                node._on_action(damp)
            assert stub.calls == []  # Edge-triggered: zero redundant ChangeMode RPC spam!

            # 4. MODE_GETUP suppresses Move(0,0,0) + dispatches 3D GazeTarget
            stub.calls.clear()
            getup = HighLevelAction()
            getup.velocity_valid = True
            getup.vx = 0.0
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
            'msg.mode_request = HighLevelAction.MODE_WALK\n'
            'for _ in range(3):\n'
            '    pub.publish(msg)\n'
            '    rclpy.spin_once(node, timeout_sec=0.1)\n'
            'kick_msg = HighLevelAction()\n'
            'kick_msg.kick_type = HighLevelAction.KICK_KICK\n'
            'kick_msg.kick_foot = HighLevelAction.FOOT_LEFT\n'
            'kick_msg.kick_direction_rad = 0.05\n'
            'kick_msg.kick_ball_speed_m_s = 3.0\n'
            'pub.publish(kick_msg)\n'
            'rclpy.spin_once(node, timeout_sec=0.1)\n'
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

        def GetMode(self, resp):
            resp.mode = 2
            calls.append(('GetMode', ()))
            return 0

    class FakeGetModeResp:
        def __init__(self):
            self.mode = -1

    fake_sdk = SimpleNamespace(
        ChannelFactory=SimpleNamespace(Instance=lambda: FakeFactory()),
        B1LocoClient=FakeClient,
        GetModeResponse=FakeGetModeResp,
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
    client.stop_visual_kick()
    client.get_up()
    mode = client.get_mode()

    assert ('ChannelFactory.Init', (0, 'eth0')) in calls
    assert ('B1LocoClient.Init', ('k1_01',)) in calls
    assert ('ChangeMode', 2) in calls
    assert ('MoveCommand', (0.4, 0.1, -0.2)) in calls
    assert ('RotateHead', (0.2, -0.3)) in calls
    assert ('VisualKick', (True, 0)) in calls
    assert ('VisualKick', (False, 0)) in calls
    assert ('GetUp', ()) in calls
    assert mode == RobotMode.kWalking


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
    client.stop_visual_kick()
    client.get_up()

    assert len(published) == 6
    decoded = [(json.loads(m.header)['api_id'], json.loads(m.body)) for m in published]
    assert decoded == [
        (2000, {'mode': 1}),
        (2001, {'vx': 0.3, 'vy': 0.0, 'vyaw': 0.1}),
        (2004, {'pitch': 0.15, 'yaw': 0.25}),
        (2038, {'start': True, 'version': 0}),
        (2038, {'start': False, 'version': 0}),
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


def test_adapter_estop_fail_closed_gaze_gate_kick_recovery_caps_and_tf():
    rclpy.init()
    try:
        stub = BoosterSdkStub()
        node = BoosterAdapterNode(sdk=stub)
        try:
            # 1. Explicit /safety/estop=True triggers safe-stop and blocks BOTH action and direct gaze
            node._on_action(HighLevelAction(kick_type=HighLevelAction.KICK_KICK))
            stub.calls.clear()
            node._on_estop(Bool(data=True))
            assert node._estop_active is True
            assert node._state == PlatformStatus.STATE_ESTOP
            assert [c.api for c in stub.calls] == ['Move', 'StopVisualKick', 'ChangeMode']
            assert stub.calls[-1].args['mode'] == 'kDamping'

            # Direct /platform/gaze_target MUST be rejected while estopped
            stub.calls.clear()
            g = GazeTarget()
            g.mode = GazeTarget.MODE_ANGLES
            g.gaze_yaw_rad = 0.4
            g.gaze_pitch_rad = 0.2
            node._on_gaze(g)
            act = HighLevelAction()
            act.velocity_valid = True
            act.vx = 0.5
            node._on_action(act)
            assert stub.calls == []

            # Clear estop after kDamping -> STATE_DAMPING; after kPrepare -> STATE_PREPARE
            node._on_estop(Bool(data=False))
            assert node._estop_active is False
            assert node._state == PlatformStatus.STATE_DAMPING

            node._estop_mode = 'kPrepare'
            node._on_estop(Bool(data=True))
            assert node._state == PlatformStatus.STATE_ESTOP
            node._on_estop(Bool(data=False))
            assert node._state == PlatformStatus.STATE_PREPARE

            # Topic prefix helper rewrites rt/X -> /X
            node._topic_prefix = '/'
            assert node._apply_topic_prefix('rt/low_state') == '/low_state'
            assert node._apply_topic_prefix('rt/fall_down') == '/fall_down'
            node._topic_prefix = ''

            # 2. Direct gaze deduplicates embedded HighLevelAction.gaze (single writer)
            stub.calls.clear()
            node._on_gaze(g)
            assert [c.api for c in stub.calls] == ['RotateHead']
            stub.calls.clear()
            act_with_gaze = HighLevelAction()
            act_with_gaze.gaze_valid = True
            act_with_gaze.gaze = g
            node._on_action(act_with_gaze)
            assert stub.calls == []  # deduplicated within gaze_dedup_window_s

            # 3. Kick holds undisturbed on subsequent zero-vel ticks, then auto-stops & increments kicks
            stub.calls.clear()
            node._on_action(HighLevelAction(kick_type=HighLevelAction.KICK_KICK))
            assert node._state == PlatformStatus.STATE_KICK
            stub.calls.clear()
            # Subsequent 20Hz mux zero-vel tick MUST NOT send Move(0,0,0) during active kick
            node._on_action(HighLevelAction(velocity_valid=True, vx=0.0, vy=0.0, wz=0.0))
            assert stub.calls == []
            node._kick_active_since_ns -= int(2.0 * 1_000_000_000)
            node._on_timer()
            assert 'StopVisualKick' in [c.api for c in stub.calls]
            assert node._state == PlatformStatus.STATE_STAND
            assert node._kicks_completed == 1

            # 3b. Explicit non-estop mode_request is NOT deduplicated away (retries after firmware rejection)
            stub.calls.clear()
            node._on_action(HighLevelAction(mode_request=HighLevelAction.MODE_WALK))
            node._on_action(HighLevelAction(mode_request=HighLevelAction.MODE_WALK))
            assert [c.api for c in stub.calls] == ['ChangeMode', 'ChangeMode']

            # 3c. /mode_manager/state & /walk/status published for task_bt_node compatibility
            import json
            mode_msgs: list[str] = []
            walk_msgs: list[str] = []
            node._mode_state_pub = type('P', (), {'publish': lambda self, m: mode_msgs.append(m.data)})()
            node._walk_status_pub = type('P', (), {'publish': lambda self, m: walk_msgs.append(m.data)})()
            node._state = PlatformStatus.STATE_STAND
            node._velocity_active = False
            node._on_timer()
            assert json.loads(mode_msgs[-1])['mode'] == 'stand'
            ws = json.loads(walk_msgs[-1])
            assert ws['standing'] is True and ws['kicks'] == 1

            # 4. _clamp_velocity preserves 0.0 and fails closed on None (no `or 1.0` bug)
            node.caps = {
                'locomotion': {'max_vx_m_s': 0.0, 'max_vy_m_s': None, 'max_wz_rad_s': 0.5},
                'head': {'yaw_min_rad': None, 'yaw_max_rad': 0.5, 'pitch_min_rad': -0.2, 'pitch_max_rad': None},
            }
            assert node._clamp_velocity(0.8, 0.5, 1.0) == (0.0, 0.0, 0.5)
            pitch, yaw = node._clamp_head(0.1, 0.2)
            assert pitch == pytest.approx(0.1)
            assert yaw == pytest.approx(0.2)

            # 5. rt/tf and rt/tf_static normalize Booster `trunk` -> REP-105 `base_link`,
            #    and rt/odom broadcasts odom -> base_link when rt/tf omits it
            relayed_tfs: list[TFMessage] = []
            relayed_static_tfs: list[TFMessage] = []
            node._tf_pub = type('P', (), {'publish': lambda self, m: relayed_tfs.append(m)})()
            node._tf_static_pub = type('P', (), {'publish': lambda self, m: relayed_static_tfs.append(m)})()
            tf_msg = TFMessage()
            ts = TransformStamped()
            ts.header.frame_id = 'odom'
            ts.child_frame_id = 'trunk'
            tf_msg.transforms.append(ts)
            node._on_rt_tf(tf_msg)
            assert len(relayed_tfs) == 1
            assert relayed_tfs[0].transforms[0].child_frame_id == 'base_link'

            static_msg = TFMessage()
            ts_s = TransformStamped()
            ts_s.header.frame_id = 'trunk'
            ts_s.child_frame_id = 'camera_link'
            static_msg.transforms.append(ts_s)
            node._on_rt_tf_static(static_msg)
            # Merged /tf_static must contain BOTH base_link->base_footprint AND base_link->camera_link
            by_child = {t.child_frame_id: t for t in relayed_static_tfs[-1].transforms}
            assert 'base_footprint' in by_child
            assert by_child['camera_link'].header.frame_id == 'base_link'

            # Odom fallback TF broadcast when no recent rt/tf odom->base_link
            relayed_tfs.clear()
            node._last_tf_odom_to_base_ns = None
            odom = Odometry()
            odom.header.frame_id = 'odom'
            odom.pose.pose.position.x = 1.25
            node._on_rt_odom(odom)
            assert len(relayed_tfs) == 1
            assert relayed_tfs[0].transforms[0].header.frame_id == 'odom'
            assert relayed_tfs[0].transforms[0].child_frame_id == 'base_link'
            assert relayed_tfs[0].transforms[0].transform.translation.x == pytest.approx(1.25)

            # 5b. LowState fallback produces valid sensor_msgs/Imu when rt/imu/data absent
            from types import SimpleNamespace
            relayed_imus: list[Imu] = []
            node._imu_pub = type('P', (), {'publish': lambda self, m: relayed_imus.append(m)})()
            node._last_rt_imu_rx_ns = None
            node._on_low_state_msg(
                SimpleNamespace(
                    imu_state=SimpleNamespace(rpy=[0.0, 0.0, 0.0], gyro=[0.1, 0.2, 0.3], acc=[0.0, 0.0, 9.81])
                )
            )
            assert len(relayed_imus) == 1
            assert relayed_imus[0].orientation.w == pytest.approx(1.0)
            assert relayed_imus[0].angular_velocity.z == pytest.approx(0.3)
        finally:
            node.destroy_node()

        # 6. require_estop_mode='true' fails closed BEFORE any /safety/estop arrives,
        #    and MUST NOT emit ChangeMode(kDamping) while estop is still unknown (None)
        stub2 = BoosterSdkStub()
        node2 = BoosterAdapterNode(sdk=stub2)
        try:
            node2._require_estop = True
            node2._estop_received = None
            node2._estop_active = node2._is_estopped()
            assert node2._estop_active is True
            node2._on_action(HighLevelAction(velocity_valid=True, vx=0.4, mode_request=HighLevelAction.MODE_DAMPING))
            node2._on_gaze(GazeTarget(mode=GazeTarget.MODE_ANGLES, gaze_yaw_rad=0.2))
            assert stub2.calls == []
        finally:
            node2.destroy_node()
    finally:
        rclpy.shutdown()


def test_adapter_async_sdk_dispatcher_non_blocking_and_preempts_on_estop():
    import threading

    rclpy.init()
    try:
        release = threading.Event()
        started = threading.Event()
        stub = BoosterSdkStub()
        orig_move = stub.move

        def slow_move(vx, vy, vyaw):
            if abs(vx) > 0.1:
                started.set()
                release.wait(timeout=2.0)
            return orig_move(vx, vy, vyaw)

        stub.move = slow_move  # type: ignore[method-assign]
        node = BoosterAdapterNode(sdk=stub)
        # Reconfigure dispatcher to async worker mode explicitly
        from booster_platform_adapter.adapter_node import _SdkDispatcher

        node._dispatcher.close()
        node._dispatcher = _SdkDispatcher(stub, async_enabled=True)
        try:
            t0 = time.monotonic()
            node._on_action(HighLevelAction(velocity_valid=True, vx=0.5))
            # Callback returned immediately without blocking on slow_move!
            assert (time.monotonic() - t0) < 0.2
            assert started.wait(timeout=1.0)

            # Enqueue stale move + estop preemption
            node._on_action(HighLevelAction(velocity_valid=True, vx=0.8))
            node._on_estop(Bool(data=True))
            release.set()
            assert node.flush_sdk_dispatch(timeout_s=2.0)

            # Final SDK calls must end with Move(0,0,0) and ChangeMode(kDamping), NOT vx=0.8
            assert stub.calls[-2].api == 'Move'
            assert stub.calls[-2].args == {'vx': 0.0, 'vy': 0.0, 'vyaw': 0.0}
            assert stub.calls[-1].api == 'ChangeMode'
            assert stub.calls[-1].args['mode'] == 'kDamping'
        finally:
            release.set()
            node.destroy_node()
    finally:
        rclpy.shutdown()


