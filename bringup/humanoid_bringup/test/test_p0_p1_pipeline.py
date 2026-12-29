"""Unit and end-to-end integration tests for P0 (GazeTarget) and P1 (ActionMux)."""
from __future__ import annotations

import math
import os
import subprocess
import time
from pathlib import Path

import pytest

rclpy = pytest.importorskip('rclpy')
platform_msgs = pytest.importorskip('platform_interfaces.msg')

from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import PointStamped, TwistStamped
from rclpy.clock import ClockType
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo
from std_msgs.msg import Bool, Float32, String

from humanoid_bringup.action_mux_node import (
    ActionMuxNode,
    map_kick_string,
    map_mode_request_string,
    ns_to_time,
    tighten_valid_until_ns,
    time_to_ns,
)
from humanoid_bringup.triton_head_adapter import (
    STS3215_MAX_MECH_RAD,
    TritonHeadAdapterNode,
    clamp,
    is_expired,
)

GazeTarget = platform_msgs.GazeTarget
HighLevelAction = platform_msgs.HighLevelAction
REPO_ROOT = Path(__file__).resolve().parents[3]


def _spin_for(executor: SingleThreadedExecutor, duration_s: float = 0.25) -> None:
    deadline = time.monotonic() + duration_s
    while time.monotonic() < deadline:
        executor.spin_once(timeout_sec=0.02)


# ------------------------------------------------------------------ Pure helpers
def test_action_mux_pure_helpers():
    assert tighten_valid_until_ns(0, 500) == 500
    assert tighten_valid_until_ns(300, 500) == 300
    assert tighten_valid_until_ns(900, 500) == 500

    assert map_kick_string('left_foot') == (HighLevelAction.KICK_KICK, HighLevelAction.FOOT_LEFT)
    assert map_kick_string('right_foot') == (HighLevelAction.KICK_KICK, HighLevelAction.FOOT_RIGHT)
    assert map_kick_string('pass') == (HighLevelAction.KICK_PASS, HighLevelAction.FOOT_AUTO)
    assert map_kick_string('unknown') == (HighLevelAction.KICK_NONE, HighLevelAction.FOOT_AUTO)

    assert map_mode_request_string('stand') == (
        HighLevelAction.MODE_STAND,
        (HighLevelAction.KICK_NONE, HighLevelAction.FOOT_AUTO),
    )
    assert map_mode_request_string('getup') == (
        HighLevelAction.MODE_GETUP,
        (HighLevelAction.KICK_NONE, HighLevelAction.FOOT_AUTO),
    )
    assert map_mode_request_string('kick_left') == (
        HighLevelAction.MODE_NONE,
        (HighLevelAction.KICK_KICK, HighLevelAction.FOOT_LEFT),
    )

    assert clamp(5.0, -1.0, 1.0) == 1.0
    assert clamp(float('nan'), -1.0, 1.0) == 0.0
    assert not is_expired(0, 0, 1_000_000_000)
    assert is_expired(1, 0, 2_000_000_000)
    assert not is_expired(3, 0, 2_000_000_000)


# ------------------------------------------------------------------ P0 TritonHeadAdapter
def test_triton_head_adapter_clamps_signs_and_drops_expired():
    rclpy.init()
    try:
        adapter = TritonHeadAdapterNode()
        harness = rclpy.create_node('test_triton_head_harness')
        qos = QoSProfile(
            depth=5,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        yaws: list[float] = []
        pitches: list[float] = []
        harness.create_subscription(Float32, '/head/servo_target_rad', lambda m: yaws.append(m.data), qos)
        harness.create_subscription(Float32, '/head/tilt_target_rad', lambda m: pitches.append(m.data), qos)
        pub = harness.create_publisher(GazeTarget, '/platform/gaze_target', qos)

        executor = SingleThreadedExecutor()
        executor.add_node(adapter)
        executor.add_node(harness)
        _spin_for(executor, 0.1)

        now_ns = harness.get_clock().now().nanoseconds

        # 1. Valid REP-103 GazeTarget (+0.4 rad left, +0.3 rad down -> yaw=+0.4, tilt=-0.3)
        g = GazeTarget()
        g.mode = GazeTarget.MODE_ANGLES
        g.valid_until = ns_to_time(now_ns + 1_000_000_000)
        g.gaze_yaw_rad = 0.4
        g.gaze_pitch_rad = 0.3
        pub.publish(g)
        _spin_for(executor, 0.15)
        assert len(yaws) == 1 and pytest.approx(yaws[-1], abs=1e-3) == 0.4
        assert len(pitches) == 1 and pytest.approx(pitches[-1], abs=1e-3) == -0.3

        # 2. Extreme angles clamped within configured limits and STS3215 mechanical envelope
        g2 = GazeTarget()
        g2.mode = GazeTarget.MODE_ANGLES
        g2.valid_until = ns_to_time(now_ns + 1_000_000_000)
        g2.gaze_yaw_rad = 3.0
        g2.gaze_pitch_rad = -3.0
        pub.publish(g2)
        _spin_for(executor, 0.15)
        assert abs(yaws[-1]) <= STS3215_MAX_MECH_RAD
        assert pytest.approx(yaws[-1], abs=1e-3) == 1.65
        assert pytest.approx(pitches[-1], abs=1e-3) == 0.75

        # 3. Expired GazeTarget must be dropped without publishing
        before_y = len(yaws)
        g_exp = GazeTarget()
        g_exp.mode = GazeTarget.MODE_ANGLES
        g_exp.valid_until = ns_to_time(max(1, now_ns - 500_000_000))
        g_exp.gaze_yaw_rad = -0.2
        g_exp.gaze_pitch_rad = 0.1
        pub.publish(g_exp)
        _spin_for(executor, 0.15)
        assert len(yaws) == before_y
        assert adapter.dropped_expired >= 1

        # 4. Non-finite (NaN) GazeTarget must be dropped instead of snapping head to 0.0
        g_nan = GazeTarget()
        g_nan.mode = GazeTarget.MODE_ANGLES
        g_nan.valid_until = ns_to_time(now_ns + 1_000_000_000)
        g_nan.gaze_pitch_rad = 0.1
        rosidl_blocks_nan = False
        try:
            g_nan.gaze_yaw_rad = float('nan')
        except AssertionError:
            # ROS 2 Humble rosidl Python setters reject NaN in debug mode.
            rosidl_blocks_nan = True
        if rosidl_blocks_nan:
            from types import SimpleNamespace
            stub_nan = SimpleNamespace(
                mode=GazeTarget.MODE_ANGLES,
                valid_until=g_nan.valid_until,
                gaze_yaw_rad=float('nan'),
                gaze_pitch_rad=0.1,
            )
            adapter._on_gaze(stub_nan)
        else:
            pub.publish(g_nan)
            _spin_for(executor, 0.15)
        assert len(yaws) == before_y
        assert adapter.dropped_invalid >= 1

        executor.shutdown()
        harness.destroy_node()
        adapter.destroy_node()
    finally:
        if rclpy.ok():
            rclpy.shutdown()


# ------------------------------------------------------------------ P1 ActionMuxNode
def test_action_mux_aggregates_tightens_and_fails_closed():
    rclpy.init()
    try:
        mux = ActionMuxNode()
        mux._ros_now_ns = mux._now_ns  # one time base for the deadlines checked below
        t0 = mux._now_ns()

        # 0. Before any /safety/estop message arrives, mux MUST fail closed with zero vel
        #    and MODE_NONE (must NOT force MODE_DAMPING on a standing robot at startup!)
        tw_init = TwistStamped()
        tw_init.twist.linear.x = 0.30
        mux._on_cmd_vel(tw_init)
        mux._cmd_vel_rx_ns = t0
        mux._on_kick(String(data='left_foot'))
        a_uninit = mux.build_action(now_ns=t0)
        assert a_uninit.vx == 0.0 and a_uninit.vy == 0.0 and a_uninit.wz == 0.0
        assert a_uninit.gaze_valid is False
        assert a_uninit.kick_type == HighLevelAction.KICK_NONE
        assert a_uninit.mode_request == HighLevelAction.MODE_NONE

        # Clear estop explicitly -> normal operation unlocks
        mux._on_estop(Bool(data=False))
        mux._cmd_vel = None

        # 1. Stale / absent cmd_vel -> fail-closed zero velocity
        a0 = mux.build_action(now_ns=t0)
        assert a0.velocity_valid is True
        assert a0.vx == 0.0 and a0.vy == 0.0 and a0.wz == 0.0
        assert a0.gaze_valid is False
        assert a0.mode_request == HighLevelAction.MODE_NONE

        # 2. Fresh cmd_vel + GazeTarget with LOOSER valid_until -> tightened to mux deadline
        tw = TwistStamped()
        tw.twist.linear.x = 0.35
        tw.twist.linear.y = -0.05
        tw.twist.angular.z = 0.20
        mux._on_cmd_vel(tw)
        mux._cmd_vel_rx_ns = t0

        g = GazeTarget()
        g.mode = GazeTarget.MODE_ANGLES
        g.gaze_yaw_rad = 0.25
        g.gaze_pitch_rad = 0.15
        g.valid_until = ns_to_time(t0 + 2_000_000_000)  # looser than 0.25s mux lifetime
        mux._on_gaze(g)
        mux._gaze_rx_ns = t0

        mux._on_kick(String(data='right_foot'))
        mux._pending_kick_rx_ns = t0
        mux._on_mode_req(String(data='walk'))
        mux._pending_mode_rx_ns = t0

        a1 = mux.build_action(now_ns=t0)
        assert pytest.approx(a1.vx, abs=1e-4) == 0.35
        assert pytest.approx(a1.vy, abs=1e-4) == -0.05
        assert pytest.approx(a1.wz, abs=1e-4) == 0.20
        assert a1.gaze_valid is True
        assert pytest.approx(a1.gaze.gaze_yaw_rad, abs=1e-4) == 0.25
        assert pytest.approx(a1.gaze.gaze_pitch_rad, abs=1e-4) == 0.15
        assert time_to_ns(a1.gaze.valid_until) == time_to_ns(a1.valid_until)
        assert a1.kick_type == HighLevelAction.KICK_KICK
        assert a1.kick_foot == HighLevelAction.FOOT_RIGHT
        assert a1.mode_request == HighLevelAction.MODE_WALK

        # One-shot kick and mode request consumed on next tick
        a1_next = mux.build_action(now_ns=t0 + 50_000_000)
        assert a1_next.kick_type == HighLevelAction.KICK_NONE
        assert a1_next.mode_request == HighLevelAction.MODE_NONE

        # 3. Tighter upstream GazeTarget valid_until MUST NOT be extended
        g_tight = GazeTarget()
        g_tight.mode = GazeTarget.MODE_ANGLES
        g_tight.gaze_yaw_rad = -0.1
        g_tight.valid_until = ns_to_time(t0 + 80_000_000)  # tighter than 250ms
        mux._on_gaze(g_tight)
        mux._gaze_rx_ns = t0
        a2 = mux.build_action(now_ns=t0)
        assert time_to_ns(a2.gaze.valid_until) == t0 + 80_000_000
        assert time_to_ns(a2.gaze.valid_until) < time_to_ns(a2.valid_until)

        # 4. Fallback /task_bt/head_yaw_rad used when GazeTarget expires
        mux._on_fallback_yaw(Float32(data=-0.42))
        mux._fallback_yaw_rx_ns = t0 + 200_000_000
        a3 = mux.build_action(now_ns=t0 + 200_000_000)  # g_tight expired at t0 + 80ms
        assert a3.gaze_valid is True
        assert pytest.approx(a3.gaze.gaze_yaw_rad, abs=1e-4) == -0.42
        assert a3.gaze.gaze_pitch_rad == 0.0

        # 5. Stale cmd_vel fails closed to zero
        a_stale = mux.build_action(now_ns=t0 + 1_000_000_000)
        assert a_stale.vx == 0.0 and a_stale.vy == 0.0 and a_stale.wz == 0.0

        # 6. Latched estop overrides everything -> zero vel + MODE_DAMPING
        mux._on_cmd_vel(tw)
        mux._cmd_vel_rx_ns = t0
        mux._on_kick(String(data='left_foot'))
        mux._on_estop(Bool(data=True))
        a_estop = mux.build_action(now_ns=t0)
        assert a_estop.vx == 0.0 and a_estop.vy == 0.0 and a_estop.wz == 0.0
        assert a_estop.gaze_valid is False
        assert a_estop.kick_type == HighLevelAction.KICK_NONE
        assert a_estop.mode_request == HighLevelAction.MODE_DAMPING

        mux.destroy_node()
    finally:
        if rclpy.ok():
            rclpy.shutdown()


def test_action_mux_ages_ignore_system_clock_jumps():
    rclpy.init()
    try:
        mux = ActionMuxNode()
        assert mux._timer.clock.clock_type == ClockType.STEADY_TIME
        mux._on_estop(Bool(data=False))
        ros_now, steady_now = mux._ros_now_ns, mux._now_ns
        tw = TwistStamped()
        tw.twist.linear.x = 0.2
        for jump_s in (-3.0, 3.0):
            mux._on_cmd_vel(tw)
            mux._ros_now_ns = lambda: ros_now() + int(jump_s * 1e9)
            assert mux.build_action().vx == pytest.approx(0.2), 'fresh stays fresh'
            mux._now_ns = lambda: steady_now() + 400_000_000
            action = mux.build_action()
            assert action.vx == 0.0, 'stale turns stale'
            assert abs(time_to_ns(action.header.stamp) - mux._ros_now_ns()) < 100_000_000
            mux._ros_now_ns, mux._now_ns = ros_now, steady_now
        mux.destroy_node()
    finally:
        if rclpy.ok():
            rclpy.shutdown()


def _fall_status(active: bool, healthy: bool) -> DiagnosticArray:
    values = [KeyValue(key='active', value=str(active)), KeyValue(key='healthy', value=str(healthy))]
    return DiagnosticArray(status=[DiagnosticStatus(name='humanoid_safety/fall_detection', values=values)])


def test_action_mux_keeps_the_robot_up_in_an_estop_until_it_falls():
    rclpy.init(args=['--ros-args', '-p', 'estop_damping:=on_fall'])
    try:
        mux = ActionMuxNode()

        def mode():
            action = mux.build_action()
            assert action.velocity_valid and (action.vx, action.vy, action.wz) == (0.0, 0.0, 0.0)
            return action.mode_request

        fallen = platform_msgs.PlatformStatus(fallen=True)
        for fall in (lambda: mux._on_safety_status(_fall_status(True, True)),
                     lambda: mux._on_platform_status(fallen),
                     lambda: mux._on_mode_req(String(data='damping')),
                     lambda: mux._on_mode_req(String(data='disable'))):
            mux._on_estop(Bool(data=True))
            mux._on_safety_status(_fall_status(True, False))  # Invalid orientation: no fall seen.
            mux._on_mode_req(String(data='walk'))
            assert mode() == mode() == HighLevelAction.MODE_NONE
            fall()
            assert mode() == HighLevelAction.MODE_DAMPING
            mux._on_safety_status(_fall_status(False, True))
            mux._on_platform_status(platform_msgs.PlatformStatus())
            assert mode() == HighLevelAction.MODE_DAMPING, 'limp until the estop is released'
            mux._on_estop(Bool(data=False))
            assert mode() == HighLevelAction.MODE_NONE
        mux.destroy_node()
    finally:
        if rclpy.ok():
            rclpy.shutdown()


# ------------------------------------------------------------------ Live E2E: gaze_tracker_node -> action_mux_node -> booster_adapter_node
def test_e2e_gaze_tracker_to_action_mux_to_booster_adapter():
    gaze_bin = Path(os.environ.get('GAZE_TRACKER_BIN', REPO_ROOT / 'install' / 'humanoid_vision' / 'lib'
                                   / 'humanoid_vision' / 'gaze_tracker_node'))
    if not gaze_bin.is_file():
        pytest.skip(f'gaze_tracker_node binary not built yet: {gaze_bin}')
    booster_mod = pytest.importorskip('booster_platform_adapter.adapter_node')
    stub_mod = pytest.importorskip('booster_sdk_client.sdk_stub')
    BoosterAdapterNode = booster_mod.BoosterAdapterNode
    BoosterSdkStub = stub_mod.BoosterSdkStub

    env = dict(os.environ)
    env['ROS_DOMAIN_ID'] = '97'
    env['ROS_LOCALHOST_ONLY'] = '1'
    os.environ['ROS_DOMAIN_ID'] = '97'
    os.environ['ROS_LOCALHOST_ONLY'] = '1'

    proc = subprocess.Popen(
        [
            str(gaze_bin),
            '--ros-args',
            '-p', 'target_topic:=/ball_chase/head_target',
            '-p', 'camera_info_topic:=/camera/camera/color/camera_info',
            '-p', 'gaze_topic:=/platform/gaze_target',
            '-p', 'vor_yaw_gain:=0.0',
            '-p', 'vor_pitch_gain:=0.0',
            '-p', 'target_timeout_s:=1.0',
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    rclpy.init()
    try:
        stub = BoosterSdkStub()
        mux = ActionMuxNode()
        adapter = BoosterAdapterNode(sdk=stub)
        harness = rclpy.create_node('test_p0_p1_e2e_harness')
        qos_cmd = QoSProfile(
            depth=5,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        qos_sensor = QoSProfile(
            depth=5,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        qos_estop = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        info_pub = harness.create_publisher(CameraInfo, '/camera/camera/color/camera_info', qos_sensor)
        tgt_pub = harness.create_publisher(PointStamped, '/ball_chase/head_target', qos_sensor)
        vel_pub = harness.create_publisher(TwistStamped, '/ball_chase/cmd_vel', qos_cmd)
        kick_pub = harness.create_publisher(String, '/walk/kick', qos_cmd)
        estop_pub = harness.create_publisher(Bool, '/safety/estop', qos_estop)
        estop_pub.publish(Bool(data=False))

        executor = SingleThreadedExecutor()
        executor.add_node(mux)
        executor.add_node(adapter)
        executor.add_node(harness)

        info = CameraInfo()
        info.header.frame_id = 'camera_color_optical_frame'
        info.width = 640
        info.height = 480
        info.k = [600.0, 0.0, 320.0, 0.0, 600.0, 240.0, 0.0, 0.0, 1.0]

        deadline = time.monotonic() + 3.0
        kick_sent = False
        while time.monotonic() < deadline:
            now_msg = harness.get_clock().now().to_msg()
            info.header.stamp = now_msg
            info_pub.publish(info)

            pt = PointStamped()
            pt.header.stamp = now_msg
            pt.header.frame_id = 'camera_color_optical_frame'
            # Target to the right (+u) and below (+v) center -> REP-103 yaw < 0, pitch > 0
            pt.point.x = 500.0
            pt.point.y = 360.0
            tgt_pub.publish(pt)

            tw = TwistStamped()
            tw.header.stamp = now_msg
            tw.header.frame_id = 'base_footprint'
            tw.twist.linear.x = 0.25
            tw.twist.angular.z = -0.10
            vel_pub.publish(tw)

            if not kick_sent and time.monotonic() > deadline - 2.0:
                kick_pub.publish(String(data='left_foot'))
                kick_sent = True

            executor.spin_once(timeout_sec=0.02)
            moves = [c for c in stub.calls if c.api == 'Move' and abs(c.args.get('vx', 0.0) - 0.25) < 1e-3]
            heads = [c for c in stub.calls if c.api == 'RotateHead' and c.args.get('yaw', 0.0) < -0.02 and c.args.get('pitch', 0.0) > 0.02]
            kicks = [c for c in stub.calls if 'VisualKick' in c.api]
            if moves and heads and kicks:
                break

        moves = [c for c in stub.calls if c.api == 'Move' and abs(c.args.get('vx', 0.0) - 0.25) < 1e-3]
        heads = [c for c in stub.calls if c.api == 'RotateHead']
        kicks = [c for c in stub.calls if 'VisualKick' in c.api]
        assert moves, stub.calls[-10:]
        assert heads, stub.calls[-10:]
        # Verify REP-103 sign end-to-end: right of center -> yaw < 0, below center -> pitch > 0
        assert heads[-1].args['yaw'] < -0.02, heads[-1]
        assert heads[-1].args['pitch'] > 0.02, heads[-1]
        assert kicks, stub.calls[-10:]

        executor.shutdown()
        harness.destroy_node()
        adapter.destroy_node()
        mux.destroy_node()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()
        if rclpy.ok():
            rclpy.shutdown()


# ------------------------------------------------------------------ gaze_tracker_node with a slow detector
def test_gaze_delay_compensation_settles_on_a_still_target():
    """Images every 0.5 s, reported 0.6 s late: with compensation the head settles without swinging past."""
    gaze_bin = Path(os.environ.get('GAZE_TRACKER_BIN', REPO_ROOT / 'install' / 'humanoid_vision' / 'lib'
                                   / 'humanoid_vision' / 'gaze_tracker_node'))
    if not gaze_bin.is_file():
        pytest.skip(f'gaze_tracker_node binary not built yet: {gaze_bin}')
    if b'delay_compensation_s' not in gaze_bin.read_bytes():
        pytest.skip('gaze_tracker_node was built before delay_compensation_s')
    env = {**os.environ, 'ROS_DOMAIN_ID': '96', 'ROS_LOCALHOST_ONLY': '1'}
    os.environ.update(ROS_DOMAIN_ID='96', ROS_LOCALHOST_ONLY='1')
    params = {'vor_yaw_gain': 0.0, 'vor_pitch_gain': 0.0, 'target_timeout_s': 2.0, 'kp_yaw': 1.0,
              'max_yaw_speed_rad_s': 0.5, 'delay_compensation_s': 0.0}
    proc = subprocess.Popen([str(gaze_bin), '--ros-args'] + [
        a for k, v in params.items() for a in ('-p', f'{k}:={v}')], env=env)
    rclpy.init()
    try:
        node = rclpy.create_node('test_gaze_delay')
        qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        info_pub = node.create_publisher(CameraInfo, '/camera/camera/color/camera_info', qos)
        target_pub = node.create_publisher(PointStamped, '/ball_chase/head_target', qos)
        yaw = [0.0]
        node.create_subscription(GazeTarget, '/platform/gaze_target',
                                 lambda m: yaw.__setitem__(0, m.gaze_yaw_rad), qos)
        info = CameraInfo(width=640, height=480)
        info.header.frame_id = 'cam'
        info.k = [400.0, 0.0, 320.0, 0.0, 400.0, 240.0, 0.0, 0.0, 1.0]
        deadline = time.monotonic() + 5.0
        while info_pub.get_subscription_count() == 0 or target_pub.get_subscription_count() == 0:
            assert time.monotonic() < deadline, 'gaze_tracker_node did not start'
            rclpy.spin_once(node, timeout_sec=0.02)
        ball, late, seen, peak = 0.5, [], 0.0, 0.0
        start = time.monotonic()
        while (t := time.monotonic() - start) < 7.0:
            rclpy.spin_once(node, timeout_sec=0.01)
            peak = max(peak, yaw[0])
            if t >= seen:
                seen += 0.5
                info_pub.publish(info)
                msg = PointStamped()
                msg.header.frame_id = 'cam'
                msg.header.stamp = node.get_clock().now().to_msg()
                msg.point.x, msg.point.y = 320.0 - 400.0 * math.tan(ball - yaw[0]), 240.0
                late.append((t + 0.6, msg))
            while late and late[0][0] <= t:
                target_pub.publish(late.pop(0)[1])
        assert yaw[0] == pytest.approx(ball, abs=0.04)
        assert peak < 1.1 * ball
        node.destroy_node()
    finally:
        rclpy.shutdown()
        proc.terminate()
        proc.wait(timeout=5)
