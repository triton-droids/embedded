"""Unit & ROS 2 integration tests for ActionMuxNode GameCompliance gating."""
from __future__ import annotations

import time

import pytest

rclpy = pytest.importorskip('rclpy')
platform_msgs = pytest.importorskip('platform_interfaces.msg')

from geometry_msgs.msg import TwistStamped
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool, String

from humanoid_bringup.action_mux_node import ActionMuxNode, ns_to_time, time_to_ns

GameCompliance = platform_msgs.GameCompliance
GazeTarget = platform_msgs.GazeTarget
HighLevelAction = platform_msgs.HighLevelAction


def _spin_for(executor: SingleThreadedExecutor, duration_s: float = 0.15) -> None:
    deadline = time.monotonic() + duration_s
    while time.monotonic() < deadline:
        executor.spin_once(timeout_sec=0.02)


def _fresh_compliance(
    ros_now_ns: int,
    *,
    lifetime_ns: int = 1_000_000_000,
    motion_allowed: bool = True,
    head_allowed: bool = True,
    kick_allowed: bool = True,
    getup_allowed: bool = True,
    play_mode: int = GameCompliance.PLAY_MODE_PLAYING,
) -> GameCompliance:
    msg = GameCompliance()
    msg.header.stamp = ns_to_time(ros_now_ns)
    msg.valid_until = ns_to_time(ros_now_ns + lifetime_ns)
    msg.gc_connected = True
    msg.play_mode = play_mode
    msg.motion_allowed = motion_allowed
    msg.head_allowed = head_allowed
    msg.kick_allowed = kick_allowed
    msg.getup_allowed = getup_allowed
    return msg


def test_action_mux_game_compliance_disabled_by_default():
    """Default ActionMuxNode behavior must stay completely unchanged when disabled."""
    rclpy.init()
    mux = None
    try:
        mux = ActionMuxNode()
        assert mux._game_enabled is False
        mux._on_estop(Bool(data=False))

        tw = TwistStamped()
        tw.twist.linear.x = 0.4
        mux._on_cmd_vel(tw)
        mux._on_kick(String(data='right_foot'))

        action = mux.build_action()
        assert action.vx == pytest.approx(0.4)
        assert action.kick_type == HighLevelAction.KICK_KICK
    finally:
        if mux is not None:
            mux.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_action_mux_compliance_priority_and_fail_closed():
    """Verify strict priority: E-Stop > GameCompliance (fail-closed) > play commands."""
    mux = None
    harness = None
    try:
        rclpy.init(args=[
            '--ros-args',
            '-p', 'enable_game_compliance:=true',
            '-p', 'game_compliance_timeout_s:=1.0',
            '-p', 'require_estop_signal:=true',
        ])
        mux = ActionMuxNode()
        harness = rclpy.create_node('test_game_compliance_mux_harness')

        qos_latched = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        estop_pub = harness.create_publisher(Bool, '/safety/estop', qos_latched)
        comp_pub = harness.create_publisher(GameCompliance, '/game/compliance', qos_latched)

        executor = SingleThreadedExecutor()
        executor.add_node(mux)
        executor.add_node(harness)

        # Release E-Stop, but publish NO GameCompliance yet -> must fail closed!
        estop_pub.publish(Bool(data=False))
        _spin_for(executor, 0.12)

        tw = TwistStamped()
        tw.twist.linear.x = 0.5
        tw.twist.angular.z = 0.3
        gaze = GazeTarget()
        gaze.mode = GazeTarget.MODE_ANGLES
        gaze.gaze_yaw_rad = 0.4
        mux._on_cmd_vel(tw)
        mux._on_gaze(gaze)
        mux._on_kick(String(data='left_foot'))
        mux._on_mode_req(String(data='walk'))

        a_missing = mux.build_action()
        assert a_missing.vx == 0.0 and a_missing.vy == 0.0 and a_missing.wz == 0.0
        assert a_missing.kick_type == HighLevelAction.KICK_NONE
        assert a_missing.gaze_valid is False
        assert a_missing.mode_request == HighLevelAction.MODE_NONE

        # SET_HOLD: motion/kick/getup blocked, head gaze ALLOWED!
        now_ros = harness.get_clock().now().nanoseconds
        comp_pub.publish(_fresh_compliance(
            now_ros,
            motion_allowed=False,
            head_allowed=True,
            kick_allowed=False,
            getup_allowed=False,
            play_mode=GameCompliance.PLAY_MODE_SET_HOLD,
        ))
        _spin_for(executor, 0.12)

        mux._on_cmd_vel(tw)
        mux._on_gaze(gaze)
        mux._on_kick(String(data='left_foot'))
        mux._on_mode_req(String(data='getup'))
        a_set = mux.build_action()
        assert a_set.vx == 0.0 and a_set.wz == 0.0
        assert a_set.kick_type == HighLevelAction.KICK_NONE
        assert a_set.mode_request == HighLevelAction.MODE_NONE
        assert a_set.gaze_valid is True and a_set.gaze.gaze_yaw_rad == pytest.approx(0.4)

        # PLAYING: motion, kick, gaze, getup all pass through + valid_until tightened.
        now_ros = harness.get_clock().now().nanoseconds
        short_life = 100_000_000  # 0.10 s < default 0.25 s action_lifetime_s
        comp_pub.publish(_fresh_compliance(now_ros, lifetime_ns=short_life))
        _spin_for(executor, 0.05)

        mux._on_cmd_vel(tw)
        mux._on_gaze(gaze)
        mux._on_kick(String(data='right_foot'))
        a_play = mux.build_action()
        assert a_play.vx == pytest.approx(0.5)
        assert a_play.wz == pytest.approx(0.3)
        assert a_play.kick_type == HighLevelAction.KICK_KICK
        assert a_play.gaze_valid is True
        assert time_to_ns(a_play.valid_until) <= now_ros + short_life

        # E-Stop MUST override PLAYING compliance!
        estop_pub.publish(Bool(data=True))
        _spin_for(executor, 0.12)
        mux._on_cmd_vel(tw)
        mux._on_gaze(gaze)
        a_estop = mux.build_action()
        assert a_estop.vx == 0.0 and a_estop.wz == 0.0
        assert a_estop.gaze_valid is False
        assert a_estop.mode_request == HighLevelAction.MODE_DAMPING

        # Stale compliance (steady clock past timeout) fails closed even after E-Stop clears.
        estop_pub.publish(Bool(data=False))
        _spin_for(executor, 0.1)
        mux._on_cmd_vel(tw)
        future_steady_ns = mux._now_ns() + 2_000_000_000
        a_stale = mux.build_action(now_ns=future_steady_ns)
        assert a_stale.vx == 0.0 and a_stale.wz == 0.0
        assert a_stale.gaze_valid is False
    finally:
        if mux is not None:
            mux.destroy_node()
        if harness is not None:
            harness.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


@pytest.fixture
def gated_mux():
    rclpy.init(args=['--ros-args', '-p', 'enable_game_compliance:=true'])
    mux = ActionMuxNode()
    mux._on_estop(Bool(data=False))
    try:
        yield mux
    finally:
        mux.destroy_node()
        rclpy.shutdown()


def request_action(mux, mode):
    twist = TwistStamped()
    twist.twist.linear.x, twist.twist.linear.y, twist.twist.angular.z = 0.5, -0.2, 0.3
    mux._on_cmd_vel(twist)
    mux._on_gaze(GazeTarget(mode=GazeTarget.MODE_ANGLES))
    mux._on_kick(String(data='right'))
    mux._on_mode_req(String(data=mode))
    return mux.build_action()


@pytest.mark.parametrize('mode, motion, head, getup', [
    (GameCompliance.PLAY_MODE_SET_HOLD, False, True, False),
    (GameCompliance.PLAY_MODE_PENALIZED, False, False, True),
    (GameCompliance.PLAY_MODE_STOPPED, False, True, True),
    (GameCompliance.PLAY_MODE_FINISHED, False, False, False),
    (GameCompliance.PLAY_MODE_DEFEND_SETPLAY, True, True, True),
    (GameCompliance.PLAY_MODE_DEFEND_KICKOFF, True, True, True),
])
def test_referee_channels(gated_mux, mode, motion, head, getup):
    mux = gated_mux
    mux._on_game_compliance(_fresh_compliance(
        mux._ros_now_ns(), play_mode=mode, motion_allowed=motion, head_allowed=head,
        kick_allowed=False, getup_allowed=getup))
    action = request_action(mux, 'walk')
    assert (action.vx, action.vy, action.wz) == pytest.approx(
        (0.5, -0.2, 0.3) if motion else (0., 0., 0.))
    assert action.mode_request == (action.MODE_WALK if motion else action.MODE_NONE)
    assert action.gaze_valid == head
    assert (action.kick_type, action.kick_foot) == (action.KICK_NONE, action.FOOT_AUTO)
    action = request_action(mux, 'getup')
    assert action.mode_request == (action.MODE_GETUP if getup else action.MODE_NONE)


@pytest.mark.parametrize('state', ['missing', 'expired', 'stale'])
def test_invalid_permission_with_fresh_commands(gated_mux, state):
    mux = gated_mux
    if state != 'missing':
        mux._on_game_compliance(_fresh_compliance(
            mux._ros_now_ns(), lifetime_ns=-1 if state == 'expired' else 10_000_000_000))
    if state == 'stale':
        mux._game_rx_ns -= 2_000_000_000
    for mode in ('walk', 'getup', 'stand', 'prepare', 'disable', 'damping'):
        a = request_action(mux, mode)
        assert (a.vx, a.vy, a.wz) == (0., 0., 0.)
        assert a.kick_type == a.KICK_NONE and a.kick_foot == a.FOOT_AUTO
        assert a.mode_request == (a.MODE_NONE if mode in ('walk', 'getup')
                                  else getattr(a, 'MODE_' + mode.upper()))
    mux._on_game_compliance(_fresh_compliance(mux._ros_now_ns()))
    assert mux.build_action().kick_type == HighLevelAction.KICK_NONE
    mux._on_estop(Bool(data=True))
    a = request_action(mux, 'walk')
    assert a.mode_request == a.MODE_DAMPING and not a.gaze_valid
    assert not a.vx and a.kick_type == a.KICK_NONE
