"""ROS 2 loopback UDP & budget-guard integration tests for RoboCupGameNode."""
from __future__ import annotations

import socket
import time

import pytest

rclpy = pytest.importorskip('rclpy')
GameCompliance = pytest.importorskip('platform_interfaces.msg').GameCompliance

from rclpy.executors import SingleThreadedExecutor
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

from gc_fixtures import US, control, team, THEM
from humanoid_robocup_game.gc_data import (
    STATE_INITIAL,
    STATE_PLAYING,
    STATE_SET,
    build_control,
    parse_status,
)
from humanoid_robocup_game.robocup_game_node import RoboCupGameNode
from humanoid_robocup_game.team_msg import TeamMessage


def _spin_for(executor: SingleThreadedExecutor, duration_s: float = 0.2) -> None:
    deadline = time.monotonic() + duration_s
    while time.monotonic() < deadline:
        executor.spin_once(timeout_sec=0.02)


def test_robocup_game_node_publishes_latched_compliance_and_gates_team_tx():
    rclpy.init()
    node = None
    harness = None
    try:
        node = RoboCupGameNode(parameter_overrides=[
            Parameter('team_number', value=US),
            Parameter('player_number', value=2),
            Parameter('enable_udp', value=False),
            Parameter('enable_team_comm', value=False),
            Parameter('gc_timeout_s', value=3.0),
        ])
        harness = rclpy.create_node('test_robocup_game_harness')
        qos = QoSProfile(
            depth=5,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        received: list[GameCompliance] = []
        harness.create_subscription(GameCompliance, '/game/compliance', received.append, qos)

        executor = SingleThreadedExecutor()
        executor.add_node(node)
        executor.add_node(harness)
        _spin_for(executor, 0.15)

        # Initial latched state must fail closed before GC connects.
        assert received
        assert not received[-1].gc_connected
        assert not received[-1].motion_allowed
        assert not received[-1].kick_allowed

        # SET -> legs and getup frozen, head allowed.
        t_now = time.monotonic()
        node.inject_control_data(control(1, STATE_SET), t_now)
        node.publish_compliance(node.gate.last_decision)
        _spin_for(executor, 0.1)
        assert received[-1].gc_connected
        assert received[-1].play_mode == GameCompliance.PLAY_MODE_SET_HOLD
        assert not received[-1].motion_allowed
        assert not received[-1].getup_allowed
        assert received[-1].head_allowed

        # PLAYING with budget -> allowed + team broadcast permitted.
        t_now = time.monotonic()
        node.inject_control_data(control(2, STATE_PLAYING, teams=(team(THEM), team(US, budget=5000))), t_now)
        node.publish_compliance(node.gate.last_decision)
        _spin_for(executor, 0.1)
        assert received[-1].play_mode == GameCompliance.PLAY_MODE_PLAYING
        assert received[-1].motion_allowed and received[-1].kick_allowed

        payload = node.maybe_send_team_message(
            TeamMessage(player_number=2, pose=(1.0, -0.5, 0.2), pose_sigma=0.1,
                        side_confidence=0.95, ball_xy=(2.0, 0.0)),
            now_s=t_now,
        )
        assert payload is not None and len(payload) == 22

        # Budget at reserve (200) -> pacer refuses outgoing team TX.
        t_now = time.monotonic()
        node.inject_control_data(control(3, STATE_PLAYING, teams=(team(THEM), team(US, budget=200))), t_now)
        assert node.maybe_send_team_message(
            TeamMessage(player_number=2, pose=(1.0, -0.5, 0.2), pose_sigma=0.1,
                        side_confidence=0.95, ball_xy=None),
            now_s=t_now + 0.5,
        ) is None
    finally:
        if node is not None:
            node.destroy_node()
        if harness is not None:
            harness.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_robocup_game_node_loopback_udp_roundtrip():
    """Verify real UDP 127.0.0.1 round-trip: fake GC -> RoboCupGameNode -> status v4 reply."""
    s_ctrl = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s_ctrl.bind(('127.0.0.1', 0))
    ctrl_port = s_ctrl.getsockname()[1]
    s_ctrl.close()

    gc_rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    gc_rx.bind(('127.0.0.1', 0))
    gc_rx.settimeout(1.5)
    status_port = gc_rx.getsockname()[1]
    gc_tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    node = None
    try:
        rclpy.init()
        node = RoboCupGameNode(parameter_overrides=[
            Parameter('team_number', value=US),
            Parameter('player_number', value=3),
            Parameter('enable_udp', value=True),
            Parameter('gc_port', value=ctrl_port),
            Parameter('gc_return_port', value=status_port),
            Parameter('gc_bind_ip', value='127.0.0.1'),
            Parameter('publish_rate_hz', value=20.0),
            Parameter('status_return_rate_hz', value=2.0),
        ])
        executor = SingleThreadedExecutor()
        executor.add_node(node)

        pkt = build_control(control(1, STATE_INITIAL))
        gc_tx.sendto(pkt, ('127.0.0.1', ctrl_port))
        _spin_for(executor, 0.7)

        assert node.gate.last_decision.gc_connected
        assert node.gate.last_decision.game_state == STATE_INITIAL

        raw_status, _ = gc_rx.recvfrom(1024)
        status = parse_status(raw_status)
        assert status.team_number == US
        assert status.player_number == 3
        assert not status.fallen
    finally:
        gc_rx.close()
        gc_tx.close()
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
