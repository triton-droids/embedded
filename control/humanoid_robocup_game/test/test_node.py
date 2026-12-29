import pytest
from gc_fixtures import US, control

rclpy = pytest.importorskip('rclpy')
from rclpy.clock import ClockType
from rclpy.parameter import Parameter
from platform_interfaces.msg import GameCompliance as Game
from humanoid_robocup_game.robocup_game_node import RoboCupGameNode


def test_injection_and_reset_consumption():
    rclpy.init()
    node = RoboCupGameNode(parameter_overrides=[
        Parameter('enable_udp', value=False), Parameter('team_number', value=US),
        Parameter('status_return_rate_hz', value=8.)])
    try:
        assert node._gc_link is node._team_link is None
        assert node.publish_timer.clock.clock_type == ClockType.STEADY_TIME
        assert node.return_timer.timer_period_ns == 500_000_000
        assert node.build_compliance(0.).game_state == Game.STATE_UNKNOWN
        for i, (state, penalty, reset) in enumerate([
            (Game.STATE_INITIAL, 0, Game.LOC_RESET_INITIAL),
            (Game.STATE_INITIAL, 6, Game.LOC_RESET_NONE),
            (Game.STATE_INITIAL, 0, Game.LOC_RESET_INITIAL),
            (Game.STATE_PLAYING, 10, Game.LOC_RESET_NONE),
            (Game.STATE_PLAYING, 0, Game.LOC_RESET_PENALTY_REENTRY),
        ]):
            node.inject_control_data(control(i, state, {1: penalty}), i)
            msg = node.build_compliance(i)
            assert msg.gc_connected and msg.is_goalkeeper and msg.message_budget == 12000
            assert msg.penalty_code == penalty and msg.loc_reset_event == reset
            assert node.build_compliance(i).loc_reset_event == Game.LOC_RESET_NONE
        assert msg.motion_allowed and msg.kick_allowed
        assert msg.valid_until != msg.header.stamp
        assert not node.build_compliance(8.).motion_allowed
        node._on_tick()
    finally:
        node.destroy_node()
        rclpy.shutdown()
