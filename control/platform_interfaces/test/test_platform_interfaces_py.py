"""Python binding tests for platform_interfaces ROS 2 messages."""
from __future__ import annotations

import pytest


def test_platform_interfaces_python_messages():
    GazeTarget = pytest.importorskip('platform_interfaces.msg').GazeTarget
    from platform_interfaces.msg import HighLevelAction, PlatformStatus

    gaze = GazeTarget()
    gaze.header.frame_id = 'base_link'
    gaze.mode = GazeTarget.MODE_ANGLES
    gaze.gaze_yaw_rad = 0.3
    gaze.gaze_pitch_rad = 0.1
    assert gaze.mode == 1
    assert pytest.approx(gaze.gaze_yaw_rad, abs=1e-6) == 0.3

    action = HighLevelAction()
    action.header.frame_id = 'base_footprint'
    action.valid_until.sec = 42
    action.velocity_valid = True
    action.vx = 0.25
    action.vy = 0.0
    action.wz = -0.2
    action.gaze_valid = True
    action.gaze = gaze
    action.kick_type = HighLevelAction.KICK_PASS
    action.kick_foot = HighLevelAction.FOOT_LEFT
    action.kick_direction_rad = 0.1
    action.kick_ball_speed_m_s = 2.0
    action.mode_request = HighLevelAction.MODE_GETUP

    assert action.valid_until.sec == 42
    assert action.gaze.mode == GazeTarget.MODE_ANGLES
    assert action.kick_type == HighLevelAction.KICK_PASS
    assert action.kick_foot == HighLevelAction.FOOT_LEFT
    assert action.mode_request == HighLevelAction.MODE_GETUP

    status = PlatformStatus()
    status.platform_name = 'triton'
    status.state = PlatformStatus.STATE_WALK
    status.fallen = False
    status.ready_for_commands = True
    status.estop_active = False
    status.battery_percentage = -1.0
    assert status.platform_name == 'triton'
    assert status.state == PlatformStatus.STATE_WALK
    assert status.ready_for_commands is True


def test_game_compliance():
    from platform_interfaces.msg import GameCompliance as Game

    msg = Game(game_state=Game.STATE_SET, play_mode=Game.PLAY_MODE_SET_HOLD)
    assert msg.game_state == msg.play_mode == 2
    assert not any((msg.motion_allowed, msg.kick_allowed, msg.head_allowed,
                    msg.getup_allowed, msg.allow_team_tx))
    assert msg.valid_until.sec == msg.loc_reset_event == 0
    assert Game.SET_PLAY_CORNER_KICK == 6
    assert Game.LOC_RESET_PENALTY_REENTRY == 2
