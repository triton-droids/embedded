import pytest

from gc_fixtures import THEM, US, control
from humanoid_robocup_game import gc_data as gc
from humanoid_robocup_game.game_state import GameStateTracker
from humanoid_robocup_game import referee_gate as gate
from humanoid_robocup_game.referee_gate import ComplianceDecision
from humanoid_robocup_game.team_msg import BudgetPacer


@pytest.mark.parametrize('state, overrides, expected', [
    (gc.STATE_INITIAL, {}, ComplianceDecision()),
    (gc.STATE_READY, dict(kicking_team=THEM),
     ComplianceDecision(gate.PLAY_MODE_READY_POSITIONING, motion_allowed=True, allow_team_tx=True,
                        center_circle_forbidden=True)),
    (gc.STATE_SET, {}, ComplianceDecision(gate.PLAY_MODE_SET_HOLD, getup_allowed=False, allow_team_tx=True)),
    (gc.STATE_PLAYING, {}, ComplianceDecision(gate.PLAY_MODE_PLAYING, motion_allowed=True,
                                             kick_allowed=True, allow_team_tx=True)),
    (gc.STATE_PLAYING, dict(stopped=True), ComplianceDecision(gate.PLAY_MODE_STOPPED, allow_team_tx=True)),
    (gc.STATE_PLAYING, dict(stopped=True, game_phase=gc.PHASE_TIMEOUT), ComplianceDecision()),
    (gc.STATE_PLAYING, dict(our_penalties={1: gc.PENALTY_PUSHING}, stopped=True),
     ComplianceDecision(gate.PLAY_MODE_PENALIZED, head_allowed=False)),
    (gc.STATE_PLAYING, dict(our_penalties={1: gc.PENALTY_SENT_OFF}),
     ComplianceDecision(gate.PLAY_MODE_PENALIZED, head_allowed=False, getup_allowed=False)),
    (gc.STATE_PLAYING, dict(game_phase=gc.PHASE_PENALTY_SHOOT_OUT, kicking_team=THEM),
     ComplianceDecision(gate.PLAY_MODE_PENALTY_SHOOTOUT, motion_allowed=True)),
    (gc.STATE_PLAYING, dict(game_phase=gc.PHASE_PENALTY_SHOOT_OUT, kicking_team=255),
     ComplianceDecision(gate.PLAY_MODE_PENALTY_SHOOTOUT, motion_allowed=True, kick_allowed=True)),
    (gc.STATE_PLAYING, dict(set_play=1),
     ComplianceDecision(gate.PLAY_MODE_TAKE_SETPLAY, motion_allowed=True, kick_allowed=True,
                        allow_team_tx=True)),
    (gc.STATE_PLAYING, dict(set_play=2, kicking_team=255),
     ComplianceDecision(gate.PLAY_MODE_DEFEND_SETPLAY, motion_allowed=True, allow_team_tx=True,
                        ball_standoff_radius_m=0.75)),
    (gc.STATE_PLAYING, dict(kicking_team=THEM, secondary_time=1),
     ComplianceDecision(gate.PLAY_MODE_DEFEND_KICKOFF, motion_allowed=True, allow_team_tx=True,
                        ball_standoff_radius_m=0.75, center_circle_forbidden=True)),
    (gc.STATE_FINISHED, {}, ComplianceDecision(gate.PLAY_MODE_FINISHED, head_allowed=False,
                                              getup_allowed=False)),
])
def test_permissions(state, overrides, expected):
    tr = GameStateTracker(US, 1)
    tr.update(0., control(state=state, **overrides))
    actual = gate.evaluate_compliance(tr)
    for field in ('play_mode', 'motion_allowed', 'head_allowed', 'kick_allowed', 'getup_allowed',
                  'allow_team_tx', 'ball_standoff_radius_m', 'center_circle_forbidden'):
        assert getattr(actual, field) == getattr(expected, field), field
    tr.check_timeout(4.)
    assert gate.evaluate_compliance(tr) == ComplianceDecision()


@pytest.mark.parametrize('penalty', range(1, 14))
def test_penalty_release(penalty):
    tr = GameStateTracker(US, 1)
    tr.update(0., control(0, gc.STATE_PLAYING, {1: penalty}))
    events = tr.update(1., control(1, gc.STATE_PLAYING))
    kind = {gc.PENALTY_SENT_OFF: 'sent_off',
            gc.PENALTY_MOTION_IN_SET: 'unpenalized_in_place'}.get(penalty, 'reentry')
    assert [e.kind for e in events] == [kind]


def test_frozen_gc_budget_cannot_refill():
    pacer = BudgetPacer()
    assert sum(pacer.allow(t, 12000, True, 1., 1) for t in range(12500)) == 11800
    pacer = BudgetPacer()
    assert pacer.allow(0., 201, True, 1., 1)
    assert not pacer.allow(2., 12000, True, 1., 1)


def test_unrelated_teams_packet_fails_closed():
    """A GC packet for two other teams must not crash and must stay fail-closed."""
    tr = GameStateTracker(99, 1)
    tr.update(0., control(state=gc.STATE_PLAYING))
    assert tr.our_team is None
    assert gate.evaluate_compliance(tr) == ComplianceDecision()
