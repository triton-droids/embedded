"""HSL referee policy evaluated from a single tracker snapshot, without ROS or I/O."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Iterable

from .game_state import GameEvent, GameStateTracker
from . import gc_data as gc

# Constants matching platform_interfaces/msg/GameCompliance.msg verbatim.
STATE_UNKNOWN = 255

PLAY_MODE_STANDBY = 0
PLAY_MODE_READY_POSITIONING = 1
PLAY_MODE_SET_HOLD = 2
PLAY_MODE_PLAYING = 3
PLAY_MODE_DEFEND_KICKOFF = 4
PLAY_MODE_DEFEND_SETPLAY = 5
PLAY_MODE_TAKE_SETPLAY = 6
PLAY_MODE_PENALIZED = 7
PLAY_MODE_STOPPED = 8
PLAY_MODE_FINISHED = 9
PLAY_MODE_PENALTY_SHOOTOUT = 10

LOC_RESET_NONE = 0
LOC_RESET_INITIAL = 1
LOC_RESET_PENALTY_REENTRY = 2


@dataclass(frozen=True)
class ComplianceConfig:
    """Policy thresholds for RoboCup HSL compliance gating."""

    fail_closed_on_gc_lost: bool = True
    ball_standoff_radius_m: float = 0.75

    def __post_init__(self):
        if not math.isfinite(self.ball_standoff_radius_m) or self.ball_standoff_radius_m < 0:
            raise ValueError("ball_standoff_radius_m must be finite and nonnegative")


@dataclass(frozen=True)
class ComplianceDecision:
    """Raw match data plus permissions. Defaults are the disconnected standby state."""

    play_mode: int = PLAY_MODE_STANDBY
    motion_allowed: bool = False
    head_allowed: bool = True
    kick_allowed: bool = False
    getup_allowed: bool = True
    allow_team_tx: bool = False
    ball_standoff_radius_m: float = 0.0
    center_circle_forbidden: bool = False
    loc_reset_event: int = LOC_RESET_NONE
    gc_connected: bool = False
    game_state: int = STATE_UNKNOWN
    game_phase: int = gc.PHASE_NORMAL
    set_play: int = gc.SET_PLAY_NONE
    stopped: bool = False
    penalized: bool = False
    penalty_code: int = gc.PENALTY_NONE
    secs_till_unpenalised: int = 0
    kicking_team_known: bool = False
    our_kick: bool = False
    secs_remaining: int = 0
    secondary_time: int = 0
    is_goalkeeper: bool = False
    message_budget: int = 0


def extract_loc_reset_event(events: Iterable[GameEvent]) -> int:
    """Translate GameStateTracker events into a localization reset directive.

    If multiple reset events occur in the same update, penalty re-entry takes
    precedence only when no full Initial reset was emitted.
    """
    reset = LOC_RESET_NONE
    for ev in events:
        if ev.kind in ('initial', 'replaced'):
            return LOC_RESET_INITIAL
        if ev.kind == 'reentry':
            reset = LOC_RESET_PENALTY_REENTRY
    return reset


def evaluate_compliance(
    tracker: GameStateTracker,
    events: Iterable[GameEvent] = (),
    cfg: ComplianceConfig = ComplianceConfig(),
) -> ComplianceDecision:
    data = tracker.data
    reset = extract_loc_reset_event(events)
    if data is None or tracker.our_team is None or (not tracker.connected and cfg.fail_closed_on_gc_lost):
        return ComplianceDecision(loc_reset_event=reset)

    ours = tracker.our_kick
    player = tracker.our_team.players[tracker.player_number - 1]
    base = ComplianceDecision(
        gc_connected=tracker.connected, game_state=data.state, game_phase=data.game_phase,
        set_play=data.set_play, stopped=data.stopped, penalized=tracker.penalized,
        penalty_code=player.penalty, secs_till_unpenalised=player.secs_till_unpenalised,
        kicking_team_known=ours is not None, our_kick=bool(ours),
        secs_remaining=data.secs_remaining, secondary_time=data.secondary_time,
        is_goalkeeper=tracker.is_goalkeeper, message_budget=tracker.message_budget,
        loc_reset_event=reset,
    )
    if tracker.penalized:
        return replace(base, play_mode=PLAY_MODE_PENALIZED, head_allowed=False,
                       getup_allowed=player.penalty != gc.PENALTY_SENT_OFF)
    if data.game_phase not in (gc.PHASE_NORMAL, gc.PHASE_EXTRA_TIME, gc.PHASE_PENALTY_SHOOT_OUT):
        return base
    if data.stopped:
        return replace(base, play_mode=PLAY_MODE_STOPPED, allow_team_tx=(
            tracker.connected and tracker.budget_counts and tracker.message_budget > 200))
    if data.state == gc.STATE_FINISHED:
        return replace(base, play_mode=PLAY_MODE_FINISHED, head_allowed=False, getup_allowed=False)
    if data.state not in (gc.STATE_READY, gc.STATE_SET, gc.STATE_PLAYING):
        return base

    # The pacer separately enforces the budget on every attempted send.
    active = replace(base, allow_team_tx=tracker.connected)
    if data.state == gc.STATE_READY:
        return replace(active, play_mode=PLAY_MODE_READY_POSITIONING, motion_allowed=True,
                       center_circle_forbidden=ours is False)
    if data.state == gc.STATE_SET:
        return replace(active, play_mode=PLAY_MODE_SET_HOLD, getup_allowed=False)
    if data.game_phase == gc.PHASE_PENALTY_SHOOT_OUT:
        return replace(base, play_mode=PLAY_MODE_PENALTY_SHOOTOUT, motion_allowed=True,
                       kick_allowed=ours is not False)
    playing = replace(active, play_mode=PLAY_MODE_PLAYING, motion_allowed=True, kick_allowed=True)
    if data.set_play != gc.SET_PLAY_NONE:
        if ours is True:
            return replace(playing, play_mode=PLAY_MODE_TAKE_SETPLAY)
        return replace(playing, play_mode=PLAY_MODE_DEFEND_SETPLAY, kick_allowed=False,
                       ball_standoff_radius_m=cfg.ball_standoff_radius_m)
    if ours is False and data.secondary_time > 0:
        return replace(playing, play_mode=PLAY_MODE_DEFEND_KICKOFF, kick_allowed=False,
                       ball_standoff_radius_m=cfg.ball_standoff_radius_m,
                       center_circle_forbidden=True)
    return playing


class RefereeGate:
    """Stateful convenience wrapper combining `GameStateTracker` and `evaluate_compliance`."""

    def __init__(
        self,
        team_number: int,
        player_number: int,
        *,
        gc_timeout_s: float = 3.0,
        config: ComplianceConfig = ComplianceConfig(),
    ) -> None:
        self.tracker = GameStateTracker(team_number, player_number, timeout_s=gc_timeout_s)
        self.config = config
        self._last_decision: ComplianceDecision = evaluate_compliance(self.tracker, (), self.config)

    @property
    def last_decision(self) -> ComplianceDecision:
        return self._last_decision

    def on_control(self, t: float, data) -> tuple[ComplianceDecision, list[GameEvent]]:
        events = self.tracker.check_timeout(t) + self.tracker.update(t, data)
        self._last_decision = evaluate_compliance(self.tracker, events, self.config)
        return self._last_decision, events

    def on_tick(self, t: float) -> tuple[ComplianceDecision, list[GameEvent]]:
        events = self.tracker.check_timeout(t)
        self._last_decision = evaluate_compliance(self.tracker, events, self.config)
        return self._last_decision, events
