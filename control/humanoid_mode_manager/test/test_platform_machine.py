"""ModeMachine with controller 'platform' (Booster K1/T1), without ROS."""
from dataclasses import replace

import pytest

from humanoid_mode_manager.core.actions import (Kick, RequestPlatformMode, ResetLocalization,
                                                ResetSafety)
from humanoid_mode_manager.core.machine import MachineParams, ModeMachine
from humanoid_mode_manager.core.observation import Observation, PlatformObservation
from humanoid_mode_manager.core.states import Mode

UP = PlatformObservation(state='stand', ready=True)
HEALTHY = Observation(now=0.0, estop=False, supervisor_ok=True, inputs_fresh=True, platform=UP)


class Run:
    def __init__(self, **params):
        self.m = ModeMachine(MachineParams(controller='platform', **params))
        self.obs, self.actions = HEALTHY, []

    def step(self, *requests, dt=0.05, state=None, **changes):
        if state is not None:
            changes['platform'] = PlatformObservation(
                state=state, ready=state in ('stand', 'walk', 'prepare'),
                fallen=state in ('falling', 'fallen', 'getup'))
        for name in requests:
            assert self.m.request(name)
        self.obs = replace(self.obs, now=self.obs.now + dt, **changes)
        self.actions = self.m.step(self.obs)
        return self.m.mode

    def hold(self, seconds, **changes):
        actions = []
        for _ in range(round(seconds / 0.05)):
            self.step(**changes)
            actions += self.actions
        self.actions = actions
        return self.m.mode


def standing():
    r = Run()
    assert r.step() == Mode.DISABLED and r.actions == []
    assert r.step('enable') == Mode.ENABLING
    assert r.actions == [RequestPlatformMode('walk')]
    assert r.step() == Mode.ENABLING, 'the robot gets a second to change mode'
    assert r.hold(1.2) == Mode.STAND and r.actions == []
    return r


def test_starting_up_asks_nothing_of_a_standing_robot():
    r = Run()
    assert r.hold(5.0) == Mode.DISABLED
    assert r.actions == [] and not r.m.motion_allowed


@pytest.mark.parametrize('bad', [
    {'estop': True}, {'estop': None}, {'supervisor_ok': False}, {'supervisor_ok': None},
    {'supervisor_warn': True}, {'inputs_fresh': False}, {'state': 'fallen'}, {'state': 'damping'}])
def test_enable_needs_released_safety_and_a_robot_on_its_feet(bad):
    r = Run()
    r.step()
    assert r.step('enable', **bad) in (Mode.DISABLED, Mode.ESTOP)
    assert r.actions == []


def test_enable_times_out_when_the_platform_stays_down():
    r = Run(command_timeout_s=2.0)
    r.step()
    r.step('enable', state='prepare')
    assert r.hold(1.5) == Mode.ENABLING
    assert r.hold(1.0) == Mode.DISABLED


def test_a_limp_robot_stands_up_on_prepare_before_enable():
    r = Run()
    r.step(state='damping')
    assert r.step('prepare') == Mode.DISABLED and r.actions == [RequestPlatformMode('prepare')]
    assert r.step('enable', state='prepare') == Mode.ENABLING
    assert r.actions == [RequestPlatformMode('walk')]
    r = standing()
    assert r.step('prepare') == Mode.STAND and r.actions == [], 'only while standing by'
    r = Run()
    r.step(state='fallen')
    assert r.step('prepare') == Mode.DISABLED and r.actions == []


def test_walk_and_stand_follow_the_velocity_command():
    r = standing()
    assert r.step(cmd_vel_active=True) == Mode.WALK
    assert r.m.motion_allowed
    assert r.hold(1.2, cmd_vel_active=False, state='stand') == Mode.STAND


def test_kick_request_and_kick_of_the_platform_itself():
    r = standing()
    assert r.step('kick_left') == Mode.KICK and r.actions == [Kick('left_foot')]
    assert r.hold(1.5, state='kick') == Mode.KICK
    assert r.hold(1.2, state='stand') == Mode.STAND
    assert r.step(state='kick') == Mode.KICK and r.actions == []  # /walk/kick in dry run.


def test_estop_from_any_mode_needs_a_new_enable():
    r = standing()
    assert r.step(estop=True, state='estop') == Mode.ESTOP and r.actions == []
    assert r.step('enable') == Mode.ESTOP
    assert r.step('damping') == Mode.ESTOP and r.actions == [RequestPlatformMode('damping')]
    assert r.step('reset') == Mode.ESTOP and r.actions == [ResetSafety()]
    assert r.step(estop=False, state='stand') == Mode.DISABLED
    assert r.hold(3.0) == Mode.DISABLED and r.actions == []


@pytest.mark.parametrize('bad, reason', [
    ({'inputs_fresh': False, 'stale_inputs': ('platform_status',)}, 'platform_status'),
    ({'supervisor_ok': False, 'supervisor_reason': 'gone'}, 'gone'),
    ({'state': 'damping'}, 'damping'), ({'state': 'fault'}, 'fault')])
def test_a_fault_takes_the_motion_away_but_never_drops_the_robot(bad, reason):
    r = standing()
    assert r.step(**bad) == Mode.FAULT
    assert reason in r.m.fault_reason and r.actions == [] and not r.m.motion_allowed
    r.step('enable', inputs_fresh=True, supervisor_ok=True, state='stand')
    assert r.m.mode == Mode.FAULT
    assert r.step('reset') == Mode.DISABLED and r.actions == []


@pytest.mark.parametrize('request_name, sent', [
    ('stop', []), ('disable', [RequestPlatformMode('disable')]),
    ('damping', [RequestPlatformMode('damping')])])
def test_operator_stops(request_name, sent):
    r = standing()
    assert r.step(request_name) == Mode.DISABLED and r.actions == sent
    assert r.step(request_name) == Mode.DISABLED and r.actions == sent


def test_a_stop_beats_an_enable_in_the_same_step():
    r = Run()
    r.step()
    assert r.step('enable', 'stop') == Mode.DISABLED and r.actions == []


def test_fall_ends_disabled_and_a_stumble_does_not():
    r = standing()
    assert r.step(state='falling') == Mode.FALLING
    assert r.hold(1.2, state='stand') == Mode.STAND
    assert r.step(state='falling') == Mode.FALLING
    assert r.hold(1.0, state='fallen') == Mode.DISABLED
    assert r.actions == [ResetLocalization()]
    assert r.hold(5.0, state='stand') == Mode.DISABLED, 'back up: waits for the operator'


def test_platform_only_requests_and_parameters():
    assert not ModeMachine(MachineParams(controller='policy')).request('stop')
    with pytest.raises(ValueError):
        ModeMachine(MachineParams(controller='platform', getup='policy', getup_model='x'))
