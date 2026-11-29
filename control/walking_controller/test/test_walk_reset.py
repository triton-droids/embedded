from types import MethodType, ModuleType, SimpleNamespace
from unittest.mock import Mock
import importlib.util
import sys
import threading

import pytest

# The callback is pure state management; its unit test does not need the optional
# native dynamics stack imported by node.py for actual controller construction.
for dependency in ('pinocchio', 'tsid', 'mujoco'):
    if importlib.util.find_spec(dependency) is None:
        sys.modules.setdefault(dependency, ModuleType(dependency))

from walking_controller import node


def fake(estop=False):
    old_controller = SimpleNamespace()
    new_controller = SimpleNamespace()
    planner = Mock()
    policy = Mock()
    obj = SimpleNamespace(
        estop=estop, fault='latched fault', started=True, mode='rise', _handoff=True,
        _assist_off_at=12.0, inputs={'joints': (object(), 1, 2.0)}, cmd_vel=(1, 2, 3),
        _rest_since=4.0, _last_sample=10, base_held=False, controller=old_controller,
        planner=planner, phase_policies={'rise': policy}, _policy_q=object(),
        _plan_state=object(), _plan_event=Mock(), _planner_reset_lock=threading.Lock(),
        params={'step_length_m': 0.04}, _set_assist=Mock(), _publish_status=Mock(),
        _make_controller=Mock(return_value=new_controller), _clamp=lambda value: value,
        get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=5_000_000_000)),
    )
    obj._reset = MethodType(node.WalkingControllerNode._reset, obj)
    return obj, old_controller, new_controller, planner, policy


def test_reset_clears_latched_fault_and_stale_state():
    obj, old_controller, new_controller, planner, policy = fake()
    response = obj._reset(None, SimpleNamespace(success=None, message=''))
    assert response.success and response.message == 'Walking controller fault cleared'
    assert obj.fault == '' and not obj.started and obj.mode == 'walk'
    assert not obj._handoff and obj._assist_off_at is None
    assert obj.inputs == {} and obj.cmd_vel is None and obj._rest_since is None
    assert obj.base_held is False and obj.controller is new_controller and obj.controller is not old_controller
    obj._set_assist.assert_called_once_with(False)
    planner.reset.assert_called_once_with('rise', 5.0, None)
    policy.reset.assert_called_once_with()
    obj._plan_event.clear.assert_called_once_with()
    obj._publish_status.assert_called_once_with()


def test_reset_is_rejected_while_estopped():
    obj, old_controller, _, planner, _ = fake(estop=True)
    response = obj._reset(None, SimpleNamespace(success=None, message=''))
    assert not response.success
    assert response.message == 'Cannot reset walking controller while /safety/estop is active'
    assert obj.fault == 'latched fault' and obj.controller is old_controller
    planner.reset.assert_not_called()
    obj._publish_status.assert_not_called()
