from types import SimpleNamespace
from unittest.mock import Mock

import pytest

ros_node = pytest.importorskip('humanoid_mode_manager.ros.node')
from humanoid_mode_manager.core.actions import Damp, ResetController, ResetLocalization, SelectSource, SubmitCommand
from humanoid_mode_manager.core.states import Mode


@pytest.mark.skipif(ros_node.SelectControlSource is None or ros_node.DampControl is None,
                    reason='generated Task C interfaces are not built')
def test_task_c_actions_dispatch_to_their_ros_services():
    obj = SimpleNamespace(
        dry_run=False, executed=[], select_source_client=object(), damp_client=object(),
        switch_client=object(), walk_reset_client=object(), localization_reset_client=object(),
        safety_reset_client=object(), command_client=object(),
        cfg={'walk_reset_service': '/walk/reset',
             'localization_reset_service': '/localization/reset'},
        _log_action=Mock(), _call=Mock(), _submit=Mock(),
        kick_pub=Mock(), get_clock=Mock())

    ros_node.ModeManagerNode._execute(obj, SelectSource('walk'))
    client, name, request = obj._call.call_args.args
    assert client is obj.select_source_client and name == '/control_core/select_source'
    assert request.source == 'walk'

    obj._call.reset_mock()
    ros_node.ModeManagerNode._execute(obj, Damp(1.25))
    client, name, request = obj._call.call_args.args
    assert client is obj.damp_client and name == '/control_core/damp'
    assert request.duration_s == pytest.approx(1.25) and request.kd == 0.0

    obj._call.reset_mock()
    ros_node.ModeManagerNode._execute(obj, ResetController('walk'))
    client, name, request = obj._call.call_args.args
    assert client is obj.walk_reset_client and name == '/walk/reset'
    assert isinstance(request, ros_node.Trigger.Request)

    obj._call.reset_mock()
    ros_node.ModeManagerNode._execute(obj, ResetLocalization())
    client, name, request = obj._call.call_args.args
    assert client is obj.localization_reset_client and name == '/localization/reset'
    assert isinstance(request, ros_node.Trigger.Request)
    assert obj._log_action.call_count == 4


def test_transient_enable_refusal_retries_instead_of_marking_rejected():
    scheduled = []

    def fake_create_timer(_period, cb):
        timer = Mock()
        scheduled.append((timer, cb))
        return timer

    obj = SimpleNamespace(
        machine=SimpleNamespace(mode=Mode.ENABLING, _pending_id='req_enable_1'),
        estop=False,
        supervisor=(True, '', False),
        command_stages={},
        _enable_retry_timer=None,
        create_timer=fake_create_timer,
        destroy_timer=Mock(),
        get_logger=Mock(return_value=Mock()),
        _on_command_status=Mock(),
        _submit=Mock(),
    )
    obj._cancel_enable_retry = lambda: ros_node.ModeManagerNode._cancel_enable_retry(obj)
    obj._schedule_enable_retry = lambda act: ros_node.ModeManagerNode._schedule_enable_retry(obj, act)

    action = SubmitCommand('enable', 'req_enable_1')
    refusal = SimpleNamespace(
        accepted=False,
        message=ros_node.ENABLE_PRECONDITION_REFUSAL,
        status=SimpleNamespace(request_id='req_enable_1', stage=9),
    )
    assert ros_node.ModeManagerNode._retry_transient_enable(obj, action, refusal) is True
    obj._on_command_status.assert_not_called()
    assert len(scheduled) == 1

    # Firing the retry timer resubmits while ENABLING still owns req_enable_1.
    timer, cb = scheduled[0]
    cb()
    timer.cancel.assert_called_once()
    obj.destroy_timer.assert_called_once_with(timer)
    obj._submit.assert_called_once_with(action)

    # Non-precondition refusals still reject immediately.
    hard_refusal = SimpleNamespace(
        accepted=False,
        message='Unknown lifecycle joint',
        status=SimpleNamespace(request_id='req_enable_1', stage=9),
    )
    assert ros_node.ModeManagerNode._retry_transient_enable(obj, action, hard_refusal) is False

    # Leaving ENABLING prevents queued retries from firing stale commands.
    obj._submit.reset_mock()
    ros_node.ModeManagerNode._retry_transient_enable(obj, action, refusal)
    _, cb2 = scheduled[1]
    obj.machine.mode = Mode.FAULT
    cb2()
    obj._submit.assert_not_called()
