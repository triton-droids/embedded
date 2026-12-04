"""Admission bridge tests with mocked ROS service; no CAN or motors."""
from types import SimpleNamespace
from concurrent.futures import Future
from unittest.mock import Mock
import pytest
from rclpy.clock import Clock
from humanoid_safety.motor_web_node import ModeReleaseBridge, WebActionBridge, make_handler
from motor_control_interfaces.msg import AbstractCommand, AbstractCommandStatus


def setup_bridge():
    client = Mock()
    client.service_is_ready.return_value = True
    client.call_async.return_value = Future()
    bridge = WebActionBridge(client, Clock())
    bridge.tick()
    status = dict(estop=False, motors=[dict(joint_name='knee', online=True)])
    return bridge, client, status


@pytest.mark.parametrize('action,operation', [('home', AbstractCommand.HOME), ('zero', AbstractCommand.SET_MECHANICAL_ZERO)])
def test_typed_request_and_admission_is_not_completion(action, operation):
    bridge, client, status = setup_bridge()
    result = bridge.submit(dict(action=action, joint_name='knee'), status)
    bridge.tick()
    request = client.call_async.call_args[0][0]
    assert request.command.operation == operation
    assert request.command.joint_name == 'knee'
    assert request.command.request_id == result['request_id']
    assert request.command.header.stamp.sec > 0
    client.call_async.return_value.set_result(SimpleNamespace(accepted=True, message='admitted', status=SimpleNamespace(stage=1)))
    assert bridge.snapshot()['busy']
    assert bridge.snapshot()['result']['state'] == 'accepted'
    bridge.on_status(AbstractCommandStatus(request_id=result['request_id'], stage=AbstractCommandStatus.COMPLETED, message='verified'))
    assert not bridge.snapshot()['busy']
    assert bridge.snapshot()['result']['state'] == 'completed'


@pytest.mark.parametrize('estop,online', [(True, True), (None, True), (False, False)])
def test_no_service_call_without_live_feedback_and_released_estop(estop, online):
    bridge, client, status = setup_bridge()
    status['estop'] = estop
    status['motors'][0]['online'] = online
    with pytest.raises(ValueError):
        bridge.submit(dict(action='home', joint_name='knee'), status)
    client.call_async.assert_not_called()


def test_pending_duplicate_blocked_and_rejection_exposed():
    bridge, client, status = setup_bridge()
    bridge.submit(dict(action='zero', joint_name='knee'), status)
    with pytest.raises(ValueError):
        bridge.submit(dict(action='zero', joint_name='knee'), status)
    bridge.tick()
    client.call_async.return_value.set_result(SimpleNamespace(accepted=False, message='not commissioned', status=SimpleNamespace(stage=9)))
    assert bridge.snapshot()['result']['state'] == 'rejected'
    assert bridge.snapshot()['result']['message'] == 'not commissioned'
    assert not bridge.snapshot()['busy']


def test_response_timeout_does_not_permit_retry():
    bridge, client, status = setup_bridge()
    bridge.submit(dict(action='home', joint_name='knee'), status)
    bridge.tick()
    bridge.deadline = 0
    bridge.tick()
    assert bridge.snapshot()['result']['state'] == 'unknown'
    with pytest.raises(ValueError):
        bridge.submit(dict(action='home', joint_name='knee'), status)


def test_terminal_status_before_service_response_is_preserved():
    bridge, client, status = setup_bridge()
    result = bridge.submit(dict(action='home', joint_name='knee'), status)
    bridge.tick()
    bridge.on_status(AbstractCommandStatus(request_id=result['request_id'], stage=AbstractCommandStatus.COMPLETED, message='verified'))
    client.call_async.return_value.set_result(SimpleNamespace(accepted=True, message='admitted', status=SimpleNamespace(stage=1)))
    assert bridge.snapshot()['result']['state'] == 'completed'


def test_all_zero_advances_only_after_completion_and_stops_on_rejection():
    bridge, client, status = setup_bridge()
    status['motors'].append(dict(joint_name='ankle', online=True))
    futures = [Future(), Future()]
    client.call_async.side_effect = futures
    bridge.submit(dict(action='zero', joint_name='*'), status)
    bridge.tick()
    first = client.call_async.call_args[0][0].command
    futures[0].set_result(SimpleNamespace(accepted=True, message='admitted', status=SimpleNamespace(stage=1)))
    bridge.tick()
    assert client.call_async.call_count == 1
    bridge.on_status(AbstractCommandStatus(request_id=first.request_id, stage=6, message='verified'))
    bridge.tick()
    second = client.call_async.call_args[0][0].command
    assert second.joint_name == 'ankle' and second.request_id != first.request_id
    futures[1].set_result(SimpleNamespace(accepted=False, message='blocked', status=SimpleNamespace(stage=9)))
    result = bridge.snapshot()['result']
    assert result['completed'] == 1 and result['total'] == 2
    assert result['state'] == 'rejected' and len(result['results']) == 2
    assert not bridge.snapshot()['busy']


def test_all_home_is_one_core_owned_operation_for_all_joints():
    bridge, client, status = setup_bridge()
    status['motors'].append(dict(joint_name='ankle', online=True))
    result = bridge.submit(dict(action='home', joint_name='*'), status)
    bridge.tick()
    assert client.call_async.call_args[0][0].command.joint_name == '*'
    bridge.on_status(AbstractCommandStatus(request_id=result['request_id'], stage=6, message='all verified'))
    result = bridge.snapshot()['result']
    assert result['completed'] == result['total'] == 2
    assert [r['joint_name'] for r in result['results']] == ['knee', 'ankle']
    assert not bridge.snapshot()['busy']


def test_all_rejects_one_offline_motor_before_any_service_call():
    bridge, client, status = setup_bridge()
    status['motors'].append(dict(joint_name='ankle', online=False))
    with pytest.raises(ValueError):
        bridge.submit(dict(action='zero', joint_name='*'), status)
    client.call_async.assert_not_called()


@pytest.mark.parametrize('action,operation', [('enable', AbstractCommand.ENABLE), ('disable', AbstractCommand.DISABLE)])
def test_lifecycle_all_uses_typed_core_operation(action, operation):
    bridge, client, status = setup_bridge()
    status['motors'].append(dict(joint_name='ankle', online=True))
    result = bridge.submit(dict(action=action, joint_name='*'), status)
    bridge.tick()
    request = client.call_async.call_args[0][0].command
    assert request.operation == operation and request.joint_name == '*'
    bridge.on_status(AbstractCommandStatus(request_id=result['request_id'], stage=6, message='verified'))
    assert bridge.snapshot()['result']['completed'] == 2


def zero_status(request_id, stage, epoch=0, changed=False, message='m'):
    return AbstractCommandStatus(request_id=request_id, joint_name='knee', stage=stage, message=message,
                                 calibration_epoch=epoch, zero_may_have_changed=changed)


def test_zero_stage_epoch_and_changed_flag_are_tracked():
    bridge, client, status = setup_bridge()
    result = bridge.submit(dict(action='zero', joint_name='knee'), status)
    bridge.tick()
    zero = bridge.snapshot()['zero']
    assert zero['request_id'] == result['request_id'] and zero['stage_name'] == 'queued'
    client.call_async.return_value.set_result(SimpleNamespace(
        accepted=True, message='Accepted', status=zero_status(result['request_id'], AbstractCommandStatus.DECELERATING)))
    assert bridge.snapshot()['zero']['stage_name'] == 'decelerating'
    bridge.on_status(zero_status(result['request_id'], AbstractCommandStatus.WAITING_REBIND, 0, True))
    snapshot = bridge.snapshot()
    assert snapshot['zero']['zero_may_have_changed'] and snapshot['zero']['stage_name'] == 'waiting_rebind'
    assert snapshot['result']['stage'] == AbstractCommandStatus.WAITING_REBIND and snapshot['busy']
    bridge.on_status(zero_status('other-home', AbstractCommandStatus.COMPLETED))
    assert bridge.snapshot()['zero']['stage_name'] == 'waiting_rebind'  # other operations do not overwrite
    assert bridge.snapshot()['core']['request_id'] == 'other-home'
    bridge.on_status(zero_status(result['request_id'], AbstractCommandStatus.COMPLETED, 1, False, 'verified'))
    snapshot = bridge.snapshot()
    assert snapshot['zero']['calibration_epoch'] == 1 and not snapshot['zero']['zero_may_have_changed']
    assert snapshot['result']['state'] == 'completed' and not snapshot['busy']


def test_cancel_preempts_running_zero_with_its_own_request_id_even_offline():
    bridge, client, status = setup_bridge()
    first, second = Future(), Future()
    client.call_async.side_effect = [first, second]
    zero = bridge.submit(dict(action='zero', joint_name='knee'), status)
    bridge.tick()
    status['estop'] = True; status['motors'][0]['online'] = False
    with pytest.raises(ValueError):
        bridge.submit(dict(action='cancel', joint_name='ankle'), status)  # wrong joint
    cancel = bridge.submit(dict(action='cancel', joint_name='knee'), status)
    bridge.tick()
    request = client.call_async.call_args[0][0].command
    assert request.operation == AbstractCommand.CANCEL and request.request_id == zero['request_id']
    assert cancel['action'] == 'cancel'
    client.remove_pending_request.assert_called_once_with(first)
    first.set_result(SimpleNamespace(accepted=True, message='late zero reply', status=SimpleNamespace(stage=1)))
    assert bridge.snapshot()['result']['state'] == 'queued'  # late reply never counts for cancel
    bridge.on_status(zero_status(zero['request_id'], AbstractCommandStatus.CANCELLED, message='Cancelled'))
    assert bridge.snapshot()['result']['state'] == 'queued'
    second.set_result(SimpleNamespace(accepted=True, message='Cancelled',
                                      status=zero_status(zero['request_id'], AbstractCommandStatus.CANCELLED)))
    snapshot = bridge.snapshot()
    assert snapshot['result']['state'] == 'completed' and not snapshot['busy']
    assert snapshot['zero']['stage_name'] == 'cancelled'


def test_reset_targets_tracked_zero_and_returns_it_to_idle():
    bridge, client, status = setup_bridge()
    futures = [Future(), Future()]
    client.call_async.side_effect = futures
    zero = bridge.submit(dict(action='zero', joint_name='knee'), status)
    bridge.tick()
    futures[0].set_result(SimpleNamespace(accepted=True, message='Accepted', status=SimpleNamespace(stage=1)))
    bridge.on_status(zero_status(zero['request_id'], AbstractCommandStatus.FAILED, message='Backend rejected'))
    assert bridge.snapshot()['result']['state'] == 'failed' and not bridge.snapshot()['busy']
    bridge.submit(dict(action='reset', joint_name='knee'), status)
    bridge.tick()
    request = client.call_async.call_args[0][0].command
    assert request.operation == AbstractCommand.RESET and request.request_id == zero['request_id']
    futures[1].set_result(SimpleNamespace(accepted=True, message='Reset; explicit enable required',
                                          status=AbstractCommandStatus(stage=AbstractCommandStatus.IDLE)))
    snapshot = bridge.snapshot()
    assert snapshot['result']['state'] == 'completed'
    assert snapshot['zero']['stage_name'] == 'idle' and snapshot['zero']['zero_may_have_changed'] is False



def test_home_can_be_cancelled_with_its_original_request_id():
    bridge, client, status = setup_bridge()
    futures = [Future(), Future()]
    client.call_async.side_effect = futures
    home = bridge.submit(dict(action='home', joint_name='knee'), status)
    bridge.tick()
    futures[0].set_result(SimpleNamespace(accepted=True, message='Accepted', status=SimpleNamespace(stage=1)))
    bridge.on_status(zero_status(home['request_id'], AbstractCommandStatus.RESUMING, message='moving'))
    bridge.submit(dict(action='cancel', joint_name='knee'), status)
    bridge.tick()
    request = client.call_async.call_args[0][0].command
    assert request.operation == AbstractCommand.CANCEL and request.request_id == home['request_id']
    futures[1].set_result(SimpleNamespace(
        accepted=True, message='Home cancelled; outputs disabled',
        status=zero_status(home['request_id'], AbstractCommandStatus.CANCELLED, message='cancelled')))
    snapshot = bridge.snapshot()
    assert snapshot['result']['state'] == 'completed' and not snapshot['busy']
    assert snapshot['recovery']['operation'] == 'home'
    assert snapshot['recovery']['stage_name'] == 'cancelled'
    assert snapshot['zero'] is None


def test_failed_home_can_be_reset_without_overwriting_zero_history():
    bridge, client, status = setup_bridge()
    futures = [Future(), Future()]
    client.call_async.side_effect = futures
    home = bridge.submit(dict(action='home', joint_name='knee'), status)
    bridge.tick()
    futures[0].set_result(SimpleNamespace(accepted=True, message='Accepted', status=SimpleNamespace(stage=1)))
    bridge.on_status(zero_status(home['request_id'], AbstractCommandStatus.FAILED, message='tracking error'))
    assert bridge.snapshot()['result']['state'] == 'failed'
    bridge.submit(dict(action='reset', joint_name='knee'), status)
    bridge.tick()
    request = client.call_async.call_args[0][0].command
    assert request.operation == AbstractCommand.RESET and request.request_id == home['request_id']
    futures[1].set_result(SimpleNamespace(
        accepted=True, message='Home reset; remain disabled',
        status=zero_status(home['request_id'], AbstractCommandStatus.IDLE, message='reset')))
    snapshot = bridge.snapshot()
    assert snapshot['result']['state'] == 'completed'
    assert snapshot['recovery']['operation'] == 'home'
    assert snapshot['recovery']['stage_name'] == 'idle'
    assert snapshot['zero'] is None

def test_reset_rejection_is_reported_and_recovery_needs_a_tracked_zero():
    bridge, client, status = setup_bridge()
    with pytest.raises(ValueError, match='No Set Zero'):
        bridge.submit(dict(action='reset', joint_name='knee'), status)
    zero = bridge.submit(dict(action='zero', joint_name='knee'), status)
    bridge.tick()
    with pytest.raises(ValueError, match='pending'):
        bridge.submit(dict(action='reset', joint_name='knee'), status)  # zero still active
    bridge.on_status(zero_status(zero['request_id'], AbstractCommandStatus.FAILED, 0, True))
    client.call_async.return_value = Future()
    bridge.submit(dict(action='reset', joint_name='knee'), status)
    bridge.tick()
    client.call_async.return_value.set_result(SimpleNamespace(
        accepted=False, message='Zero outcome unknown; coordinate reconciliation required',
        status=SimpleNamespace(stage=AbstractCommandStatus.REJECTED)))
    snapshot = bridge.snapshot()
    assert snapshot['result']['state'] == 'rejected' and 'reconciliation' in snapshot['result']['message']
    assert snapshot['zero']['zero_may_have_changed'] is True


def test_unknown_action_is_rejected_before_ros():
    bridge, client, status = setup_bridge()
    with pytest.raises(ValueError):
        bridge.submit(dict(action='write_can', joint_name='knee'), status)
    client.call_async.assert_not_called()


def test_disable_can_preempt_pending_action_with_offline_feedback_and_estop():
    bridge, client, status = setup_bridge()
    first = Future(); second = Future(); client.call_async.side_effect = [first, second]
    old = bridge.submit(dict(action='home', joint_name='knee'), status)
    bridge.tick()
    status['estop'] = True; status['motors'][0]['online'] = False
    new = bridge.submit(dict(action='disable', joint_name='knee'), status)
    bridge.tick()
    first.set_result(SimpleNamespace(accepted=True, message='old', status=SimpleNamespace(stage=5)))
    assert bridge.snapshot()['result']['request_id'] == new['request_id'] != old['request_id']
    assert client.call_async.call_args[0][0].command.operation == AbstractCommand.DISABLE


def test_mode_release_bridge_requires_released_estop_and_service():
    client = Mock()
    client.service_is_ready.return_value = False
    bridge = ModeReleaseBridge(client)
    bridge.tick()
    with pytest.raises(ValueError, match='estop'):
        bridge.submit(dict(estop=True))
    with pytest.raises(ValueError, match='estop'):
        bridge.submit(dict(estop=None))
    with pytest.raises(ValueError, match='unavailable'):
        bridge.submit(dict(estop=False))
    client.call_async.assert_not_called()


def test_mode_release_bridge_triggers_service_and_tracks_mode_state():
    client = Mock()
    client.service_is_ready.return_value = True
    fut = Future()
    client.call_async.return_value = fut
    bridge = ModeReleaseBridge(client)
    bridge.on_state(SimpleNamespace(data='{"mode":"gantry","reason":"homed","dry_run":false}'))
    bridge.tick()
    snap = bridge.snapshot()
    assert snap['connected'] is True and snap['mode'] == 'gantry' and snap['dry_run'] is False
    res = bridge.submit(dict(estop=False))
    assert res['action'] == 'release' and res['state'] == 'queued'
    bridge.tick()
    assert client.call_async.call_count == 1
    fut.set_result(SimpleNamespace(success=True, message='release queued'))
    snap = bridge.snapshot()
    assert snap['busy'] is False
    assert snap['result']['state'] == 'completed' and snap['result']['message'] == 'release queued'


def test_mode_release_bridge_timeout_marks_unknown_and_unblocks():
    client = Mock()
    client.service_is_ready.return_value = True
    client.call_async.return_value = Future()
    bridge = ModeReleaseBridge(client)
    bridge.tick()
    bridge.submit(dict(estop=False))
    bridge.tick()
    bridge.deadline = 0
    bridge.tick()
    snap = bridge.snapshot()
    assert snap['busy'] is False and snap['result']['state'] == 'unknown'
