from types import SimpleNamespace
from unittest.mock import Mock

import pytest

ros_node = pytest.importorskip('humanoid_mode_manager.ros.node')
from humanoid_mode_manager.core.actions import Damp, ResetController, ResetLocalization, SelectSource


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
