from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

node = pytest.importorskip('humanoid_localization.node')


def test_localization_reset_reinitializes_fusion_and_status():
    old_fusion = object()
    obj = SimpleNamespace(
        p={'initial_x': 1.0, 'initial_y': -2.0, 'initial_z': 0.3,
           'initial_yaw': 0.4, 'max_speed_m_s': 1.5},
        vo_attitude=False,
        fusion=old_fusion, outcomes={'accepted': 3}, tf_failures=7,
        last_vo_stamp=object(), last_imu_stamp=object(), velocity=np.ones(3),
        _velocity_sample=(1.0, np.ones(3)), _publish_status=Mock())
    obj._new_fusion = MethodType(node.VioLocalizer._new_fusion, obj)
    obj._reset = MethodType(node.VioLocalizer._reset, obj)
    response = obj._reset(None, SimpleNamespace(success=None, message=''))
    assert response.success and response.message == 'Localization reset'
    assert obj.fusion is not old_fusion
    assert obj.outcomes == {} and obj.tf_failures == 0
    assert obj.last_vo_stamp is None and obj.last_imu_stamp is None
    np.testing.assert_array_equal(obj.velocity, np.zeros(3))
    assert obj._velocity_sample is None
    assert obj.fusion.config.initial_position == (1.0, -2.0, 0.3)
    obj._publish_status.assert_called_once_with()
