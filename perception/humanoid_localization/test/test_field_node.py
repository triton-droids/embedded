"""Unit tests for FieldLocalizer (field_node.py) resets, scaling, and status output."""
import json
import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

rclpy = pytest.importorskip('rclpy')
from geometry_msgs.msg import PoseWithCovarianceStamped  # noqa: E402
from std_msgs.msg import String  # noqa: E402

from humanoid_localization.field_node import FieldLocalizer, network_to_image  # noqa: E402


def test_network_to_image_letterbox_mapping():
    cx, cy, bw, bh = network_to_image(320.0, 320.0, 64.0, 32.0, width=640, height=480, network=640)
    assert cx == pytest.approx(320.0)
    assert cy == pytest.approx(240.0)
    assert (bw, bh) == pytest.approx((64.0, 32.0))


def test_field_localizer_resets_and_status():
    rclpy.init()
    node = FieldLocalizer()
    try:
        published_statuses = []
        node.status_pub = SimpleNamespace(publish=lambda msg: published_statuses.append(json.loads(msg.data)))
        node.get_clock = Mock(return_value=SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=1_000_000_000)))

        # JSON absolute pose reset
        node._on_reset(String(data='{"x": -1.5, "y": 0.5, "yaw": 0.25}'))
        pose = node.mcl.estimate().pose
        assert math.hypot(pose[0] - (-1.5), pose[1] - 0.5) < 0.2

        # JSON test shift
        node._on_reset(String(data='{"dx": 2.0, "dy": -0.5}'))
        shifted = node.mcl.estimate().pose
        assert shifted[0] > 0.2

        # Named reset modes
        for mode in ('own_half', 'reentry', 'field'):
            node._on_reset(String(data=mode))
            assert node.mcl.initialized

        # /initialpose topic reset
        msg = PoseWithCovarianceStamped()
        msg.pose.pose.position.x = -2.0
        msg.pose.pose.position.y = 1.0
        msg.pose.pose.orientation.w = 1.0
        node._on_initialpose(msg)
        p2 = node.mcl.estimate().pose
        assert math.hypot(p2[0] - (-2.0), p2[1] - 1.0) < 0.2

        node._publish_status()
        assert len(published_statuses) == 1
        s = published_statuses[0]
        assert {'status', 'pose', 'match_rate', 'updates', 'dropped'}.issubset(s)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
