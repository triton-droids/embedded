import numpy as np
import pytest

from humanoid_ball_chase.football_detector import box_truncation_info, point_from_box


def test_bottom_clipped_box_recovers_center_ray_and_flags_partial():
    k = np.array([[100.0, 0.0, 80.0], [0.0, 100.0, 60.0], [0.0, 0.0, 1.0]])
    depth = np.full((120, 160), 1.0, dtype=np.float32)

    # Full centered square box: not partial, ray stays at box center.
    partial, u_ray, v_ray = box_truncation_info(80.0, 60.0, 30.0, 30.0, 160, 120)
    assert not partial
    assert (u_ray, v_ray) == pytest.approx((80.0, 60.0))

    # Ball clipped at bottom border (true center at v=115, diameter 30 -> visible top=100..120, bh=20, v=110).
    partial, u_ray, v_ray = box_truncation_info(80.0, 110.0, 30.0, 20.0, 160, 120)
    assert partial
    assert u_ray == pytest.approx(80.0)
    assert v_ray == pytest.approx(115.0)
    pt = point_from_box(80.0, 110.0, 30.0, 20.0, depth, k)
    assert pt is not None
    u, v, x, y, z = pt
    assert (u, v) == pytest.approx((80.0, 110.0))  # stays inside image bounds
    assert y == pytest.approx((115.0 - 60.0) * 1.0 / 100.0)  # optical ray shifted to true center

    # Occluded non-square interior box (e.g. leg hiding half the ball) is flagged partial.
    partial_occ, _, _ = box_truncation_info(80.0, 60.0, 32.0, 16.0, 160, 120)
    assert partial_occ
