import numpy as np
import pytest
from humanoid_ball_chase.ball_surface import point_from_sphere


def fixture_depth():
    k=np.array([[120.,0.,79.5],[0.,120.,59.5],[0.,0.,1.]])
    yy,xx=np.mgrid[:120,:160]
    rays=np.stack(((xx-79.5)/120,(yy-59.5)/120,np.ones_like(xx)),axis=-1)
    center=np.array([.02,.03,.75]);r=.1
    a=(rays*rays).sum(axis=2);b=rays@center
    disc=b*b-a*(center@center-r*r)
    depth=np.full((120,160),1.2)
    hit=disc>=0;depth[hit]=(b[hit]-np.sqrt(disc[hit]))/a[hit]
    box=(82.7,64.3,40.,44.)
    return depth,k,center,box


def test_complete_and_partly_occluded_ball_recover_center():
    for occluded in (False,True):
        depth,k,center,box=fixture_depth()
        if occluded:depth[68:,:]=.60  # Foreground limb covers the lower ball.
        point=point_from_sphere(*box,depth,k,.1)
        assert point is not None
        assert np.linalg.norm(np.array(point[2:])-center)<.01


def test_planar_or_missing_depth_is_not_a_ball():
    depth,k,center,box=fixture_depth()
    for bad in (np.full_like(depth,.6),np.full_like(depth,np.nan)):
        assert point_from_sphere(*box,bad,k,.1) is None


def test_bottom_clipped_box_recovers_center_ray_and_flags_partial():
    from humanoid_ball_chase.football_detector import box_truncation_info, point_from_box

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
    pt = point_from_box(80.0, 110.0, 30.0, 20.0, depth, k, ball_radius_m=0.0)
    assert pt is not None
    u, v, x, y, z = pt
    assert (u, v) == pytest.approx((80.0, 110.0))  # stays inside image bounds
    assert y == pytest.approx((115.0 - 60.0) * 1.0 / 100.0)  # optical ray shifted to true center

    # Occluded non-square interior box (e.g. leg hiding half the ball) is flagged partial.
    partial_occ, _, _ = box_truncation_info(80.0, 60.0, 32.0, 16.0, 160, 120)
    assert partial_occ
