import math

import numpy as np
import pytest

from humanoid_localization.feature_projection import (ProjectionConfig, landmark_pixel, level_from_base,
                                                      project, reference_pixel)
from humanoid_localization.field_model import GOALPOST, L_CROSS
from humanoid_localization.fusion import rot_z, transform

K = np.array([[612.0, 0, 320], [0, 612.0, 240], [0, 0, 1]])
BASE_HEIGHT = 0.72


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def level_from_cam(head_yaw, head_pitch, cam_z=0.445):
    # Optical frame (x right, y down, z forward) -> body (x forward, y left, z up).
    body_from_optical = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
    r = rot_z(head_yaw) @ rot_y(head_pitch) @ body_from_optical
    return transform(r, (0.05, 0.0, cam_z))


@pytest.mark.parametrize('head_yaw, head_pitch, target', [
    (0.0, math.radians(30), (2.5, 0.3)), (0.6, math.radians(45), (1.0, 0.9)),
    (-0.4, math.radians(20), (3.8, -1.4))])
def test_round_trip_ground_point(head_yaw, head_pitch, target):
    t = level_from_cam(head_yaw, head_pitch)
    px = landmark_pixel(np.array([target[0], target[1], -BASE_HEIGHT]), K, t)
    assert px is not None and 0 <= px[0] < 640 and 0 <= px[1] < 480
    obs = project(L_CROSS, px[0], px[1], K, t, -BASE_HEIGHT)
    assert obs.source == 'ground'
    assert obs.range_m == pytest.approx(math.hypot(*target), abs=1e-6)
    assert obs.bearing == pytest.approx(math.atan2(target[1], target[0]), abs=1e-6)
    # With consistent depth the result is fused and still exact.
    fused = project(L_CROSS, px[0], px[1], K, t, -BASE_HEIGHT, depth_m=px[2])
    assert fused.source == 'fused' and fused.range_m == pytest.approx(obs.range_m, abs=1e-6)
    assert fused.sigma_range < obs.sigma_range


def test_range_sigma_grows_with_distance():
    t = level_from_cam(0.0, math.radians(25))
    sig = []
    for d in (1.5, 3.0, 4.5):
        px = landmark_pixel(np.array([d, 0, -BASE_HEIGHT]), K, t)
        sig.append(project(L_CROSS, px[0], px[1], K, t, -BASE_HEIGHT).sigma_range)
    assert sig[0] < sig[1] < sig[2]
    assert sig[1] == pytest.approx(0.155, abs=0.03)  # about d^2/h * 1 deg at 3 m


def test_rejects_sky_and_far_points_and_bad_depth():
    t = level_from_cam(0.0, 0.0)
    assert project(L_CROSS, 320, 100, K, t, -BASE_HEIGHT) is None  # above the horizon
    cfg = ProjectionConfig(max_range_m=3.0)
    t = level_from_cam(0.0, math.radians(15))
    px = landmark_pixel(np.array([4.0, 0, -BASE_HEIGHT]), K, t)
    assert project(L_CROSS, px[0], px[1], K, t, -BASE_HEIGHT, config=cfg) is None
    t = level_from_cam(0.0, math.radians(30))
    px = landmark_pixel(np.array([2.0, 0, -BASE_HEIGHT]), K, t)
    wild = project(L_CROSS, px[0], px[1], K, t, -BASE_HEIGHT, depth_m=px[2] * 2.0)
    assert wild.source == 'ground'  # disagreeing depth is ignored


def test_clipped_goalpost_uses_depth():
    t = level_from_cam(0.0, math.radians(40))
    post = np.array([1.5, 0.2, -BASE_HEIGHT + 0.5])     # a point half way up the post
    px = landmark_pixel(post, K, t)
    u, v = reference_pixel(GOALPOST, px[0], px[1], 20, 2 * (480 - px[1]))
    obs = project(GOALPOST, px[0], px[1], K, t, -BASE_HEIGHT, depth_m=px[2], image_height=480, box_bottom=v)
    assert obs.source == 'depth'
    assert obs.range_m == pytest.approx(math.hypot(1.5, 0.2), abs=1e-6)


def test_level_from_base_removes_roll_pitch_keeps_heading():
    att = rot_z(1.0) @ rot_y(0.1)
    lv = level_from_base(att)
    fwd = lv @ np.array([1.0, 0, 0])
    assert abs(math.atan2(fwd[1], fwd[0])) < 1e-9 and fwd[2] == pytest.approx(-math.sin(0.1))
