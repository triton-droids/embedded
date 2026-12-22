"""Field-line segmentation -> MCL: likelihood math, update isolation, mask projection, node wiring."""
from collections import deque
import math
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from humanoid_localization.feature_projection import (ProjectionConfig, extract_line_points_from_seg_mask,
                                                      seg_line_sandwich_mask)
from humanoid_localization.field_model import L_CROSS, load_field
from humanoid_localization.field_sim import CameraModel, observe
from humanoid_localization.fusion import matrix_to_quat, rot_z, transform
from humanoid_localization.mcl import FieldMcl, MclConfig, wrap

FIELD = load_field('kidsize')
K = np.array([[612.0, 0, 320], [0, 612.0, 240], [0, 0, 1]])
IMG_W, IMG_H = 640, 480
MASK_W, MASK_H = 160, 120
BASE_HEIGHT = 0.72
CAM_XYZ = (0.05, 0.0, 0.445)
BODY_FROM_OPTICAL = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def cam_rotation(head_yaw=0.0, head_pitch=math.radians(30), roll=0.0):
    """Optical -> level rotation; roll turns the camera about its optical axis (pi = mounted upside down)."""
    return rot_z(head_yaw) @ rot_y(head_pitch) @ BODY_FROM_OPTICAL @ rot_z(roll)


def cam_pose(**kw):
    return transform(cam_rotation(**kw), CAM_XYZ)


# -- synthetic data ------------------------------------------------------------

def _field_line_samples(spacing=0.05):
    pts = []
    for a, b in FIELD.segments:
        n = max(2, int(np.linalg.norm(b - a) / spacing) + 1)
        s = np.linspace(0.0, 1.0, n)[:, None]
        pts.append(a + s * (b - a))
    r = FIELD.dims.centre_circle_radius
    ang = np.linspace(-np.pi, np.pi, int(2 * np.pi * r / spacing), endpoint=False)
    pts.append(np.stack([r * np.cos(ang), r * np.sin(ang)], axis=1))
    return np.concatenate(pts)


LINE_SAMPLES = _field_line_samples()


def seen_line_points(pose, head_yaw, rng, max_points=40, noise=0.02, height=1.165,
                     min_range=0.9, max_range=3.5, half_fov=math.radians(27)):
    """Field-line points (level frame) a camera at pose sees, with per-point range sigmas."""
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = LINE_SAMPLES[:, 0] - x, LINE_SAMPLES[:, 1] - y
    local = np.stack([c * dx + s * dy, -s * dx + c * dy], axis=1)
    d = np.hypot(local[:, 0], local[:, 1])
    bearing = np.arctan2(local[:, 1], local[:, 0])
    ok = (d >= min_range) & (d <= max_range) & (np.abs(wrap(bearing - head_yaw)) < half_fov)
    pts = local[ok]
    if len(pts) > max_points:
        pts = pts[np.linspace(0, len(pts) - 1, max_points).round().astype(int)]
    pts = pts + rng.normal(0, noise, pts.shape)
    dd = np.hypot(pts[:, 0], pts[:, 1])
    sig = np.maximum(0.08, (dd ** 2 + height ** 2) / height * 0.02)
    return pts, sig


def render_upright_mask(level_from_cam, lines, field_range=6.5, step=0.004):
    """0/1/2 mask (MASK_H, MASK_W) of a flat field seen by the camera, with the given ground lines
    (level frame segments) rasterised 1 pixel wide."""
    mx, my = np.meshgrid(np.arange(MASK_W), np.arange(MASK_H))
    u = (mx + 0.5) * IMG_W / MASK_W
    v = (my + 0.5) * IMG_H / MASK_H
    rays_cam = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, dtype=float)], -1)
    rays = rays_cam @ level_from_cam[:3, :3].T
    origin = level_from_cam[:3, 3]
    height = origin[2] + BASE_HEIGHT
    down = rays[..., 2] < -1e-3
    t = np.where(down, height / np.where(down, -rays[..., 2], 1.0), np.inf)
    gx, gy = origin[0] + t * rays[..., 0], origin[1] + t * rays[..., 1]
    mask = np.where(down & (np.hypot(gx, gy) <= field_range), 1, 0).astype(np.uint8)
    cam_from_level = np.linalg.inv(level_from_cam)
    for p0, p1 in lines:
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        n = int(np.linalg.norm(p1 - p0) / step) + 1
        s = np.linspace(0.0, 1.0, n)[:, None]
        g = p0 + s * (p1 - p0)
        g3 = np.concatenate([g, np.full((n, 1), -BASE_HEIGHT)], axis=1)
        pc = g3 @ cam_from_level[:3, :3].T + cam_from_level[:3, 3]
        front = pc[:, 2] > 1e-6
        zc = np.where(front, pc[:, 2], 1.0)
        pu = K[0, 0] * pc[:, 0] / zc + K[0, 2]
        pv = K[1, 1] * pc[:, 1] / zc + K[1, 2]
        ix = np.floor(pu * MASK_W / IMG_W).astype(int)
        iy = np.floor(pv * MASK_H / IMG_H).astype(int)
        ok = (front & (ix >= 0) & (ix < MASK_W) & (iy >= 0) & (iy < MASK_H)
              & (np.hypot(g[:, 0], g[:, 1]) <= field_range - 0.5))
        mask[iy[ok], ix[ok]] = 2
    return mask


# A line along the heading at y = 0.4 and a crossing line at x = 2.0 (level frame).
SCENE_LINES = [((0.3, 0.4), (6.0, 0.4)), ((2.0, -3.0), (2.0, 3.0))]


def _dist_to_scene_lines(xy):
    return np.minimum(np.where(xy[:, 0] >= 0.3, np.abs(xy[:, 1] - 0.4), np.inf), np.abs(xy[:, 0] - 2.0))


# -- mcl.py: likelihood --------------------------------------------------------

def _two_particle_mcl(**cfg):
    mcl = FieldMcl(FIELD, MclConfig(num_particles=2, seed=0, **cfg))
    mcl.initialize_pose(-2.0, -2.0, 0.0)
    # Particle 0 puts the point (1, -1) on the touch line y = -3; particle 1 is 0.2 m off it.
    mcl.particles = np.array([[-2.0, -2.0, 0.0], [-2.0, -1.8, 0.0]])
    return mcl


def _expected_point_ll(d, sigma, p_out=0.15):
    inl = -0.5 * (d / sigma) ** 2 - math.log(math.sqrt(2 * math.pi) * sigma)
    return float(np.logaddexp(math.log(1 - p_out) + inl, math.log(p_out / 2.0)))


def test_line_loglik_per_point_sigma_matches_formula():
    mcl = _two_particle_mcl()
    pts = np.array([[1.0, -1.0]])
    for sigma in (0.08, 0.25, 0.5):
        ll = mcl.line_points_loglik(pts, sigmas=[sigma])
        assert ll.shape == (2,)
        assert ll[0] == pytest.approx(_expected_point_ll(0.0, sigma), abs=1e-6)
        assert ll[1] == pytest.approx(_expected_point_ll(0.2, sigma), abs=1e-6)
    # Default sigma (None) is cfg.line_point_sigma, and a direct legacy call keeps working.
    np.testing.assert_allclose(mcl.line_points_loglik(pts), mcl.line_points_loglik(pts, sigmas=[0.08]))
    # A far (large-sigma) point discriminates less between the two particles than a near one.
    gap = [float(np.subtract(*mcl.line_points_loglik(pts, sigmas=[s]))) for s in (0.08, 0.4)]
    assert gap[0] > gap[1] > 0.0
    with pytest.raises(ValueError):
        mcl.line_points_loglik(np.array([[1.0, -1.0], [1.5, -1.0]]), sigmas=[0.1, 0.2, 0.3])


def test_line_loglik_mixed_sigmas_are_per_point():
    mcl = _two_particle_mcl()
    # Keep world x away from the halfway line (x = 0) and penalty area (x = -2.5).
    pts = np.array([[0.5, -1.0], [1.0, -1.0]])
    sig = np.array([0.08, 0.3])
    ll = mcl.line_points_loglik(pts, sigmas=sig)
    exp1 = _expected_point_ll(0.2, 0.08) + _expected_point_ll(0.2, 0.3)
    assert ll[1] == pytest.approx(exp1, abs=1e-6)   # K = 2 <= line_eff_obs: no tempering


@pytest.mark.parametrize('k', [1, 2, 3, 10, 30])
def test_line_loglik_tempering_counts_line_eff_obs(k):
    mcl = _two_particle_mcl()
    one = mcl.line_points_loglik(np.array([[1.0, -1.0]]))
    many = mcl.line_points_loglik(np.repeat([[1.0, -1.0]], k, axis=0))
    np.testing.assert_allclose(many, min(k, 3.0) * one, rtol=1e-12)
    mcl5 = _two_particle_mcl(line_eff_obs=5.0)
    np.testing.assert_allclose(mcl5.line_points_loglik(np.repeat([[1.0, -1.0]], k, axis=0)),
                               min(k, 5.0) * one, rtol=1e-12)


def test_line_explained_fraction():
    mcl = _two_particle_mcl()
    # Two points on the touch line y = -3 (world x = -1.5, -1.0) and two 0.5 m inside the field.
    pts = np.array([[0.5, -1.0], [1.0, -1.0], [0.5, -0.5], [1.0, -0.5]])
    assert mcl.line_explained_fraction(0, pts) == pytest.approx(0.5)
    assert mcl.line_explained_fraction(1, pts) == pytest.approx(0.0)       # 0.2 m > 2 * 0.08
    assert mcl.line_explained_fraction(1, pts, sigmas=np.full(4, 0.15)) == pytest.approx(0.5)
    assert mcl.line_explained_fraction(0, np.zeros((0, 2))) == 0.0


# -- mcl.py: update isolation --------------------------------------------------

POSE = (-2.0, 0.5, 0.0)


def _tracking_mcl(seed=1, **cfg):
    mcl = FieldMcl(FIELD, MclConfig(seed=seed, **cfg))
    mcl.initialize_pose(*POSE)
    return mcl


def _landmark_only_w_avg(mcl, obs):
    ll = sum(mcl.observation_loglik(o) for o in obs)
    ll = np.where(FIELD.inside(mcl.particles[:, :2], mcl.cfg.region_margin), ll, ll - 50.0)
    log_out = math.log(mcl.cfg.p_outlier / (mcl.cfg.max_range_m * 2 * math.pi))
    return float(np.mean(np.exp(np.clip(ll / len(obs) - log_out, -30, 30))))


def _obs(rng, k, pose=POSE):
    cam = CameraModel(miss_rate=0.0, false_rate=0.0)
    return observe(FIELD, pose, math.radians(60) * math.sin(k * 0.08), math.radians(30), cam, rng)


def test_w_slow_w_fast_use_landmark_likelihood_only():
    rng = np.random.default_rng(3)
    lines_rng = np.random.default_rng(4)
    plain, mixed = _tracking_mcl(), _tracking_mcl()
    first = None
    for k in range(120):
        obs = _obs(rng, k)
        pts, sig = seen_line_points(POSE, math.radians(60) * math.sin(k * 0.08), lines_rng)
        for m in (plain, mixed):
            m.predict(0.0, 0.0, 0.0)
        if not obs:
            continue
        if first is None:
            # Identical particles: the mixed update must report exactly the landmark-only ratio.
            first = plain.update(obs)
            assert mixed.update(obs, line_points=pts, line_sigmas=sig) == pytest.approx(first, rel=1e-12)
            assert mixed.w_slow == pytest.approx(plain.w_slow) and mixed.w_fast == pytest.approx(plain.w_fast)
            continue
        plain.update(obs)
        expected = _landmark_only_w_avg(mixed, obs)
        got = mixed.update(obs, line_points=pts, line_sigmas=sig)
        assert got == pytest.approx(expected, rel=1e-9)
        # Interleaved line-only updates leave the augmented-MCL averages alone.
        before = (mixed.w_slow, mixed.w_fast)
        mixed.update([], line_points=pts, line_sigmas=sig, dt=1 / 30)
        assert (mixed.w_slow, mixed.w_fast) == before
    ratio = mixed.w_fast / mixed.w_slow
    plain_ratio = plain.w_fast / plain.w_slow
    assert 0.2 < ratio < 5.0 and 0.2 < plain_ratio < 5.0
    assert mixed.w_slow < 10.0 * plain.w_slow     # no 1e6-scale spike from mixing in line likelihoods
    assert mixed.line_updates > 0 and mixed.line_match_rate > 0.7


def test_line_only_update_preserves_last_observations():
    rng = np.random.default_rng(5)
    mcl = _tracking_mcl()
    obs = []
    k = 0
    while not obs:
        obs = _obs(rng, k)
        k += 1
    mcl.update(obs)
    pts, sig = seen_line_points(POSE, 0.0, np.random.default_rng(6))
    mcl.update([], line_points=pts, line_sigmas=sig)
    mcl.update([], line_points=None)
    mcl.update([], line_points=np.zeros((0, 2)))
    assert mcl.last_observations == obs
    # Sensor resetting still uses those observations (not uniform scatter over the field):
    # each reset pose sees one of the observations at a landmark of its class.
    resets = mcl.sensor_reset_poses(50, yaw=POSE[2])
    o = obs[0]
    lm = FIELD.landmarks[o.cls]
    assert len(obs) >= 1 and resets.shape == (50, 3)
    for cand in resets:
        dists = [math.hypot(*(lm[i] - cand[:2])) for i in range(len(lm))]
        matched = any(abs(min(math.hypot(*(FIELD.landmarks[ob.cls][i] - cand[:2]))
                                  for i in range(len(FIELD.landmarks[ob.cls]))) - ob.range_m) < 1.0
                      for ob in obs)
        assert matched, (cand, dists)


def test_line_only_update_never_injects_or_touches_landmark_evidence():
    mcl = FieldMcl(FIELD, MclConfig(seed=2))
    mcl.initialize_poses([(POSE[0], POSE[1], POSE[2], 0.3, 0.1)], uniform_fraction=0.0)
    # Landmark evidence says "lost": injection would fire on any landmark-driven resample.
    mcl.ev_total, mcl.ev_explained = 20.0, 0.0
    mcl.fast_ev_total, mcl.fast_ev_explained = 10.0, 0.0
    mcl.w_slow, mcl.w_fast = 100.0, 1.0
    mcl.lost_s = 1.5
    assert mcl.injection_fraction() > 0.0
    frozen = (mcl.ev_total, mcl.ev_explained, mcl.fast_ev_total, mcl.fast_ev_explained,
              mcl.w_slow, mcl.w_fast, mcl.lost_s)
    pts, sig = seen_line_points(POSE, 0.0, np.random.default_rng(7))
    # Make the ESS low so the line-only update resamples.
    log_w = np.full(len(mcl.particles), -20.0)
    log_w[0] = 0.0
    mcl.log_w = log_w - np.logaddexp.reduce(log_w)
    assert mcl.ess() < mcl.cfg.resample_ess * len(mcl.particles)
    injected = mcl.injected
    assert math.isnan(mcl.update([], line_points=pts, line_sigmas=sig, dt=0.1))
    assert mcl.injected == injected
    np.testing.assert_allclose(mcl.log_w, -math.log(len(mcl.particles)))   # resampled
    assert (mcl.ev_total, mcl.ev_explained, mcl.fast_ev_total, mcl.fast_ev_explained,
            mcl.w_slow, mcl.w_fast, mcl.lost_s) == frozen
    assert mcl.last_landmark_age_s == pytest.approx(0.1)
    assert mcl.line_updates == 1


def test_line_points_beyond_max_range_are_ignored():
    mcl = _two_particle_mcl(line_max_range_m=3.5)
    log_w = mcl.log_w.copy()
    assert math.isnan(mcl.update([], line_points=np.array([[4.0, -1.0]]), dt=0.1))
    np.testing.assert_array_equal(mcl.log_w, log_w)
    assert mcl.line_updates == 0


def _converge_with_landmarks(mcl, rng, steps=60):
    for k in range(steps):
        mcl.predict(0.0, 0.0, 0.0)
        mcl.update(_obs(rng, k), dt=1 / 15)
    return mcl.estimate()


def test_tracking_requires_recent_landmark_evidence():
    rng = np.random.default_rng(8)
    lines_rng = np.random.default_rng(9)
    mcl = _tracking_mcl(seed=10)
    assert _converge_with_landmarks(mcl, rng).status == 'tracking'
    statuses = []
    for k in range(90):  # 6 s of line-only updates (landmarks not seen)
        mcl.predict(0.0, 0.0, 0.0)
        pts, sig = seen_line_points(POSE, 0.0, lines_rng)
        mcl.update([], line_points=pts, line_sigmas=sig, dt=1 / 15)
        statuses.append(mcl.estimate().status)
    assert statuses[45] == 'tracking'      # 3 s: landmark evidence still recent
    assert statuses[-1] == 'uncertain'     # 6 s > landmark_tracking_timeout_s
    assert mcl.last_landmark_age_s == pytest.approx(6.0)
    # A landmark update makes it recent again.
    k = 0
    while True:
        obs = _obs(rng, k)
        k += 1
        if obs:
            break
    mcl.update(obs, dt=1 / 15)
    assert mcl.last_landmark_age_s == 0.0
    assert mcl.estimate().status == 'tracking'


def test_tracking_gate_disabled_keeps_legacy_status():
    rng = np.random.default_rng(8)
    lines_rng = np.random.default_rng(9)
    mcl = _tracking_mcl(seed=10, landmark_tracking_timeout_s=0.0)
    assert _converge_with_landmarks(mcl, rng).status == 'tracking'
    for _ in range(90):
        mcl.predict(0.0, 0.0, 0.0)
        pts, sig = seen_line_points(POSE, 0.0, lines_rng)
        mcl.update([], line_points=pts, line_sigmas=sig, dt=1 / 15)
    assert mcl.estimate().status == 'tracking'


def test_line_only_converges_laterally_but_never_claims_tracking():
    # Near the touch line y = -3 (and the halfway line), head turned right towards them.
    truth = (-1.5, -2.4, 0.0)
    head_yaw = -0.6
    rng = np.random.default_rng(11)
    mcl = FieldMcl(FIELD, MclConfig(seed=12))
    mcl.initialize_pose(truth[0], truth[1] + 0.2, truth[2] + 0.06, sigma_xy=0.15, sigma_yaw=0.05)
    for _ in range(60):
        mcl.predict(0.0, 0.0, 0.0)
        pts, sig = seen_line_points(truth, head_yaw, rng)
        mcl.update([], line_points=pts, line_sigmas=sig, dt=1 / 15)
        est = mcl.estimate()
        assert est.status != 'tracking'   # no landmark evidence at all
    assert abs(est.pose[1] - truth[1]) < 0.08, est.pose
    assert abs(float(wrap(est.pose[2] - truth[2]))) < math.radians(2.5), est.pose
    assert mcl.injected == 0
    assert mcl.line_match_rate > 0.7
    assert mcl.last_observations == []


# -- feature_projection.py ----------------------------------------------------

def test_sandwich_rejects_wall_baseboard_and_one_sided_board():
    m = np.zeros((20, 20), np.uint8)
    m[10:, :] = 1          # turf below
    m[8:10, :] = 2         # white baseboard on the field boundary, wall (bg) above
    assert not seg_line_sandwich_mask(m).any()
    b = np.zeros((20, 20), np.uint8)
    b[:, :6] = 1           # turf on the left only
    b[5:15, 6:11] = 2      # white board
    assert not seg_line_sandwich_mask(b).any()
    pts, sig = extract_line_points_from_seg_mask(
        np.kron(m, np.ones((6, 8), np.uint8)), K, cam_pose(), -BASE_HEIGHT, IMG_W, IMG_H)
    assert pts.shape == (0, 2) and sig.shape == (0,)


@pytest.mark.parametrize('shape', ['horizontal', 'vertical', 'diagonal', 'anti_diagonal', 'thick'])
def test_sandwich_keeps_turf_bordered_lines(shape):
    m = np.ones((21, 21), np.uint8)
    i = np.arange(21)
    if shape == 'horizontal':
        m[10, :] = 2
    elif shape == 'vertical':
        m[:, 10] = 2
    elif shape == 'diagonal':
        m[i, i] = 2
    elif shape == 'anti_diagonal':
        m[i, 20 - i] = 2
    else:
        m[9:11, :] = 2    # 2 px thick: still within sandwich_radius = 2
    keep = seg_line_sandwich_mask(m, sandwich_radius=2)
    line = m == 2
    interior = np.zeros_like(line)
    interior[1:-1, 1:-1] = True
    assert keep[line & interior].all()
    assert not keep[~line].any()


def test_sandwich_radius_limits_line_width():
    m = np.ones((21, 21), np.uint8)
    m[8:13, :] = 2         # 5 px thick blob: centre row has no turf within 2 px
    keep = seg_line_sandwich_mask(m, sandwich_radius=2)
    assert not keep[10].any()


def test_mask_points_land_on_ground_lines_with_range_sigmas():
    t = cam_pose()
    mask = render_upright_mask(t, SCENE_LINES)
    pts, sig = extract_line_points_from_seg_mask(mask, K, t, -BASE_HEIGHT, IMG_W, IMG_H, max_points=500)
    assert pts.shape[1] == 2 and len(pts) == len(sig) > 20
    far_from_crossing = np.hypot(pts[:, 0] - 2.0, pts[:, 1] - 0.4) > 0.25
    assert np.all(_dist_to_scene_lines(pts[far_from_crossing]) < 0.06)
    assert np.sum(np.abs(pts[:, 1] - 0.4) < 0.06) >= 5 and np.sum(np.abs(pts[:, 0] - 2.0) < 0.06) >= 5
    d = np.hypot(pts[:, 0], pts[:, 1])
    h = CAM_XYZ[2] + BASE_HEIGHT
    sigma_ang = math.hypot(ProjectionConfig().pitch_sigma_rad, (IMG_H / MASK_H) / K[1, 1])
    np.testing.assert_allclose(sig, np.maximum(0.08, (d ** 2 + h ** 2) / h * sigma_ang))
    assert sig.min() >= 0.08 and sig[np.argmax(d)] > sig[np.argmin(d)]


def test_raw_rotated_camera_matches_upright_scene():
    upright_tf = cam_pose()
    raw_tf = cam_pose(roll=math.pi)          # D435 mounted upside down: raw image is rotated 180 deg
    upright = render_upright_mask(upright_tf, SCENE_LINES)
    raw = np.rot90(upright, 2).copy()         # what ball_detection_node publishes (raw optical)
    up_pts, up_sig = extract_line_points_from_seg_mask(upright, K, upright_tf, -BASE_HEIGHT, IMG_W, IMG_H,
                                                       max_points=500)
    raw_pts, raw_sig = extract_line_points_from_seg_mask(raw, K, raw_tf, -BASE_HEIGHT, IMG_W, IMG_H,
                                                         max_points=500)
    assert len(raw_pts) == len(up_pts) > 20
    np.testing.assert_allclose(raw_pts, up_pts, atol=1e-9)
    np.testing.assert_allclose(raw_sig, up_sig, atol=1e-9)
    # Every line pixel of the raw mask casts a ground ray under the rotated TF (no ceiling rays).
    my, mx = np.nonzero(seg_line_sandwich_mask(raw))
    u, v = (mx + 0.5) * IMG_W / MASK_W, (my + 0.5) * IMG_H / MASK_H
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], 1) @ raw_tf[:3, :3].T
    assert np.all(rays[:, 2] < 0.0)
    # The same raw mask with an upright TF would look at the sky / wrong ground.
    wrong, _ = extract_line_points_from_seg_mask(raw, K, upright_tf, -BASE_HEIGHT, IMG_W, IMG_H, max_points=500)
    assert len(wrong) == 0 or np.mean(_dist_to_scene_lines(wrong)) > 0.3


def test_ground_grid_subsampling_is_uniform_and_deterministic():
    t = cam_pose(head_pitch=math.radians(40))
    # Several parallel lines -> many near-field pixels.
    lines = [((0.3, y), (6.0, y)) for y in (-0.6, -0.2, 0.2, 0.6)] + [((x, -3.0), (x, 3.0)) for x in (1.0, 2.0, 3.0)]
    mask = render_upright_mask(t, lines)
    n_pixels = int(seg_line_sandwich_mask(mask).sum())
    pts, _ = extract_line_points_from_seg_mask(mask, K, t, -BASE_HEIGHT, IMG_W, IMG_H, max_points=10_000)
    cells = np.floor(pts / 0.15).astype(int)
    assert len(np.unique(cells, axis=0)) == len(pts)   # one point per 0.15 m ground cell
    assert len(pts) < n_pixels
    capped, capped_sig = extract_line_points_from_seg_mask(mask, K, t, -BASE_HEIGHT, IMG_W, IMG_H, max_points=12)
    again, again_sig = extract_line_points_from_seg_mask(mask, K, t, -BASE_HEIGHT, IMG_W, IMG_H, max_points=12)
    assert len(capped) == 12
    np.testing.assert_array_equal(capped, again)
    np.testing.assert_array_equal(capped_sig, again_sig)
    d = np.hypot(capped[:, 0], capped[:, 1])
    assert d.max() - d.min() > 1.0                      # spread over distance, not clumped at the feet
    # Without the ground grid, near pixels dominate the samples.
    raw_pts, _ = extract_line_points_from_seg_mask(mask, K, t, -BASE_HEIGHT, IMG_W, IMG_H, max_points=10_000,
                                                   grid_cell_m=0.0)
    near = lambda p: np.mean(np.hypot(p[:, 0], p[:, 1]) < 1.5)  # noqa: E731
    assert near(raw_pts) > near(pts)


def test_line_max_range_cutoff():
    t = cam_pose(head_pitch=math.radians(20))
    mask = render_upright_mask(t, SCENE_LINES)
    pts, _ = extract_line_points_from_seg_mask(mask, K, t, -BASE_HEIGHT, IMG_W, IMG_H, max_points=1000)
    assert len(pts) and np.hypot(pts[:, 0], pts[:, 1]).max() <= 3.5 + 1e-9
    far, _ = extract_line_points_from_seg_mask(mask, K, t, -BASE_HEIGHT, IMG_W, IMG_H, max_points=1000,
                                               line_max_range_m=6.0)
    assert np.hypot(far[:, 0], far[:, 1]).max() > 3.5


# -- field_node.py --------------------------------------------------------------

def _field_node_module():
    pytest.importorskip('rclpy')
    pytest.importorskip('vision_msgs')
    from humanoid_localization import field_node
    return field_node


def _odom_entry(stamp, x, y, yaw):
    return (stamp, x, y, yaw, rot_z(yaw))


def test_odom_at_interpolates_position_and_wrapped_yaw():
    fn = _field_node_module()
    a = _odom_entry(10.0, 0.0, 0.0, 3.0)
    b = _odom_entry(10.05, 0.1, 0.2, -3.0)            # turned +0.283 rad through +-pi
    holder = SimpleNamespace(odom=deque([a, b]))
    mid = fn.FieldLocalizer._odom_at(holder, 10.025)
    assert mid[0] == pytest.approx(10.025)
    assert (mid[1], mid[2]) == pytest.approx((0.05, 0.1))
    expected_yaw = 3.0 + 0.5 * float(wrap(-3.0 - 3.0))
    assert abs(float(wrap(mid[3] - expected_yaw))) < 1e-9
    assert abs(float(wrap(math.atan2(mid[4][1, 0], mid[4][0, 0]) - expected_yaw))) < 1e-9
    np.testing.assert_allclose(mid[4] @ mid[4].T, np.eye(3), atol=1e-12)
    q = fn.FieldLocalizer._odom_at(holder, 10.0125)
    assert abs(float(wrap(q[3] - (3.0 + 0.25 * float(wrap(-6.0)))))) < 1e-9
    # Exact stamps and buffer edges: nearest within 0.1 s, else None.
    assert fn.FieldLocalizer._odom_at(holder, 10.0) is a
    assert fn.FieldLocalizer._odom_at(holder, 9.95) is a
    assert fn.FieldLocalizer._odom_at(holder, 10.12) is b
    assert fn.FieldLocalizer._odom_at(holder, 9.85) is None
    assert fn.FieldLocalizer._odom_at(holder, 10.2) is None
    # Bracketing entries too far apart: no interpolation, nearest entry within 0.1 s.
    gap = SimpleNamespace(odom=deque([a, _odom_entry(10.3, 1.0, 1.0, 0.0)]))
    assert fn.FieldLocalizer._odom_at(gap, 10.05) is a
    assert fn.FieldLocalizer._odom_at(SimpleNamespace(odom=deque()), 10.0) is None


def test_slerp_rotation_follows_geodesic():
    fn = _field_node_module()
    ra, rb = rot_y(0.1) @ rot_z(0.2), rot_y(0.3) @ rot_z(0.6)
    np.testing.assert_allclose(fn.slerp_rotation(ra, rb, 0.0), ra, atol=1e-12)
    np.testing.assert_allclose(fn.slerp_rotation(ra, rb, 1.0), rb, atol=1e-12)
    half = fn.slerp_rotation(ra, rb, 0.5)
    # Equal geodesic distance to both ends.
    ang = lambda r: math.acos(max(-1.0, min(1.0, 0.5 * (np.trace(r) - 1))))  # noqa: E731
    assert ang(ra.T @ half) == pytest.approx(ang(half.T @ rb), abs=1e-9)


@pytest.fixture
def localizer():
    fn = _field_node_module()
    import rclpy
    rclpy.init()
    node = fn.FieldLocalizer()
    try:
        yield node
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def _stamp(msg_stamp, t):
    msg_stamp.sec = int(t)
    msg_stamp.nanosec = int(round((t - int(t)) * 1e9))


def _prime(node, head_pitch=math.radians(30), roll=0.0):
    """Camera info, a static head TF and two odometry messages (identity attitude)."""
    from geometry_msgs.msg import TransformStamped
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import CameraInfo
    info = CameraInfo()
    info.header.frame_id = 'cam'
    info.width, info.height = IMG_W, IMG_H
    info.k = [float(v) for v in K.reshape(-1)]
    node._on_info(info)
    tf = TransformStamped()
    tf.header.frame_id = node.p['base_frame']
    tf.child_frame_id = 'cam'
    tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = CAM_XYZ
    q = matrix_to_quat(cam_rotation(head_pitch=head_pitch, roll=roll))
    r = tf.transform.rotation
    r.w, r.x, r.y, r.z = (float(v) for v in q)
    node.tf_buffer.set_transform_static(tf, 'test')
    for t in (10.0, 10.05):
        o = Odometry()
        _stamp(o.header.stamp, t)
        o.pose.pose.orientation.w = 1.0
        node._on_odom(o)
    node.mcl.update = Mock(return_value=1.0)


def test_detections_subscription_is_best_effort(localizer):
    from rclpy.qos import ReliabilityPolicy
    subs = {s.topic_name: s for s in localizer.subscriptions}
    det = subs[localizer.p['detections_topic']]
    assert det.qos_profile.reliability == ReliabilityPolicy.BEST_EFFORT
    seg = subs[localizer.p['seg_mask_topic']]
    assert seg.qos_profile.reliability == ReliabilityPolicy.BEST_EFFORT


def _detection_msg(u, v, cls=L_CROSS, t=10.05):
    from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose
    msg = Detection2DArray()
    msg.header.frame_id = 'cam'
    _stamp(msg.header.stamp, t)
    det = Detection2D()
    hyp = ObjectHypothesisWithPose()
    hyp.hypothesis.class_id = str(cls)
    hyp.hypothesis.score = 0.9
    det.results.append(hyp)
    det.bbox.center.position.x, det.bbox.center.position.y = float(u), float(v)
    det.bbox.size_x = det.bbox.size_y = 20.0
    msg.detections.append(det)
    return msg


def test_detections_in_raw_pixels(localizer):
    from humanoid_localization.feature_projection import landmark_pixel
    _prime(localizer)
    target = (2.0, 0.3)
    u, v, _ = landmark_pixel(np.array([target[0], target[1], -BASE_HEIGHT]), K, cam_pose())
    localizer.p['detections_in_network_coords'] = False
    localizer._on_detections(_detection_msg(u, v))
    obs = localizer.mcl.update.call_args[0][0]
    assert len(obs) == 1
    assert obs[0].range_m == pytest.approx(math.hypot(*target), abs=1e-6)
    assert obs[0].bearing == pytest.approx(math.atan2(target[1], target[0]), abs=1e-6)
    # The same numbers read as letterboxed network pixels land elsewhere.
    localizer.p['detections_in_network_coords'] = True
    localizer._on_detections(_detection_msg(u, v))
    obs_net = localizer.mcl.update.call_args[0][0]
    assert abs(obs_net[0].range_m - math.hypot(*target)) > 0.05


def _mask_msg(mask, t=10.05, encoding='mono8'):
    from sensor_msgs.msg import Image
    msg = Image()
    msg.header.frame_id = 'cam'
    _stamp(msg.header.stamp, t)
    msg.height, msg.width = mask.shape
    msg.encoding = encoding
    msg.step = mask.shape[1]
    msg.data = np.ascontiguousarray(mask, dtype=np.uint8).tobytes()
    return msg


def test_seg_mask_runs_line_only_update(localizer):
    _prime(localizer, roll=math.pi)    # upside-down camera: the mask arrives in raw orientation
    raw = np.rot90(render_upright_mask(cam_pose(), SCENE_LINES), 2).copy()
    localizer._on_seg_mask(_mask_msg(raw))
    args, kwargs = localizer.mcl.update.call_args
    assert args[0] == []
    pts, sig = kwargs['line_points'], kwargs['line_sigmas']
    assert 0 < len(pts) <= localizer.p['max_line_points'] and len(sig) == len(pts)
    assert localizer.last_line_points == len(pts)
    far_from_crossing = np.hypot(pts[:, 0] - 2.0, pts[:, 1] - 0.4) > 0.25
    assert np.all(_dist_to_scene_lines(pts[far_from_crossing]) < 0.06)
    calls = localizer.mcl.update.call_count
    localizer._on_seg_mask(_mask_msg(raw, encoding='rgb8'))
    assert localizer.mcl.update.call_count == calls and localizer.dropped['seg_format'] == 1
    localizer.p['use_line_seg'] = False
    localizer._on_seg_mask(_mask_msg(raw))
    assert localizer.mcl.update.call_count == calls
