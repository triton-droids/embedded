import math
import numpy as np

from humanoid_localization.ball_ekf import (
    BallCandidate,
    BallEKF3D,
    DEFAULT_T_CAM_OPT,
    build_zigzag_scan_waypoints,
    classify_ball_loss,
    invert_se3,
    solve_head_look_at_ik,
)
from humanoid_localization.head_bridge import head_fk_camera_in_base


def _make_upside_down_fk():
    return lambda y, p: head_fk_camera_in_base(
        yaw_rad=y,
        pitch_rad=p,
        mount_rpy=(0.0, 0.0, -math.pi / 2.0),
        camera_rpy=(math.pi, 0.0, math.pi / 2.0),
    )


def _project_point(p_world: np.ndarray, t_w_opt: np.ndarray, fx=605.0, fy=605.0, cx0=320.0, cy0=240.0):
    p_c = invert_se3(t_w_opt)[:3, :3] @ (p_world - t_w_opt[:3, 3])
    u = fx * p_c[0] / p_c[2] + cx0
    v = fy * p_c[1] / p_c[2] + cy0
    return u, v, float(p_c[2])


def test_ekf_stationary_ball_invariant_under_head_pan_tilt():
    fk = _make_upside_down_fk()
    ekf = BallEKF3D()
    p_true = np.array([1.4, 0.25, -0.35], dtype=float)
    fx = fy = 605.0

    for k in range(40):
        t = k * (1.0 / 30.0)
        # Sweep head rapidly in yaw & pitch while ball stays stationary in world!
        yaw = 0.35 * math.sin(2.0 * t)
        pitch = -0.25 + 0.12 * math.cos(1.7 * t)
        t_w_opt = fk(yaw, pitch) @ DEFAULT_T_CAM_OPT
        u, v, z = _project_point(p_true, t_w_opt)
        box_px = fx * 0.21 / z
        ok = ekf.update(
            t_s=t, u=u, v=v, box_w_px=box_px, box_h_px=box_px,
            fx=fx, fy=fy, cx0=320.0, cy0=240.0, t_world_opt=t_w_opt, depth_m=z,
        )
        assert ok

    assert ekf.initialized
    np.testing.assert_allclose(ekf.x[:3], p_true, atol=0.03)
    assert np.linalg.norm(ekf.x[3:]) < 0.08  # Head motion completely decoupled!


def test_ekf_rolling_ball_and_depth_dropout_fallback():
    fk = _make_upside_down_fk()
    ekf = BallEKF3D()
    t_w_opt = fk(0.0, -0.25) @ DEFAULT_T_CAM_OPT
    fx = fy = 605.0

    p = np.array([1.5, -0.4, -0.30], dtype=float)
    v_true = np.array([0.0, 0.6, 0.0], dtype=float)
    dt = 1.0 / 30.0
    for k in range(30):
        t = k * dt
        p_k = p + v_true * t
        u, v, z = _project_point(p_k, t_w_opt)
        box_px = fx * 0.21 / z
        # Simulate depth dropout on every 3rd frame and a bogus background wall spike (5.5 m) on k=15
        if k == 15:
            d_in = 5.5
        elif k % 3 == 0:
            d_in = None
        else:
            d_in = z
        ok = ekf.update(
            t_s=t, u=u, v=v, box_w_px=box_px, box_h_px=box_px,
            fx=fx, fy=fy, cx0=320.0, cy0=240.0, t_world_opt=t_w_opt, depth_m=d_in,
        )
        assert ok
        if k == 15:
            # Wall spike must be rejected in favor of monocular prior!
            assert ekf.last_depth_src == 'mono'

    np.testing.assert_allclose(ekf.x[:3], p + v_true * (29 * dt), atol=0.08)
    assert ekf.x[4] > 0.35  # Positive Y velocity recovered accurately
    p_ahead = ekf.predict_position_ahead(0.2)
    assert p_ahead[1] > ekf.x[1]


def test_exact_3d_look_at_head_ik():
    fk = _make_upside_down_fk()
    # Target 1.5 m ahead, 0.55 m to the right (-Y in REP-103 base_link), 0.35 m below head
    target_base = np.array([1.5, -0.55, -0.35], dtype=float)
    y_goal, p_goal, ey, ep = solve_head_look_at_ik(
        target_base=target_base,
        fk_fn=fk,
        t_cam_opt=DEFAULT_T_CAM_OPT,
        upside_down=True,
        yaw_pos=2048, yaw_min=1323, yaw_max=3229,
        pitch_pos=2048, pitch_min=915, pitch_max=2721,
        yaw_sign_fk=-1.0, pitch_sign_fk=1.0,
    )
    # Target is to the RIGHT and BELOW -> yaw increases (>2048), pitch decreases (<2048)
    assert ey > 15.0 and ep > 10.0
    assert y_goal > 2048 and p_goal < 2048

    # Verify target projects directly to optical center (0, 0, +Z) after IK!
    y_rad = ((y_goal - 2048) * (2.0 * math.pi / 4096.0)) * (-1.0)
    p_rad = ((p_goal - 2048) * (2.0 * math.pi / 4096.0)) * (1.0)
    t_b_opt = fk(y_rad, p_rad) @ DEFAULT_T_CAM_OPT
    p_c = invert_se3(t_b_opt)[:3, :3] @ (target_base - t_b_opt[:3, 3])
    assert p_c[2] > 1.0
    assert abs(math.degrees(math.atan2(p_c[0], p_c[2]))) < 0.25
    assert abs(math.degrees(math.atan2(p_c[1], p_c[2]))) < 0.25


def test_zigzag_scan_waypoints_two_pitch_rows_within_limits():
    wps = build_zigzag_scan_waypoints(
        yaw_pos=2100, yaw_min=1323, yaw_max=3229,
        pitch_pos=1700, pitch_min=915, pitch_max=2721,
        preferred_yaw_dir=1,
    )
    assert len(wps) == 4
    # Must span two distinct pitch elevations (low + high) and reverse yaw between rows (之字形)
    pitches = [p for _, p in wps]
    yaws = [y for y, _ in wps]
    assert pitches[0] == pitches[1] and pitches[2] == pitches[3]
    assert abs(pitches[2] - pitches[0]) > 150
    assert yaws[0] > yaws[1] and yaws[2] == yaws[1] and yaws[3] == yaws[0]
    for y, p in wps:
        assert 1323 < y < 3229
        assert 915 < p < 2721


def test_classify_ball_loss_interior_vs_edge():
    # Vanished in center of frame -> interior occlusion (foot/kick), do NOT blindly chase!
    assert classify_ball_loss(u_norm=0.52, v_norm=0.55, world_vel_yaw_dps=25.0) == 'interior_occlusion'
    # Vanished near right edge while moving right -> true edge exit!
    assert classify_ball_loss(u_norm=0.90, v_norm=0.50, world_vel_yaw_dps=20.0) == 'edge_exit'
    # Vanished near left edge while moving left -> true edge exit!
    assert classify_ball_loss(u_norm=0.08, v_norm=0.50, world_vel_yaw_dps=-18.0) == 'edge_exit'


def test_ekf_fast_reacquire_after_occlusion_kick_reverse():
    fk = _make_upside_down_fk()
    ekf = BallEKF3D()
    t_w_opt = fk(0.0, -0.25) @ DEFAULT_T_CAM_OPT
    fx = fy = 605.0
    # Ball rolling RIGHT (+0.5 m/s in -Y)
    for k in range(10):
        t = k * (1.0 / 30.0)
        p = np.array([1.5, -0.1 - 0.5 * t, -0.3])
        u, v, z = _project_point(p, t_w_opt)
        assert ekf.update(t_s=t, u=u, v=v, box_w_px=80, box_h_px=80, fx=fx, fy=fy, cx0=320, cy0=240, t_world_opt=t_w_opt, depth_m=z)
    # 0.8s occlusion where someone kicks the ball to the LEFT (+Y)!
    p_kicked = np.array([1.5, +0.45, -0.3])
    u2, v2, z2 = _project_point(p_kicked, t_w_opt)
    # Must re-acquire on the VERY FIRST frame instead of staying stuck on old rightward prediction!
    ok = ekf.update(t_s=1.2, u=u2, v=v2, box_w_px=80, box_h_px=80, fx=fx, fy=fy, cx0=320, cy0=240, t_world_opt=t_w_opt, depth_m=z2)
    assert ok
    np.testing.assert_allclose(ekf.x[:3], p_kicked, atol=0.05)


def test_single_stage_3d_association_confirm_and_distractor_rejection():
    fk = _make_upside_down_fk()
    ekf = BallEKF3D()
    fx = fy = 605.0
    p_true = np.array([1.8, 0.15, -0.35], dtype=float)
    p_fake = np.array([1.8, -0.65, -0.35], dtype=float)

    t0_opt = fk(0.0, -0.20) @ DEFAULT_T_CAM_OPT
    u0, v0, z0 = _project_point(p_true, t0_opt)
    # 1st raw hit is tentative (confirm_frames=2 -> rejects 1-frame false positives!)
    m1 = ekf.associate_and_update(
        [BallCandidate(u=u0, v=v0, box_w_px=70, box_h_px=70, score=0.85, depth_m=z0)],
        t_s=0.0, fx=fx, fy=fy, cx0=320.0, cy0=240.0, t_world_opt=t0_opt,
    )
    assert m1 is None
    assert not ekf.initialized

    # 2nd consistent raw hit confirms immediately with zero 2D filter lag!
    m2 = ekf.associate_and_update(
        [BallCandidate(u=u0 + 2.0, v=v0 - 1.0, box_w_px=70, box_h_px=70, score=0.88, depth_m=z0)],
        t_s=0.02, fx=fx, fy=fy, cx0=320.0, cy0=240.0, t_world_opt=t0_opt,
    )
    assert m2 is not None and ekf.initialized and ekf.track_id == 1

    # Now rapidly pan head by +25 deg (would break a 2D pixel gate!) and present a higher-score distractor:
    # 3D Mahalanobis reprojection gate MUST pick the true ball despite higher distractor score!
    t_pan_opt = fk(math.radians(25.0), -0.20) @ DEFAULT_T_CAM_OPT
    ut, vt, zt = _project_point(p_true, t_pan_opt)
    uf, vf, zf = _project_point(p_fake, t_pan_opt)
    matched = ekf.associate_and_update(
        [
            BallCandidate(u=uf, v=vf, box_w_px=70, box_h_px=70, score=0.99, depth_m=zf),
            BallCandidate(u=ut, v=vt, box_w_px=70, box_h_px=70, score=0.62, depth_m=zt),
        ],
        t_s=0.06, fx=fx, fy=fy, cx0=320.0, cy0=240.0, t_world_opt=t_pan_opt,
    )
    assert matched is not None
    assert abs(matched.u - ut) < 1e-6

    # Project 3D world estimate back into raw optical pixels for /vision/ball_roi_hint
    proj = ekf.project_to_pixel(
        t_world_opt=t_pan_opt, fx=fx, fy=fy, cx0=320.0, cy0=240.0, img_w=640.0, img_h=480.0
    )
    assert proj is not None
    assert math.hypot(proj[0] - ut, proj[1] - vt) < 5.0


def test_depth_timestamp_skew_inflates_sigma_and_falls_back_when_stale():
    ekf = BallEKF3D()
    # Aligned RGB+Depth (dt=10ms, stationary head) -> tight base sigma
    z0, s0, src0 = ekf._choose_depth(depth_m=2.0, box_w_px=64.0, box_h_px=64.0, fx=605.0, depth_dt_s=0.010, head_omega_rad_s=0.0)
    # 120ms RGB-Depth skew + fast 2.0 rad/s head pan -> much larger sigma_Z (down-weights stale depth)
    z1, s1, src1 = ekf._choose_depth(depth_m=2.0, box_w_px=64.0, box_h_px=64.0, fx=605.0, depth_dt_s=0.120, head_omega_rad_s=2.0)
    # >180ms stale depth -> rejected cleanly in favor of monocular box-size prior!
    z2, s2, src2 = ekf._choose_depth(depth_m=2.0, box_w_px=64.0, box_h_px=64.0, fx=605.0, depth_dt_s=0.250, head_omega_rad_s=0.0)

    assert src0 == 'd435' and src1 == 'd435'
    assert abs(z0 - 2.0) < 1e-6 and abs(z1 - 2.0) < 1e-6
    assert s1 > s0 * 2.0
    assert src2 == 'mono' and z2 is not None and s2 >= 0.15


def test_ekf_far_field_12m_and_14m_mono_and_transition_band_fusion():
    ekf = BallEKF3D()
    fx = fy = 920.0
    cx0, cy0 = 640.0, 360.0
    d_ball = ekf.cfg.ball_diameter_m

    # Near-field (2.0 m): D435 stereo dominates.
    bw_2 = fx * d_ball / 2.0
    z2, s2, src2 = ekf._choose_depth(
        depth_m=2.0, box_w_px=bw_2, box_h_px=bw_2, fx=fx, fy=fy,
        u=cx0, v=cy0, cx0=cx0, cy0=cy0, img_w=1280.0, img_h=720.0,
    )
    assert src2 == 'd435' and abs(z2 - 2.0) < 1e-6

    # Transition band (4.8 m): inverse-variance fusion of D435 stereo + apparent size.
    bw_48 = fx * d_ball / 4.8
    z48, s48, src48 = ekf._choose_depth(
        depth_m=5.0, box_w_px=bw_48, box_h_px=bw_48, fx=fx, fy=fy,
        u=cx0, v=cy0, cx0=cx0, cy0=cy0, img_w=1280.0, img_h=720.0,
    )
    assert src48 == 'fused'
    assert 4.8 < z48 < 5.0
    assert s48 < 0.65

    # Far-field 12 m and 14 m (no D435 depth): monocular apparent size recovers true distance.
    for z_true in (12.0, 14.0):
        bw = fx * d_ball / z_true
        z_est, sig, src = ekf._choose_depth(
            depth_m=None, box_w_px=bw, box_h_px=bw, fx=fx, fy=fy,
            u=cx0, v=cy0, cx0=cx0, cy0=cy0, img_w=1280.0, img_h=720.0,
        )
        assert src == 'mono'
        assert z_est is not None and abs(z_est - z_true) < 0.05
        assert sig >= 0.5


def test_ekf_off_axis_stretch_correction_and_corner_clip_rejection():
    ekf = BallEKF3D()
    fx = fy = 920.0
    cx0, cy0 = 640.0, 360.0
    z_true = 10.0
    # Sphere at horizontal off-axis angle theta=30 deg: horizontal span stretches by sec(30 deg).
    a = math.tan(math.radians(30.0))
    u = cx0 + fx * a
    v = cy0
    bw = (fx * ekf.cfg.ball_diameter_m / z_true) * math.sqrt(1.0 + a * a)
    bh = fy * ekf.cfg.ball_diameter_m / z_true
    z_est, _, src = ekf._choose_depth(
        depth_m=None, box_w_px=bw, box_h_px=bh, fx=fx, fy=fy,
        u=u, v=v, cx0=cx0, cy0=cy0, img_w=1280.0, img_h=720.0,
    )
    assert src == 'mono'
    assert z_est is not None and abs(z_est - z_true) < 0.05

    # Two-edge corner clip must not produce bogus monocular depth.
    z_bad, _, src_bad = ekf._choose_depth(
        depth_m=None, box_w_px=20.0, box_h_px=20.0, fx=fx, fy=fy,
        u=10.0, v=10.0, cx0=cx0, cy0=cy0, img_w=1280.0, img_h=720.0,
    )
    assert src_bad == 'bearing_only' and z_bad is None
