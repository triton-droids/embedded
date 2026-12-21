"""Unit tests for native depth-to-color projection vs align_depth and HUD downscaling."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from humanoid_ball_chase.depth_projection import (
    DepthColorCalibration,
    map_color_box_to_depth_box,
    mask_color_boxes_in_native_depth,
    parse_extrinsics_msg,
    point_from_color_box_native_depth,
    project_color_pixel_to_depth,
    project_depth_pixel_to_color,
    sample_depth_in_color_roi,
)
from humanoid_ball_chase.obstacle_avoidance import BallDepthMasker


def _make_d435_cal(color_w=1280, color_h=720) -> DepthColorCalibration:
    fx_c = 920.0 * (color_w / 1280.0)
    k_color = np.array([[fx_c, 0.0, color_w / 2.0], [0.0, fx_c, color_h / 2.0], [0.0, 0.0, 1.0]])
    k_depth = np.array([[384.0, 0.0, 320.0], [0.0, 384.0, 240.0], [0.0, 0.0, 1.0]])
    yaw = 0.012
    pitch = -0.006
    ry = np.array([[math.cos(yaw), 0.0, math.sin(yaw)], [0.0, 1.0, 0.0], [-math.sin(yaw), 0.0, math.cos(yaw)]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(pitch), -math.sin(pitch)], [0.0, math.sin(pitch), math.cos(pitch)]])
    r_cd = ry @ rx
    t_cd = np.array([0.015, 0.002, -0.001], dtype=np.float64)
    return DepthColorCalibration(
        k_color=k_color,
        color_width=color_w,
        color_height=color_h,
        k_depth=k_depth,
        depth_width=640,
        depth_height=480,
        r_color_from_depth=r_cd,
        t_color_from_depth=t_cd,
    )


def _simulate_align_depth(native_depth_m: np.ndarray, cal: DepthColorCalibration) -> np.ndarray:
    """Reference RealSense align_depth: splat every valid native depth pixel onto the color grid."""
    aligned = np.zeros((cal.color_height, cal.color_width), dtype=np.float32)
    rows, cols = np.nonzero(native_depth_m > 0.05)
    z_d = native_depth_m[rows, cols].astype(np.float64)
    fx_d, fy_d, cx_d, cy_d = cal.k_depth[0, 0], cal.k_depth[1, 1], cal.k_depth[0, 2], cal.k_depth[1, 2]
    p_d = np.stack([(cols - cx_d) * z_d / fx_d, (rows - cy_d) * z_d / fy_d, z_d], axis=1)
    p_c = p_d @ cal.r_color_from_depth.T + cal.t_color_from_depth
    valid = p_c[:, 2] > 0.05
    p_c = p_c[valid]
    fx_c, fy_c, cx_c, cy_c = cal.k_color[0, 0], cal.k_color[1, 1], cal.k_color[0, 2], cal.k_color[1, 2]
    uc = np.rint(fx_c * p_c[:, 0] / p_c[:, 2] + cx_c).astype(int)
    vc = np.rint(fy_c * p_c[:, 1] / p_c[:, 2] + cy_c).astype(int)
    in_bounds = (uc >= 0) & (uc < cal.color_width) & (vc >= 0) & (vc < cal.color_height)
    uc, vc, zc = uc[in_bounds], vc[in_bounds], p_c[in_bounds, 2]
    order = np.argsort(-zc)  # nearer depth wins
    aligned[vc[order], uc[order]] = zc[order].astype(np.float32)
    return aligned


@pytest.mark.parametrize('color_res', [(1280, 720), (1920, 1080)])
@pytest.mark.parametrize('ball_c', [(0.25, -0.08, 1.5), (-0.40, 0.12, 3.2), (0.05, 0.02, 0.65)])
def test_native_projection_matches_align_depth_within_one_depth_pixel(color_res, ball_c):
    cal = _make_d435_cal(*color_res)
    p_c = np.array(ball_c, dtype=np.float64)
    p_d = cal.r_color_from_depth.T @ (p_c - cal.t_color_from_depth)

    uc = float(cal.k_color[0, 0] * p_c[0] / p_c[2] + cal.k_color[0, 2])
    vc = float(cal.k_color[1, 1] * p_c[1] / p_c[2] + cal.k_color[1, 2])
    ud = float(cal.k_depth[0, 0] * p_d[0] / p_d[2] + cal.k_depth[0, 2])
    vd = float(cal.k_depth[1, 1] * p_d[1] / p_d[2] + cal.k_depth[1, 2])

    # Round-trip pixel projection exactness
    proj_c = project_depth_pixel_to_color(ud, vd, float(p_d[2]), cal)
    assert proj_c is not None
    assert proj_c[0] == pytest.approx(uc, abs=1e-6)
    assert proj_c[1] == pytest.approx(vc, abs=1e-6)
    assert proj_c[2] == pytest.approx(float(p_c[2]), abs=1e-6)
    proj_d = project_color_pixel_to_depth(uc, vc, float(p_c[2]), cal)
    assert proj_d is not None
    assert proj_d[0] == pytest.approx(ud, abs=1e-6)
    assert proj_d[1] == pytest.approx(vd, abs=1e-6)

    # Synthesize native 640x480 depth image with a ball patch against a 6m background
    native = np.full((480, 640), 6.0, dtype=np.float32)
    r_d = max(8, int(round(cal.k_depth[0, 0] * 0.10 / p_d[2])))
    y0, y1 = max(0, int(round(vd)) - r_d), min(480, int(round(vd)) + r_d + 1)
    x0, x1 = max(0, int(round(ud)) - r_d), min(640, int(round(ud)) + r_d + 1)
    native[y0:y1, x0:x1] = float(p_d[2])

    aligned = _simulate_align_depth(native, cal)
    bw = 2.0 * float(cal.k_color[0, 0] * 0.10 / p_c[2])
    bh = bw

    pt_native = point_from_color_box_native_depth(uc, vc, bw, bh, native, cal)
    assert pt_native is not None

    # Compare against reference align_depth median over the same color ROI
    r_c = max(int(min(bw, bh) * 0.20), 2)
    ax0, ax1 = max(0, int(uc) - r_c), min(cal.color_width, int(uc) + r_c + 1)
    ay0, ay1 = max(0, int(vc) - r_c), min(cal.color_height, int(vc) + r_c + 1)
    a_patch = aligned[ay0:ay1, ax0:ax1]
    a_valid = a_patch[(a_patch > 0.1) & (a_patch < 10.0)]
    assert a_valid.size >= 5
    z_align = float(np.median(a_valid))

    assert pt_native[4] == pytest.approx(z_align, abs=0.003)
    assert pt_native[2] == pytest.approx(float(p_c[0]), abs=0.005)
    assert pt_native[3] == pytest.approx(float(p_c[1]), abs=0.005)

    # Box mapping into depth pixels must be within 1 depth pixel of true projected center
    dbox = map_color_box_to_depth_box(uc, vc, bw, bh, cal, depth_m=native)
    assert dbox is not None
    assert abs(dbox[0] - ud) < 1.0
    assert abs(dbox[1] - vd) < 1.0


def test_parse_extrinsics_msg_column_major_rotation():
    yaw = 0.05
    r_true = np.array([
        [math.cos(yaw), 0.0, math.sin(yaw)],
        [0.0, 1.0, 0.0],
        [-math.sin(yaw), 0.0, math.cos(yaw)],
    ])
    t_true = np.array([0.015, 0.0, 0.0])
    # librealsense stores rotation in column-major order
    msg = SimpleNamespace(rotation=r_true.reshape(9, order='F').tolist(), translation=t_true.tolist())
    parsed = parse_extrinsics_msg(msg)
    assert parsed is not None
    r_out, t_out = parsed
    assert np.allclose(r_out, r_true, atol=1e-9)
    assert np.allclose(t_out, t_true, atol=1e-9)


def test_native_depth_ball_masking_clears_ball_and_preserves_obstacle():
    cal = _make_d435_cal(1280, 720)
    ball_c = np.array([0.0, 0.05, 1.5])
    obs_c = np.array([0.7, 0.0, 1.5])
    ball_d = cal.r_color_from_depth.T @ (ball_c - cal.t_color_from_depth)
    obs_d = cal.r_color_from_depth.T @ (obs_c - cal.t_color_from_depth)

    ub = int(round(cal.k_depth[0, 0] * ball_d[0] / ball_d[2] + cal.k_depth[0, 2]))
    vb = int(round(cal.k_depth[1, 1] * ball_d[1] / ball_d[2] + cal.k_depth[1, 2]))
    uo = int(round(cal.k_depth[0, 0] * obs_d[0] / obs_d[2] + cal.k_depth[0, 2]))
    vo = int(round(cal.k_depth[1, 1] * obs_d[1] / obs_d[2] + cal.k_depth[1, 2]))

    depth_mm = np.zeros((480, 640), dtype=np.uint16)
    depth_mm[vb - 6:vb + 7, ub - 6:ub + 7] = int(round(ball_d[2] * 1000.0))
    depth_mm[vo - 6:vo + 7, uo - 6:uo + 7] = int(round(obs_d[2] * 1000.0))

    uc = float(cal.k_color[0, 0] * ball_c[0] / ball_c[2] + cal.k_color[0, 2])
    vc = float(cal.k_color[1, 1] * ball_c[1] / ball_c[2] + cal.k_color[1, 2])
    masker = BallDepthMasker()
    masked = masker.mask_depth(1.0, depth_mm, cal.k_depth, None, [(uc, vc, 120.0, 120.0)], depth_cal=cal)
    assert masked[vb, ub] == 0
    assert masked[vo, uo] > 1000


def test_vision_node_native_depth_frame_projection():
    rclpy = pytest.importorskip('rclpy')
    from cv_bridge import CvBridge
    from geometry_msgs.msg import TransformStamped
    from sensor_msgs.msg import CameraInfo
    from humanoid_ball_chase.vision_node import BallChaseVision

    rclpy.init(args=['--ros-args', '-p', 'detector:=orange_test', '-p', 'world_model:=false', '-p', 'align_depth:=false'])
    node = BallChaseVision()
    try:
        cal = _make_d435_cal(1280, 720)
        ball_c = np.array([0.0, 0.0, 2.0])
        ball_d = cal.r_color_from_depth.T @ (ball_c - cal.t_color_from_depth)
        uc = int(round(cal.k_color[0, 0] * ball_c[0] / ball_c[2] + cal.k_color[0, 2]))
        vc = int(round(cal.k_color[1, 1] * ball_c[1] / ball_c[2] + cal.k_color[1, 2]))
        ud = int(round(cal.k_depth[0, 0] * ball_d[0] / ball_d[2] + cal.k_depth[0, 2]))
        vd = int(round(cal.k_depth[1, 1] * ball_d[1] / ball_d[2] + cal.k_depth[1, 2]))

        rgb = np.zeros((720, 1280, 3), np.uint8)
        cv2.circle(rgb, (uc, vc), 45, (255, 100, 0), -1)
        depth_u16 = np.full((480, 640), 5000, np.uint16)
        depth_u16[vd - 20:vd + 21, ud - 20:ud + 21] = int(round(ball_d[2] * 1000.0))

        bridge = CvBridge()
        color_msg = bridge.cv2_to_imgmsg(rgb, encoding='rgb8')
        depth_msg = bridge.cv2_to_imgmsg(depth_u16, encoding='16UC1')
        stamp = node.get_clock().now().to_msg()
        color_msg.header.stamp = stamp
        color_msg.header.frame_id = 'camera_color_optical_frame'
        # Simulate slight native hardware shutter skew (+8 ms)
        depth_msg.header.stamp.sec = stamp.sec
        depth_msg.header.stamp.nanosec = min(999_999_999, stamp.nanosec + 8_000_000)
        depth_msg.header.frame_id = 'camera_depth_optical_frame'

        c_info = CameraInfo()
        c_info.header = color_msg.header
        c_info.width, c_info.height = 1280, 720
        c_info.k = cal.k_color.reshape(-1).tolist()

        d_info = CameraInfo()
        d_info.header = depth_msg.header
        d_info.width, d_info.height = 640, 480
        d_info.k = cal.k_depth.reshape(-1).tolist()
        node._on_depth_camera_info(d_info)

        # Static extrinsic TF camera_color_optical_frame <- camera_depth_optical_frame
        from humanoid_localization.fusion import matrix_to_quat
        qw, qx, qy, qz = matrix_to_quat(cal.r_color_from_depth)
        tf_cd = TransformStamped()
        tf_cd.header.frame_id = 'camera_color_optical_frame'
        tf_cd.child_frame_id = 'camera_depth_optical_frame'
        tf_cd.transform.translation.x, tf_cd.transform.translation.y, tf_cd.transform.translation.z = cal.t_color_from_depth
        tf_cd.transform.rotation.w, tf_cd.transform.rotation.x, tf_cd.transform.rotation.y, tf_cd.transform.rotation.z = qw, qx, qy, qz
        node._tf_buffer.set_transform_static(tf_cd, 'test')

        tf_bc = TransformStamped()
        tf_bc.header.stamp = stamp
        tf_bc.header.frame_id = 'base_link'
        tf_bc.child_frame_id = 'camera_color_optical_frame'
        tf_bc.transform.rotation.x = -0.5
        tf_bc.transform.rotation.y = 0.5
        tf_bc.transform.rotation.z = -0.5
        tf_bc.transform.rotation.w = 0.5
        node._tf_buffer.set_transform(tf_bc, 'test')

        node._process_frame(color_msg, depth_msg, c_info)
        assert node._valid
        assert node._target.optical[2] == pytest.approx(2.0 + node.ball_radius, abs=0.02)
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_cyber_hud_downscales_high_res_rgb_stream():
    hud_path = Path(__file__).resolve().parents[3] / 'scripts' / 'cyber_hud' / 'hud_web_bridge.py'
    spec = importlib.util.spec_from_file_location('hud_web_bridge_test', hud_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    store = mod.TelemetryStore(source='ros2', jpeg_quality=75, max_rgb_width=640)
    hi_res = np.zeros((1080, 1920, 3), dtype=np.uint8)
    store.update_rgb_raw(hi_res.tobytes(), 1920, 1080, 'rgb8')
    seq, jpeg = store.get_rgb_jpeg()
    assert seq == 1 and jpeg is not None
    decoded = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape[:2] == (360, 640)
    snap = store.snapshot()
    assert snap['rgb_meta']['w'] == 1920
    assert snap['rgb_meta']['h'] == 1080
    assert snap['rgb_meta']['stream_w'] == 640
    assert snap['rgb_meta']['stream_h'] == 360


def test_estimate_depth_from_box_size_on_axis_and_far_range():
    from humanoid_ball_chase.depth_projection import MonocularDepthConfig, estimate_depth_from_box_size

    k = np.array([[920.0, 0.0, 640.0], [0.0, 920.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    cfg = MonocularDepthConfig(ball_diameter_m=0.19)
    for z_true in (5.0, 8.0, 10.0, 12.0, 14.0):
        d_px = 920.0 * 0.19 / z_true
        est = estimate_depth_from_box_size(640.0, 360.0, d_px, d_px, k, 1280, 720, cfg)
        assert est is not None
        z_est, sigma_m, is_partial = est
        assert not is_partial
        assert z_est == pytest.approx(z_true, rel=1e-3)
        assert 0.2 <= sigma_m <= 3.0


def test_estimate_depth_from_box_size_off_axis_perspective_correction():
    from humanoid_ball_chase.depth_projection import MonocularDepthConfig, estimate_depth_from_box_size

    k = np.array([[920.0, 0.0, 640.0], [0.0, 920.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    cfg = MonocularDepthConfig(ball_diameter_m=0.19)
    z_true = 10.0
    a = math.tan(math.radians(30.0))
    u = 640.0 + 920.0 * a
    v = 360.0
    # True pinhole sphere projection stretches horizontal span by sqrt(1 + a^2) while keeping vertical span exact.
    bw = (920.0 * 0.19 / z_true) * math.sqrt(1.0 + a * a)
    bh = 920.0 * 0.19 / z_true
    est = estimate_depth_from_box_size(u, v, bw, bh, k, 1280, 720, cfg)
    assert est is not None
    z_est, _, is_partial = est
    assert not is_partial
    assert z_est == pytest.approx(z_true, rel=1e-3)


def test_estimate_depth_from_box_size_partial_and_occlusion_gates():
    from humanoid_ball_chase.depth_projection import MonocularDepthConfig, estimate_depth_from_box_size

    k = np.array([[920.0, 0.0, 640.0], [0.0, 920.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    cfg = MonocularDepthConfig(ball_diameter_m=0.19)

    # Interior heavily occluded box (bad aspect ratio) -> rejected.
    assert estimate_depth_from_box_size(640.0, 360.0, 40.0, 18.0, k, 1280, 720, cfg) is None
    # Two-edge corner clip -> rejected.
    assert estimate_depth_from_box_size(12.0, 12.0, 24.0, 24.0, k, 1280, 720, cfg) is None

    # Clean single-edge bottom clip -> recovers Z from unclipped width with inflated sigma.
    z_true = 6.0
    bw = 920.0 * 0.19 / z_true
    bh = bw * 0.65
    est_full = estimate_depth_from_box_size(640.0, 360.0, bw, bw, k, 1280, 720, cfg)
    est_clip = estimate_depth_from_box_size(640.0, 720.0 - 0.5 * bh, bw, bh, k, 1280, 720, cfg)
    assert est_full is not None and est_clip is not None
    assert est_clip[2] is True
    assert est_clip[0] == pytest.approx(z_true, rel=0.02)
    assert est_clip[1] > est_full[1] * 1.3


def test_fuse_stereo_and_size_across_0_to_14m_bands():
    from humanoid_ball_chase.depth_projection import (
        MonocularDepthConfig,
        OnlineBoxScaleCalibrator,
        point_from_color_box_fused,
    )

    cal = _make_d435_cal(1280, 720)
    k = cal.k_color
    cfg = MonocularDepthConfig(ball_diameter_m=0.19, stereo_fuse_min_m=3.5, stereo_max_m=6.0)
    empty_depth = np.zeros((480, 640), dtype=np.float32)

    # 1. Near field (2.0 m): stereo dominates and stays front-surface (is_center=False).
    depth_near = np.full((720, 1280), 2.0, dtype=np.float32)
    bw_near = float(k[0, 0]) * 0.19 / 2.095
    out_near = point_from_color_box_fused(
        640.0, 360.0, bw_near, bw_near, depth_near, k, 1280, 720, mono_cfg=cfg, ball_radius_m=0.095
    )
    assert out_near is not None
    pt_near, f_near = out_near
    assert f_near.source == 'stereo' and f_near.is_center is False
    assert pt_near[4] == pytest.approx(2.0, abs=1e-3)

    # 2. Background wall spike at near range (stereo=5.5 m, box says 2.0 m) -> rejected to mono_size!
    depth_spike = np.full((720, 1280), 5.5, dtype=np.float32)
    out_spike = point_from_color_box_fused(
        640.0, 360.0, bw_near, bw_near, depth_spike, k, 1280, 720, mono_cfg=cfg, ball_radius_m=0.095
    )
    assert out_spike is not None
    pt_spike, f_spike = out_spike
    assert f_spike.source == 'mono_size' and f_spike.is_center is True
    assert pt_spike[4] == pytest.approx(2.095, rel=0.02)

    # 3. Transition band (4.8 m): inverse-variance fusion ('fused', is_center=True).
    depth_mid = np.full((720, 1280), 4.9, dtype=np.float32)  # center ~4.995 m
    bw_mid = float(k[0, 0]) * 0.19 / 4.7
    out_mid = point_from_color_box_fused(
        640.0, 360.0, bw_mid, bw_mid, depth_mid, k, 1280, 720, mono_cfg=cfg, ball_radius_m=0.095
    )
    assert out_mid is not None
    pt_mid, f_mid = out_mid
    assert f_mid.source == 'fused' and f_mid.is_center is True
    assert 4.7 < pt_mid[4] < 4.995

    # 4. Far field (12 m) with zero native depth -> seamless monocular apparent-size fallback!
    bw_far = float(k[0, 0]) * 0.19 / 12.0
    out_far = point_from_color_box_fused(
        640.0, 360.0, bw_far, bw_far, empty_depth, k, 1280, 720,
        depth_cal=cal, mono_cfg=cfg, ball_radius_m=0.095,
    )
    assert out_far is not None
    pt_far, f_far = out_far
    assert f_far.source == 'mono_size' and f_far.is_center is True
    assert pt_far[4] == pytest.approx(12.0, rel=0.01)

    # 5. Online box scale calibrator absorbs systematic +12 % loose YOLO bbox bias.
    calibrator = OnlineBoxScaleCalibrator(initial_scale=1.0, min_samples=5)
    for _ in range(8):
        bw_loose = (float(k[0, 0]) * 0.19 / 2.095) * 1.12
        point_from_color_box_fused(
            640.0, 360.0, bw_loose, bw_loose, depth_near, k, 1280, 720,
            mono_cfg=cfg, calibrator=calibrator, ball_radius_m=0.095,
        )
    assert calibrator.scale == pytest.approx(1.0 / 1.12, rel=0.02)
    bw_far_loose = (float(k[0, 0]) * 0.19 / 10.0) * 1.12
    out_cal = point_from_color_box_fused(
        640.0, 360.0, bw_far_loose, bw_far_loose, empty_depth, k, 1280, 720,
        depth_cal=cal, mono_cfg=cfg, calibrator=calibrator, ball_radius_m=0.095,
    )
    assert out_cal is not None
    assert out_cal[0][4] == pytest.approx(10.0, rel=0.02)


def test_isaac_detection_source_mono_fallback_only_for_ball_class():
    vision_msgs = pytest.importorskip('vision_msgs.msg')
    from humanoid_ball_chase.depth_projection import MonocularDepthConfig
    from humanoid_ball_chase.isaac_detections import IsaacDetectionSource

    w, h = 1280, 720
    k = np.array([[920.0, 0.0, 640.0], [0.0, 920.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    zero_depth = np.zeros((h, w), dtype=np.float32)

    class _Stamp:
        sec = 42
        nanosec = 0

    def _det_msg(cls_id: str, u: float, v: float, bw: float, bh: float):
        scale = min(640.0 / w, 640.0 / h)
        pad_x, pad_y = (640.0 - w * scale) / 2.0, (640.0 - h * scale) / 2.0
        msg = vision_msgs.Detection2DArray()
        msg.header.stamp.sec = 42
        det = vision_msgs.Detection2D()
        hyp = vision_msgs.ObjectHypothesisWithPose()
        hyp.hypothesis.class_id = cls_id
        hyp.hypothesis.score = 0.85
        det.results.append(hyp)
        det.bbox.center.position.x = u * scale + pad_x
        det.bbox.center.position.y = v * scale + pad_y
        det.bbox.size_x = bw * scale
        det.bbox.size_y = bh * scale
        msg.detections.append(det)
        return msg

    cfg = MonocularDepthConfig(ball_diameter_m=0.19)
    bw_10m = 920.0 * 0.19 / 10.0

    # Ball (class 0) at 10 m with zero stereo depth -> recovers 10 m via monocular apparent size.
    ball_src = IsaacDetectionSource(class_id=0, wait_s=0.0, mono_size_cfg=cfg, ball_radius_m=0.095)
    ball_src.on_detections(_det_msg('0', 640.0, 360.0, bw_10m, bw_10m))
    pt = ball_src.detect(rgb, zero_depth, k, _Stamp())
    assert pt is not None
    assert pt[4] == pytest.approx(10.0, rel=0.01)
    assert ball_src.last_depth_source == 'mono_size'
    assert ball_src.last_depth_is_center is True

    # Robot (class 2) must NOT use FIFA-3 ball diameter fallback.
    robot_src = IsaacDetectionSource(class_id=2, wait_s=0.0, mono_size_cfg=cfg, ball_radius_m=0.095)
    robot_src.on_detections(_det_msg('2', 640.0, 360.0, 80.0, 140.0))
    assert robot_src.detect(rgb, zero_depth, k, _Stamp()) is None
