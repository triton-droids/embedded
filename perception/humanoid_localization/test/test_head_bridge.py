"""Unit tests for pico_head_bridge kinematics, LSM6DSO scaling, and clock sync."""
import math
import pathlib
import py_compile

import numpy as np
import pytest

from humanoid_localization.head_bridge import (
    BodyImuAttitudeFilter,
    ClockSync,
    TICKS_US_MOD,
    camera_to_imu_extrinsic,
    decode_lsm6dso,
    decode_mpu9250,
    head_fk_camera_in_base,
    compute_follow_through_target,
    compute_gyro_compensated_ball_vel,
    compute_scan_bounds,
    compute_visual_track_targets,
    ticks_to_rad,
)


def test_pico_stream_script_syntax():
    path = pathlib.Path(__file__).resolve().parents[1] / 'humanoid_localization' / 'pico_head_stream_mpy.py'
    py_compile.compile(str(path), doraise=True)


def test_decode_lsm6dso_units():
    # +1g on Z at +-4g (0.122 mg/LSB -> ~8197 LSB) and +50 deg/s on X (17.5 mdps/LSB -> ~2857 LSB)
    gyro, accel = decode_lsm6dso(2857, 0, -2857, 0, 0, 8197)
    assert math.isclose(gyro[0], math.radians(50.0), rel_tol=1e-3)
    assert math.isclose(gyro[2], -math.radians(50.0), rel_tol=1e-3)
    assert math.isclose(accel[2], 9.80665, rel_tol=1e-3)


def test_ticks_to_rad_sign_and_offset():
    assert math.isclose(ticks_to_rad(2048, sign=1.0), 0.0, abs_tol=1e-9)
    assert math.isclose(ticks_to_rad(3072, sign=1.0), math.pi / 2.0, abs_tol=1e-6)
    assert math.isclose(ticks_to_rad(3072, sign=-1.0), -math.pi / 2.0, abs_tol=1e-6)
    assert math.isclose(ticks_to_rad(2048, sign=1.0, offset_rad=0.1), 0.1, abs_tol=1e-9)


def test_head_fk_zero_and_yaw_90():
    t0 = head_fk_camera_in_base(0.0, 0.0)
    # At yaw=0, pitch=0: camera_link is at (-0.0175, 0.0583, 0.141) with +X_cam = +Y_head (yaw +pi/2)
    np.testing.assert_allclose(t0[:3, 3], [-0.0175, 0.0583, 0.141], atol=1e-6)
    np.testing.assert_allclose(t0[:3, 0], [0.0, 1.0, 0.0], atol=1e-6)

    # Yaw +pi/2 turns camera to the robot's left (-X_head)
    t_left = head_fk_camera_in_base(math.pi / 2.0, 0.0)
    np.testing.assert_allclose(t_left[:3, 0], [-1.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(t_left[:3, 3], [-0.0583, -0.0175, 0.141], atol=1e-6)


def test_camera_to_imu_extrinsic_is_rigid():
    t = camera_to_imu_extrinsic()
    np.testing.assert_allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-9)
    # In camera_link (+X forward = +Y_pitch, +Y left = -X_pitch, +Z up = +Z_pitch):
    # imu - camera in pitch frame = (+0.0175, -0.0408, +0.0098) -> (-0.0408, -0.0175, +0.0098) in camera_link
    np.testing.assert_allclose(t[:3, 3], [-0.0408, -0.0175, 0.0098], atol=1e-6)


def test_clock_sync_monotonic_and_wraparound():
    sync = ClockSync(alpha=0.05)
    t_host = 1700000000.0
    raw = TICKS_US_MOD - 25_000  # 25 ms before 30-bit wraparound
    stamps = []
    for k in range(20):
        # Inject +-3 ms USB jitter in host receive time
        jitter = 0.003 if (k % 2 == 0) else -0.003
        stamps.append(sync.map_stamp((raw + k * 10_000) % TICKS_US_MOD, t_host + k * 0.01 + jitter))
    dts = [stamps[i + 1] - stamps[i] for i in range(len(stamps) - 1)]
    assert all(dt > 0.0 for dt in dts)
    assert all(0.008 <= dt <= 0.012 for dt in dts)


def test_visual_track_targets_upside_down_signs_and_deadband():
    # Ball in upright view is RIGHT (+150 px) and BELOW (+100 px) center
    # -> in raw upside-down 640x480 image: cx = 320 - 150 = 170, cy = 240 - 100 = 140
    y_goal, p_goal, ey, ep = compute_visual_track_targets(
        cx=170.0, cy=140.0, img_w=640.0, img_h=480.0,
        fx=605.0, fy=605.0, cx0=320.0, cy0=240.0,
        upside_down=True,
        yaw_pos=2048, yaw_min=1323, yaw_max=3229,
        pitch_pos=1850, pitch_min=915, pitch_max=2721,
    )
    assert ey > 10.0 and ep > 7.0
    # Turn RIGHT -> yaw tick increases; tilt DOWN -> pitch tick decreases
    assert y_goal is not None and y_goal > 2048
    assert p_goal is not None and p_goal < 1850

    # Inside 2 deg deadband -> returns None (hold steady, no buzz)
    y0, p0, _, _ = compute_visual_track_targets(
        cx=315.0, cy=245.0, img_w=640.0, img_h=480.0,
        fx=605.0, fy=605.0, cx0=320.0, cy0=240.0,
        upside_down=True,
        yaw_pos=2048, yaw_min=1323, yaw_max=3229,
        pitch_pos=1850, pitch_min=915, pitch_max=2721,
    )
    assert y0 is None and p0 is None

    # Soft limits strictly clamp even near boundary
    yc, pc, _, _ = compute_visual_track_targets(
        cx=20.0, cy=20.0, img_w=640.0, img_h=480.0,
        fx=605.0, fy=605.0, cx0=320.0, cy0=240.0,
        upside_down=True,
        yaw_pos=3220, yaw_min=1323, yaw_max=3229,
        pitch_pos=920, pitch_min=915, pitch_max=2721,
    )
    assert yc == 3229
    assert pc == 915


def test_gyro_compensated_ball_vel_cancels_head_motion():
    # Stationary ball at image center while camera pans RIGHT at 1.0 rad/s (gz = -1.0):
    # in upright view du_dot = -fx * 1.0 = -605 px/s -> in upside-down raw frame vx = +605 px/s.
    wy, wp = compute_gyro_compensated_ball_vel(
        cx=320.0, cy=240.0, vx_px_s=605.0, vy_px_s=0.0,
        fx=605.0, fy=605.0, cx0=320.0, cy0=240.0,
        upside_down=True, gyro_y_rad_s=0.0, gyro_z_rad_s=-1.0,
    )
    assert math.isclose(wy, 0.0, abs_tol=1e-4)
    assert math.isclose(wp, 0.0, abs_tol=1e-4)

    # Stationary ball while camera tilts DOWN at 0.5 rad/s (gy = +0.5):
    # ball moves UP in upright view (dv_dot = -302.5) -> raw vy = +302.5 px/s.
    wy2, wp2 = compute_gyro_compensated_ball_vel(
        cx=320.0, cy=240.0, vx_px_s=0.0, vy_px_s=302.5,
        fx=605.0, fy=605.0, cx0=320.0, cy0=240.0,
        upside_down=True, gyro_y_rad_s=0.5, gyro_z_rad_s=0.0,
    )
    assert math.isclose(wy2, 0.0, abs_tol=1e-4)
    assert math.isclose(wp2, 0.0, abs_tol=1e-4)

    # Truly moving ball moving RIGHT at +30 deg/s with stationary head (gyro = 0):
    # du_dot = +fx * tan(30 deg/s) ~ +316.78 px/s -> raw vx = -316.78 px/s.
    wy3, wp3 = compute_gyro_compensated_ball_vel(
        cx=320.0, cy=240.0, vx_px_s=-605.0 * math.radians(30.0), vy_px_s=0.0,
        fx=605.0, fy=605.0, cx0=320.0, cy0=240.0,
        upside_down=True, gyro_y_rad_s=0.0, gyro_z_rad_s=0.0,
    )
    assert math.isclose(wy3, 30.0, abs_tol=0.1)
    assert math.isclose(wp3, 0.0, abs_tol=0.1)


def test_visual_track_lead_prediction_clamped():
    # Ball centered (0 deg error) but moving RIGHT with +4 deg lead -> turns right (> 2048)
    y_goal, p_goal, ey, ep = compute_visual_track_targets(
        cx=320.0, cy=240.0, img_w=640.0, img_h=480.0,
        fx=605.0, fy=605.0, cx0=320.0, cy0=240.0,
        upside_down=True,
        yaw_pos=2048, yaw_min=1323, yaw_max=3229,
        pitch_pos=1850, pitch_min=915, pitch_max=2721,
        lead_yaw_deg=5.0, lead_pitch_deg=0.0,
    )
    assert math.isclose(ey, 0.0, abs_tol=1e-6)
    assert y_goal is not None and y_goal > 2048
    assert p_goal is None


def test_follow_through_and_scan_bounds():
    # Ball exited RIGHT (+20 deg) moving RIGHT (+15 deg/s) and slightly DOWN (+10 deg)
    gy, gp, scan_dir = compute_follow_through_target(
        last_err_yaw_deg=20.0, last_err_pitch_deg=10.0,
        last_world_vel_yaw_dps=15.0, last_world_vel_pitch_dps=5.0,
        yaw_pos=2100, yaw_min=1323, yaw_max=3229,
        pitch_pos=1800, pitch_min=915, pitch_max=2721,
    )
    assert gy > 2300 and gy <= 3229
    assert gp < 1800 and gp >= 915
    assert scan_dir == 1

    # Ball exited LEFT (-18 deg) moving LEFT (-20 deg/s) -> chases LEFT (< yaw_pos)
    gy2, _, scan_dir2 = compute_follow_through_target(
        last_err_yaw_deg=-18.0, last_err_pitch_deg=0.0,
        last_world_vel_yaw_dps=-20.0, last_world_vel_pitch_dps=0.0,
        yaw_pos=2000, yaw_min=1323, yaw_max=3229,
        pitch_pos=1800, pitch_min=915, pitch_max=2721,
    )
    assert gy2 < 1800 and gy2 >= 1323
    assert scan_dir2 == -1

    # Scan bounds strictly respect soft_min / soft_max with safety margin
    lo, hi = compute_scan_bounds(1323, 3229)
    assert 1323 < lo < 2048 < hi < 3229


def test_decode_mpu9250_and_ground_attitude_calibration():
    # +1g on Z (+-4g -> 8192 LSB) and +50 deg/s on X (+-500 dps -> 3275 LSB)
    gyro, accel = decode_mpu9250(3275, 0, -3275, 0, 0, 8192)
    assert math.isclose(gyro[0], math.radians(50.0), rel_tol=1e-3)
    assert math.isclose(accel[2], 9.80665, rel_tol=1e-3)

    # Mounted upside-down & slightly tilted with constant gyro bias: stationary calibration zeroes R/P/Y.
    filt = BodyImuAttitudeFilter(cal_samples=20, kp=1.5)
    bias = (0.04, -0.03, 0.02)
    g_tilted = (1.5, -0.8, -9.65)  # upside-down & tilted board
    for k in range(20):
        out = filt.update(k * 0.01, bias, g_tilted)
        assert out is None
    assert filt.calibrated

    # Stationary after calibration -> stays level (R=0, P=0, Y=0) despite constant gyro bias.
    for k in range(20, 120):
        out = filt.update(k * 0.01, bias, g_tilted)
        assert out is not None
    r, p, y = filt.rpy_deg()
    assert abs(r) < 0.2 and abs(p) < 0.2 and abs(y) < 0.2

    # Pitch body nose-down by +15 deg -> gravity in calibrated body frame is (-sin 15, 0, cos 15)*g.
    theta = math.radians(15.0)
    a_pitched_cal = np.array([-math.sin(theta), 0.0, math.cos(theta)]) * 9.80665
    a_pitched_raw = tuple(filt.R_mount.T @ a_pitched_cal)
    for k in range(120, 420):
        filt.update(k * 0.01, bias, a_pitched_raw)
    r2, p2, _ = filt.rpy_deg()
    assert abs(r2) < 0.5
    assert abs(p2 - 15.0) < 0.8
