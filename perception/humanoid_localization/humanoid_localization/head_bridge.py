"""ROS 2 host bridge for the RP2040 head MCU (STS3215 yaw/pitch + LSM6DSO IMU)
with optional built-in Web Slider Controller sharing the single serial owner.

Because only one process may own ``/dev/ttyACM0``, embedding the optional
Web UI server (``enable_web_ui:=true``) inside ``pico_head_bridge`` lets the
operator smoothly pan/tilt the STS3215 gimbal from a browser while simultaneously
streaming 100 Hz ``/head/imu``, 50 Hz ``/joint_states``, and dynamic TF
``base_frame -> camera_link`` + ``camera_link -> head_imu_link`` for cuVSLAM VIO.

Safety guarantees:
  - Starts strictly with Torque OFF (``Torque_Enable = 0``).
  - Hard speed ceiling: 650 ticks/s (<= 1.00 rad/s), default 300 ticks/s (~0.46 rad/s).
  - Double limit clamping (host soft limits inside EEPROM bounds + Pico EEPROM clamp).
  - Fail-closed E-STOP latch: rejects move/center/torque-enable with HTTP 409 until released.
  - Clean shutdown cuts torque on all servos (individual + broadcast 0xFE).
"""
from __future__ import annotations

import json
import math
import mimetypes
import pathlib
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional
from urllib.parse import unquote, urlsplit

import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped, TransformStamped, Vector3Stamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image as RosImage, Imu, JointState
try:
    from vision_msgs.msg import Detection2D as RosDetection2D, Detection2DArray as RosDetection2DArray
except ImportError:  # pragma: no cover - optional when vision_msgs is absent
    RosDetection2D = None
    RosDetection2DArray = None
from std_msgs.msg import String
from rclpy.time import Time
from tf2_ros import Buffer, StaticTransformBroadcaster, TransformBroadcaster, TransformException, TransformListener

from .ball_ekf import (
    BallCandidate,
    BallEKF3D,
    DEFAULT_T_CAM_OPT,
    build_zigzag_scan_waypoints,
    classify_ball_loss,
    invert_se3,
    quat_to_matrix,
    solve_head_look_at_ik,
)
from .causal_tracker import CausalBallReasoner, SceneObjectDetection, analyze_depth_occluder
from .depth_projection import (
    DepthColorCalibration,
    parse_extrinsics_msg,
    project_color_pixel_to_depth,
    sample_depth_in_color_roi,
    try_import_extrinsics_msg,
)
from .fusion import matrix_to_quat, transform


def _stamp_to_sec(stamp) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9

# ST LSM6DSO sensitivities matching pico_head_stream_mpy.py:
#   CTRL1_XL = 0x58 -> +-4g, 0.122 mg/LSB
#   CTRL2_G  = 0x54 -> +-500 dps, 17.50 mdps/LSB
G_TO_M_S2 = 9.80665
LSM6DSO_ACCEL_SCALE = 0.000122 * G_TO_M_S2
LSM6DSO_GYRO_SCALE = 0.0175 * math.pi / 180.0
MPU9250_ACCEL_SCALE = G_TO_M_S2 / 8192.0
MPU9250_GYRO_SCALE = (math.pi / 180.0) / 65.5

STS_TICKS_PER_REV = 4096
STS_CENTER_TICK = 2048
SPEED_DEFAULT = 380
SPEED_MIN = 30
SPEED_MAX = 650
ACC_DEFAULT = 8
ESTOP_MSG = 'E-STOP is latched; release E-STOP first.'

TICKS_US_MOD = 1 << 30
TICKS_US_HALF = 1 << 29

DEFAULT_PITCH_XYZ = (0.0, 0.05, 0.141)
DEFAULT_CAMERA_XYZ = (-0.0175, 0.0083, 0.0)
DEFAULT_CAMERA_RPY = (0.0, 0.0, math.pi / 2.0)
DEFAULT_IMU_XYZ = (0.0, -0.0325, 0.0098)
DEFAULT_IMU_RPY = (0.0, 0.0, 0.0)

STREAM_SCRIPT_PATH = pathlib.Path(__file__).with_name('pico_head_stream_mpy.py')


def _find_static_dir() -> pathlib.Path:
    for candidate in (
        pathlib.Path(__file__).resolve().parent.parent / 'static',
        pathlib.Path(__file__).resolve().parent / 'static',
    ):
        if candidate.is_dir():
            return candidate
    try:
        from ament_index_python.packages import get_package_share_directory
        share = pathlib.Path(get_package_share_directory('humanoid_localization')) / 'static'
        if share.is_dir():
            return share
    except Exception:
        pass
    return pathlib.Path(__file__).resolve().parent.parent / 'static'


def rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Intrinsic Z-Y-X / extrinsic X-Y-Z (URDF RPY) rotation matrix."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=float)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=float)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    return rz @ ry @ rx


def decode_lsm6dso(
    gx: int, gy: int, gz: int, ax: int, ay: int, az: int
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Convert raw signed 16-bit LSM6DSO readings into (gyro rad/s, accel m/s^2)."""
    gyro = (gx * LSM6DSO_GYRO_SCALE, gy * LSM6DSO_GYRO_SCALE, gz * LSM6DSO_GYRO_SCALE)
    accel = (ax * LSM6DSO_ACCEL_SCALE, ay * LSM6DSO_ACCEL_SCALE, az * LSM6DSO_ACCEL_SCALE)
    return gyro, accel


def decode_mpu9250(
    gx: int, gy: int, gz: int, ax: int, ay: int, az: int
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Convert raw signed 16-bit MPU9250/6500 readings (+-500 dps, +-4g) into SI units."""
    gyro = (gx * MPU9250_GYRO_SCALE, gy * MPU9250_GYRO_SCALE, gz * MPU9250_GYRO_SCALE)
    accel = (ax * MPU9250_ACCEL_SCALE, ay * MPU9250_ACCEL_SCALE, az * MPU9250_ACCEL_SCALE)
    return gyro, accel


def _align_vector_to_z(v: np.ndarray) -> np.ndarray:
    """Minimum-angle 3x3 rotation R such that R @ (v / |v|) = [0, 0, 1]."""
    norm = float(np.linalg.norm(v))
    if norm < 1e-6:
        return np.eye(3, dtype=float)
    u = v / norm
    z = np.array([0.0, 0.0, 1.0], dtype=float)
    dot = float(np.clip(np.dot(u, z), -1.0, 1.0))
    if dot > 1.0 - 1e-9:
        return np.eye(3, dtype=float)
    if dot < -1.0 + 1e-9:
        return np.diag([1.0, -1.0, -1.0])
    axis = np.cross(u, z)
    s = float(np.linalg.norm(axis))
    K = np.array([
        [0.0, -axis[2], axis[1]],
        [axis[2], 0.0, -axis[0]],
        [-axis[1], axis[0], 0.0],
    ], dtype=float)
    return np.eye(3, dtype=float) + K + (K @ K) * ((1.0 - dot) / (s * s))


class BodyImuAttitudeFilter:
    """6-DOF gravity-referenced attitude filter (no magnetometer) with stationary ground calibration.

    During the initial ``cal_samples`` stationary samples (default 100 = 1.0 s @ 100 Hz),
    estimates 3-axis gyro bias and a mounting-tilt alignment ``R_mount`` mapping the
    stationary gravity vector to ``+Z`` so the calibrated body frame starts level (R=0, P=0, Y=0).
    After calibration, runs Mahony proportional gravity feedback on Roll/Pitch + ZUPT bias tracking.
    """

    def __init__(self, cal_samples: int = 100, kp: float = 1.5):
        self.cal_samples = max(10, int(cal_samples))
        self.kp = float(kp)
        self._cal_gyros: list[np.ndarray] = []
        self._cal_accels: list[np.ndarray] = []
        self.calibrated = False
        self.gyro_bias = np.zeros(3, dtype=float)
        self.R_mount = np.eye(3, dtype=float)
        self.q = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)  # (w, x, y, z)
        self._last_t: Optional[float] = None

    def update(
        self,
        stamp_s: float,
        gyro_rad_s: tuple[float, float, float],
        accel_m_s2: tuple[float, float, float],
    ) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Feed one raw sample; returns (q_wxyz, gyro_cal, accel_cal) once calibrated."""
        g_raw = np.asarray(gyro_rad_s, dtype=float)
        a_raw = np.asarray(accel_m_s2, dtype=float)
        if not self.calibrated:
            self._cal_gyros.append(g_raw)
            self._cal_accels.append(a_raw)
            self._last_t = stamp_s
            if len(self._cal_gyros) >= self.cal_samples:
                self.gyro_bias = np.mean(self._cal_gyros, axis=0)
                g_mean = np.mean(self._cal_accels, axis=0)
                self.R_mount = _align_vector_to_z(g_mean)
                self.q = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
                self.calibrated = True
                self._cal_gyros.clear()
                self._cal_accels.clear()
            return None

        dt = 0.01 if self._last_t is None else float(stamp_s - self._last_t)
        self._last_t = stamp_s
        if dt <= 0.0 or dt > 0.2:
            dt = 0.01

        g_corr = g_raw - self.gyro_bias
        gyro_cal = self.R_mount @ g_corr
        accel_cal = self.R_mount @ a_raw
        a_norm = float(np.linalg.norm(accel_cal))

        # Stationary ZUPT: adapt gyro bias slowly & suppress noise-induced yaw creep.
        if float(np.linalg.norm(gyro_cal)) < 0.025 and abs(a_norm - G_TO_M_S2) < 0.35:
            self.gyro_bias = self.gyro_bias + 0.005 * g_corr
            gyro_eff = np.zeros(3, dtype=float)
        else:
            gyro_eff = gyro_cal.copy()

        # Mahony gravity-referenced Roll/Pitch feedback (no magnetometer).
        w, x, y, z = self.q
        if 0.85 * G_TO_M_S2 < a_norm < 1.15 * G_TO_M_S2:
            a_hat = accel_cal / a_norm
            # Predicted +Z_world gravity vector expressed in current body frame:
            v = np.array([
                2.0 * (x * z - w * y),
                2.0 * (w * x + y * z),
                w * w - x * x - y * y + z * z,
            ], dtype=float)
            err = np.cross(a_hat, v)
            gyro_eff = gyro_eff + self.kp * err

        wx, wy, wz = gyro_eff
        q_dot = 0.5 * np.array([
            -x * wx - y * wy - z * wz,
            w * wx + y * wz - z * wy,
            w * wy - x * wz + z * wx,
            w * wz + x * wy - y * wx,
        ], dtype=float)
        q_next = self.q + q_dot * dt
        qn = float(np.linalg.norm(q_next))
        if qn > 1e-9:
            self.q = q_next / qn
            if self.q[0] < 0.0:
                self.q = -self.q
        return self.q.copy(), gyro_cal, accel_cal

    def rpy_deg(self) -> tuple[float, float, float]:
        w, x, y, z = self.q
        roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
        pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
        yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        return math.degrees(roll), math.degrees(pitch), math.degrees(yaw)


def ticks_to_rad(ticks: int, sign: float = 1.0, offset_rad: float = 0.0) -> float:
    """Convert STS3215 raw encoder tick [0..4095] around 2048 to joint angle in radians."""
    return ((int(ticks) - STS_CENTER_TICK) * (2.0 * math.pi / STS_TICKS_PER_REV)) * float(sign) + float(offset_rad)


def ticks_to_deg(ticks: Optional[int]) -> Optional[float]:
    if ticks is None:
        return None
    return round((int(ticks) - STS_CENTER_TICK) * 360.0 / STS_TICKS_PER_REV, 2)


def _clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def compute_gyro_compensated_ball_vel(
    *,
    cx: float,
    cy: float,
    vx_px_s: float,
    vy_px_s: float,
    fx: float,
    fy: float,
    cx0: float,
    cy0: float,
    upside_down: bool,
    gyro_y_rad_s: float = 0.0,
    gyro_z_rad_s: float = 0.0,
) -> tuple[float, float]:
    """Estimate ball world angular velocity (deg/s) after subtracting camera gyro motion.

    In REP-103 upright IMU frame (+X forward, +Y left, +Z up):
      - Camera panning RIGHT is gz < 0, which moves a stationary target LEFT (du_dot < 0),
        so world_yaw_rate = img_yaw_rate - gz  (+ = ball moving RIGHT in world).
      - Camera tilting DOWN is gy > 0, which moves a stationary target UP (dv_dot < 0),
        so world_pitch_rate = img_pitch_rate + gy  (+ = ball moving DOWN in world).
    """
    if fx <= 1.0 or fy <= 1.0:
        return 0.0, 0.0
    du = -(cx - cx0) if upside_down else (cx - cx0)
    dv = -(cy - cy0) if upside_down else (cy - cy0)
    du_dot = -vx_px_s if upside_down else vx_px_s
    dv_dot = -vy_px_s if upside_down else vy_px_s
    img_yaw_rad_s = (du_dot * fx) / (fx * fx + du * du)
    img_pitch_rad_s = (dv_dot * fy) / (fy * fy + dv * dv)
    world_yaw_rad_s = img_yaw_rad_s - gyro_z_rad_s
    world_pitch_rad_s = img_pitch_rad_s + gyro_y_rad_s
    return math.degrees(world_yaw_rad_s), math.degrees(world_pitch_rad_s)


def compute_visual_track_targets(
    *,
    cx: float,
    cy: float,
    img_w: float,
    img_h: float,
    fx: float,
    fy: float,
    cx0: float,
    cy0: float,
    upside_down: bool,
    yaw_pos: int,
    yaw_min: int,
    yaw_max: int,
    pitch_pos: int,
    pitch_min: int,
    pitch_max: int,
    yaw_sign: float = 1.0,
    pitch_sign: float = -1.0,
    kp_yaw: float = 0.45,
    kp_pitch: float = 0.45,
    deadband_deg: float = 2.0,
    max_step_deg: float = 8.0,
    lead_yaw_deg: float = 0.0,
    lead_pitch_deg: float = 0.0,
    max_lead_deg: float = 6.0,
) -> tuple[Optional[int], Optional[int], float, float]:
    """Compute damped incremental STS3215 yaw/pitch tick targets from 2D pixel center.

    ``(cx, cy)`` is in raw sensor coordinates; when ``upside_down`` is True the
    upright image error is negated so right-of-center is +du and below-center is +dv.
    Optional ``lead_yaw_deg`` / ``lead_pitch_deg`` adds clamped feedforward lead angle
    (deg) from gyro-compensated world target velocity.
    """
    if fx <= 1.0 or fy <= 1.0 or img_w <= 1.0 or img_h <= 1.0:
        return None, None, 0.0, 0.0
    du = -(cx - cx0) if upside_down else (cx - cx0)
    dv = -(cy - cy0) if upside_down else (cy - cy0)
    err_yaw_deg = math.degrees(math.atan2(du, fx))
    err_pitch_deg = math.degrees(math.atan2(dv, fy))

    total_yaw_err = err_yaw_deg + _clamp(lead_yaw_deg, -max_lead_deg, max_lead_deg)
    total_pitch_err = err_pitch_deg + _clamp(lead_pitch_deg, -max_lead_deg, max_lead_deg)
    ticks_per_deg = STS_TICKS_PER_REV / 360.0

    def _axis_goal(err_deg: float, pos: int, lo: int, hi: int, sign: float, kp: float) -> Optional[int]:
        if abs(err_deg) <= deadband_deg:
            return None
        eff = err_deg - math.copysign(deadband_deg, err_deg)
        step_deg = _clamp(sign * kp * eff, -max_step_deg, max_step_deg)
        return int(_clamp(int(round(pos + step_deg * ticks_per_deg)), lo, hi))

    yaw_goal = _axis_goal(total_yaw_err, yaw_pos, yaw_min, yaw_max, yaw_sign, kp_yaw)
    pitch_goal = _axis_goal(total_pitch_err, pitch_pos, pitch_min, pitch_max, pitch_sign, kp_pitch)
    return yaw_goal, pitch_goal, err_yaw_deg, err_pitch_deg


def compute_follow_through_target(
    *,
    last_err_yaw_deg: float,
    last_err_pitch_deg: float,
    last_world_vel_yaw_dps: float,
    last_world_vel_pitch_dps: float,
    yaw_pos: int,
    yaw_min: int,
    yaw_max: int,
    pitch_pos: int,
    pitch_min: int,
    pitch_max: int,
    yaw_sign: float = 1.0,
    pitch_sign: float = -1.0,
    min_deg: float = 18.0,
    max_yaw_deg: float = 34.0,
    max_pitch_deg: float = 14.0,
) -> tuple[int, int, int]:
    """Compute a bounded look-ahead target in the ball's last exit direction.

    Returns ``(yaw_goal, pitch_goal, preferred_scan_dir)`` where
    ``preferred_scan_dir`` is ``+1`` (increasing yaw tick / right) or ``-1`` (left).
    """
    ticks_per_deg = STS_TICKS_PER_REV / 360.0
    cue_yaw = last_err_yaw_deg + 0.35 * last_world_vel_yaw_dps
    cue_pitch = last_err_pitch_deg + 0.25 * last_world_vel_pitch_dps

    if abs(cue_yaw) >= 4.0:
        step_yaw = math.copysign(_clamp(min_deg + 0.55 * abs(cue_yaw), min_deg, max_yaw_deg), cue_yaw) * yaw_sign
        scan_dir = 1 if step_yaw >= 0.0 else -1
    else:
        step_yaw = 0.0
        scan_dir = 1 if (yaw_pos <= STS_CENTER_TICK) else -1

    if abs(cue_pitch) >= 5.0:
        step_pitch = math.copysign(_clamp(0.55 * abs(cue_pitch), 5.0, max_pitch_deg), cue_pitch) * pitch_sign
    else:
        step_pitch = 0.0

    yaw_goal = int(_clamp(int(round(yaw_pos + step_yaw * ticks_per_deg)), yaw_min, yaw_max))
    pitch_goal = int(_clamp(int(round(pitch_pos + step_pitch * ticks_per_deg)), pitch_min, pitch_max))
    return yaw_goal, pitch_goal, scan_dir


def compute_scan_bounds(yaw_min: int, yaw_max: int, half_span_ticks: int = 680, margin_ticks: int = 60) -> tuple[int, int]:
    """Compute safe horizontal yaw scan endpoints strictly inside soft limits."""
    safe_lo = yaw_min + margin_ticks
    safe_hi = yaw_max - margin_ticks
    if safe_lo >= safe_hi:
        return yaw_min, yaw_max
    lo = max(safe_lo, STS_CENTER_TICK - half_span_ticks)
    hi = min(safe_hi, STS_CENTER_TICK + half_span_ticks)
    if lo >= hi:
        return safe_lo, safe_hi
    return lo, hi


def head_fk_camera_in_base(
    yaw_rad: float,
    pitch_rad: float,
    mount_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
    mount_rpy: tuple[float, float, float] = (0.0, 0.0, 0.0),
    pitch_xyz: tuple[float, float, float] = DEFAULT_PITCH_XYZ,
    camera_xyz: tuple[float, float, float] = DEFAULT_CAMERA_XYZ,
    camera_rpy: tuple[float, float, float] = DEFAULT_CAMERA_RPY,
) -> np.ndarray:
    """Compute 4x4 transform ``T_{base <- camera_link}`` from measured head angles."""
    t_base_head = transform(rpy_to_matrix(*mount_rpy), mount_xyz)
    t_head_yaw = transform(rpy_to_matrix(0.0, 0.0, yaw_rad), (0.0, 0.0, 0.0))
    t_yaw_pitch = transform(rpy_to_matrix(pitch_rad, 0.0, 0.0), pitch_xyz)
    t_pitch_cam = transform(rpy_to_matrix(*camera_rpy), camera_xyz)
    return t_base_head @ t_head_yaw @ t_yaw_pitch @ t_pitch_cam


def camera_to_imu_extrinsic(
    camera_xyz: tuple[float, float, float] = DEFAULT_CAMERA_XYZ,
    camera_rpy: tuple[float, float, float] = DEFAULT_CAMERA_RPY,
    imu_xyz: tuple[float, float, float] = DEFAULT_IMU_XYZ,
    imu_rpy: tuple[float, float, float] = DEFAULT_IMU_RPY,
) -> np.ndarray:
    """Compute static 4x4 transform ``T_{camera_link <- head_imu_link}``."""
    t_pitch_cam = transform(rpy_to_matrix(*camera_rpy), camera_xyz)
    t_pitch_imu = transform(rpy_to_matrix(*imu_rpy), imu_xyz)
    r_pc = t_pitch_cam[:3, :3]
    p_pc = t_pitch_cam[:3, 3]
    t_cam_pitch = transform(r_pc.T, -(r_pc.T @ p_pc))
    return t_cam_pitch @ t_pitch_imu


class ClockSync:
    """Unwrap Pico 30-bit ``ticks_us`` and map smoothly onto the host ROS clock."""

    def __init__(self, alpha: float = 0.02, max_offset_jump_s: float = 0.25):
        self.alpha = float(alpha)
        self.max_offset_jump_s = float(max_offset_jump_s)
        self._last_raw_us: Optional[int] = None
        self._unwrapped_s: float = 0.0
        self._offset_s: Optional[float] = None
        self._last_out_s: Optional[float] = None

    def map_stamp(self, raw_us: int, host_now_s: float) -> float:
        raw_us = int(raw_us) & (TICKS_US_MOD - 1)
        if self._last_raw_us is None:
            self._last_raw_us = raw_us
            self._unwrapped_s = 0.0
            self._offset_s = host_now_s
            self._last_out_s = host_now_s
            return host_now_s

        diff = (raw_us - self._last_raw_us) & (TICKS_US_MOD - 1)
        if diff >= TICKS_US_HALF:
            diff -= TICKS_US_MOD
        self._last_raw_us = raw_us
        if diff > 0:
            self._unwrapped_s += diff * 1e-6

        measured_offset = host_now_s - self._unwrapped_s
        assert self._offset_s is not None
        err = measured_offset - self._offset_s
        if abs(err) > self.max_offset_jump_s:
            self._offset_s = measured_offset
        elif err < 0.0:
            self._offset_s += min(0.15, max(self.alpha, 0.05)) * err
        else:
            self._offset_s += self.alpha * err

        out_s = self._unwrapped_s + self._offset_s
        if self._last_out_s is not None and out_s <= self._last_out_s:
            out_s = self._last_out_s + 1e-6
        self._last_out_s = out_s
        return out_s


def _sec_to_stamp(t_s: float) -> tuple[int, int]:
    sec = int(math.floor(t_s))
    nsec = int(round((t_s - sec) * 1e9))
    if nsec >= 1_000_000_000:
        sec += 1
        nsec -= 1_000_000_000
    return sec, max(0, nsec)


def _matrix_to_tf(parent: str, child: str, mat: np.ndarray, t_s: float) -> TransformStamped:
    msg = TransformStamped()
    sec, nsec = _sec_to_stamp(t_s)
    msg.header.stamp.sec = sec
    msg.header.stamp.nanosec = nsec
    msg.header.frame_id = parent
    msg.child_frame_id = child
    msg.transform.translation.x = float(mat[0, 3])
    msg.transform.translation.y = float(mat[1, 3])
    msg.transform.translation.z = float(mat[2, 3])
    w, x, y, z = matrix_to_quat(mat[:3, :3])
    msg.transform.rotation.w = float(w)
    msg.transform.rotation.x = float(x)
    msg.transform.rotation.y = float(y)
    msg.transform.rotation.z = float(z)
    return msg


def _read_until(ser, marker: bytes, timeout: float) -> bytes:
    buf = bytearray()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        chunk = ser.read(ser.in_waiting or 1)
        if chunk:
            buf.extend(chunk)
            if marker in buf:
                return bytes(buf)
    return bytes(buf)


def build_pico_stream_script(
    *,
    uart_id: int,
    tx_pin: int,
    rx_pin: int,
    baudrate: int,
    yaw_id: int,
    pitch_id: int,
    i2c_id: int,
    sda_pin: int,
    scl_pin: int,
    imu_addr: int,
    enable_imu: bool,
    imu_rate_hz: int,
    servo_div: int,
) -> str:
    code = STREAM_SCRIPT_PATH.read_text(encoding='utf-8')
    lines = []
    for line in code.replace('\r\n', '\n').split('\n'):
        s = line.strip()
        if not s or s.startswith('#'):
            continue
        lines.append(line.rstrip())
    while lines and lines[-1].strip() == 'main()':
        lines.pop()
    lines += [
        f'UART_ID = {int(uart_id)}',
        f'TX_PIN = {int(tx_pin)}',
        f'RX_PIN = {int(rx_pin)}',
        f'BAUDRATE = {int(baudrate)}',
        f'YAW_ID = {int(yaw_id)}',
        f'PITCH_ID = {int(pitch_id)}',
        f'I2C_ID = {int(i2c_id)}',
        f'SDA_PIN = {int(sda_pin)}',
        f'SCL_PIN = {int(scl_pin)}',
        f'IMU_ADDR = {int(imu_addr)}',
        f'ENABLE_IMU = {bool(enable_imu)!r}',
        f'IMU_RATE_HZ = {int(imu_rate_hz)}',
        f'SERVO_DIV = {int(servo_div)}',
        'main()',
    ]
    return '\n'.join(lines) + '\n'


class _MotorState:
    def __init__(self, name: str, mid: int):
        self.name = name
        self.id = mid
        self.pos: Optional[int] = None
        self.target: Optional[int] = None
        self.eeprom_min: Optional[int] = None
        self.eeprom_max: Optional[int] = None
        self.soft_min: Optional[int] = None
        self.soft_max: Optional[int] = None
        self.homing_offset: int = 0
        self.volt: float = 0.0
        self.temp: int = 0
        self.load: int = 0
        self.torque: int = 0
        self.moving: int = 0
        self.invert: bool = False
        self.online: bool = False

    def to_dict(self) -> dict:
        return {
            'name': self.name,
            'id': self.id,
            'pos': self.pos,
            'target': self.target if self.target is not None else self.pos,
            'deg': ticks_to_deg(self.pos),
            'target_deg': ticks_to_deg(self.target if self.target is not None else self.pos),
            'eeprom_min': self.eeprom_min,
            'eeprom_max': self.eeprom_max,
            'soft_min': self.soft_min,
            'soft_max': self.soft_max,
            'homing_offset': self.homing_offset,
            'volt': self.volt,
            'temp': self.temp,
            'load': self.load,
            'torque': self.torque,
            'moving': self.moving,
            'invert': self.invert,
            'online': self.online,
        }


class PicoHeadBridge(Node):
    def __init__(self):
        super().__init__('pico_head_bridge')
        defaults = {
            'port': '/dev/ttyACM0',
            'uart_id': 1, 'tx_pin': 20, 'rx_pin': 21, 'baudrate': 1_000_000,
            'yaw_id': 1, 'pitch_id': 2,
            'yaw_sign': -1.0, 'pitch_sign': 1.0,
            'yaw_offset_rad': 0.0, 'pitch_offset_rad': 0.0,
            'i2c_id': 0, 'sda_pin': 4, 'scl_pin': 5, 'imu_addr': 0x6B,
            'enable_head_imu': True,
            'head_imu_rate_hz': 100.0,
            'servo_rate_div': 2,
            'base_frame': 'base_link',
            'camera_frame': 'camera_link',
            'imu_frame': 'head_imu_link',
            'imu_topic': '/head/imu',
            'body_imu_frame': 'imu_link',
            'body_imu_topic': '/imu/data_raw',
            'joint_states_topic': '/joint_states',
            'publish_tf': True,
            'enable_web_ui': False,
            'web_host': '127.0.0.1',
            'web_port': 8765,
            'track_topic': '/vision/target_track',
            'track_camera_info_topic': '/camera/camera/color/camera_info',
            'track_yaw_sign': 1.0,
            'track_pitch_sign': -1.0,
            'track_kp_yaw': 0.45,
            'track_kp_pitch': 0.45,
            'track_deadband_deg': 2.0,
            'track_max_step_deg': 8.0,
            'track_max_speed': 520,
            'track_velocity_topic': '/vision/target_velocity',
            'track_ball_3d_topic': '/vision/ball_3d_position',
            'align_depth': False,
            'track_depth_topic': '',
            'track_depth_camera_info_topic': '/camera/camera/depth/camera_info',
            'track_extrinsics_topic': '/camera/camera/extrinsics/depth_to_color',
            'track_scene_topic': '/vision/scene_objects',
            'track_raw_detections_topic': '/vision/ball_detections',
            'track_roi_hint_topic': '/vision/ball_roi_hint',
            'odom_topic': '/localization/odom',
            'track_scan_high_pitch_deg': -12.0,
            'track_scan_low_pitch_deg': -36.0,
            'track_yaw_min_margin_ticks': 350,
            'track_yaw_max_margin_ticks': 120,
            'track_pitch_margin_ticks': 30,
            'track_stall_load_thresh': 420,
            'track_timeout_s': 0.45,
            'track_coast_max_s': 0.30,
            'track_coast_gain_scale': 0.70,
            'track_lead_s': 0.09,
            'track_max_lead_deg': 6.0,
            'track_follow_speed': 360,
            'track_follow_timeout_s': 1.4,
            'track_scan_speed': 230,
            'track_scan_max_legs': 4,
            'track_scan_max_rounds': 10,
            'track_scan_cooldown_s': 3.0,
            'track_occlusion_hold_s': 0.45,
            'mount_x': 0.0, 'mount_y': 0.0, 'mount_z': 0.0,
            'mount_roll': 0.0, 'mount_pitch': 0.0, 'mount_yaw': 0.0,
            'pitch_x': DEFAULT_PITCH_XYZ[0], 'pitch_y': DEFAULT_PITCH_XYZ[1], 'pitch_z': DEFAULT_PITCH_XYZ[2],
            'camera_x': DEFAULT_CAMERA_XYZ[0], 'camera_y': DEFAULT_CAMERA_XYZ[1], 'camera_z': DEFAULT_CAMERA_XYZ[2],
            'camera_roll': DEFAULT_CAMERA_RPY[0], 'camera_pitch': DEFAULT_CAMERA_RPY[1], 'camera_yaw': DEFAULT_CAMERA_RPY[2],
            'head_imu_x': DEFAULT_IMU_XYZ[0], 'head_imu_y': DEFAULT_IMU_XYZ[1], 'head_imu_z': DEFAULT_IMU_XYZ[2],
            'head_imu_roll': DEFAULT_IMU_RPY[0], 'head_imu_pitch': DEFAULT_IMU_RPY[1], 'head_imu_yaw': DEFAULT_IMU_RPY[2],
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        self.p = {name: self.get_parameter(name).value for name in defaults}
        if not str(self.p['track_depth_topic']).strip():
            self.p['track_depth_topic'] = (
                '/camera/camera/aligned_depth_to_color/image_raw'
                if bool(self.p['align_depth']) else '/camera/camera/depth/image_rect_raw'
            )

        self.imu_pub = self.create_publisher(Imu, str(self.p['imu_topic']), qos_profile_sensor_data)
        self.body_imu_pub = self.create_publisher(Imu, str(self.p['body_imu_topic']), qos_profile_sensor_data)
        self.joint_pub = self.create_publisher(JointState, str(self.p['joint_states_topic']), 10)
        self.status_pub = self.create_publisher(String, '/head/bridge_status', 2)
        self.roi_hint_pub = self.create_publisher(
            PointStamped, str(self.p['track_roi_hint_topic']), qos_profile_sensor_data
        )
        self.tf_broadcaster = TransformBroadcaster(self)
        self.static_tf_broadcaster = StaticTransformBroadcaster(self)
        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)

        self._publish_static_camera_imu_tf()

        self._stop_evt = threading.Event()
        self._lock = threading.RLock()
        self._connected = False
        self._imu_ok = False
        self._imu_count = 0
        self._body_imu_addr = 0
        self._body_imu_count = 0
        self._body_imu_filter = BodyImuAttitudeFilter(cal_samples=100, kp=1.5)
        self._servo_count = 0
        self._servo_errors = 0
        self._last_imu_t: Optional[float] = None
        self._imu_dt_max_ms = 0.0
        self._last_yaw_rad: Optional[float] = None
        self._last_pitch_rad: Optional[float] = None
        self._last_error: Optional[str] = None
        self._stat_t0 = time.monotonic()

        # Shared motor state & command queues for optional Web Slider UI.
        self._motors = [
            _MotorState('yaw', int(self.p['yaw_id'])),
            _MotorState('pitch', int(self.p['pitch_id'])),
        ]
        self._by_name = {m.name: m for m in self._motors}
        self._by_id = {m.id: m for m in self._motors}
        self._estop = False
        self._speed = SPEED_DEFAULT
        self._pending_moves: dict[str, tuple[int, int]] = {}
        self._cmd_queue: queue.Queue[str] = queue.Queue()
        self._consec_move_fails = 0
        self._move_cooldown_until = 0.0
        self._low_volt_derate = False
        self._last_servo_ok_mono = 0.0

        # Opt-in 2-axis visual ball tracking (always starts OFF).
        self._auto_track = False
        self._track_upside_down = abs(float(self.p['camera_roll'])) > (math.pi / 2.0)
        self._track_img_w = 640.0
        self._track_img_h = 480.0
        self._track_fx = 605.0
        self._track_fy = 605.0
        self._track_cx0 = 320.0
        self._track_cy0 = 240.0
        self._track_last_seen_mono = 0.0
        self._track_last_cmd_mono = 0.0
        self._track_last_goal: dict[str, int] = {}
        self._track_target_id: Optional[str] = None
        self._track_score = 0.0
        self._track_err_yaw_deg = 0.0
        self._track_err_pitch_deg = 0.0
        self._track_measured = False
        self._track_coast_frames = 0
        self._track_last_measured_mono = 0.0
        self._track_vel_px = (0.0, 0.0)
        self._track_vel_mono = 0.0
        self._track_world_vel_dps = (0.0, 0.0)
        self._track_lead_deg = (0.0, 0.0)
        self._imu_gyro_filt = (0.0, 0.0, 0.0)
        # Human-like lost-ball search FSM: idle -> follow_through -> scanning -> wait
        self._search_phase = 'idle'  # 'idle' | 'follow' | 'scan' | 'wait'
        self._search_phase_t0 = 0.0
        self._search_pause_until = 0.0
        self._search_goal_yaw: Optional[int] = None
        self._search_goal_pitch: Optional[int] = None
        self._search_scan_dir = 1
        self._search_scan_legs = 0
        self._search_waypoints: list[tuple[int, int]] = []
        self._search_scan_round = 0
        self._search_cooldown_until = 0.0
        self._search_loss_kind = 'edge_exit'
        self._last_ball_uv_norm = (0.5, 0.5)
        self._search_had_lock = False
        self._auto_track_enabled_mono = 0.0
        # 3D world-frame Ball EKF (R^3 -> R^2 pinhole + D435 depth fusion)
        self._ball_ekf = BallEKF3D()
        self._t_world_base = np.eye(4, dtype=float)
        self._latest_depth_m: Optional[float] = None
        self._latest_depth_mono = 0.0
        self._latest_depth_stamp_s = 0.0
        self._latest_depth_img: Optional[np.ndarray] = None
        self._latest_depth_img_frame: str = ''
        self._latest_depth_img_mono = 0.0
        self._latest_depth_img_stamp_s = 0.0
        self._track_color_frame: str = 'camera_color_optical_frame'
        self._depth_img_w = 0
        self._depth_img_h = 0
        self._depth_k: Optional[np.ndarray] = None
        self._depth_info_frame: str = ''
        self._extrinsics_cd: Optional[tuple[np.ndarray, np.ndarray]] = None
        self._last_ball_raw_box = (320.0, 240.0, 60.0, 60.0)
        self._causal = CausalBallReasoner()
        self._last_causal_eval_mono = 0.0
        self._raw_det_active_mono = 0.0
        self.create_subscription(
            CameraInfo,
            str(self.p['track_camera_info_topic']),
            self._on_track_camera_info,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            Vector3Stamped,
            str(self.p['track_velocity_topic']),
            self._on_target_velocity,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            PointStamped,
            str(self.p['track_ball_3d_topic']),
            self._on_ball_3d_position,
            10,
        )
        self.create_subscription(
            Odometry,
            str(self.p['odom_topic']),
            self._on_odom,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            RosImage,
            str(self.p['track_depth_topic']),
            self._on_aligned_depth,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            CameraInfo,
            str(self.p['track_depth_camera_info_topic']),
            self._on_track_depth_camera_info,
            qos_profile_sensor_data,
        )
        extrinsics_cls = try_import_extrinsics_msg() if str(self.p['track_extrinsics_topic']).strip() else None
        if extrinsics_cls is not None:
            self.create_subscription(
                extrinsics_cls,
                str(self.p['track_extrinsics_topic']),
                self._on_track_extrinsics,
                2,
            )
        if RosDetection2DArray is not None:
            self.create_subscription(
                RosDetection2DArray,
                str(self.p['track_scene_topic']),
                self._on_scene_objects,
                qos_profile_sensor_data,
            )
            self.create_subscription(
                RosDetection2DArray,
                str(self.p['track_raw_detections_topic']),
                self._on_ball_detections,
                qos_profile_sensor_data,
            )
        if RosDetection2D is not None:
            self.create_subscription(
                RosDetection2D,
                str(self.p['track_topic']),
                self._on_target_track,
                qos_profile_sensor_data,
            )

        self._thread = threading.Thread(target=self._serial_loop, name='pico-head-stream', daemon=True)
        self._thread.start()
        self.create_timer(1.0, self._publish_status)
        self.create_timer(0.05, self._track_search_tick)

        self._httpd: Optional[ThreadingHTTPServer] = None
        if bool(self.p['enable_web_ui']):
            self._httpd = self._start_web_ui(str(self.p['web_host']), int(self.p['web_port']))

    def _publish_static_camera_imu_tf(self):
        if not self.p['publish_tf']:
            return
        t_cam_imu = camera_to_imu_extrinsic(
            camera_xyz=(float(self.p['camera_x']), float(self.p['camera_y']), float(self.p['camera_z'])),
            camera_rpy=(float(self.p['camera_roll']), float(self.p['camera_pitch']), float(self.p['camera_yaw'])),
            imu_xyz=(float(self.p['head_imu_x']), float(self.p['head_imu_y']), float(self.p['head_imu_z'])),
            imu_rpy=(float(self.p['head_imu_roll']), float(self.p['head_imu_pitch']), float(self.p['head_imu_yaw'])),
        )
        now_s = self.get_clock().now().nanoseconds * 1e-9
        tf_msg = _matrix_to_tf(str(self.p['camera_frame']), str(self.p['imu_frame']), t_cam_imu, now_s)
        self.static_tf_broadcaster.sendTransform(tf_msg)

    def _host_now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _upload_and_start(self, ser):
        ser.write(b'\x03\x03')
        time.sleep(0.1)
        ser.reset_input_buffer()
        ser.write(b'\x02')
        _read_until(ser, b'>>> ', timeout=0.6)
        ser.reset_input_buffer()
        ser.write(b'\x05')
        reply = _read_until(ser, b'=== ', timeout=1.0)
        if b'=== ' not in reply:
            raise RuntimeError(f'Pico did not enter paste mode: {reply!r}')
        script = build_pico_stream_script(
            uart_id=int(self.p['uart_id']), tx_pin=int(self.p['tx_pin']),
            rx_pin=int(self.p['rx_pin']), baudrate=int(self.p['baudrate']),
            yaw_id=int(self.p['yaw_id']), pitch_id=int(self.p['pitch_id']),
            i2c_id=int(self.p['i2c_id']), sda_pin=int(self.p['sda_pin']),
            scl_pin=int(self.p['scl_pin']), imu_addr=int(self.p['imu_addr']),
            enable_imu=bool(self.p['enable_head_imu']),
            imu_rate_hz=int(round(float(self.p['head_imu_rate_hz']))),
            servo_div=int(self.p['servo_rate_div']),
        )
        for line in script.split('\n'):
            ser.write(line.encode('utf-8') + b'\r')
            ser.flush()
            _read_until(ser, b'=== ', timeout=0.25)
        ser.reset_input_buffer()
        ser.write(b'\x04')
        ser.flush()

    def _flush_pending_serial_cmds(self, ser, last_move_t: float) -> float:
        # 1. Urgent discrete commands (E-STOP, torque, meta refresh) go immediately.
        while True:
            try:
                cmd = self._cmd_queue.get_nowait()
            except queue.Empty:
                break
            ser.write((cmd + '\n').encode('ascii'))
            ser.flush()

        # 2. Coalesced slider moves dispatched at <= 25 Hz (40 ms).
        now = time.monotonic()
        if now - last_move_t < 0.04:
            return last_move_t
        with self._lock:
            if self._estop or now < self._move_cooldown_until or not self._pending_moves:
                self._pending_moves.clear()
                return last_move_t
            low_volt = self._low_volt_derate
            batch = list(self._pending_moves.items())
            self._pending_moves.clear()
        for idx, (name, (goal, speed)) in enumerate(batch):
            if idx > 0:
                # Stagger multi-axis starts by 15 ms so yaw & pitch inrush spikes do not stack.
                time.sleep(0.015)
            m = self._by_name[name]
            eff_speed = min(int(speed), 300) if low_volt else int(speed)
            ser.write(f'M,{m.id},{goal},{eff_speed},{ACC_DEFAULT}\n'.encode('ascii'))
            ser.flush()
        return now

    def _serial_loop(self):
        import serial

        while not self._stop_evt.is_set():
            ser = None
            try:
                ser = serial.Serial(str(self.p['port']), 115200, timeout=0.02, exclusive=True)
                self._upload_and_start(ser)
                clock_sync = ClockSync()
                buf = bytearray()
                ready_deadline = time.monotonic() + 5.0
                got_ready = False
                last_move_t = 0.0
                while not self._stop_evt.is_set():
                    if got_ready:
                        last_move_t = self._flush_pending_serial_cmds(ser, last_move_t)
                    chunk = ser.read(ser.in_waiting or 1)
                    if not chunk:
                        if not got_ready and time.monotonic() > ready_deadline:
                            raise RuntimeError('Timed out waiting for Pico @R ready banner')
                        continue
                    buf.extend(chunk)
                    while True:
                        nl = buf.find(b'\n')
                        if nl == -1:
                            break
                        raw_line = bytes(buf[:nl]).decode('utf-8', 'replace').strip('\r\n')
                        del buf[: nl + 1]
                        if not raw_line.startswith('@'):
                            continue
                        host_now = self._host_now_s()
                        if raw_line.startswith('@R,'):
                            parts = raw_line.split(',')
                            got_ready = True
                            body_addr = int(parts[4]) if len(parts) > 4 and parts[4].isdigit() else 0
                            with self._lock:
                                self._connected = True
                                self._imu_ok = (len(parts) > 1 and parts[1] == '1')
                                self._body_imu_addr = body_addr
                                self._body_imu_filter = BodyImuAttitudeFilter(cal_samples=100, kp=1.5)
                                self._last_error = None
                            self.get_logger().info(
                                f"Pico head bridge ready on {self.p['port']} "
                                f"(imu_ok={self._imu_ok}, body_imu=0x{body_addr:02X})"
                            )
                        elif raw_line.startswith('@W,'):
                            pause_reason = None
                            with self._lock:
                                self._last_error = f'Pico warning: {raw_line}'
                                if 'brownout' in raw_line:
                                    self._auto_track = False
                                    self._pending_moves.clear()
                                    self._consec_move_fails = 0
                                    self._move_cooldown_until = time.monotonic() + 1.5
                                    pause_reason = 'brownout'
                                elif 'move_fail' in raw_line:
                                    self._consec_move_fails += 1
                                    if self._consec_move_fails >= 3:
                                        self._auto_track = False
                                        self._pending_moves.clear()
                                        self._move_cooldown_until = time.monotonic() + 1.5
                                        pause_reason = f'move_fail x{self._consec_move_fails}'
                            if pause_reason is not None:
                                self.get_logger().warn(
                                    f'Pausing head moves ({pause_reason}) to preserve IMU/TF stream: {raw_line}'
                                )
                            else:
                                self.get_logger().warn(f'Pico warning: {raw_line}')
                        elif raw_line.startswith('@L,'):
                            self._handle_meta_line(raw_line)
                        elif raw_line.startswith('@I,'):
                            self._handle_imu_line(raw_line, clock_sync, host_now)
                        elif raw_line.startswith('@B,'):
                            self._handle_body_imu_line(raw_line, clock_sync, host_now)
                        elif raw_line.startswith('@S,'):
                            self._handle_servo_line(raw_line, clock_sync, host_now)
            except Exception as exc:
                with self._lock:
                    self._connected = False
                    self._auto_track = False
                    self._pending_moves.clear()
                    self._last_error = f'{type(exc).__name__}: {exc}'
                self.get_logger().warn(f'Pico head bridge disconnected: {exc}')
                self._stop_evt.wait(2.0)
            finally:
                if ser is not None:
                    try:
                        ser.write(b'X\n\x03')
                        ser.flush()
                    except Exception:
                        pass
                    try:
                        ser.close()
                    except Exception:
                        pass

    def _handle_meta_line(self, line: str):
        parts = line.split(',')
        if len(parts) != 9:
            return
        try:
            mid, lo, hi, off, volt10, temp, load, trq = (int(v) for v in parts[1:9])
        except ValueError:
            return
        with self._lock:
            m = self._by_id.get(mid)
            if m is None:
                return
            m.eeprom_min = lo
            m.eeprom_max = hi
            if m.soft_min is None or m.soft_max is None:
                m.soft_min, m.soft_max = lo, hi
            else:
                m.soft_min = int(_clamp(m.soft_min, lo, hi))
                m.soft_max = int(_clamp(m.soft_max, lo, hi))
            m.homing_offset = off
            m.volt = round(volt10 / 10.0, 1)
            m.temp = temp
            m.load = load
            m.torque = trq
            m.online = True
            self._low_volt_derate = any(
                (mo.volt is not None and mo.volt < 7.0) for mo in self._motors
            )

    def _handle_imu_line(self, line: str, clock_sync: ClockSync, host_now: float):
        parts = line.split(',')
        if len(parts) != 8:
            return
        try:
            t_us = int(parts[1])
            gx, gy, gz, ax, ay, az = (int(v) for v in parts[2:8])
        except ValueError:
            return
        stamp_s = clock_sync.map_stamp(t_us, host_now)
        gyro, accel = decode_lsm6dso(gx, gy, gz, ax, ay, az)

        msg = Imu()
        sec, nsec = _sec_to_stamp(stamp_s)
        msg.header.stamp.sec = sec
        msg.header.stamp.nanosec = nsec
        msg.header.frame_id = str(self.p['imu_frame'])
        msg.orientation_covariance[0] = -1.0
        msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z = gyro
        msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z = accel
        self.imu_pub.publish(msg)

        with self._lock:
            self._imu_count += 1
            a = 0.25
            fgx, fgy, fgz = self._imu_gyro_filt
            self._imu_gyro_filt = (
                (1.0 - a) * fgx + a * gyro[0],
                (1.0 - a) * fgy + a * gyro[1],
                (1.0 - a) * fgz + a * gyro[2],
            )
            if self._last_imu_t is not None:
                dt_ms = (stamp_s - self._last_imu_t) * 1000.0
                if dt_ms > self._imu_dt_max_ms:
                    self._imu_dt_max_ms = dt_ms
            self._last_imu_t = stamp_s

    def _handle_body_imu_line(self, line: str, clock_sync: ClockSync, host_now: float):
        parts = line.split(',')
        if len(parts) != 8:
            return
        try:
            t_us = int(parts[1])
            gx, gy, gz, ax, ay, az = (int(v) for v in parts[2:8])
        except ValueError:
            return
        stamp_s = clock_sync.map_stamp(t_us, host_now)
        gyro, accel = decode_mpu9250(gx, gy, gz, ax, ay, az)
        with self._lock:
            self._body_imu_count += 1
            was_cal = self._body_imu_filter.calibrated
            res = self._body_imu_filter.update(stamp_s, gyro, accel)
            now_cal = self._body_imu_filter.calibrated
        if not was_cal and now_cal:
            self.get_logger().info(
                f"Body MPU9250 (0x{self._body_imu_addr:02X}) stationary ground calibration complete; "
                f"publishing gravity-referenced /imu/data_raw"
            )
        if res is None:
            return
        q, gyro_cal, accel_cal = res
        msg = Imu()
        sec, nsec = _sec_to_stamp(stamp_s)
        msg.header.stamp.sec = sec
        msg.header.stamp.nanosec = nsec
        msg.header.frame_id = str(self.p['body_imu_frame'])
        msg.orientation.w, msg.orientation.x, msg.orientation.y, msg.orientation.z = (
            float(q[0]), float(q[1]), float(q[2]), float(q[3])
        )
        msg.orientation_covariance[0] = 0.001
        msg.orientation_covariance[4] = 0.001
        msg.orientation_covariance[8] = 1e6
        msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z = (
            float(gyro_cal[0]), float(gyro_cal[1]), float(gyro_cal[2])
        )
        msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z = (
            float(accel_cal[0]), float(accel_cal[1]), float(accel_cal[2])
        )
        self.body_imu_pub.publish(msg)

    def _handle_servo_line(self, line: str, clock_sync: ClockSync, host_now: float):
        parts = line.split(',')
        if len(parts) not in (4, 6):
            return
        try:
            t_us = int(parts[1])
            yp = int(parts[2])
            pp = int(parts[3])
            yt = int(parts[4]) if len(parts) == 6 else None
            pt = int(parts[5]) if len(parts) == 6 else None
        except ValueError:
            return
        if yp < 0 or pp < 0:
            with self._lock:
                self._servo_errors += 1
                if self._last_servo_ok_mono > 0.0 and (time.monotonic() - self._last_servo_ok_mono) > 0.5:
                    for m in self._motors:
                        m.online = False
                        m.moving = 0
            return

        stamp_s = clock_sync.map_stamp(t_us, host_now)
        yaw_rad = ticks_to_rad(yp, float(self.p['yaw_sign']), float(self.p['yaw_offset_rad']))
        pitch_rad = ticks_to_rad(pp, float(self.p['pitch_sign']), float(self.p['pitch_offset_rad']))

        js = JointState()
        sec, nsec = _sec_to_stamp(stamp_s)
        js.header.stamp.sec = sec
        js.header.stamp.nanosec = nsec
        js.name = ['neck_yaw_joint', 'neck_pitch_joint']
        js.position = [yaw_rad, pitch_rad]
        self.joint_pub.publish(js)

        if self.p['publish_tf']:
            t_base_cam = head_fk_camera_in_base(
                yaw_rad=yaw_rad,
                pitch_rad=pitch_rad,
                mount_xyz=(float(self.p['mount_x']), float(self.p['mount_y']), float(self.p['mount_z'])),
                mount_rpy=(float(self.p['mount_roll']), float(self.p['mount_pitch']), float(self.p['mount_yaw'])),
                pitch_xyz=(float(self.p['pitch_x']), float(self.p['pitch_y']), float(self.p['pitch_z'])),
                camera_xyz=(float(self.p['camera_x']), float(self.p['camera_y']), float(self.p['camera_z'])),
                camera_rpy=(float(self.p['camera_roll']), float(self.p['camera_pitch']), float(self.p['camera_yaw'])),
            )
            self.tf_broadcaster.sendTransform(
                _matrix_to_tf(str(self.p['base_frame']), str(self.p['camera_frame']), t_base_cam, stamp_s)
            )

        with self._lock:
            self._servo_count += 1
            self._consec_move_fails = 0
            self._last_servo_ok_mono = time.monotonic()
            self._last_yaw_rad = yaw_rad
            self._last_pitch_rad = pitch_rad
            ym, pm = self._by_name['yaw'], self._by_name['pitch']
            ym.moving = 1 if (ym.pos is not None and abs(yp - ym.pos) > 2) else 0
            pm.moving = 1 if (pm.pos is not None and abs(pp - pm.pos) > 2) else 0
            ym.pos, pm.pos = yp, pp
            ym.online = pm.online = True
            if yt is not None:
                ym.torque = yt
            if pt is not None:
                pm.torque = pt
            if ym.target is None:
                ym.target = yp
            if pm.target is None:
                pm.target = pp

    def _on_track_camera_info(self, msg: CameraInfo):
        with self._lock:
            if msg.header.frame_id:
                self._track_color_frame = msg.header.frame_id
            if msg.width > 0 and msg.height > 0:
                self._track_img_w = float(msg.width)
                self._track_img_h = float(msg.height)
            if len(msg.k) >= 9 and msg.k[0] > 1.0 and msg.k[4] > 1.0:
                self._track_fx = float(msg.k[0])
                self._track_fy = float(msg.k[4])
                self._track_cx0 = float(msg.k[2])
                self._track_cy0 = float(msg.k[5])

    def _on_track_depth_camera_info(self, msg: CameraInfo):
        if msg.width > 0 and msg.height > 0 and len(msg.k) >= 9 and msg.k[0] > 1.0 and msg.k[4] > 1.0:
            with self._lock:
                self._depth_img_w = int(msg.width)
                self._depth_img_h = int(msg.height)
                self._depth_k = np.asarray(msg.k, dtype=float).reshape(3, 3)
                if msg.header.frame_id:
                    self._depth_info_frame = msg.header.frame_id

    def _on_track_extrinsics(self, msg):
        parsed = parse_extrinsics_msg(msg)
        if parsed is not None:
            with self._lock:
                self._extrinsics_cd = parsed

    def _depth_cal_locked(self, dimg: np.ndarray) -> Optional[DepthColorCalibration]:
        dh, dw = dimg.shape[:2]
        cw, ch = int(round(self._track_img_w)), int(round(self._track_img_h))
        k_color = np.array(
            [[self._track_fx, 0.0, self._track_cx0],
             [0.0, self._track_fy, self._track_cy0],
             [0.0, 0.0, 1.0]],
            dtype=float,
        )
        d_frame = self._latest_depth_img_frame or self._depth_info_frame
        c_frame = self._track_color_frame
        if (not d_frame or d_frame == c_frame) and (dw, dh) == (cw, ch):
            return DepthColorCalibration.aligned(k_color, cw, ch)
        if self._depth_k is None or (dw, dh) != (self._depth_img_w, self._depth_img_h):
            return None
        r_cd = t_cd = None
        if c_frame and d_frame:
            try:
                tf = self._tf_buffer.lookup_transform(c_frame, d_frame, Time())
                rq, tt = tf.transform.rotation, tf.transform.translation
                r_cd = quat_to_matrix(rq.x, rq.y, rq.z, rq.w)
                t_cd = np.array([tt.x, tt.y, tt.z], dtype=float)
            except (TransformException, ValueError):
                pass
        if r_cd is None:
            if self._extrinsics_cd is None:
                return None
            r_cd, t_cd = self._extrinsics_cd
        return DepthColorCalibration(
            k_color=k_color, color_width=cw, color_height=ch,
            k_depth=self._depth_k, depth_width=dw, depth_height=dh,
            r_color_from_depth=r_cd, t_color_from_depth=t_cd,
        )

    def _head_fk_mat(self, yaw_rad: float, pitch_rad: float) -> np.ndarray:
        return head_fk_camera_in_base(
            yaw_rad=yaw_rad,
            pitch_rad=pitch_rad,
            mount_xyz=(float(self.p['mount_x']), float(self.p['mount_y']), float(self.p['mount_z'])),
            mount_rpy=(float(self.p['mount_roll']), float(self.p['mount_pitch']), float(self.p['mount_yaw'])),
            pitch_xyz=(float(self.p['pitch_x']), float(self.p['pitch_y']), float(self.p['pitch_z'])),
            camera_xyz=(float(self.p['camera_x']), float(self.p['camera_y']), float(self.p['camera_z'])),
            camera_rpy=(float(self.p['camera_roll']), float(self.p['camera_pitch']), float(self.p['camera_yaw'])),
        )

    def _track_bounds_locked(self, ym: _MotorState, pm: _MotorState) -> tuple[int, int, int, int]:
        """Return safe inner auto-track tick bounds (y_lo, y_hi, p_lo, p_hi).

        Pitch follows its calibrated default soft limits (tiny 30-tick cushion);
        yaw uses an asymmetric extra cushion on the smaller-tick (left/cable) side.
        """
        assert ym.soft_min is not None and ym.soft_max is not None
        assert pm.soft_min is not None and pm.soft_max is not None
        y_lo = ym.soft_min + int(self.p['track_yaw_min_margin_ticks'])
        y_hi = ym.soft_max - int(self.p['track_yaw_max_margin_ticks'])
        if y_lo >= y_hi:
            mid = (ym.soft_min + ym.soft_max) // 2
            y_lo, y_hi = max(ym.soft_min, mid - 10), min(ym.soft_max, mid + 10)

        pm_pad = int(self.p['track_pitch_margin_ticks'])
        p_lo = pm.soft_min + pm_pad
        p_hi = pm.soft_max - pm_pad
        if p_lo >= p_hi:
            p_lo, p_hi = pm.soft_min, pm.soft_max
        return int(y_lo), int(y_hi), int(p_lo), int(p_hi)

    def _on_odom(self, msg: Odometry):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        mat = transform(quat_to_matrix(q.x, q.y, q.z, q.w), (p.x, p.y, p.z))
        with self._lock:
            self._t_world_base = mat

    def _on_ball_3d_position(self, msg: PointStamped):
        z = float(msg.point.z)
        if math.isfinite(z) and z > 0.0:
            with self._lock:
                self._latest_depth_m = z
                self._latest_depth_mono = time.monotonic()
                self._latest_depth_stamp_s = _stamp_to_sec(msg.header.stamp)

    def _on_aligned_depth(self, msg: RosImage):
        if msg.encoding != '16UC1' or msg.width <= 0 or msg.height <= 0:
            return
        now = time.monotonic()
        # Keep latest aligned depth frame at ~20 Hz to tighten RGB-Depth alignment (< 0.4 ms/frame)
        with self._lock:
            if (now - self._latest_depth_img_mono) < 0.045:
                return
            arr = np.frombuffer(msg.data, dtype=np.uint16).reshape(msg.height, msg.width).copy()
            self._latest_depth_img = arr
            self._latest_depth_img_frame = msg.header.frame_id
            self._latest_depth_img_mono = now
            self._latest_depth_img_stamp_s = _stamp_to_sec(msg.header.stamp)

    def _on_scene_objects(self, msg):
        """P1-6: Deproject robot/goalpost detections to 3D world frame & update persistent 3D IDs."""
        now = time.monotonic()
        with self._lock:
            ym = self._by_name['yaw']
            pm = self._by_name['pitch']
            if ym.pos is None or pm.pos is None:
                return
            yaw_rad = ticks_to_rad(ym.pos, float(self.p['yaw_sign']), float(self.p['yaw_offset_rad']))
            pitch_rad = ticks_to_rad(pm.pos, float(self.p['pitch_sign']), float(self.p['pitch_offset_rad']))
            t_w_opt = self._t_world_base @ self._head_fk_mat(yaw_rad, pitch_rad) @ DEFAULT_T_CAM_OPT
            dimg = self._latest_depth_img if (self._latest_depth_img is not None and (now - self._latest_depth_img_mono) <= 0.40) else None
            scene_dets: list[SceneObjectDetection] = []
            for det in msg.detections:
                if not det.results:
                    continue
                cid = str(det.results[0].hypothesis.class_id)
                sc = float(det.results[0].hypothesis.score)
                kind = 'goalpost' if cid == '1' else ('robot' if cid == '2' else None)
                if kind is None or sc < 0.25:
                    continue
                cu = float(det.bbox.center.position.x)
                cv = float(det.bbox.center.position.y)
                bw = float(det.bbox.size_x)
                bh = float(det.bbox.size_y)

                z_m = None
                if dimg is not None:
                    dcal = self._depth_cal_locked(dimg)
                    if dcal is not None and not dcal.is_aligned:
                        r_c = max(4.0, min(40.0, min(bw, bh) * 0.20))
                        z_m = sample_depth_in_color_roi(
                            dimg.astype(np.float64) * 0.001,
                            cu - r_c, cv - r_c, cu + r_c, cv + r_c,
                            dcal, z_min=0.25, z_max=6.5, min_samples=5, percentile=30.0,
                        )
                    elif dcal is not None:
                        dh, dw = dimg.shape
                        r = max(4, min(20, int(round(min(bw, bh) * 0.20))))
                        x0, x1 = max(0, int(round(cu)) - r), min(dw, int(round(cu)) + r + 1)
                        y0, y1 = max(0, int(round(cv)) - r), min(dh, int(round(cv)) + r + 1)
                        if x1 > x0 and y1 > y0:
                            patch = dimg[y0:y1, x0:x1]
                            nz = patch[(patch >= 250) & (patch <= 6500)]
                            if nz.size >= 5:
                                # 30th percentile foreground depth locks onto the robot/post instead of background
                                z_m = float(np.percentile(nz, 30)) * 0.001
                if z_m is None:
                    # Monocular size fallback when D435 passive depth has holes at 3-6 m
                    if kind == 'robot' and bh >= 35.0 and self._track_fy > 1.0:
                        z_m = self._track_fy * 0.85 / bh
                    elif kind == 'goalpost' and bw >= 8.0 and self._track_fx > 1.0:
                        z_m = self._track_fx * 0.10 / bw
                if z_m is None or not (0.3 <= z_m <= 6.5):
                    continue
                p_opt = np.array(
                    [(cu - self._track_cx0) * z_m / self._track_fx,
                     (cv - self._track_cy0) * z_m / self._track_fy,
                     z_m],
                    dtype=float,
                )
                p_w = t_w_opt[:3, :3] @ p_opt + t_w_opt[:3, 3]
                scene_dets.append(SceneObjectDetection(kind=kind, pos_world=p_w, score=sc))
            b_pos = self._ball_ekf.x[:3].copy() if self._ball_ekf.initialized else None
            self._causal.update_scene_detections(
                scene_dets, now, ball_pos_world=b_pos, ball_visible=self._track_measured
            )

    def _eval_causal_locked(self, now: float, ym: _MotorState, pm: _MotorState, *, ball_visible: bool) -> str:
        """Run depth foot/occluder analysis + 4-regime Causal DBN update at <= 16 Hz."""
        if (now - self._last_causal_eval_mono) < 0.06:
            return self._causal.regime
        self._last_causal_eval_mono = now

        yaw_rad = ticks_to_rad(ym.pos, float(self.p['yaw_sign']), float(self.p['yaw_offset_rad']))
        pitch_rad = ticks_to_rad(pm.pos, float(self.p['pitch_sign']), float(self.p['pitch_offset_rad']))
        t_w_opt = self._t_world_base @ self._head_fk_mat(yaw_rad, pitch_rad) @ DEFAULT_T_CAM_OPT

        b_pos = self._ball_ekf.x[:3].copy() if self._ball_ekf.initialized else None
        b_vel = self._ball_ekf.x[3:].copy() if self._ball_ekf.initialized else None

        # Project current/predicted 3D ball into raw depth image to inspect around the ball!
        u_q, v_q, bw_q, bh_q = self._last_ball_raw_box
        z_q = self._ball_ekf.last_depth_m if (self._ball_ekf.initialized and self._ball_ekf.last_depth_m) else 1.2
        if b_pos is not None:
            t_o_w = invert_se3(t_w_opt)
            p_c = t_o_w[:3, :3] @ b_pos + t_o_w[:3, 3]
            if p_c[2] > 0.25:
                u_q = self._track_fx * p_c[0] / p_c[2] + self._track_cx0
                v_q = self._track_fy * p_c[1] / p_c[2] + self._track_cy0
                z_q = float(p_c[2])

        agent_present = False
        agent_occluding = False
        agent_w = None
        occ_r = 0.0
        cnt_r = 0.0
        if self._latest_depth_img is not None and (now - self._latest_depth_img_mono) <= 0.35:
            dimg = self._latest_depth_img
            dcal = self._depth_cal_locked(dimg)
            if dcal is not None:
                if dcal.is_aligned:
                    u_d, v_d, bw_d, bh_d, z_d = u_q, v_q, bw_q, bh_q, z_q
                else:
                    mapped = project_color_pixel_to_depth(u_q, v_q, z_q, dcal)
                    if mapped is None:
                        u_d = None
                    else:
                        u_d, v_d, z_d = mapped
                        bw_d = bw_q * float(dcal.k_depth[0, 0]) / float(dcal.k_color[0, 0])
                        bh_d = bh_q * float(dcal.k_depth[1, 1]) / float(dcal.k_color[1, 1])
                if u_d is not None:
                    obs = analyze_depth_occluder(
                        dimg,
                        u_raw=u_d, v_raw=v_d, box_w_px=bw_d, box_h_px=bh_d,
                        z_ball_m=z_d, upside_down=self._track_upside_down,
                    )
                    agent_present = obs.agent_present
                    agent_occluding = obs.agent_occluding
                    occ_r = obs.occ_ratio
                    cnt_r = obs.contact_ratio
                    if obs.agent_present and obs.agent_u is not None and obs.agent_v is not None and obs.agent_z_m is not None:
                        if dcal.is_aligned:
                            p_opt = np.array(
                                [(obs.agent_u - self._track_cx0) * obs.agent_z_m / self._track_fx,
                                 (obs.agent_v - self._track_cy0) * obs.agent_z_m / self._track_fy,
                                 obs.agent_z_m],
                                dtype=float,
                            )
                        else:
                            kd = dcal.k_depth
                            p_d = np.array(
                                [(obs.agent_u - float(kd[0, 2])) * obs.agent_z_m / float(kd[0, 0]),
                                 (obs.agent_v - float(kd[1, 2])) * obs.agent_z_m / float(kd[1, 1]),
                                 obs.agent_z_m],
                                dtype=float,
                            )
                            p_opt = dcal.r_color_from_depth @ p_d + dcal.t_color_from_depth
                        agent_w = t_w_opt[:3, :3] @ p_opt + t_w_opt[:3, 3]

        self._causal.update_agent_obs(
            t_s=now, agent_pos_world=agent_w, ball_pos_world=b_pos,
            ball_visible=ball_visible, occ_ratio=occ_r, contact_ratio=cnt_r,
        )
        regime = self._causal.step(
            t_s=now, ball_visible=ball_visible,
            ball_pos_world=b_pos, ball_vel_world=b_vel,
            agent_present=agent_present, agent_occluding=agent_occluding,
        )
        # Causal intervention on EKF velocity:
        # - In 'trap' (stepping on ball), damp velocity aggressively so momentum never drifts.
        # - In 'kick_pass' when visible, inflate velocity covariance so EKF adapts immediately.
        if self._ball_ekf.initialized:
            if regime == 'trap':
                self._ball_ekf.x[3:] *= 0.55
            elif regime == 'kick_pass' and ball_visible:
                self._ball_ekf.P[3:, 3:] += np.eye(3) * 0.25
        return regime

    def _on_target_velocity(self, msg: Vector3Stamped):
        with self._lock:
            self._track_vel_px = (float(msg.vector.x), float(msg.vector.y))
            self._track_vel_mono = time.monotonic()

    def _sample_box_depth_locked(
        self, u: float, v: float, bw: float, bh: float, now: float, img_stamp_s: float = 0.0
    ) -> tuple[Optional[float], float]:
        """P1-4: Foreground-biased (30th percentile) depth + exact RGB-to-Depth timestamp skew."""
        if self._latest_depth_img is not None and (now - self._latest_depth_img_mono) <= 0.20:
            dimg = self._latest_depth_img
            dcal = self._depth_cal_locked(dimg)
            z_sample = None
            if dcal is not None and not dcal.is_aligned:
                r_c = max(3.0, min(48.0, min(bw, bh) * 0.22))
                z_sample = sample_depth_in_color_roi(
                    dimg.astype(np.float64) * 0.001,
                    u - r_c, v - r_c, u + r_c, v + r_c,
                    dcal, z_min=0.25, z_max=6.5, min_samples=5, percentile=30.0,
                )
            elif dcal is not None:
                dh, dw = dimg.shape
                r = max(3, min(24, int(round(min(bw, bh) * 0.22))))
                x0, x1 = max(0, int(round(u)) - r), min(dw, int(round(u)) + r + 1)
                y0, y1 = max(0, int(round(v)) - r), min(dh, int(round(v)) + r + 1)
                if x1 > x0 and y1 > y0:
                    patch = dimg[y0:y1, x0:x1]
                    nz = patch[(patch >= 250) & (patch <= 6500)]
                    if nz.size >= 5:
                        z_sample = float(np.percentile(nz, 30)) * 0.001
            if z_sample is not None:
                if img_stamp_s > 0.0 and self._latest_depth_img_stamp_s > 0.0:
                    dt_s = abs(img_stamp_s - self._latest_depth_img_stamp_s)
                else:
                    dt_s = max(0.0, now - self._latest_depth_img_mono)
                return z_sample, dt_s
        if self._latest_depth_m is not None and (now - self._latest_depth_mono) <= 0.18:
            if img_stamp_s > 0.0 and self._latest_depth_stamp_s > 0.0:
                dt_s = abs(img_stamp_s - self._latest_depth_stamp_s)
            else:
                dt_s = max(0.0, now - self._latest_depth_mono)
            return self._latest_depth_m, dt_s
        return None, 0.0

    def _on_ball_detections(self, msg):
        """P0-3 + P1-4: Zero-lag raw multi-candidate path -> single-stage 3D EKF with timestamp-aware depth."""
        now = time.monotonic()
        img_stamp_s = _stamp_to_sec(msg.header.stamp)
        with self._lock:
            self._raw_det_active_mono = now
            ym = self._by_name['yaw']
            pm = self._by_name['pitch']
            if (
                ym.pos is None or pm.pos is None
                or ym.soft_min is None or ym.soft_max is None
                or pm.soft_min is None or pm.soft_max is None
            ):
                return

            yaw_rad = ticks_to_rad(ym.pos, float(self.p['yaw_sign']), float(self.p['yaw_offset_rad']))
            pitch_rad = ticks_to_rad(pm.pos, float(self.p['pitch_sign']), float(self.p['pitch_offset_rad']))
            t_w_opt = self._t_world_base @ self._head_fk_mat(yaw_rad, pitch_rad) @ DEFAULT_T_CAM_OPT
            _, gy, gz = self._imu_gyro_filt
            head_omega = math.hypot(gy, gz)

            cands = []
            for det in msg.detections:
                sc = float(det.results[0].hypothesis.score) if det.results else 0.0
                if sc <= 0.0:
                    continue
                cu = float(det.bbox.center.position.x)
                cv = float(det.bbox.center.position.y)
                bw = float(det.bbox.size_x)
                bh = float(det.bbox.size_y)
                dm, dt_s = self._sample_box_depth_locked(cu, cv, bw, bh, now, img_stamp_s)
                cands.append(BallCandidate(u=cu, v=cv, box_w_px=bw, box_h_px=bh, score=sc, depth_m=dm, depth_dt_s=dt_s))

            matched = self._ball_ekf.associate_and_update(
                cands, t_s=now,
                fx=self._track_fx, fy=self._track_fy, cx0=self._track_cx0, cy0=self._track_cy0,
                t_world_opt=t_w_opt, head_omega_rad_s=head_omega,
                img_w=self._track_img_w, img_h=self._track_img_h,
            )

            if matched is not None:
                measured = True
                cx, cy, bw, bh, score = matched.u, matched.v, matched.box_w_px, matched.box_h_px, matched.score
                tid = str(self._ball_ekf.track_id)
                self._track_last_measured_mono = now
                self._track_coast_frames = 0
                self._track_score = score
                self._search_had_lock = True
                self._search_phase = 'idle'
                self._search_scan_legs = 0
                self._search_scan_round = 0
                self._search_cooldown_until = 0.0
                self._search_waypoints.clear()
                self._last_ball_raw_box = (cx, cy, bw, bh)
                u_up = (self._track_img_w - cx) if self._track_upside_down else cx
                v_up = (self._track_img_h - cy) if self._track_upside_down else cy
                self._last_ball_uv_norm = (
                    _clamp(u_up / max(1.0, self._track_img_w), 0.0, 1.0),
                    _clamp(v_up / max(1.0, self._track_img_h), 0.0, 1.0),
                )
            elif (
                self._ball_ekf.initialized
                and self._track_last_measured_mono > 0.0
                and (now - self._track_last_measured_mono) <= float(self.p['track_coast_max_s'])
            ):
                measured = False
                self._track_coast_frames += 1
                proj = self._ball_ekf.project_to_pixel(
                    t_world_opt=t_w_opt, fx=self._track_fx, fy=self._track_fy,
                    cx0=self._track_cx0, cy0=self._track_cy0,
                    img_w=self._track_img_w, img_h=self._track_img_h,
                )
                cx, cy = proj if proj is not None else self._last_ball_raw_box[:2]
                bw, bh = self._last_ball_raw_box[2], self._last_ball_raw_box[3]
                tid = str(self._ball_ekf.track_id)
            else:
                return

            self._track_last_seen_mono = now
            self._track_target_id = tid
            self._track_measured = measured
            self._eval_causal_locked(now, ym, pm, ball_visible=measured)
            self._command_track_from_ekf_locked(now, ym, pm, cx, cy, measured=measured)

    def _command_track_from_ekf_locked(self, now: float, ym: _MotorState, pm: _MotorState, cx: float, cy: float, *, measured: bool):
        vx, vy = self._track_vel_px if (now - self._track_vel_mono) <= 0.25 else (0.0, 0.0)
        _, gy, gz = self._imu_gyro_filt
        w_yaw_dps, w_pitch_dps = compute_gyro_compensated_ball_vel(
            cx=cx, cy=cy, vx_px_s=vx, vy_px_s=vy,
            fx=self._track_fx, fy=self._track_fy,
            cx0=self._track_cx0, cy0=self._track_cy0,
            upside_down=self._track_upside_down,
            gyro_y_rad_s=gy, gyro_z_rad_s=gz,
        )
        self._track_world_vel_dps = (w_yaw_dps, w_pitch_dps)

        y_lo, y_hi, p_lo, p_hi = self._track_bounds_locked(ym, pm)
        deadband = float(self.p['track_deadband_deg'])
        max_step = float(self.p['track_max_step_deg'])
        gain_scale = 1.0 if measured else float(self.p['track_coast_gain_scale'])
        lead_s = float(self.p['track_lead_s']) if measured else 0.0
        ticks_per_deg = STS_TICKS_PER_REV / 360.0

        if self._ball_ekf.initialized:
            p_cur_w = self._ball_ekf.x[:3]
            p_lead_w = self._ball_ekf.predict_position_ahead(lead_s)
            t_bw = invert_se3(self._t_world_base)
            p_cur_b = t_bw[:3, :3] @ p_cur_w + t_bw[:3, 3]
            p_lead_b = t_bw[:3, :3] @ p_lead_w + t_bw[:3, 3]
            _, _, err_yaw_now, err_pitch_now = solve_head_look_at_ik(
                target_base=p_cur_b, fk_fn=self._head_fk_mat, t_cam_opt=DEFAULT_T_CAM_OPT,
                upside_down=self._track_upside_down,
                yaw_pos=ym.pos, yaw_min=y_lo, yaw_max=y_hi,
                pitch_pos=pm.pos, pitch_min=p_lo, pitch_max=p_hi,
                yaw_sign_fk=float(self.p['yaw_sign']), pitch_sign_fk=float(self.p['pitch_sign']),
                yaw_offset_rad=float(self.p['yaw_offset_rad']), pitch_offset_rad=float(self.p['pitch_offset_rad']),
                yaw_sign_track=float(self.p['track_yaw_sign']), pitch_sign_track=float(self.p['track_pitch_sign']),
                iters=1,
            )
            y_ik, p_ik, err_yaw_lead, err_pitch_lead = solve_head_look_at_ik(
                target_base=p_lead_b, fk_fn=self._head_fk_mat, t_cam_opt=DEFAULT_T_CAM_OPT,
                upside_down=self._track_upside_down,
                yaw_pos=ym.pos, yaw_min=y_lo, yaw_max=y_hi,
                pitch_pos=pm.pos, pitch_min=p_lo, pitch_max=p_hi,
                yaw_sign_fk=float(self.p['yaw_sign']), pitch_sign_fk=float(self.p['pitch_sign']),
                yaw_offset_rad=float(self.p['yaw_offset_rad']), pitch_offset_rad=float(self.p['pitch_offset_rad']),
                yaw_sign_track=float(self.p['track_yaw_sign']), pitch_sign_track=float(self.p['track_pitch_sign']),
                iters=3,
            )
            self._track_err_yaw_deg = err_yaw_now
            self._track_err_pitch_deg = err_pitch_now
            self._track_lead_deg = (
                _clamp(err_yaw_lead - err_yaw_now, -float(self.p['track_max_lead_deg']), float(self.p['track_max_lead_deg'])),
                _clamp(err_pitch_lead - err_pitch_now, -float(self.p['track_max_lead_deg']), float(self.p['track_max_lead_deg'])),
            )

            def _damped_ik_step(cur_pos: int, ik_goal: int, err_deg: float, kp: float, lo: int, hi: int) -> Optional[int]:
                if abs(err_deg) <= deadband:
                    return None
                delta_deg = (ik_goal - cur_pos) / ticks_per_deg
                if abs(delta_deg) <= deadband:
                    return None
                eff_deg = delta_deg - math.copysign(deadband, delta_deg)
                step_deg = _clamp(kp * eff_deg, -max_step, max_step)
                return int(_clamp(int(round(cur_pos + step_deg * ticks_per_deg)), lo, hi))

            yaw_goal = _damped_ik_step(ym.pos, y_ik, err_yaw_lead, float(self.p['track_kp_yaw']) * gain_scale, y_lo, y_hi)
            pitch_goal = _damped_ik_step(pm.pos, p_ik, err_pitch_lead, float(self.p['track_kp_pitch']) * gain_scale, p_lo, p_hi)
        else:
            max_lead = float(self.p['track_max_lead_deg'])
            lead_yaw = _clamp(w_yaw_dps * lead_s, -max_lead, max_lead)
            lead_pitch = _clamp(w_pitch_dps * lead_s, -max_lead, max_lead)
            self._track_lead_deg = (lead_yaw, lead_pitch)
            yaw_goal, pitch_goal, err_yaw, err_pitch = compute_visual_track_targets(
                cx=cx, cy=cy, img_w=self._track_img_w, img_h=self._track_img_h,
                fx=self._track_fx, fy=self._track_fy, cx0=self._track_cx0, cy0=self._track_cy0,
                upside_down=self._track_upside_down,
                yaw_pos=ym.pos, yaw_min=y_lo, yaw_max=y_hi,
                pitch_pos=pm.pos, pitch_min=p_lo, pitch_max=p_hi,
                yaw_sign=float(self.p['track_yaw_sign']), pitch_sign=float(self.p['track_pitch_sign']),
                kp_yaw=float(self.p['track_kp_yaw']) * gain_scale,
                kp_pitch=float(self.p['track_kp_pitch']) * gain_scale,
                deadband_deg=deadband, max_step_deg=max_step,
                lead_yaw_deg=lead_yaw, lead_pitch_deg=lead_pitch, max_lead_deg=max_lead,
            )
            self._track_err_yaw_deg = err_yaw
            self._track_err_pitch_deg = err_pitch

        if not self._auto_track or self._estop or not self._connected:
            return
        if not (ym.torque and pm.torque):
            self._auto_track = False
            self._pending_moves.clear()
            return
        if now - self._track_last_cmd_mono < 0.04:
            return

        sp = int(_clamp(min(self._speed, int(self.p['track_max_speed'])), SPEED_MIN, SPEED_MAX))
        sent_any = False
        for m, goal in ((ym, yaw_goal), (pm, pitch_goal)):
            if goal is None:
                continue
            prev = self._track_last_goal.get(m.name)
            if prev is not None and abs(goal - prev) < 3 and abs(goal - m.pos) < 6:
                continue
            m.target = goal
            self._pending_moves[m.name] = (goal, sp)
            self._track_last_goal[m.name] = goal
            sent_any = True
        if sent_any:
            self._track_last_cmd_mono = now

    def _on_target_track(self, msg):
        now = time.monotonic()
        # Defer to zero-lag raw /vision/ball_detections when active (avoids 2D+3D double filtering).
        if (now - self._raw_det_active_mono) <= 0.5:
            return
        score = float(msg.results[0].hypothesis.score) if msg.results else 0.0
        cx = float(msg.bbox.center.position.x)
        cy = float(msg.bbox.center.position.y)
        bw = float(msg.bbox.size_x)
        bh = float(msg.bbox.size_y)
        tid = str(msg.id)
        measured = score > 0.0
        with self._lock:
            if measured:
                self._track_last_measured_mono = now
                self._track_coast_frames = 0
                self._track_score = score
                self._search_had_lock = True
                self._search_phase = 'idle'
                self._search_scan_legs = 0
                self._search_scan_round = 0
                self._search_cooldown_until = 0.0
                self._search_waypoints.clear()
                u_up = (self._track_img_w - cx) if self._track_upside_down else cx
                v_up = (self._track_img_h - cy) if self._track_upside_down else cy
                self._last_ball_raw_box = (cx, cy, bw, bh)
                self._last_ball_uv_norm = (
                    _clamp(u_up / max(1.0, self._track_img_w), 0.0, 1.0),
                    _clamp(v_up / max(1.0, self._track_img_h), 0.0, 1.0),
                )
                self._search_goal_yaw = None
                self._search_goal_pitch = None
            else:
                if (
                    self._track_last_measured_mono <= 0.0
                    or (now - self._track_last_measured_mono) > float(self.p['track_coast_max_s'])
                ):
                    return
                self._track_coast_frames += 1

            self._track_last_seen_mono = now
            self._track_target_id = tid
            self._track_measured = measured

            ym = self._by_name['yaw']
            pm = self._by_name['pitch']
            if (
                ym.pos is None or pm.pos is None
                or ym.soft_min is None or ym.soft_max is None
                or pm.soft_min is None or pm.soft_max is None
            ):
                return

            # Compute current camera optical pose in world frame: T_world_opt = T_wb @ T_bc(FK) @ T_co
            yaw_rad = ticks_to_rad(ym.pos, float(self.p['yaw_sign']), float(self.p['yaw_offset_rad']))
            pitch_rad = ticks_to_rad(pm.pos, float(self.p['pitch_sign']), float(self.p['pitch_offset_rad']))
            t_b_opt = self._head_fk_mat(yaw_rad, pitch_rad) @ DEFAULT_T_CAM_OPT
            t_w_opt = self._t_world_base @ t_b_opt

            # 1. Update 3D world-frame EKF (R^3 -> R^2 pinhole + adaptive D435 depth / mono fallback)
            img_stamp_s = _stamp_to_sec(msg.header.stamp)
            depth_m, depth_dt_s = self._sample_box_depth_locked(cx, cy, bw, bh, now, img_stamp_s)
            _, gy, gz = self._imu_gyro_filt
            head_omega = math.hypot(gy, gz)
            if measured:
                self._ball_ekf.update(
                    t_s=now,
                    u=cx,
                    v=cy,
                    box_w_px=bw,
                    box_h_px=bh,
                    fx=self._track_fx,
                    fy=self._track_fy,
                    cx0=self._track_cx0,
                    cy0=self._track_cy0,
                    t_world_opt=t_w_opt,
                    depth_m=depth_m,
                    depth_dt_s=depth_dt_s,
                    head_omega_rad_s=head_omega,
                    img_w=self._track_img_w,
                    img_h=self._track_img_h,
                )
            elif self._ball_ekf.initialized:
                self._ball_ekf.predict(now)
            self._eval_causal_locked(now, ym, pm, ball_visible=measured)

            # Gyro-compensated world velocity (also kept for telemetry & fallback)
            vx, vy = self._track_vel_px if (now - self._track_vel_mono) <= 0.25 else (0.0, 0.0)
            _, gy, gz = self._imu_gyro_filt
            w_yaw_dps, w_pitch_dps = compute_gyro_compensated_ball_vel(
                cx=cx, cy=cy, vx_px_s=vx, vy_px_s=vy,
                fx=self._track_fx, fy=self._track_fy,
                cx0=self._track_cx0, cy0=self._track_cy0,
                upside_down=self._track_upside_down,
                gyro_y_rad_s=gy, gyro_z_rad_s=gz,
            )
            self._track_world_vel_dps = (w_yaw_dps, w_pitch_dps)

            # 2. Compute damped 2-DOF servo goals via 3D EKF Look-At Head IK (with 2D fallback)
            y_lo, y_hi, p_lo, p_hi = self._track_bounds_locked(ym, pm)
            deadband = float(self.p['track_deadband_deg'])
            max_step = float(self.p['track_max_step_deg'])
            gain_scale = 1.0 if measured else float(self.p['track_coast_gain_scale'])
            lead_s = float(self.p['track_lead_s']) if measured else 0.0
            ticks_per_deg = STS_TICKS_PER_REV / 360.0

            if self._ball_ekf.initialized:
                p_cur_w = self._ball_ekf.x[:3]
                p_lead_w = self._ball_ekf.predict_position_ahead(lead_s)
                t_bw = invert_se3(self._t_world_base)
                p_cur_b = t_bw[:3, :3] @ p_cur_w + t_bw[:3, 3]
                p_lead_b = t_bw[:3, :3] @ p_lead_w + t_bw[:3, 3]
                _, _, err_yaw_now, err_pitch_now = solve_head_look_at_ik(
                    target_base=p_cur_b,
                    fk_fn=self._head_fk_mat,
                    t_cam_opt=DEFAULT_T_CAM_OPT,
                    upside_down=self._track_upside_down,
                    yaw_pos=ym.pos, yaw_min=y_lo, yaw_max=y_hi,
                    pitch_pos=pm.pos, pitch_min=p_lo, pitch_max=p_hi,
                    yaw_sign_fk=float(self.p['yaw_sign']),
                    pitch_sign_fk=float(self.p['pitch_sign']),
                    yaw_offset_rad=float(self.p['yaw_offset_rad']),
                    pitch_offset_rad=float(self.p['pitch_offset_rad']),
                    yaw_sign_track=float(self.p['track_yaw_sign']),
                    pitch_sign_track=float(self.p['track_pitch_sign']),
                    iters=1,
                )
                y_ik, p_ik, err_yaw_lead, err_pitch_lead = solve_head_look_at_ik(
                    target_base=p_lead_b,
                    fk_fn=self._head_fk_mat,
                    t_cam_opt=DEFAULT_T_CAM_OPT,
                    upside_down=self._track_upside_down,
                    yaw_pos=ym.pos, yaw_min=y_lo, yaw_max=y_hi,
                    pitch_pos=pm.pos, pitch_min=p_lo, pitch_max=p_hi,
                    yaw_sign_fk=float(self.p['yaw_sign']),
                    pitch_sign_fk=float(self.p['pitch_sign']),
                    yaw_offset_rad=float(self.p['yaw_offset_rad']),
                    pitch_offset_rad=float(self.p['pitch_offset_rad']),
                    yaw_sign_track=float(self.p['track_yaw_sign']),
                    pitch_sign_track=float(self.p['track_pitch_sign']),
                    iters=3,
                )
                self._track_err_yaw_deg = err_yaw_now
                self._track_err_pitch_deg = err_pitch_now
                self._track_lead_deg = (
                    _clamp(err_yaw_lead - err_yaw_now, -float(self.p['track_max_lead_deg']), float(self.p['track_max_lead_deg'])),
                    _clamp(err_pitch_lead - err_pitch_now, -float(self.p['track_max_lead_deg']), float(self.p['track_max_lead_deg'])),
                )

                def _damped_ik_step(cur_pos: int, ik_goal: int, err_deg: float, kp: float, lo: int, hi: int) -> Optional[int]:
                    if abs(err_deg) <= deadband:
                        return None
                    delta_deg = (ik_goal - cur_pos) / ticks_per_deg
                    if abs(delta_deg) <= deadband:
                        return None
                    eff_deg = delta_deg - math.copysign(deadband, delta_deg)
                    step_deg = _clamp(kp * eff_deg, -max_step, max_step)
                    return int(_clamp(int(round(cur_pos + step_deg * ticks_per_deg)), lo, hi))

                yaw_goal = _damped_ik_step(
                    ym.pos, y_ik, err_yaw_lead, float(self.p['track_kp_yaw']) * gain_scale, y_lo, y_hi
                )
                pitch_goal = _damped_ik_step(
                    pm.pos, p_ik, err_pitch_lead, float(self.p['track_kp_pitch']) * gain_scale, p_lo, p_hi
                )
            else:
                max_lead = float(self.p['track_max_lead_deg'])
                lead_yaw = _clamp(w_yaw_dps * lead_s, -max_lead, max_lead)
                lead_pitch = _clamp(w_pitch_dps * lead_s, -max_lead, max_lead)
                self._track_lead_deg = (lead_yaw, lead_pitch)
                yaw_goal, pitch_goal, err_yaw, err_pitch = compute_visual_track_targets(
                    cx=cx, cy=cy, img_w=self._track_img_w, img_h=self._track_img_h,
                    fx=self._track_fx, fy=self._track_fy, cx0=self._track_cx0, cy0=self._track_cy0,
                    upside_down=self._track_upside_down,
                    yaw_pos=ym.pos, yaw_min=y_lo, yaw_max=y_hi,
                    pitch_pos=pm.pos, pitch_min=p_lo, pitch_max=p_hi,
                    yaw_sign=float(self.p['track_yaw_sign']),
                    pitch_sign=float(self.p['track_pitch_sign']),
                    kp_yaw=float(self.p['track_kp_yaw']) * gain_scale,
                    kp_pitch=float(self.p['track_kp_pitch']) * gain_scale,
                    deadband_deg=deadband, max_step_deg=max_step,
                    lead_yaw_deg=lead_yaw, lead_pitch_deg=lead_pitch, max_lead_deg=max_lead,
                )
                self._track_err_yaw_deg = err_yaw
                self._track_err_pitch_deg = err_pitch

            if not self._auto_track or self._estop or not self._connected:
                return
            if not (ym.torque and pm.torque):
                self._auto_track = False
                self._pending_moves.clear()
                return
            if now - self._track_last_cmd_mono < 0.05:
                return

            sp = int(_clamp(min(self._speed, int(self.p['track_max_speed'])), SPEED_MIN, SPEED_MAX))
            sent_any = False
            for m, goal in ((ym, yaw_goal), (pm, pitch_goal)):
                if goal is None:
                    continue
                prev = self._track_last_goal.get(m.name)
                if prev is not None and abs(goal - prev) < 3 and abs(goal - m.pos) < 6:
                    continue
                m.target = goal
                self._pending_moves[m.name] = (goal, sp)
                self._track_last_goal[m.name] = goal
                sent_any = True
            if sent_any:
                self._track_last_cmd_mono = now

    def _reset_search_locked(self):
        self._search_phase = 'idle'
        self._search_phase_t0 = 0.0
        self._search_pause_until = 0.0
        self._search_cooldown_until = 0.0
        self._search_goal_yaw = None
        self._search_goal_pitch = None
        self._search_scan_legs = 0
        self._search_scan_round = 0
        self._search_waypoints.clear()
        self._search_had_lock = False

    def _start_scan_round_locked(self, now: float, ym: _MotorState, pm: _MotorState, *, narrow: bool = False):
        y_lo, y_hi, p_lo, p_hi = self._track_bounds_locked(ym, pm)
        half_span = 340 if narrow else 520  # ~30 deg narrow vs ~46 deg full safe zig-zag
        self._search_waypoints = build_zigzag_scan_waypoints(
            yaw_pos=ym.pos, yaw_min=y_lo, yaw_max=y_hi,
            pitch_pos=pm.pos, pitch_min=p_lo, pitch_max=p_hi,
            preferred_yaw_dir=self._search_scan_dir,
            half_span_ticks=half_span,
            high_pitch_deg=float(self.p['track_scan_high_pitch_deg']),
            low_pitch_deg=float(self.p['track_scan_low_pitch_deg']),
        )
        wy, wp = self._search_waypoints.pop(0)
        self._search_phase = 'scan'
        self._search_phase_t0 = now
        self._search_pause_until = 0.0
        self._search_goal_yaw = wy
        self._search_goal_pitch = wp
        self._search_scan_round += 1
        self._search_scan_legs = 1
        # Zero stale EKF velocity once scanning starts so a reverse-kicked ball re-locks cleanly
        if self._ball_ekf.initialized:
            self._ball_ekf.x[3:] = 0.0
        sp = int(_clamp(min(self._speed, int(self.p['track_scan_speed'])), SPEED_MIN, SPEED_MAX))
        ym.target = wy
        pm.target = wp
        self._pending_moves['yaw'] = (wy, sp)
        self._pending_moves['pitch'] = (wp, sp)

    def _publish_roi_hint_locked(self, now: float, ym: _MotorState, pm: _MotorState):
        """P0-2: Project 3D EKF world ball into raw optical pixels for ball_detection_node ROI zoom."""
        if (
            not self._ball_ekf.initialized
            or ym.pos is None or pm.pos is None
            or self._track_last_measured_mono <= 0.0
            or (now - self._track_last_measured_mono) > 1.5
        ):
            return
        yaw_rad = ticks_to_rad(ym.pos, float(self.p['yaw_sign']), float(self.p['yaw_offset_rad']))
        pitch_rad = ticks_to_rad(pm.pos, float(self.p['pitch_sign']), float(self.p['pitch_offset_rad']))
        t_w_opt = self._t_world_base @ self._head_fk_mat(yaw_rad, pitch_rad) @ DEFAULT_T_CAM_OPT
        proj = self._ball_ekf.project_to_pixel(
            t_world_opt=t_w_opt, fx=self._track_fx, fy=self._track_fy,
            cx0=self._track_cx0, cy0=self._track_cy0,
            img_w=self._track_img_w, img_h=self._track_img_h, lead_s=0.05,
        )
        if proj is None:
            return
        hint = PointStamped()
        hint.header.stamp = self.get_clock().now().to_msg()
        hint.header.frame_id = 'camera_color_optical_frame'
        hint.point.x = proj[0]
        hint.point.y = proj[1]
        hint.point.z = float(max(self._last_ball_raw_box[2], self._last_ball_raw_box[3]))
        self.roi_hint_pub.publish(hint)

    def _track_search_tick(self):
        """20 Hz human-like lost-ball FSM + 3D EKF ROI hint publisher."""
        now = time.monotonic()
        with self._lock:
            self._publish_roi_hint_locked(now, self._by_name['yaw'], self._by_name['pitch'])
            if not self._auto_track or self._estop or not self._connected:
                if self._search_phase != 'idle':
                    self._reset_search_locked()
                return
            ym = self._by_name['yaw']
            pm = self._by_name['pitch']
            if not (ym.torque and pm.torque):
                self._auto_track = False
                self._reset_search_locked()
                self._pending_moves.clear()
                return
            if (
                ym.pos is None or pm.pos is None
                or ym.soft_min is None or ym.soft_max is None
                or pm.soft_min is None or pm.soft_max is None
            ):
                return

            y_lo, y_hi, p_lo, p_hi = self._track_bounds_locked(ym, pm)
            stall_thr = int(self.p['track_stall_load_thresh'])
            stalled = False
            for m, lo_m, hi_m in ((ym, y_lo, y_hi), (pm, p_lo, p_hi)):
                if abs(m.load) >= stall_thr:
                    stalled = True
                    backoff = 25 if m.pos < STS_CENTER_TICK else -25
                    safe_pos = int(_clamp(m.pos + backoff, lo_m, hi_m))
                    m.target = safe_pos
                    self._pending_moves[m.name] = (safe_pos, 180)
                    self._last_error = f"Stall/cable resistance on {m.name} (load={m.load/10:.0f}%), backed off"
            if stalled and self._search_phase in ('follow', 'scan'):
                # Skip the blocked waypoint immediately instead of pushing into cable/limit
                self._search_phase_t0 = 0.0
            seen_age = (now - self._track_last_seen_mono) if self._track_last_seen_mono > 0.0 else 1e9
            meas_age = (now - self._track_last_measured_mono) if self._track_last_measured_mono > 0.0 else 1e9
            coast_limit = float(self.p['track_coast_max_s']) + 0.04
            if seen_age <= 0.12 and meas_age <= coast_limit:
                return

            if not self._search_had_lock:
                if self._search_phase == 'idle':
                    # Brief 0.5s grace period in case a ball is already in view; then start zig-zag scan!
                    if (now - self._auto_track_enabled_mono) < 0.5:
                        return
                    self._search_loss_kind = 'initial_search'
                    self._search_scan_dir = 1 if ym.pos <= STS_CENTER_TICK else -1
                    self._start_scan_round_locked(now, ym, pm, narrow=False)
                    return

            # Evaluate causal intervention even while ball is occluded/hidden!
            causal_reg = self._eval_causal_locked(now, ym, pm, ball_visible=False)

            # Causal Dribble / Trap Active Coupling:
            # While the ball is hidden under a stationary foot ('trap') or moving dribbling leg ('dribble'),
            # keep smoothly tracking the coupled 3D foot/agent target for up to 1.8 s instead of scanning away!
            if (
                self._search_had_lock
                and causal_reg in ('trap', 'dribble')
                and meas_age <= 1.8
                and self._search_phase in ('idle', 'causal_couple', 'hold_occ')
            ):
                coupled_w = self._causal.coupled_ball_target_world(now)
                if coupled_w is not None:
                    self._search_phase = 'causal_couple'
                    self._search_phase_t0 = now
                    t_bw = invert_se3(self._t_world_base)
                    p_b = t_bw[:3, :3] @ coupled_w + t_bw[:3, 3]
                    gy, gp, ey, ep = solve_head_look_at_ik(
                        target_base=p_b, fk_fn=self._head_fk_mat, t_cam_opt=DEFAULT_T_CAM_OPT,
                        upside_down=self._track_upside_down,
                        yaw_pos=ym.pos, yaw_min=y_lo, yaw_max=y_hi,
                        pitch_pos=pm.pos, pitch_min=p_lo, pitch_max=p_hi,
                        yaw_sign_fk=float(self.p['yaw_sign']), pitch_sign_fk=float(self.p['pitch_sign']),
                        yaw_offset_rad=float(self.p['yaw_offset_rad']), pitch_offset_rad=float(self.p['pitch_offset_rad']),
                        yaw_sign_track=float(self.p['track_yaw_sign']), pitch_sign_track=float(self.p['track_pitch_sign']),
                        iters=3,
                    )
                    if self._ball_ekf.initialized:
                        self._ball_ekf.x[:3] = 0.7 * self._ball_ekf.x[:3] + 0.3 * coupled_w
                    sp = int(_clamp(min(self._speed, 300), SPEED_MIN, SPEED_MAX))
                    if abs(ey) > 2.5 or abs(ep) > 2.5:
                        ym.target = gy
                        pm.target = gp
                        self._pending_moves['yaw'] = (gy, sp)
                        self._pending_moves['pitch'] = (gp, sp)
                    return

            if self._search_phase == 'causal_couple':
                # Foot left / timeout -> hand back cleanly to kick/follow/scan decision
                self._search_phase = 'idle'

            if self._search_phase == 'idle':
                # Causal Pass/Kick prior: if a kick happened and a pass/goalpost 3D target exists, look there first!
                if causal_reg == 'kick_pass' and self._ball_ekf.initialized:
                    pass_w = self._causal.best_pass_target_world(
                        self._ball_ekf.x[:3], now, ball_vel_world=self._ball_ekf.x[3:]
                    )
                    if pass_w is not None:
                        t_bw = invert_se3(self._t_world_base)
                        p_b = t_bw[:3, :3] @ pass_w + t_bw[:3, 3]
                        gy, gp, _, _ = solve_head_look_at_ik(
                            target_base=p_b, fk_fn=self._head_fk_mat, t_cam_opt=DEFAULT_T_CAM_OPT,
                            upside_down=self._track_upside_down,
                            yaw_pos=ym.pos, yaw_min=y_lo, yaw_max=y_hi,
                            pitch_pos=pm.pos, pitch_min=p_lo, pitch_max=p_hi,
                            yaw_sign_fk=float(self.p['yaw_sign']), pitch_sign_fk=float(self.p['pitch_sign']),
                            yaw_offset_rad=float(self.p['yaw_offset_rad']), pitch_offset_rad=float(self.p['pitch_offset_rad']),
                            yaw_sign_track=float(self.p['track_yaw_sign']), pitch_sign_track=float(self.p['track_pitch_sign']),
                            iters=3,
                        )
                        self._search_loss_kind = 'causal_pass'
                        self._search_phase = 'follow'
                        self._search_phase_t0 = now
                        self._search_pause_until = 0.0
                        self._search_goal_yaw = gy
                        self._search_goal_pitch = gp
                        self._search_scan_dir = 1 if gy >= ym.pos else -1
                        self._search_scan_legs = 0
                        sp = int(_clamp(min(self._speed, int(self.p['track_follow_speed'])), SPEED_MIN, SPEED_MAX))
                        ym.target = gy
                        pm.target = gp
                        self._pending_moves['yaw'] = (gy, sp)
                        self._pending_moves['pitch'] = (gp, sp)
                        return

                u_norm, v_norm = self._last_ball_uv_norm
                loss_kind = classify_ball_loss(
                    u_norm=u_norm,
                    v_norm=v_norm,
                    world_vel_yaw_dps=self._track_world_vel_dps[0],
                )
                self._search_loss_kind = loss_kind
                self._search_scan_round = 0

                if loss_kind == 'interior_occlusion':
                    # Ball vanished near center (foot occlusion / possible kick in opposite dir!):
                    # Hold briefly right here so whichever side the kicked ball exits, we catch it immediately!
                    self._search_phase = 'hold_occ'
                    self._search_phase_t0 = now
                    self._search_pause_until = now + float(self.p['track_occlusion_hold_s'])
                    self._search_goal_yaw = ym.pos
                    self._search_goal_pitch = pm.pos
                    self._search_scan_dir = 1 if self._track_world_vel_dps[0] >= 0.0 else -1
                    return

                # Edge exit: chase along 3D EKF friction-damped trajectory (yaw + pitch)
                if self._ball_ekf.initialized:
                    self._ball_ekf.predict(now)
                    p_future_w = self._ball_ekf.predict_position_ahead(0.65)
                    t_bw = invert_se3(self._t_world_base)
                    p_future_b = t_bw[:3, :3] @ p_future_w + t_bw[:3, 3]
                    gy, gp, ey, _ = solve_head_look_at_ik(
                        target_base=p_future_b,
                        fk_fn=self._head_fk_mat,
                        t_cam_opt=DEFAULT_T_CAM_OPT,
                        upside_down=self._track_upside_down,
                        yaw_pos=ym.pos, yaw_min=y_lo, yaw_max=y_hi,
                        pitch_pos=pm.pos, pitch_min=p_lo, pitch_max=p_hi,
                        yaw_sign_fk=float(self.p['yaw_sign']),
                        pitch_sign_fk=float(self.p['pitch_sign']),
                        yaw_offset_rad=float(self.p['yaw_offset_rad']),
                        pitch_offset_rad=float(self.p['pitch_offset_rad']),
                        yaw_sign_track=float(self.p['track_yaw_sign']),
                        pitch_sign_track=float(self.p['track_pitch_sign']),
                        iters=3,
                    )
                    if abs(gy - ym.pos) < 110 and abs(self._track_err_yaw_deg) >= 5.0:
                        gy, gp, scan_dir = compute_follow_through_target(
                            last_err_yaw_deg=self._track_err_yaw_deg,
                            last_err_pitch_deg=self._track_err_pitch_deg,
                            last_world_vel_yaw_dps=self._track_world_vel_dps[0],
                            last_world_vel_pitch_dps=self._track_world_vel_dps[1],
                            yaw_pos=ym.pos, yaw_min=y_lo, yaw_max=y_hi,
                            pitch_pos=pm.pos, pitch_min=p_lo, pitch_max=p_hi,
                            yaw_sign=float(self.p['track_yaw_sign']),
                            pitch_sign=float(self.p['track_pitch_sign']),
                        )
                    else:
                        scan_dir = 1 if (gy >= ym.pos if abs(gy - ym.pos) > 20 else ey >= 0.0) else -1
                else:
                    gy, gp, scan_dir = compute_follow_through_target(
                        last_err_yaw_deg=self._track_err_yaw_deg,
                        last_err_pitch_deg=self._track_err_pitch_deg,
                        last_world_vel_yaw_dps=self._track_world_vel_dps[0],
                        last_world_vel_pitch_dps=self._track_world_vel_dps[1],
                        yaw_pos=ym.pos, yaw_min=y_lo, yaw_max=y_hi,
                        pitch_pos=pm.pos, pitch_min=p_lo, pitch_max=p_hi,
                        yaw_sign=float(self.p['track_yaw_sign']),
                        pitch_sign=float(self.p['track_pitch_sign']),
                    )
                self._search_phase = 'follow'
                self._search_phase_t0 = now
                self._search_pause_until = 0.0
                self._search_goal_yaw = gy
                self._search_goal_pitch = gp
                self._search_scan_dir = scan_dir
                self._search_scan_legs = 0
                sp = int(_clamp(min(self._speed, int(self.p['track_follow_speed'])), SPEED_MIN, SPEED_MAX))
                ym.target = gy
                pm.target = gp
                self._pending_moves['yaw'] = (gy, sp)
                self._pending_moves['pitch'] = (gp, sp)
                return

            if self._search_phase == 'hold_occ':
                if now >= self._search_pause_until:
                    # Still hidden after occlusion hold -> start narrow ±32° kick-recovery scan covering BOTH sides!
                    self._start_scan_round_locked(now, ym, pm, narrow=True)
                return

            if self._search_phase == 'follow':
                gy = self._search_goal_yaw if self._search_goal_yaw is not None else ym.pos
                gp = self._search_goal_pitch if self._search_goal_pitch is not None else pm.pos
                arrived = abs(ym.pos - gy) <= 35 and abs(pm.pos - gp) <= 35
                timed_out = (now - self._search_phase_t0) >= float(self.p['track_follow_timeout_s'])
                if arrived and self._search_pause_until == 0.0:
                    self._search_pause_until = now + 0.25
                    return
                if (arrived and now >= self._search_pause_until) or timed_out:
                    self._start_scan_round_locked(now, ym, pm, narrow=False)
                return

            if self._search_phase == 'scan':
                gy = self._search_goal_yaw if self._search_goal_yaw is not None else ym.pos
                gp = self._search_goal_pitch if self._search_goal_pitch is not None else pm.pos
                arrived = abs(ym.pos - gy) <= 35 and abs(pm.pos - gp) <= 35
                leg_timeout = (now - self._search_phase_t0) >= 3.2
                if arrived and self._search_pause_until == 0.0:
                    self._search_pause_until = now + 0.25
                    return
                if (arrived and now >= self._search_pause_until) or leg_timeout:
                    if not self._search_waypoints:
                        max_rounds = int(self.p['track_scan_max_rounds'])
                        if self._search_scan_round >= max_rounds:
                            self._search_phase = 'wait'
                            self._search_goal_yaw = None
                            self._search_goal_pitch = None
                            return
                        # Pause a few seconds before starting the next zig-zag scan round
                        self._search_phase = 'cooldown'
                        self._search_cooldown_until = now + float(self.p['track_scan_cooldown_s'])
                        self._search_goal_yaw = None
                        self._search_goal_pitch = None
                        return
                    wy, wp = self._search_waypoints.pop(0)
                    self._search_scan_legs += 1
                    self._search_phase_t0 = now
                    self._search_pause_until = 0.0
                    self._search_goal_yaw = wy
                    self._search_goal_pitch = wp
                    sp = int(_clamp(min(self._speed, int(self.p['track_scan_speed'])), SPEED_MIN, SPEED_MAX))
                    ym.target = wy
                    pm.target = wp
                    self._pending_moves['yaw'] = (wy, sp)
                    self._pending_moves['pitch'] = (wp, sp)
                return

            if self._search_phase == 'cooldown':
                if now >= self._search_cooldown_until:
                    self._search_scan_dir = -self._search_scan_dir
                    self._start_scan_round_locked(now, ym, pm, narrow=False)
                return

    def _track_status_locked(self) -> dict:
        now = time.monotonic()
        age = (now - self._track_last_seen_mono) if self._track_last_seen_mono > 0.0 else None
        locked = age is not None and age <= float(self.p['track_timeout_s'])
        coasting = locked and (not self._track_measured)
        if not self._auto_track:
            mode = 'off'
        elif coasting:
            mode = 'coasting'
        elif locked:
            mode = 'locked'
        elif self._search_phase == 'causal_couple':
            mode = 'causal_couple'
        elif self._search_phase == 'hold_occ':
            mode = 'hold_occ'
        elif self._search_phase == 'follow':
            mode = 'follow'
        elif self._search_phase == 'scan':
            mode = 'scan'
        elif self._search_phase == 'cooldown':
            mode = 'cooldown'
        else:
            mode = 'searching'
        ekf_ok = self._ball_ekf.initialized and (age is not None and age <= 2.5)
        b_pos = [round(float(v), 3) for v in self._ball_ekf.x[:3]] if ekf_ok else None
        b_vel = [round(float(v), 3) for v in self._ball_ekf.x[3:]] if ekf_ok else None
        return {
            'enabled': self._auto_track,
            'locked': locked,
            'coasting': coasting,
            'measured': self._track_measured if locked else False,
            'coast_frames': self._track_coast_frames if coasting else 0,
            'mode': mode,
            'available': RosDetection2D is not None,
            'target_id': self._track_target_id if locked else None,
            'score': round(self._track_score, 3) if (locked and self._track_measured) else 0.0,
            'err_yaw_deg': round(self._track_err_yaw_deg, 2) if locked else 0.0,
            'err_pitch_deg': round(self._track_err_pitch_deg, 2) if locked else 0.0,
            'world_vel_yaw_dps': round(self._track_world_vel_dps[0], 1) if locked else 0.0,
            'world_vel_pitch_dps': round(self._track_world_vel_dps[1], 1) if locked else 0.0,
            'lead_yaw_deg': round(self._track_lead_deg[0], 2) if locked else 0.0,
            'lead_pitch_deg': round(self._track_lead_deg[1], 2) if locked else 0.0,
            'ball_world': b_pos,
            'ball_vel': b_vel,
            'depth_m': None if (not ekf_ok or self._ball_ekf.last_depth_m is None) else round(float(self._ball_ekf.last_depth_m), 2),
            'depth_src': self._ball_ekf.last_depth_src if ekf_ok else 'none',
            'depth_dt_ms': round(self._ball_ekf.last_depth_dt_s * 1000.0, 1) if ekf_ok else 0.0,
            'depth_sigma_m': round(self._ball_ekf.last_depth_sigma_m, 3) if ekf_ok else 0.0,
            'reproj_px': round(self._ball_ekf.last_reproj_err_px, 1) if ekf_ok else 0.0,
            'age_s': None if age is None else round(age, 2),
            'search_phase': self._search_phase,
            'loss_kind': self._search_loss_kind,
            'scan_round': self._search_scan_round,
            'scan_max_rounds': int(self.p['track_scan_max_rounds']),
            'scan_leg': self._search_scan_legs,
            'causal': self._causal.to_dict(now),
            'upside_down': self._track_upside_down,
        }

    def _publish_status(self):
        now = time.monotonic()
        with self._lock:
            dt = max(1e-3, now - self._stat_t0)
            payload = {
                'connected': self._connected,
                'imu_ok': self._imu_ok,
                'imu_hz': round(self._imu_count / dt, 1),
                'body_imu_ok': self._body_imu_addr != 0,
                'body_imu_addr': f'0x{self._body_imu_addr:02X}' if self._body_imu_addr else None,
                'body_imu_hz': round(self._body_imu_count / dt, 1),
                'body_imu_cal_done': self._body_imu_filter.calibrated,
                'body_imu_rpy_deg': [round(v, 2) for v in self._body_imu_filter.rpy_deg()] if self._body_imu_filter.calibrated else None,
                'servo_hz': round(self._servo_count / dt, 1),
                'imu_dt_max_ms': round(self._imu_dt_max_ms, 2),
                'servo_errors': self._servo_errors,
                'yaw_deg': None if self._last_yaw_rad is None else round(math.degrees(self._last_yaw_rad), 2),
                'pitch_deg': None if self._last_pitch_rad is None else round(math.degrees(self._last_pitch_rad), 2),
                'auto_track': self._auto_track,
                'track_locked': self._track_status_locked()['locked'],
                'track_coasting': self._track_status_locked()['coasting'],
                'track_mode': self._track_status_locked()['mode'],
                'ball_world': self._track_status_locked()['ball_world'],
                'ball_vel': self._track_status_locked()['ball_vel'],
                'ball_depth_m': self._track_status_locked()['depth_m'],
                'ball_depth_src': self._track_status_locked()['depth_src'],
                'causal': self._track_status_locked()['causal'],
                'track_lead_deg': [round(self._track_lead_deg[0], 1), round(self._track_lead_deg[1], 1)],
                'error': self._last_error,
            }
            self._imu_count = 0
            self._body_imu_count = 0
            self._servo_count = 0
            self._imu_dt_max_ms = 0.0
            self._stat_t0 = now
        self.status_pub.publish(String(data=json.dumps(payload)))

    # ---------------- Web Slider Controller REST API ----------------
    def web_state(self) -> dict:
        with self._lock:
            return {
                'connected': self._connected,
                'mock': False,
                'port': str(self.p['port']),
                'estop': self._estop,
                'speed': self._speed,
                'speed_min': SPEED_MIN,
                'speed_max': SPEED_MAX,
                'timestamp': time.time(),
                'error': self._last_error,
                'track': self._track_status_locked(),
                'motors': [m.to_dict() for m in self._motors],
            }

    def _resolve_motor_locked(self, body: dict) -> _MotorState:
        if body.get('name') is not None:
            m = self._by_name.get(str(body['name']))
            if m is None:
                raise ValueError(f"Unknown motor '{body['name']}'.")
            return m
        if body.get('id') is not None:
            m = self._by_id.get(int(body['id']))
            if m is None:
                raise ValueError(f"Unknown motor id {body['id']}.")
            return m
        raise ValueError("Missing 'name' or 'id'.")

    def web_move(self, body: dict) -> tuple[int, dict]:
        with self._lock:
            if self._estop:
                return 409, {'ok': False, 'error': ESTOP_MSG, 'state': self.web_state()}
            if not self._connected:
                return 503, {'ok': False, 'error': 'Pico bridge not connected.', 'state': self.web_state()}
            # Any manual move yields control immediately.
            self._auto_track = False
            items = []
            if 'targets' in body and isinstance(body['targets'], dict):
                for k, v in body['targets'].items():
                    m = self._by_name.get(str(k))
                    if m is None:
                        return 400, {'ok': False, 'error': f"Unknown motor '{k}'.", 'state': self.web_state()}
                    items.append((m, float(v)))
            else:
                try:
                    m = self._resolve_motor_locked(body)
                except ValueError as e:
                    return 400, {'ok': False, 'error': str(e), 'state': self.web_state()}
                if 'target' not in body:
                    return 400, {'ok': False, 'error': "Missing 'target'.", 'state': self.web_state()}
                items.append((m, float(body['target'])))
            sp = self._speed if body.get('speed') is None else int(round(_clamp(float(body['speed']), SPEED_MIN, SPEED_MAX)))
            clamped = {}
            for m, t in items:
                if m.soft_min is None or m.soft_max is None:
                    return 503, {'ok': False, 'error': f"Limits for '{m.name}' not loaded yet.", 'state': self.web_state()}
                goal = int(_clamp(int(round(t)), m.soft_min, m.soft_max))
                m.target = goal
                self._pending_moves[m.name] = (goal, sp)
                clamped[m.name] = goal
        return 200, {'ok': True, 'clamped_targets': clamped, 'speed': sp, 'state': self.web_state()}

    def web_center(self, body: dict) -> tuple[int, dict]:
        return self.web_move({'targets': {m.name: STS_CENTER_TICK for m in self._motors}, 'speed': body.get('speed')})

    def web_torque(self, body: dict) -> tuple[int, dict]:
        if 'enable' not in body:
            return 400, {'ok': False, 'error': "Missing 'enable'.", 'state': self.web_state()}
        en = 1 if bool(body['enable']) else 0
        with self._lock:
            if en and self._estop:
                return 409, {'ok': False, 'error': ESTOP_MSG, 'state': self.web_state()}
            if not self._connected:
                return 503, {'ok': False, 'error': 'Pico bridge not connected.', 'state': self.web_state()}
            if body.get('name') is not None or body.get('id') is not None:
                try:
                    m = self._resolve_motor_locked(body)
                except ValueError as e:
                    return 400, {'ok': False, 'error': str(e), 'state': self.web_state()}
                target_id = m.id
                if not en:
                    self._auto_track = False
                    self._pending_moves.pop(m.name, None)
                else:
                    if m.pos is not None:
                        m.target = m.pos
            else:
                target_id = 0
                if not en:
                    self._auto_track = False
                    self._pending_moves.clear()
                else:
                    for m in self._motors:
                        if m.pos is not None:
                            m.target = m.pos
            self._cmd_queue.put(f'T,{target_id},{en}')
        return 200, {'ok': True, 'state': self.web_state()}

    def web_estop(self, body: dict) -> tuple[int, dict]:
        release = bool(body.get('release', False))
        with self._lock:
            if release:
                self._estop = False
                return 200, {'ok': True, 'state': self.web_state()}
            self._estop = True
            self._auto_track = False
            self._pending_moves.clear()
            for m in self._motors:
                if m.pos is not None:
                    m.target = m.pos
            self._cmd_queue.put('X')
        return 200, {'ok': True, 'state': self.web_state()}

    def web_limits(self, body: dict) -> tuple[int, dict]:
        with self._lock:
            try:
                m = self._resolve_motor_locked(body)
            except ValueError as e:
                return 400, {'ok': False, 'error': str(e), 'state': self.web_state()}
            if body.get('soft_min') is not None or body.get('soft_max') is not None:
                if m.eeprom_min is None or m.eeprom_max is None:
                    return 503, {'ok': False, 'error': 'EEPROM limits not loaded yet.', 'state': self.web_state()}
                lo = m.soft_min if body.get('soft_min') is None else int(_clamp(int(round(float(body['soft_min']))), m.eeprom_min, m.eeprom_max))
                hi = m.soft_max if body.get('soft_max') is None else int(_clamp(int(round(float(body['soft_max']))), m.eeprom_min, m.eeprom_max))
                if lo >= hi:
                    return 400, {'ok': False, 'error': f'soft_min ({lo}) must be < soft_max ({hi}).', 'state': self.web_state()}
                m.soft_min, m.soft_max = lo, hi
            if body.get('invert') is not None:
                m.invert = bool(body['invert'])
        return 200, {'ok': True, 'state': self.web_state()}

    def web_speed(self, body: dict) -> tuple[int, dict]:
        if 'speed' not in body:
            return 400, {'ok': False, 'error': "Missing 'speed'.", 'state': self.web_state()}
        with self._lock:
            self._speed = int(round(_clamp(float(body['speed']), SPEED_MIN, SPEED_MAX)))
        return 200, {'ok': True, 'speed': self._speed, 'state': self.web_state()}

    def web_track(self, body: dict) -> tuple[int, dict]:
        if 'enable' not in body:
            return 400, {'ok': False, 'error': "Missing 'enable'.", 'state': self.web_state()}
        en = bool(body['enable'])
        with self._lock:
            if en:
                if self._estop:
                    return 409, {'ok': False, 'error': ESTOP_MSG, 'state': self.web_state()}
                if not self._connected:
                    return 503, {'ok': False, 'error': 'Pico bridge not connected.', 'state': self.web_state()}
                if RosDetection2D is None:
                    return 503, {'ok': False, 'error': 'vision_msgs unavailable on host.', 'state': self.web_state()}
                if not all(m.torque for m in self._motors):
                    return 409, {
                        'ok': False,
                        'error': '请先点击「全部使能」(Torque ON)，再开启自动追球。',
                        'state': self.web_state(),
                    }
                self._auto_track = True
                self._auto_track_enabled_mono = time.monotonic()
                self._track_last_goal.clear()
                self._reset_search_locked()
                if self._track_last_measured_mono > 0.0 and (time.monotonic() - self._track_last_measured_mono) <= 1.0:
                    self._search_had_lock = True
                self._track_last_cmd_mono = 0.0
            else:
                self._auto_track = False
                self._reset_search_locked()
                self._pending_moves.clear()
                self._track_last_goal.clear()
                for m in self._motors:
                    if m.pos is not None:
                        m.target = m.pos
        return 200, {'ok': True, 'enabled': self._auto_track, 'state': self.web_state()}

    def _start_web_ui(self, host: str, port: int) -> ThreadingHTTPServer:
        node = self
        static_dir = _find_static_dir().resolve()

        class Handler(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'

            def log_message(self, _fmt, *_args):
                return

            def _send(self, code: int, body: bytes, ctype: str):
                self.send_response(code)
                self.send_header('Content-Type', ctype)
                self.send_header('Content-Length', str(len(body)))
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                if self.command != 'HEAD':
                    self.wfile.write(body)

            def _json(self, code: int, obj: dict):
                self._send(code, json.dumps(obj).encode('utf-8'), 'application/json; charset=utf-8')

            def _serve_static(self, rel: str):
                rel = unquote(rel)
                if '\x00' in rel or '..' in rel.replace('\\', '/').split('/') or rel.startswith('/'):
                    return self._json(403, {'ok': False, 'error': 'Forbidden'})
                target = (static_dir / rel).resolve()
                if not target.is_relative_to(static_dir) or not target.is_file():
                    return self._json(404, {'ok': False, 'error': 'Not found'})
                ctype = mimetypes.guess_type(target.name)[0] or 'application/octet-stream'
                if ctype.startswith('text/') or ctype in ('application/javascript', 'application/json'):
                    ctype += '; charset=utf-8'
                self._send(200, target.read_bytes(), ctype)

            def do_GET(self):
                path = urlsplit(self.path).path
                if path == '/api/state':
                    return self._json(200, node.web_state())
                if path in ('/', '/index.html'):
                    return self._serve_static('index.html')
                if path.startswith('/static/'):
                    return self._serve_static(path[len('/static/'):])
                if path == '/favicon.ico':
                    return self._send(204, b'', 'image/x-icon')
                self._json(404, {'ok': False, 'error': 'Not found'})

            def do_POST(self):
                path = urlsplit(self.path).path
                n = int(self.headers.get('Content-Length') or 0)
                raw = self.rfile.read(n) if 0 < n <= 65536 else b''
                try:
                    body = json.loads(raw.decode('utf-8')) if raw.strip() else {}
                except Exception:
                    return self._json(400, {'ok': False, 'error': 'Invalid JSON', 'state': node.web_state()})
                routes = {
                    '/api/move': node.web_move,
                    '/api/center': node.web_center,
                    '/api/torque': node.web_torque,
                    '/api/estop': node.web_estop,
                    '/api/limits': node.web_limits,
                    '/api/speed': node.web_speed,
                    '/api/track': node.web_track,
                }
                fn = routes.get(path)
                if fn is None:
                    return self._json(404, {'ok': False, 'error': 'Not found'})
                code, resp = fn(body)
                self._json(code, resp)

        httpd = ThreadingHTTPServer((host, port), Handler)
        httpd.daemon_threads = True
        threading.Thread(target=httpd.serve_forever, kwargs={'poll_interval': 0.2}, daemon=True).start()
        self.get_logger().info(f'Head Web UI listening on http://{host}:{port}/ (static={static_dir})')
        return httpd

    def destroy_node(self):
        self._stop_evt.set()
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
                self._httpd.server_close()
            except Exception:
                pass
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = PicoHeadBridge()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
