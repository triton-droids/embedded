"""3D World-Frame Ball EKF with R^3 -> R^2 Pinhole + Adaptive Depth Measurement Model,
Exact 3D Look-At Head IK, and 2D Zig-Zag (Raster) Lost-Ball Search.

Why R^3 state + R^3 -> R^2 measurement projection instead of 2D pixel tracking:
  1. Decouples camera pan/tilt and robot VIO motion from ball motion via live TF.
  2. Matches real sensor noise geometry: tight isotropic pixel bearing (sigma_uv ~ 3.5 px)
     combined with quadratic stereo depth uncertainty (sigma_Z ~ 0.02 + 0.025 * Z^2).
  3. Survives passive-IR D435 depth dropouts gracefully via bearing + weak monocular
     size prior (Z_mono = f * D_ball / box_px).
  4. Friction-damped 3D velocity propagation produces physically accurate follow-through
     when the ball leaves the camera FOV or passes behind an obstacle.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .fusion import transform

STS_TICKS_PER_REV = 4096
STS_CENTER_TICK = 2048

# Nominal optical frame relative to REP-103 camera_link (+X fwd, +Y left, +Z up)
# -> optical (+X right, +Y down, +Z fwd):
#   x_opt = -y_cam, y_opt = -z_cam, z_opt = +x_cam
# RealSense D435 also has ~15 mm +Y offset from camera_link to color optical center.
DEFAULT_R_CAM_OPT = np.array(
    [
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=float,
)
DEFAULT_T_CAM_OPT = transform(DEFAULT_R_CAM_OPT, (0.0, 0.015, 0.0))


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


def invert_se3(mat: np.ndarray) -> np.ndarray:
    r = mat[:3, :3]
    t = mat[:3, 3]
    out = np.eye(4, dtype=float)
    out[:3, :3] = r.T
    out[:3, 3] = -(r.T @ t)
    return out


def quat_to_matrix(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1e-12:
        return np.eye(3, dtype=float)
    x, y, z, w = qx / n, qy / n, qz / n, qw / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


@dataclass
class BallEKFConfig:
    friction_gamma: float = 0.85       # Rolling velocity damping [1/s]
    accel_sigma_xy: float = 2.4        # Process acceleration noise XY [m/s^2]
    accel_sigma_z: float = 1.2         # Process acceleration noise Z [m/s^2]
    pixel_sigma: float = 3.5           # YOLO bbox center noise [px]
    depth_sigma_base: float = 0.025    # D435 base depth sigma [m]
    depth_sigma_quad: float = 0.025    # D435 quadratic range sigma [1/m]
    mono_px_sigma: float = 1.5         # YOLO bbox width/height noise [px]
    mono_rel_sigma: float = 0.12       # Irreducible relative sigma for monocular size depth
    ball_diameter_m: float = 0.19      # FIFA size-3 soccer ball diameter [m]
    min_depth_m: float = 0.25
    max_depth_m: float = 6.0           # Max passive D435 stereo depth [m]
    stereo_fuse_min_m: float = 3.5     # Below this range stereo dominates; [3.5, 6.0] fuses with size
    mono_min_box_px: float = 6.0       # Minimum effective box diameter [px] (covers 12-14 m at 720p)
    mono_max_depth_m: float = 16.0     # Maximum monocular apparent-size range [m]
    mono_box_scale: float = 1.0        # Initial YOLO bbox tightness factor
    mono_auto_calibrate: bool = True   # Online near-field (1.0-3.5 m) box tightness self-calibration
    mono_margin_px: float = 4.0        # Border margin [px] for clip detection
    mono_aspect_tol: float = 0.28      # Max perspective-corrected aspect distortion before rejecting size
    gate_chi2_uv: float = 36.0         # 6-sigma reprojection gate in R^2
    reinit_reject_count: int = 2       # Consecutive gated frames before re-init
    confirm_frames: int = 2            # Consecutive hits to confirm a brand-new raw track
    depth_max_dt_s: float = 0.18       # Reject depth older/skewed beyond this vs RGB stamp
    depth_dt_grace_s: float = 0.025    # Zero penalty below 25 ms (30 Hz depth vs 60 Hz RGB)
    depth_dt_sigma_mps: float = 2.0    # Extra depth sigma per second of excess RGB-depth skew


@dataclass
class BallCandidate:
    u: float
    v: float
    box_w_px: float
    box_h_px: float
    score: float
    depth_m: Optional[float] = None
    depth_dt_s: float = 0.0


class BallEKF3D:
    """6-DOF (position + velocity) world-frame EKF with R^3 -> R^2 + depth fusion."""

    def __init__(self, config: Optional[BallEKFConfig] = None):
        self.cfg = config or BallEKFConfig()
        self.x: Optional[np.ndarray] = None  # [px, py, pz, vx, vy, vz] in world frame
        self.P: Optional[np.ndarray] = None
        self.last_t: Optional[float] = None
        self.last_meas_t: Optional[float] = None
        self.last_depth_src: str = 'none'
        self.last_depth_m: Optional[float] = None
        self.last_depth_dt_s: float = 0.0
        self.last_depth_sigma_m: float = 0.0
        self.last_reproj_err_px: float = 0.0
        self._rejects: int = 0
        self._tentative_uv: Optional[tuple[float, float]] = None
        self._tentative_t: float = 0.0
        self._tentative_hits: int = 0
        self.track_id: int = 0
        self._box_scale_samples: list[float] = []

    @property
    def box_scale(self) -> float:
        if len(self._box_scale_samples) < 5:
            return float(self.cfg.mono_box_scale)
        return _clamp(float(np.median(self._box_scale_samples)), 0.75, 1.35)

    def reset(self):
        self.x = None
        self.P = None
        self.last_t = None
        self.last_meas_t = None
        self.last_depth_src = 'none'
        self.last_depth_m = None
        self.last_depth_dt_s = 0.0
        self.last_depth_sigma_m = 0.0
        self.last_reproj_err_px = 0.0
        self._rejects = 0
        self._tentative_uv = None
        self._tentative_t = 0.0
        self._tentative_hits = 0

    @property
    def initialized(self) -> bool:
        return self.x is not None and self.P is not None

    def _transition_and_q(self, dt: float) -> tuple[np.ndarray, np.ndarray]:
        dt = max(0.0, min(dt, 2.0))
        g = self.cfg.friction_gamma
        if g > 1e-5:
            alpha = math.exp(-g * dt)
            beta = (1.0 - alpha) / g
        else:
            alpha = 1.0
            beta = dt
        F = np.eye(6, dtype=float)
        F[0, 3] = F[1, 4] = F[2, 5] = beta
        F[3, 3] = F[4, 4] = F[5, 5] = alpha

        sxy2 = self.cfg.accel_sigma_xy ** 2
        sz2 = self.cfg.accel_sigma_z ** 2
        sig = np.array([sxy2, sxy2, sz2], dtype=float)
        Q = np.zeros((6, 6), dtype=float)
        q_pp = 0.25 * (dt ** 4)
        q_pv = 0.5 * (dt ** 3)
        q_vv = dt ** 2
        for i in range(3):
            Q[i, i] = q_pp * sig[i]
            Q[i, i + 3] = q_pv * sig[i]
            Q[i + 3, i] = q_pv * sig[i]
            Q[i + 3, i + 3] = q_vv * sig[i]
        return F, Q

    def predict(self, t_s: float) -> Optional[np.ndarray]:
        """Propagate 3D state forward to ``t_s`` using friction-damped CV dynamics."""
        if not self.initialized:
            return None
        assert self.x is not None and self.P is not None
        if self.last_t is None:
            self.last_t = t_s
            return self.x.copy()
        dt = t_s - self.last_t
        if dt <= 0.0:
            return self.x.copy()
        F, Q = self._transition_and_q(dt)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.last_t = t_s
        return self.x.copy()

    def predict_position_ahead(self, lead_s: float) -> Optional[np.ndarray]:
        """Return predicted 3D world position ``lead_s`` seconds ahead without mutating state."""
        if not self.initialized:
            return None
        assert self.x is not None
        F, _ = self._transition_and_q(max(0.0, lead_s))
        return (F @ self.x)[:3].copy()

    def _estimate_mono_depth(
        self,
        *,
        box_w_px: float,
        box_h_px: float,
        fx: float,
        u: Optional[float] = None,
        v: Optional[float] = None,
        fy: Optional[float] = None,
        cx0: Optional[float] = None,
        cy0: Optional[float] = None,
        img_w: Optional[float] = None,
        img_h: Optional[float] = None,
        scale_override: Optional[float] = None,
    ) -> tuple[Optional[float], float, bool]:
        """Perspective-corrected, clip-aware apparent-size depth ``(z_mono, sigma_mono, is_partial)``."""
        if fx <= 1.0 or not (math.isfinite(box_w_px) and math.isfinite(box_h_px)) or box_w_px <= 0.0 or box_h_px <= 0.0:
            return None, 1.0, False
        fy_eff = float(fx if (fy is None or fy <= 1.0) else fy)
        scale = float(self.box_scale if scale_override is None else scale_override)

        corr_x = 1.0
        corr_y = 1.0
        if u is not None and cx0 is not None and math.isfinite(u) and math.isfinite(cx0):
            a = (float(u) - float(cx0)) / float(fx)
            corr_x = math.sqrt(1.0 + a * a)
        if v is not None and cy0 is not None and math.isfinite(v) and math.isfinite(cy0):
            b = (float(v) - float(cy0)) / fy_eff
            corr_y = math.sqrt(1.0 + b * b)

        n_edges = 0
        touch_tb = False
        touch_lr = False
        if (
            u is not None and v is not None
            and img_w is not None and img_h is not None
            and img_w > 0.0 and img_h > 0.0
        ):
            m = float(self.cfg.mono_margin_px)
            tl = (u - 0.5 * box_w_px) <= m
            tr = (u + 0.5 * box_w_px) >= (img_w - m)
            tt = (v - 0.5 * box_h_px) <= m
            tb = (v + 0.5 * box_h_px) >= (img_h - m)
            n_edges = int(tl) + int(tr) + int(tt) + int(tb)
            touch_tb = tt or tb
            touch_lr = tl or tr
            if n_edges >= 2:
                return None, 1.0, True

        wn = (float(box_w_px) * scale) / (float(fx) * corr_x)
        hn = (float(box_h_px) * scale) / (fy_eff * corr_y)

        if n_edges == 1:
            if touch_tb and box_w_px >= box_h_px * 0.9:
                s_n = wn
                d_eff = float(box_w_px) * scale / corr_x
            elif touch_lr and box_h_px >= box_w_px * 0.9:
                s_n = hn
                d_eff = float(box_h_px) * scale / corr_y
            else:
                return None, 1.0, True
            is_partial = True
        else:
            ratio = min(wn, hn) / max(wn, hn)
            if ratio < (1.0 - float(self.cfg.mono_aspect_tol)):
                return None, 1.0, True
            s_n = math.sqrt(wn * hn)
            d_eff = math.sqrt((float(box_w_px) / corr_x) * (float(box_h_px) / corr_y)) * scale
            is_partial = False

        if s_n <= 1e-6 or d_eff < float(self.cfg.mono_min_box_px):
            return None, 1.0, is_partial

        z_mono = float(self.cfg.ball_diameter_m) / s_n
        if not (self.cfg.min_depth_m <= z_mono <= self.cfg.mono_max_depth_m):
            return None, 1.0, is_partial

        sigma_rel = math.hypot(float(self.cfg.mono_px_sigma) / d_eff, float(self.cfg.mono_rel_sigma))
        sigma_mono = max(0.15, z_mono * sigma_rel)
        if is_partial:
            sigma_mono *= 1.5
        return float(z_mono), float(sigma_mono), is_partial

    def _choose_depth(
        self,
        *,
        depth_m: Optional[float],
        box_w_px: float,
        box_h_px: float,
        fx: float,
        depth_dt_s: float = 0.0,
        head_omega_rad_s: float = 0.0,
        u: Optional[float] = None,
        v: Optional[float] = None,
        fy: Optional[float] = None,
        cx0: Optional[float] = None,
        cy0: Optional[float] = None,
        img_w: Optional[float] = None,
        img_h: Optional[float] = None,
    ) -> tuple[Optional[float], float, str]:
        """Fuse D435 depth with RGB-depth timestamp skew inflation & apparent-size ranging."""
        z_mono, sigma_mono, is_partial = self._estimate_mono_depth(
            box_w_px=box_w_px, box_h_px=box_h_px, fx=fx,
            u=u, v=v, fy=fy, cx0=cx0, cy0=cy0, img_w=img_w, img_h=img_h,
        )

        dt_abs = abs(float(depth_dt_s)) if math.isfinite(depth_dt_s) else 0.0
        omega = abs(float(head_omega_rad_s)) if math.isfinite(head_omega_rad_s) else 0.0

        depth_ok = (
            depth_m is not None
            and math.isfinite(depth_m)
            and self.cfg.min_depth_m <= depth_m <= self.cfg.max_depth_m
            and dt_abs <= self.cfg.depth_max_dt_s
        )
        if depth_ok and z_mono is not None:
            # Reject obvious background-wall depth spikes that disagree wildly with apparent ball size.
            ratio = float(depth_m) / z_mono
            if not (0.45 <= ratio <= 2.0):
                depth_ok = False

        if depth_ok:
            z = float(depth_m)
            sigma_base = self.cfg.depth_sigma_base + self.cfg.depth_sigma_quad * (z * z)
            dt_excess = max(0.0, dt_abs - self.cfg.depth_dt_grace_s)
            sigma_skew = self.cfg.depth_dt_sigma_mps * dt_excess + 0.35 * z * omega * dt_abs
            sigma = math.hypot(sigma_base, sigma_skew)

            # Online near-field calibration of YOLO bbox tightness against high-accuracy stereo.
            if self.cfg.mono_auto_calibrate and not is_partial and (1.0 <= z <= self.cfg.stereo_fuse_min_m):
                z_raw, _, raw_partial = self._estimate_mono_depth(
                    box_w_px=box_w_px, box_h_px=box_h_px, fx=fx,
                    u=u, v=v, fy=fy, cx0=cx0, cy0=cy0, img_w=img_w, img_h=img_h,
                    scale_override=1.0,
                )
                if z_raw is not None and not raw_partial:
                    alpha = z_raw / z
                    if 0.75 <= alpha <= 1.35:
                        self._box_scale_samples.append(alpha)
                        if len(self._box_scale_samples) > 25:
                            self._box_scale_samples.pop(0)

            if z_mono is not None and z >= self.cfg.stereo_fuse_min_m:
                inv_v_d = 1.0 / max(sigma * sigma, 1e-6)
                inv_v_m = 1.0 / max(sigma_mono * sigma_mono, 1e-6)
                z_fused = (z * inv_v_d + z_mono * inv_v_m) / (inv_v_d + inv_v_m)
                sigma_fused = math.sqrt(1.0 / (inv_v_d + inv_v_m))
                return float(z_fused), float(sigma_fused), 'fused'

            return z, sigma, 'd435'
        if z_mono is not None:
            return z_mono, sigma_mono, 'mono'
        return None, 1.0, 'bearing_only'

    def _init_from_measurement(
        self,
        *,
        t_s: float,
        u: float,
        v: float,
        fx: float,
        fy: float,
        cx0: float,
        cy0: float,
        z_m: float,
        z_sigma: float,
        t_world_opt: np.ndarray,
        depth_src: str,
        depth_dt_s: float = 0.0,
    ):
        p_opt = np.array([(u - cx0) * z_m / fx, (v - cy0) * z_m / fy, z_m], dtype=float)
        r_wo = t_world_opt[:3, :3]
        t_wo = t_world_opt[:3, 3]
        p_w = r_wo @ p_opt + t_wo

        # Back-project measurement covariance from optical (u, v, Z) into world XYZ
        sig_xy = (self.cfg.pixel_sigma * z_m / max(1.0, min(fx, fy)))
        P_opt = np.diag([sig_xy ** 2 + 0.01, sig_xy ** 2 + 0.01, z_sigma ** 2 + 0.02])
        P_pos = r_wo @ P_opt @ r_wo.T
        P = np.zeros((6, 6), dtype=float)
        P[:3, :3] = P_pos
        P[3:, 3:] = np.diag([1.5 ** 2, 1.5 ** 2, 0.8 ** 2])

        self.x = np.array([p_w[0], p_w[1], p_w[2], 0.0, 0.0, 0.0], dtype=float)
        self.P = P
        self.last_t = t_s
        self.last_meas_t = t_s
        self.last_depth_src = depth_src
        self.last_depth_m = z_m
        self.last_depth_dt_s = abs(float(depth_dt_s))
        self.last_depth_sigma_m = float(z_sigma)
        self.last_reproj_err_px = 0.0
        self._rejects = 0

    def update(
        self,
        *,
        t_s: float,
        u: float,
        v: float,
        box_w_px: float,
        box_h_px: float,
        fx: float,
        fy: float,
        cx0: float,
        cy0: float,
        t_world_opt: np.ndarray,
        depth_m: Optional[float] = None,
        depth_dt_s: float = 0.0,
        head_omega_rad_s: float = 0.0,
        img_w: Optional[float] = None,
        img_h: Optional[float] = None,
    ) -> bool:
        """Fuse one raw optical-frame 2D detection (+ optional D435 depth) via R^3 -> R^2 EKF."""
        if fx <= 1.0 or fy <= 1.0:
            return False

        z_meas, z_sigma, depth_src = self._choose_depth(
            depth_m=depth_m,
            box_w_px=box_w_px,
            box_h_px=box_h_px,
            fx=fx,
            depth_dt_s=depth_dt_s,
            head_omega_rad_s=head_omega_rad_s,
            u=u,
            v=v,
            fy=fy,
            cx0=cx0,
            cy0=cy0,
            img_w=img_w,
            img_h=img_h,
        )

        if not self.initialized:
            z_init = z_meas if z_meas is not None else 1.5
            s_init = z_sigma if z_meas is not None else 0.8
            self._init_from_measurement(
                t_s=t_s, u=u, v=v, fx=fx, fy=fy, cx0=cx0, cy0=cy0,
                z_m=z_init, z_sigma=s_init, t_world_opt=t_world_opt,
                depth_src=depth_src, depth_dt_s=depth_dt_s,
            )
            return True

        self.predict(t_s)
        assert self.x is not None and self.P is not None

        r_wo = t_world_opt[:3, :3]
        t_wo = t_world_opt[:3, 3]
        r_ow = r_wo.T
        p_c = r_ow @ (self.x[:3] - t_wo)
        xc, yc, zc = float(p_c[0]), float(p_c[1]), float(p_c[2])
        if zc <= 0.15:
            z_init = z_meas if z_meas is not None else 1.5
            s_init = z_sigma if z_meas is not None else 0.8
            self._init_from_measurement(
                t_s=t_s, u=u, v=v, fx=fx, fy=fy, cx0=cx0, cy0=cy0,
                z_m=z_init, z_sigma=s_init, t_world_opt=t_world_opt,
                depth_src=depth_src, depth_dt_s=depth_dt_s,
            )
            return True

        # R^3 -> R^2 pinhole prediction + analytical Jacobian
        u_hat = fx * xc / zc + cx0
        v_hat = fy * yc / zc + cy0
        y_uv = np.array([u - u_hat, v - v_hat], dtype=float)
        self.last_reproj_err_px = float(math.hypot(y_uv[0], y_uv[1]))

        inv_z = 1.0 / zc
        inv_z2 = inv_z * inv_z
        J_uv_c = np.array(
            [
                [fx * inv_z, 0.0, -fx * xc * inv_z2],
                [0.0, fy * inv_z, -fy * yc * inv_z2],
            ],
            dtype=float,
        )
        H_uv = np.zeros((2, 6), dtype=float)
        H_uv[:, :3] = J_uv_c @ r_ow
        R_uv = np.diag([self.cfg.pixel_sigma ** 2, self.cfg.pixel_sigma ** 2])

        # Mahalanobis reprojection gate in R^2
        S_uv = H_uv @ self.P @ H_uv.T + R_uv
        try:
            d2 = float(y_uv.T @ np.linalg.solve(S_uv, y_uv))
        except np.linalg.LinAlgError:
            d2 = 0.0

        if d2 > self.cfg.gate_chi2_uv:
            self._rejects += 1
            stale = (self.last_meas_t is None) or ((t_s - self.last_meas_t) > 0.6)
            needed = 1 if stale else self.cfg.reinit_reject_count
            if self._rejects >= needed:
                z_init = z_meas if z_meas is not None else 1.5
                s_init = z_sigma if z_meas is not None else 0.8
                self._init_from_measurement(
                    t_s=t_s, u=u, v=v, fx=fx, fy=fy, cx0=cx0, cy0=cy0,
                    z_m=z_init, z_sigma=s_init, t_world_opt=t_world_opt, depth_src=depth_src,
                )
                return True
            return False

        self._rejects = 0

        if z_meas is not None:
            y = np.array([y_uv[0], y_uv[1], z_meas - zc], dtype=float)
            H = np.zeros((3, 6), dtype=float)
            H[:2, :] = H_uv
            H[2, :3] = r_ow[2, :]  # d(Z_c) / d(p_w)
            R = np.diag([self.cfg.pixel_sigma ** 2, self.cfg.pixel_sigma ** 2, z_sigma ** 2])
        else:
            y = y_uv
            H = H_uv
            R = R_uv

        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I6 = np.eye(6, dtype=float)
        IKH = I6 - K @ H
        self.P = IKH @ self.P @ IKH.T + K @ R @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        self.last_meas_t = t_s
        self.last_depth_src = depth_src
        self.last_depth_m = z_meas if z_meas is not None else zc
        self.last_depth_dt_s = abs(float(depth_dt_s))
        self.last_depth_sigma_m = float(z_sigma)
        return True


    def project_to_pixel(
        self,
        *,
        t_world_opt: np.ndarray,
        fx: float,
        fy: float,
        cx0: float,
        cy0: float,
        img_w: float,
        img_h: float,
        lead_s: float = 0.0,
    ) -> Optional[tuple[float, float]]:
        """Project current (or ``lead_s`` ahead) 3D world ball into raw optical pixels."""
        if not self.initialized or fx <= 1.0 or fy <= 1.0:
            return None
        p_w = self.predict_position_ahead(lead_s) if lead_s > 0.0 else self.x[:3]
        if p_w is None:
            return None
        r_ow = t_world_opt[:3, :3].T
        p_c = r_ow @ (p_w - t_world_opt[:3, 3])
        if p_c[2] <= 0.15:
            return None
        u = float(fx * p_c[0] / p_c[2] + cx0)
        v = float(fy * p_c[1] / p_c[2] + cy0)
        if not (-0.15 * img_w <= u <= 1.15 * img_w and -0.15 * img_h <= v <= 1.15 * img_h):
            return None
        return _clamp(u, 0.0, max(0.0, img_w - 1.0)), _clamp(v, 0.0, max(0.0, img_h - 1.0))

    def associate_and_update(
        self,
        candidates: list[BallCandidate],
        *,
        t_s: float,
        fx: float,
        fy: float,
        cx0: float,
        cy0: float,
        t_world_opt: np.ndarray,
        confirm_frames: Optional[int] = None,
        head_omega_rad_s: float = 0.0,
        img_w: Optional[float] = None,
        img_h: Optional[float] = None,
    ) -> Optional[BallCandidate]:
        """Single-stage 3D Mahalanobis multi-candidate association + EKF update (zero 2D filter lag).

        - If the EKF is already active and fresh, evaluates the exact R^3 -> R^2 reprojection
          Mahalanobis distance d^2 for every raw candidate under live ``t_world_opt`` and updates
          with the closest in-gate candidate (completely immune to fast head pan/tilt!).
        - If uninitialized or stale (> 0.6 s), requires ``confirm_frames`` (default 2) mutually
          consistent consecutive detections before confirming a brand-new track.
        """
        if fx <= 1.0 or fy <= 1.0:
            return None
        if not candidates:
            if self.initialized:
                self.predict(t_s)
            return None

        req_confirm = self.cfg.confirm_frames if confirm_frames is None else max(1, int(confirm_frames))
        stale = (not self.initialized) or (self.last_meas_t is None) or ((t_s - self.last_meas_t) > 0.6)

        if self.initialized and not stale:
            self.predict(t_s)
            assert self.x is not None and self.P is not None
            r_ow = t_world_opt[:3, :3].T
            p_c = r_ow @ (self.x[:3] - t_world_opt[:3, 3])
            xc, yc, zc = float(p_c[0]), float(p_c[1]), float(p_c[2])
            if zc > 0.15:
                u_hat = fx * xc / zc + cx0
                v_hat = fy * yc / zc + cy0
                inv_z = 1.0 / zc
                inv_z2 = inv_z * inv_z
                J_uv_c = np.array(
                    [[fx * inv_z, 0.0, -fx * xc * inv_z2], [0.0, fy * inv_z, -fy * yc * inv_z2]],
                    dtype=float,
                )
                H_uv = np.zeros((2, 6), dtype=float)
                H_uv[:, :3] = J_uv_c @ r_ow
                R_uv = np.diag([self.cfg.pixel_sigma ** 2, self.cfg.pixel_sigma ** 2])
                S_uv = H_uv @ self.P @ H_uv.T + R_uv

                best_cand = None
                best_d2 = float('inf')
                for c in candidates:
                    y_uv = np.array([c.u - u_hat, c.v - v_hat], dtype=float)
                    try:
                        d2 = float(y_uv.T @ np.linalg.solve(S_uv, y_uv))
                    except np.linalg.LinAlgError:
                        d2 = float(y_uv @ y_uv) / (self.cfg.pixel_sigma ** 2)
                    if d2 <= self.cfg.gate_chi2_uv and d2 < best_d2:
                        best_d2 = d2
                        best_cand = c

                if best_cand is not None:
                    self._tentative_hits = 0
                    self._tentative_uv = None
                    ok = self.update(
                        t_s=t_s, u=best_cand.u, v=best_cand.v,
                        box_w_px=best_cand.box_w_px, box_h_px=best_cand.box_h_px,
                        fx=fx, fy=fy, cx0=cx0, cy0=cy0,
                        t_world_opt=t_world_opt, depth_m=best_cand.depth_m,
                        depth_dt_s=best_cand.depth_dt_s,
                        head_omega_rad_s=head_omega_rad_s,
                        img_w=img_w, img_h=img_h,
                    )
                    return best_cand if ok else None

        # New track or out-of-gate jump: require consistent multi-frame confirmation on highest-score candidate
        best_raw = max(candidates, key=lambda c: c.score)
        if (
            self._tentative_uv is not None
            and (t_s - self._tentative_t) <= 0.25
            and math.hypot(best_raw.u - self._tentative_uv[0], best_raw.v - self._tentative_uv[1])
                <= max(70.0, 2.0 * max(best_raw.box_w_px, best_raw.box_h_px))
        ):
            self._tentative_hits += 1
        else:
            self._tentative_hits = 1
        self._tentative_uv = (best_raw.u, best_raw.v)
        self._tentative_t = t_s

        if self._tentative_hits < req_confirm:
            return None

        # Confirmed new (or re-acquired) track -> initialize EKF cleanly with zero 2D lag!
        z_meas, z_sigma, depth_src = self._choose_depth(
            depth_m=best_raw.depth_m,
            box_w_px=best_raw.box_w_px,
            box_h_px=best_raw.box_h_px,
            fx=fx,
            depth_dt_s=best_raw.depth_dt_s,
            head_omega_rad_s=head_omega_rad_s,
            u=best_raw.u,
            v=best_raw.v,
            fy=fy,
            cx0=cx0,
            cy0=cy0,
            img_w=img_w,
            img_h=img_h,
        )
        z_init = z_meas if z_meas is not None else 1.5
        s_init = z_sigma if z_meas is not None else 0.8
        self._init_from_measurement(
            t_s=t_s, u=best_raw.u, v=best_raw.v, fx=fx, fy=fy, cx0=cx0, cy0=cy0,
            z_m=z_init, z_sigma=s_init, t_world_opt=t_world_opt,
            depth_src=depth_src, depth_dt_s=best_raw.depth_dt_s,
        )
        self.track_id += 1
        self._tentative_hits = 0
        self._tentative_uv = None
        return best_raw

def solve_head_look_at_ik(
    *,
    target_base: np.ndarray,
    fk_fn,
    t_cam_opt: np.ndarray,
    upside_down: bool,
    yaw_pos: int,
    yaw_min: int,
    yaw_max: int,
    pitch_pos: int,
    pitch_min: int,
    pitch_max: int,
    yaw_sign_fk: float,
    pitch_sign_fk: float,
    yaw_offset_rad: float = 0.0,
    pitch_offset_rad: float = 0.0,
    yaw_sign_track: float = 1.0,
    pitch_sign_track: float = -1.0,
    iters: int = 3,
) -> tuple[int, int, float, float]:
    """Solve exact 2-DOF head IK to center a 3D point ``target_base`` in ``camera_color_optical_frame``.

    Returns ``(yaw_goal_tick, pitch_goal_tick, err_yaw_deg_from_cur, err_pitch_deg_from_cur)``.
    """
    ticks_per_rad = STS_TICKS_PER_REV / (2.0 * math.pi)
    ticks_per_deg = STS_TICKS_PER_REV / 360.0

    def _bearing_err_deg(y_tick: float, p_tick: float) -> tuple[float, float]:
        y_rad = ((y_tick - STS_CENTER_TICK) / ticks_per_rad) * yaw_sign_fk + yaw_offset_rad
        p_rad = ((p_tick - STS_CENTER_TICK) / ticks_per_rad) * pitch_sign_fk + pitch_offset_rad
        t_b_opt = fk_fn(y_rad, p_rad) @ t_cam_opt
        p_c = invert_se3(t_b_opt)[:3, :3] @ (target_base - t_b_opt[:3, 3])
        xc, yc, zc = float(p_c[0]), float(p_c[1]), float(p_c[2])
        # Guard when target is behind the camera plane: turn in the horizontal direction of X_c
        zc_eff = max(0.05, zc) if zc > -0.05 else 0.05
        if upside_down:
            du, dv = -xc, -yc
        else:
            du, dv = xc, yc
        if zc <= 0.0:
            ey = math.copysign(90.0, du if abs(du) > 1e-4 else 1.0)
            ep = math.degrees(math.atan2(dv, max(0.15, abs(xc))))
        else:
            ey = math.degrees(math.atan2(du, zc_eff))
            ep = math.degrees(math.atan2(dv, zc_eff))
        return ey, ep

    cur_ey, cur_ep = _bearing_err_deg(float(yaw_pos), float(pitch_pos))
    y_t = float(yaw_pos)
    p_t = float(pitch_pos)
    for _ in range(max(1, iters)):
        ey, ep = _bearing_err_deg(y_t, p_t)
        y_t = _clamp(y_t + yaw_sign_track * ey * ticks_per_deg, float(yaw_min), float(yaw_max))
        p_t = _clamp(p_t + pitch_sign_track * ep * ticks_per_deg, float(pitch_min), float(pitch_max))
        if abs(ey) < 0.08 and abs(ep) < 0.08:
            break

    return int(round(y_t)), int(round(p_t)), cur_ey, cur_ep


def build_zigzag_scan_waypoints(
    *,
    yaw_pos: int,
    yaw_min: int,
    yaw_max: int,
    pitch_pos: int,
    pitch_min: int,
    pitch_max: int,
    preferred_yaw_dir: int = 1,
    half_span_ticks: int = 680,
    margin_ticks: int = 60,
    high_pitch_deg: float = -12.0,
    low_pitch_deg: float = -36.0,
) -> list[tuple[int, int]]:
    """Build a human-like 2-row zig-zag (之字形) yaw x pitch search waypoint list.

    Row 1 sweeps yaw at the elevation nearest the ball's last pitch (clamped to the
    floor-looking band), then Row 2 tilts to the complementary elevation (near vs
    mid/far floor) and sweeps back, followed by a final return sweep on Row 1.
    """
    ticks_per_deg = STS_TICKS_PER_REV / 360.0
    safe_lo = yaw_min + margin_ticks
    safe_hi = yaw_max - margin_ticks
    if safe_lo >= safe_hi:
        lo, hi = yaw_min, yaw_max
    else:
        lo = max(safe_lo, STS_CENTER_TICK - half_span_ticks)
        hi = min(safe_hi, STS_CENTER_TICK + half_span_ticks)
        if lo >= hi:
            lo, hi = safe_lo, safe_hi

    p_hi = int(_clamp(round(STS_CENTER_TICK + high_pitch_deg * ticks_per_deg), pitch_min + 30, pitch_max - 30))
    p_lo = int(_clamp(round(STS_CENTER_TICK + low_pitch_deg * ticks_per_deg), pitch_min + 30, pitch_max - 30))
    cur_p_deg = (pitch_pos - STS_CENTER_TICK) / ticks_per_deg

    # Start on the pitch row closest to where the ball was last seen, then switch to the other row
    if cur_p_deg < 0.5 * (high_pitch_deg + low_pitch_deg):
        row1_p, row2_p = int(_clamp(pitch_pos, min(p_lo, p_hi), max(p_lo, p_hi))), p_hi
    else:
        row1_p, row2_p = int(_clamp(pitch_pos, min(p_lo, p_hi), max(p_lo, p_hi))), p_lo

    # Pick initial horizontal sweep direction (toward exit side unless already right at that bound)
    if preferred_yaw_dir >= 0:
        first_y, second_y = (hi, lo) if (hi - yaw_pos) > 120 else (lo, hi)
    else:
        first_y, second_y = (lo, hi) if (yaw_pos - lo) > 120 else (hi, lo)

    # Classic 之字形 (zig-zag):
    #   1) Row 1 -> first_y
    #   2) Row 1 -> second_y
    #   3) Row 2 (tilt at corner) -> first_y   (reverse yaw on the other pitch layer!)
    #   4) Row 2 -> second_y
    return [
        (first_y, row1_p),
        (second_y, row1_p),
        (second_y, row2_p),
        (first_y, row2_p),
    ]


def classify_ball_loss(
    *,
    u_norm: float,
    v_norm: float,
    world_vel_yaw_dps: float = 0.0,
    edge_margin_u: float = 0.22,
    edge_margin_v: float = 0.20,
) -> str:
    """Distinguish 'edge_exit' from 'interior_occlusion' (e.g. foot occlusion + kick).

    ``(u_norm, v_norm)`` are normalized upright coordinates in ``[0, 1]`` where
    ``u_norm=0`` is left edge, ``1`` is right edge, ``v_norm=0`` is top, ``1`` is bottom.
    If the ball vanished inside the central region of the image, it was likely occluded
    (and possibly kicked in the opposite direction!), so blindly chasing the old velocity
    pulls the camera away from the kick.
    """
    near_left = u_norm <= edge_margin_u
    near_right = u_norm >= (1.0 - edge_margin_u)
    near_vert = v_norm <= edge_margin_v or v_norm >= (1.0 - edge_margin_v)
    if near_left and world_vel_yaw_dps <= 15.0:
        return 'edge_exit'
    if near_right and world_vel_yaw_dps >= -15.0:
        return 'edge_exit'
    if near_vert:
        return 'edge_exit'
    return 'interior_occlusion'
