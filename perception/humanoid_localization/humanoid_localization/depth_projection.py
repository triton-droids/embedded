"""Exact local depth-to-color projection utilities for ``humanoid_localization``.

Standalone pure-NumPy mirror of ``humanoid_ball_chase.depth_projection`` so
``humanoid_localization`` stays decoupled without adding cross-package build
dependencies.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class DepthColorCalibration:
    """Intrinsics for color/depth streams and rigid ``p_color = R @ p_depth + t``."""

    k_color: np.ndarray
    color_width: int
    color_height: int
    k_depth: np.ndarray
    depth_width: int
    depth_height: int
    r_color_from_depth: np.ndarray
    t_color_from_depth: np.ndarray

    @classmethod
    def aligned(cls, k_color: np.ndarray, width: int, height: int) -> 'DepthColorCalibration':
        k = np.asarray(k_color, dtype=np.float64).reshape(3, 3)
        return cls(
            k_color=k,
            color_width=int(width),
            color_height=int(height),
            k_depth=k.copy(),
            depth_width=int(width),
            depth_height=int(height),
            r_color_from_depth=np.eye(3, dtype=np.float64),
            t_color_from_depth=np.zeros(3, dtype=np.float64),
        )

    @property
    def is_aligned(self) -> bool:
        return (
            self.color_width == self.depth_width
            and self.color_height == self.depth_height
            and np.allclose(self.k_color, self.k_depth, rtol=0.0, atol=1e-6)
            and np.allclose(self.r_color_from_depth, np.eye(3), rtol=0.0, atol=1e-6)
            and np.allclose(self.t_color_from_depth, 0.0, rtol=0.0, atol=1e-6)
        )

    def valid(self) -> bool:
        if min(self.color_width, self.color_height, self.depth_width, self.depth_height) <= 0:
            return False
        for arr, shape in (
            (self.k_color, (3, 3)),
            (self.k_depth, (3, 3)),
            (self.r_color_from_depth, (3, 3)),
            (self.t_color_from_depth, (3,)),
        ):
            if arr.shape != shape or not np.isfinite(arr).all():
                return False
        return (
            float(self.k_color[0, 0]) > 0.0
            and float(self.k_color[1, 1]) > 0.0
            and float(self.k_depth[0, 0]) > 0.0
            and float(self.k_depth[1, 1]) > 0.0
        )


def parse_extrinsics_msg(msg) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Parse ``realsense2_camera_msgs/msg/Extrinsics`` (column-major rotation)."""
    try:
        rot = np.asarray(msg.rotation, dtype=np.float64)
        trans = np.asarray(msg.translation, dtype=np.float64)
    except (AttributeError, TypeError, ValueError):
        return None
    if rot.size != 9 or trans.size != 3 or not (np.isfinite(rot).all() and np.isfinite(trans).all()):
        return None
    r_mat = rot.reshape((3, 3), order='F')
    if not np.allclose(r_mat @ r_mat.T, np.eye(3), rtol=0.0, atol=1e-2):
        return None
    if abs(float(np.linalg.det(r_mat)) - 1.0) > 1e-2:
        return None
    return r_mat, trans.reshape(3)


def try_import_extrinsics_msg():
    try:
        from realsense2_camera_msgs.msg import Extrinsics
        return Extrinsics
    except ImportError:
        return None


def project_color_pixel_to_depth(
    u_c: float, v_c: float, z_c: float, cal: DepthColorCalibration
) -> Optional[Tuple[float, float, float]]:
    """Project one color pixel at known depth ``z_c`` into native depth pixels."""
    if not math.isfinite(z_c) or z_c <= 0.0:
        return None
    fx_c, fy_c = float(cal.k_color[0, 0]), float(cal.k_color[1, 1])
    cx_c, cy_c = float(cal.k_color[0, 2]), float(cal.k_color[1, 2])
    p_c = np.array([(u_c - cx_c) * z_c / fx_c, (v_c - cy_c) * z_c / fy_c, z_c], dtype=np.float64)
    r_dc = cal.r_color_from_depth.T
    p_d = r_dc @ (p_c - cal.t_color_from_depth)
    z_d = float(p_d[2])
    if not math.isfinite(z_d) or z_d <= 1e-4:
        return None
    fx_d, fy_d = float(cal.k_depth[0, 0]), float(cal.k_depth[1, 1])
    cx_d, cy_d = float(cal.k_depth[0, 2]), float(cal.k_depth[1, 2])
    return fx_d * float(p_d[0]) / z_d + cx_d, fy_d * float(p_d[1]) / z_d + cy_d, z_d


def depth_search_window_for_color_roi(
    u0: float,
    v0: float,
    u1: float,
    v1: float,
    cal: DepthColorCalibration,
    *,
    z_min: float = 0.15,
    z_max: float = 10.0,
    pad_px: int = 2,
) -> Tuple[int, int, int, int]:
    """Compute a tight ``(dx0, dy0, dx1, dy1)`` native depth slice covering a color ROI."""
    u_lo = max(0.0, min(float(u0), float(u1)))
    u_hi = min(float(cal.color_width - 1), max(float(u0), float(u1)))
    v_lo = max(0.0, min(float(v0), float(v1)))
    v_hi = min(float(cal.color_height - 1), max(float(v0), float(v1)))
    fx_c, fy_c = float(cal.k_color[0, 0]), float(cal.k_color[1, 1])
    cx_c, cy_c = float(cal.k_color[0, 2]), float(cal.k_color[1, 2])
    fx_d, fy_d = float(cal.k_depth[0, 0]), float(cal.k_depth[1, 1])
    cx_d, cy_d = float(cal.k_depth[0, 2]), float(cal.k_depth[1, 2])
    r_dc = cal.r_color_from_depth.T
    t_cd = cal.t_color_from_depth

    us: list[float] = []
    vs: list[float] = []
    for uc in (u_lo, u_hi):
        rx = (uc - cx_c) / fx_c
        for vc in (v_lo, v_hi):
            ry = (vc - cy_c) / fy_c
            for z in (z_min, z_max):
                p_c = np.array([rx * z, ry * z, z], dtype=np.float64)
                p_d = r_dc @ (p_c - t_cd)
                if p_d[2] > 1e-3:
                    us.append(fx_d * float(p_d[0]) / float(p_d[2]) + cx_d)
                    vs.append(fy_d * float(p_d[1]) / float(p_d[2]) + cy_d)

    if not us:
        return 0, 0, cal.depth_width, cal.depth_height
    dx0 = max(0, int(math.floor(min(us))) - int(pad_px))
    dx1 = min(cal.depth_width, int(math.ceil(max(us))) + int(pad_px) + 1)
    dy0 = max(0, int(math.floor(min(vs))) - int(pad_px))
    dy1 = min(cal.depth_height, int(math.ceil(max(vs))) + int(pad_px) + 1)
    return dx0, dy0, dx1, dy1


def sample_depth_in_color_roi(
    depth_m: np.ndarray,
    u0: float,
    v0: float,
    u1: float,
    v1: float,
    cal: DepthColorCalibration,
    *,
    z_min: float = 0.10,
    z_max: float = 10.0,
    min_samples: int = 1,
    percentile: float = 50.0,
) -> Optional[float]:
    """Return robust percentile depth (m) in color frame inside ``[u0, u1] x [v0, v1]``."""
    if depth_m.ndim != 2 or not cal.valid():
        return None
    dh, dw = depth_m.shape
    if dw != cal.depth_width or dh != cal.depth_height:
        return None
    u_lo, u_hi = min(float(u0), float(u1)), max(float(u0), float(u1))
    v_lo, v_hi = min(float(v0), float(v1)), max(float(v0), float(v1))

    if cal.is_aligned:
        x0 = max(0, int(math.floor(u_lo)))
        x1 = min(dw, int(math.ceil(u_hi)) + 1)
        y0 = max(0, int(math.floor(v_lo)))
        y1 = min(dh, int(math.ceil(v_hi)) + 1)
        if x1 <= x0 or y1 <= y0:
            return None
        patch = np.asarray(depth_m[y0:y1, x0:x1], dtype=np.float64)
        samples = patch[np.isfinite(patch) & (patch > z_min) & (patch < z_max)]
    else:
        dx0, dy0, dx1, dy1 = depth_search_window_for_color_roi(
            u_lo, v_lo, u_hi, v_hi, cal, z_min=max(0.05, z_min), z_max=z_max, pad_px=2
        )
        if dx1 <= dx0 or dy1 <= dy0:
            return None
        patch = np.asarray(depth_m[dy0:dy1, dx0:dx1], dtype=np.float64)
        valid = np.isfinite(patch) & (patch > z_min) & (patch < z_max)
        if not np.any(valid):
            return None
        rows, cols = np.nonzero(valid)
        z_d = patch[rows, cols]
        u_d = cols.astype(np.float64) + float(dx0)
        v_d = rows.astype(np.float64) + float(dy0)
        fx_d, fy_d = float(cal.k_depth[0, 0]), float(cal.k_depth[1, 1])
        cx_d, cy_d = float(cal.k_depth[0, 2]), float(cal.k_depth[1, 2])
        x_d = (u_d - cx_d) * z_d / fx_d
        y_d = (v_d - cy_d) * z_d / fy_d
        r = cal.r_color_from_depth
        t = cal.t_color_from_depth
        x_c = r[0, 0] * x_d + r[0, 1] * y_d + r[0, 2] * z_d + t[0]
        y_c = r[1, 0] * x_d + r[1, 1] * y_d + r[1, 2] * z_d + t[1]
        z_c = r[2, 0] * x_d + r[2, 1] * y_d + r[2, 2] * z_d + t[2]
        in_front = z_c > max(1e-4, z_min)
        if not np.any(in_front):
            return None
        x_c, y_c, z_c = x_c[in_front], y_c[in_front], z_c[in_front]
        fx_c, fy_c = float(cal.k_color[0, 0]), float(cal.k_color[1, 1])
        cx_c, cy_c = float(cal.k_color[0, 2]), float(cal.k_color[1, 2])
        u_c = fx_c * (x_c / z_c) + cx_c
        v_c = fy_c * (y_c / z_c) + cy_c
        inside = (u_c >= u_lo) & (u_c <= u_hi) & (v_c >= v_lo) & (v_c <= v_hi) & (z_c < z_max)
        samples = z_c[inside]

    if samples.size < int(min_samples):
        return None
    if percentile == 50.0:
        return float(np.median(samples))
    return float(np.percentile(samples, float(percentile)))
