"""Exact local depth-to-color projection utilities for unaligned RGB-D cameras.

Replaces full-frame RealSense ``align_depth`` (which upsamples 640x480 depth to
1280x720 or 1920x1080 on CPU) by projecting only the tiny native depth patch
that can map into a requested color ROI using depth/color intrinsics and the
rigid ``color <- depth`` extrinsic transform (from TF2 or
``/camera/camera/extrinsics/depth_to_color``).

All geometric routines are pure NumPy with zero mandatory ROS imports so they
can be unit-tested cleanly without a running ROS graph.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Sequence, Tuple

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


def quaternion_to_matrix(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    """Convert a quaternion ``(x, y, z, w)`` into a 3x3 rotation matrix."""
    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    if not np.isfinite(q).all():
        raise ValueError('non-finite quaternion')
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        raise ValueError('zero-norm quaternion')
    x, y, z, w = q / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def parse_extrinsics_msg(msg) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Parse ``realsense2_camera_msgs/msg/Extrinsics`` (column-major rotation).

    ``librealsense2`` stores ``rs2_extrinsics::rotation[9]`` in column-major
    order and ``realsense2_camera`` copies it directly into ``msg.rotation``.
    Returns ``(R_target_from_source, t_target_from_source)`` or ``None``.
    """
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


def transform_from_tf_msg(tf_msg) -> Tuple[np.ndarray, np.ndarray]:
    """Extract ``(R, t)`` from a ``geometry_msgs/TransformStamped``."""
    t = tf_msg.transform.translation
    q = tf_msg.transform.rotation
    r_mat = quaternion_to_matrix(float(q.x), float(q.y), float(q.z), float(q.w))
    t_vec = np.array([float(t.x), float(t.y), float(t.z)], dtype=np.float64)
    return r_mat, t_vec


def try_import_extrinsics_msg():
    """Return ``realsense2_camera_msgs.msg.Extrinsics`` if installed, else ``None``."""
    try:
        from realsense2_camera_msgs.msg import Extrinsics
        return Extrinsics
    except ImportError:
        return None


def project_depth_pixel_to_color(
    u_d: float, v_d: float, z_d: float, cal: DepthColorCalibration
) -> Optional[Tuple[float, float, float]]:
    """Project one native depth pixel ``(u_d, v_d, z_d)`` to ``(u_c, v_c, z_c)``."""
    if not math.isfinite(z_d) or z_d <= 0.0:
        return None
    fx_d, fy_d = float(cal.k_depth[0, 0]), float(cal.k_depth[1, 1])
    cx_d, cy_d = float(cal.k_depth[0, 2]), float(cal.k_depth[1, 2])
    p_d = np.array([(u_d - cx_d) * z_d / fx_d, (v_d - cy_d) * z_d / fy_d, z_d], dtype=np.float64)
    p_c = cal.r_color_from_depth @ p_d + cal.t_color_from_depth
    z_c = float(p_c[2])
    if not math.isfinite(z_c) or z_c <= 1e-4:
        return None
    fx_c, fy_c = float(cal.k_color[0, 0]), float(cal.k_color[1, 1])
    cx_c, cy_c = float(cal.k_color[0, 2]), float(cal.k_color[1, 2])
    u_c = fx_c * float(p_c[0]) / z_c + cx_c
    v_c = fy_c * float(p_c[1]) / z_c + cy_c
    return float(u_c), float(v_c), z_c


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
    u_d = fx_d * float(p_d[0]) / z_d + cx_d
    v_d = fy_d * float(p_d[1]) / z_d + cy_d
    return float(u_d), float(v_d), z_d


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
    """Compute a tight ``(dx0, dy0, dx1, dy1)`` depth window covering a color ROI.

    Back-projects the four color ROI corners at both ``z_min`` and ``z_max``
    into the depth optical frame so every valid depth pixel whose forward
    projection lands in ``[u0, u1] x [v0, v1]`` is guaranteed to be inside the
    returned slice.
    """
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


def sample_depth_values_in_color_roi(
    depth_m: np.ndarray,
    u0: float,
    v0: float,
    u1: float,
    v1: float,
    cal: DepthColorCalibration,
    *,
    z_min: float = 0.10,
    z_max: float = 10.0,
    pad_px: int = 2,
) -> np.ndarray:
    """Return all color-frame depths (m) whose native depth pixels project into ``[u0, u1] x [v0, v1]``."""
    if depth_m.ndim != 2 or not cal.valid():
        return np.empty(0, dtype=np.float64)
    dh, dw = depth_m.shape
    if dw != cal.depth_width or dh != cal.depth_height:
        return np.empty(0, dtype=np.float64)

    u_lo, u_hi = min(float(u0), float(u1)), max(float(u0), float(u1))
    v_lo, v_hi = min(float(v0), float(v1)), max(float(v0), float(v1))

    if cal.is_aligned:
        x0 = max(0, int(math.floor(u_lo)))
        x1 = min(dw, int(math.ceil(u_hi)) + 1)
        y0 = max(0, int(math.floor(v_lo)))
        y1 = min(dh, int(math.ceil(v_hi)) + 1)
        if x1 <= x0 or y1 <= y0:
            return np.empty(0, dtype=np.float64)
        patch = np.asarray(depth_m[y0:y1, x0:x1], dtype=np.float64)
        mask = np.isfinite(patch) & (patch > z_min) & (patch < z_max)
        return patch[mask]

    dx0, dy0, dx1, dy1 = depth_search_window_for_color_roi(
        u_lo, v_lo, u_hi, v_hi, cal, z_min=max(0.05, z_min), z_max=z_max, pad_px=pad_px
    )
    if dx1 <= dx0 or dy1 <= dy0:
        return np.empty(0, dtype=np.float64)

    patch = np.asarray(depth_m[dy0:dy1, dx0:dx1], dtype=np.float64)
    valid = np.isfinite(patch) & (patch > z_min) & (patch < z_max)
    if not np.any(valid):
        return np.empty(0, dtype=np.float64)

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
        return np.empty(0, dtype=np.float64)
    x_c = x_c[in_front]
    y_c = y_c[in_front]
    z_c = z_c[in_front]

    fx_c, fy_c = float(cal.k_color[0, 0]), float(cal.k_color[1, 1])
    cx_c, cy_c = float(cal.k_color[0, 2]), float(cal.k_color[1, 2])
    u_c = fx_c * (x_c / z_c) + cx_c
    v_c = fy_c * (y_c / z_c) + cy_c

    inside = (u_c >= u_lo) & (u_c <= u_hi) & (v_c >= v_lo) & (v_c <= v_hi) & (z_c < z_max)
    return z_c[inside]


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
    samples = sample_depth_values_in_color_roi(
        depth_m, u0, v0, u1, v1, cal, z_min=z_min, z_max=z_max
    )
    if samples.size < int(min_samples):
        return None
    if percentile == 50.0:
        return float(np.median(samples))
    return float(np.percentile(samples, float(percentile)))


def point_from_color_box_native_depth(
    u: float,
    v: float,
    bw: float,
    bh: float,
    depth_m: np.ndarray,
    cal: DepthColorCalibration,
    *,
    radius_frac: float = 0.20,
    min_samples: int = 5,
    z_min: float = 0.10,
    z_max: float = 10.0,
    percentile: float = 50.0,
) -> Optional[Tuple[float, float, float, float, float]]:
    """Compute ``(u, v, x, y, z)`` in color optical frame from a color box and native depth."""
    if not cal.valid():
        return None
    if not (0.0 <= u < cal.color_width and 0.0 <= v < cal.color_height):
        return None
    if not np.isfinite([u, v, bw, bh]).all() or bw <= 0.0 or bh <= 0.0:
        return None

    # Ensure the color sampling radius covers at least ~1.5 native depth pixels
    # when color is higher resolution than depth (e.g., 1280x720 vs 640x480).
    scale_x = float(cal.k_color[0, 0]) / float(cal.k_depth[0, 0])
    scale_y = float(cal.k_color[1, 1]) / float(cal.k_depth[1, 1])
    min_rx = 1.0 if cal.is_aligned else max(1.0, 1.5 * scale_x)
    min_ry = 1.0 if cal.is_aligned else max(1.0, 1.5 * scale_y)
    base_r = max(1.0, float(int(min(bw, bh) * radius_frac)))
    rx = max(base_r, min_rx)
    ry = max(base_r, min_ry)

    z = sample_depth_in_color_roi(
        depth_m,
        u - rx,
        v - ry,
        u + rx,
        v + ry,
        cal,
        z_min=z_min,
        z_max=z_max,
        min_samples=min_samples,
        percentile=percentile,
    )
    if z is None or not math.isfinite(z) or z <= 0.0:
        return None

    from .football_detector import box_truncation_info
    _, u_ray, v_ray = box_truncation_info(u, v, bw, bh, cal.color_width, cal.color_height)
    fx_c, fy_c = float(cal.k_color[0, 0]), float(cal.k_color[1, 1])
    cx_c, cy_c = float(cal.k_color[0, 2]), float(cal.k_color[1, 2])
    return (
        float(u),
        float(v),
        (u_ray - cx_c) * z / fx_c,
        (v_ray - cy_c) * z / fy_c,
        float(z),
    )


def map_color_box_to_depth_box(
    u: float,
    v: float,
    bw: float,
    bh: float,
    cal: DepthColorCalibration,
    *,
    depth_m: Optional[np.ndarray] = None,
    z_min: float = 0.30,
    z_max: float = 6.0,
    margin_depth_px: float = 0.0,
) -> Optional[Tuple[float, float, float, float]]:
    """Project a color bounding box ``(u, v, bw, bh)`` into depth pixel coordinates."""
    if not cal.valid() or not np.isfinite([u, v, bw, bh]).all() or bw <= 0.0 or bh <= 0.0:
        return None
    if cal.is_aligned:
        return (
            float(u),
            float(v),
            float(bw) + 2.0 * margin_depth_px,
            float(bh) + 2.0 * margin_depth_px,
        )

    u0, u1 = u - 0.5 * bw, u + 0.5 * bw
    v0, v1 = v - 0.5 * bh, v + 0.5 * bh
    z_lo, z_hi = float(z_min), float(z_max)
    if depth_m is not None:
        z_est = sample_depth_in_color_roi(
            depth_m, u0, v0, u1, v1, cal, z_min=z_min, z_max=z_max, min_samples=3
        )
        if z_est is not None:
            z_lo = max(z_min, z_est * 0.85)
            z_hi = min(z_max, z_est * 1.15)

    dx0, dy0, dx1, dy1 = depth_search_window_for_color_roi(
        u0, v0, u1, v1, cal, z_min=z_lo, z_max=z_hi, pad_px=int(math.ceil(margin_depth_px))
    )
    if dx1 <= dx0 or dy1 <= dy0:
        return None
    return (
        0.5 * (dx0 + dx1),
        0.5 * (dy0 + dy1),
        float(dx1 - dx0),
        float(dy1 - dy0),
    )


def mask_color_boxes_in_native_depth(
    depth_arr: np.ndarray,
    color_boxes_uvwh: Sequence[Tuple[float, float, float, float]],
    cal: DepthColorCalibration,
    *,
    margin_depth_px: int = 18,
    z_min: float = 0.20,
    z_max: float = 6.0,
    depth_scale: float = 1e-3,
) -> np.ndarray:
    """Zero out native depth pixels projecting into any expanded color box.

    ``depth_arr`` is modified on a copy (returned) and may be uint16/float32 mm
    (``depth_scale=1e-3``) or float32 metres (``depth_scale=1.0``).
    """
    if not color_boxes_uvwh or depth_arr.ndim != 2 or not cal.valid():
        return depth_arr
    dh, dw = depth_arr.shape
    if dw != cal.depth_width or dh != cal.depth_height:
        return depth_arr

    out = depth_arr.copy()
    if cal.is_aligned:
        for u, v, bw, bh in color_boxes_uvwh:
            x0 = max(0, int(math.floor(u - 0.5 * bw)) - margin_depth_px)
            x1 = min(dw, int(math.ceil(u + 0.5 * bw)) + margin_depth_px)
            y0 = max(0, int(math.floor(v - 0.5 * bh)) - margin_depth_px)
            y1 = min(dh, int(math.ceil(v + 0.5 * bh)) + margin_depth_px)
            out[y0:y1, x0:x1] = 0
        return out

    fx_d, fy_d = float(cal.k_depth[0, 0]), float(cal.k_depth[1, 1])
    cx_d, cy_d = float(cal.k_depth[0, 2]), float(cal.k_depth[1, 2])
    fx_c, fy_c = float(cal.k_color[0, 0]), float(cal.k_color[1, 1])
    cx_c, cy_c = float(cal.k_color[0, 2]), float(cal.k_color[1, 2])
    margin_cx = float(margin_depth_px) * (fx_c / fx_d)
    margin_cy = float(margin_depth_px) * (fy_c / fy_d)
    r = cal.r_color_from_depth
    t = cal.t_color_from_depth

    for u, v, bw, bh in color_boxes_uvwh:
        if not np.isfinite([u, v, bw, bh]).all() or bw <= 0.0 or bh <= 0.0:
            continue
        u0 = u - 0.5 * bw - margin_cx
        u1 = u + 0.5 * bw + margin_cx
        v0 = v - 0.5 * bh - margin_cy
        v1 = v + 0.5 * bh + margin_cy
        dx0, dy0, dx1, dy1 = depth_search_window_for_color_roi(
            u0, v0, u1, v1, cal, z_min=z_min, z_max=z_max, pad_px=2
        )
        if dx1 <= dx0 or dy1 <= dy0:
            continue
        patch = np.asarray(out[dy0:dy1, dx0:dx1], dtype=np.float64) * float(depth_scale)
        valid = np.isfinite(patch) & (patch >= z_min) & (patch <= z_max)
        if not np.any(valid):
            continue
        rows, cols = np.nonzero(valid)
        z_d = patch[rows, cols]
        u_d = cols.astype(np.float64) + float(dx0)
        v_d = rows.astype(np.float64) + float(dy0)
        x_d = (u_d - cx_d) * z_d / fx_d
        y_d = (v_d - cy_d) * z_d / fy_d
        x_c = r[0, 0] * x_d + r[0, 1] * y_d + r[0, 2] * z_d + t[0]
        y_c = r[1, 0] * x_d + r[1, 1] * y_d + r[1, 2] * z_d + t[1]
        z_c = r[2, 0] * x_d + r[2, 1] * y_d + r[2, 2] * z_d + t[2]
        in_front = z_c > 1e-4
        if not np.any(in_front):
            continue
        rows_f, cols_f = rows[in_front], cols[in_front]
        u_c = fx_c * (x_c[in_front] / z_c[in_front]) + cx_c
        v_c = fy_c * (y_c[in_front] / z_c[in_front]) + cy_c
        inside = (u_c >= u0) & (u_c <= u1) & (v_c >= v0) & (v_c <= v1)
        out[dy0 + rows_f[inside], dx0 + cols_f[inside]] = 0
    return out


@dataclass(frozen=True)
class MonocularDepthConfig:
    """Configuration for known-diameter apparent-size depth estimation and stereo fusion."""

    enabled: bool = True
    ball_diameter_m: float = 0.19          # FIFA size-3 ball diameter [m]
    box_scale: float = 1.0                 # Empirical YOLO bbox tightness factor (d_eff = d_px * box_scale)
    min_box_px: float = 6.0                # Minimum effective box diameter [px] (~14 m at 720p is ~12.5 px)
    z_min_m: float = 0.15                  # Minimum valid depth [m]
    z_max_m: float = 16.0                  # Maximum valid monocular depth [m]
    stereo_fuse_min_m: float = 3.5         # Below this range stereo dominates; above it fuse with size
    stereo_max_m: float = 6.0              # Beyond this range passive D435 stereo is ignored in favor of size
    stereo_sigma_base_m: float = 0.03      # Stereo base sigma [m]
    stereo_sigma_quad: float = 0.015       # Stereo quadratic range coefficient [1/m]
    px_sigma: float = 1.5                  # Bounding-box width/height noise [px]
    rel_sigma: float = 0.08                # Irreducible relative uncertainty (tightness / motion blur)
    consistency_min_ratio: float = 0.50    # Reject stereo if z_stereo_center / z_size < min_ratio
    consistency_max_ratio: float = 1.80    # Reject stereo if z_stereo_center / z_size > max_ratio
    margin_px: float = 4.0                 # Border margin [px] for truncation detection
    aspect_tol: float = 0.28               # Max perspective-corrected aspect distortion before rejecting size
    auto_calibrate_scale: bool = True      # Online calibration of box_scale in near-field stereo band


@dataclass(frozen=True)
class DepthFusionResult:
    """Fused depth estimate with provenance and uncertainty."""

    z_m: float                             # Output depth [m] (surface if is_center=False, center if True)
    z_center_m: float                      # Ball center depth [m]
    sigma_m: float                         # Estimated 1-sigma radial uncertainty [m]
    source: str                            # 'stereo' | 'fused' | 'mono_size'
    is_center: bool                        # True if z_m already represents ball center (do not add +radius)
    z_stereo_surface_m: Optional[float] = None
    z_size_center_m: Optional[float] = None


class OnlineBoxScaleCalibrator:
    """Sliding-median online calibrator for YOLO bounding-box tightness ``alpha_cal``.

    In the high-accuracy stereo band (default 1.0–3.5 m), compares the unclipped
    perspective-corrected apparent box diameter against the diameter predicted
    by stereo depth + known ball diameter. Absorbs systematic YOLO box padding
    bias automatically while clamping to a safe physical range.
    """

    def __init__(
        self,
        initial_scale: float = 1.0,
        *,
        window: int = 25,
        min_samples: int = 5,
        z_min_m: float = 1.0,
        z_max_m: float = 3.5,
        min_scale: float = 0.75,
        max_scale: float = 1.35,
    ) -> None:
        self._initial = float(initial_scale)
        self._window = max(3, int(window))
        self._min_samples = max(1, int(min_samples))
        self._z_min = float(z_min_m)
        self._z_max = float(z_max_m)
        self._min_scale = float(min_scale)
        self._max_scale = float(max_scale)
        self._samples: list[float] = []

    @property
    def scale(self) -> float:
        if len(self._samples) < self._min_samples:
            return self._initial
        med = float(np.median(self._samples))
        return max(self._min_scale, min(self._max_scale, med))

    @property
    def sample_count(self) -> int:
        return len(self._samples)

    def observe(
        self,
        z_stereo_center_m: float,
        unscaled_size_center_m: float,
        *,
        is_partial: bool = False,
    ) -> float:
        """Update with one unclipped near-field stereo/size pair and return current scale."""
        if (
            is_partial
            or not (math.isfinite(z_stereo_center_m) and math.isfinite(unscaled_size_center_m))
            or not (self._z_min <= z_stereo_center_m <= self._z_max)
            or unscaled_size_center_m <= 1e-4
        ):
            return self.scale
        # z_size_unscaled = D / s_n; true z_center = D / (s_n * alpha) -> alpha = z_size_unscaled / z_center
        ratio = float(unscaled_size_center_m) / float(z_stereo_center_m)
        if self._min_scale <= ratio <= self._max_scale:
            self._samples.append(ratio)
            if len(self._samples) > self._window:
                self._samples.pop(0)
        return self.scale


def estimate_depth_from_box_size(
    u: float,
    v: float,
    bw: float,
    bh: float,
    k_color: np.ndarray,
    width: int,
    height: int,
    cfg: Optional[MonocularDepthConfig] = None,
    *,
    box_scale_override: Optional[float] = None,
) -> Optional[Tuple[float, float, bool]]:
    """Estimate ball-center depth ``(z_center_m, sigma_m, is_partial)`` from apparent pixel size.

    Uses exact pinhole sphere-projection tangent geometry for an axis-aligned
    bounding box at normalized center ``(a, b) = ((u - cx)/fx, (v - cy)/fy)``:
        ``bw / fx ~= (D / Z) * sqrt(1 + a^2)``
        ``bh / fy ~= (D / Z) * sqrt(1 + b^2)``
    Correcting each axis by ``sqrt(1 + a^2)`` and ``sqrt(1 + b^2)`` eliminates
    the 15–30 % off-axis perspective stretch near wide-FOV image borders and
    preserves true circular aspect ratio before occlusion checking.
    """
    c = cfg or MonocularDepthConfig()
    if not c.enabled or width <= 0 or height <= 0:
        return None
    if not np.isfinite([u, v, bw, bh]).all() or bw <= 0.0 or bh <= 0.0:
        return None
    k = np.asarray(k_color, dtype=np.float64).reshape(3, 3)
    if not np.isfinite(k).all() or k[0, 0] <= 1.0 or k[1, 1] <= 1.0:
        return None
    scale = float(c.box_scale if box_scale_override is None else box_scale_override)
    if not (math.isfinite(scale) and scale > 0.0 and c.ball_diameter_m > 0.0):
        return None

    fx, fy = float(k[0, 0]), float(k[1, 1])
    cx, cy = float(k[0, 2]), float(k[1, 2])
    a = (float(u) - cx) / fx
    b = (float(v) - cy) / fy
    corr_x = math.sqrt(1.0 + a * a)
    corr_y = math.sqrt(1.0 + b * b)

    left, right = float(u) - 0.5 * float(bw), float(u) + 0.5 * float(bw)
    top, bottom = float(v) - 0.5 * float(bh), float(v) + 0.5 * float(bh)
    touch_left = left <= c.margin_px
    touch_right = right >= float(width) - c.margin_px
    touch_top = top <= c.margin_px
    touch_bottom = bottom >= float(height) - c.margin_px
    n_edges = int(touch_left) + int(touch_right) + int(touch_top) + int(touch_bottom)
    if n_edges >= 2:
        return None

    # Perspective-corrected angular diameters (D / Z) along x and y.
    wn = (float(bw) * scale) / (fx * corr_x)
    hn = (float(bh) * scale) / (fy * corr_y)

    if n_edges == 1:
        # Clean single-edge border clip: recover diameter from the unclipped orthogonal span.
        if (touch_top or touch_bottom) and bw >= bh * 0.9:
            s_n = wn
            d_eff_px = float(bw) * scale / corr_x
        elif (touch_left or touch_right) and bh >= bw * 0.9:
            s_n = hn
            d_eff_px = float(bh) * scale / corr_y
        else:
            return None
        is_partial = True
    else:
        ratio = min(wn, hn) / max(wn, hn)
        if ratio < (1.0 - c.aspect_tol):
            # Severely non-circular interior box (likely partial occlusion).
            return None
        s_n = math.sqrt(wn * hn)
        d_eff_px = math.sqrt((float(bw) / corr_x) * (float(bh) / corr_y)) * scale
        is_partial = False

    if not math.isfinite(s_n) or s_n <= 1e-6 or d_eff_px < c.min_box_px:
        return None

    # First-order sphere-radius correction: s_n = 2*rho*sqrt(1 - rho^2/(1+a^2)) / (1 - rho^2) ~= 2*rho = D/Z
    z_center = float(c.ball_diameter_m) / s_n
    if not (c.z_min_m <= z_center <= c.z_max_m):
        return None

    sigma_rel = math.hypot(float(c.px_sigma) / d_eff_px, float(c.rel_sigma))
    sigma_m = max(0.08, z_center * sigma_rel)
    if is_partial:
        sigma_m *= 1.5
    return float(z_center), float(sigma_m), bool(is_partial)


def fuse_stereo_and_size_depth(
    z_stereo_surface_m: Optional[float],
    size_estimate: Optional[Tuple[float, float, bool]],
    cfg: Optional[MonocularDepthConfig] = None,
    *,
    ball_radius_m: Optional[float] = None,
    calibrator: Optional[OnlineBoxScaleCalibrator] = None,
    unscaled_size_center_m: Optional[float] = None,
) -> Optional[DepthFusionResult]:
    """Combine stereo front-surface depth with monocular apparent-size center depth.

    Behavior by range:
      * ``< stereo_fuse_min_m`` (default 3.5 m): stereo dominates; monocular size
        acts as a background-bleed consistency gate and feeds online ``box_scale``
        calibration when unclipped.
      * ``[stereo_fuse_min_m, stereo_max_m]`` (3.5–6.0 m): inverse-variance fusion
        of stereo center depth and monocular size center depth.
      * ``> stereo_max_m`` or stereo dropout/outlier: seamless fallback to
        monocular apparent-size depth (up to ``z_max_m``, default 16 m).
    """
    c = cfg or MonocularDepthConfig()
    radius = float(0.5 * c.ball_diameter_m if ball_radius_m is None else ball_radius_m)

    z_size = sigma_size = None
    is_partial = False
    if size_estimate is not None:
        z_size, sigma_size, is_partial = size_estimate

    stereo_ok = (
        z_stereo_surface_m is not None
        and math.isfinite(z_stereo_surface_m)
        and c.z_min_m <= float(z_stereo_surface_m) <= c.stereo_max_m
    )
    z_stereo_center = (float(z_stereo_surface_m) + radius) if stereo_ok else None

    if stereo_ok and z_size is not None:
        ratio = z_stereo_center / max(z_size, 1e-4)
        if not (c.consistency_min_ratio <= ratio <= c.consistency_max_ratio):
            stereo_ok = False

    if stereo_ok:
        z_surf = float(z_stereo_surface_m)
        z_ctr = float(z_stereo_center)
        sigma_stereo = float(c.stereo_sigma_base_m) + float(c.stereo_sigma_quad) * (z_ctr * z_ctr)

        if calibrator is not None and unscaled_size_center_m is not None:
            calibrator.observe(z_ctr, unscaled_size_center_m, is_partial=is_partial)

        if z_size is not None and sigma_size is not None and z_ctr >= c.stereo_fuse_min_m:
            inv_v_s = 1.0 / max(sigma_stereo * sigma_stereo, 1e-6)
            inv_v_m = 1.0 / max(sigma_size * sigma_size, 1e-6)
            z_fused = (z_ctr * inv_v_s + z_size * inv_v_m) / (inv_v_s + inv_v_m)
            sigma_fused = math.sqrt(1.0 / (inv_v_s + inv_v_m))
            return DepthFusionResult(
                z_m=float(z_fused),
                z_center_m=float(z_fused),
                sigma_m=float(sigma_fused),
                source='fused',
                is_center=True,
                z_stereo_surface_m=z_surf,
                z_size_center_m=float(z_size),
            )

        return DepthFusionResult(
            z_m=z_surf,
            z_center_m=z_ctr,
            sigma_m=float(sigma_stereo),
            source='stereo',
            is_center=False,
            z_stereo_surface_m=z_surf,
            z_size_center_m=float(z_size) if z_size is not None else None,
        )

    if z_size is not None and sigma_size is not None:
        return DepthFusionResult(
            z_m=float(z_size),
            z_center_m=float(z_size),
            sigma_m=float(sigma_size),
            source='mono_size',
            is_center=True,
            z_stereo_surface_m=float(z_stereo_surface_m) if (
                z_stereo_surface_m is not None and math.isfinite(z_stereo_surface_m)
            ) else None,
            z_size_center_m=float(z_size),
        )

    return None


def point_from_color_box_fused(
    u: float,
    v: float,
    bw: float,
    bh: float,
    depth_m: np.ndarray,
    k_color: np.ndarray,
    width: int,
    height: int,
    *,
    depth_cal: Optional[DepthColorCalibration] = None,
    mono_cfg: Optional[MonocularDepthConfig] = None,
    calibrator: Optional[OnlineBoxScaleCalibrator] = None,
    ball_radius_m: Optional[float] = None,
) -> Optional[Tuple[Tuple[float, float, float, float, float], DepthFusionResult]]:
    """Compute ``((u, v, x, y, z), DepthFusionResult)`` combining stereo depth and box size."""
    k = np.asarray(k_color, dtype=np.float64).reshape(3, 3)
    if not np.isfinite(k).all() or k[0, 0] <= 0.0 or k[1, 1] <= 0.0:
        return None
    if not (0.0 <= u < width and 0.0 <= v < height):
        return None

    # 1. Sample stereo depth (native projection or aligned patch).
    z_stereo_surface: Optional[float] = None
    if depth_m is not None and depth_m.ndim == 2 and depth_m.size > 0:
        if depth_cal is not None and not depth_cal.is_aligned:
            pt = point_from_color_box_native_depth(u, v, bw, bh, depth_m, depth_cal)
            if pt is not None:
                z_stereo_surface = float(pt[4])
        elif depth_m.shape == (height, width):
            radius = max(1, int(min(bw, bh) * 0.20))
            x0, x1 = max(0, int(u) - radius), min(width, int(u) + radius + 1)
            y0, y1 = max(0, int(v) - radius), min(height, int(v) + radius + 1)
            samples = depth_m[y0:y1, x0:x1]
            samples = samples[np.isfinite(samples) & (samples > 0.1) & (samples < 10.0)]
            if len(samples) >= 5:
                z_stereo_surface = float(np.median(samples))

    # 2. Estimate monocular size depth (and unscaled value for online scale calibration).
    size_est = None
    unscaled_z = None
    if mono_cfg is not None and mono_cfg.enabled:
        active_scale = calibrator.scale if (calibrator is not None and mono_cfg.auto_calibrate_scale) else mono_cfg.box_scale
        size_est = estimate_depth_from_box_size(
            u, v, bw, bh, k, width, height, mono_cfg, box_scale_override=active_scale
        )
        if calibrator is not None and mono_cfg.auto_calibrate_scale:
            raw_est = estimate_depth_from_box_size(
                u, v, bw, bh, k, width, height, mono_cfg, box_scale_override=1.0
            )
            if raw_est is not None:
                unscaled_z = raw_est[0]

    # 3. Fuse stereo + size (or fallback cleanly when mono_cfg is disabled).
    if mono_cfg is not None and mono_cfg.enabled:
        fused = fuse_stereo_and_size_depth(
            z_stereo_surface,
            size_est,
            mono_cfg,
            ball_radius_m=ball_radius_m,
            calibrator=calibrator if mono_cfg.auto_calibrate_scale else None,
            unscaled_size_center_m=unscaled_z,
        )
        if fused is None:
            return None
        z_out = fused.z_m
    else:
        if z_stereo_surface is None:
            return None
        z_out = z_stereo_surface
        r_m = float(0.0 if ball_radius_m is None else ball_radius_m)
        fused = DepthFusionResult(
            z_m=z_out,
            z_center_m=z_out + r_m,
            sigma_m=0.03 + 0.015 * (z_out * z_out),
            source='stereo',
            is_center=False,
            z_stereo_surface_m=z_out,
        )

    from .football_detector import box_truncation_info
    _, u_ray, v_ray = box_truncation_info(u, v, bw, bh, width, height)
    x = (u_ray - float(k[0, 2])) * z_out / float(k[0, 0])
    y = (v_ray - float(k[1, 2])) * z_out / float(k[1, 1])
    return (float(u), float(v), float(x), float(y), float(z_out)), fused
