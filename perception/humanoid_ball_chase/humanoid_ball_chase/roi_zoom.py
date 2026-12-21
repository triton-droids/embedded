"""3D-prior / horizon far-field ROI zoom, coordinate mapping, and NMS merging.

Reuses and generalizes the 3D-prior ROI zoom logic introduced in commit
``e7589c8a`` (``ball_detection_node.cpp`` + ``head_bridge.py``):

1. Priority order for selecting the ROI center on the high-resolution image:
   - 3D Kalman / world-model projected pixel prior (``prior_uv``)
   - Last detected ball center (``last_uv``)
   - Far-field horizon region (from camera pose or ``horizon_v_ratio``)
2. Coordinate conversions between 640x640 letterboxed network pixels,
   ROI crop pixels, and full original image pixels.
3. Class-aware greedy IoU NMS merging of global-pass and ROI-pass detections in
   original image coordinates.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Sequence, Tuple

import numpy as np

NETWORK_SIZE = 640


@dataclass(frozen=True)
class RoiWindow:
    """Axis-aligned crop window in inference-oriented image coordinates."""

    x: int
    y: int
    width: int
    height: int
    source: str  # 'prior_3d' | 'last_ball' | 'horizon'


@dataclass(frozen=True)
class DetectionBox:
    """One 2D object detection in center-size pixel coordinates."""

    class_id: str
    score: float
    u: float
    v: float
    bw: float
    bh: float


def network_to_image(
    cx: float,
    cy: float,
    bw: float,
    bh: float,
    width: int,
    height: int,
    network: int = NETWORK_SIZE,
) -> Tuple[float, float, float, float]:
    """Map box from centered-letterbox network pixels to image pixels."""
    scale = min(network / float(width), network / float(height))
    pad_x = (network - float(width) * scale) / 2.0
    pad_y = (network - float(height) * scale) / 2.0
    return (cx - pad_x) / scale, (cy - pad_y) / scale, bw / scale, bh / scale


def image_to_network(
    u: float,
    v: float,
    bw: float,
    bh: float,
    width: int,
    height: int,
    network: int = NETWORK_SIZE,
) -> Tuple[float, float, float, float]:
    """Exact inverse of ``network_to_image``: full image pixels -> 640x640 letterbox."""
    scale = min(network / float(width), network / float(height))
    pad_x = (network - float(width) * scale) / 2.0
    pad_y = (network - float(height) * scale) / 2.0
    return u * scale + pad_x, v * scale + pad_y, bw * scale, bh * scale


def horizon_v_from_camera_rotation(
    k_color: np.ndarray,
    r_world_from_cam: np.ndarray,
    img_h: int,
    fallback_ratio: float = 0.42,
) -> float:
    """Project the horizontal forward ray into camera optical row ``v``.

    Falls back to ``fallback_ratio * img_h`` if the horizon lies outside the
    vertical field of view or inputs are non-finite.
    """
    try:
        k = np.asarray(k_color, dtype=np.float64).reshape(3, 3)
        r_wc = np.asarray(r_world_from_cam, dtype=np.float64).reshape(3, 3)
    except (TypeError, ValueError):
        return float(fallback_ratio) * float(img_h)
    if not (np.isfinite(k).all() and np.isfinite(r_wc).all()) or k[1, 1] <= 0.0:
        return float(fallback_ratio) * float(img_h)
    # Camera optical +Z expressed in world frame, projected onto the horizontal XY plane.
    fwd_w = r_wc[:, 2].copy()
    fwd_w[2] = 0.0
    norm = float(np.linalg.norm(fwd_w))
    if norm < 1e-4:
        return float(fallback_ratio) * float(img_h)
    fwd_w /= norm
    ray_c = r_wc.T @ fwd_w
    if ray_c[2] <= 1e-3:
        return float(fallback_ratio) * float(img_h)
    v_h = float(k[1, 1]) * float(ray_c[1]) / float(ray_c[2]) + float(k[1, 2])
    if not math.isfinite(v_h) or not (0.0 <= v_h < float(img_h)):
        return float(fallback_ratio) * float(img_h)
    return float(v_h)


def compute_roi_window(
    img_w: int,
    img_h: int,
    *,
    prior_uv: Optional[Tuple[float, float]] = None,
    last_uv: Optional[Tuple[float, float]] = None,
    zoom_scale: float = 2.0,
    crop_width: Optional[int] = None,
    crop_height: Optional[int] = None,
    horizon_u_ratio: float = 0.50,
    horizon_v_ratio: float = 0.42,
    horizon_v_px: Optional[float] = None,
    rotate_180: bool = False,
    min_w: int = 160,
    min_h: int = 120,
) -> RoiWindow:
    """Plan the ROI crop window in inference-oriented coordinates.

    Priority matches ``e7589c8a``:
      1. ``prior_uv`` (3D EKF / Kalman world-model projected pixel, raw optical coords)
      2. ``last_uv`` (last detected ball center, raw optical coords)
      3. Far-field horizon region (``horizon_v_px`` or ``horizon_v_ratio * img_h``)
    """
    w = max(1, int(img_w))
    h = max(1, int(img_h))

    if crop_width is not None and crop_height is not None:
        rw = max(min(min_w, w), min(w, int(crop_width)))
        rh = max(min(min_h, h), min(h, int(crop_height)))
    else:
        z = max(1.05, float(zoom_scale))
        rw = max(min(min_w, w), min(w, int(round(w / z))))
        rh = max(min(min_h, h), min(h, int(round(h / z))))
    if rw > 2:
        rw = rw & ~1
    if rh > 2:
        rh = rh & ~1

    source = 'horizon'
    u_inf = float(horizon_u_ratio) * float(w)
    v_inf = float(horizon_v_px) if (horizon_v_px is not None and math.isfinite(horizon_v_px)) else (
        float(horizon_v_ratio) * float(h)
    )

    if prior_uv is not None:
        ux, vy = float(prior_uv[0]), float(prior_uv[1])
        if (
            math.isfinite(ux)
            and math.isfinite(vy)
            and -0.25 * w <= ux <= 1.25 * w
            and -0.25 * h <= vy <= 1.25 * h
        ):
            u_inf = (w - ux) if rotate_180 else ux
            v_inf = (h - vy) if rotate_180 else vy
            source = 'prior_3d'
    if source == 'horizon' and last_uv is not None:
        lx, ly = float(last_uv[0]), float(last_uv[1])
        if math.isfinite(lx) and math.isfinite(ly) and 0.0 <= lx <= w and 0.0 <= ly <= h:
            u_inf = (w - lx) if rotate_180 else lx
            v_inf = (h - ly) if rotate_180 else ly
            source = 'last_ball'

    rx = max(0, min(w - rw, int(round(u_inf - 0.5 * rw))))
    ry = max(0, min(h - rh, int(round(v_inf - 0.5 * rh))))
    return RoiWindow(x=rx, y=ry, width=rw, height=rh, source=source)


def crop_box_to_image(
    u_crop: float,
    v_crop: float,
    bw_crop: float,
    bh_crop: float,
    roi: RoiWindow,
    img_w: int,
    img_h: int,
    *,
    rotate_180: bool = False,
) -> Tuple[float, float, float, float]:
    """Convert a center-size box from ROI crop coordinates back to raw full-image pixels."""
    u_inf = float(u_crop) + float(roi.x)
    v_inf = float(v_crop) + float(roi.y)
    if rotate_180:
        u_raw = float(img_w) - u_inf
        v_raw = float(img_h) - v_inf
    else:
        u_raw = u_inf
        v_raw = v_inf
    left = max(0.0, min(float(img_w), u_raw - 0.5 * float(bw_crop)))
    top = max(0.0, min(float(img_h), v_raw - 0.5 * float(bh_crop)))
    right = max(left, min(float(img_w), u_raw + 0.5 * float(bw_crop)))
    bottom = max(top, min(float(img_h), v_raw + 0.5 * float(bh_crop)))
    return 0.5 * (left + right), 0.5 * (top + bottom), right - left, bottom - top


def roi_network_box_to_image(
    cx_net: float,
    cy_net: float,
    bw_net: float,
    bh_net: float,
    roi: RoiWindow,
    img_w: int,
    img_h: int,
    *,
    network: int = NETWORK_SIZE,
    rotate_180: bool = False,
) -> Tuple[float, float, float, float]:
    """Map an ROI-branch 640x640 letterbox detection back to full-image pixel coordinates."""
    uc, vc, bwc, bhc = network_to_image(
        cx_net, cy_net, bw_net, bh_net, roi.width, roi.height, network=network
    )
    return crop_box_to_image(uc, vc, bwc, bhc, roi, img_w, img_h, rotate_180=rotate_180)


def box_iou(a: DetectionBox, b: DetectionBox) -> float:
    """Compute IoU between two center-size boxes."""
    ax0, ay0 = a.u - 0.5 * a.bw, a.v - 0.5 * a.bh
    ax1, ay1 = a.u + 0.5 * a.bw, a.v + 0.5 * a.bh
    bx0, by0 = b.u - 0.5 * b.bw, b.v - 0.5 * b.bh
    bx1, by1 = b.u + 0.5 * b.bw, b.v + 0.5 * b.bh
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a.bw) * max(0.0, a.bh)
    area_b = max(0.0, b.bw) * max(0.0, b.bh)
    denom = area_a + area_b - inter
    return inter / denom if denom > 1e-12 else 0.0


def merge_detections_nms(
    global_dets: Sequence[DetectionBox],
    roi_dets: Sequence[DetectionBox],
    *,
    iou_threshold: float = 0.45,
) -> list[DetectionBox]:
    """Class-aware greedy NMS deduplicating global and ROI detections in image space."""
    combined = [
        d for d in (*global_dets, *roi_dets)
        if d.bw > 0.0 and d.bh > 0.0 and math.isfinite(d.score)
    ]
    combined.sort(key=lambda d: d.score, reverse=True)
    kept: list[DetectionBox] = []
    for cand in combined:
        duplicate = False
        for prev in kept:
            if prev.class_id == cand.class_id and box_iou(prev, cand) >= iou_threshold:
                duplicate = True
                break
        if not duplicate:
            kept.append(cand)
    return kept
