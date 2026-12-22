"""Image detections of field landmarks -> range and bearing on the ground. No ROS.

Frames
  * camera optical frame: x right, y down, z forward (ROS camera convention).
  * level frame: origin at the base, x along the base heading projected on the
    ground, z up against gravity. It is the base frame with roll and pitch
    removed, so bearings measured here are relative to the base yaw.

A detection's reference pixel (box centre for intersections and the penalty
mark, bottom centre for a goalpost) gives a ray. The ray meets the ground plane
at ``ground_z`` (level frame, normally minus the base height). The ground-plane
range error grows as d^2 / h * pitch error; the stereo depth error also grows
as d^2. When the depth at the pixel is valid and roughly agrees, the two ranges
are combined by inverse variance.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .field_model import GOALPOST


@dataclass
class Observation:
    cls: int
    range_m: float
    bearing: float          # rad, level frame, counter-clockwise from the base heading
    sigma_range: float
    sigma_bearing: float
    score: float = 1.0
    source: str = 'ground'  # 'ground', 'fused' or 'depth'

    @property
    def xy(self) -> np.ndarray:
        return self.range_m * np.array([math.cos(self.bearing), math.sin(self.bearing)])


@dataclass
class ProjectionConfig:
    max_range_m: float = 5.0
    min_range_m: float = 0.15
    pitch_sigma_rad: float = math.radians(1.0)     # camera tilt uncertainty (head, IMU, extrinsic)
    bearing_sigma_rad: float = math.radians(1.5)
    pixel_sigma: float = 3.0                       # box reference pixel jitter
    depth_sigma_coeff: float = 0.01                # sigma = coeff * d^2 (m)
    depth_agreement: float = 0.2                   # relative range disagreement allowed for fusion
    use_depth: bool = True
    edge_margin_px: float = 2.0


def level_from_base(base_attitude: np.ndarray) -> np.ndarray:
    """Rotation taking base-frame vectors to the level frame (removes roll and pitch, keeps 0 yaw).

    base_attitude is the base orientation in any gravity-aligned frame (e.g. the IMU's).
    """
    r = np.asarray(base_attitude, dtype=float)
    yaw = math.atan2(r[1, 0], r[0, 0])
    c, s = math.cos(-yaw), math.sin(-yaw)
    unyaw = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    return unyaw @ r


def reference_pixel(cls: int, cx: float, cy: float, w: float, h: float):
    return (cx, cy + h / 2.0) if cls == GOALPOST else (cx, cy)


def project(cls: int, u: float, v: float, k: np.ndarray, level_from_cam: np.ndarray,
            ground_z: float, depth_m: float | None = None, image_height: int | None = None,
            box_bottom: float | None = None, score: float = 1.0,
            config: ProjectionConfig | None = None) -> Observation | None:
    """Range and bearing of the ground point under pixel (u, v), or None if unusable.

    level_from_cam: 4x4 camera optical frame -> level frame. ground_z: ground height in
    the level frame (negative). depth_m: z-depth at the pixel (optical axis), optional.
    """
    cfg = config or ProjectionConfig()
    k = np.asarray(k, dtype=float).reshape(3, 3)
    ray_cam = np.array([(u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], 1.0])
    rot, origin = level_from_cam[:3, :3], level_from_cam[:3, 3]
    ray = rot @ ray_cam
    height = origin[2] - ground_z
    if height <= 0.05:
        return None
    clipped = (cls == GOALPOST and image_height is not None and box_bottom is not None
               and box_bottom >= image_height - cfg.edge_margin_px)
    ground = None
    if ray[2] < -1e-3 and not clipped:
        t = height / -ray[2]
        p = origin + t * ray
        d = math.hypot(p[0], p[1])
        depression = math.atan2(height, d)
        sigma_ang = math.hypot(cfg.pitch_sigma_rad, cfg.pixel_sigma / k[1, 1])
        # d = h / tan(delta) -> |dd/ddelta| = h / sin^2(delta) = d / (sin(delta) cos(delta)).
        sigma = (d / (math.sin(depression) * math.cos(depression)) * sigma_ang
                 if depression > 1e-3 else float('inf'))
        ground = (p[:2], d, max(sigma, 0.02))
    depth = None
    if cfg.use_depth and depth_m is not None and math.isfinite(depth_m) and depth_m > 0.1:
        # Any point on a vertical post has the post's ground position as its (x, y).
        p = origin + rot @ (ray_cam * depth_m)
        d = math.hypot(p[0], p[1])
        depth = (p[:2], d, max(cfg.depth_sigma_coeff * d * d, 0.02))
    if ground is not None and depth is not None and abs(depth[1] - ground[1]) <= cfg.depth_agreement * ground[1]:
        wg, wd = 1 / ground[2] ** 2, 1 / depth[2] ** 2
        d = (wg * ground[1] + wd * depth[1]) / (wg + wd)
        bearing = math.atan2(ground[0][1], ground[0][0])
        sigma, source = math.sqrt(1 / (wg + wd)), 'fused'
    elif ground is not None:
        d, bearing, sigma, source = ground[1], math.atan2(ground[0][1], ground[0][0]), ground[2], 'ground'
    elif depth is not None:
        d, bearing, sigma, source = depth[1], math.atan2(depth[0][1], depth[0][0]), depth[2], 'depth'
    else:
        return None
    if not (cfg.min_range_m <= d <= cfg.max_range_m) or not math.isfinite(sigma):
        return None
    return Observation(cls, d, bearing, sigma, cfg.bearing_sigma_rad, score, source)


SEG_BACKGROUND, SEG_FIELD, SEG_LINE = 0, 1, 2
LINE_SIGMA_FLOOR_M = 0.08
_SANDWICH_AXES = ((0, 1), (1, 0), (1, 1), (1, -1))   # (dy, dx): horizontal, vertical, two diagonals


def seg_line_sandwich_mask(mask: np.ndarray, sandwich_radius: int = 2) -> np.ndarray:
    """Line pixels with field turf on *both* sides along at least one of 4 axes.

    A ``mask == SEG_LINE`` pixel (my, mx) is kept if, for some axis (dy, dx), some
    r_pos in 1..R has mask[my + r_pos*dy, mx + r_pos*dx] == SEG_FIELD and some r_neg in
    1..R has mask[my - r_neg*dy, mx - r_neg*dx] == SEG_FIELD. A white wall, baseboard or
    board has turf on one side only and is rejected. Returns a bool array like mask.
    """
    m = np.asarray(mask)
    if m.ndim != 2:
        raise ValueError(f'seg mask must be 2D, got shape {m.shape}')
    h, w = m.shape
    line = m == SEG_LINE
    r_max = max(int(sandwich_radius), 1)
    turf = np.pad(m == SEG_FIELD, r_max, mode='constant', constant_values=False)

    def shifted(oy, ox):  # turf[my + oy, mx + ox] for every (my, mx), False outside the image
        return turf[r_max + oy:r_max + oy + h, r_max + ox:r_max + ox + w]

    keep = np.zeros((h, w), dtype=bool)
    for dy, dx in _SANDWICH_AXES:
        pos = np.zeros((h, w), dtype=bool)
        neg = np.zeros((h, w), dtype=bool)
        for r in range(1, r_max + 1):
            pos |= shifted(r * dy, r * dx)
            neg |= shifted(-r * dy, -r * dx)
        keep |= pos & neg
    return keep & line


def extract_line_points_from_seg_mask(mask: np.ndarray, k: np.ndarray, level_from_cam: np.ndarray,
                                      ground_z: float, orig_w: int, orig_h: int, max_points: int = 48,
                                      line_max_range_m: float = 3.5, sandwich_radius: int = 2,
                                      grid_cell_m: float = 0.15, config: ProjectionConfig | None = None):
    """Field-line ground points (level frame) and per-point sigmas from a segmentation mask.

    mask: uint8 (H_m, W_m), 0 background / 1 field / 2 line, in the *raw* optical image
    orientation that k and level_from_cam describe (orig_w x orig_h pixels). Line pixels pass
    the two-sided turf sandwich test, are mapped to the pixel centre in the raw image, and
    intersected with the ground plane z = ground_z exactly like ``project``. Points in
    [min_range_m, line_max_range_m] are averaged per grid_cell_m ground cell (so the near
    field does not dominate), then at most max_points cells are kept by a deterministic
    uniform stride. sigma_i = max(0.08, (d^2 + h^2) / h * sigma_ang), the ground-range error
    of an angular error sigma_ang = hypot(pitch_sigma, mask pixel / fy).

    Returns (points (K, 2) float, sigmas (K,) float); K may be 0.
    """
    cfg = config or ProjectionConfig()
    empty = (np.zeros((0, 2), dtype=float), np.zeros(0, dtype=float))
    m = np.asarray(mask)
    if m.ndim != 2 or m.size == 0 or orig_w <= 0 or orig_h <= 0:
        return empty
    mask_h, mask_w = m.shape
    my, mx = np.nonzero(seg_line_sandwich_mask(m, sandwich_radius))
    if mx.size == 0:
        return empty
    k = np.asarray(k, dtype=float).reshape(3, 3)
    level_from_cam = np.asarray(level_from_cam, dtype=float)
    rot, origin = level_from_cam[:3, :3], level_from_cam[:3, 3]
    height = float(origin[2] - ground_z)
    if height <= 0.05:
        return empty
    u = (mx + 0.5) * (float(orig_w) / mask_w)
    v = (my + 0.5) * (float(orig_h) / mask_h)
    rays_cam = np.stack([(u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], np.ones_like(u)], axis=1)
    rays = rays_cam @ rot.T
    down = rays[:, 2] < -1e-3
    if not down.any():
        return empty
    rays = rays[down]
    t = height / -rays[:, 2]
    xy = origin[None, :2] + t[:, None] * rays[:, :2]
    d = np.hypot(xy[:, 0], xy[:, 1])
    ok = (d >= cfg.min_range_m) & (d <= line_max_range_m)
    xy = xy[ok]
    if len(xy) == 0:
        return empty
    if grid_cell_m > 0:
        cells = np.floor(xy / grid_cell_m).astype(np.int64)
        _, inverse, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
        inverse = inverse.reshape(-1)
        sums = np.zeros((len(counts), 2))
        np.add.at(sums, inverse, xy)
        xy = sums / counts[:, None]
    if max_points is not None and max_points >= 0 and len(xy) > max_points:
        xy = xy[np.linspace(0, len(xy) - 1, int(max_points)).round().astype(np.int64)]
    d = np.hypot(xy[:, 0], xy[:, 1])
    pixel_step = float(orig_h) / mask_h
    sigma_ang = math.hypot(cfg.pitch_sigma_rad, pixel_step / k[1, 1])
    sigmas = np.maximum(LINE_SIGMA_FLOOR_M, (d * d + height * height) / height * sigma_ang)
    return xy.astype(float).reshape(-1, 2), sigmas.astype(float).reshape(-1)


def landmark_pixel(point_level: np.ndarray, k: np.ndarray, level_from_cam: np.ndarray):
    """Inverse of project for testing and simulation: level-frame 3D point -> pixel (u, v, z)."""
    cam_from_level = np.linalg.inv(level_from_cam)
    p = cam_from_level[:3, :3] @ np.asarray(point_level, float) + cam_from_level[:3, 3]
    if p[2] <= 1e-6:
        return None
    k = np.asarray(k, dtype=float).reshape(3, 3)
    return k[0, 0] * p[0] / p[2] + k[0, 2], k[1, 1] * p[1] / p[2] + k[1, 2], p[2]
