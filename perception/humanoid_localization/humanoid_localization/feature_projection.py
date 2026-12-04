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


def landmark_pixel(point_level: np.ndarray, k: np.ndarray, level_from_cam: np.ndarray):
    """Inverse of project for testing and simulation: level-frame 3D point -> pixel (u, v, z)."""
    cam_from_level = np.linalg.inv(level_from_cam)
    p = cam_from_level[:3, :3] @ np.asarray(point_level, float) + cam_from_level[:3, 3]
    if p[2] <= 1e-6:
        return None
    k = np.asarray(k, dtype=float).reshape(3, 3)
    return k[0, 0] * p[0] / p[2] + k[0, 2], k[1, 1] * p[1] / p[2] + k[1, 2], p[2]
