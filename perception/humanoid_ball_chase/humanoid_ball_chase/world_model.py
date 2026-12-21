"""Ball world model for the chase: odom-frame tracking and what to chase. No ROS.

The tracker (``tracking``, vendored td_ball_tracker) runs in ``odom`` (world
fixed), so a ball keeps its position and velocity while the robot walks, turns
or loses sight of it. This module adds what the chase needs on top:

* ``ball_center``: depth gives the ball's front surface; move it to the center.
* ``measurement``: one detection as an odom-frame tracker measurement.
* ``plan``: from a tracker output to a point to chase in ``base_link`` and a
  speed scale (tracking, coasting, or nothing to chase).
* ``look_pixel``: a predicted ball as the pixel the head tracker should centre.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .tracking.tracker import COASTING, LOST, NO_TRACK, TENTATIVE, TRACKING, Measurement, TrackerConfig

STATUS_NAMES = {NO_TRACK: 'none', TENTATIVE: 'tentative', TRACKING: 'tracking', COASTING: 'coasting',
                LOST: 'lost'}


def tracker_config(**overrides) -> TrackerConfig:
    """td_ball_tracker defaults retuned for the 6 Hz simulated camera.

    The upstream values assume 60 Hz: 3 hits within 0.5 s and a 0.25 s
    tentative timeout drop a candidate on a single missed 6 Hz frame.
    """
    cfg = TrackerConfig(
        friction=0.4,          # 1/s; calibrated value is set by the node parameter
        confirm_hits=2,
        confirm_window=0.6,
        tentative_timeout=0.4,  # > two frame periods
        coast_timeout=2.0,
        max_pos_std=1.5,
    )
    for key, value in overrides.items():
        if not hasattr(cfg, key):
            raise ValueError(f'unknown tracker parameter {key}')
        setattr(cfg, key, type(getattr(cfg, key))(value))
    return cfg


def ball_center(point_optical, radius: float) -> np.ndarray:
    """Median depth at the box center hits the front surface: push it back by one radius."""
    p = np.asarray(point_optical, dtype=float)
    n = np.linalg.norm(p)
    return p if n <= 1e-9 else p * (1.0 + radius / n)


def measurement(
    point_odom,
    distance: float,
    score: float,
    sigma0: float,
    sigma_per_m: float,
    *,
    bearing_odom=None,
    sigma_per_m2: float = 0.0,
    angular_speed_rad_s: float = 0.0,
    sigma_per_rad_s: float = 0.0,
    partial: bool = False,
    partial_sigma_scale: float = 1.0,
    radial_sigma_override_m: Optional[float] = None,
) -> Measurement:
    """Floor-plane measurement with range, ego-motion, and partial-view uncertainty.

    When ``bearing_odom`` and ``sigma_per_m2`` are provided, radial (depth) variance
    grows quadratically with range while lateral variance stays linear, producing an
    anisotropic 2x2 covariance aligned to the camera-to-ball ray.  With all optional
    arguments at their defaults this reduces to the original isotropic model.
    """
    d = max(float(distance), 0.0)
    omega = abs(float(angular_speed_rad_s)) if math.isfinite(angular_speed_rad_s) else 0.0
    motion_sigma = max(float(sigma_per_rad_s), 0.0) * omega
    sigma_t = max(float(sigma0) + float(sigma_per_m) * d + motion_sigma, 1e-4)
    sigma_r = max(sigma_t + max(float(sigma_per_m2), 0.0) * d * d, sigma_t)
    if radial_sigma_override_m is not None and math.isfinite(radial_sigma_override_m):
        sigma_r = max(sigma_r, float(radial_sigma_override_m))
    if partial and partial_sigma_scale > 1.0:
        scale = float(partial_sigma_scale)
        sigma_t *= scale
        sigma_r *= scale

    cov = np.eye(2, dtype=float) * (sigma_t * sigma_t)
    if bearing_odom is not None and not math.isclose(sigma_r, sigma_t):
        b = np.asarray(bearing_odom, dtype=float)[:2]
        norm = float(np.linalg.norm(b)) if b.size == 2 and np.isfinite(b).all() else 0.0
        if norm > 1e-6:
            ur = b / norm
            ut = np.array([-ur[1], ur[0]], dtype=float)
            cov = (sigma_r * sigma_r) * np.outer(ur, ur) + (sigma_t * sigma_t) * np.outer(ut, ut)
    return Measurement(np.asarray(point_odom, float)[:2].copy(), cov, float(score))


@dataclass(frozen=True)
class PlanConfig:
    # A moving ball is chased slightly ahead: where the motion model puts it lead_s from now,
    # or at the analytical intercept horizon when robot pose and speed are supplied.
    # Capped on purpose: a far target (e.g. the rest point v / friction) turns the robot away from a
    # ball that does not roll freely (a dribbled ball, low turf friction) and loses it from view.
    lead_s: float = 1.0
    lead_speed: float = 0.15       # m/s: slower balls (or velocity noise) get no lead
    lead_vel_std: float = 0.25     # m/s; steady state at 6 Hz with the quiet model is ~0.16
    max_lead_m: float = 1.0
    intercept_max_s: float = 2.0   # s: upper bound for analytical moving-ball intercept horizon
    coast_speed_scale: float = 0.5
    coast_turn_only_std: float = 0.5  # m: coasting σ above this → turn toward it, do not walk
    # peek() between frames always reports COASTING; a detection this recent (frame period plus
    # inference latency at 6 Hz) still counts as tracking.
    fresh_s: float = 0.5


@dataclass(frozen=True)
class ChasePlan:
    mode: str                        # 'tracking' | 'coasting' | 'none'
    point_odom: Optional[np.ndarray]  # xy to chase (position, or lead point)
    speed_scale: float
    lead: bool
    pos_std: float
    speed: float


NONE = ChasePlan('none', None, 0.0, False, math.inf, 0.0)


def lead_offset(velocity, friction: float, horizon: float, limit: float) -> np.ndarray:
    """Distance travelled in ``horizon`` s under v·exp(-c·t): v·(1 - e^(-c·T)) / c, capped."""
    v = np.asarray(velocity, float)
    gain = (1.0 - math.exp(-friction * horizon)) / friction if friction > 1e-9 else horizon
    offset = v * gain
    n = np.linalg.norm(offset)
    return offset * (limit / n) if n > limit else offset


def rest_point(ball_xy, velocity, friction: float, max_dist: float = math.inf) -> np.ndarray:
    """Analytical rolling rest point p0 + v / c under exponential turf decay, optionally capped."""
    p0 = np.asarray(ball_xy, dtype=float)[:2]
    v = np.asarray(velocity, dtype=float)[:2]
    if friction <= 1e-9:
        n = float(np.linalg.norm(v))
        if n <= 1e-9 or not math.isfinite(max_dist):
            return p0.copy()
        return p0 + v * (max_dist / n)
    offset = v / friction
    n = float(np.linalg.norm(offset))
    if math.isfinite(max_dist) and n > max_dist:
        offset = offset * (max_dist / n)
    return p0 + offset


def intercept_horizon(
    robot_xy,
    ball_xy,
    ball_vel,
    friction: float,
    robot_speed: float,
    *,
    max_t: float = 2.0,
) -> float:
    """Earliest intercept time t in [0, max_t] solving ||p_b(t) - p_r|| <= robot_speed * t.

    Uses the exact exponential rolling decay p_b(t) = p0 + v * (1 - e^{-c t}) / c.
    Returns 0 if already at the ball, or ``max_t`` when the ball cannot be caught within ``max_t``.
    """
    if max_t <= 0.0 or robot_speed <= 1e-6:
        return 0.0
    pr = np.asarray(robot_xy, dtype=float)[:2]
    p0 = np.asarray(ball_xy, dtype=float)[:2]
    v0 = np.asarray(ball_vel, dtype=float)[:2]
    if not (np.isfinite(pr).all() and np.isfinite(p0).all() and np.isfinite(v0).all()):
        return 0.0

    def gap(t: float) -> float:
        g = (1.0 - math.exp(-friction * t)) / friction if friction > 1e-9 else t
        pb = p0 + v0 * g
        return float(np.linalg.norm(pb - pr)) - robot_speed * t

    if gap(0.0) <= 1e-6:
        return 0.0

    # Coarse bracket to catch the earliest crossing even if the ball briefly moves away.
    steps = 16
    prev_t = 0.0
    for k in range(1, steps + 1):
        curr_t = max_t * k / steps
        if gap(curr_t) <= 0.0:
            lo, hi = prev_t, curr_t
            for _ in range(16):
                mid = 0.5 * (lo + hi)
                if gap(mid) <= 0.0:
                    hi = mid
                else:
                    lo = mid
            return hi
        prev_t = curr_t
    return max_t


def plan(
    out,
    friction: float,
    cfg: PlanConfig = PlanConfig(),
    now: Optional[float] = None,
    *,
    robot_xy=None,
    robot_speed: Optional[float] = None,
) -> ChasePlan:
    """What to chase for one tracker output (``TrackOutput`` or None) predicted to ``now``."""
    if out is None or out.status not in (TRACKING, COASTING):
        return NONE
    x, P = np.asarray(out.x, float), np.asarray(out.P, float)
    if not (np.isfinite(x).all() and np.isfinite(P).all()):
        return NONE
    pos_std = math.sqrt(max(P[0, 0], P[1, 1], 0.0))
    vel_std = math.sqrt(max(P[2, 2], P[3, 3], 0.0))
    speed = float(np.hypot(x[2], x[3]))
    point = x[:2].copy()
    lead = cfg.lead_s > 0.0 and speed > cfg.lead_speed and vel_std < cfg.lead_vel_std
    if lead:
        horizon = cfg.lead_s
        if (robot_xy is not None and robot_speed is not None
                and math.isfinite(robot_speed) and robot_speed > 1e-6
                and cfg.intercept_max_s > 0.0):
            horizon = intercept_horizon(
                robot_xy, x[:2], x[2:], friction, float(robot_speed),
                max_t=cfg.intercept_max_s)
        point = point + lead_offset(x[2:], friction, horizon, cfg.max_lead_m)
    fresh = out.status == TRACKING or (now is not None and now - out.last_seen <= cfg.fresh_s)
    if fresh:
        return ChasePlan('tracking', point, 1.0, lead, pos_std, speed)
    scale = 0.0 if pos_std > cfg.coast_turn_only_std else cfg.coast_speed_scale
    return ChasePlan('coasting', point, scale, lead, pos_std, speed)


def look_pixel(point_optical, k: np.ndarray, far: float = 10.0) -> tuple[float, float]:
    """Pixel of a camera-optical point, also for points behind the camera.

    The head tracker turns by atan((pixel - c) / f), so an off-image pixel is
    still the correct angle. Points behind the camera (or at z ≈ 0) are placed
    ``far`` focal lengths out on their side, about 84 degrees: turn that way.
    """
    x, y, z = (float(v) for v in point_optical)
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    if z > 0.05:
        ax, ay = x / z, y / z
        ax, ay = max(-far, min(far, ax)), max(-far, min(far, ay))
    else:
        ax = math.copysign(far, x) if abs(x) > 1e-6 else far
        ay = max(-far, min(far, y / max(abs(x), 1e-6) * far)) if abs(x) > 1e-6 else 0.0
    return cx + fx * ax, cy + fy * ay
