"""Synthetic landmark observations from a true pose (tests and offline evaluation only). No ROS.

The camera model matches the simulated head camera: height about 1.165 m,
horizontal field of view 55.6 deg, vertical 42.5 deg, pan/tilt head. A landmark
is seen when its ground point (a goalpost: any point up to its height) is inside
the image and within the detection range; each detection is then dropped with
probability ``miss_rate`` and noise like ``feature_projection`` predicts is added.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .feature_projection import Observation
from .field_model import FieldModel, GOALPOST


@dataclass
class CameraModel:
    height: float = 1.165
    hfov: float = math.radians(55.6)
    vfov: float = math.radians(42.5)
    detect_range: float = 4.0
    post_height: float = 1.1
    miss_rate: float = 0.2
    false_rate: float = 0.05          # chance per frame of one spurious detection
    pitch_sigma: float = math.radians(1.0)
    bearing_sigma: float = math.radians(1.5)
    pitch_bias: float = 0.0           # constant camera tilt error (rad), positive = looks lower than believed


def visible_landmarks(field: FieldModel, pose, head_yaw: float, head_pitch: float, cam: CameraModel):
    """(class, range, bearing) of every landmark in view, bearing relative to the base heading."""
    x, y, yaw = pose
    out = []
    for cls, lx, ly in field.all_landmarks():
        dx, dy = lx - x, ly - y
        d = math.hypot(dx, dy)
        if d > cam.detect_range or d < 0.2:
            continue
        bearing = math.atan2(dy, dx) - yaw
        bearing = (bearing + math.pi) % (2 * math.pi) - math.pi
        if abs((bearing - head_yaw + math.pi) % (2 * math.pi) - math.pi) > cam.hfov / 2:
            continue
        heights = np.linspace(0, cam.post_height, 6) if cls == GOALPOST else [0.0]
        if any(abs(math.atan2(cam.height - z, d) - head_pitch) < cam.vfov / 2 for z in heights):
            out.append((cls, d, bearing))
    return out


def observe(field: FieldModel, pose, head_yaw: float, head_pitch: float, cam: CameraModel,
            rng: np.random.Generator):
    obs = []
    for cls, d, b in visible_landmarks(field, pose, head_yaw, head_pitch, cam):
        if rng.random() < cam.miss_rate:
            continue
        dep = math.atan2(cam.height, d)
        sigma_r = max(d / (math.sin(dep) * math.cos(dep)) * cam.pitch_sigma, 0.02)
        # A camera that looks lower than believed sees points nearer than they are.
        dep_meas = dep + cam.pitch_bias
        d_meas = cam.height / math.tan(dep_meas) if dep_meas > 1e-3 else d
        obs.append(Observation(cls, max(0.1, d_meas + rng.normal(0, sigma_r)),
                               b + rng.normal(0, cam.bearing_sigma), sigma_r, cam.bearing_sigma))
    if rng.random() < cam.false_rate:
        cls = int(rng.choice([1, 3, 4, 5, 6]))
        obs.append(Observation(cls, rng.uniform(0.5, cam.detect_range),
                               head_yaw + rng.uniform(-cam.hfov / 2, cam.hfov / 2), 0.2, cam.bearing_sigma))
    return obs


def odom_increment(prev, cur):
    """Planar motion from pose prev to cur, in prev's frame."""
    dx, dy = cur[0] - prev[0], cur[1] - prev[1]
    c, s = math.cos(prev[2]), math.sin(prev[2])
    dyaw = (cur[2] - prev[2] + math.pi) % (2 * math.pi) - math.pi
    return c * dx + s * dy, -s * dx + c * dy, dyaw


def waypoint_path(points, speed=0.3, turn_rate=0.6, dt=1 / 15):
    """Poses along straight legs between waypoints (turn in place, then walk)."""
    poses = []
    x, y = points[0]
    yaw = math.atan2(points[1][1] - y, points[1][0] - x)
    for tx, ty in points[1:]:
        target = math.atan2(ty - y, tx - x)
        while True:
            e = (target - yaw + math.pi) % (2 * math.pi) - math.pi
            if abs(e) < 1e-3:
                break
            yaw += math.copysign(min(abs(e), turn_rate * dt), e)
            poses.append((x, y, yaw))
        dist = math.hypot(tx - x, ty - y)
        for k in range(1, int(dist / (speed * dt)) + 1):
            f = k * speed * dt / dist
            poses.append((x + (tx - x) * f, y + (ty - y) * f, yaw))
        x, y = tx, ty
    return poses
