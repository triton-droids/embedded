#!/usr/bin/env python3
"""Offline benchmark of the field MCL with synthetic landmark observations (no ROS, no simulator).

Truth walks waypoint routes on a KidSize field at 0.3 m/s; "VIO" is the truth
increment with a 2 % scale error, per-step noise and an optional one-way heading
drift; the camera model is field_sim.CameraModel (head scans +-60 deg at 30 deg
pitch, or looks down at 75 deg while dribbling). Prints one JSON object per scenario.

  PYTHONPATH=humanoid_universal/perception/humanoid_localization python3 evaluation/global_localization/scripts/offline_benchmark.py
"""
import json
import math
import sys
import time

import numpy as np

from humanoid_localization.field_model import load_field
from humanoid_localization.field_sim import CameraModel, observe, odom_increment, waypoint_path
from humanoid_localization.mcl import FieldMcl, MclConfig, wrap

DT = 1 / 15


def route(length_m, field):
    pts = [(-2.0, 0.0), (-3.5, -2.2), (-0.5, -2.2), (2.5, 2.2), (3.5, -1.0), (-1.0, 1.8), (-3.5, 2.2), (0.5, -0.5)]
    out, total = [pts[0]], 0.0
    i = 1
    while total < length_m:
        p = pts[i % len(pts)]
        total += math.hypot(p[0] - out[-1][0], p[1] - out[-1][1])
        out.append(p)
        i += 1
    return out


def run(name, length_m=60.0, drift_deg_min=0.0, kidnap=None, dribble=None, init='pose', cam=None, seed=0,
        field_name='kidsize', particles=400):
    field = load_field(field_name)
    rng = np.random.default_rng(seed)
    cam = cam or CameraModel()
    poses = waypoint_path(route(length_m, field), dt=DT)
    mcl = FieldMcl(field, MclConfig(num_particles=particles, seed=seed))
    x, y, yaw = poses[0]
    if init == 'pose':
        mcl.initialize_pose(x, y, yaw)
    elif init == 'own_half':  # Only the half and the heading (IMU continuity from the placement) are known.
        mcl.initialize_poses([(-field.half_length / 2, 0.0, yaw, field.half_length / 2, math.radians(5))],
                             uniform_fraction=0.3, region=(-field.half_length - 0.5, 0.3))
    dead = np.array(poses[0], float)  # dead reckoning (VIO alone)
    drift = math.radians(drift_deg_min) / 60 * DT
    rows, t_upd, offset, last_upd = [], [], np.zeros(2), 0.0
    for k in range(1, len(poses)):
        prev = np.array(poses[k - 1]) + [*offset, 0]
        if kidnap and k == int(kidnap[0] / DT):
            offset = offset + kidnap[1]
            vio = (0.0, 0.0, 0.0)
        else:
            dx, dy, dyaw = odom_increment(poses[k - 1], poses[k])
            vio = (dx * 1.02 + rng.normal(0, 0.002), dy * 1.02 + rng.normal(0, 0.002), dyaw + drift)
        cur = np.array(poses[k]) + [*offset, 0]
        c, s = math.cos(dead[2]), math.sin(dead[2])
        dead = dead + [c * vio[0] - s * vio[1], s * vio[0] + c * vio[1], vio[2]]
        mcl.predict(*vio)
        t = k * DT
        dribbling = dribble is not None and any(a <= t < b for a, b in dribble)
        head_yaw, pitch = (0.0, math.radians(75)) if dribbling else (math.radians(60) * math.sin(t * 1.2), math.radians(30))
        t0 = time.perf_counter()
        obs = observe(field, tuple(cur), head_yaw, pitch, cam, rng)
        if obs:
            mcl.update(obs, dt=t - last_upd)
            last_upd = t
        e = mcl.estimate()
        t_upd.append(time.perf_counter() - t0)
        rows.append((t, math.hypot(e.pose[0] - cur[0], e.pose[1] - cur[1]), abs(float(wrap(e.pose[2] - cur[2]))),
                     math.hypot(dead[0] - cur[0], dead[1] - cur[1]), abs(float(wrap(dead[2] - cur[2]))),
                     e.status == 'ambiguous', float(np.hypot(e.pose[0] + cur[0], e.pose[1] + cur[1]) < 0.5)))
    a = np.array(rows)
    path = sum(math.hypot(poses[i][0] - poses[i - 1][0], poses[i][1] - poses[i - 1][1]) for i in range(1, len(poses)))
    res = {'scenario': name, 'path_m': round(path, 1), 'duration_s': round(a[-1, 0], 1),
           'mcl_err_m': {'median': round(float(np.median(a[:, 1])), 3), 'p95': round(float(np.percentile(a[:, 1], 95)), 3),
                         'max': round(float(a[:, 1].max()), 3), 'final': round(float(a[-1, 1]), 3)},
           'mcl_yaw_deg_max': round(math.degrees(a[:, 2].max()), 1),
           'vio_only_err_m': {'max': round(float(a[:, 3].max()), 3), 'final': round(float(a[-1, 3]), 3)},
           'vio_only_yaw_deg_final': round(math.degrees(a[-1, 4]), 1),
           'update_ms_p50': round(1e3 * float(np.median(t_upd)), 2)}
    if init != 'pose':
        conv = np.argmax(a[:, 1] < 0.3) if (a[:, 1] < 0.3).any() else None
        res['converged_s'] = None if conv is None else round(float(a[conv, 0]), 1)
        res['ever_on_mirror'] = bool(a[:, 6].any())
    if kidnap:
        after = a[a[:, 0] >= kidnap[0]]
        ok = np.nonzero(after[:, 1] < 0.3)[0]
        res['recovery_s'] = None if not len(ok) else round(float(after[ok[0], 0] - kidnap[0]), 1)
    if dribble:
        m = np.zeros(len(a), bool)
        for lo, hi in dribble:
            m |= (a[:, 0] >= lo) & (a[:, 0] < hi + 5)
        res['err_during_dribble_max_m'] = round(float(a[m, 1].max()), 3)
    return res


SCENARIOS = [
    dict(name='14m', length_m=14.0),
    dict(name='60m', length_m=60.0),
    dict(name='60m_drift_1deg_min', length_m=60.0, drift_deg_min=1.0),
    dict(name='60m_drift_3deg_min', length_m=60.0, drift_deg_min=3.0),
    dict(name='init_own_half', length_m=14.0, init='own_half'),
    dict(name='kidnap_2m', length_m=40.0, kidnap=(60.0, np.array([2.0, 0.0]))),
    dict(name='dribble_3x15s', length_m=60.0, drift_deg_min=1.0, dribble=[(20, 35), (60, 75), (120, 135)]),
    dict(name='short_range_3m', length_m=60.0, cam=CameraModel(detect_range=3.0)),
    dict(name='pitch_bias_2deg', length_m=60.0, cam=CameraModel(pitch_bias=math.radians(2.0))),
    dict(name='adultsize_60m', length_m=60.0, field_name='adultsize'),
]

if __name__ == '__main__':
    only = set(sys.argv[1:])
    for sc in SCENARIOS:
        if only and sc['name'] not in only:
            continue
        print(json.dumps(run(**sc)), flush=True)
