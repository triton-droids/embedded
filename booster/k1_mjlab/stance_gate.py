"""Stance gate: kick only once the feet stand as in the clip's first frame.

Why (research notes 16): after a walk is stopped, the feet often stand
staggered front/back, at whatever gait phase the stop caught them. A kick
policy trained only from the clip's own starting stance falls from a
staggered one when its swing is fast (swing15: every stance more than about
0.07 m off fell, the support leg at its torque limits). So before a kick:

1. stop and stand STOP_S (the caller's stop);
2. measure the stance: (left foot - right foot) along the robot's heading,
   minus the same in the clip's first frame (``stance_error``);
3. within STANCE_TOL: kick. Otherwise re-step: walk RESTEP_VX for RESTEP_S,
   slow down linearly to 0 over RESTEP_RAMP_S, stand RESTEP_SETTLE_S, and go
   back to 2; after MAX_RESTEPS re-steps, kick anyway.

Booster's walking policy does not step below about 0.35 m/s (from standing,
0.1-0.3 m/s commands leave the feet where they are), hence 0.4 m/s. Plain
MuJoCo, full-speed walk stopped at 21 gait phases (2026-12-20): 43% stood
within tolerance after the stop; with this re-step 100% did, after 0.6
re-steps on average (at most 2).

The numbers work on floats, numpy arrays or torch tensors alike.
"""

from __future__ import annotations

import math

STANCE_TOL = 0.07  # m
RESTEP_VX = 0.4  # m/s
RESTEP_S = 0.6  # s at RESTEP_VX
RESTEP_RAMP_S = 1.0  # s from RESTEP_VX down to 0
RESTEP_SETTLE_S = 1.0  # s standing before the next check
RESTEP_TOTAL_S = RESTEP_S + RESTEP_RAMP_S + RESTEP_SETTLE_S
MAX_RESTEPS = 4
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")


def yaw_of(quat):
    """Heading of a wxyz quaternion (last axis)."""
    w, x, y, z = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]
    if isinstance(w, float):
        return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    lib = _lib(w)
    return lib.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def stance_dx(left, right, yaw):
    """(left - right) foot position along the heading (m)."""
    lib = _lib(yaw)
    d = left[..., :2] - right[..., :2]
    return lib.cos(yaw) * d[..., 0] + lib.sin(yaw) * d[..., 1]


def stance_error(left, right, root_quat, clip_dx):
    """The robot's stance_dx minus the clip's first frame's (signed, m)."""
    return stance_dx(left, right, yaw_of(root_quat)) - clip_dx


def clip_stance_dx(clip) -> float:
    """stance_dx of a KickClip's first frame (its tracked bodies hold FEET)."""
    left, right = (clip.tracked_bodies.index(b) for b in FEET)
    pos = clip.body_pos_w[0]
    return float(stance_dx(pos[left], pos[right], yaw_of(clip.body_quat_w[0, 0])))


def restep_vx(t):
    """Forward command t seconds into a re-step."""
    lib = _lib(t)
    ramp = RESTEP_VX * (1.0 - (t - RESTEP_S) / RESTEP_RAMP_S)
    if lib is math:
        return RESTEP_VX if t < RESTEP_S else max(ramp, 0.0)
    return lib.where(t < RESTEP_S, RESTEP_VX, ramp.clip(min=0.0))


def _lib(x):
    if isinstance(x, float | int):
        return math
    import numpy as np

    if isinstance(x, np.ndarray | np.floating):
        return np
    import torch

    return torch
