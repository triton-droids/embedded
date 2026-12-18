"""Causal Ball Action Reasoner (SCM / DBN + Depth Foot/Occluder Tracking).

Infers latent human/robot intervention regimes on the soccer ball in real time:
  - ``free``      : Unconstrained rolling/stationary ball (friction-damped 3D EKF).
  - ``dribble``   : Agent (foot/leg/robot) moving with and coupled to the ball; when
                    the ball is occluded by the dribbling leg, predicted ball pose
                    couples to the tracked 3D agent trajectory.
  - ``trap``      : Agent holding/stepping on the ball (low velocity + contact/occlusion);
                    suppresses spurious momentum extrapolation and pins gaze to foot.
  - ``kick_pass`` : Sudden impulse / fast leg swing + contact; boosts EKF adaptation
                    and prioritizes pass/shoot rays or bidirectional kick recovery.

Designed to run at 15-60 Hz on Jetson Orin Nano (< 0.6 ms/frame in pure NumPy).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

REGIMES = ('free', 'dribble', 'trap', 'kick_pass')

# Physically grounded Markov transition matrix A[prev, next]
_TRANSITION = np.array(
    [
        # ->  free   dribble  trap   kick_pass
        [0.84, 0.06, 0.06, 0.04],  # from free
        [0.10, 0.72, 0.08, 0.10],  # from dribble
        [0.08, 0.10, 0.70, 0.12],  # from trap
        [0.32, 0.08, 0.06, 0.54],  # from kick_pass (decays back to free once rolling)
    ],
    dtype=float,
)


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


@dataclass
class DepthOccluderObs:
    """Foreground foot/leg/hand observation extracted around the ball in aligned depth."""
    agent_present: bool
    agent_occluding: bool
    occ_ratio: float
    contact_ratio: float
    agent_u: Optional[float] = None
    agent_v: Optional[float] = None
    agent_z_m: Optional[float] = None


def analyze_depth_occluder(
    depth_u16: np.ndarray,
    *,
    u_raw: float,
    v_raw: float,
    box_w_px: float,
    box_h_px: float,
    z_ball_m: float,
    upside_down: bool = True,
) -> DepthOccluderObs:
    """Detect a nearby or occluding foot/leg/hand in aligned D435 ``16UC1`` depth (mm).

    Checks two local ROIs around ``(u_raw, v_raw)``:
      1. Inner ball patch: pixels significantly closer than ``z_ball_m - 0.06 m``
         indicate a foreground object (foot/hand/leg) physically occluding the ball.
      2. Surrounding contact ring (biased slightly toward the "up"/leg side in
         upright view): foreground pixels within ``[z_ball - 0.40, z_ball + 0.22] m``
         indicate a foot/leg/robot touching or dribbling the ball.
    """
    if depth_u16.ndim != 2 or z_ball_m <= 0.2 or not math.isfinite(z_ball_m):
        return DepthOccluderObs(False, False, 0.0, 0.0)

    h, w = depth_u16.shape
    bw = max(24.0, float(box_w_px))
    bh = max(24.0, float(box_h_px))

    # 1. Inner ball box -> occlusion test
    ix0 = max(0, int(round(u_raw - 0.55 * bw)))
    ix1 = min(w, int(round(u_raw + 0.55 * bw)))
    iy0 = max(0, int(round(v_raw - 0.55 * bh)))
    iy1 = min(h, int(round(v_raw + 0.55 * bh)))
    if ix1 <= ix0 or iy1 <= iy0:
        return DepthOccluderObs(False, False, 0.0, 0.0)

    inner = depth_u16[iy0:iy1, ix0:ix1]
    z_mm = z_ball_m * 1000.0
    front_hi_mm = max(250.0, z_mm - 65.0)
    front_lo_mm = max(200.0, z_mm - 650.0)
    inner_valid = inner > 200
    inner_front = (inner >= front_lo_mm) & (inner <= front_hi_mm)
    n_inner_valid = int(np.count_nonzero(inner_valid))
    occ_ratio = (float(np.count_nonzero(inner_front)) / max(1, n_inner_valid)) if n_inner_valid >= 12 else 0.0

    # 2. Wider contact ROI around ball (extend further toward "above ball" where a leg/foot enters)
    # In upright view "up" is smaller v; in raw upside-down image "up" is LARGER v!
    rx = 1.65 * bw
    ry_up = 2.0 * bh
    ry_dn = 0.9 * bh
    if upside_down:
        oy0 = max(0, int(round(v_raw - ry_dn)))
        oy1 = min(h, int(round(v_raw + ry_up)))
    else:
        oy0 = max(0, int(round(v_raw - ry_up)))
        oy1 = min(h, int(round(v_raw + ry_dn)))
    ox0 = max(0, int(round(u_raw - rx)))
    ox1 = min(w, int(round(u_raw + rx)))

    outer = depth_u16[oy0:oy1, ox0:ox1]
    if outer.size == 0:
        return DepthOccluderObs(occ_ratio >= 0.22, occ_ratio >= 0.22, round(occ_ratio, 3), 0.0)

    # Mask out the inner ball core so the ball itself doesn't trigger contact when unoccluded
    ring_mask = np.ones(outer.shape, dtype=bool)
    cy0 = max(0, iy0 - oy0)
    cy1 = min(outer.shape[0], iy1 - oy0)
    cx0 = max(0, ix0 - ox0)
    cx1 = min(outer.shape[1], ix1 - ox0)
    ring_mask[cy0:cy1, cx0:cx1] = False

    # Foreground band for foot/leg/hand approaching or touching ball:
    # Strictly closer than z_ball - 55 mm so flat floor at z_ball never triggers false contact!
    band_lo_mm = max(220.0, z_mm - 480.0)
    band_hi_mm = max(250.0, z_mm - 55.0)
    ring_valid = ring_mask & (outer > 200)
    ring_fg = ring_mask & (outer >= band_lo_mm) & (outer <= band_hi_mm)

    n_ring_valid = int(np.count_nonzero(ring_valid))
    n_ring_fg = int(np.count_nonzero(ring_fg))
    contact_ratio = (float(n_ring_fg) / max(1, n_ring_valid)) if n_ring_valid >= 25 else 0.0

    # Combine inner occluding pixels + ring foreground pixels to estimate 3D foot/agent centroid
    fg_total = ring_fg.copy()
    fg_total[cy0:cy1, cx0:cx1] = (outer[cy0:cy1, cx0:cx1] >= front_lo_mm) & (outer[cy0:cy1, cx0:cx1] <= front_hi_mm)
    n_fg = int(np.count_nonzero(fg_total))

    agent_occluding = occ_ratio >= 0.22
    agent_present = agent_occluding or (contact_ratio >= 0.14 and n_fg >= 45)
    if not agent_present or n_fg < 20:
        return DepthOccluderObs(False, False, round(occ_ratio, 3), round(contact_ratio, 3))

    ys, xs = np.nonzero(fg_total)
    agent_u = float(ox0 + np.median(xs))
    agent_v = float(oy0 + np.median(ys))
    agent_z_m = float(np.median(outer[ys, xs])) * 0.001
    return DepthOccluderObs(
        agent_present=True,
        agent_occluding=agent_occluding,
        occ_ratio=round(occ_ratio, 3),
        contact_ratio=round(contact_ratio, 3),
        agent_u=agent_u,
        agent_v=agent_v,
        agent_z_m=agent_z_m,
    )


class CausalBallReasoner:
    """4-regime Dynamic Bayesian Network for ball-agent causal inference."""

    def __init__(self):
        self.probs = np.array([0.85, 0.05, 0.05, 0.05], dtype=float)  # [free, dribble, trap, kick_pass]
        self.agent_pos: Optional[np.ndarray] = None
        self.agent_vel: np.ndarray = np.zeros(3, dtype=float)
        self.agent_last_t: float = 0.0
        self.ball_agent_offset: np.ndarray = np.zeros(3, dtype=float)
        self.last_contact_t: float = 0.0
        self.last_ball_vel: np.ndarray = np.zeros(3, dtype=float)
        self.last_ball_vel_t: float = 0.0
        self.last_occ_ratio: float = 0.0
        self.last_contact_ratio: float = 0.0
        self.last_accel_mps2: float = 0.0
        self.pass_targets_world: list[tuple[str, np.ndarray, float]] = []  # (kind, pos_w, t_mono)

    def reset(self):
        self.probs = np.array([0.85, 0.05, 0.05, 0.05], dtype=float)
        self.agent_pos = None
        self.agent_vel = np.zeros(3, dtype=float)
        self.agent_last_t = 0.0
        self.ball_agent_offset = np.zeros(3, dtype=float)
        self.last_contact_t = 0.0
        self.last_ball_vel = np.zeros(3, dtype=float)
        self.last_ball_vel_t = 0.0
        self.last_occ_ratio = 0.0
        self.last_contact_ratio = 0.0
        self.last_accel_mps2 = 0.0

    def update_scene_targets(self, targets: list[tuple[str, np.ndarray]], t_s: float):
        """Cache 3D world positions of other robots / goalposts for pass/shoot priors."""
        self.pass_targets_world = [(k, p.copy(), t_s) for k, p in targets]

    def update_agent_obs(
        self,
        *,
        t_s: float,
        agent_pos_world: Optional[np.ndarray],
        ball_pos_world: Optional[np.ndarray],
        ball_visible: bool,
        occ_ratio: float,
        contact_ratio: float,
    ):
        """Update 3D agent (foot/leg/robot) alpha-beta tracker in world frame."""
        self.last_occ_ratio = float(occ_ratio)
        self.last_contact_ratio = float(contact_ratio)
        if agent_pos_world is None:
            return
        if self.agent_pos is None or (t_s - self.agent_last_t) > 0.8:
            self.agent_pos = agent_pos_world.copy()
            self.agent_vel = np.zeros(3, dtype=float)
        else:
            dt = max(1e-3, min(0.5, t_s - self.agent_last_t))
            pred = self.agent_pos + self.agent_vel * dt
            res = agent_pos_world - pred
            self.agent_pos = pred + 0.45 * res
            self.agent_vel = 0.70 * self.agent_vel + 0.30 * (res / dt)
        self.agent_last_t = t_s

        if ball_pos_world is not None:
            dist = float(np.linalg.norm(ball_pos_world - self.agent_pos))
            if dist <= 0.65:
                self.last_contact_t = t_s
                if ball_visible:
                    # Learn relative offset between ball and foot/agent while both are visible!
                    self.ball_agent_offset = 0.65 * self.ball_agent_offset + 0.35 * (ball_pos_world - self.agent_pos)

    def step(
        self,
        *,
        t_s: float,
        ball_visible: bool,
        ball_pos_world: Optional[np.ndarray],
        ball_vel_world: Optional[np.ndarray],
        agent_present: bool,
        agent_occluding: bool,
    ) -> str:
        """Run one DBN Bayesian posterior update and return MAP causal regime name."""
        # 1. Markov prediction step
        prior = self.probs @ _TRANSITION

        # 2. Extract causal evidence features
        ball_speed = float(np.linalg.norm(ball_vel_world)) if ball_vel_world is not None else 0.0
        accel = 0.0
        if ball_visible and ball_vel_world is not None:
            if self.last_ball_vel_t > 0.0 and 0.01 <= (t_s - self.last_ball_vel_t) <= 0.25:
                dt_v = t_s - self.last_ball_vel_t
                accel = float(np.linalg.norm(ball_vel_world - self.last_ball_vel)) / dt_v
            self.last_ball_vel = ball_vel_world.copy()
            self.last_ball_vel_t = t_s
        self.last_accel_mps2 = accel

        agent_fresh = self.agent_pos is not None and (t_s - self.agent_last_t) <= 0.45
        agent_speed = float(np.linalg.norm(self.agent_vel)) if agent_fresh else 0.0
        recent_contact = (self.last_contact_t > 0.0) and ((t_s - self.last_contact_t) <= 0.70)

        dist_ba = 9.9
        vel_diff = 9.9
        if agent_fresh and ball_pos_world is not None:
            dist_ba = float(np.linalg.norm(ball_pos_world - self.agent_pos))
        if agent_fresh and ball_vel_world is not None:
            vel_diff = float(np.linalg.norm(ball_vel_world - self.agent_vel))

        near_contact = agent_present or agent_occluding or (dist_ba < 0.48)

        # 3. Causal likelihoods L(evidence | regime)
        l_free = 0.10
        l_dribble = 0.05
        l_trap = 0.05
        l_kick = 0.04

        if not near_contact:
            # No foot/leg near the ball
            if recent_contact and ((not ball_visible) or accel > 2.0 or ball_speed > 0.55):
                # Ball just left contact rapidly or disappeared right after contact -> kick/pass!
                l_kick = 0.65
                l_free = 0.30
            else:
                l_free = 0.85
                l_kick = 0.10 if accel > 2.2 else 0.03
        else:
            # Foot/leg/robot is in contact with or occluding the ball!
            if agent_speed >= 0.45 and ((not ball_visible) or accel > 2.2):
                # Fast leg swing + occlusion/impulse -> kick/pass intervention
                l_kick = 0.75
                l_dribble = 0.18
                l_trap = 0.05
            elif agent_speed >= 0.14:
                # Moving agent coupled with ball -> dribble!
                if ball_visible and vel_diff < 0.48:
                    l_dribble = 0.82
                    l_trap = 0.08
                    l_kick = 0.07
                elif not ball_visible and agent_occluding:
                    # Leg moving while occluding ball -> strong dribble evidence
                    l_dribble = 0.74
                    l_kick = 0.16
                    l_trap = 0.08
                else:
                    l_dribble = 0.45
                    l_kick = 0.35
                    l_trap = 0.12
            else:
                # Stationary foot/leg on or right next to ball -> trap / stepping on ball!
                if (not ball_visible and agent_occluding) or ball_speed < 0.22:
                    l_trap = 0.84
                    l_dribble = 0.08
                    l_free = 0.05
                    l_kick = 0.03
                else:
                    # Ball moving fast right past stationary foot -> deflection/kick
                    l_kick = 0.50
                    l_free = 0.35
                    l_trap = 0.10

        like = np.array([l_free, l_dribble, l_trap, l_kick], dtype=float)
        post = prior * like
        s = float(np.sum(post))
        self.probs = (post / s) if s > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        return self.regime

    @property
    def regime(self) -> str:
        return REGIMES[int(np.argmax(self.probs))]

    @property
    def confidence(self) -> float:
        return float(np.max(self.probs))

    def coupled_ball_target_world(self, t_s: float) -> Optional[np.ndarray]:
        """When in ``dribble`` or ``trap`` with an active agent, predict 3D ball world pose from the agent."""
        if self.agent_pos is None or (t_s - self.agent_last_t) > 0.65:
            return None
        r = self.regime
        if r == 'trap':
            # Pinned under stationary foot!
            return self.agent_pos + self.ball_agent_offset
        if r == 'dribble':
            dt = max(0.0, min(0.25, t_s - self.agent_last_t))
            return self.agent_pos + self.agent_vel * dt + self.ball_agent_offset
        return None

    def best_pass_target_world(self, origin_world: np.ndarray, t_s: float) -> Optional[np.ndarray]:
        """Return the highest-priority 3D pass/shoot target (other robot / goalpost) if fresh."""
        best_p = None
        best_score = -1e9
        agent_v = self.agent_vel
        v_norm = float(np.linalg.norm(agent_v[:2]))
        for kind, pos_w, ts in self.pass_targets_world:
            if (t_s - ts) > 2.0:
                continue
            vec = pos_w - origin_world
            dist = float(np.linalg.norm(vec[:2]))
            if dist < 0.6 or dist > 6.0:
                continue
            align = 0.0
            if v_norm > 0.12:
                align = float(np.dot(vec[:2], agent_v[:2]) / (dist * v_norm))
            bonus = 0.25 if kind == 'robot' else 0.10
            sc = align + bonus - 0.08 * dist
            if sc > best_score:
                best_score = sc
                best_p = pos_w
        return best_p

    def to_dict(self, t_s: float) -> dict:
        fresh = self.agent_pos is not None and (t_s - self.agent_last_t) <= 0.65
        return {
            'regime': self.regime,
            'confidence': round(self.confidence, 2),
            'probs': {name: round(float(self.probs[i]), 2) for i, name in enumerate(REGIMES)},
            'agent_world': [round(float(v), 3) for v in self.agent_pos] if fresh else None,
            'agent_speed': round(float(np.linalg.norm(self.agent_vel)), 2) if fresh else 0.0,
            'occ_ratio': round(self.last_occ_ratio, 2),
            'contact_ratio': round(self.last_contact_ratio, 2),
        }
