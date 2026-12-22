"""Monte Carlo localization on the soccer field: VIO increments as motion, landmarks as measurements. No ROS.

Particles are (x, y, yaw) in the field frame. Each step:

* ``predict``: apply the base's planar motion since the last step (from
  ``/localization/odom``, i.e. VIO position + IMU yaw), with noise proportional
  to the distance and the turn, plus extra noise when VIO had a gap.
* ``update``: each observation (class, range, bearing) is scored per particle
  against the nearest landmark of that class (data association by maximum
  likelihood, so no explicit association step), mixed with a uniform outlier
  term. Similar classes (L/T/X) can stand in for each other with a penalty.
* Augmented MCL (Thrun et al., Probabilistic Robotics, Table 8.3): short- and
  long-term averages of the observation likelihood decide how many particles to
  re-inject. Injected particles come from *sensor resetting*: an observation
  plus a landmark of the same class plus a heading gives a pose. While the
  heading is trusted (IMU yaw continuity, see the design doc) the heading is the
  current estimate; otherwise it is random. That keeps recovery inside the
  half-field symmetry: with a trusted heading the mirrored pose is never proposed.
* Field-line points (from segmentation) are scored against the line distance grid
  with per-point sigmas and tempered to ``line_eff_obs`` effective observations.
  They only reweight/resample: landmark evidence, ``w_slow``/``w_fast``, injection
  and ``last_observations`` come from landmarks alone, and once line updates
  arrive, 'tracking' also needs landmark evidence younger than
  ``landmark_tracking_timeout_s``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from .field_model import FieldModel, L_CROSS, T_CROSS, X_CROSS
from .feature_projection import Observation


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


@dataclass
class MclConfig:
    num_particles: int = 400
    # Motion noise (AMCL-style): rot<-rot, rot<-trans, trans<-trans, trans<-rot.
    odom_alpha: tuple = (0.05, 0.05, 0.10, 0.02)
    min_trans_sigma: float = 0.002     # per predict call, m
    min_rot_sigma: float = 0.0005      # per predict call, rad
    gap_speed_m_s: float = 0.4         # assumed max walking speed while VIO is missing
    gap_yaw_rate: float = 0.02         # rad/s heading uncertainty while VIO is missing
    p_outlier: float = 0.15
    confusion_weight: float = 0.1      # likelihood factor for a similar class (L/T/X)
    max_range_m: float = 5.0
    line_point_sigma: float = 0.08     # default per-point sigma when no per-point sigmas are given
    line_eff_obs: float = 3.0          # tempering: one frame of correlated line pixels counts as ~3 observations
    line_max_range_m: float = 3.5      # line points farther than this (level frame) are ignored
    landmark_tracking_timeout_s: float = 5.0  # with line updates, 'tracking' needs a landmark this recent (<=0: off)
    alpha_slow: float = 0.01
    alpha_fast: float = 0.2
    max_injection: float = 0.25        # max fraction of particles re-injected per resample
    injection_threshold: float = 0.5   # inject only when w_fast / w_slow below this
    free_yaw_after_s: float = 4.0      # after this long unexplained, resets also search other headings
    evidence_half_life_s: float = 3.0  # forgetting of the explained / total observation counts
    status_half_life_s: float = 0.75   # shorter window for fast 'uncertain' status reporting
    min_evidence: float = 5.0          # no injection with fewer (decayed) observations than this
    status_min_evidence: float = 3.0   # minimum short-window evidence before mismatch sets 'uncertain'
    jump_uncertain_m: float = 1.0      # pose jump above this latches 'uncertain' briefly
    jump_uncertain_s: float = 2.0
    match_threshold: float = 0.5       # inject when the explained fraction falls below this
    match_gate: float = 3.0            # Mahalanobis gate for "explained"
    resample_ess: float = 0.5          # resample when ESS < this * N
    roughen_xy: float = 0.01           # jitter after resampling
    roughen_yaw: float = 0.003
    trust_yaw: bool = True             # sensor resetting keeps the current heading
    reset_yaw_sigma: float = math.radians(5.0)
    reset_pos_sigma: float = 0.1
    cluster_radius: float = 0.6
    keep_track_ratio: float = 0.5      # keep reporting the previous cluster while its mass >= ratio * best
    cluster_yaw: float = math.radians(30.0)
    ambiguous_mass: float = 0.2
    region_margin: float = 1.3         # how far outside the lines particles may go (border strip 1 m)
    seed: int | None = None


CONFUSABLE = {L_CROSS: (T_CROSS,), T_CROSS: (L_CROSS, X_CROSS), X_CROSS: (T_CROSS,)}


@dataclass
class Estimate:
    pose: np.ndarray              # (x, y, yaw)
    covariance: np.ndarray        # 3x3
    cluster_mass: float           # weight inside the main cluster
    mirror_mass: float            # weight near the mirrored pose (-x, -y, yaw + pi)
    status: str                   # 'tracking', 'ambiguous' or 'uncertain'
    ess: float = 0.0
    extra: dict = field(default_factory=dict)


class FieldMcl:
    def __init__(self, field_model: FieldModel, config: MclConfig | None = None):
        self.field = field_model
        self.cfg = config or MclConfig()
        self.rng = np.random.default_rng(self.cfg.seed)
        n = self.cfg.num_particles
        self.particles = np.zeros((n, 3))
        self.log_w = np.full(n, -math.log(n))
        self.w_slow = self.w_fast = None
        self.last_observations: list[Observation] = []
        self.injected = 0
        self.updates = 0
        self.region = None          # None = whole field, else (x_min, x_max)
        self.ev_total = 0.0         # decayed number of observations
        self.fast_ev_total = 0.0    # short-window observation count for status
        self.lost_s = 0.0
        self.converged = False
        self.ev_explained = 0.0     # decayed number explained by the best particle
        self.fast_ev_explained = 0.0
        self._jump_uncertain_left_s = 0.0
        self._track = None          # last reported pose, moved with the odometry
        self.initialized = False
        # Field-line updates (segmentation). They reweight the particles but never feed the
        # landmark evidence / augmented-MCL averages, so they cannot trigger injection.
        self.line_updates = 0
        self.line_match_rate = 0.0  # decayed fraction of line points the best particle explains
        self.last_landmark_age_s = 0.0  # time accumulated by line-only updates since the last landmark update

    # -- initialization ------------------------------------------------------
    def _region_bounds(self, region):
        m = self.cfg.region_margin
        hl, hw = self.field.half_length + m, self.field.half_width + m
        x_min, x_max = (-hl, hl) if region is None else region
        return max(x_min, -hl), min(x_max, hl), -hw, hw

    def _uniform(self, n, region=None, yaw=None, yaw_sigma=None):
        x0, x1, y0, y1 = self._region_bounds(region)
        out = np.empty((n, 3))
        out[:, 0] = self.rng.uniform(x0, x1, n)
        out[:, 1] = self.rng.uniform(y0, y1, n)
        out[:, 2] = (self.rng.uniform(-np.pi, np.pi, n) if yaw is None
                     else yaw + self.rng.normal(0, yaw_sigma or self.cfg.reset_yaw_sigma, n))
        return out

    def initialize_poses(self, poses, uniform_fraction: float = 0.2, region=None):
        """poses: iterable of (x, y, yaw, sigma_xy, sigma_yaw). region: (x_min, x_max) or None."""
        poses = [tuple(p) for p in poses]
        n = self.cfg.num_particles
        n_uni = int(round(n * uniform_fraction)) if poses else n
        parts = [self._uniform(n_uni, region)] if n_uni else []
        n_rest = n - n_uni
        if poses and n_rest:
            idx = self.rng.integers(len(poses), size=n_rest)
            p = np.asarray([poses[i][:3] for i in idx], float)
            s = np.asarray([poses[i][3:5] if len(poses[i]) >= 5 else (0.2, 0.1) for i in idx], float)
            p[:, :2] += self.rng.normal(size=(n_rest, 2)) * s[:, :1]
            p[:, 2] += self.rng.normal(size=n_rest) * s[:, 1]
            parts.append(p)
        self.particles = np.concatenate(parts)
        self.particles[:, 2] = wrap(self.particles[:, 2])
        self.log_w = np.full(n, -math.log(n))
        self.region = region
        self.w_slow = self.w_fast = None
        self.ev_total = self.ev_explained = 0.0
        self.fast_ev_total = self.fast_ev_explained = 0.0
        self.last_landmark_age_s = 0.0
        self._jump_uncertain_left_s = 0.0
        self.lost_s = 0.0          # time the estimate has failed to explain the features
        self.converged = False     # reached 'tracking' since the last (re)initialisation
        self._track = None
        self.initialized = True

    def initialize_pose(self, x, y, yaw, sigma_xy=0.05, sigma_yaw=math.radians(2.0)):
        self.initialize_poses([(x, y, yaw, sigma_xy, sigma_yaw)], uniform_fraction=0.0)

    def initialize_uniform(self, region=None):
        self.initialize_poses([], region=region)

    # -- motion --------------------------------------------------------------
    def predict(self, dx: float, dy: float, dyaw: float, gap_s: float = 0.0):
        """Base motion (dx, dy in the previous base frame, dyaw) since the last call."""
        a1, a2, a3, a4 = self.cfg.odom_alpha
        n = len(self.particles)
        trans = math.hypot(dx, dy)
        s_t = a3 * trans + a4 * abs(dyaw) + self.cfg.min_trans_sigma + self.cfg.gap_speed_m_s * gap_s
        s_r = a1 * abs(dyaw) + a2 * trans + self.cfg.min_rot_sigma + self.cfg.gap_yaw_rate * gap_s
        ndx = dx + self.rng.normal(0, s_t, n)
        ndy = dy + self.rng.normal(0, s_t, n)
        ndyaw = dyaw + self.rng.normal(0, s_r, n)
        if self._track is not None:
            c0, s0 = math.cos(self._track[2]), math.sin(self._track[2])
            self._track = np.array([self._track[0] + c0 * dx - s0 * dy, self._track[1] + s0 * dx + c0 * dy,
                                    float(wrap(self._track[2] + dyaw))])
        c, s = np.cos(self.particles[:, 2]), np.sin(self.particles[:, 2])
        self.particles[:, 0] += c * ndx - s * ndy
        self.particles[:, 1] += s * ndx + c * ndy
        self.particles[:, 2] = wrap(self.particles[:, 2] + ndyaw)

    # -- measurement ---------------------------------------------------------
    def _class_loglik(self, cls, obs: Observation, c, s):
        """Per-particle log-likelihood of obs against the landmarks of class cls, or None."""
        lm = self.field.landmarks.get(cls)
        if lm is None or len(lm) == 0:
            return None
        dxw = lm[None, :, 0] - self.particles[:, None, 0]
        dyw = lm[None, :, 1] - self.particles[:, None, 1]
        lx = c[:, None] * dxw + s[:, None] * dyw            # landmark in particle frame
        ly = -s[:, None] * dxw + c[:, None] * dyw
        r = np.hypot(lx, ly)
        b = np.arctan2(ly, lx)
        sr = obs.sigma_range
        sb = obs.sigma_bearing
        ll = (-0.5 * ((r - obs.range_m) / sr) ** 2 - 0.5 * (wrap(b - obs.bearing) / sb) ** 2
              - math.log(2 * math.pi * sr * sb))
        return ll.max(axis=1)

    def observation_loglik(self, obs: Observation) -> np.ndarray:
        c, s = np.cos(self.particles[:, 2]), np.sin(self.particles[:, 2])
        best = self._class_loglik(obs.cls, obs, c, s)
        for other in CONFUSABLE.get(obs.cls, ()):
            alt = self._class_loglik(other, obs, c, s)
            if alt is not None:
                alt = alt + math.log(self.cfg.confusion_weight)
                best = alt if best is None else np.maximum(best, alt)
        # Uniform outlier density over the sensed disc (range x bearing).
        log_out = math.log(self.cfg.p_outlier / (self.cfg.max_range_m * 2 * math.pi))
        if best is None:
            return np.full(len(self.particles), log_out)
        return np.logaddexp(math.log(1 - self.cfg.p_outlier) + best, log_out)

    def _line_sigmas(self, sigmas, k: int) -> np.ndarray:
        """Per-point sigmas (K,), defaulting to cfg.line_point_sigma; a scalar is broadcast."""
        if sigmas is None:
            return np.full(k, float(self.cfg.line_point_sigma))
        sig = np.asarray(sigmas, float).reshape(-1)
        if sig.size == 1:
            sig = np.full(k, float(sig[0]))
        if sig.size != k:
            raise ValueError(f'line sigmas: expected {k} values, got {sig.size}')
        return np.maximum(sig, 1e-3)

    def _line_distances(self, poses: np.ndarray, pts: np.ndarray) -> np.ndarray:
        """Distance (M, K) from each level-frame point placed at each pose to the nearest field line."""
        c, s = np.cos(poses[:, 2]), np.sin(poses[:, 2])
        wx = poses[:, None, 0] + c[:, None] * pts[None, :, 0] - s[:, None] * pts[None, :, 1]
        wy = poses[:, None, 1] + s[:, None] * pts[None, :, 0] + c[:, None] * pts[None, :, 1]
        return self.field.line_distance_lookup(np.stack([wx, wy], axis=-1))

    def line_points_loglik(self, points_level: np.ndarray, sigmas=None) -> np.ndarray:
        """Field-line points (K, 2) in the level frame, scored with the line distance grid.

        Each point is a Gaussian inlier (per-point sigma_i) mixed with a uniform outlier. The
        pixels of one line are strongly correlated (same pitch error, same segmentation blob), so
        the sum is tempered to min(K, line_eff_obs) effective observations. Returns (N,).
        """
        pts = np.asarray(points_level, float).reshape(-1, 2)
        k = len(pts)
        if k == 0:
            return np.zeros(len(self.particles))
        sig = self._line_sigmas(sigmas, k)
        d = self._line_distances(self.particles, pts)
        inl = -0.5 * (d / sig[None, :]) ** 2 - np.log(math.sqrt(2 * math.pi) * sig)[None, :]
        out = math.log(self.cfg.p_outlier / 2.0)  # uniform over ~2 m of lateral offset
        point_ll = np.logaddexp(math.log(1 - self.cfg.p_outlier) + inl, out)
        beta = min(k, self.cfg.line_eff_obs) / float(k)
        return beta * point_ll.sum(axis=1)

    def line_explained_fraction(self, particle_idx: int, points_level: np.ndarray, sigmas=None) -> float:
        """Fraction of the line points within 2 sigma_i of a field line under one particle."""
        pts = np.asarray(points_level, float).reshape(-1, 2)
        if len(pts) == 0:
            return 0.0
        sig = self._line_sigmas(sigmas, len(pts))
        d = self._line_distances(self.particles[particle_idx:particle_idx + 1], pts)[0]
        return float(np.mean(d <= 2.0 * sig))

    def _filter_line_points(self, line_points, line_sigmas):
        """Drop points beyond line_max_range_m; returns (pts (K, 2), sigmas (K,)) or (None, None)."""
        if line_points is None:
            return None, None
        pts = np.asarray(line_points, float).reshape(-1, 2)
        if len(pts) == 0:
            return None, None
        sig = self._line_sigmas(line_sigmas, len(pts))
        ok = np.all(np.isfinite(pts), axis=1) & np.isfinite(sig)
        if self.cfg.line_max_range_m > 0:
            ok &= np.hypot(pts[:, 0], pts[:, 1]) <= self.cfg.line_max_range_m
        if not ok.any():
            return None, None
        return pts[ok], sig[ok]

    def _apply_line_stats(self, best: int, pts: np.ndarray, sig: np.ndarray, dt: float):
        frac = self.line_explained_fraction(best, pts, sig)
        if self.line_updates == 0:
            self.line_match_rate = frac
        else:
            a = 1.0 - 0.5 ** (max(dt, 0.0) / self.cfg.status_half_life_s)
            self.line_match_rate += a * (frac - self.line_match_rate)
        self.line_updates += 1

    @property
    def match_rate(self) -> float:
        """Fraction of recent observations the best particle explains (prior: one explained)."""
        return (self.ev_explained + 1.0) / (self.ev_total + 1.0)

    @property
    def fast_match_rate(self) -> float:
        """Short-window explained fraction for fast 'uncertain' detection."""
        return (self.fast_ev_explained + 1.0) / (self.fast_ev_total + 1.0)

    def update(self, observations, line_points=None, dt: float = 1 / 15, line_sigmas=None) -> float:
        """Weight the particles by the observations. dt: time since the previous update.

        observations: landmark Observations. line_points: optional (K, 2) field-line points in
        the level frame with optional per-point line_sigmas (K,). Landmarks alone drive the
        evidence counts, the augmented-MCL averages and injection; line points only reweight
        (and, in a line-only update, resample without injection).

        Returns the mean per-landmark-observation likelihood ratio (NaN without landmarks)."""
        observations = list(observations)
        pts, sig = self._filter_line_points(line_points, line_sigmas)
        if not observations and pts is None:
            return float('nan')
        dt = max(dt, 0.0)
        self._jump_uncertain_left_s = max(0.0, self._jump_uncertain_left_s - dt)
        best = int(np.argmax(self.log_w))
        inside = self.field.inside(self.particles[:, :2], self.cfg.region_margin)
        if not observations:
            return self._line_only_update(pts, sig, best, inside, dt)

        # Keep the observations for sensor resetting only when there are some: a line-only
        # update must not leave sensor_reset_poses() with nothing but uniform scatter.
        self.last_observations = observations
        # Evidence decays over the time since the previous *landmark* update, which includes
        # the line-only updates in between (they share the caller's dt clock).
        elapsed = dt + self.last_landmark_age_s
        self.last_landmark_age_s = 0.0
        ll_lm = np.zeros(len(self.particles))
        explained = 0
        for obs in observations:
            ll_lm += self.observation_loglik(obs)
            explained += self._explains(best, obs)
        decay = 0.5 ** (elapsed / self.cfg.evidence_half_life_s)
        self.ev_total = self.ev_total * decay + len(observations)
        self.ev_explained = self.ev_explained * decay + explained
        fast_decay = 0.5 ** (elapsed / self.cfg.status_half_life_s)
        self.fast_ev_total = self.fast_ev_total * fast_decay + len(observations)
        self.fast_ev_explained = self.fast_ev_explained * fast_decay + explained
        if self.injection_fraction() > 0.0:
            self.lost_s += elapsed
        else:
            self.lost_s = 0.0
        # Particles outside the allowed area are impossible.
        ll_lm = np.where(inside, ll_lm, ll_lm - 50.0)
        ll = ll_lm
        if pts is not None:
            ll = ll + self.line_points_loglik(pts, sig)
            self._apply_line_stats(best, pts, sig, dt)
        self.log_w = self.log_w + ll
        self.log_w -= np.logaddexp.reduce(self.log_w)
        # Augmented MCL averages: per-observation geometric mean relative to the outlier level,
        # from the landmark likelihood only (line likelihoods live on a different scale).
        log_out = math.log(self.cfg.p_outlier / (self.cfg.max_range_m * 2 * math.pi))
        w_avg = float(np.mean(np.exp(np.clip(ll_lm / len(observations) - log_out, -30, 30))))
        if self.w_slow is None:
            self.w_slow = self.w_fast = w_avg
        else:
            self.w_slow += self.cfg.alpha_slow * (w_avg - self.w_slow)
            self.w_fast += self.cfg.alpha_fast * (w_avg - self.w_fast)
        self.updates += 1
        if (self.ess() < self.cfg.resample_ess * len(self.particles)
                or self.injection_fraction() > 0.0):
            self.resample()
        return w_avg

    def _line_only_update(self, pts, sig, best, inside, dt) -> float:
        """Reweight by field lines only; never touches landmark evidence, w_slow/w_fast or injection."""
        self.last_landmark_age_s += dt
        ll = self.line_points_loglik(pts, sig)
        ll = np.where(inside, ll, ll - 50.0)
        self.log_w = self.log_w + ll
        self.log_w -= np.logaddexp.reduce(self.log_w)
        self._apply_line_stats(best, pts, sig, dt)
        self.updates += 1
        if self.ess() < self.cfg.resample_ess * len(self.particles):
            self.resample(allow_injection=False)
        return float('nan')

    def _landmark_evidence_ok(self) -> bool:
        """'tracking' needs recent landmark evidence once field-line updates are arriving."""
        if self.cfg.landmark_tracking_timeout_s <= 0 or self.line_updates == 0:
            return True
        return (self.ev_total >= self.cfg.min_evidence
                and self.last_landmark_age_s <= self.cfg.landmark_tracking_timeout_s)

    def _explains(self, i: int, obs: Observation) -> bool:
        x, y, th = self.particles[i]
        g = self.cfg.match_gate
        for cls in (obs.cls,) + CONFUSABLE.get(obs.cls, ()):
            lm = self.field.landmarks.get(cls)
            if lm is None or not len(lm):
                continue
            dx, dy = lm[:, 0] - x, lm[:, 1] - y
            r = np.hypot(dx, dy)
            b = wrap(np.arctan2(dy, dx) - th - obs.bearing)
            m = ((r - obs.range_m) / obs.sigma_range) ** 2 + (b / obs.sigma_bearing) ** 2
            if m.min() < g * g:
                return True
        return False

    # -- resampling and injection --------------------------------------------
    def ess(self) -> float:
        return float(1.0 / np.exp(np.logaddexp.reduce(2 * self.log_w)))

    def injection_fraction(self) -> float:
        if self.ev_total < self.cfg.min_evidence:
            return 0.0  # Too few recent observations to call the estimate wrong (dribbling, false positives).
        # The augmented-MCL ratio w_fast / w_slow alone fires while tracking well: the likelihood
        # level swings with the number, class and range of the observations. So injection needs
        # the best particle to fail to explain most recent observations; the ratio only scales it.
        if self.match_rate >= self.cfg.match_threshold:
            return 0.0
        frac = 1.0 - self.match_rate / self.cfg.match_threshold
        if self.w_slow and self.w_fast < self.cfg.injection_threshold * self.w_slow:
            frac = max(frac, 1.0 - self.w_fast / (self.cfg.injection_threshold * self.w_slow))
        return min(self.cfg.max_injection, frac)

    def sensor_reset_poses(self, n: int, yaw=None) -> np.ndarray:
        """Poses implied by the last observations: landmark - R(yaw) * observation."""
        obs = [o for o in self.last_observations if o.cls in self.field.landmarks]
        if not obs:
            return self._uniform(n, self.region, yaw=yaw)
        out = np.empty((n, 3))
        for i in range(n):
            o = obs[self.rng.integers(len(obs))]
            lm = self.field.landmarks[o.cls]
            lx, ly = lm[self.rng.integers(len(lm))]
            th = (self.rng.uniform(-np.pi, np.pi) if yaw is None
                  else yaw + self.rng.normal(0, self.cfg.reset_yaw_sigma))
            r = o.range_m + self.rng.normal(0, o.sigma_range)
            b = o.bearing + self.rng.normal(0, o.sigma_bearing)
            out[i] = (lx - r * math.cos(th + b) + self.rng.normal(0, self.cfg.reset_pos_sigma),
                      ly - r * math.sin(th + b) + self.rng.normal(0, self.cfg.reset_pos_sigma), th)
        if self.region is not None:  # Keep resets inside the allowed half (e.g. own half after a pickup).
            x0, x1, _, _ = self._region_bounds(self.region)
            bad = (out[:, 0] < x0) | (out[:, 0] > x1)
            out[bad] = self._uniform(int(bad.sum()), self.region, yaw=yaw)
        return out

    def resample(self, allow_injection: bool = True):
        n = len(self.particles)
        w = np.exp(self.log_w)
        w /= w.sum()
        n_inject = int(round(self.injection_fraction() * n)) if allow_injection else 0
        keep = n - n_inject
        positions = (self.rng.random() + np.arange(keep)) / keep
        idx = np.minimum(np.searchsorted(np.cumsum(w), positions), n - 1)
        new = self.particles[idx].copy()
        new[:, :2] += self.rng.normal(0, self.cfg.roughen_xy, (keep, 2))
        new[:, 2] += self.rng.normal(0, self.cfg.roughen_yaw, keep)
        if n_inject:
            # Resets keep the current heading (IMU continuity) while it is trustworthy. Before the
            # first convergence, or after failing to explain the features for a while, the heading
            # may be the wrong part, so half of the resets search all headings.
            lost = not self.converged or self.lost_s > self.cfg.free_yaw_after_s
            n_keep = (n_inject // 2 if lost else n_inject) if self.cfg.trust_yaw else 0
            cur_yaw = self.estimate(update_state=False).pose[2]
            new = np.concatenate([new, self.sensor_reset_poses(n_keep, cur_yaw),
                                  self.sensor_reset_poses(n_inject - n_keep, None)])
        new[:, 2] = wrap(new[:, 2])
        self.particles = new
        self.log_w = np.full(n, -math.log(n))
        self.injected += n_inject

    def shift(self, dx: float, dy: float, dyaw: float = 0.0):
        """TEST: move every particle (and the reported track) by (dx, dy, dyaw) in the field
        frame, as if the robot had been carried away without the filter being told."""
        self.particles[:, :2] += (dx, dy)
        self.particles[:, 2] = wrap(self.particles[:, 2] + dyaw)
        if self._track is not None:
            self._track = self._track + np.array([dx, dy, 0.0])
            self._track[2] = wrap(self._track[2] + dyaw)

    def leave_region(self):
        """Stop restricting resets to a region (after the pose has converged)."""
        self.region = None

    # -- estimate ------------------------------------------------------------
    def estimate(self, update_state: bool = True) -> Estimate:
        w = np.exp(self.log_w - self.log_w.max())
        w /= w.sum()
        p = self.particles
        # Mode: the particle with the most weight within the cluster radius (on a subsample).
        cand = np.argsort(w)[-min(len(w), 60):]
        dxy = np.hypot(p[cand, None, 0] - p[None, :, 0], p[cand, None, 1] - p[None, :, 1])
        dth = np.abs(wrap(p[cand, None, 2] - p[None, :, 2]))
        near = (dxy < self.cfg.cluster_radius) & (dth < self.cfg.cluster_yaw)
        mass = near @ w
        pick = int(np.argmax(mass))
        if self._track is not None:
            t = self._track
            tnear = ((np.hypot(p[:, 0] - t[0], p[:, 1] - t[1]) < self.cfg.cluster_radius)
                     & (np.abs(wrap(p[:, 2] - t[2])) < self.cfg.cluster_yaw))
            t_mass = float(w[tnear].sum())
            if t_mass >= self.cfg.keep_track_ratio * float(mass[pick]) and t_mass > 0:
                # Stay on the reported cluster unless another one clearly dominates.
                sub = np.nonzero(tnear)[0]
                best_i = sub[int(np.argmax(w[sub]))]
                d_xy = np.hypot(p[best_i, 0] - p[:, 0], p[best_i, 1] - p[:, 1])
                sel_t = (d_xy < self.cfg.cluster_radius) & (np.abs(wrap(p[best_i, 2] - p[:, 2])) < self.cfg.cluster_yaw)
                if w[sel_t].sum() > 0:
                    near = np.vstack([near, sel_t])
                    mass = np.append(mass, float(w[sel_t].sum()))
                    cand = np.append(cand, best_i)
                    pick = len(cand) - 1
        best = cand[pick]
        sel = near[pick]
        ws = w[sel] / w[sel].sum()
        ref = p[best, 2]
        rel = wrap(p[sel, 2] - ref)
        mean = np.array([ws @ p[sel, 0], ws @ p[sel, 1], float(wrap(ref + ws @ rel))])
        diff = np.stack([p[sel, 0] - mean[0], p[sel, 1] - mean[1], wrap(p[sel, 2] - mean[2])], 1)
        cov = (diff * ws[:, None]).T @ diff + np.diag([1e-4, 1e-4, 1e-5])
        mirror = np.array([-mean[0], -mean[1], wrap(mean[2] + np.pi)])
        m_near = ((np.hypot(p[:, 0] - mirror[0], p[:, 1] - mirror[1]) < 1.0)
                  & (np.abs(wrap(p[:, 2] - mirror[2])) < self.cfg.cluster_yaw))
        cluster_mass, mirror_mass = float(mass[pick]), float(w[m_near].sum())
        long_mismatch = self.ev_total >= self.cfg.min_evidence and self.match_rate < self.cfg.match_threshold
        # Line-only evidence can snap the cluster onto a parallel line, so with line updates
        # a stable cluster also needs recent landmark evidence (no-op without line updates).
        stable_cluster = (
            mirror_mass <= self.cfg.ambiguous_mass
            and cluster_mass >= 0.5
            and max(cov[0, 0], cov[1, 1]) <= 0.25
            and not long_mismatch
            and self._landmark_evidence_ok()
        )
        if update_state:
            prev_track = self._track
            if (self.converged and prev_track is not None
                    and math.hypot(float(mean[0] - prev_track[0]), float(mean[1] - prev_track[1]))
                    >= self.cfg.jump_uncertain_m):
                self._jump_uncertain_left_s = self.cfg.jump_uncertain_s
            self._track = mean.copy()
            if stable_cluster:
                self.converged = True
        fast_mismatch = (
            self.fast_ev_total >= self.cfg.status_min_evidence
            and self.fast_match_rate < self.cfg.match_threshold
        )
        if mirror_mass > self.cfg.ambiguous_mass:
            status = 'ambiguous'
        elif (not stable_cluster
              or self._jump_uncertain_left_s > 0.0
              or self.injection_fraction() > 0.0
              or fast_mismatch):
            status = 'uncertain'
        else:
            status = 'tracking'
        return Estimate(mean, cov, cluster_mass, mirror_mass, status, self.ess())
