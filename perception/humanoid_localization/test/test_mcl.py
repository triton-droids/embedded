import math

import numpy as np

from humanoid_localization.field_model import load_field
from humanoid_localization.field_sim import CameraModel, observe, odom_increment, waypoint_path
from humanoid_localization.mcl import FieldMcl, MclConfig, wrap

FIELD = load_field('kidsize')
ROUTE = [(-3.5, -2.0), (-0.5, -2.0), (-0.5, 1.5), (-3.0, 1.5), (-3.0, -1.0), (-1.0, 0.0)]


def run(mcl, poses, rng, cam=None, odom_noise=0.03, yaw_drift_per_step=0.0, scan=True,
        teleport=None, start=0):
    """Feed odometry (with noise and a one-way yaw drift) and observations; return errors per step."""
    cam = cam or CameraModel()
    errors = []
    for k in range(start + 1, len(poses)):
        prev, cur = poses[k - 1], poses[k]
        if teleport is not None and k == teleport[0]:
            cur = (cur[0] + teleport[1][0], cur[1] + teleport[1][1], cur[2])
            poses[k:] = [(p[0] + teleport[1][0], p[1] + teleport[1][1], p[2]) for p in poses[k:]]
            dx = dy = dyaw = 0.0   # VIO does not see the robot being carried
        else:
            dx, dy, dyaw = odom_increment(prev, cur)
            dx *= 1 + rng.normal(0, odom_noise)
            dy *= 1 + rng.normal(0, odom_noise)
            dyaw += yaw_drift_per_step
        mcl.predict(dx, dy, dyaw)
        head_yaw = math.radians(60) * math.sin(k * 0.08) if scan else 0.0
        mcl.update(observe(FIELD, cur, head_yaw, math.radians(30), cam, rng))
        e = mcl.estimate()
        errors.append((math.hypot(e.pose[0] - cur[0], e.pose[1] - cur[1]), abs(wrap(e.pose[2] - cur[2])), e.status))
    return errors


def test_tracks_known_start_with_yaw_drift():
    rng = np.random.default_rng(0)
    poses = waypoint_path(ROUTE)
    mcl = FieldMcl(FIELD, MclConfig(seed=1))
    mcl.initialize_pose(*poses[0])
    # 3 deg/min one-way heading drift at 15 Hz.
    errs = run(mcl, poses, rng, yaw_drift_per_step=math.radians(3) / 60 / 15)
    pos = np.array([e[0] for e in errs])
    yaw = np.array([e[1] for e in errs])
    assert np.percentile(pos, 95) < 0.25, np.percentile(pos, 95)
    assert pos[-1] < 0.25 and yaw.max() < math.radians(8)


def test_own_half_with_trusted_heading_avoids_mirror():
    rng = np.random.default_rng(2)
    poses = waypoint_path(ROUTE)
    mcl = FieldMcl(FIELD, MclConfig(seed=3))
    # Only "own half" and the heading are known (IMU yaw continuity from the start placement).
    x, y, yaw = poses[0]
    mcl.initialize_poses([(-2.25, 0.0, yaw, 1.5, math.radians(5))], uniform_fraction=0.3, region=(-4.5, 0.0))
    errs = run(mcl, poses, rng)
    pos = np.array([e[0] for e in errs])
    converged = int(np.argmax(pos < 0.3))
    assert pos[converged] < 0.3 and converged < 15 * 20, converged
    assert np.all(pos[converged + 30:] < 0.5)


def _global(pose, trust_yaw, seed):
    rng = np.random.default_rng(seed)
    mcl = FieldMcl(FIELD, MclConfig(num_particles=1000, seed=seed, trust_yaw=trust_yaw))
    if trust_yaw:   # Position unknown anywhere on the field, heading known.
        mcl.initialize_poses([(0.0, 0.0, pose[2], 5.0, math.radians(5))], uniform_fraction=0.0)
    else:
        mcl.initialize_uniform()
    for k in range(150):  # Standing still, scanning for 10 s.
        mcl.predict(0.0, 0.0, 0.0)
        mcl.update(observe(FIELD, pose, math.radians(70) * math.sin(k * 0.2), math.radians(30), CameraModel(), rng))
    return mcl.estimate().pose


def test_global_without_prior_lands_on_true_or_mirror():
    pose = (-2.0, 1.0, 0.3)
    mirror = (2.0, -1.0, 0.3 - math.pi)
    for seed in range(3):
        e = _global(pose, trust_yaw=False, seed=seed)
        err = min(math.hypot(e[0] - p[0], e[1] - p[1]) + abs(wrap(e[2] - p[2])) for p in (pose, mirror))
        assert err < 0.4, (seed, e)


def test_global_with_trusted_heading_picks_the_true_half():
    pose = (-2.0, 1.0, 0.3)
    for seed in range(3):
        e = _global(pose, trust_yaw=True, seed=seed)
        assert math.hypot(e[0] - pose[0], e[1] - pose[1]) < 0.3, (seed, e)


def test_recovers_from_kidnap():
    rng = np.random.default_rng(6)
    poses = waypoint_path(ROUTE + [(-3.5, -2.0), (-0.5, -2.0)])
    mcl = FieldMcl(FIELD, MclConfig(seed=7))
    mcl.initialize_pose(*poses[0])
    kidnap_at = 400
    errs = run(mcl, poses, rng, teleport=(kidnap_at, (2.0, 0.0)))
    pos = np.array([e[0] for e in errs])
    before = pos[kidnap_at - 50:kidnap_at - 2]
    after = pos[kidnap_at:]
    recovered = int(np.argmax(after < 0.3))
    assert before.max() < 0.3
    assert after[0] > 1.5 and after[recovered] < 0.3 and recovered < 15 * 15, recovered


def test_update_cost_is_small():
    import time
    rng = np.random.default_rng(8)
    mcl = FieldMcl(FIELD, MclConfig(seed=9))
    mcl.initialize_pose(-2.0, 0.0, 0.0)
    obs = observe(FIELD, (-2.0, 0.0, 0.0), 0.0, math.radians(30), CameraModel(miss_rate=0.0), rng)
    t0 = time.perf_counter()
    for _ in range(50):
        mcl.predict(0.01, 0.0, 0.0)
        mcl.update(obs)
        mcl.estimate()
    assert (time.perf_counter() - t0) / 50 < 0.05  # 20 Hz with plenty of margin on a desktop


def test_wrong_initial_heading_is_not_locked_in_by_resets():
    # Own-half prior centred on the wrong heading (touch-line reentry, -90 deg) while the robot
    # actually stands at a kickoff spot facing +x: resets must not keep the wrong yaw.
    rng = np.random.default_rng(5)
    poses = waypoint_path(ROUTE)
    mcl = FieldMcl(FIELD, MclConfig(seed=6))
    mcl.initialize_poses([(-3.0, 3.0, -math.pi / 2, 0.3, math.radians(10))], uniform_fraction=0.2,
                         region=(-5.0, 0.3))
    errs = run(mcl, poses, rng)
    pos = np.array([e[0] for e in errs])
    yaw = np.array([e[1] for e in errs])
    assert np.median(pos[-150:]) < 0.3, np.median(pos[-150:])
    assert np.median(yaw[-150:]) < math.radians(10)


def test_shifted_belief_recovers():
    rng = np.random.default_rng(7)
    poses = waypoint_path(ROUTE)
    mcl = FieldMcl(FIELD, MclConfig(seed=8))
    mcl.initialize_pose(*poses[0])
    run(mcl, poses[:200], rng)
    mcl.shift(2.0, 0.0)
    assert math.hypot(*(mcl.estimate().pose[:2] - np.array(poses[199][:2]))) > 1.5
    errs = run(mcl, poses, rng, start=199)
    pos = np.array([e[0] for e in errs])
    assert np.all(pos[15 * 10:] < 0.5), pos.max()


def test_kidnap_flags_uncertain_quickly():
    rng = np.random.default_rng(11)
    poses = waypoint_path(ROUTE + [(-3.5, -2.0), (-0.5, -2.0)])
    mcl = FieldMcl(FIELD, MclConfig(seed=12))
    mcl.initialize_pose(*poses[0])
    kidnap_at = 220
    errs = run(mcl, poses, rng, teleport=(kidnap_at, (2.0, 0.0)))
    # Must report 'uncertain' well within 1.5 s (22 frames at 15 Hz), instead of staying 'tracking' 3-4 s.
    post_statuses = [e[2] for e in errs[kidnap_at:kidnap_at + 22]]
    assert 'uncertain' in post_statuses, post_statuses
    assert errs[-1][2] == 'tracking'
