from pathlib import Path
import sys

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS.parent))
import rl_mirror  # noqa: E402
from walking_controller.getup_policy import frame  # noqa: E402

ARMS = ['shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow']
LEGS = ['hip1', 'hip2', 'thigh', 'knee', 'ankle']
NAMES = ([f'left_{j}_joint' for j in ARMS] + [f'right_{j}_joint' for j in ARMS]
         + [f'left_{j}_joint' for j in LEGS] + [f'right_{j}_joint' for j in LEGS])


def test_involution():
    m = rl_mirror.obs_map(NAMES, 5, 5)
    x = np.random.default_rng(0).normal(size=(3, 5 * 42 + 18 + 5))
    assert len(m[0]) == x.shape[1]
    np.testing.assert_allclose(rl_mirror.apply(rl_mirror.apply(x, m), m), x)
    a = rl_mirror.joint_map(NAMES)
    np.testing.assert_allclose(rl_mirror.apply(rl_mirror.apply(x[:, :18], a), a), x[:, :18])


def test_frame_of_mirrored_state():
    """frame() of the physically mirrored base and joints equals the mirrored frame."""
    rng = np.random.default_rng(1)
    q_nom = np.zeros(18)
    q_nom[[8, 13]], q_nom[[11, 16]], q_nom[[12, 17]] = 0.25, -0.9, 0.45
    j_idx, j_sign = rl_mirror.joint_map(NAMES)
    for _ in range(5):
        quat = rng.normal(size=4)
        quat /= np.linalg.norm(quat)
        ang, q, dq = rng.normal(size=3), q_nom + rng.normal(size=18) * 0.3, rng.normal(size=18)
        qm, dqm = np.empty(18), np.empty(18)
        qm[j_idx], dqm[j_idx] = j_sign * q, j_sign * dq
        mirrored = frame(ang * [1, -1, -1], quat * [1, 1, -1, -1], qm, dqm, q_nom)
        idx, sgn = rl_mirror.obs_map(NAMES, 1, 0)
        expected = rl_mirror.apply(frame(ang, quat, q, dq, q_nom), (idx[:42], sgn[:42]))
        np.testing.assert_allclose(mirrored, expected, atol=1e-12)


def test_model_axes_and_kinematics():
    """The joint map matches the robot model: partner axes mirror onto each other and the soles mirror."""
    pytest.importorskip('mujoco')
    import mujoco
    from rl_env import TaskEnv
    env = TaskEnv(1, 0, 'walk', {}, False, pool=1)
    s = env.sims[0]
    m, d = s.model, s.data
    idx, sign = rl_mirror.joint_map(env.names)
    np.testing.assert_allclose(env.q_nom[idx] * sign, env.q_nom)
    M = np.diag([-1.0, 1.0, 1.0])
    mujoco.mj_resetData(m, d)
    d.qpos[s.qpos] = env.q_nom
    mujoco.mj_kinematics(m, d)
    adr = list(m.jnt_qposadr)
    axes = np.array([d.xaxis[adr.index(a)] for a in s.qpos])
    np.testing.assert_allclose(np.einsum('ij,ij->i', -axes @ M, axes[idx]), sign, atol=1e-3)   # CAD axes ~1.6 deg off
    rng = np.random.default_rng(0)
    for _ in range(10):
        q = env.q_nom + rng.uniform(-0.4, 0.4, 18)
        qm = np.empty(18)
        qm[idx] = sign * q
        d.qpos[s.qpos] = q
        mujoco.mj_kinematics(m, d)
        a = d.site_xpos[env.sole_sites[0]] - d.xpos[1]
        d.qpos[s.qpos] = qm
        mujoco.mj_kinematics(m, d)
        b = d.site_xpos[env.sole_sites[0]] - d.xpos[1]
        assert np.abs(b[[1, 0]] - a @ M).max() < 0.02   # the CAD legs differ by ~1 cm
