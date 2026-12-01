import numpy as np
import pytest

from walking_controller.getup_policy import GetUpPolicy, frame, observation, quat_rotate_inverse


def test_gravity_in_body_frame():
    upright = frame(np.zeros(3), [1, 0, 0, 0], np.zeros(2), np.zeros(2), np.zeros(2))
    np.testing.assert_allclose(upright[3:6], [0, 0, -1], atol=1e-12)
    # Lying on the back: pitched 90 degrees about y, gravity along body +x... or -x.
    s = np.sqrt(0.5)
    pitched = quat_rotate_inverse([s, 0, s, 0], [0, 0, -1])
    np.testing.assert_allclose(np.abs(pitched), [1, 0, 0], atol=1e-12)


def test_policy_step_layout(tmp_path):
    n, history = 2, 3
    obs = history * (6 + 2 * n) + n + 1
    path = tmp_path / 'p.npz'
    np.savez(path, obs_mean=np.zeros(obs), obs_std=np.ones(obs), layers=2,
             w0=np.ones((4, obs)) * 0.01, b0=np.zeros(4), w1=np.ones((n, 4)), b1=np.zeros(n),
             q_nominal=np.array([0.1, -0.2]), scale=0.5, history=history, time_input=True,
             joint_names=np.array(['a', 'b']))
    policy = GetUpPolicy(path)
    f = frame(np.zeros(3), [1, 0, 0, 0], [0.1, -0.2], np.zeros(n), policy.q_nominal)
    action, target = policy.step(f, 3.0)
    expected = policy(observation([f] * history, np.zeros(n), 3.0))
    np.testing.assert_allclose(action, expected)
    np.testing.assert_allclose(target, policy.q_nominal + 0.5 * action)
    np.testing.assert_allclose(policy.prev, action)
    policy.reset()
    assert policy.frames is None and not policy.prev.any()


def _walk_policy(tmp_path, n=18, history=2):
    obs = history * (6 + 2 * n) + n + 3
    path = tmp_path / 'walk.npz'
    np.savez(path, obs_mean=np.zeros(obs), obs_std=np.ones(obs), layers=1, w0=np.zeros((n, obs)), b0=np.zeros(n),
             q_nominal=np.linspace(-0.1, 0.1, n), scale=1.0, history=history, command_dim=3, task='walk',
             joint_names=np.array([f'j{i}' for i in range(n)]))
    return path


def test_policy_walk_controller(tmp_path):
    from walking_controller.policy_walk import PolicyWalkController
    path = _walk_policy(tmp_path)
    names = [f'j{i}' for i in range(18)]
    c = PolicyWalkController(path, names, np.full(18, 50.0), np.full(18, 1.0), np.full(18, -1.0), np.full(18, 1.0))
    c.set_velocity(1.0, 0.1)
    np.testing.assert_allclose(c.command, [0.3, 0.0, 0.1])          # clipped to max_speed
    c.measured = ([1, 0, 0, 0], [0, 0, 0], c.q_nominal, np.zeros(18))
    held = c.step(0.0, None, None, None, base_held=True)
    np.testing.assert_allclose(held.q_ref, c.q_nominal)              # gantry: hold the stance
    cmd = c.step(0.1, None, None, None, base_held=False)
    np.testing.assert_allclose(cmd.q_ref, c.q_nominal)               # zero network -> stance
    assert c.phase == 'active'
    c.measured = ([0.8, 0.6, 0, 0], [0, 0, 0], c.q_nominal, np.zeros(18))
    assert c.step(0.2, None, None, None, base_held=False) is None and 'tilt' in c.fault


def test_policy_walk_controller_rejects_recovery_policies(tmp_path):
    from walking_controller.policy_walk import PolicyWalkController
    path = tmp_path / 'p.npz'
    n, obs = 18, 2 * (6 + 36) + 18
    np.savez(path, obs_mean=np.zeros(obs), obs_std=np.ones(obs), layers=1, w0=np.zeros((n, obs)), b0=np.zeros(n),
             q_nominal=np.zeros(n), scale=1.0, history=2, joint_names=np.array([f'j{i}' for i in range(n)]))
    with pytest.raises(ValueError):
        PolicyWalkController(path, [f'j{i}' for i in range(n)], np.ones(n), np.ones(n), -np.ones(n), np.ones(n))


def _walk_policy5(tmp_path, n=18, history=2):
    obs = history * (6 + 2 * n) + n + 5
    path = tmp_path / 'walk5.npz'
    np.savez(path, obs_mean=np.zeros(obs), obs_std=np.ones(obs), layers=1, w0=np.zeros((n, obs)), b0=np.zeros(n),
             q_nominal=np.zeros(n), scale=1.0, history=history, command_dim=5, task='walk',
             joint_names=np.array([f'j{i}' for i in range(n)]))
    return path


def test_policy_walk_gait_clock(tmp_path):
    from walking_controller.policy_walk import PolicyWalkController
    names = [f'j{i}' for i in range(18)]
    c = PolicyWalkController(_walk_policy5(tmp_path), names, np.full(18, 50.0), np.ones(18), -np.ones(18),
                             np.ones(18), period=1.0)
    c.measured = ([1, 0, 0, 0], [0, 0, 0], np.zeros(18), np.zeros(18))
    c.set_velocity(0.1, 0.0)
    c.step(0.0, None, None, None, base_held=False)
    assert c.gait_phase == 0.0
    np.testing.assert_allclose(c._policy_command(0.25), [0.1, 0, 0, 1.0, 0.0], atol=1e-9)  # phase 0.25
    assert abs(c.gait_phase - 0.25) < 1e-9
    c.set_velocity(0.0, 0.0)
    np.testing.assert_allclose(c._policy_command(0.5), np.zeros(5))
    assert c.gait_phase == 0.0                                     # zero command resets the clock


def test_symmetric_mirror_inference(tmp_path):
    """Policies carrying mirror maps average network output with its left-right reflection."""
    from walking_controller.getup_policy import GetUpPolicy
    p = _walk_policy5(tmp_path, n=18, history=2)
    z = dict(np.load(p))
    obs_dim, hidden = z['w0'].shape[1], len(z['b0'])
    z['w0'] = np.linspace(-0.2, 0.3, hidden * obs_dim, dtype=np.float32).reshape(hidden, obs_dim)
    z['w1'] = np.arange(18 * hidden, dtype=np.float32).reshape(18, hidden) * 0.01
    z['mirror_obs_index'] = np.arange(obs_dim)[::-1]
    z['mirror_obs_sign'] = np.ones(obs_dim, dtype=np.float32)
    z['mirror_act_index'] = np.arange(18)[::-1]
    z['mirror_act_sign'] = -np.ones(18, dtype=np.float32)
    sym_path = tmp_path / 'sym.npz'
    np.savez(sym_path, **z)
    pol = GetUpPolicy(sym_path)
    obs = np.linspace(-0.5, 0.5, obs_dim, dtype=np.float32)
    out = pol(obs)
    out_m = pol(obs[z['mirror_obs_index']] * z['mirror_obs_sign'])
    np.testing.assert_allclose(out, out_m[z['mirror_act_index']] * z['mirror_act_sign'], atol=1e-6)


def test_mjcf_joint_limits(tmp_path):
    """MJCF joints without a range attribute are locked at 0, while ankle limits intersect registry bounds."""
    from types import SimpleNamespace
    from walking_controller.node import _mjcf_joint_limits
    mjcf = tmp_path / 'sim.xml'
    mjcf.write_text('<mujoco><worldbody>'
                    '<joint name="left_shoulder_pitch_joint"/>'
                    '<joint name="left_ankle_joint" range="-2.0 1.6"/>'
                    '</worldbody></mujoco>')
    limits = SimpleNamespace(lower=np.array([-3.14, -1.1]), upper=np.array([3.14, 1.3]))
    lo, hi = _mjcf_joint_limits(str(mjcf), ['left_shoulder_pitch_joint', 'left_ankle_joint'], limits)
    np.testing.assert_allclose(lo, [0.0, -1.1])
    np.testing.assert_allclose(hi, [0.0, 1.3])


def test_export_policy_onnx_matches_numpy(tmp_path):
    """ONNX export (both plain and --symmetric) matches GetUpPolicy.__call__."""
    ort = pytest.importorskip('onnxruntime')
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
    from export_policy_onnx import export_npz_to_onnx
    from walking_controller.getup_policy import GetUpPolicy

    base_npz = _walk_policy5(tmp_path, n=18, history=2)
    z = dict(np.load(base_npz))
    obs_dim, hidden = z['w0'].shape[1], len(z['b0'])
    z['w0'] = np.linspace(-0.2, 0.3, hidden * obs_dim, dtype=np.float32).reshape(hidden, obs_dim)
    z['w1'] = np.arange(18 * hidden, dtype=np.float32).reshape(18, hidden) * 0.01
    plain_npz = tmp_path / 'plain.npz'
    np.savez(plain_npz, **z)

    z['mirror_obs_index'] = np.arange(obs_dim)[::-1]
    z['mirror_obs_sign'] = np.ones(obs_dim, dtype=np.float32)
    z['mirror_act_index'] = np.arange(18)[::-1]
    z['mirror_act_sign'] = -np.ones(18, dtype=np.float32)
    sym_npz = tmp_path / 'sym.npz'
    np.savez(sym_npz, **z)

    obs = np.linspace(-0.5, 0.5, obs_dim, dtype=np.float32)
    for name, path in (('plain', plain_npz), ('sym', sym_npz)):
        out_onnx = export_npz_to_onnx(path, tmp_path / f'{name}.onnx')
        sess = ort.InferenceSession(str(out_onnx), providers=['CPUExecutionProvider'])
        y_ort = sess.run(['actions'], {'obs': obs[None, :]})[0][0]
        y_np = GetUpPolicy(path)(obs)
        np.testing.assert_allclose(y_ort, y_np, atol=1e-5)
