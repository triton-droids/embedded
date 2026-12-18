import numpy as np

from humanoid_localization.causal_tracker import CausalBallReasoner, analyze_depth_occluder


def test_depth_occluder_detects_foot_stepping_on_ball():
    # 640x480 depth image at 1.20 m (1200 mm)
    depth = np.full((480, 640), 1200, dtype=np.uint16)
    # Foot/leg stepping directly over ball at 0.95 m (950 mm)
    depth[200:340, 290:360] = 950
    obs = analyze_depth_occluder(depth, u_raw=320.0, v_raw=240.0, box_w_px=60.0, box_h_px=60.0, z_ball_m=1.20)
    assert obs.agent_present
    assert obs.agent_occluding
    assert obs.occ_ratio > 0.7
    assert obs.agent_z_m is not None and abs(obs.agent_z_m - 0.95) < 0.05


def test_depth_occluder_clear_when_ball_unoccluded():
    # Background floor at 1.80 m, ball itself at 1.20 m inside the inner 60x60 box only
    depth = np.full((480, 640), 1800, dtype=np.uint16)
    depth[215:265, 295:345] = 1200
    obs = analyze_depth_occluder(depth, u_raw=320.0, v_raw=240.0, box_w_px=60.0, box_h_px=60.0, z_ball_m=1.20)
    assert not obs.agent_present
    assert not obs.agent_occluding
    assert obs.occ_ratio < 0.05


def test_causal_reasoner_trap_dribble_and_kick_transitions():
    r = CausalBallReasoner()
    p_ball = np.array([1.2, 0.0, -0.5])
    # 1. Stationary foot steps on ball -> must infer 'trap' and pin ball to foot!
    for k in range(8):
        t = k * 0.05
        r.update_agent_obs(
            t_s=t, agent_pos_world=np.array([1.15, 0.02, -0.45]),
            ball_pos_world=p_ball, ball_visible=(k < 4), occ_ratio=0.6 if k >= 4 else 0.1, contact_ratio=0.3,
        )
        reg = r.step(
            t_s=t, ball_visible=(k < 4), ball_pos_world=p_ball,
            ball_vel_world=np.zeros(3), agent_present=True, agent_occluding=(k >= 4),
        )
    assert reg == 'trap'
    coupled = r.coupled_ball_target_world(0.40)
    assert coupled is not None
    np.testing.assert_allclose(coupled, p_ball, atol=0.08)

    # 2. Foot starts dribbling sideways at +0.35 m/s with ball -> must infer 'dribble' and track foot!
    for k in range(12):
        t = 0.45 + k * 0.05
        p_foot = np.array([1.15, 0.02 + 0.35 * (k * 0.05), -0.45])
        p_b = p_foot + np.array([0.05, -0.02, -0.05])
        r.update_agent_obs(
            t_s=t, agent_pos_world=p_foot, ball_pos_world=p_b,
            ball_visible=(k % 2 == 0), occ_ratio=0.4 if (k % 2 == 1) else 0.05, contact_ratio=0.35,
        )
        reg = r.step(
            t_s=t, ball_visible=(k % 2 == 0), ball_pos_world=p_b,
            ball_vel_world=np.array([0.0, 0.35, 0.0]), agent_present=True, agent_occluding=(k % 2 == 1),
        )
    assert reg == 'dribble'
    coupled_d = r.coupled_ball_target_world(1.10)
    assert coupled_d is not None and coupled_d[1] > 0.15

    # 3. Fast leg kick (0.75 m/s) + ball disappears -> must infer 'kick_pass'!
    r.update_scene_targets([('robot', np.array([1.4, 1.5, -0.4]))], 1.15)
    for k in range(5):
        t = 1.15 + k * 0.05
        p_foot = np.array([1.15, 0.25 + 0.75 * (k * 0.05), -0.45])
        r.update_agent_obs(t_s=t, agent_pos_world=p_foot, ball_pos_world=None, ball_visible=False, occ_ratio=0.3, contact_ratio=0.25)
        reg = r.step(t_s=t, ball_visible=False, ball_pos_world=None, ball_vel_world=None, agent_present=True, agent_occluding=True)
    assert reg == 'kick_pass'
    pass_tgt = r.best_pass_target_world(np.array([1.2, 0.3, -0.45]), 1.35)
    assert pass_tgt is not None
    assert pass_tgt[1] > 1.0
