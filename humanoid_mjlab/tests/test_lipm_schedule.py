"""CPU regression checks for schedule-synchronized LIPM rewards (torch only)."""

import math
import unittest
from types import SimpleNamespace

import torch

from humanoid_mjlab.gait import (
    GAIT_CYCLE_PERIOD_S,
    left_support_weight,
    support_schedule,
    swing_progress,
)
from humanoid_mjlab.lipm_dcm import (
    STEP_PERIOD_S,
    lipm_dcm_capture,
    lipm_swing_foothold,
    scheduled_foothold_targets,
)


def make_env(phases, commands=None, loaded=None):
    phase = torch.tensor(phases, dtype=torch.float32)
    n = len(phases)
    cmd = torch.tensor(commands or [[0.4, 0.0, 0.0]] * n)
    expected = support_schedule(phase, cmd.abs().sum(-1) > 0)
    loaded = expected if loaded is None else torch.tensor(loaded)
    feet = torch.tensor([[[0.0, 0.11, 0.0], [0.0, -0.11, 0.0]]] * n)
    data = SimpleNamespace(
        root_link_pos_w=torch.tensor([[0.0, 0.0, 0.64]] * n),
        root_link_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]] * n),
        root_link_lin_vel_b=cmd.clone(),
        site_pos_w=feet,
    )
    # Reverse contact sensor order to check named lookup.
    force = torch.zeros(n, 2, 3)
    force[:, :, 2] = loaded.flip(-1) * 100.0
    sensor = SimpleNamespace(primary_names=['right_foot_link', 'left_foot_link'],
                             data=SimpleNamespace(force=force, found=None))
    term = SimpleNamespace(gait_phase=phase)
    return SimpleNamespace(
        scene={'robot': SimpleNamespace(site_names=['left_foot', 'right_foot'], data=data),
               'feet_ground_contact': sensor},
        command_manager=SimpleNamespace(get_command=lambda _: cmd, get_term=lambda _: term),
        episode_length_buf=torch.full((n,), 10, dtype=torch.long),
    )


class LipmScheduleTests(unittest.TestCase):
    def test_shared_timing_and_support(self):
        phase = torch.tensor([0.0, 0.099, 0.1, 0.499, 0.5, 0.599, 0.6, 0.999])
        expected = torch.tensor([[1, 1], [1, 1], [1, 0], [1, 0],
                                 [1, 1], [1, 1], [0, 1], [0, 1]], dtype=torch.bool)
        torch.testing.assert_close(support_schedule(phase, torch.ones(8, dtype=torch.bool)), expected)
        self.assertEqual(STEP_PERIOD_S, GAIT_CYCLE_PERIOD_S / 2)
        torch.testing.assert_close(swing_progress(torch.tensor([0.3, 0.8])),
                                   torch.tensor([[0.0, 0.5], [0.5, 0.0]]))

    def test_capture_rewards_planned_double_support(self):
        env = make_env([0.0, 0.05, 0.1, 0.5, 0.55, 0.6])
        reward = lipm_dcm_capture(env)
        self.assertTrue((reward > 0).all())
        self.assertTrue(torch.isfinite(reward).all())
        # Target blending reaches the same stance target at both DS boundaries.
        torch.testing.assert_close(left_support_weight(torch.tensor([0., .1, .5, .6])),
                                   torch.tensor([0., 1., 1., 0.]))

    def test_wrong_support_and_flight_receive_no_lipm_reward(self):
        env = make_env([0.3, 0.8, 0.05, 0.3],
                       loaded=[[False, True], [True, False], [True, False], [False, False]])
        torch.testing.assert_close(lipm_dcm_capture(env), torch.zeros(4))
        torch.testing.assert_close(lipm_swing_foothold(env), torch.zeros(4))

    def test_standing_and_small_nonzero_commands_match_schedule(self):
        env = make_env([0.3, 0.3], commands=[[0., 0., 0.], [.01, 0., 0.]])
        _, _, swing = scheduled_foothold_targets(env)
        torch.testing.assert_close(swing, torch.tensor([[False, False], [False, True]]))
        self.assertGreater(float(lipm_dcm_capture(env)[0]), .99)
        self.assertEqual(float(lipm_swing_foothold(env)[0]), 0.)

    def test_landing_is_fixed_in_world_and_trajectory_progresses(self):
        env = make_env([0.1])
        first, _, swing = scheduled_foothold_targets(env)
        plan = next(iter(env._lipm_swing_plans.values()))
        landing = plan.landing.clone()
        torch.testing.assert_close(first, env.scene['robot'].data.site_pos_w[:, :, :2])
        # v=.4, remaining swing=.4: predicted root translation .16 + capture offset .1.
        torch.testing.assert_close(landing[0, 1], torch.tensor([.26, -.11]))
        self.assertTrue(bool(swing[0, 1]))
        env.command_manager.get_term('twist').gait_phase[:] = .3
        env.scene['robot'].data.root_link_pos_w[:, 0] += 1.
        env.command_manager.get_command('twist')[:, 0] = 1.
        middle, _, _ = scheduled_foothold_targets(env)
        torch.testing.assert_close(plan.landing, landing)
        torch.testing.assert_close(middle[0, 1], torch.tensor([.13, -.11]))

    def test_touchdown_emphasis_and_no_swing_during_double_support(self):
        env = make_env([.1, .3, .499, .55])
        target, _, _ = scheduled_foothold_targets(env)
        env.scene['robot'].data.site_pos_w[:, :, :2] = target
        score = lipm_swing_foothold(env)
        self.assertAlmostEqual(float(score[0]), 0., places=5)
        self.assertAlmostEqual(float(score[1]), .25, places=5)
        self.assertGreater(float(score[2]), .99)
        self.assertEqual(float(score[3]), 0.)

    def test_partial_episode_reset_invalidates_only_reset_environment(self):
        env = make_env([.3, .3])
        scheduled_foothold_targets(env)
        plan = next(iter(env._lipm_swing_plans.values()))
        old = plan.landing.clone()
        env.scene['robot'].data.root_link_pos_w[:, 0] += 2.
        env.episode_length_buf[:] = torch.tensor([0, 11])
        scheduled_foothold_targets(env)
        self.assertGreater(float(plan.landing[0, 1, 0]), float(old[0, 1, 0]) + 1.)
        torch.testing.assert_close(plan.landing[1], old[1])

    def test_stop_restart_and_phase_wrap_refresh_plan(self):
        env = make_env([.3])
        scheduled_foothold_targets(env)
        plan = next(iter(env._lipm_swing_plans.values()))
        old = plan.landing.clone()
        env.command_manager.get_command('twist')[:] = 0.
        _, _, swing = scheduled_foothold_targets(env)
        self.assertFalse(bool(swing.any()))
        env.scene['robot'].data.root_link_pos_w[:, 0] += 2.
        env.command_manager.get_command('twist')[:, 0] = .4
        scheduled_foothold_targets(env)
        self.assertGreater(float(plan.landing[0, 1, 0]), float(old[0, 1, 0]) + 1.)
        old = plan.landing.clone()
        env.command_manager.get_term('twist').gait_phase[:] = .2
        env.scene['robot'].data.root_link_pos_w[:, 0] += 2.
        scheduled_foothold_targets(env)
        self.assertGreater(float(plan.landing[0, 1, 0]), float(old[0, 1, 0]) + 1.)

    def test_yawed_robot_rotates_landing_into_world(self):
        env = make_env([.1])
        env.scene['robot'].data.root_link_quat_w[:] = torch.tensor(
            [[math.sqrt(.5), 0., 0., math.sqrt(.5)]])
        scheduled_foothold_targets(env)
        plan = next(iter(env._lipm_swing_plans.values()))
        torch.testing.assert_close(plan.landing[0, 1], torch.tensor([.11, .26]))


if __name__ == '__main__':
    unittest.main()
