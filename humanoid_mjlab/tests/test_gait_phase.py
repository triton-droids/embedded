"""CPU checks of the gait phase, clock observation and expected support schedule."""

import unittest
from types import SimpleNamespace

import torch

from humanoid_mjlab.tasks.walk.env_cfg import make_env_cfg
from humanoid_mjlab.tasks.walk.mdp import (
    expected_support_mask,
    gait_clock_observation,
)


class GaitPhaseTests(unittest.TestCase):
    def setUp(self):
        data = SimpleNamespace(
            heading_w=torch.zeros(3),
            root_link_pos_w=torch.zeros(3, 3),
            root_link_lin_vel_b=torch.zeros(3, 3),
            root_link_ang_vel_b=torch.zeros(3, 3),
        )
        env = SimpleNamespace(
            num_envs=3,
            device="cpu",
            scene={"robot": SimpleNamespace(data=data)},
            step_dt=0.02,
            episode_length_buf=torch.ones(3, dtype=torch.long),
        )
        self.command = make_env_cfg().commands["twist"].build(env)
        self.command.reset(torch.arange(3))

    def test_advances_and_wraps(self):
        self.command.gait_phase[:] = torch.tensor([0.0, 0.5, 0.99])
        self.command.compute(0.02)
        torch.testing.assert_close(
            self.command.gait_phase, torch.tensor([0.02, 0.52, 0.01])
        )

    def test_standing_holds_and_movement_resumes(self):
        self.command.gait_phase[:] = 0.25
        self.command.vel_command_b[0] = 0.0
        self.command.vel_command_b[1] = torch.tensor([0.0, 0.0, 0.6])
        self.command.compute(0.02)
        torch.testing.assert_close(
            self.command.gait_phase, torch.tensor([0.25, 0.27, 0.27])
        )
        self.command.vel_command_b[0, 0] = 0.5
        self.command.compute(0.02)
        self.assertAlmostEqual(float(self.command.gait_phase[0]), 0.27)

    def test_partial_reset_and_zero_dt_do_not_advance_other_envs(self):
        self.command.gait_phase[:] = torch.tensor([0.2, 0.4, 0.6])
        ids = torch.tensor([1])
        self.command.reset(ids)
        self.command.compute(0.0, env_ids=ids)
        torch.testing.assert_close(
            self.command.gait_phase, torch.tensor([0.2, 0.0, 0.6])
        )
        # Automatic reset path passes dt=0 only for freshly reset environments.
        self.command.compute(torch.tensor([0.02, 0.0, 0.02]))
        torch.testing.assert_close(
            self.command.gait_phase, torch.tensor([0.22, 0.0, 0.62])
        )

    def test_scoped_update(self):
        self.command.compute(0.02, env_ids=torch.tensor([2]))
        torch.testing.assert_close(
            self.command.gait_phase, torch.tensor([0.0, 0.0, 0.02])
        )

    def test_command_resampling_does_not_restart_phase(self):
        self.command.gait_phase[:] = 0.4
        self.command.time_left[:] = 0.0
        self.command.compute(0.02)
        torch.testing.assert_close(self.command.gait_phase, torch.full((3,), 0.42))

    def test_clock_observation_follows_pause_and_partial_reset(self):
        env = SimpleNamespace(
            command_manager=SimpleNamespace(get_term=lambda name: self.command)
        )
        self.command.compute(0.25)
        torch.testing.assert_close(
            gait_clock_observation(env), torch.tensor([[1.0, 0.0]] * 3),
            atol=1e-6, rtol=0,
        )
        self.command.vel_command_b[:] = 0.0
        self.command.compute(0.25)
        paused = gait_clock_observation(env)
        self.command.reset(torch.tensor([1]))
        after_reset = gait_clock_observation(env)
        torch.testing.assert_close(after_reset[[0, 2]], paused[[0, 2]])
        torch.testing.assert_close(after_reset[1], torch.tensor([0.0, 1.0]))


class GaitClockObservationTests(unittest.TestCase):
    def test_encoding_order_and_read_only(self):
        phase = torch.tensor([0.0, 0.25, 0.5, 0.75], dtype=torch.float64)
        before = phase.clone()
        env = SimpleNamespace(
            command_manager=SimpleNamespace(
                get_term=lambda name: SimpleNamespace(gait_phase=phase)
            )
        )
        expected = torch.tensor(
            [[0.0, 1.0], [1.0, 0.0], [0.0, -1.0], [-1.0, 0.0]],
            dtype=torch.float64,
        )
        for _ in range(2):
            torch.testing.assert_close(gait_clock_observation(env), expected)
        torch.testing.assert_close(phase, before)

    def test_encoding_is_continuous_at_cycle_boundary(self):
        phase = torch.tensor([1.0 - 1e-6, 0.0, 1e-6], dtype=torch.float64)
        env = SimpleNamespace(
            command_manager=SimpleNamespace(
                get_term=lambda name: SimpleNamespace(gait_phase=phase)
            )
        )
        clock = gait_clock_observation(env)
        self.assertLess(float(torch.linalg.vector_norm(clock[0] - clock[2])), 2e-5)
        torch.testing.assert_close(clock.square().sum(dim=-1), torch.ones_like(phase))

    def test_registered_for_actor_and_critic(self):
        for play in (False, True):
            for navigation in (False, True):
                cfg = make_env_cfg(play=play, navigation=navigation)
                for group in ("actor", "critic"):
                    term = cfg.observations[group].terms["gait_clock"]
                    self.assertIs(term.func, gait_clock_observation)
                    self.assertIsNone(term.noise)


class SupportMaskTests(unittest.TestCase):
    def test_schedule_boundaries_and_left_right_order(self):
        phase = torch.tensor(
            [0.0, 0.099, 0.1, 0.499, 0.5, 0.599, 0.6, 0.999],
            dtype=torch.float64,
        )
        command = SimpleNamespace(
            gait_phase=phase,
            command=torch.tensor([[0.5, 0.0, 0.0]] * len(phase)),
        )
        env = SimpleNamespace(
            command_manager=SimpleNamespace(get_term=lambda name: command)
        )
        result = expected_support_mask(env)
        torch.testing.assert_close(
            result,
            torch.tensor([
                [True, True], [True, True], [True, False], [True, False],
                [True, True], [True, True], [False, True], [False, True],
            ]),
        )

    def test_zero_command_overrides_schedule_without_changing_phase(self):
        command = SimpleNamespace(
            gait_phase=torch.tensor([0.25, 0.75, 0.75]),
            command=torch.tensor([[0.5, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.6]]),
        )
        phase_before = command.gait_phase.clone()
        env = SimpleNamespace(
            command_manager=SimpleNamespace(get_term=lambda name: command)
        )
        torch.testing.assert_close(
            expected_support_mask(env),
            torch.tensor([[True, False], [True, True], [False, True]]),
        )
        torch.testing.assert_close(command.gait_phase, phase_before)

    def test_full_cycle_has_double_support_and_no_flight(self):
        command = SimpleNamespace(
            gait_phase=torch.arange(1000, dtype=torch.float64) / 1000,
            command=torch.tensor([[0.5, 0.0, 0.0]] * 1000),
        )
        env = SimpleNamespace(
            command_manager=SimpleNamespace(get_term=lambda name: command)
        )
        mask = expected_support_mask(env)
        self.assertTrue(mask.any(dim=-1).all())
        self.assertEqual(int(mask.all(dim=-1).sum()), 200)
        torch.testing.assert_close(mask.sum(dim=0), torch.tensor([600, 600]))


if __name__ == "__main__":
    unittest.main()
