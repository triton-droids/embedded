"""CPU checks for scheduled support rewards using synthetic contact forces."""

import unittest
from types import SimpleNamespace

import torch

from humanoid_mjlab.tasks.walk.env_cfg import make_env_cfg
from humanoid_mjlab.tasks.walk.mdp import (
    loaded_swing_penalty,
    support_tracking,
)


def make_env(phases, forces, commands=None, reverse_sensor_order=False):
    phase = torch.tensor(phases)
    if commands is None:
        commands = [[0.5, 0.0, 0.0]] * len(phases)
    command = SimpleNamespace(gait_phase=phase, command=torch.tensor(commands))
    names = ["left_foot_link", "right_foot_link"]
    force = torch.tensor(forces, dtype=torch.float32)
    if reverse_sensor_order:
        names.reverse()
        force = force[:, [1, 0]]
    return SimpleNamespace(
        command_manager=SimpleNamespace(get_term=lambda name: command),
        scene={"feet_ground_contact": SimpleNamespace(
            primary_names=names, data=SimpleNamespace(force=force)
        )},
    )


class SupportRewardTests(unittest.TestCase):
    def test_all_contact_patterns_in_each_support_phase(self):
        # Contact patterns: both loaded, left only, right only, neither.
        forces = [
            [[0, 0, 100], [0, 0, 100]],
            [[0, 0, 100], [0, 0, 0]],
            [[0, 0, 0], [0, 0, 100]],
            [[0, 0, 0], [0, 0, 0]],
        ]
        phases = [0.0] * 4 + [0.25] * 4 + [0.5] * 4 + [0.75] * 4
        expected_tracking = torch.tensor([
            1, 0.5, 0.5, 0,  # Both feet should support.
            0.5, 1, 0, 0.5,  # Left support, right swing.
            1, 0.5, 0.5, 0,  # Both feet should support.
            0.5, 0, 1, 0.5,  # Right support, left swing.
        ])
        expected_penalty = torch.tensor([
            0, 0, 0, 0,
            1, 0, 1, 0,
            0, 0, 0, 0,
            1, 1, 0, 0,
        ], dtype=torch.float32)
        for reverse in (False, True):
            env = make_env(phases, forces * 4, reverse_sensor_order=reverse)
            torch.testing.assert_close(support_tracking(env), expected_tracking)
            torch.testing.assert_close(loaded_swing_penalty(env), expected_penalty)

    def test_vertical_magnitude_threshold_and_horizontal_force(self):
        env = make_env(
            [0.25] * 4,
            [
                [[0, 0, 20], [0, 0, 0]],       # Exactly threshold: unloaded.
                [[0, 0, 20.1], [0, 0, 0]],
                [[0, 0, -100], [0, 0, -100]], # Force sign does not affect load.
                [[100, 100, 0], [100, 100, 0]],
            ],
        )
        torch.testing.assert_close(support_tracking(env), torch.tensor([0.5, 1, 0.5, 0.5]))
        torch.testing.assert_close(loaded_swing_penalty(env), torch.tensor([0., 0., 1., 0.]))
        torch.testing.assert_close(
            support_tracking(env, force_threshold=101), torch.full((4,), 0.5)
        )

    def test_zero_command_requires_both_supports_and_has_no_swing(self):
        env = make_env(
            [0.25, 0.75, 0.75],
            [[[0, 0, 100], [0, 0, 100]],
             [[0, 0, 100], [0, 0, 0]],
             [[0, 0, 0], [0, 0, 0]]],
            commands=[[0.0, 0.0, 0.0]] * 3,
        )
        torch.testing.assert_close(support_tracking(env), torch.tensor([1, 0.5, 0]))
        torch.testing.assert_close(loaded_swing_penalty(env), torch.zeros(3))

    def test_configured_weighted_contributions(self):
        # Both loaded during right swing: half agreement and one loaded swing foot.
        env = make_env([0.25], [[[0, 0, 100], [0, 0, 100]]])
        for play in (False, True):
            for navigation in (False, True):
                cfg = make_env_cfg(play=play, navigation=navigation)
                values = []
                for name in ("support_tracking", "loaded_swing_penalty"):
                    term = cfg.rewards[name]
                    values.append(term.func(env, **term.params) * term.weight * 0.02)
                torch.testing.assert_close(values[0], torch.tensor([0.04]))
                torch.testing.assert_close(values[1], torch.tensor([-0.02]))


if __name__ == "__main__":
    unittest.main()
