"""Get-up metrics: time to first stand and the success split by start side.

Run from embedded: PYTHONPATH=humanoid_mjlab/src mjlab/.venv/bin/python -m unittest discover -s humanoid_mjlab/tests
No environment is built: a stand-in env feeds the metric term.
"""

import math
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from humanoid_mjlab.tasks.getup import mdp

STAND = {"feet_sensor": "f", "body_sensor": "b", "min_height": 0.5, "min_upright": 0.9}
FRONT_DOWN = [1.0, 0.0, 0.0]  # gravity along root +X
BACK_DOWN = [-1.0, 0.0, 0.0]
SIDE_DOWN = [0.0, 1.0, 0.0]


def fake_env(gravity):
    robot = SimpleNamespace(data=SimpleNamespace(projected_gravity_b=torch.tensor(gravity)))
    return SimpleNamespace(
        num_envs=len(gravity),
        device="cpu",
        step_dt=0.02,
        episode_length_buf=torch.zeros(len(gravity), dtype=torch.long),
        scene={"robot": robot},
        extras={"log": {}},
    )


def step(term, env, standing):
    env.episode_length_buf += 1
    with mock.patch.object(mdp, "standing_on_feet", return_value=torch.tensor(standing)):
        return term(env, **STAND)


class TimeToStandTest(unittest.TestCase):
    def test_first_stand_time_is_kept(self):
        env = fake_env([FRONT_DOWN, BACK_DOWN])
        term = mdp.TimeToStand(None, env)
        step(term, env, [0.0, 0.0])
        step(term, env, [1.0, 0.0])  # env 0 stands at step 2 (0.04 s)
        step(term, env, [0.0, 0.0])  # and falls again: still 0.04 s
        out = step(term, env, [1.0, 0.0])
        # env 1 never stood: the elapsed time, 4 steps.
        torch.testing.assert_close(out, torch.tensor([0.04, 0.08]))

    def test_success_split_by_start_side(self):
        env = fake_env([FRONT_DOWN, FRONT_DOWN, BACK_DOWN, SIDE_DOWN])
        term = mdp.TimeToStand(None, env)
        step(term, env, [1.0, 0.0, 1.0, 1.0])  # first step records the start side
        term.reset(torch.arange(4))
        log = env.extras["log"]
        self.assertAlmostEqual(log["Episode_Metrics/standing_at_end_face_down"].item(), 0.5)
        self.assertAlmostEqual(log["Episode_Metrics/standing_at_end_face_up"].item(), 1.0)
        # Reset clears the episode state.
        self.assertTrue(torch.isinf(term.first_stand_s).all())
        self.assertTrue((term.side == mdp.OTHER_SIDE).all())

    def test_unseen_start_is_not_split(self):
        # rsl_rl starts the first episodes at a random length: no first step seen.
        env = fake_env([FRONT_DOWN])
        env.episode_length_buf += 37
        term = mdp.TimeToStand(None, env)
        out = step(term, env, [0.0])
        self.assertAlmostEqual(out.item(), 38 * 0.02, places=5)
        term.reset(torch.arange(1))
        self.assertNotIn("Episode_Metrics/standing_at_end_face_down", env.extras["log"])
        self.assertFalse(math.isinf(out.item()))


if __name__ == "__main__":
    unittest.main()
