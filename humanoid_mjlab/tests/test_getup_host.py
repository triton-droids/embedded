"""HoST pieces of get-up: reward groups, multi-critic advantages, the pull-force / beta
curriculum and the beta-scaled relative action.

Run from embedded: PYTHONPATH=humanoid_mjlab/src mjlab/.venv/bin/python -m unittest discover -s humanoid_mjlab/tests
No environment is built.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from humanoid_mjlab.tasks.getup import assist as aid
from humanoid_mjlab.tasks.getup import multi_critic as mc
from humanoid_mjlab.tasks.getup.env_cfg import make_getup_env_cfg
from humanoid_mjlab.tasks.getup.rl_cfg import REWARD_GROUP_WEIGHTS, REWARD_GROUPS


class RewardGroupTest(unittest.TestCase):
    def test_every_getup_reward_term_has_one_group(self):
        terms = list(make_getup_env_cfg().rewards)
        matrix = mc.group_matrix(terms, REWARD_GROUPS)
        torch.testing.assert_close(matrix.sum(dim=1), torch.ones(len(terms)))
        by_group = {g: [t for t, row in zip(terms, matrix) if row[i]] for i, g in enumerate(REWARD_GROUPS)}
        self.assertEqual(by_group["task"], ["task_height_upright"])
        self.assertEqual(sorted(by_group["post"]), ["post_both_feet", "post_crouch_pose"])
        self.assertIn("self_collisions", by_group["regu"])
        self.assertEqual(set(REWARD_GROUP_WEIGHTS), set(REWARD_GROUPS))

    def test_unknown_term_is_an_error(self):
        with self.assertRaises(ValueError):
            mc.group_matrix(["task_x", "mystery"], REWARD_GROUPS)


class MultiCriticAdvantageTest(unittest.TestCase):
    def test_groups_standardized_separately_then_weighted(self):
        # Two groups on very different scales; values zero, no dones, gamma = lam = 0, so
        # each group's advantage is its reward.
        T, N = 4, 3
        rewards = torch.stack([torch.randn(T, N) * 100.0, torch.randn(T, N) * 0.01], dim=-1)
        storage = SimpleNamespace(
            num_transitions_per_env=T,
            rewards=rewards,
            values=torch.zeros(T, N, 2),
            returns=torch.zeros(T, N, 2),
            dones=torch.zeros(T, N, 1),
        )
        alg = SimpleNamespace(
            storage=storage,
            gamma=0.0,
            lam=0.0,
            group_weights=torch.tensor([3.0, 1.0]),
            critic=mock.Mock(get_hidden_state=lambda: None, reset=lambda **_: None, return_value=torch.zeros(N, 2)),
        )
        alg.critic.return_value = torch.zeros(N, 2)
        mc.MultiCriticPPO.compute_returns(alg, obs=None)
        flat = rewards.flatten(0, 1)
        z = (rewards - flat.mean(0)) / (flat.std(0) + 1e-8)
        expected = (z * torch.tensor([3.0, 1.0])).sum(-1, keepdim=True)
        torch.testing.assert_close(storage.advantages, expected)
        torch.testing.assert_close(storage.returns, rewards)  # per-group returns for the critic


def curriculum_env(heights, lengths):
    n = len(heights)
    robot = SimpleNamespace(body_names=["torso_link", "left_foot_link", "right_foot_link"])
    env = SimpleNamespace(
        num_envs=n,
        device="cpu",
        episode_length_buf=torch.tensor(lengths),
        scene={"robot": robot},
    )
    return env, torch.tensor(heights)


class AssistCurriculumTest(unittest.TestCase):
    def run_curriculum(self, heights, lengths, env_ids):
        env, h = curriculum_env(heights, lengths)
        with mock.patch.object(aid.mdp, "_torso_above_feet", return_value=h):
            out = aid.assist_curriculum(env, torch.tensor(env_ids), ("left_foot_link", "right_foot_link"), 0.5)
        return aid.assist_state(env), out

    def test_relaxed_only_for_reset_envs_when_their_mean_is_high(self):
        state, out = self.run_curriculum([0.6, 0.6, 0.1], [500, 500, 500], [0, 1])
        torch.testing.assert_close(state.force, torch.tensor([156.0, 156.0, 195.0]))
        torch.testing.assert_close(state.beta, torch.tensor([0.98, 0.98, 1.0]))
        self.assertAlmostEqual(out["beta"].item(), (0.98 + 0.98 + 1.0) / 3, places=5)

    def test_batch_mean_decides_not_each_env(self):
        # HoST compares the MEAN over the reset envs: one high env is not enough.
        state, _ = self.run_curriculum([0.9, 0.1, 0.1], [500, 500, 500], [0, 1, 2])
        torch.testing.assert_close(state.force, torch.full((3,), 195.0))

    def test_first_reset_is_ignored(self):
        state, _ = self.run_curriculum([0.9, 0.9], [0, 0], [0, 1])
        torch.testing.assert_close(state.beta, torch.ones(2))

    def test_floors(self):
        env, h = curriculum_env([0.9], [500])
        with mock.patch.object(aid.mdp, "_torso_above_feet", return_value=h):
            for _ in range(60):
                aid.assist_curriculum(env, torch.tensor([0]), ("left_foot_link", "right_foot_link"), 0.5)
        state = aid.assist_state(env)
        self.assertEqual(state.force.item(), 0.0)  # five steps of 39 N
        self.assertAlmostEqual(state.beta.item(), aid.BETA_MIN)


class BetaActionTest(unittest.TestCase):
    def test_target_is_angle_plus_beta_times_action_clipped(self):
        action = aid.BetaRelativeJointPositionAction.__new__(aid.BetaRelativeJointPositionAction)
        env = SimpleNamespace(num_envs=2, device="cpu")
        aid.assist_state(env).beta[:] = torch.tensor([1.0, 0.25])
        action._env_ref = env
        action._raw_actions = torch.zeros(2, 2)
        action._processed_actions = torch.zeros(2, 2)
        action._scale = 1.0
        action._offset = 0.0
        action.cfg = SimpleNamespace(clip=None)
        action._lo, action._hi = torch.tensor([-1.0, -1.0]), torch.tensor([1.0, 0.5])
        action._target_ids = torch.tensor([0, 1])
        written = {}
        action._entity = SimpleNamespace(
            data=SimpleNamespace(joint_pos=torch.tensor([[0.2, 0.2], [0.2, 0.2]])),
            set_joint_position_target=lambda target, joint_ids: written.update(target=target),
        )
        action.process_actions(torch.tensor([[0.5, 0.5], [0.5, 2.0]]))
        action.apply_actions()
        # env 0: 0.2 + 1.0*0.5 = 0.7, joint 1 clipped to 0.5; env 1: 0.2 + 0.25*0.5, 0.2 + 0.25*2
        torch.testing.assert_close(written["target"], torch.tensor([[0.7, 0.5], [0.325, 0.5]]))


if __name__ == "__main__":
    unittest.main()
