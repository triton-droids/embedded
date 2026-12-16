"""Phase 1 of the kick: the gated observations and networks change nothing
about the walk.

    PYTHONPATH=booster MUJOCO_GL=disable mjlab/.venv/bin/python -m unittest discover -s booster/tests

What must hold, and why:
- In loco mode every kick observation is exactly 0 and the mode is [1, 0].
- The gated actor with Booster's weights outputs what k1_walk.pt outputs, on
  the same observations, even when its kick weights are nonzero (the gate,
  not the zero init, protects the walk).
- The gated critic with critic_v1 outputs what the plain critic_v1 outputs,
  normalizer included.
- Kick weights do act in kick mode (otherwise the kick could never learn).
- Walk-only data never moves the critic's normalizer; kick data moves only the
  kick part.
"""

from __future__ import annotations

import unittest

import torch
from k1_contract import CHECKPOINT, HISTORY
from k1_mjlab.critic_only import load_booster_actor
from k1_mjlab.env_cfg import make_k1_kick_env_cfg
from k1_mjlab.finetune import load_critic
from k1_mjlab.gated import GatedMLPModel
from k1_mjlab.kick import KICK_ACTOR_DIM, KICK_CRITIC_DIM, MODE_DIM
from k1_mjlab.mdp import FRAME_SIZE
from k1_mjlab.rl_cfg import ACTION_STD, HIDDEN, KICK_OBS_GROUPS
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from rsl_rl.models import MLPModel


def gated(obs, obs_set, out, normalize, std=None):
    dist = None if std is None else {"class_name": "GaussianDistribution", "init_std": std, "std_type": "scalar"}
    return GatedMLPModel(obs, KICK_OBS_GROUPS, obs_set, out, hidden_dims=HIDDEN,
                         activation="elu", obs_normalization=normalize, distribution_cfg=dist)


def set_kick(obs, on: bool):
    """The same observations with the mode flipped (kick content stays 0)."""
    obs = obs.clone()
    obs["mode"][:] = torch.tensor([0.0, 1.0] if on else [1.0, 0.0])
    return obs


class GatedKickTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cfg = make_k1_kick_env_cfg()
        cfg.scene.num_envs = 8
        cls.env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cpu"))
        booster = torch.jit.load(str(CHECKPOINT), map_location="cpu").actor
        # Walk a little with Booster's policy so the states are not all the
        # initial pose.
        obs = cls.env.get_observations()
        with torch.no_grad():
            for _ in range(30):
                obs, *_ = cls.env.step(booster(obs["actor"]))
        cls.obs, cls.booster = obs, booster

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def test_loco_mode_observations(self):
        self.assertEqual(self.obs["actor"].shape[-1], 690)
        self.assertEqual(self.obs["critic"].shape[-1], 85)
        self.assertEqual(self.obs["actor_kick"].shape[-1], KICK_ACTOR_DIM)
        self.assertEqual(self.obs["critic_kick"].shape[-1], KICK_CRITIC_DIM)
        self.assertTrue(torch.equal(self.obs["actor_kick"], torch.zeros_like(self.obs["actor_kick"])))
        self.assertTrue(torch.equal(self.obs["critic_kick"], torch.zeros_like(self.obs["critic_kick"])))
        mode = torch.tensor([[1.0, 0.0]]).expand(self.obs["mode"].shape[0], MODE_DIM)
        self.assertTrue(torch.equal(self.obs["mode"], mode))

    def test_actor_walks_like_booster_in_loco_mode(self):
        actor = gated(self.obs, "actor", 20, normalize=False, std=ACTION_STD)
        load_booster_actor(actor)
        first = actor.mlp[0]
        with torch.no_grad():
            expected = self.booster(self.obs["actor"])
            torch.testing.assert_close(actor(self.obs), expected, rtol=0, atol=1e-6)
            # Nonzero kick weights, nonzero kick inputs: loco mode still equal.
            first.kick.weight.normal_()
            first.kick_bias.normal_()
            noisy = self.obs.clone()
            noisy["actor_kick"] = torch.randn_like(noisy["actor_kick"])
            torch.testing.assert_close(actor(noisy), expected, rtol=0, atol=1e-6)
            # Kick mode: now the kick weights must act.
            moved = (actor(set_kick(noisy, True)) - expected).abs().max()
        self.assertGreater(moved.item(), 1e-2)

    def test_critic_matches_critic_v1_in_loco_mode(self):
        plain = MLPModel(self.obs, {"critic": ["critic"]}, "critic", 1, hidden_dims=HIDDEN,
                         activation="elu", obs_normalization=True)
        load_critic(plain)
        critic = gated(self.obs, "critic", 1, normalize=True)
        load_critic(critic)
        with torch.no_grad():
            expected = plain(self.obs)
            torch.testing.assert_close(critic(self.obs), expected, rtol=0, atol=1e-5)
            # Kick weights at zero: kick mode starts from the walk's values.
            torch.testing.assert_close(critic(set_kick(self.obs, True)), expected, rtol=0, atol=1e-5)
            critic.mlp[0].kick.weight.normal_()
            critic.mlp[0].kick_bias.normal_()
            torch.testing.assert_close(critic(self.obs), expected, rtol=0, atol=1e-5)

    def test_critic_normalizer_walk_part_is_frozen(self):
        critic = gated(self.obs, "critic", 1, normalize=True)
        load_critic(critic)
        norm = critic.obs_normalizer
        before = norm._mean.clone()
        critic.update_normalization(self.obs)  # walk only: nothing may change
        self.assertTrue(torch.equal(norm._mean, before))
        kick = set_kick(self.obs, True)
        kick["critic_kick"] = torch.randn_like(kick["critic_kick"]) + 3.0
        critic.update_normalization(kick)
        n = critic.loco_dim
        self.assertTrue(torch.equal(norm._mean[..., :n], before[..., :n]))
        self.assertFalse(torch.equal(norm._mean[..., n:], before[..., n:]))

    def test_kick_parameters_are_only_the_kick_part(self):
        actor = gated(self.obs, "actor", 20, normalize=False, std=ACTION_STD)
        kick = {id(p) for p in actor.kick_parameters()}
        widths = sorted(p.shape for p in actor.parameters() if id(p) in kick)
        self.assertEqual(widths, sorted([torch.Size([HIDDEN[0], KICK_ACTOR_DIM]), torch.Size([HIDDEN[0]])]))


class KickModeTest(unittest.TestCase):
    """With every env in kick mode (kick_probability 1)."""

    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cfg = make_k1_kick_env_cfg(kick_probability=1.0)
        cfg.scene.num_envs = 8
        cls.env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cpu"))
        booster = torch.jit.load(str(CHECKPOINT), map_location="cpu").actor
        obs = cls.env.get_observations()
        with torch.no_grad():
            for _ in range(10):
                obs, *_ = cls.env.step(booster(obs["actor"]))
        cls.obs = obs

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def test_mode_is_kick(self):
        mode = torch.tensor([[0.0, 1.0]]).expand(self.obs["mode"].shape[0], MODE_DIM)
        self.assertTrue(torch.equal(self.obs["mode"], mode))

    def test_velocity_command_is_zero(self):
        twist = self.env.unwrapped.command_manager.get_command("twist")
        self.assertTrue(torch.equal(twist, torch.zeros_like(twist)))
        # And so is the command inside every frame of Booster's observation.
        frames = self.obs["actor"].view(-1, HISTORY, FRAME_SIZE)
        self.assertTrue(torch.equal(frames[:, -1, 6:9], torch.zeros_like(frames[:, -1, 6:9])))

    def test_aim_is_in_the_kick_observation(self):
        aim = self.obs["actor_kick"][:, -2:]  # the last term, see KICK_ACTOR_TERMS
        self.assertTrue((aim[:, 0].abs() > 0).all())
        self.assertTrue((aim[:, 0].abs() <= 1 / 3 + 1e-6).all())  # +-15 deg / 45 deg
        self.assertTrue(torch.equal(aim[:, 1], torch.zeros_like(aim[:, 1])))


if __name__ == "__main__":
    unittest.main()
