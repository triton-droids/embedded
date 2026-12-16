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

import inspect
import unittest
from unittest import mock

import torch
from k1_contract import CHECKPOINT, HISTORY
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import RslRlVecEnvWrapper
from rsl_rl.models import MLPModel

from k1_mjlab.ball import (
    BALL,
    BALL_CONTACT_SENSOR,
    BALL_OFFSET_B,
    BALL_OFFSET_NOISE,
    BALL_RADIUS,
    PARK_DISTANCE,
    ball_cfg,
    ball_contact_sensor,
)
from k1_mjlab.critic_only import load_booster_actor
from k1_mjlab.env_cfg import make_k1_kick_env_cfg, make_k1_walk_env_cfg
from k1_mjlab.finetune import load_critic
from k1_mjlab.gated import GatedMLPModel
from k1_mjlab.gating import KICK, gate
from k1_mjlab.kick import (
    BALL_POS_NOISE,
    KICK_ACTOR_DIM,
    KICK_ACTOR_TERMS,
    KICK_CRITIC_DIM,
    KICK_CRITIC_EXTRA_TERMS,
    MODE_DIM,
    TaskModeCommand,
)
from k1_mjlab.mdp import FRAME_SIZE
from k1_mjlab.rl_cfg import ACTION_STD, HIDDEN, KICK_OBS_GROUPS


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


class GatedRewardTest(unittest.TestCase):
    """Half the envs walk, half kick: every term counts only in its own mode."""

    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cfg = make_k1_kick_env_cfg(kick_probability=0.5)
        cfg.scene.num_envs = 32
        cfg.seed = 0
        cls.env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
        booster = torch.jit.load(str(CHECKPOINT), map_location="cpu").actor
        obs, _ = cls.env.reset()
        with torch.no_grad():
            for _ in range(20):
                obs, *_ = cls.env.step(booster(obs["actor"]))
        cls.rewards = cls.env.reward_manager
        cls.is_kick = cls.env.command_manager.get_term("task").is_kick.clone()
        cls.walk_names = list(make_k1_walk_env_cfg().rewards)

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def test_both_modes_present(self):
        self.assertTrue(self.is_kick.any() and (~self.is_kick).any())

    def test_walk_terms_kept_with_their_weights(self):
        walk = make_k1_walk_env_cfg().rewards
        for name in self.walk_names:
            self.assertEqual(self.rewards.get_term_cfg(name).weight, walk[name].weight, name)
        kick = [n for n in self.rewards.active_terms if n not in walk]
        self.assertTrue(kick and all(n.startswith("kick_") for n in kick), kick)

    def test_each_term_is_zero_outside_its_mode(self):
        step = self.rewards._step_reward  # weight x value, per env and term
        for i, name in enumerate(self.rewards.active_terms):
            off = self.is_kick if name in self.walk_names else ~self.is_kick
            self.assertTrue(torch.equal(step[off, i], torch.zeros_like(step[off, i])), name)
        # And the walk does earn its rewards in loco mode (not all zero).
        track = self.rewards.active_terms.index("track_linear_velocity")
        self.assertTrue((step[~self.is_kick, track] > 0).all())

    def test_gated_value_equals_original_in_its_mode(self):
        for name in self.walk_names:
            cfg = self.rewards.get_term_cfg(name)
            if inspect.isclass(cfg.params["gate_inner"]):
                continue  # class terms keep state; calling them again would change it
            own = {k: v for k, v in cfg.params.items() if k not in ("gate_inner", "gate_mode", "gate_command")}
            original = cfg.params["gate_inner"](self.env, **own)
            gated = cfg.func(self.env, **cfg.params)
            torch.testing.assert_close(gated[~self.is_kick], original[~self.is_kick], rtol=0, atol=0, msg=name)

    def test_kick_alive_is_cut_before_contact(self):
        i = self.rewards.active_terms.index("kick_alive")
        step = self.rewards._step_reward[self.is_kick, i]
        torch.testing.assert_close(step, torch.full_like(step, 4.0 * 0.1))

    def test_gate_works_for_terminations(self):
        term = gate(TerminationTermCfg(func=envs_mdp.root_height_below_minimum,
                                       params={"minimum_height": 10.0}), KICK)  # always true
        func = term.func(cfg=term, env=self.env)
        self.assertTrue(torch.equal(func(self.env, **term.params), self.is_kick))


def term_slice(name, terms):
    """Columns of one term in a concatenated kick group."""
    start = 0
    for term, width in terms:
        if term == name:
            return slice(start, start + width)
        start += width
    raise KeyError(name)


def walk_without_drawing(term, env_ids):
    """TaskModeCommand._resample that sets "everyone walks" without drawing
    random numbers, and leaves the ball where the model parks it."""
    term.time_left[env_ids] = 1e9
    term.is_kick[env_ids] = False
    term.aim_angle[env_ids] = 0.0
    term.ball_touched[env_ids] = False
    term._zero_velocity_command()


def walk_with_parked_ball():
    """The walk env with the kick env's ball and ball sensor: the same
    physical model as the kick env, so the physics matches to the last bit."""
    cfg = make_k1_walk_env_cfg()
    cfg.scene.entities[BALL] = ball_cfg()
    cfg.scene.sensors = (*cfg.scene.sensors, ball_contact_sensor())
    return cfg


def walk_run(make, steps=100):
    """Booster's policy for ``steps`` steps on 8 envs, seed 0. Returns the
    reward names, the per-step rewards, the robot's joint positions and
    the kick env's ball (or None)."""
    booster = torch.jit.load(str(CHECKPOINT), map_location="cpu").actor
    torch.manual_seed(0)
    cfg = make()
    cfg.scene.num_envs = 8
    cfg.seed = 0
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    obs, _ = env.reset()
    rewards, joints, ball_moved, touched = [], [], 0.0, False
    ball = env.scene[BALL] if BALL in env.scene.entities else None
    start = None if ball is None else ball.data.root_link_pos_w.clone()
    with torch.no_grad():
        for _ in range(steps):
            obs, *_ = env.step(booster(obs["actor"]))
            rewards.append(env.reward_manager._step_reward.clone())
            joints.append(env.scene["robot"].data.joint_pos.clone())
            if ball is not None:
                moved = (ball.data.root_link_pos_w - start).norm(dim=-1).max().item()
                ball_moved = max(ball_moved, moved)
                force = env.scene[BALL_CONTACT_SENSOR].data.force_history
                touched |= bool((force.norm(dim=-1) > 0).any())
    names = env.reward_manager.active_terms
    env.close()
    return names, torch.stack(rewards), torch.stack(joints), ball_moved, touched


class WalkUnchangedTest(unittest.TestCase):
    """With kick_probability 0, the kick env walks like the walk env.

    The task term draws random numbers at each reset (its timer and the mode),
    which shifts every later draw, such as the velocity commands; for these
    comparisons it is replaced by a version that sets the same values
    (everyone walks) without drawing.

    A bit-for-bit match with the plain walk env is not possible: the ball adds
    a body to the physical model, which changes floating-point rounding
    (1e-7) and walking amplifies it over the steps. So the check is split:
    the code path (commands, gates, rewards) is compared bit for bit against
    the walk env with the same parked ball, and the ball's effect on the robot
    is checked to be rounding only, never a contact.
    """

    def test_rewards_equal_walk_env_bit_for_bit(self):
        walk_names, walk, *_ = walk_run(walk_with_parked_ball)
        with mock.patch.object(TaskModeCommand, "_resample", walk_without_drawing):
            kick_names, kick, *_ = walk_run(make_k1_kick_env_cfg)
        idx = [kick_names.index(n) for n in walk_names]
        self.assertTrue(torch.equal(walk, kick[..., idx]))
        rest = [i for i in range(len(kick_names)) if i not in idx]
        self.assertTrue(torch.equal(kick[..., rest], torch.zeros_like(kick[..., rest])))

    def test_parked_ball_never_meets_the_walk(self):
        _, _, walk_q, *_ = walk_run(make_k1_walk_env_cfg, steps=1)
        with mock.patch.object(TaskModeCommand, "_resample", walk_without_drawing):
            _, _, kick_q, moved, touched = walk_run(make_k1_kick_env_cfg)
        # One step: equal up to float rounding.
        torch.testing.assert_close(kick_q[0], walk_q[0], rtol=0, atol=1e-5)
        # 100 steps: the ball never touches the robot and does not move.
        self.assertFalse(touched)
        self.assertLess(moved, 1e-3)


class BallTest(unittest.TestCase):
    """Half the envs kick: the ball, its observations and the touch flag."""

    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cfg = make_k1_kick_env_cfg(kick_probability=0.5)
        cfg.scene.num_envs = 16
        cfg.seed = 0
        cls.env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
        cls.obs, _ = cls.env.reset()
        cls.task = cls.env.command_manager.get_term("task")
        cls.is_kick = cls.task.is_kick.clone()
        cls.ball = cls.env.scene[BALL]

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def critic(self, name):
        return self.obs["critic_kick"][:, term_slice(name, KICK_ACTOR_TERMS + KICK_CRITIC_EXTRA_TERMS)]

    def test_both_modes_present(self):
        self.assertTrue(self.is_kick.any() and (~self.is_kick).any())

    def test_ball_in_front_of_the_robot_in_kick_mode(self):
        pos = self.critic("ball_pos_b")[self.is_kick]
        offset = torch.tensor(BALL_OFFSET_B)
        # Offset plus its noise, and a little for the trunk's tilt.
        self.assertTrue(((pos[:, :2] - offset).abs() <= BALL_OFFSET_NOISE + 0.01).all(), pos)
        # On the ground: below the trunk by its height minus the radius.
        robot = self.env.scene["robot"].data
        drop = robot.root_link_pos_w[self.is_kick, 2] - BALL_RADIUS
        torch.testing.assert_close(-pos[:, 2], drop, rtol=0, atol=0.02)

    def test_ball_parked_in_loco_mode(self):
        walk = ~self.is_kick
        origin = self.env.scene.env_origins[walk]
        pos = self.ball.data.root_link_pos_w[walk]
        torch.testing.assert_close(pos[:, 0] - origin[:, 0], torch.full_like(pos[:, 0], PARK_DISTANCE),
                                   rtol=0, atol=1e-3)
        self.assertTrue(torch.equal(self.obs["critic_kick"][walk], torch.zeros_like(self.obs["critic_kick"][walk])))

    def test_actor_sees_the_ball_with_noise(self):
        cols = term_slice("ball_pos_b", KICK_ACTOR_TERMS)
        actor = self.obs["actor_kick"][:, cols]
        diff = (actor - self.critic("ball_pos_b"))[self.is_kick]
        self.assertTrue((diff.abs() <= BALL_POS_NOISE + 1e-6).all())
        self.assertGreater(diff.abs().max().item(), 0.0)

    def test_touch_sets_flag_in_kick_mode_only(self):
        self.assertTrue(torch.equal(self.critic("ball_touched"), torch.zeros(len(self.is_kick), 1)))
        # Push every ball into the right foot, in both modes.
        robot = self.env.scene["robot"]
        foot = robot.data.body_link_pos_w[:, robot.body_names.index("right_ankle_roll_link")]
        state = torch.zeros(len(foot), 13)
        state[:, 0] = foot[:, 0] + 0.10
        state[:, 1] = foot[:, 1]
        state[:, 2] = BALL_RADIUS
        state[:, 3] = 1.0
        self.ball.write_root_state_to_sim(state)
        obs, *_ = self.env.step(torch.zeros(len(foot), 20))
        touched = obs["critic_kick"][:, term_slice("ball_touched", KICK_ACTOR_TERMS + KICK_CRITIC_EXTRA_TERMS)]
        self.assertTrue(torch.equal(touched.squeeze(1).bool(), self.is_kick))


if __name__ == "__main__":
    unittest.main()
