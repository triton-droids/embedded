"""The gated kick's clip playback, tracking rewards and training setup.

    PYTHONPATH=booster MUJOCO_GL=disable mjlab/.venv/bin/python -m unittest discover -s booster/tests

What must hold, and why:
- The clip is laid onto the robot: at a kick's start the reference root is
  where the robot's root is and faces where it faces. Otherwise every
  tracking reward would start low for a reason the policy cannot fix.
- A robot exactly in the reference pose scores 1 on the pose terms (and
  close to 1 on the velocity terms, which compare against the clip's own
  finite differences), and trips none of the kick terminations; moved off
  the reference, it does.
- The clip plays one frame per step and then hands off to loco; with a
  handoff window the episode then ends as a time-out, not a failure.
- KickPPO trains only the kick part of the actor (and the std) and the whole
  critic: walk mode stays Booster's policy.
"""

from __future__ import annotations

import os
import unittest
from unittest import mock

import torch
from k1_contract import CHECKPOINT
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.utils.lab_api.math import matrix_from_quat

from k1_mjlab import kick_rewards
from k1_mjlab.env_cfg import make_k1_kick_env_cfg
from k1_mjlab.finetune import CRITIC_CHECKPOINT
from k1_mjlab.gated import GatedMLPModel, load_plain_into
from k1_mjlab.kick_train import KickPPO, actor_std_parameters
from k1_mjlab.rl_cfg import ACTION_STD, HIDDEN, KICK_OBS_GROUPS


def make_env(num_envs=8, start_frames=None, **kwargs):
    torch.manual_seed(0)
    cfg = make_k1_kick_env_cfg(kick_probability=1.0, **kwargs)
    cfg.scene.num_envs = num_envs
    if start_frames is not None:
        cfg.commands["task"].start_frames = start_frames
    cfg.seed = 0
    return ManagerBasedRlEnv(cfg=cfg, device="cpu")


def put_robot_on_reference(env, task):
    """Write the reference's current frame into the robot: root pose and
    velocity, joint positions and velocities."""
    robot = env.scene["robot"]
    state = torch.cat(
        [
            task.ref_body_pos_w()[:, 0],
            task.ref_body_quat_w()[:, 0],
            task.ref_body_vel_w()[:, 0],
            task.ref_body_vel_w(angular=True)[:, 0],
        ],
        dim=-1,
    )
    robot.write_root_state_to_sim(state)
    robot.write_joint_state_to_sim(task.ref_joint_pos(), task.ref_joint_vel())
    env.sim.forward()


class ClipPlaybackTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = make_env(handoff_window_s=0.2)
        cls.obs, _ = cls.env.reset()
        cls.task = cls.env.command_manager.get_term("task")

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def test_clip_is_laid_onto_the_robot(self):
        robot = self.env.scene["robot"].data
        ref = self.task.ref_body_pos_w()[:, 0]
        # Frame 1 (one step in): the clip's root barely moves from frame 0.
        torch.testing.assert_close(ref[:, :2], robot.root_link_pos_w[:, :2], rtol=0, atol=0.01)
        # Same heading: the reference's x axis, seen from the robot, points ahead.
        rel = matrix_from_quat(self.task.ref_body_quat_w()[:, 0])
        robot_rot = matrix_from_quat(robot.root_link_quat_w)
        x = torch.einsum("nji,nj->ni", robot_rot, rel[..., 0])
        yaw = torch.atan2(x[:, 1], x[:, 0])
        self.assertLess(yaw.abs().max().item(), 0.05)

    def test_episodes_start_at_different_frames(self):
        lo, hi = self.task.cfg.start_frames
        start = self.task.clip_t - 1  # one command update since the reset
        self.assertTrue(((start >= lo) & (start <= hi)).all())
        self.assertGreater(len(start.unique()), 1)
        self.assertLess(hi, self.task.clip.strike_frame)

    def test_target_is_along_the_kick(self):
        # Paper Eq. 3: 5 m from the ball, along the kick's direction (the
        # clip's, laid onto the robot) turned by the aim.
        ball = self.env.scene["ball"].data.root_link_pos_w
        to_target = self.task.target_w - ball
        torch.testing.assert_close(to_target.norm(dim=-1), torch.full((len(ball),), 5.0), rtol=0, atol=1e-4)
        q = self.task.align_quat  # a pure yaw rotation
        align_yaw = 2 * torch.atan2(q[:, 3], q[:, 0])
        expected = align_yaw + self.task.clip.bearing_w + self.task.aim_angle
        angle = torch.atan2(to_target[:, 1], to_target[:, 0])
        diff = torch.atan2(torch.sin(angle - expected), torch.cos(angle - expected))
        self.assertLess(diff.abs().max().item(), 1e-3)

    def test_ball_offset_comes_from_the_strike(self):
        clip = self.task.clip
        self.assertEqual(clip.foot, "R")
        # The strike is the fastest frame of the right foot, mid-clip.
        self.assertTrue(0.3 * clip.num_frames < clip.strike_frame < 0.7 * clip.num_frames)
        # The ball is ahead of the robot and on the striking (right) side.
        x, y = clip.ball_offset_b.tolist()
        self.assertTrue(0.15 < x < 0.45, x)
        self.assertTrue(-0.15 < y < 0.05, y)

    def test_perfect_tracking_scores_one_and_does_not_terminate(self):
        put_robot_on_reference(self.env, self.task)
        for name, func in kick_rewards.TRACKING_FUNCS.items():
            std = kick_rewards.TRACKING_TERMS[name][1]
            value = func(self.env, std=std)
            floor = 0.85 if "vel" in name else 0.99
            self.assertTrue((value > floor).all(), (name, value))
        for func in (kick_rewards.bad_root_height, kick_rewards.bad_root_tilt, kick_rewards.bad_feet_height):
            self.assertFalse(func(self.env).any(), func.__name__)
        # 0.3 m too high: the root-height termination fires.
        robot = self.env.scene["robot"]
        pose = torch.cat([robot.data.root_link_pos_w, robot.data.root_link_quat_w], dim=-1)
        pose[:, 2] += 0.3
        robot.write_root_link_pose_to_sim(pose)
        self.env.sim.forward()
        self.assertTrue(kick_rewards.bad_root_height(self.env).all())
        self.assertLess(kick_rewards.track_root_pos(self.env, std=0.3).max().item(), 0.4)

    def test_playback_hands_off_and_times_out(self):
        env = make_env(num_envs=2, handoff_window_s=0.2, start_frames=(20, 20))
        try:
            obs, _ = env.reset()
            task = env.command_manager.get_term("task")
            booster = torch.jit.load(str(CHECKPOINT), map_location="cpu").actor
            start = task.clip_t.clone()
            steps_to_end = task.clip.num_frames - int(start[0])
            with torch.no_grad():
                for _ in range(steps_to_end - 1):
                    obs, *_ = env.step(booster(obs["actor"]))
                self.assertTrue(task.is_kick.all())
                self.assertTrue(torch.equal(task.clip_t, start + steps_to_end - 1))
                obs, *_ = env.step(booster(obs["actor"]))
                # Clip over: loco mode, kick observations 0, walk command back.
                self.assertFalse(task.is_kick.any())
                self.assertTrue(torch.equal(obs["actor_kick"], torch.zeros_like(obs["actor_kick"])))
                for _ in range(10):  # 0.2 s window
                    obs, _, terminated, truncated, _ = env.step(booster(obs["actor"]))
            self.assertTrue(truncated.all())
            self.assertFalse(terminated.any())
        finally:
            env.close()


class KickPPOTest(unittest.TestCase):
    def test_only_kick_parameters_train(self):
        env = RslRlVecEnvWrapper(make_env(num_envs=2))
        try:
            obs = env.get_observations()
            dist = {"class_name": "GaussianDistribution", "init_std": ACTION_STD, "std_type": "scalar"}
            actor = GatedMLPModel(obs, KICK_OBS_GROUPS, "actor", 20, hidden_dims=HIDDEN, activation="elu",
                                  obs_normalization=False, distribution_cfg=dist)
            critic = GatedMLPModel(obs, KICK_OBS_GROUPS, "critic", 1, hidden_dims=HIDDEN, activation="elu",
                                   obs_normalization=True)
            # critic_v1 (plain) stands in for the warmed critic here.
            with mock.patch.dict(os.environ, {"K1_KICK_CRITIC": str(CRITIC_CHECKPOINT)}):
                ppo = KickPPO(actor, critic, storage=None, learning_rate=1e-3)
            trainable = {id(p) for p in actor.parameters() if p.requires_grad}
            expected = {id(p) for p in [*actor.kick_parameters(), *actor_std_parameters(actor)]}
            self.assertEqual(trainable, expected)
            in_optimizer = {id(p) for g in ppo.optimizer.param_groups for p in g["params"]}
            self.assertEqual(in_optimizer, expected | {id(p) for p in critic.parameters()})
            # A gated state dict loads back into a gated model unchanged.
            copy = GatedMLPModel(obs, KICK_OBS_GROUPS, "critic", 1, hidden_dims=HIDDEN, activation="elu",
                                 obs_normalization=True)
            critic.mlp[0].kick.weight.data.normal_()
            load_plain_into(copy, critic.state_dict())
            for key, value in critic.state_dict().items():
                self.assertTrue(torch.equal(copy.state_dict()[key], value), key)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
