"""Checks that the mjlab K1 environment matches Booster's policy contract.

    PYTHONPATH=booster MUJOCO_GL=disable mjlab/.venv/bin/python -m unittest discover -s booster/tests

The environment is compared with booster/k1_walk.py, which itself was checked
against Booster's own controller (actions within 3e-6 on identical states).
"""

from __future__ import annotations

import unittest

import mujoco
import numpy as np
import torch

import k1_walk
from k1_contract import (
    ACTION_FILTER,
    CHECKPOINT,
    DEFAULT_POS,
    EFFORT_LIMIT,
    JOINTS,
    KD,
    KP,
    POLICY_JOINTS,
)
from k1_mjlab.critic_only import load_booster_actor
from k1_mjlab.env_cfg import make_k1_walk_env_cfg
from k1_mjlab.mdp import FRAME_SIZE
from k1_mjlab.robot import FOOT_SITES, k1_robot_cfg
from mjlab.envs import ManagerBasedRlEnv


class RobotTest(unittest.TestCase):
    def test_gains_limits_and_sites(self):
        entity = k1_robot_cfg().build()
        model = entity.spec.compile()
        self.assertEqual(model.nu, len(JOINTS))
        self.assertEqual(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ground"), -1)
        for site in FOOT_SITES:
            self.assertGreaterEqual(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site), 0)
        gains = {}
        for actuator in entity.actuators:
            for name in actuator.target_names:
                gains[name] = (actuator.cfg.stiffness, actuator.cfg.damping, actuator.cfg.effort_limit)
        for name, kp, kd, limit in zip(JOINTS, KP, KD, EFFORT_LIMIT):
            self.assertEqual(gains[name], (kp, kd, limit), name)


class EnvTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = make_k1_walk_env_cfg()
        cfg.scene.num_envs = 2
        cls.env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
        cls.actor = torch.jit.load(str(CHECKPOINT), map_location="cpu").actor

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def test_frame_matches_standalone_runner(self):
        """Same robot state in, same 69 numbers out as booster/k1_walk.py."""
        env = self.env
        obs, _ = env.reset()
        self.assertEqual(obs["actor"].shape, (2, 10 * FRAME_SIZE))
        for _ in range(30):  # walk a little so nothing is at its default
            env.command_manager.get_term("twist").vel_command_b[:] = torch.tensor([0.6, 0.1, 0.4])
            with torch.no_grad():
                obs, *_ = env.step(self.actor(obs["actor"]))
        data = env.scene["robot"].data
        frame = obs["actor"][0, -FRAME_SIZE:].numpy()

        model, mj = k1_walk.make_sim()
        mj.qpos[:3] = data.root_link_pos_w[0].numpy()
        mj.qpos[3:7] = data.root_link_quat_w[0].numpy()
        mj.qpos[7:] = data.joint_pos[0].numpy()
        mj.qvel[:3] = data.root_link_lin_vel_w[0].numpy()
        mj.qvel[3:6] = data.root_link_ang_vel_b[0].numpy()
        mj.qvel[6:] = data.joint_vel[0].numpy()
        policy = k1_walk.K1WalkPolicy()
        policy.last_action = env.action_manager.get_term("joint_pos").raw_action[0].numpy()
        command = env.command_manager.get_command("twist")[0].numpy()
        expected = policy.observation(mj, command)
        np.testing.assert_allclose(frame, expected, atol=1e-5)

    def test_history_is_oldest_first_and_repeats_first_frame(self):
        obs, _ = self.env.reset()
        frames = obs["actor"][0].reshape(10, FRAME_SIZE)
        for i in range(1, 10):  # right after reset all ten frames are the same
            torch.testing.assert_close(frames[i], frames[0])
        with torch.no_grad():
            obs, *_ = self.env.step(self.actor(obs["actor"]))
        frames_after = obs["actor"][0].reshape(10, FRAME_SIZE)
        torch.testing.assert_close(frames_after[:9], frames[1:])  # shifted by one

    def test_action_targets_match_standalone_runner(self):
        """One action from reset: same filtered joint targets as k1_walk.py."""
        self.env.reset()
        action = torch.linspace(-1.0, 1.0, len(POLICY_JOINTS)).repeat(2, 1)
        term = self.env.action_manager.get_term("joint_pos")
        term.process_actions(action)
        ours = term._filtered[0].numpy()
        expected = DEFAULT_POS.copy()
        mj_action = np.zeros(len(JOINTS), dtype=np.float32)
        mj_action[k1_walk.POLICY_TO_MJ] = action[0].numpy()
        mj_action[k1_walk.ARM_FIX_JOINT] -= k1_walk.ARM_FIX_OFFSET
        scale = np.zeros(len(JOINTS), dtype=np.float32)
        scale[k1_walk.POLICY_TO_MJ] = k1_walk.ACTION_SCALE
        expected += ACTION_FILTER * (DEFAULT_POS + mj_action * scale - DEFAULT_POS)
        np.testing.assert_allclose(ours, expected, atol=1e-6)
        self.env.reset()


class ActorLoadTest(unittest.TestCase):
    def test_loaded_actor_reproduces_booster(self):
        class Actor(torch.nn.Module):  # what load_booster_actor needs of rsl_rl's MLPModel
            obs_normalization = False

            def __init__(self):
                super().__init__()
                dims = (690, 512, 256, 128)
                layers = []
                for a, b in zip(dims, dims[1:]):
                    layers += [torch.nn.Linear(a, b), torch.nn.ELU()]
                self.mlp = torch.nn.Sequential(*layers, torch.nn.Linear(128, 20))

        actor = Actor()
        load_booster_actor(actor)
        booster = torch.jit.load(str(CHECKPOINT), map_location="cpu").actor
        x = torch.randn(4, 690)
        with torch.no_grad():
            torch.testing.assert_close(actor.mlp(x), booster(x))


if __name__ == "__main__":
    unittest.main()
