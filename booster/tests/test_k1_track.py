"""Kick clips (booster/motions/*.pt) and the kick tracking task.

    PYTHONPATH=booster MUJOCO_GL=disable mjlab/.venv/bin/python -m unittest booster/tests/test_k1_track.py

What must hold, and why:
- Every clip is 50 fps in k1_contract.JOINTS order, with names for every column.
- A clip's body poses are what embedded's K1 model computes from its own
  root pose and joint angles (to 1 mm). This catches a clip made from another
  model (GMR's K1 has its hips 1.5 cm higher; make_pt.py corrects that) or
  columns in the wrong order.
- In the environment the reference is the clip, in the robot's body order,
  and a reset puts the robot on the reference pose.
"""

from __future__ import annotations

import unittest

import mujoco
import numpy as np
import torch
from k1_contract import JOINTS
from k1_mjlab.motion import MOTION_DIR, load_motion, reorder
from k1_mjlab.robot import get_spec
from k1_mjlab.track_cfg import DEFAULT_CLIP, TRACKED_BODIES, make_k1_track_env_cfg
from mjlab.envs import ManagerBasedRlEnv

CLIPS = sorted(MOTION_DIR.glob("*.pt"))


class ClipTest(unittest.TestCase):
    def test_there_are_clips(self):
        self.assertIn(DEFAULT_CLIP, CLIPS)

    def test_format(self):
        for path in CLIPS:
            with self.subTest(clip=path.name):
                clip = load_motion(path)
                T = clip["joint_pos"].shape[0]
                self.assertEqual(clip["fps"], 50)
                self.assertEqual(clip["joint_names"], JOINTS)
                self.assertEqual(clip["joint_pos"].shape, (T, len(JOINTS)))
                self.assertEqual(clip["body_quat_w"].shape, (T, len(clip["body_names"]), 4))
                q = np.linalg.norm(clip["body_quat_w"], axis=-1)
                np.testing.assert_allclose(q, 1.0, atol=1e-4)

    def test_bodies_match_embedded_model(self):
        model = get_spec().compile()
        data = mujoco.MjData(model)
        names = [model.body(i).name for i in range(1, model.nbody)]
        for path in CLIPS:
            with self.subTest(clip=path.name):
                clip = load_motion(path)
                arrays = reorder(clip, JOINTS, names)
                worst = 0.0
                for t in range(arrays["joint_pos"].shape[0]):
                    data.qpos[:3] = arrays["body_pos_w"][t, 0]
                    data.qpos[3:7] = arrays["body_quat_w"][t, 0]
                    data.qpos[7:] = arrays["joint_pos"][t]
                    mujoco.mj_kinematics(model, data)
                    err = np.abs(data.xpos[1:] - arrays["body_pos_w"][t]).max()
                    worst = max(worst, float(err))
                self.assertLess(worst, 1e-3, f"body positions off by {worst * 1000:.1f} mm")


class TrackEnvTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cfg = make_k1_track_env_cfg()
        cfg.scene.num_envs = 4
        cfg.events.pop("push_robot", None)
        cls.env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
        cls.env.reset()
        cls.cmd = cls.env.command_manager.get_term("motion")
        cls.robot = cls.env.scene["robot"]
        cls.clip = load_motion(DEFAULT_CLIP)

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def test_reference_is_the_clip(self):
        arrays = reorder(self.clip, list(self.robot.joint_names), list(self.robot.body_names))
        motion = self.cmd.motion
        np.testing.assert_allclose(motion.joint_pos.numpy(), arrays["joint_pos"], atol=1e-6)
        ids = [list(self.robot.body_names).index(n) for n in TRACKED_BODIES]
        np.testing.assert_allclose(motion.body_pos_w.numpy(), arrays["body_pos_w"][:, ids], atol=1e-6)
        self.assertEqual(motion.time_step_total, self.clip["joint_pos"].shape[0])

    def test_reset_puts_robot_on_reference(self):
        # Reference state init adds up to 0.1 rad joint noise, and the
        # encoder_bias event up to 0.01 rad on the measured angle; within that
        # the robot starts where the clip is.
        err = (self.robot.data.joint_pos - self.cmd.joint_pos).abs().max().item()
        self.assertLess(err, 0.1 + 0.01 + 1e-3)

    def test_steps(self):
        act = torch.zeros(self.env.num_envs, self.env.action_manager.total_action_dim)
        for _ in range(10):
            obs, rew, *_ = self.env.step(act)
        self.assertEqual(self.env.action_manager.total_action_dim, 20)
        self.assertTrue(torch.isfinite(rew).all())
        self.assertTrue(all(torch.isfinite(v).all() for v in obs.values()))


if __name__ == "__main__":
    unittest.main()
