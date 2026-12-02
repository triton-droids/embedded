"""Get-up v2 rewards (after HoST): tolerance kernel, stage-2 gate, post-task terms.

Run from embedded: PYTHONPATH=humanoid_mjlab/src mjlab/.venv/bin/python -m unittest discover -s humanoid_mjlab/tests
No environment is built: a stand-in env feeds the reward functions.
"""

import math
import unittest
from types import SimpleNamespace

import torch

from humanoid_mjlab.tasks.getup import env_cfg, mdp


def fake_env(root_z, feet_found, others_found, joint_pos=None, gravity=None):
    n = len(root_z)
    joint_pos = torch.zeros(n, 2) if joint_pos is None else torch.tensor(joint_pos)
    data = SimpleNamespace(
        root_link_pos_w=torch.tensor([[0.0, 0.0, z] for z in root_z]),
        joint_pos=joint_pos,
        default_joint_pos=torch.zeros_like(joint_pos),
        projected_gravity_b=torch.tensor(gravity or [[0.0, 0.0, -1.0]] * n),
    )
    scene = {
        "robot": SimpleNamespace(data=data),
        "feet": SimpleNamespace(data=SimpleNamespace(found=torch.tensor(feet_found))),
        "body": SimpleNamespace(data=SimpleNamespace(found=torch.tensor(others_found))),
    }
    return SimpleNamespace(scene=scene)


class ToleranceTest(unittest.TestCase):
    def test_one_above_lower_value_at_margin_below(self):
        x = torch.tensor([0.7, 0.58, 0.08, 0.33])
        out = mdp._tolerance(x, lower=0.58, margin=0.5, value_at_margin=0.1)
        self.assertAlmostEqual(out[0].item(), 1.0)
        self.assertAlmostEqual(out[1].item(), 1.0)
        self.assertAlmostEqual(out[2].item(), 0.1, places=5)  # exactly one margin below
        self.assertTrue(0.1 < out[3].item() < 1.0)  # half a margin below


class PostTaskTest(unittest.TestCase):
    def test_both_feet_needs_both_soles_nothing_else_and_stage2(self):
        env = fake_env(
            root_z=[0.6, 0.6, 0.6, 0.3],
            feet_found=[[1, 1], [1, 0], [1, 1], [1, 1]],
            others_found=[[0, 0], [0, 0], [0, 1], [0, 0]],
        )
        out = mdp.both_feet_on_ground(env, "feet", "body", min_height=0.55)
        # standing on both; one leg; a knee down too; both soles but still low (stage 1)
        torch.testing.assert_close(out, torch.tensor([1.0, 0.0, 0.0, 0.0]))

    def test_crouch_pose_kernel_and_gate(self):
        asset = SimpleNamespace(name="robot", joint_ids=slice(None))
        tilt = math.sin(math.radians(20.0))
        env = fake_env(
            root_z=[0.6, 0.6, 0.6, 0.3],
            feet_found=[[1, 1]] * 4,
            others_found=[[0]] * 4,
            joint_pos=[[0.0, 0.0], [0.3, 0.0], [0.0, 0.0], [0.0, 0.0]],
            gravity=[[0, 0, -1.0], [0, 0, -1.0], [tilt, 0, -math.cos(math.radians(20.0))], [0, 0, -1.0]],
        )
        out = mdp.crouch_pose(env, asset, joint_coef=0.5, tilt_coef=5.0, min_height=0.55)
        expected = torch.tensor([1.0, math.exp(-0.5 * 0.09), math.exp(-5.0 * tilt**2), 0.0])
        torch.testing.assert_close(out, expected)


class SettingsTest(unittest.TestCase):
    def test_stage2_starts_below_the_crouch(self):
        from humanoid_mjlab.robot.crouch import CROUCH_HEIGHT

        self.assertLess(env_cfg.STAGE2_HEIGHT, CROUCH_HEIGHT)
        self.assertLess(env_cfg.TASK_HEIGHT_TARGET, CROUCH_HEIGHT)


if __name__ == "__main__":
    unittest.main()
