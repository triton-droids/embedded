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

    def crouch(self, joint_pos, gravity, root_z, wrap=("a",)):
        asset = SimpleNamespace(name="robot", joint_ids=slice(None))
        env = fake_env(
            root_z=root_z,
            feet_found=[[1, 1]] * len(root_z),
            others_found=[[0]] * len(root_z),
            joint_pos=joint_pos,
            gravity=gravity,
        )
        env.scene["robot"].joint_names = ["a", "b"]
        env.device = "cpu"
        term = mdp.crouch_pose(None, env)
        return term(env, asset, joint_scale=0.3, tilt_scale=0.34, min_height=0.55, wrap_joints=wrap)

    def test_crouch_pose_kernel_and_gate(self):
        tilt = math.sin(math.radians(20.0))
        up = [0.0, 0.0, -1.0]
        out = self.crouch(
            joint_pos=[[0.0, 0.0], [0.0, 0.3], [0.0, 0.0], [0.0, 0.0]],
            gravity=[up, up, [tilt, 0.0, -math.cos(math.radians(20.0))], up],
            root_z=[0.6, 0.6, 0.6, 0.3],
        )
        cauchy = lambda x, s: 1.0 / (1.0 + (x / s) ** 2)  # noqa: E731
        expected = torch.tensor([1.0, (1.0 + 0.5) / 2, cauchy(tilt, 0.34), 0.0])
        torch.testing.assert_close(out, expected)

    def test_continuous_joint_error_is_wrapped(self):
        # Joint "a" (continuous) a full turn away is on target; joint "b" is not wrapped.
        out = self.crouch(joint_pos=[[2 * math.pi, 0.0], [0.0, 2 * math.pi]], gravity=None, root_z=[0.6, 0.6])
        self.assertAlmostEqual(out[0].item(), 1.0, places=5)
        self.assertLess(out[1].item(), 0.51)

    def test_one_far_joint_costs_only_its_share(self):
        # The old exp(-0.5 * sum d^2) gave exp(-0.5 * 9) = 0.011 for one joint 3 rad off.
        out = self.crouch(joint_pos=[[0.0, 3.0]], gravity=None, root_z=[0.6], wrap=())
        self.assertGreater(out.item(), 0.5)


class SettingsTest(unittest.TestCase):
    def test_stage2_starts_below_the_crouch(self):
        from humanoid_mjlab.robot.crouch import CROUCH_HEIGHT

        self.assertLess(env_cfg.STAGE2_HEIGHT, CROUCH_HEIGHT)
        self.assertLess(env_cfg.TASK_HEIGHT_TARGET, CROUCH_HEIGHT)


if __name__ == "__main__":
    unittest.main()
