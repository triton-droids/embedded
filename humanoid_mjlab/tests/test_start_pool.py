"""Get-up start pool: yaw augmentation keeps the tilt, and bad pool files are rejected.

Run from embedded: PYTHONPATH=humanoid_mjlab/src mjlab/.venv/bin/python -m unittest discover -s humanoid_mjlab/tests
No environment is built.
"""

import math
import tempfile
import unittest
from pathlib import Path

import torch
from mjlab.utils.lab_api.math import quat_apply_inverse, quat_from_euler_xyz

from humanoid_mjlab.tasks.getup import start_pool as sp

DOWN = torch.tensor([0.0, 0.0, -1.0])


def gravity_in_body(quat):
    return quat_apply_inverse(quat, DOWN.expand(len(quat), 3))


class YawRotationTest(unittest.TestCase):
    def test_tilt_is_kept(self):
        # Lying poses: face up, face down, on a side, tilted.
        roll = torch.tensor([0.0, 0.0, math.pi / 2, 0.4])
        pitch = torch.tensor([-math.pi / 2, math.pi / 2, 0.0, 1.2])
        quat = quat_from_euler_xyz(roll, pitch, torch.zeros(4))
        yaw = torch.tensor([0.3, -2.0, math.pi, 1.0])
        turned = sp.yaw_rotated(quat, yaw)
        # Gravity seen from the body (which side is down) does not change with heading.
        torch.testing.assert_close(gravity_in_body(turned), gravity_in_body(quat))
        torch.testing.assert_close(turned.norm(dim=1), torch.ones(4))

    def test_identity_becomes_pure_yaw(self):
        identity = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        turned = sp.yaw_rotated(identity, torch.tensor([math.pi / 2]))
        expected = torch.tensor([[math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)]])
        torch.testing.assert_close(turned, expected)


class LoadTest(unittest.TestCase):
    def setUp(self):
        sp._CACHE.clear()
        self.dir = tempfile.TemporaryDirectory()
        self.names = ["a_joint", "b_joint"]

    def tearDown(self):
        self.dir.cleanup()

    def write(self, **overrides):
        pool = {
            "format": sp.POOL_FORMAT,
            "joint_names": self.names,
            "root_pos": torch.zeros(3, 3),
            "root_quat": torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(3, 1),
            "joint_pos": torch.zeros(3, 2),
            "motor_target": torch.zeros(3, 2),
        }
        pool.update(overrides)
        path = Path(self.dir.name) / f"pool_{len(list(Path(self.dir.name).iterdir()))}.pt"
        torch.save(pool, path)
        return path

    def test_loads(self):
        pool = sp.load_start_pool(self.write(), "cpu", self.names)
        self.assertEqual(pool["joint_pos"].shape, (3, 2))

    def test_missing_file_explains_how_to_make_it(self):
        with self.assertRaisesRegex(FileNotFoundError, "make_getup_start_pool"):
            sp.load_start_pool(Path(self.dir.name) / "missing.pt", "cpu", self.names)

    def test_joint_order_must_match(self):
        with self.assertRaisesRegex(ValueError, "joint order"):
            sp.load_start_pool(self.write(), "cpu", list(reversed(self.names)))

    def test_format_must_match(self):
        with self.assertRaisesRegex(ValueError, "format"):
            sp.load_start_pool(self.write(format=0), "cpu", self.names)


if __name__ == "__main__":
    unittest.main()
