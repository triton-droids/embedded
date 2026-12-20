"""The kick clips in booster/motions/ (made in ~/UCSD/droid/models).

    PYTHONPATH=booster MUJOCO_GL=disable mjlab/.venv/bin/python -m unittest booster/tests/test_k1_clips.py

What must hold, and why:
- Every clip loads (load_clip: 50 fps, k1_contract.JOINTS order, same frame
  count everywhere) and its quaternions are unit length.
- Every tracked body is in every clip.
- A clip's body poses are what embedded's K1 model computes from the clip's
  own root pose and joint angles (to 1 mm). This catches a clip made from
  another model (GMR's K1 has its hips 1.5 cm higher; make_pt.py corrects
  that) or columns in the wrong order.
- Every kick policy in booster/policies names a clip that is in motions/,
  and policy_clip reads it (k1_kick.pt: the swing15 clip); a checkpoint
  without the key gets DEFAULT_KICK_CLIP.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import mujoco
import numpy as np
import torch
from k1_contract import HERE, JOINTS, KICK_POLICY

from k1_mjlab.kick import DEFAULT_KICK_CLIP, policy_clip
from k1_mjlab.kick_clip import MOTION_DIR, TRACKED_BODIES, load_clip
from k1_mjlab.robot import get_spec

CLIPS = sorted(MOTION_DIR.glob("*.pt"))


class ClipTest(unittest.TestCase):
    def test_default_clip_is_there(self):
        self.assertIn(DEFAULT_KICK_CLIP, CLIPS)

    def test_kick_policies_name_their_clip(self):
        policies = [p for p in (HERE / "policies").glob("k1_kick*.pt") if "critic" not in p.name]
        self.assertIn(KICK_POLICY, policies)
        for path in policies:
            with self.subTest(policy=path.name):
                self.assertIn(policy_clip(path), CLIPS)
        self.assertEqual(policy_clip(KICK_POLICY).name, "kick_R_p000_t01_swing15.pt")
        with tempfile.TemporaryDirectory() as tmp:  # a training checkpoint: no "clip"
            bare = Path(tmp) / "model_0.pt"
            torch.save({"actor_state_dict": {}}, bare)
            self.assertEqual(policy_clip(bare), DEFAULT_KICK_CLIP)

    def test_format(self):
        for path in CLIPS:
            with self.subTest(clip=path.name):
                clip = load_clip(path)
                self.assertTrue(set(TRACKED_BODIES) <= set(clip["body_names"]))
                q = clip["body_quat_w"].norm(dim=-1)
                np.testing.assert_allclose(q.numpy(), 1.0, atol=1e-4)

    def test_bodies_match_embedded_model(self):
        model = get_spec().compile()
        data = mujoco.MjData(model)
        names = [model.body(i).name for i in range(1, model.nbody)]
        for path in CLIPS:
            with self.subTest(clip=path.name):
                clip = load_clip(path)
                self.assertEqual(list(clip["joint_names"]), JOINTS)
                b = [list(clip["body_names"]).index(n) for n in names]
                pos = clip["body_pos_w"][:, b].numpy()
                root = list(clip["body_names"]).index("trunk")
                worst = 0.0
                for t in range(pos.shape[0]):
                    data.qpos[:3] = clip["body_pos_w"][t, root].numpy()
                    data.qpos[3:7] = clip["body_quat_w"][t, root].numpy()
                    data.qpos[7:] = clip["joint_pos"][t].numpy()
                    mujoco.mj_kinematics(model, data)
                    worst = max(worst, float(np.abs(data.xpos[1:] - pos[t]).max()))
                self.assertLess(worst, 1e-3, f"body positions off by {worst * 1000:.1f} mm")


if __name__ == "__main__":
    unittest.main()
