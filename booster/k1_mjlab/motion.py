"""Kick reference clips: load a retargeted K1 motion (.pt) for mjlab.

The clips come from the video pipeline in ~/UCSD/droid/models (GVHMR -> GMR ->
make_pt.py) and are copied into booster/motions/. A clip is a dict saved with
torch.save:

  joint_pos, joint_vel             (T, 22)     K1 joint order, rad and rad/s
  body_pos_w, body_quat_w          (T, 25, 3/4) world frame, quaternion wxyz
  body_lin_vel_w, body_ang_vel_w   (T, 25, 3)
  fps                              50, the policy rate
  joint_names, body_names          the order of the columns above
  meta                             where it came from and its quality report

mjlab's tracking command (BeyondMimic) reads a .npz whose columns are in the
robot entity's joint and body order, with no names to check against.
``K1MotionCommandCfg`` therefore reads the .pt, puts every column in the
order the running robot reports (by name, so a clip made from a slightly
different model fails loudly instead of tracking the wrong body), writes that
.npz to a temporary folder and hands it to mjlab's unchanged MotionCommand.
A plain .npz is accepted too, as mjlab writes it (no names: assumed in order).
"""

from __future__ import annotations

import copy
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from k1_contract import HERE, JOINTS, POLICY_DT
from mjlab.tasks.tracking.mdp import MotionCommand, MotionCommandCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

MOTION_DIR = HERE / "motions"
ARRAYS = ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")
JOINT_ARRAYS = ARRAYS[:2]


def load_motion(path: str | Path) -> dict:
    """The clip as numpy arrays plus its names, fps checked against the policy."""
    path = Path(path)
    if path.suffix == ".npz":
        data = np.load(path)
        clip = {k: np.asarray(data[k], dtype=np.float32) for k in ARRAYS}
        clip["fps"] = int(data["fps"]) if "fps" in data else round(1 / POLICY_DT)
        clip["joint_names"] = clip["body_names"] = None
        clip["meta"] = {}
    else:
        # weights_only: the file holds tensors, numbers, strings and lists only.
        data = torch.load(path, map_location="cpu", weights_only=True)
        clip = {k: data[k].numpy().astype(np.float32) for k in ARRAYS}
        clip["fps"] = int(data["fps"])
        clip["joint_names"] = list(data["joint_names"])
        clip["body_names"] = list(data["body_names"])
        clip["meta"] = dict(data.get("meta", {}))
    fps = round(1 / POLICY_DT)
    if clip["fps"] != fps:
        raise ValueError(f"{path.name}: {clip['fps']} fps, the policy runs at {fps}; re-run make_pt.py")
    frames = clip["joint_pos"].shape[0]
    for k in ARRAYS:
        if clip[k].shape[0] != frames:
            raise ValueError(f"{path.name}: {k} has {clip[k].shape[0]} frames, joint_pos {frames}")
    if clip["joint_names"] is not None and clip["joint_names"] != JOINTS:
        raise ValueError(f"{path.name}: joint order is not k1_contract.JOINTS: {clip['joint_names']}")
    return clip


def reorder(clip: dict, joint_names: list[str], body_names: list[str]) -> dict[str, np.ndarray]:
    """The clip's arrays with columns in the given (robot) joint and body order."""
    out = {}
    src_j = clip["joint_names"] or joint_names
    src_b = clip["body_names"] or body_names
    missing = [n for n in joint_names if n not in src_j] + [n for n in body_names if n not in src_b]
    if missing:
        raise ValueError(f"clip has no data for {missing}")
    if clip["body_names"] is None and clip["body_pos_w"].shape[1] != len(body_names):
        raise ValueError(f".npz has {clip['body_pos_w'].shape[1]} bodies, robot {len(body_names)}")
    j = [src_j.index(n) for n in joint_names]
    b = [src_b.index(n) for n in body_names]
    for k in ARRAYS:
        out[k] = clip[k][:, j] if k in JOINT_ARRAYS else clip[k][:, b]
    out["fps"] = np.array(clip["fps"])
    return out


@dataclass(kw_only=True)
class K1MotionCommandCfg(MotionCommandCfg):
    """mjlab's MotionCommandCfg, but ``motion_file`` may be a .pt clip."""

    def build(self, env: ManagerBasedRlEnv) -> MotionCommand:
        robot = env.scene[self.entity_name]
        clip = load_motion(self.motion_file)
        arrays = reorder(clip, list(robot.joint_names), list(robot.body_names))
        folder = Path(tempfile.mkdtemp(prefix="k1_motion_"))
        npz = folder / (Path(self.motion_file).stem + ".npz")
        np.savez(npz, **arrays)
        cfg = copy.copy(self)
        cfg.motion_file = str(npz)
        return MotionCommand(cfg, env)
