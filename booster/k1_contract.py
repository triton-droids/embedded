"""Booster K1 walking-policy contract: one source for every script and env.

These are the numbers ``policies/k1_walk.pt`` was trained with, taken from
booster_deploy (commit 7bb1462): ``tasks/locomotion/locomotion.py``
(K1LocomotionPolicyCfg) and ``tasks/locomotion/robots/k1/__init__.py``
(K1WalkControllerCfg). The standalone runner (k1_walk.py) and the mjlab
environment (k1_mjlab/) both import them, so the two cannot drift apart. A
policy fine-tuned from k1_walk.pt (a kick, for example) must keep them too,
or Booster's deployment code will feed it the wrong inputs on the robot.

Only numpy is imported here, so any environment can use this file.
"""

from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MJCF = HERE / "assets" / "K1" / "K1_22dof.xml"
CHECKPOINT = HERE / "policies" / "k1_walk.pt"
KICK_POLICY = HERE / "policies" / "k1_kick.pt"  # the current kick (it names its clip)

POLICY_DT = 0.02
DECIMATION = 10

# MJCF joint order (= Booster's "real" order and the actuator order).
JOINTS = [
    "aahead_yaw_joint", "aahead_pitch_joint",
    "aaleft_shoulder_pitch_joint", "left_shoulder_roll_joint",
    "left_elbow_pitch_joint", "left_elbow_yaw_joint",
    "aaright_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_elbow_pitch_joint", "right_elbow_yaw_joint",
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_pitch_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_pitch_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
]
DEFAULT_POS = np.array([
    0, 0,
    0.2, -1.25, 0, -0.5,
    0.2, 1.25, 0, 0.5,
    -0.15, 0, 0, 0.3, -0.15, 0,
    -0.15, 0, 0, 0.3, -0.15, 0,
], dtype=np.float32)
KP = np.array([
    4, 4,
    20, 20, 20, 20,
    20, 20, 20, 20,
    100, 100, 100, 100, 65, 65,
    100, 100, 100, 100, 65, 65,
], dtype=np.float32)
KD = np.array([
    1, 1,
    2, 2, 2, 2,
    2, 2, 2, 2,
    2, 2, 2, 2, 1, 1,
    2, 2, 2, 2, 1, 1,
], dtype=np.float32)
EFFORT_LIMIT = np.array([
    6, 6,
    14, 14, 14, 14,
    14, 14, 14, 14,
    30, 20, 15, 35, 24, 15,
    30, 20, 15, 35, 24, 15,
], dtype=np.float32)

# Order of the policy's joint inputs and outputs (IsaacLab breadth-first order).
POLICY_JOINTS = [
    "aaleft_shoulder_pitch_joint", "aaright_shoulder_pitch_joint",
    "left_hip_pitch_joint", "right_hip_pitch_joint",
    "left_shoulder_roll_joint", "right_shoulder_roll_joint",
    "left_hip_roll_joint", "right_hip_roll_joint",
    "left_elbow_pitch_joint", "right_elbow_pitch_joint",
    "left_hip_yaw_joint", "right_hip_yaw_joint",
    "left_elbow_yaw_joint", "right_elbow_yaw_joint",
    "left_knee_pitch_joint", "right_knee_pitch_joint",
    "left_ankle_pitch_joint", "right_ankle_pitch_joint",
    "left_ankle_roll_joint", "right_ankle_roll_joint",
]
POLICY_TO_MJ = np.array([JOINTS.index(n) for n in POLICY_JOINTS])

HISTORY = 10
ACTION_SCALE = 0.25
DOF_VEL_SCALE = 0.1
ACTION_FILTER = 0.8
ARM_FIX_JOINT = JOINTS.index("right_elbow_pitch_joint")
ARM_FIX_OFFSET = 0.2
CLIP = 100.0

# Command ranges used by Booster's joystick mapping.
VX_RANGE = (-0.3, 1.6)
VY_MAX = 0.3
VYAW_MAX = 1.8
