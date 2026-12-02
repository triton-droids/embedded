"""Walking reset fitted to the current MJCF; validate after geometry changes.

Knees bend 38 degrees (as G1's knees-bent keyframe), elbows 0.08 rad. Hip/ankle
angles and root height were solved by scripts/fit_crouch.py with native MuJoCo
kinematics: upright torso, level soles side by side, closed connect constraints,
and COM centered fore/aft between the soles. The legs are not mirror images, so
the left sole starts 1.00 mm and the right 5.55 mm above the ground.
The zero-pose robot adapter remains available for its original standing check.
"""

import math
import re
import xml.etree.ElementTree as ET
from copy import deepcopy

from mjlab.entity import EntityCfg

from humanoid_mjlab.robot.model import ROBOT_CFG, ROBOT_XML

JOINT_TARGET_MARGIN = 0.03  # radians inside mechanical stops
# Conservative crank travel, within the linkage's driven branch near zero.
ANKLE_CRANK_TARGET_RANGE = (-0.5, 0.5)
CROUCH_HEIGHT = 0.6407340130493205
CROUCH_JOINT_POS = {
    "left_hip1_joint": 0.3464370706569886,
    "left_hip2_joint": 0.0032783201876873955,
    "left_thigh_joint": 0.0,
    "left_knee_joint": -0.6632251157578453,
    "left_ankle_joint": 0.3167366097725307,
    "left_ankle_crank_joint": 0.3123829989416854,
    "left_ankle_rod_joint": -0.31213641957139804,
    "right_hip1_joint": 0.3241024539176362,
    "right_hip2_joint": -0.0031287525438400744,
    "right_thigh_joint": 0.0,
    "right_knee_joint": -0.6632251157578453,
    "right_ankle_joint": 0.33881406189334023,
    "right_ankle_crank_joint": 0.3340553629137243,
    "right_ankle_rod_joint": -0.3337081950915182,
    "left_shoulder_pitch_joint": 0.0,
    "left_shoulder_roll_joint": 0.0,
    "left_shoulder_yaw_joint": 0.0,
    "left_elbow_joint": 0.08,
    "right_shoulder_pitch_joint": 0.0,
    "right_shoulder_roll_joint": 0.0,
    "right_shoulder_yaw_joint": 0.0,
    "right_elbow_joint": 0.08,
}


def walking_robot_cfg() -> EntityCfg:
    cfg = deepcopy(ROBOT_CFG)
    cfg.init_state = EntityCfg.InitialStateCfg(
        pos=(0.0, 0.0, CROUCH_HEIGHT),
        joint_pos=CROUCH_JOINT_POS.copy(),
        joint_vel={".*": 0.0},
    )
    # A crouch cannot rely on the knee extension stops for support. These gains
    # hold it in the native 10 s check without changing peak torque limits.
    for actuator in cfg.articulation.actuators:
        if any(
            "hip" in n or "knee" in n or "thigh" in n
            for n in actuator.target_names_expr
        ):
            actuator.stiffness = 400.0
            actuator.damping = 10.0
        elif any("ankle" in n for n in actuator.target_names_expr):
            actuator.stiffness = 300.0
            actuator.damping = 6.0
    return cfg


def joint_target_bounds(patterns: tuple[str, ...]) -> dict[str, tuple[float, float]]:
    """Absolute position bounds, applied AFTER action scaling and default offset.

    Read limits from the MJCF rather than duplicating them. Continuous shoulder
    pitch joints have no mechanical stop; passive linkage joints get no actions.
    """
    bounds = {}
    for joint in ET.parse(ROBOT_XML).getroot().findall(".//worldbody//joint"):
        name = joint.attrib["name"]
        if not any(re.fullmatch(pattern, name) for pattern in patterns):
            continue
        if name.endswith("_ankle_crank_joint"):
            bounds[name] = ANKLE_CRANK_TARGET_RANGE
        elif "range" in joint.attrib and joint.get("limited") != "false":
            lo, hi = map(float, joint.attrib["range"].split())
            bounds[name] = (lo + JOINT_TARGET_MARGIN, hi - JOINT_TARGET_MARGIN)
        if name in bounds:
            lo, hi = bounds[name]
            if not lo < CROUCH_JOINT_POS[name] < hi:
                raise ValueError(f"Crouch target outside margins: {name}")
    return bounds


def continuous_joints(patterns: tuple[str, ...]) -> tuple[str, ...]:
    """Joints whose angle wraps around: no range in the MJCF (shoulder pitch turns freely)
    or a range of a full turn (shoulder yaw, -pi to pi, where -pi and pi are the same
    pose). Angle errors on these must be wrapped to [-pi, pi]. The ankle crank is
    unlimited in the MJCF but has a range and is held by the four-bar: not continuous."""
    names = []
    for joint in ET.parse(ROBOT_XML).getroot().findall(".//worldbody//joint"):
        name = joint.attrib["name"]
        if not any(re.fullmatch(pattern, name) for pattern in patterns):
            continue
        if "range" not in joint.attrib:
            names.append(name)
        else:
            lo, hi = map(float, joint.attrib["range"].split())
            if hi - lo >= 2 * math.pi - 1e-3:
                names.append(name)
    return tuple(names)
