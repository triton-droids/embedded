"""ROS 2 (+Y forward, ankle_joint) <-> mjlab (+X forward, ankle_crank_joint) contract bridge.

Kept dependency-free of mjlab so both mjlab training sessions and CPU/ROS 2
deployment environments can import the exact joint contract, coordinate transforms,
and ONNX inference wrapper.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Sequence

import numpy as np

EMBEDDED_ROOT = Path(__file__).resolve().parents[3]
ROBOT_XML = EMBEDDED_ROOT / "simplified" / "mjcf" / "full_body.xml"

# Canonical 18 actuated motor joints in full_body.xml / mjlab motor_joints() order.
MOTOR_JOINT_NAMES: tuple[str, ...] = (
    "left_hip1_joint",
    "left_hip2_joint",
    "left_thigh_joint",
    "left_knee_joint",
    "left_ankle_crank_joint",
    "right_hip1_joint",
    "right_hip2_joint",
    "right_thigh_joint",
    "right_knee_joint",
    "right_ankle_crank_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
)

PASSIVE_JOINT_NAMES: tuple[str, ...] = (
    "left_ankle_joint",
    "left_ankle_rod_joint",
    "right_ankle_joint",
    "right_ankle_rod_joint",
)

# 38-degree knee crouch pose (matches humanoid_mjlab.robot.crouch.CROUCH_JOINT_POS).
CROUCH_HEIGHT = 0.6407340130493205
CROUCH_JOINT_POS: dict[str, float] = {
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

# Walking action scales (matches humanoid_mjlab.tasks.walk.env_cfg.ACTION_SCALE).
WALK_ACTION_SCALE: dict[str, float] = {
    ".*_hip1_joint": 0.25,
    ".*_hip2_joint": 0.15,
    ".*_thigh_joint": 0.15,
    ".*_knee_joint": 0.35,
    ".*_ankle_crank_joint": 0.10,
    ".*_shoulder_pitch_joint": 0.20,
    ".*_shoulder_roll_joint": 0.15,
    ".*_shoulder_yaw_joint": 0.15,
    ".*_elbow_joint": 0.20,
}

# PD gains & effort limits (matches humanoid_mjlab.robot.model).
PD_GAINS: dict[str, tuple[float, float, float]] = {
    ".*_hip1_joint": (100.0, 1.0, 120.0),
    ".*_hip2_joint": (100.0, 1.0, 60.0),
    ".*_thigh_joint": (100.0, 1.0, 60.0),
    ".*_knee_joint": (80.0, 1.0, 120.0),
    ".*_ankle_crank_joint": (150.0, 3.0, 17.0),
    ".*_shoulder_pitch_joint": (40.0, 2.0, 60.0),
    ".*_shoulder_roll_joint": (40.0, 2.0, 60.0),
    ".*_shoulder_yaw_joint": (40.0, 2.0, 17.0),
    ".*_elbow_joint": (40.0, 2.0, 17.0),
}

JOINT_TARGET_MARGIN = 0.03
ANKLE_CRANK_TARGET_RANGE = (-0.5, 0.5)


def _match_pattern(table: dict[str, object], name: str):
    for pattern, val in table.items():
        if re.fullmatch(pattern, name):
            return val
    raise KeyError(f"No pattern matched joint {name!r}")


def joint_target_bounds_from_xml(
    joint_names: Sequence[str] = MOTOR_JOINT_NAMES,
    robot_xml: Path = ROBOT_XML,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (lower, upper) target clip arrays matching crouch.joint_target_bounds."""
    xml_joints = {
        j.attrib["name"]: j
        for j in ET.parse(robot_xml).getroot().findall(".//worldbody//joint")
        if "name" in j.attrib
    }
    lo = np.full(len(joint_names), -np.inf, dtype=np.float32)
    hi = np.full(len(joint_names), np.inf, dtype=np.float32)
    for idx, name in enumerate(joint_names):
        if name.endswith("_ankle_crank_joint"):
            lo[idx], hi[idx] = ANKLE_CRANK_TARGET_RANGE
            continue
        joint = xml_joints[name]
        if "range" in joint.attrib and joint.get("limited") != "false":
            j_lo, j_hi = map(float, joint.attrib["range"].split())
            lo[idx] = j_lo + JOINT_TARGET_MARGIN
            hi[idx] = j_hi - JOINT_TARGET_MARGIN
    return lo, hi


def contract_vectors(
    joint_names: Sequence[str] = MOTOR_JOINT_NAMES,
    robot_xml: Path = ROBOT_XML,
) -> dict[str, np.ndarray]:
    """Return aligned arrays for default_pos, action_scale, kp, kd, peak_torque, lo, hi."""
    lo, hi = joint_target_bounds_from_xml(joint_names, robot_xml)
    return {
        "default_joint_pos": np.asarray(
            [CROUCH_JOINT_POS[n] for n in joint_names], dtype=np.float32
        ),
        "action_scale": np.asarray(
            [_match_pattern(WALK_ACTION_SCALE, n) for n in joint_names], dtype=np.float32
        ),
        "joint_stiffness": np.asarray(
            [_match_pattern(PD_GAINS, n)[0] for n in joint_names], dtype=np.float32
        ),
        "joint_damping": np.asarray(
            [_match_pattern(PD_GAINS, n)[1] for n in joint_names], dtype=np.float32
        ),
        "peak_torque": np.asarray(
            [_match_pattern(PD_GAINS, n)[2] for n in joint_names], dtype=np.float32
        ),
        "target_limits_lo": lo,
        "target_limits_hi": hi,
    }


def quat_mul_wxyz(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Multiply quaternions [w, x, y, z] supporting leading batch dims."""
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        axis=-1,
    )


def quat_rotate_inverse_wxyz(quat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """Rotate 3D vector by the conjugate of unit quaternion [w, x, y, z]."""
    q = np.asarray(quat, dtype=float)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w = q[..., :1]
    u = q[..., 1:]
    v = np.asarray(vec, dtype=float)
    return v + 2.0 * np.cross(-u, np.cross(-u, v) + w * v)


def ros_vec_to_mjlab(vec: np.ndarray) -> np.ndarray:
    """Rotate a body vector from ROS/URDF (+Y fwd, +X right) to mjlab (+X fwd, +Y left).

    Matches robot/model.py get_spec(), which rotates torso_link by -90 deg about Z
    relative to floating_base: v_mjlab = R_z(-pi/2) @ v_ros = (v_y, -v_x, v_z).
    """
    arr = np.asarray(vec, dtype=float)
    out = arr.copy()
    out[..., 0] = arr[..., 1]
    out[..., 1] = -arr[..., 0]
    return out


def mjlab_vec_to_ros(vec: np.ndarray) -> np.ndarray:
    """Inverse of ros_vec_to_mjlab: (+X fwd, +Y left) -> (+Y fwd, +X right)."""
    arr = np.asarray(vec, dtype=float)
    out = arr.copy()
    out[..., 0] = -arr[..., 1]
    out[..., 1] = arr[..., 0]
    return out


def ros_quat_to_mjlab(quat_wxyz: np.ndarray) -> np.ndarray:
    """Convert world->torso quaternion (+Y fwd) to world->root_mjlab (+X fwd).

    Since R_world_torso = R_world_root @ R_z(-pi/2), we have
    R_world_root = R_world_torso @ R_z(+pi/2).
    """
    q = np.asarray(quat_wxyz, dtype=float)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    qz_pos90 = np.array([np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)], dtype=float)
    return quat_mul_wxyz(q, qz_pos90)


def mjlab_quat_to_ros(quat_wxyz: np.ndarray) -> np.ndarray:
    """Inverse of ros_quat_to_mjlab."""
    q = np.asarray(quat_wxyz, dtype=float)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    qz_neg90 = np.array([np.sqrt(0.5), 0.0, 0.0, -np.sqrt(0.5)], dtype=float)
    return quat_mul_wxyz(q, qz_neg90)


class MjlabOnnxPolicy:
    """Minimal ONNXRuntime inference wrapper matching exported mjlab metadata."""

    def __init__(self, model_path: Path | str):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        meta = self.session.get_modelmeta().custom_metadata_map
        self.meta = dict(meta)
        self.joint_names = meta["joint_names"].split(",")
        n = len(self.joint_names)
        self.default_joint_pos = np.fromstring(meta["default_joint_pos"], sep=",", dtype=np.float32)
        self.action_scale = np.fromstring(meta["action_scale"], sep=",", dtype=np.float32)
        self.kp = np.fromstring(meta["joint_stiffness"], sep=",", dtype=np.float32)
        self.kd = np.fromstring(meta["joint_damping"], sep=",", dtype=np.float32)
        self.lo = np.fromstring(meta["target_limits_lo"], sep=",", dtype=np.float32)
        self.hi = np.fromstring(meta["target_limits_hi"], sep=",", dtype=np.float32)
        for arr in (
            self.default_joint_pos,
            self.action_scale,
            self.kp,
            self.kd,
            self.lo,
            self.hi,
        ):
            if arr.shape != (n,):
                raise ValueError(f"Metadata shape mismatch: expected ({n},), got {arr.shape}")
        self.obs_dim = int(self.session.get_inputs()[0].shape[1])

    def build_actor_obs(
        self,
        *,
        base_ang_vel: np.ndarray,
        projected_gravity: np.ndarray,
        joint_pos: np.ndarray,
        joint_vel: np.ndarray,
        prev_action: np.ndarray,
        command: np.ndarray | None = None,
        gait_clock: np.ndarray | None = None,
        base_lin_vel: np.ndarray | None = None,
        ros_frame: bool = False,
    ) -> np.ndarray:
        """Assemble actor observation vector matching `observation_names` metadata."""
        ang = ros_vec_to_mjlab(base_ang_vel) if ros_frame else np.asarray(base_ang_vel, float)
        grav = (
            ros_vec_to_mjlab(projected_gravity)
            if ros_frame
            else np.asarray(projected_gravity, float)
        )
        lin = (
            None
            if base_lin_vel is None
            else (ros_vec_to_mjlab(base_lin_vel) if ros_frame else np.asarray(base_lin_vel, float))
        )
        mapping = {
            "base_lin_vel": lin,
            "base_ang_vel": ang,
            "projected_gravity": grav,
            "joint_pos": np.asarray(joint_pos, float) - self.default_joint_pos,
            "joint_vel": np.asarray(joint_vel, float),
            "actions": np.asarray(prev_action, float),
            "twist": None if command is None else np.asarray(command, float),
            "command": None if command is None else np.asarray(command, float),
            "gait_clock": None if gait_clock is None else np.asarray(gait_clock, float),
        }
        names = self.meta["observation_names"].split(",")
        parts = []
        for name in names:
            val = mapping.get(name)
            if val is None:
                raise ValueError(f"Missing observation component {name!r} for ONNX policy")
            parts.append(np.ravel(val).astype(np.float32))
        obs = np.concatenate(parts)[None, :]
        if obs.shape != (1, self.obs_dim):
            raise ValueError(f"Expected obs shape (1, {self.obs_dim}), got {obs.shape}")
        return obs

    def step(self, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Run inference and return `(raw_action, clipped_joint_targets)`."""
        obs_arr = np.asarray(obs, dtype=np.float32)
        if obs_arr.ndim == 1:
            obs_arr = obs_arr[None, :]
        actions = self.session.run(["actions"], {"obs": obs_arr})[0][0]
        targets = self.default_joint_pos + self.action_scale * actions
        targets = np.clip(targets, self.lo, self.hi)
        return actions, targets
