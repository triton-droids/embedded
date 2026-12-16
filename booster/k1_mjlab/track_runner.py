"""mjlab's tracking runner with ONNX metadata for Booster's action.

mjlab's exporter assumes its own JointPositionAction and fails on the K1's
Booster action, so the ONNX file was written without metadata. This runner
records Booster's contract instead (k1_contract.py): what a deployment needs
to turn the 20 outputs into joint targets.
"""

from __future__ import annotations

from pathlib import Path

from k1_contract import (
    ACTION_FILTER,
    ACTION_SCALE,
    ARM_FIX_OFFSET,
    DEFAULT_POS,
    JOINTS,
    KD,
    KP,
    POLICY_DT,
    POLICY_JOINTS,
)
from mjlab.tasks.tracking.rl import MotionTrackingOnPolicyRunner


class K1MotionTrackingRunner(MotionTrackingOnPolicyRunner):
    def get_export_metadata(self, run_name: str) -> dict[str, list | str | float]:
        env = self.env.unwrapped
        motion = env.command_manager.get_term("motion")
        return {
            "run_path": run_name,
            "joint_names": list(JOINTS),
            "policy_joint_names": list(POLICY_JOINTS),
            "joint_stiffness": KP.tolist(),
            "joint_damping": KD.tolist(),
            "default_joint_pos": DEFAULT_POS.tolist(),
            "action": "target = default + action_scale * action (policy order); "
            "right elbow pitch -= arm_fix_offset * action_scale; "
            "filtered += action_filter * (target - filtered)",
            "action_scale": float(ACTION_SCALE),
            "action_filter": float(ACTION_FILTER),
            "arm_fix_offset": float(ARM_FIX_OFFSET),
            "policy_dt": float(POLICY_DT),
            "observation_names": list(env.observation_manager.active_terms["actor"]),
            "anchor_body_name": motion.cfg.anchor_body_name,
            "body_names": list(motion.cfg.body_names),
            "motion_frames": float(motion.motion.time_step_total),
            "motion_file": Path(env.cfg.commands["motion"].motion_file).name,
        }
