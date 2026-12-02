"""CPU / MuJoCo / PyTorch / ONNX checks for LIPM DCM rewards, MPC reference import, and ROS 2 bridge.

Runs standalone without requiring mjlab/CUDA:
  PYTHONPATH=humanoid_mjlab/src python3 -m unittest discover -s humanoid_mjlab/tests -p 'test_lipm_sim2real.py'
"""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import torch

from humanoid_mjlab.scripts.export_ros2_onnx import (
    SIM2REAL_OBS_NAMES,
    export_checkpoint_to_onnx,
)
from humanoid_mjlab.sim2real_bridge import (
    CROUCH_JOINT_POS,
    MOTOR_JOINT_NAMES,
    ROBOT_XML,
    MjlabOnnxPolicy,
    contract_vectors,
    mjlab_quat_to_ros,
    mjlab_vec_to_ros,
    ros_quat_to_mjlab,
    ros_vec_to_mjlab,
)
from humanoid_mjlab.lipm_dcm import (
    desired_capture_offset,
    instantaneous_dcm,
    lipm_dcm_capture,
    lipm_omega,
    lipm_swing_foothold,
    world_to_heading_xy,
)
from humanoid_mjlab.mpc_ref import (
    PhaseReferenceTracker,
    convert_walk_ref,
    solve_ankle_fourbar,
)


def _mock_env(
    *,
    vel_b: list[list[float]],
    foot_pos_w: list[list[list[float]]],
    forces: list[list[list[float]]],
    commands: list[list[float]],
    root_pos_w: list[list[float]] | None = None,
    root_quat_w: list[list[float]] | None = None,
    gait_phase: list[float] | None = None,
):
    n = len(vel_b)
    if root_pos_w is None:
        root_pos_w = [[0.0, 0.0, 0.64]] * n
    if root_quat_w is None:
        root_quat_w = [[1.0, 0.0, 0.0, 0.0]] * n
    robot = SimpleNamespace(
        site_names=["left_foot", "right_foot"],
        data=SimpleNamespace(
            root_link_pos_w=torch.tensor(root_pos_w, dtype=torch.float32),
            root_link_quat_w=torch.tensor(root_quat_w, dtype=torch.float32),
            root_link_lin_vel_b=torch.tensor(vel_b, dtype=torch.float32),
            site_pos_w=torch.tensor(foot_pos_w, dtype=torch.float32),
        ),
    )
    sensor = SimpleNamespace(
        primary_names=["left_foot_link", "right_foot_link"],
        data=SimpleNamespace(force=torch.tensor(forces, dtype=torch.float32), found=None),
    )
    cmd = torch.tensor(commands, dtype=torch.float32)
    # Walking cases use scheduled left stance, right swing unless overridden.
    term = SimpleNamespace(gait_phase=torch.tensor(gait_phase or [0.3] * n))
    return SimpleNamespace(
        scene={"robot": robot, "feet_ground_contact": sensor},
        command_manager=SimpleNamespace(get_command=lambda _: cmd, get_term=lambda _: term),
    )


class LipmDcmTests(unittest.TestCase):
    def test_desired_capture_offset_limits(self):
        omega = lipm_omega(0.64)
        cmd = torch.tensor([[0.0, 0.0], [0.5, 0.0], [0.5, 0.0]], dtype=torch.float32)
        vel = torch.tensor([[0.4, -0.2], [0.5, 0.0], [0.8, 0.0]], dtype=torch.float32)
        off = desired_capture_offset(cmd, vel, omega, step_period=0.50, capture_gain=1.0)
        # At zero command, offset reduces to exact zero-step capture point v / omega.
        torch.testing.assert_close(off[0], instantaneous_dcm(torch.zeros(2), vel[0], omega))
        # At steady tracking v == v_cmd, offset equals Raibert midpoint 0.5 * v_cmd * T.
        torch.testing.assert_close(off[1], torch.tensor([0.125, 0.0]))
        # Overspeeding shifts target further forward to brake.
        self.assertGreater(float(off[2, 0]), float(off[1, 0]))

    def test_lipm_rewards_penalize_lateral_fall_and_bad_foothold(self):
        # Row 0: standing centered; Row 1: standing but falling sideways;
        # Row 2: left stance, right swing at capture-feasible foothold;
        # Row 3: left stance, right swing crossing over far to the left.
        env = _mock_env(
            vel_b=[[0.0, 0.0], [0.0, 1.2], [0.4, 0.0], [0.4, 0.0]],
            foot_pos_w=[
                [[0.0, 0.11, 0.0], [0.0, -0.11, 0.0]],
                [[0.0, 0.11, 0.0], [0.0, -0.11, 0.0]],
                [[0.0, 0.11, 0.0], [0.10, -0.11, 0.05]],
                [[0.0, 0.11, 0.0], [-0.20, 0.25, 0.05]],
            ],
            forces=[
                [[0.0, 0.0, 160.0], [0.0, 0.0, 160.0]],
                [[0.0, 0.0, 160.0], [0.0, 0.0, 160.0]],
                [[0.0, 0.0, 300.0], [0.0, 0.0, 0.0]],
                [[0.0, 0.0, 300.0], [0.0, 0.0, 0.0]],
            ],
            commands=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.4, 0.0, 0.0], [0.4, 0.0, 0.0]],
        )
        cap = lipm_dcm_capture(env)
        fh = lipm_swing_foothold(env)
        self.assertGreater(float(cap[0]), float(cap[1]))
        self.assertEqual(float(fh[0]), 0.0)
        self.assertGreater(float(fh[2]), float(fh[3]))
        self.assertTrue(torch.isfinite(cap).all() and torch.isfinite(fh).all())

    def test_heading_rotation_yaw_90_deg(self):
        # Yaw = +pi/2: world +Y is forward (+X_h), world -X is left (+Y_h).
        yaw = torch.tensor([torch.pi / 2])
        vec = torch.tensor([[0.0, 1.0]])
        out = world_to_heading_xy(vec, yaw)
        torch.testing.assert_close(out, torch.tensor([[1.0, 0.0]]), atol=1e-6, rtol=0.0)


class MpcRefTests(unittest.TestCase):
    def test_fourbar_solver_closes_ankle_linkage(self):
        model = mujoco.MjModel.from_xml_path(str(ROBOT_XML))
        data = mujoco.MjData(model)
        for angle in (-0.4, -0.15, 0.0, 0.25, 0.45):
            lc, lr, rc, rr, gap = solve_ankle_fourbar(model, data, angle, -0.5 * angle)
            self.assertLess(gap, 1e-6, f"gap={gap} for ankle={angle}")
            self.assertAlmostEqual(lc, angle, delta=0.05)
            self.assertAlmostEqual(lr, -angle, delta=0.05)
            self.assertAlmostEqual(rc, -0.5 * angle, delta=0.05)
            self.assertAlmostEqual(rr, 0.5 * angle, delta=0.05)

    def test_convert_walk_ref_and_annealing(self):
        ros_joint_names = tuple(
            n.replace("_ankle_crank_joint", "_ankle_joint") for n in MOTOR_JOINT_NAMES
        )
        bins = 20
        phase = (np.arange(bins) + 0.5) / bins
        q_src = np.zeros((bins, 18), dtype=np.float32)
        for i, name in enumerate(ros_joint_names):
            base = float(CROUCH_JOINT_POS[name])
            q_src[:, i] = base + (0.15 * np.sin(2 * np.pi * phase) if "ankle" in name else 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            src_p = Path(tmp) / "mpc_ref.npz"
            out_p = Path(tmp) / "mpc_ref_mjlab.npz"
            np.savez(
                src_p,
                phase=phase,
                q_ref=q_src,
                joint_names=np.asarray(ros_joint_names),
                period=np.float32(1.0),
                stance=np.float32(0.6),
                stride=np.float32(0.24),
            )
            converted = convert_walk_ref(src_p, out_p)
            self.assertLess(float(converted["max_closure_gap"]), 1e-6)
            self.assertEqual(tuple(converted["joint_names"]), MOTOR_JOINT_NAMES)
            self.assertEqual(converted["q_ref"].shape, (bins, 18))
            self.assertEqual(converted["q_ref_full"].shape, (bins, 22))

            tracker = PhaseReferenceTracker(out_p, sigma=0.25)
            q_exact = tracker.interpolate(torch.tensor([0.25, 0.99]))
            moving = torch.tensor([True, False])
            r0 = tracker.reward(
                q_exact, torch.tensor([0.25, 0.99]), moving, progress=0.0, anneal_end=0.5
            )
            r_mid = tracker.reward(
                q_exact, torch.tensor([0.25, 0.99]), moving, progress=0.25, anneal_end=0.5
            )
            r_end = tracker.reward(
                q_exact, torch.tensor([0.25, 0.99]), moving, progress=0.5, anneal_end=0.5
            )
            self.assertAlmostEqual(float(r0[0]), 1.0, places=5)
            self.assertEqual(float(r0[1]), 0.0)
            self.assertAlmostEqual(float(r_mid[0]), 0.5, places=5)
            self.assertEqual(float(r_end[0]), 0.0)


class Sim2RealBridgeAndOnnxTests(unittest.TestCase):
    def test_frame_rotation_matches_mjcf_torso_rotation(self):
        # Simulate robot facing +Y in ROS; forward linear velocity is [0, +0.5, 0].
        v_ros = np.array([0.0, 0.5, 0.0])
        v_mj = ros_vec_to_mjlab(v_ros)
        np.testing.assert_allclose(v_mj, [0.5, 0.0, 0.0], atol=1e-7)
        np.testing.assert_allclose(mjlab_vec_to_ros(v_mj), v_ros, atol=1e-7)

        q_ros = np.array([1.0, 0.0, 0.0, 0.0])
        q_mj = ros_quat_to_mjlab(q_ros)
        np.testing.assert_allclose(mjlab_quat_to_ros(q_mj), q_ros, atol=1e-7)

    def test_export_onnx_roundtrip_parity_and_metadata(self):
        obs_dim, act_dim = 65, 18
        torch.manual_seed(0)
        actor = torch.nn.Sequential(
            torch.nn.Linear(obs_dim, 64),
            torch.nn.ELU(),
            torch.nn.Linear(64, act_dim),
        )
        mean = torch.linspace(-0.5, 0.5, obs_dim)
        var = torch.linspace(0.5, 2.0, obs_dim)
        sd = {f"actor.{k}": v for k, v in actor.state_dict().items()}
        sd["actor_obs_normalizer._mean"] = mean.unsqueeze(0)
        sd["actor_obs_normalizer._var"] = var.unsqueeze(0)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_p = Path(tmp) / "model_100.pt"
            onnx_p = Path(tmp) / "policy.onnx"
            torch.save({"model_state_dict": sd}, ckpt_p)
            export_checkpoint_to_onnx(
                ckpt_p, onnx_p, observation_names=SIM2REAL_OBS_NAMES
            )
            contract = json.loads(onnx_p.with_suffix(".contract.json").read_text())
            self.assertEqual(contract["format"], "mjlab_locomotion_onnx_v1")
            self.assertEqual(contract["ankle_space"], "crank_joint")
            self.assertEqual(contract["frame_convention"], "+X_forward_+Y_left_+Z_up")
            self.assertEqual(tuple(contract["joint_names"].split(",")), MOTOR_JOINT_NAMES)

            pol = MjlabOnnxPolicy(onnx_p)
            vec = contract_vectors(MOTOR_JOINT_NAMES)
            rng = np.random.default_rng(7)
            obs = pol.build_actor_obs(
                base_ang_vel=rng.normal(size=3),
                projected_gravity=np.array([0.0, 0.0, -1.0]),
                joint_pos=vec["default_joint_pos"] + rng.normal(0.0, 0.05, size=18),
                joint_vel=rng.normal(0.0, 0.2, size=18),
                prev_action=rng.normal(0.0, 0.1, size=18),
                gait_clock=np.array([0.0, 1.0]),
                command=np.array([0.5, 0.0, 0.0]),
                ros_frame=True,
            )
            act_ort, tgt_ort = pol.step(obs)
            with torch.no_grad():
                norm_obs = (torch.as_tensor(obs) - mean) / torch.sqrt(var)
                act_pt = actor(norm_obs)[0].numpy()
            np.testing.assert_allclose(act_ort, act_pt, atol=1e-5)
            self.assertTrue(np.all(tgt_ort >= pol.lo - 1e-6))
            self.assertTrue(np.all(tgt_ort <= pol.hi + 1e-6))

    def test_contract_matches_crouch_and_xml_sources(self):
        import ast

        root = Path(__file__).resolve().parents[1] / "src" / "humanoid_mjlab"
        crouch_ast = ast.parse((root / "robot" / "crouch.py").read_text())
        crouch_vals = {
            node.targets[0].id: ast.literal_eval(node.value)
            for node in crouch_ast.body
            if isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "CROUCH_JOINT_POS"
        }
        self.assertEqual(crouch_vals["CROUCH_JOINT_POS"], CROUCH_JOINT_POS)

        env_ast = ast.parse((root / "tasks" / "walk" / "env_cfg.py").read_text())
        action_scale = next(
            ast.literal_eval(node.value)
            for node in env_ast.body
            if isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "ACTION_SCALE"
        )
        vec = contract_vectors(MOTOR_JOINT_NAMES)
        self.assertEqual(len(vec["default_joint_pos"]), 18)
        self.assertTrue(np.all(vec["target_limits_lo"] < vec["default_joint_pos"]))
        self.assertTrue(np.all(vec["default_joint_pos"] < vec["target_limits_hi"]))
        self.assertEqual(set(action_scale.keys()), {
            ".*_hip1_joint", ".*_hip2_joint", ".*_thigh_joint", ".*_knee_joint",
            ".*_ankle_crank_joint", ".*_shoulder_pitch_joint",
            ".*_shoulder_roll_joint", ".*_shoulder_yaw_joint", ".*_elbow_joint",
        })

    @unittest.skipUnless(importlib.util.find_spec("mjlab") is not None, "requires mjlab")
    def test_mjlab_sim2real_task_registration(self):
        import humanoid_mjlab.tasks  # noqa: F401
        from humanoid_mjlab.tasks.common import PROPRIO_TERMS
        from humanoid_mjlab.tasks.walk.env_cfg import make_env_cfg

        cfg = make_env_cfg(navigation=True, sim2real=True, lipm=True)
        actor_terms = cfg.observations["actor"].terms
        self.assertNotIn("base_lin_vel", actor_terms)
        self.assertIn("base_lin_vel", cfg.observations["critic"].terms)
        self.assertTrue(cfg.observations["actor"].enable_corruption)
        self.assertEqual(
            tuple(n for n in actor_terms if n in PROPRIO_TERMS), PROPRIO_TERMS
        )
        self.assertIn("lipm_dcm_capture", cfg.rewards)
        self.assertIn("lipm_swing_foothold", cfg.rewards)
        self.assertIn("push_robot", cfg.events)


if __name__ == "__main__":
    unittest.main()
