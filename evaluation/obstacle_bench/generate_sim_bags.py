#!/usr/bin/env python3
"""Deterministic headless MuJoCo -> MCAP rosbag2 generator for Stage 1 obstacle benchmarking.

Renders the KidSize field (`build_scene_bench`) with moving, standing, and fallen opponent
robots plus the football, and writes synchronized ``ideal`` and ``d435_passive`` bags from
the exact same rendered frames in a single pass.

TF contract (no ground-truth odom in /tf):
  /tf_static:
    base_link -> floating_base
    stereo_rig -> stereo_left_optical
    stereo_rig -> stereo_right_optical
  /tf (dynamic, 15 Hz):
    base_footprint -> base_link           (height + roll/pitch gait sway)
    base_link -> camera_color_optical_frame
    floating_base -> stereo_rig
  /bench/gt/tf (ground-truth odom, isolated from /tf):
    odom -> base_footprint
"""
from __future__ import annotations

import argparse
import array
import json
import math
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'osmesa')

REPO_ROOT = Path(__file__).resolve().parents[2]
for _rel in (
    'simulation/humanoid_sim',
    'simulation/humanoid_ball_chase',
    'control/motor_control_hybrid',
):
    _p = str(REPO_ROOT / _rel)
    if _p not in sys.path:
        sys.path.insert(0, _p)

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from builtin_interfaces.msg import Time as TimeMsg  # noqa: E402
from geometry_msgs.msg import TransformStamped  # noqa: E402
from nav_msgs.msg import Odometry  # noqa: E402
from rclpy.serialization import serialize_message  # noqa: E402
from rosbag2_py import (  # noqa: E402
    CompressionMode,
    CompressionOptions,
    ConverterOptions,
    SequentialWriter,
    StorageOptions,
    TopicMetadata,
)
from rosgraph_msgs.msg import Clock  # noqa: E402
from sensor_msgs.msg import CameraInfo, Image, Imu  # noqa: E402
from std_msgs.msg import String  # noqa: E402
from tf2_msgs.msg import TFMessage  # noqa: E402

from humanoid_ball_chase.scene import BENCH_ROBOTS, bench_robot_footprints  # noqa: E402
from humanoid_sim import frames  # noqa: E402
from humanoid_sim import model_builder as mb  # noqa: E402
from humanoid_sim.camera_node import pinhole_info  # noqa: E402
from humanoid_sim.depth_degradation import DepthDegradationSettings, DepthDegrader  # noqa: E402
from humanoid_sim.image_degradation import DegradationSettings, ImageDegrader  # noqa: E402
from humanoid_sim.stereo_camera_node import (  # noqa: E402
    CAMERA_FROM_OPTICAL,
    LUMA_Q8,
    OPTICAL_FRAMES,
    RIG_FRAME,
    RIG_FROM_OPTICAL,
    stereo_infos,
)
from humanoid_sim.motor_model import limits_from_registry  # noqa: E402


RATE_HZ = 15.0
COLOR_RES = (640, 480)
COLOR_FOVY_DEG = 42.5
STEREO_RES = (640, 480)
STEREO_FOVY_DEG = 58.0
STEREO_BASELINE_M = 0.050
START_SEC = 100.0
BALL_RADIUS_M = 0.10


def _stamp_from_ns(ns: int) -> TimeMsg:
    msg = TimeMsg()
    msg.sec, msg.nanosec = divmod(int(ns), 1_000_000_000)
    return msg


def _tf_msg(T: np.ndarray, parent: str, child: str, stamp: TimeMsg) -> TransformStamped:
    msg = TransformStamped()
    msg.header.stamp = stamp
    msg.header.frame_id = parent
    msg.child_frame_id = child
    msg.transform.translation.x = float(T[0, 3])
    msg.transform.translation.y = float(T[1, 3])
    msg.transform.translation.z = float(T[2, 3])
    x, y, z, w = frames.quaternion_xyzw(T[:3, :3])
    msg.transform.rotation.x = x
    msg.transform.rotation.y = y
    msg.transform.rotation.z = z
    msg.transform.rotation.w = w
    return msg


def _rot_xyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def _quat_wxyz_from_mat(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R, dtype=float).reshape(-1))
    return q


def _yaw_quat_wxyz(yaw: float) -> np.ndarray:
    return np.array([math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)])


def _fallen_quat_wxyz(yaw: float) -> np.ndarray:
    # Base fallen rotation matches build_scene_bench: +90 deg around X, then world yaw around Z.
    q_x = np.array([math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0])
    q_z = _yaw_quat_wxyz(yaw)
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, q_z, q_x)
    return out


def _build_bench_model() -> mujoco.MjModel:
    hybrid = REPO_ROOT / 'control/motor_control_hybrid'
    limits = limits_from_registry(
        yaml.safe_load((hybrid / 'config/motors.yaml').read_text())['motor_control_node']['ros__parameters']
    )
    return mb.build_model(mb.WorldOptions(
        robot_xml=str(hybrid / 'models/20260914_170827/chrobot_16kg_candidate.xml'),
        mesh_dir=str(REPO_ROOT / 'description/humanoid_leg_description/meshes/robot_meshes'),
        joint_torque_limits={name: lim.max_torque for name, lim in limits.items()},
        foot_clearance_m=0.0,
        add_head=True,
        add_target=False,
        camera_resolution=COLOR_RES,
        camera_fovy_deg=COLOR_FOVY_DEG,
        stereo_baseline_m=STEREO_BASELINE_M,
        stereo_resolution=STEREO_RES,
        stereo_fovy_deg=STEREO_FOVY_DEG,
        scene_builder='humanoid_ball_chase.scene:build_scene_bench',
    ))


def _rgb_to_mono8(rgb: np.ndarray) -> np.ndarray:
    r, g, b = LUMA_Q8
    return ((rgb[:, :, 0].astype(np.uint16) * r
             + rgb[:, :, 1].astype(np.uint16) * g
             + rgb[:, :, 2].astype(np.uint16) * b) >> 8).astype(np.uint8)


def _image_msg(arr: np.ndarray, encoding: str, frame_id: str, stamp: TimeMsg) -> Image:
    msg = Image()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height = int(arr.shape[0])
    msg.width = int(arr.shape[1])
    msg.encoding = encoding
    msg.is_bigendian = 0
    msg.step = int(arr.strides[0])
    msg.data = array.array('B', arr.tobytes())
    return msg


def _depth_m_to_u16(depth_m: np.ndarray) -> np.ndarray:
    valid = np.isfinite(depth_m) & (depth_m > 0.0) & (depth_m < 65.535)
    return np.where(valid, np.round(depth_m * 1000.0), 0).astype(np.uint16)


def _project_box_and_visibility(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cam_pos_w: np.ndarray,
    world_from_opt: np.ndarray,
    K: np.ndarray,
    width: int,
    height: int,
    center_w: np.ndarray,
    half_extents: tuple[float, float, float],
    rot_w: np.ndarray,
) -> tuple[bool, list[float] | None]:
    """Project an OBB into the image and check geometric visibility (FOV + range)."""
    hx, hy, hz = half_extents
    corners_local = np.array([
        [sx * hx, sy * hy, sz * hz]
        for sx in (-1.0, 1.0)
        for sy in (-1.0, 1.0)
        for sz in (-1.0, 1.0)
    ] + [[0.0, 0.0, 0.0]])
    corners_w = center_w[None, :] + (rot_w @ corners_local.T).T
    opt_from_world = world_from_opt.T
    pts_opt = (opt_from_world @ (corners_w - cam_pos_w[None, :]).T).T

    in_front = pts_opt[:, 2] > 0.25
    if not np.any(in_front):
        return False, None
    us = K[0, 0] * pts_opt[in_front, 0] / pts_opt[in_front, 2] + K[0, 2]
    vs = K[1, 1] * pts_opt[in_front, 1] / pts_opt[in_front, 2] + K[1, 2]
    in_img = (us >= 0.0) & (us < width) & (vs >= 0.0) & (vs < height) & (pts_opt[in_front, 2] <= 5.5)
    visible = int(np.count_nonzero(in_img)) >= 2
    if not visible:
        return False, None

    u0 = float(np.clip(np.min(us), 0.0, width - 1.0))
    u1 = float(np.clip(np.max(us), 0.0, width - 1.0))
    v0 = float(np.clip(np.min(vs), 0.0, height - 1.0))
    v1 = float(np.clip(np.max(vs), 0.0, height - 1.0))
    if (u1 - u0) < 3.0 or (v1 - v0) < 3.0:
        return False, None
    return True, [round(u0, 1), round(v0, 1), round(u1 - u0, 1), round(v1 - v0, 1)]


def _scenario_state(scenario: str, t: float, base_z0: float) -> dict:
    """Return world-frame poses for robot base, head joints, opponent mocaps, and ball."""
    # Default hidden park position well outside the KidSize field.
    off_park = np.array([0.0, -20.0, 0.0])

    if scenario == 'B1':
        # Robot stands at world (0, 0) facing +Y (field -2, 0 facing +x) with mild micro-sway.
        bx = 0.01 * math.sin(2.0 * math.pi * 0.4 * t)
        by = 0.0
        bz = base_z0 + 0.005 * math.sin(2.0 * math.pi * 0.8 * t)
        roll = math.radians(1.0) * math.sin(2.0 * math.pi * 0.5 * t)
        pitch = math.radians(1.0) * math.sin(2.0 * math.pi * 0.7 * t)
        yaw = 0.0

        # Head pan-tilt schedule:
        # 0-15s: look forward, slight scan; 15-30s: sweep ±45 deg for ghost clearing; 30-45s: look slightly down at fallen+ball.
        if t < 15.0:
            head_yaw = math.radians(18.0) * math.sin(2.0 * math.pi * 0.12 * t)
            head_pitch = math.radians(-2.0)  # base mount is already 30 deg down
        elif t < 30.0:
            head_yaw = math.radians(45.0) * math.sin(2.0 * math.pi * 0.16 * (t - 15.0))
            head_pitch = math.radians(0.0)
        else:
            head_yaw = math.radians(15.0) * math.sin(2.0 * math.pi * 0.10 * (t - 30.0))
            head_pitch = math.radians(8.0)

        # Opponents & ball:
        opp_static_pos = np.array([-0.95, 2.70, 0.0])
        opp_static_yaw = 0.0
        if t < 15.0:
            # Crossing left-to-right at y=2.15 m, ~0.32 m/s
            mx = -1.6 + 0.30 * t
            opp_moving_pos = np.array([mx, 2.15, 0.0])
            opp_moving_yaw = -math.pi / 2.0
            opp_fallen_pos = off_park.copy()
            ball_pos = np.array([1.2, 2.5, BALL_RADIUS_M])
        elif t < 30.0:
            # Approach to 1.35 m, pause 3 s, then retreat out of view (ghost clearing test)
            tau = t - 15.0
            if tau < 4.0:
                my = 2.55 - 0.30 * tau  # 2.55 -> 1.35
                mx = 0.15
            elif tau < 7.0:
                my = 1.35
                mx = 0.15
            elif tau < 11.0:
                # Retreat rapidly to the right and exit field of view
                my = 1.35 + 0.25 * (tau - 7.0)
                mx = 0.15 + 0.65 * (tau - 7.0)
            else:
                mx, my = 0.0, -20.0
            opp_moving_pos = np.array([mx, my, 0.0])
            opp_moving_yaw = 0.0
            opp_fallen_pos = off_park.copy()
            ball_pos = np.array([1.2, 2.5, BALL_RADIUS_M])
        else:
            # Fallen robot lying horizontally at (0.28, 1.90) with ball nearby at (-0.18, 1.80)
            opp_moving_pos = off_park.copy()
            opp_moving_yaw = 0.0
            opp_fallen_pos = np.array([0.28, 1.90, 0.10])
            ball_pos = np.array([-0.18, 1.80, BALL_RADIUS_M])

        return {
            'base_pos': np.array([bx, by, bz]),
            'base_rpy': (roll, pitch, yaw),
            'head_yaw': head_yaw,
            'head_pitch': head_pitch,
            'opp_moving_0': (opp_moving_pos, _yaw_quat_wxyz(opp_moving_yaw), 'standing', opp_moving_yaw),
            'opp_static_0': (opp_static_pos, _yaw_quat_wxyz(opp_static_yaw), 'standing', opp_static_yaw),
            'opp_fallen_0': (opp_fallen_pos, _fallen_quat_wxyz(math.pi / 2.0), 'fallen', math.pi / 2.0),
            'ball_pos': ball_pos,
        }

    if scenario == 'B2':
        # Robot walks forward along +Y (world) at 0.16 m/s with gentle S-curve + realistic bipedal gait sway.
        speed = 0.16
        by = speed * t
        bx = 0.35 * math.sin(2.0 * math.pi * (t / 35.0))
        vx = 0.35 * (2.0 * math.pi / 35.0) * math.cos(2.0 * math.pi * (t / 35.0))
        vy = speed
        # World +Y corresponds to robot yaw = 0 in MuJoCo body coordinates (toes along +Y).
        yaw = math.atan2(-vx, vy)
        bz = base_z0 + 0.015 * math.sin(2.0 * math.pi * 2.0 * t)
        roll = math.radians(3.5) * math.sin(2.0 * math.pi * 1.0 * t)
        pitch = math.radians(2.5) * math.sin(2.0 * math.pi * 2.0 * t + 0.4)

        head_yaw = math.radians(25.0) * math.sin(2.0 * math.pi * 0.12 * t)
        head_pitch = math.radians(2.0)

        # Opponents staggered along the walking path (0 -> 7.2 m in world +Y, field length = 9 m up to world y=6.5)
        # Keep within world y in [0, 5.8] so robot stays inside the KidSize field.
        by = min(by, 5.2)
        opp_static_pos = np.array([-0.65, 2.2, 0.0])
        # Moving robot crosses around world y=3.6 during t=10..28 s
        mx = -1.4 + 0.16 * max(0.0, t - 6.0)
        opp_moving_pos = np.array([mx, 3.6, 0.0]) if mx < 2.2 else off_park.copy()
        opp_fallen_pos = np.array([0.40, 4.9, 0.10])
        ball_pos = np.array([-0.10, 4.8, BALL_RADIUS_M])
        return {
            'base_pos': np.array([bx, by, bz]),
            'base_rpy': (roll, pitch, yaw),
            'head_yaw': head_yaw,
            'head_pitch': head_pitch,
            'opp_moving_0': (opp_moving_pos, _yaw_quat_wxyz(-math.pi / 2.0), 'standing', -math.pi / 2.0),
            'opp_static_0': (opp_static_pos, _yaw_quat_wxyz(0.0), 'standing', 0.0),
            'opp_fallen_0': (opp_fallen_pos, _fallen_quat_wxyz(math.pi / 2.0), 'fallen', math.pi / 2.0),
            'ball_pos': ball_pos,
        }

    raise ValueError(f'Unknown scenario: {scenario}')


def _open_bag(path: Path) -> SequentialWriter:
    if path.exists():
        shutil.rmtree(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = SequentialWriter()
    writer.open(
        StorageOptions(uri=str(path), storage_id='mcap'),
        ConverterOptions(input_serialization_format='cdr', output_serialization_format='cdr'),
    )
    topics = [
        ('/clock', 'rosgraph_msgs/msg/Clock'),
        ('/tf', 'tf2_msgs/msg/TFMessage'),
        ('/tf_static', 'tf2_msgs/msg/TFMessage'),
        ('/imu/data_raw', 'sensor_msgs/msg/Imu'),
        ('/camera/camera/color/image_raw', 'sensor_msgs/msg/Image'),
        ('/camera/camera/aligned_depth_to_color/image_raw', 'sensor_msgs/msg/Image'),
        ('/camera/camera/color/camera_info', 'sensor_msgs/msg/CameraInfo'),
        ('/stereo/left/image_raw', 'sensor_msgs/msg/Image'),
        ('/stereo/left/camera_info', 'sensor_msgs/msg/CameraInfo'),
        ('/stereo/right/image_raw', 'sensor_msgs/msg/Image'),
        ('/stereo/right/camera_info', 'sensor_msgs/msg/CameraInfo'),
        ('/bench/gt/tf', 'tf2_msgs/msg/TFMessage'),
        ('/bench/gt/odom', 'nav_msgs/msg/Odometry'),
        ('/bench/gt/scene', 'std_msgs/msg/String'),
    ]
    for tid, (name, msg_type) in enumerate(topics, start=1):
        writer.create_topic(TopicMetadata(
            id=tid, name=name, type=msg_type, serialization_format='cdr',
        ))
    return writer


def generate_scenario(scenario: str, duration_s: float, out_dir: Path, seed: int = 7) -> tuple[Path, Path]:
    model = _build_bench_model()
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)

    base_id = model.body(mb.BASE_BODY).id
    head_cam_id = model.camera(mb.HEAD_CAMERA).id
    stereo_ids = [model.camera(n).id for n in mb.STEREO_CAMERAS]
    head_yaw_q = model.joint('head_yaw_joint').qposadr[0]
    head_pitch_q = model.joint('head_pitch_joint').qposadr[0]
    ball_q = model.joint('chase_ball_free').qposadr[0]
    mocap_ids = {name: int(model.body(name).mocapid[0]) for name in BENCH_ROBOTS}
    footprints = bench_robot_footprints()

    base_z0 = float(data.qpos[2])
    body_from_base = frames.body_from_base('positive_y')
    base_from_body = body_from_base.T

    color_info = pinhole_info(COLOR_RES[0], COLOR_RES[1], COLOR_FOVY_DEG, 'camera_color_optical_frame')
    K_color = np.asarray(color_info.k, dtype=float).reshape(3, 3)
    left_info, right_info = stereo_infos(STEREO_RES[0], STEREO_RES[1], STEREO_FOVY_DEG, STEREO_BASELINE_M)

    # Mild realistic colour degradation so YOLO/cuVSLAM face realistic turf/ball contrast.
    color_degrader = ImageDegrader(
        DegradationSettings(defocus_px=0.4, exposure_gain=1.05, noise_std=3.0, seed=seed),
        focal_px=color_info.k[0],
    )
    depth_degrader = DepthDegrader(
        DepthDegradationSettings(model='d435_passive', baseline_m=STEREO_BASELINE_M, seed=seed),
        fx_px=color_info.k[0],
    )

    color_ren = mujoco.Renderer(model, COLOR_RES[1], COLOR_RES[0])
    depth_ren = mujoco.Renderer(model, COLOR_RES[1], COLOR_RES[0])
    depth_ren.enable_depth_rendering()
    stereo_ren = mujoco.Renderer(model, STEREO_RES[1], STEREO_RES[0])

    ideal_path = out_dir / f'{scenario}_ideal'
    passive_path = out_dir / f'{scenario}_d435_passive'
    w_ideal = _open_bag(ideal_path)
    w_passive = _open_bag(passive_path)

    n_frames = max(1, int(round(duration_s * RATE_HZ)))
    world_from_odom = None
    hole_rates = []

    try:
        for idx in range(n_frames):
            t = idx / RATE_HZ
            stamp_ns = int(round((START_SEC + t) * 1e9))
            stamp = _stamp_from_ns(stamp_ns)

            st = _scenario_state(scenario, t, base_z0)
            roll, pitch, yaw = st['base_rpy']
            R_body = _rot_xyz(roll, pitch, yaw)
            data.qpos[0:3] = st['base_pos']
            data.qpos[3:7] = _quat_wxyz_from_mat(R_body)
            data.qpos[head_yaw_q] = st['head_yaw']
            data.qpos[head_pitch_q] = st['head_pitch']
            data.qpos[ball_q:ball_q + 3] = st['ball_pos']
            data.qpos[ball_q + 3:ball_q + 7] = [1.0, 0.0, 0.0, 0.0]
            for name in BENCH_ROBOTS:
                pos, quat, _, _ = st[name]
                mid = mocap_ids[name]
                data.mocap_pos[mid] = pos
                data.mocap_quat[mid] = quat

            mujoco.mj_forward(model, data)

            # Frame transforms
            world_from_body = frames.rigid(data.xmat[base_id].reshape(3, 3), data.xpos[base_id].copy())
            world_from_base = frames.rigid(world_from_body[:3, :3] @ body_from_base, world_from_body[:3, 3])
            if world_from_odom is None:
                world_from_odom = frames.footprint(world_from_base)
            odom_from_world = frames.inverse(world_from_odom)
            odom_from_fp, fp_from_base = frames.split_odometry(world_from_odom, world_from_base)

            world_from_cam_opt = frames.rigid(
                data.cam_xmat[head_cam_id].reshape(3, 3) @ CAMERA_FROM_OPTICAL,
                data.cam_xpos[head_cam_id].copy(),
            )
            base_from_cam_opt = frames.inverse(world_from_base) @ world_from_cam_opt

            world_from_left_opt = frames.rigid(
                data.cam_xmat[stereo_ids[0]].reshape(3, 3) @ CAMERA_FROM_OPTICAL,
                data.cam_xpos[stereo_ids[0]].copy(),
            )
            world_from_rig = frames.rigid(
                world_from_left_opt[:3, :3] @ RIG_FROM_OPTICAL.T,
                world_from_left_opt[:3, 3],
            )
            body_from_rig = frames.inverse(world_from_body) @ world_from_rig

            # Static TFs on frame 0
            if idx == 0:
                tf_static = TFMessage(transforms=[
                    _tf_msg(frames.rigid(base_from_body, np.zeros(3)), 'base_link', 'floating_base', stamp),
                    _tf_msg(frames.rigid(RIG_FROM_OPTICAL, np.zeros(3)), RIG_FRAME, OPTICAL_FRAMES[0], stamp),
                    _tf_msg(frames.rigid(RIG_FROM_OPTICAL, np.array([0.0, -STEREO_BASELINE_M, 0.0])),
                            RIG_FRAME, OPTICAL_FRAMES[1], stamp),
                ])
                raw_static = serialize_message(tf_static)
                w_ideal.write('/tf_static', raw_static, stamp_ns)
                w_passive.write('/tf_static', raw_static, stamp_ns)

            # Render color, depth, stereo pair
            color_ren.update_scene(data, camera=mb.HEAD_CAMERA)
            rgb = color_degrader.apply(color_ren.render())
            depth_ren.update_scene(data, camera=mb.HEAD_CAMERA)
            depth_ideal_m = depth_ren.render().astype(np.float32)
            depth_passive_m = depth_degrader.apply(depth_ideal_m, rgb=rgb, frame_idx=idx)

            valid_ideal = depth_ideal_m < 6.0
            if np.any(valid_ideal):
                hole_rates.append(float(np.mean(depth_passive_m[valid_ideal] <= 0.0)))

            stereo_ren.update_scene(data, camera=mb.STEREO_CAMERAS[0])
            left_mono = _rgb_to_mono8(stereo_ren.render())
            stereo_ren.update_scene(data, camera=mb.STEREO_CAMERAS[1])
            right_mono = _rgb_to_mono8(stereo_ren.render())

            # Ground truth in odom frame
            gt_obstacles = []
            for name in BENCH_ROBOTS:
                pos_w, _, state_str, yaw_w = st[name]
                if pos_w[1] < -10.0:
                    continue
                dims = footprints[name]  # [length, width, height]
                center_w = np.array([pos_w[0], pos_w[1], dims[2] * 0.5])
                rot_w = _rot_xyz(0.0, 0.0, yaw_w)
                vis, bbox = _project_box_and_visibility(
                    model, data, world_from_cam_opt[:3, 3], world_from_cam_opt[:3, :3],
                    K_color, COLOR_RES[0], COLOR_RES[1],
                    center_w, (dims[0] * 0.5, dims[1] * 0.5, dims[2] * 0.5), rot_w,
                )
                p_odom = odom_from_world @ np.array([pos_w[0], pos_w[1], dims[2] * 0.5, 1.0])
                yaw_odom = float(yaw_w - frames.yaw_of(world_from_odom))
                gt_obstacles.append({
                    'id': name,
                    'state': state_str,
                    'odom_xy': [round(float(p_odom[0]), 4), round(float(p_odom[1]), 4)],
                    'odom_yaw': round(yaw_odom, 4),
                    'obb_lwh': dims,
                    'visible': vis,
                    'bbox_uvwh': bbox,
                })

            ball_w = st['ball_pos']
            ball_vis, ball_bbox = _project_box_and_visibility(
                model, data, world_from_cam_opt[:3, 3], world_from_cam_opt[:3, :3],
                K_color, COLOR_RES[0], COLOR_RES[1],
                ball_w, (BALL_RADIUS_M, BALL_RADIUS_M, BALL_RADIUS_M), np.eye(3),
            )
            ball_odom = odom_from_world @ np.array([ball_w[0], ball_w[1], ball_w[2], 1.0])
            gt_scene = {
                'stamp_s': round(START_SEC + t, 6),
                'scenario': scenario,
                'base_odom': [
                    round(float(odom_from_fp[0, 3]), 4),
                    round(float(odom_from_fp[1, 3]), 4),
                    round(float(frames.yaw_of(odom_from_fp)), 4),
                ],
                'obstacles': gt_obstacles,
                'ball': {
                    'odom_xyz': [round(float(v), 4) for v in ball_odom[:3]],
                    'radius': BALL_RADIUS_M,
                    'visible': ball_vis,
                    'bbox_uvwh': ball_bbox,
                },
            }

            # Common serialized messages
            clock_msg = Clock(clock=stamp)
            tf_dyn = TFMessage(transforms=[
                _tf_msg(fp_from_base, 'base_footprint', 'base_link', stamp),
                _tf_msg(base_from_cam_opt, 'base_link', 'camera_color_optical_frame', stamp),
                _tf_msg(body_from_rig, 'floating_base', RIG_FRAME, stamp),
            ])
            gt_tf = TFMessage(transforms=[
                _tf_msg(odom_from_fp, 'odom', 'base_footprint', stamp),
            ])
            gt_odom = Odometry()
            gt_odom.header.stamp = stamp
            gt_odom.header.frame_id = 'odom'
            gt_odom.child_frame_id = 'base_footprint'
            gt_odom.pose.pose.position.x = float(odom_from_fp[0, 3])
            gt_odom.pose.pose.position.y = float(odom_from_fp[1, 3])
            qx, qy, qz, qw = frames.quaternion_xyzw(odom_from_fp[:3, :3])
            gt_odom.pose.pose.orientation.x = qx
            gt_odom.pose.pose.orientation.y = qy
            gt_odom.pose.pose.orientation.z = qz
            gt_odom.pose.pose.orientation.w = qw

            imu_msg = Imu()
            imu_msg.header.stamp = stamp
            imu_msg.header.frame_id = 'imu_link'
            ix, iy, iz, iw = frames.quaternion_xyzw(world_from_body[:3, :3])
            imu_msg.orientation.x = ix
            imu_msg.orientation.y = iy
            imu_msg.orientation.z = iz
            imu_msg.orientation.w = iw

            color_info.header.stamp = stamp
            left_info.header.stamp = stamp
            right_info.header.stamp = stamp

            common = [
                ('/clock', serialize_message(clock_msg)),
                ('/tf', serialize_message(tf_dyn)),
                ('/imu/data_raw', serialize_message(imu_msg)),
                ('/camera/camera/color/image_raw', serialize_message(
                    _image_msg(rgb, 'rgb8', 'camera_color_optical_frame', stamp))),
                ('/camera/camera/color/camera_info', serialize_message(color_info)),
                ('/stereo/left/image_raw', serialize_message(
                    _image_msg(left_mono, 'mono8', OPTICAL_FRAMES[0], stamp))),
                ('/stereo/left/camera_info', serialize_message(left_info)),
                ('/stereo/right/image_raw', serialize_message(
                    _image_msg(right_mono, 'mono8', OPTICAL_FRAMES[1], stamp))),
                ('/stereo/right/camera_info', serialize_message(right_info)),
                ('/bench/gt/tf', serialize_message(gt_tf)),
                ('/bench/gt/odom', serialize_message(gt_odom)),
                ('/bench/gt/scene', serialize_message(String(data=json.dumps(gt_scene)))),
            ]
            for topic, raw in common:
                w_ideal.write(topic, raw, stamp_ns)
                w_passive.write(topic, raw, stamp_ns)

            w_ideal.write(
                '/camera/camera/aligned_depth_to_color/image_raw',
                serialize_message(_image_msg(
                    _depth_m_to_u16(depth_ideal_m), '16UC1', 'camera_color_optical_frame', stamp)),
                stamp_ns,
            )
            w_passive.write(
                '/camera/camera/aligned_depth_to_color/image_raw',
                serialize_message(_image_msg(
                    _depth_m_to_u16(depth_passive_m), '16UC1', 'camera_color_optical_frame', stamp)),
                stamp_ns,
            )
    finally:
        color_ren.close()
        depth_ren.close()
        stereo_ren.close()
        del w_ideal, w_passive

    mean_hole = float(np.mean(hole_rates)) if hole_rates else 0.0
    print(f'[{scenario}] Wrote {n_frames} frames ({duration_s:.1f}s @ {RATE_HZ:.0f} Hz) -> '
          f'{ideal_path.name}, {passive_path.name} (passive mean hole rate: {mean_hole:.1%})')
    return ideal_path, passive_path


def main() -> None:
    parser = argparse.ArgumentParser(description='Generate Stage 1 obstacle benchmark MCAP bags.')
    parser.add_argument('--scenario', choices=['B1', 'B2', 'all'], default='all')
    parser.add_argument('--duration', type=float, default=45.0)
    parser.add_argument('--out-dir', type=Path, default=Path('/tmp/obstacle_bench_bags'))
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--smoke', action='store_true', help='Generate 2.0 s smoke bags (30 frames)')
    args = parser.parse_args()

    duration = 2.0 if args.smoke else args.duration
    scenarios = ['B1', 'B2'] if args.scenario == 'all' else [args.scenario]
    for sc in scenarios:
        generate_scenario(sc, duration, args.out_dir, seed=args.seed)


if __name__ == '__main__':
    main()
