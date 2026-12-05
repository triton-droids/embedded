#!/usr/bin/env python3
"""Stage 2 closed-loop robot-avoidance benchmark in MuJoCo (build_scene_bench).

Evaluates the actual Stage 2 avoidance stack (`obstacle_avoidance.py` + `astar.py`)
with rendered MuJoCo passive-D435 depth (`depth_degradation.py`) and realistic
bipedal gait sway across 10 seeded episodes covering:
  - standing blockers (3 episodes)
  - crossing moving opponents (3 episodes)
  - fallen horizontal opponents (2 episodes)
  - contested ball near opponent (2 episodes)

Compares:
  no_avoid  : direct ball chase (no obstacle avoidance)
  route_A   : YOLO class-2 robot tracker -> 2D occupancy grid + A* + AvoidArbiter
  route_B   : Route A + lightweight STVL near-field depth grid (with ball mask)
  stvl_only : STVL near-field depth grid only (with ball mask, no YOLO robot tracker)
  stvl_raw  : STVL near-field depth grid WITHOUT ball mask (quantifies ball-as-obstacle failure)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'osmesa')

REPO_ROOT = Path(__file__).resolve().parents[2]
for _rel in (
    'simulation/humanoid_sim',
    'simulation/humanoid_ball_chase',
):
    _p = str(REPO_ROOT / _rel)
    if _p not in sys.path:
        sys.path.insert(0, _p)

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from humanoid_ball_chase.obstacle_avoidance import (  # noqa: E402
    AvoidArbiter,
    AvoidFollower,
    BallDepthMasker,
    DetourPlanner,
    RobotObstacleTracker,
    merge_obstacle_grids,
)
from humanoid_ball_chase.scene import BENCH_ROBOTS, bench_robot_footprints  # noqa: E402
from humanoid_sim import frames  # noqa: E402
from humanoid_sim import model_builder as mb  # noqa: E402
from humanoid_sim.camera_node import pinhole_info  # noqa: E402
from humanoid_sim.depth_degradation import DepthDegradationSettings, DepthDegrader  # noqa: E402
from humanoid_sim.motor_model import limits_from_registry  # noqa: E402
from humanoid_sim.stereo_camera_node import CAMERA_FROM_OPTICAL  # noqa: E402


COLOR_RES = (320, 240)
COLOR_FOVY_DEG = 42.5
STEREO_BASELINE_M = 0.050
DT = 0.20  # 5 Hz perception + planning + control step
ROBOT_BODY_RADIUS = 0.20
BALL_RADIUS = 0.10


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
    q_x = np.array([math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0])
    q_z = _yaw_quat_wxyz(yaw)
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, q_z, q_x)
    return out


class LocalStvlGrid:
    """Pure-NumPy local spatio-temporal voxel layer mirror (2.5 s decay + frustum clearing)."""

    def __init__(self, size_m: float = 6.0, res: float = 0.06, decay_s: float = 2.5,
                 min_z: float = 0.14, max_z: float = 0.95, min_range: float = 0.35, max_range: float = 2.8,
                 mark_threshold: int = 2) -> None:
        self.size_m = size_m
        self.res = res
        self.decay_s = decay_s
        self.min_z = min_z
        self.max_z = max_z
        self.min_range = min_range
        self.max_range = max_range
        self.mark_threshold = mark_threshold
        # Sparse dict mapping (ix, iy) world grid cell -> last_observed_t
        self._voxels: dict[tuple[int, int], float] = {}

    def update(self, t: float, depth_m: np.ndarray, K: np.ndarray, T_odom_cam: np.ndarray,
               robot_xy: tuple[float, float] = (0.0, 0.0),
               ball_bbox_uvwh: tuple[float, float, float, float] | None = None,
               ball_mask: bool = True) -> None:
        h, w = depth_m.shape
        d = depth_m.copy()
        if ball_mask and ball_bbox_uvwh is not None:
            u0, v0, bw, bh = ball_bbox_uvwh
            m = 10
            x0, x1 = max(0, int(u0) - m), min(w, int(u0 + bw) + m)
            y0, y1 = max(0, int(v0) - m), min(h, int(v0 + bh) + m)
            d[y0:y1, x0:x1] = 0.0

        # Frustum clearing (faster decay for previously marked cells currently inside camera FOV)
        T_cam_odom = np.linalg.inv(T_odom_cam)
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        expired = []
        for (ix, iy), ts in self._voxels.items():
            age = t - ts
            if age > self.decay_s:
                expired.append((ix, iy))
                continue
            wx, wy = (ix + 0.5) * self.res, (iy + 0.5) * self.res
            pc = T_cam_odom[:3, :3] @ np.array([wx, wy, 0.30]) + T_cam_odom[:3, 3]
            if self.min_range < pc[2] < self.max_range:
                u = fx * pc[0] / pc[2] + cx
                v = fy * pc[1] / pc[2] + cy
                if 8.0 <= u <= w - 8.0 and 8.0 <= v <= h - 8.0 and age > 0.45:
                    expired.append((ix, iy))
        for k in expired:
            del self._voxels[k]

        # Stride-2 downsampled point cloud insertion (320x240 -> 160x120)
        s = 2
        sub = d[::s, ::s]
        valid = (sub >= self.min_range) & (sub <= self.max_range)
        if not np.any(valid):
            return
        vs, us = np.nonzero(valid)
        us = us.astype(np.float32) * s
        vs = vs.astype(np.float32) * s
        zv = sub[valid].astype(np.float32)
        xv = (us - cx) * zv / fx
        yv = (vs - cy) * zv / fy
        pts_c = np.stack((xv, yv, zv), axis=-1)
        pts_o = (T_odom_cam[:3, :3] @ pts_c.T).T + T_odom_cam[:3, 3]

        # Robot self-body filter (excludes own torso/arms/legs and silhouette bleed in head camera)
        d_self = np.hypot(pts_o[:, 0] - robot_xy[0], pts_o[:, 1] - robot_xy[1])
        keep = (pts_o[:, 2] >= self.min_z) & (pts_o[:, 2] <= self.max_z) & (d_self >= 0.42)
        pts_o = pts_o[keep]
        if pts_o.shape[0] == 0:
            return
        # 3D voxel clustering (matches OpenVDB STVL 3D voxel filter, rejecting stray edge flying pixels)
        ixs = np.floor(pts_o[:, 0] / self.res).astype(np.int32)
        iys = np.floor(pts_o[:, 1] / self.res).astype(np.int32)
        izs = np.floor(pts_o[:, 2] / self.res).astype(np.int32)
        voxels, counts = np.unique(np.stack((ixs, iys, izs), axis=-1), axis=0, return_counts=True)
        for (ix, iy, _iz), cnt in zip(voxels, counts):
            if int(cnt) >= self.mark_threshold:
                self._voxels[(int(ix), int(iy))] = t

    def rasterize(self, width_cells: int, height_cells: int, resolution: float, origin_xy: tuple[float, float]) -> np.ndarray:
        grid = np.zeros((height_cells, width_cells), dtype=np.int8)
        ox, oy = origin_xy
        for ix, iy in self._voxels:
            wx, wy = (ix + 0.5) * self.res, (iy + 0.5) * self.res
            gx = int(math.floor((wx - ox) / resolution))
            gy = int(math.floor((wy - oy) / resolution))
            if 0 <= gx < width_cells and 0 <= gy < height_cells:
                grid[gy, gx] = 100
        return grid


@dataclass(frozen=True)
class EpisodeSpec:
    name: str
    category: str          # 'standing' | 'crossing' | 'fallen' | 'contested'
    ball_odom: tuple[float, float]
    # Opponents defined in odom frame (+x forward along world +Y, +y left along world -X)
    # Each entry: (body_name, state, x0, y0, vx, vy, yaw)
    opponents: tuple[tuple[str, str, float, float, float, float, float], ...]
    seed: int


EPISODES: list[EpisodeSpec] = [
    # 3 standing blockers directly between robot (0,0) and ball
    EpisodeSpec('E01_stand_center', 'standing', (2.6, 0.0), (('opp_static_0', 'standing', 1.35, 0.02, 0.0, 0.0, 0.0),), 101),
    EpisodeSpec('E02_stand_left', 'standing', (2.6, 0.15), (('opp_static_0', 'standing', 1.25, 0.12, 0.0, 0.0, 0.0),), 102),
    EpisodeSpec('E03_stand_double', 'standing', (3.0, 0.0), (
        ('opp_static_0', 'standing', 1.20, 0.18, 0.0, 0.0, 0.0),
        ('opp_moving_0', 'standing', 2.05, -0.22, 0.0, 0.0, 0.0),
    ), 103),
    # 3 crossing moving opponents
    EpisodeSpec('E04_cross_l2r', 'crossing', (2.8, 0.0), (('opp_moving_0', 'standing', 1.50, 1.10, 0.0, -0.22, -math.pi / 2),), 104),
    EpisodeSpec('E05_cross_r2l', 'crossing', (2.8, 0.0), (('opp_moving_0', 'standing', 1.45, -1.05, 0.0, 0.22, math.pi / 2),), 105),
    EpisodeSpec('E06_head_on', 'crossing', (2.8, 0.0), (('opp_moving_0', 'standing', 2.30, 0.05, -0.14, 0.0, math.pi),), 106),
    # 2 fallen horizontal opponents blocking the path
    EpisodeSpec('E07_fallen_mid', 'fallen', (2.6, 0.0), (('opp_fallen_0', 'fallen', 1.35, 0.0, 0.0, 0.0, math.pi / 2),), 107),
    EpisodeSpec('E08_fallen_near_ball', 'fallen', (2.4, 0.15), (('opp_fallen_0', 'fallen', 1.65, -0.10, 0.0, 0.0, math.pi / 2),), 108),
    # 2 contested ball (opponent stands 0.50 m behind/beside the ball)
    EpisodeSpec('E09_contested_side', 'contested', (2.1, 0.0), (('opp_static_0', 'standing', 2.15, 0.52, 0.0, 0.0, 0.0),), 109),
    EpisodeSpec('E10_contested_back', 'contested', (2.0, 0.0), (('opp_static_0', 'standing', 2.55, 0.08, 0.0, 0.0, 0.0),), 110),
]


def _odom_to_world(ox: float, oy: float) -> tuple[float, float]:
    # World spawn at (0, 0) facing +Y -> odom +x = world +Y, odom +y = world -X
    return -oy, ox


def _obb_surface_dist(rx: float, ry: float, ox: float, oy: float, yaw: float, lx: float, ly: float) -> float:
    dx, dy = rx - ox, ry - oy
    c, s = math.cos(-yaw), math.sin(-yaw)
    px = abs(c * dx - s * dy) - 0.5 * lx
    py = abs(s * dx + c * dy) - 0.5 * ly
    dist = math.hypot(max(px, 0.0), max(py, 0.0))
    if px < 0.0 and py < 0.0:
        dist = max(px, py)
    return dist - ROBOT_BODY_RADIUS


def _project_gt_bbox(
    T_odom_cam: np.ndarray, K: np.ndarray, w: int, h: int,
    center_odom: np.ndarray, half_extents: tuple[float, float, float], yaw: float
) -> tuple[float, float, float, float] | None:
    hx, hy, hz = half_extents
    corners_local = np.array([
        [sx * hx, sy * hy, sz * hz]
        for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)
    ])
    c, s = math.cos(yaw), math.sin(yaw)
    R_o = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    pts_o = center_odom[None, :] + (R_o @ corners_local.T).T
    T_cam_odom = np.linalg.inv(T_odom_cam)
    pts_c = (T_cam_odom[:3, :3] @ pts_o.T).T + T_cam_odom[:3, 3]
    front = pts_c[:, 2] > 0.25
    if np.count_nonzero(front) < 2:
        return None
    us = K[0, 0] * pts_c[front, 0] / pts_c[front, 2] + K[0, 2]
    vs = K[1, 1] * pts_c[front, 1] / pts_c[front, 2] + K[1, 2]
    if np.count_nonzero((us >= 0) & (us < w) & (vs >= 0) & (vs < h)) < 2:
        return None
    u0, u1 = float(np.clip(np.min(us), 0, w - 1)), float(np.clip(np.max(us), 0, w - 1))
    v0, v1 = float(np.clip(np.min(vs), 0, h - 1)), float(np.clip(np.max(vs), 0, h - 1))
    if (u1 - u0) < 4.0 or (v1 - v0) < 4.0:
        return None
    return u0, v0, u1 - u0, v1 - v0


def run_episode(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    color_ren: mujoco.Renderer,
    depth_ren: mujoco.Renderer,
    ep: EpisodeSpec,
    mode: str,
    standing_recall: float,
    fallen_recall: float,
    max_time_s: float = 25.0,
) -> dict:
    rng = np.random.default_rng(ep.seed)
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)

    base_id = model.body(mb.BASE_BODY).id
    head_cam_id = model.camera(mb.HEAD_CAMERA).id
    head_yaw_q = model.joint('head_yaw_joint').qposadr[0]
    head_pitch_q = model.joint('head_pitch_joint').qposadr[0]
    ball_q = model.joint('chase_ball_free').qposadr[0]
    mocap_ids = {name: int(model.body(name).mocapid[0]) for name in BENCH_ROBOTS}
    footprints = bench_robot_footprints()
    base_z0 = float(data.qpos[2])

    body_from_base = frames.body_from_base('positive_y')
    color_info = pinhole_info(COLOR_RES[0], COLOR_RES[1], COLOR_FOVY_DEG, 'camera_color_optical_frame')
    K = np.asarray(color_info.k, dtype=float).reshape(3, 3)
    depth_degrader = DepthDegrader(
        DepthDegradationSettings(model='d435_passive', baseline_m=STEREO_BASELINE_M, seed=ep.seed),
        fx_px=K[0, 0],
    )

    tracker = RobotObstacleTracker()
    detour_planner = DetourPlanner(switch_margin_m=0.45, switch_confirm_frames=2)
    ball_masker = BallDepthMasker(ball_radius_m=BALL_RADIUS, pad_m=0.11, hold_s=0.45, min_radius_px=16)
    stvl = LocalStvlGrid(size_m=6.0, res=0.06, decay_s=2.5, min_z=0.08, max_z=0.95, min_range=0.45, max_range=2.8, mark_threshold=2)
    follower = AvoidFollower()
    arbiter = AvoidArbiter()

    rx, ry, ryaw = 0.0, 0.0, 0.0  # odom frame
    vx, wz = 0.0, 0.0
    prev_wz = 0.0
    wz_accels = []
    min_clearance = 99.0
    collided = False
    reached_t: float | None = None
    max_lateral_dev = 0.0
    ball_xy = np.array(ep.ball_odom, dtype=float)
    line_dir = ball_xy / max(1e-6, float(np.linalg.norm(ball_xy)))

    res = 0.05
    grid_n = 120  # 6x6 m rolling window

    world_from_odom = frames.planar(0.0, 0.0, math.pi / 2.0)  # world +Y is odom +X
    odom_from_world = frames.inverse(world_from_odom)

    n_steps = int(round(max_time_s / DT))
    for step in range(n_steps):
        t = step * DT
        # Update robot pose in MuJoCo with realistic bipedal gait sway when moving
        moving_scale = min(1.0, abs(vx) / 0.15 + abs(wz) / 0.4)
        roll = math.radians(3.0 * moving_scale) * math.sin(2.0 * math.pi * 1.0 * t)
        pitch = math.radians(2.2 * moving_scale) * math.sin(2.0 * math.pi * 2.0 * t + 0.3)
        bz = base_z0 + 0.014 * moving_scale * math.sin(2.0 * math.pi * 2.0 * t)
        wx_r, wy_r = _odom_to_world(rx, ry)
        R_body = _rot_xyz(roll, pitch, ryaw)
        data.qpos[0:3] = [wx_r, wy_r, bz]
        data.qpos[3:7] = _quat_wxyz_from_mat(R_body)

        # Head tracks ball horizontally (clamped ±50 deg) with slight sweep
        to_ball = ball_xy - np.array([rx, ry])
        ball_ang = math.atan2(to_ball[1], to_ball[0]) - ryaw
        ball_ang = math.atan2(math.sin(ball_ang), math.cos(ball_ang))
        data.qpos[head_yaw_q] = float(np.clip(ball_ang, -0.85, 0.85))
        data.qpos[head_pitch_q] = math.radians(4.0 if np.linalg.norm(to_ball) < 1.5 else -2.0)

        # Place ball
        wbx, wby = _odom_to_world(ball_xy[0], ball_xy[1])
        data.qpos[ball_q:ball_q + 3] = [wbx, wby, BALL_RADIUS]
        data.qpos[ball_q + 3:ball_q + 7] = [1.0, 0.0, 0.0, 0.0]

        # Park all opponents first, then place active ones
        for name in BENCH_ROBOTS:
            mid = mocap_ids[name]
            data.mocap_pos[mid] = [0.0, -20.0, 0.0]
            data.mocap_quat[mid] = [1.0, 0.0, 0.0, 0.0]

        active_opps = []
        for bname, state, x0, y0, ovx, ovy, oyaw in ep.opponents:
            ox = x0 + ovx * t
            oy = y0 + ovy * t
            wx_o, wy_o = _odom_to_world(ox, oy)
            mid = mocap_ids[bname]
            dims = footprints[bname]
            if state == 'fallen':
                data.mocap_pos[mid] = [wx_o, wy_o, 0.10]
                data.mocap_quat[mid] = _fallen_quat_wxyz(oyaw)
            else:
                data.mocap_pos[mid] = [wx_o, wy_o, 0.0]
                data.mocap_quat[mid] = _yaw_quat_wxyz(oyaw)
            active_opps.append((bname, state, ox, oy, oyaw, dims))
            clr = _obb_surface_dist(rx, ry, ox, oy, oyaw, dims[0], dims[1])
            min_clearance = min(min_clearance, clr)
            if clr <= 0.0:
                collided = True

        if collided:
            break

        dist_ball = float(np.hypot(ball_xy[0] - rx, ball_xy[1] - ry))
        if dist_ball <= 0.35:
            reached_t = t
            break

        # Lateral deviation from direct start->ball line (useful for contested/clear false-detour metric)
        cross = abs(rx * line_dir[1] - ry * line_dir[0])
        max_lateral_dev = max(max_lateral_dev, cross)

        mujoco.mj_forward(model, data)

        # Camera transform in odom frame
        world_from_cam_opt = frames.rigid(
            data.cam_xmat[head_cam_id].reshape(3, 3) @ CAMERA_FROM_OPTICAL,
            data.cam_xpos[head_cam_id].copy(),
        )
        T_odom_cam = odom_from_world @ world_from_cam_opt
        T_cam_odom = frames.inverse(T_odom_cam)

        # Render passive D435 depth
        color_ren.update_scene(data, camera=mb.HEAD_CAMERA)
        rgb = color_ren.render()
        depth_ren.update_scene(data, camera=mb.HEAD_CAMERA)
        depth_ideal = depth_ren.render().astype(np.float32)
        depth_passive = depth_degrader.apply(depth_ideal, rgb=rgb, frame_idx=step)
        depth_mm = np.where((depth_passive > 0.0) & (depth_passive < 65.5), np.round(depth_passive * 1000.0), 0).astype(np.uint16)

        # Direct chase command (matches core.py heading + forward speed)
        err = ball_ang
        direct_wz = float(np.clip(1.6 * err, -0.5, 0.5))
        direct_vx = 0.0 if abs(err) > 0.7 else float(np.clip(0.20 * max(0.25, math.cos(err)), 0.0, 0.20))

        if mode == 'no_avoid':
            vx, wz = direct_vx, direct_wz
        else:
            # 1) Route A/B YOLO robot detections (using empirically calibrated Stage 1 recall + 4px bbox jitter)
            obs_xyr = []
            if mode in ('route_A', 'route_B'):
                for bname, state, ox, oy, oyaw, dims in active_opps:
                    bbox = _project_gt_bbox(
                        T_odom_cam, K, COLOR_RES[0], COLOR_RES[1],
                        np.array([ox, oy, dims[2] * 0.5]), (dims[0] * 0.5, dims[1] * 0.5, dims[2] * 0.5), oyaw,
                    )
                    if bbox is None:
                        continue
                    rec_p = fallen_recall if state == 'fallen' else standing_recall
                    if rng.random() > rec_p:
                        continue
                    u0, v0, bw, bh = bbox
                    u = u0 + 0.5 * bw + float(rng.normal(0.0, 3.0))
                    v = v0 + 0.5 * bh + float(rng.normal(0.0, 3.0))
                    proj = tracker.project_robot_detection(
                        u, v, bw, bh, COLOR_RES[0], COLOR_RES[1], K, T_odom_cam, depth_mm=depth_mm
                    )
                    if proj is not None:
                        obs_xyr.append(proj)
                tracker.update(t, obs_xyr, T_cam_odom, K, COLOR_RES[0], COLOR_RES[1])

            # 2) STVL depth grid (for route_B, stvl_only, stvl_raw) with TF-projected BallDepthMasker
            ball_bbox = _project_gt_bbox(
                T_odom_cam, K, COLOR_RES[0], COLOR_RES[1],
                np.array([ball_xy[0], ball_xy[1], BALL_RADIUS]), (BALL_RADIUS, BALL_RADIUS, BALL_RADIUS), 0.0,
            )
            if mode in ('route_B', 'stvl_only'):
                direct_boxes = []
                # Simulate occasional 15% YOLO ball dropout to stress-test BallDepthMasker hold!
                if ball_bbox is not None and rng.random() > 0.15:
                    u0, v0, bw, bh = ball_bbox
                    bc = (u0 + 0.5 * bw, v0 + 0.5 * bh, bw, bh)
                    direct_boxes.append(bc)
                    ball_masker.observe(t, [bc], COLOR_RES[0], COLOR_RES[1], K, T_odom_cam, depth_mm=depth_mm)
                masked_mm = ball_masker.mask_depth(t, depth_mm, K, T_cam_odom=T_cam_odom, direct_boxes_uvwh=direct_boxes)
                stvl.update(t, masked_mm.astype(np.float32) * 1e-3, K, T_odom_cam, robot_xy=(rx, ry), ball_bbox_uvwh=None, ball_mask=False)
            elif mode == 'stvl_raw':
                stvl.update(t, depth_passive, K, T_odom_cam, robot_xy=(rx, ry), ball_bbox_uvwh=None, ball_mask=False)

            # 3) Fuse grids: clear ball disk ONLY on geometric depth layer, keep tracked robots protected!
            origin_xy = (rx - 0.5 * grid_n * res, ry - 0.5 * grid_n * res)
            base_grid = np.zeros((grid_n, grid_n), dtype=np.int8)
            extras, protected = [], []
            if mode in ('route_A', 'route_B'):
                protected.append(tracker.rasterize(grid_n, grid_n, res, origin_xy, safety_margin_m=0.06, predict_s=0.55))
            ext_stvl = None
            if mode in ('route_B', 'stvl_only', 'stvl_raw'):
                ext_stvl = stvl.rasterize(grid_n, grid_n, res, origin_xy)
                extras.append(ext_stvl)

            merged = merge_obstacle_grids(
                base_grid, extras, res, origin_xy,
                ball_xy=None if mode == 'stvl_raw' else (float(ball_xy[0]), float(ball_xy[1])),
                ball_clear_radius_m=0.26,
                protected_grids=protected,
            )

            # Corridor check
            ext_for_corr = [ext_stvl] if ext_stvl is not None else None
            if mode in ('stvl_only', 'stvl_raw'):
                blocked, nearest = RobotObstacleTracker().corridor_status(
                    (rx, ry), (float(ball_xy[0]), float(ball_xy[1])),
                    corridor_half_width_m=0.40, external_grid=ext_for_corr, resolution=res, origin_xy=origin_xy,
                )
            else:
                blocked, nearest = tracker.corridor_status(
                    (rx, ry), (float(ball_xy[0]), float(ball_xy[1])),
                    corridor_half_width_m=0.40, external_grid=ext_for_corr, resolution=res, origin_xy=origin_xy,
                )

            route, committed_side = detour_planner.plan(
                merged, res, origin_xy, (rx, ry), (float(ball_xy[0]), float(ball_xy[1])),
                corridor_blocked=blocked,
                robot_radius=0.42,
                fallback_radius=0.30,
                approach_snap=(mode != 'stvl_raw'),
            )
            if route:
                avoid_cmd = follower.compute(rx, ry, ryaw, route, max_speed=0.20, max_yaw_rate=0.50, lookahead_m=0.45)
            else:
                turn_dir = float(committed_side) if committed_side != 0 else (1.0 if err >= 0.0 else -1.0)
                avoid_cmd = (0.0, 0.40 * turn_dir)

            vx, wz, _ = arbiter.arbitrate(
                (direct_vx, direct_wz), avoid_cmd, 0.0, 0.0, blocked, nearest,
                max_speed=0.20, max_yaw_rate=0.50, timeout_s=0.30, stop_dist_m=0.22, slow_dist_m=0.55,
            )

        wz_accels.append((wz - prev_wz) / DT)
        prev_wz = wz

        # Integrate bipedal kinematics
        rx += vx * math.cos(ryaw) * DT
        ry += vx * math.sin(ryaw) * DT
        ryaw = math.atan2(math.sin(ryaw + wz * DT), math.cos(ryaw + wz * DT))

    return {
        'episode': ep.name,
        'category': ep.category,
        'mode': mode,
        'success': (reached_t is not None) and (not collided),
        'collided': collided,
        'time_s': round(reached_t, 2) if reached_t is not None else max_time_s,
        'min_clearance_m': round(min_clearance, 3),
        'max_lateral_dev_m': round(max_lateral_dev, 3),
        'wz_accel_rms': round(float(np.sqrt(np.mean(np.square(wz_accels)))) if wz_accels else 0.0, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description='Run Stage 2 closed-loop robot-avoidance comparison in MuJoCo.')
    parser.add_argument('--standing-recall', type=float, default=0.92, help='Calibrated YOLO standing robot recall')
    parser.add_argument('--fallen-recall', type=float, default=0.25, help='Calibrated YOLO fallen robot recall')
    parser.add_argument('--seeds', type=int, default=1, help='Number of random seeds per episode')
    parser.add_argument('--modes', type=str, default='no_avoid,route_A,route_B,stvl_only,stvl_raw')
    parser.add_argument('--out-dir', type=Path, default=Path('evaluation/obstacle_bench/results/stage2'))
    args = parser.parse_args()

    hybrid = REPO_ROOT / 'control/motor_control_hybrid'
    limits = limits_from_registry(
        yaml.safe_load((hybrid / 'config/motors.yaml').read_text())['motor_control_node']['ros__parameters']
    )
    model = mb.build_model(mb.WorldOptions(
        robot_xml=str(hybrid / 'models/20260914_170827/chrobot_16kg_candidate.xml'),
        mesh_dir=str(REPO_ROOT / 'description/humanoid_leg_description/meshes/robot_meshes'),
        joint_torque_limits={name: lim.max_torque for name, lim in limits.items()},
        foot_clearance_m=0.0,
        add_head=True,
        add_target=False,
        camera_resolution=COLOR_RES,
        camera_fovy_deg=COLOR_FOVY_DEG,
        scene_builder='humanoid_ball_chase.scene:build_scene_bench',
    ))
    data = mujoco.MjData(model)
    color_ren = mujoco.Renderer(model, COLOR_RES[1], COLOR_RES[0])
    depth_ren = mujoco.Renderer(model, COLOR_RES[1], COLOR_RES[0])
    depth_ren.enable_depth_rendering()

    modes = [m.strip() for m in args.modes.split(',') if m.strip()]
    rows = []
    try:
        for mode in modes:
            for s_idx in range(args.seeds):
                for ep in EPISODES:
                    ep_s = EpisodeSpec(ep.name, ep.category, ep.ball_odom, ep.opponents, ep.seed + s_idx * 1000)
                    r = run_episode(model, data, color_ren, depth_ren, ep_s, mode, args.standing_recall, args.fallen_recall)
                    r['seed'] = ep_s.seed
                    rows.append(r)
            sub = [r for r in rows if r['mode'] == mode]
            succ = sum(1 for r in sub if r['success'])
            coll = sum(1 for r in sub if r['collided'])
            print(f'[{mode}] done: {succ}/{len(sub)} success, {coll} collisions', flush=True)
    finally:
        color_ren.close()
        depth_ren.close()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / 'closed_loop_episodes.csv'
    with csv_path.open('w', newline='', encoding='utf-8') as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f'Saved {len(rows)} episodes to {csv_path}\n')
    print('| Mode | Success | Collisions | Standing | Crossing | Fallen | Contested | MinClear(m) | MeanTime(s) | WzAccRMS |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    for mode in modes:
        sub = [r for r in rows if r['mode'] == mode]
        succ = sum(1 for r in sub if r['success'])
        coll = sum(1 for r in sub if r['collided'])
        def _cat(c):
            cs = [r for r in sub if r['category'] == c]
            return f"{sum(1 for r in cs if r['success'])}/{len(cs)}"
        mc = min(r['min_clearance_m'] for r in sub)
        mt = float(np.mean([r['time_s'] for r in sub if r['success']])) if succ else float('nan')
        wa = float(np.mean([r['wz_accel_rms'] for r in sub]))
        print(f'| {mode} | {succ}/{len(sub)} ({100*succ/len(sub):.0f}%) | {coll} | '
              f'{_cat("standing")} | {_cat("crossing")} | {_cat("fallen")} | {_cat("contested")} | '
              f'{mc:.2f} | {mt:.2f} | {wa:.2f} |')


if __name__ == '__main__':
    main()
