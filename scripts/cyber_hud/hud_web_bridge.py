#!/usr/bin/env python3
"""Read-only real-time ROS 2 -> HTTP/SSE/MJPEG Cyber-HUD Web Bridge.

Design invariants (matching humanoid_task_bt/bt_web_monitor.py & motor_web_node.py):
  * Strictly READ-ONLY: zero ROS publishers, zero service clients, never touches
    /safety/estop, /desired_motor_subset, /ball_chase/cmd_vel or /walk/kick.
  * Works behind ROS_LOCALHOST_ONLY=1 on Jetson or simulation host so remote
    browsers never inject DDS discovery or raw image traffic onto the robot bus.
  * ROS callbacks do O(1) snapshot swaps under a short lock; JPEG/PNG encoding
    happens lazily only when a browser client is connected.
  * Pure Python stdlib HTTP (ThreadingHTTPServer) + rclpy + numpy/cv2 (already
    in rosenv). Zero external web framework or frontend CDN dependencies.
  * Also supports --replay <capture_dir> to stream any recorded HUD capture
    through the exact same SSE/MJPEG API for offline testing & demos.
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import os
import signal
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np

try:
    from blackbox_recorder import BlackboxRecorder
except ImportError:
    from scripts.cyber_hud.blackbox_recorder import BlackboxRecorder

STATIC_DIR = Path(__file__).resolve().parent / 'static'
REPO_ROOT = Path(__file__).resolve().parents[2]


def _quat_to_rpy(x: float, y: float, z: float, w: float):
    sinr = 2.0 * (w * x + y * z)
    cosr = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr, cosr)
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)
    siny = 2.0 * (w * z + x * y)
    cosy = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny, cosy)
    return roll, pitch, yaw


def _compute_astar_2d(occ_grid: np.ndarray, ox: float, oy: float, res: float,
                      start_xy: tuple[float, float], goal_xy: tuple[float, float],
                      inflate_m: float = 0.28):
    """Fast 8-connected A* on local occupancy grid (values >= 50 = obstacle).

    Returns (blocked_direct: bool, path_xy: list[[x, y]]).
    """
    h, w = occ_grid.shape
    if h == 0 or w == 0 or res <= 0.0:
        return False, []
    obs = (occ_grid >= 50).astype(np.uint8)
    rad_px = max(1, int(round(inflate_m / res)))
    k = 2 * rad_px + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    inflated = cv2.dilate(obs, kernel)

    def to_cell(px, py):
        c = int(math.floor((px - ox) / res))
        r = int(math.floor((py - oy) / res))
        return max(0, min(w - 1, c)), max(0, min(h - 1, r))

    def to_world(c, r):
        return round(ox + (c + 0.5) * res, 3), round(oy + (r + 0.5) * res, 3)

    sc, sr = to_cell(*start_xy)
    gc, gr = to_cell(*goal_xy)

    # Check direct corridor
    steps = max(abs(gc - sc), abs(gr - sr), 1)
    blocked_direct = False
    for i in range(1, steps):
        cc = int(round(sc + (gc - sc) * i / steps))
        rr = int(round(sr + (gr - sr) * i / steps))
        if inflated[rr, cc]:
            blocked_direct = True
            break

    if not blocked_direct:
        return False, [[round(start_xy[0], 3), round(start_xy[1], 3)],
                       [round(goal_xy[0], 3), round(goal_xy[1], 3)]]

    # Ensure start & goal cells are traversable
    inflated[sr, sc] = 0
    inflated[gr, gc] = 0

    pq = [(0.0, 0.0, sc, sr)]
    came = {}
    gscore = {(sc, sr): 0.0}
    nbrs = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (1, 1, 1.414)]
    found = False
    expanded = 0
    max_exp = 3500
    while pq and expanded < max_exp:
        _, g, cx, cy = heapq.heappop(pq)
        if (cx, cy) == (gc, gr):
            found = True
            break
        if g > gscore.get((cx, cy), 1e9):
            continue
        expanded += 1
        for dx, dy, cost in nbrs:
            nx, ny = cx + dx, cy + dy
            if not (0 <= nx < w and 0 <= ny < h) or inflated[ny, nx]:
                continue
            ng = g + cost
            if ng < gscore.get((nx, ny), 1e9):
                gscore[(nx, ny)] = ng
                came[(nx, ny)] = (cx, cy)
                h_est = math.hypot(gc - nx, gr - ny)
                heapq.heappush(pq, (ng + h_est, ng, nx, ny))

    if not found:
        return True, [[round(start_xy[0], 3), round(start_xy[1], 3)],
                      [round(goal_xy[0], 3), round(goal_xy[1], 3)]]

    raw = []
    cur = (gc, gr)
    while cur != (sc, sr):
        raw.append(cur)
        cur = came[cur]
    raw.append((sc, sr))
    raw.reverse()
    # Downsample to <= 24 waypoints
    stride = max(1, len(raw) // 22)
    pts = [list(to_world(c, r)) for c, r in raw[::stride]]
    if pts[-1] != list(to_world(gc, gr)):
        pts.append(list(to_world(gc, gr)))
    return True, pts


class TelemetryStore:
    """Thread-safe bounded state store decoupling ROS callbacks from HTTP clients."""

    def __init__(self, source: str = 'ros2', jpeg_quality: int = 75):
        self.lock = threading.Lock()
        self.source = source
        self.jpeg_quality = int(max(30, min(95, jpeg_quality)))
        self.t_start = time.monotonic()

        self.sim_t: float | None = None
        self.t0_sim: float | None = None
        self.last_rx_wall: float = 0.0

        # Structured telemetry
        self.mode = {'mode': 'boot', 'reason': 'waiting for topics'}
        self.mode_hist: deque = deque([(0.0, 'boot', 'waiting for topics')], maxlen=8)
        self.last_mode_name = 'boot'
        self.estop = False
        self.safety = {'level': -1, 'msg': 'waiting'}

        self.bt = {
            'high_level_state': 'init',
            'active_node': 'Init',
            'tick_us': 0,
            'ball_state': 'lost',
            'nav_mode': 'unknown',
        }
        self.bt_tree: dict | None = None
        self.cmd_direct = [0.0, 0.0]
        self.cmd_vel = [0.0, 0.0]
        self.kick_cmd = ''
        self.kick_cmd_t = -99.0
        self.walk_status: dict = {}

        self.ball_status: dict = {}
        self.ball_3d: list[float] | None = None
        self.yolo: list[dict] = []
        self.head_target: list[float] | None = None
        self.target_center: list[float] | None = None

        self.leg_odom: list[float] | None = None
        self.gt_odom: list[float] | None = None
        self.leg_trail: deque = deque(maxlen=260)
        self.gt_trail: deque = deque(maxlen=260)
        self.leg_status: dict = {}
        self.global_pose: dict | None = None
        self.global_status: dict = {}
        self.goal_pose: dict | None = None
        self.track_obs: list[list[float]] = []
        self.global_path: list[list[float]] = []

        self.body_imu = {'r': 0.0, 'p': 0.0, 'y': 0.0, 'an': 9.81, 'gn': 0.0}
        self.imu_hist: deque = deque(maxlen=90)
        self.joints: dict[str, float] = {}
        self.joints_vel: dict[str, float] = {}
        self.joints_eff: dict[str, float] = {}
        self.head_js: dict[str, float] = {}
        self.head_yaw_cmd = 0.0

        # Raw media buffers + lazy encoded caches
        self._rgb_raw = None  # tuple(bytes|np.ndarray, w, h, enc)
        self._rgb_seq = 0
        self._rgb_jpeg: bytes | None = None
        self._rgb_jpeg_seq = -1
        self._rgb_wh = (0, 0)

        self._depth_raw = None  # tuple(np.ndarray)
        self._depth_seq = 0
        self._depth_jpeg: bytes | None = None
        self._depth_jpeg_seq = -1

        self._cm_grid: np.ndarray | None = None
        self._cm_meta: dict | None = None
        self._cm_seq = 0
        self._cm_png: bytes | None = None
        self._cm_png_seq = -1
        self._cm_persistent: dict[tuple[int, int], int] = {}
        self._cm_known: set[tuple[int, int]] = set()
        self.astar_blocked = False
        self.astar_path: list[list[float]] = []

        # Per-topic message counters (for Hz diagnostics)
        self._counts: dict[str, int] = {}
        self._last_rate_t = time.monotonic()
        self._last_counts: dict[str, int] = {}
        self.topic_hz: dict[str, float] = {}

    def _rel_t(self) -> float:
        if self.sim_t is not None and self.t0_sim is not None:
            return max(0.0, self.sim_t - self.t0_sim)
        return max(0.0, time.monotonic() - self.t_start)

    def _bump(self, name: str):
        self._counts[name] = self._counts.get(name, 0) + 1
        self.last_rx_wall = time.monotonic()

    def set_sim_time(self, t_sec: float):
        with self.lock:
            if t_sec <= 0.0:
                return
            self.sim_t = t_sec
            if self.t0_sim is None:
                self.t0_sim = t_sec

    def update_rgb_raw(self, data: bytes, width: int, height: int, encoding: str):
        with self.lock:
            self._rgb_raw = (data, int(width), int(height), str(encoding))
            self._rgb_wh = (int(width), int(height))
            self._rgb_seq += 1
            self._bump('rgb')

    def update_rgb_jpeg(self, jpeg_bytes: bytes, width: int = 640, height: int = 480):
        with self.lock:
            self._rgb_raw = None
            self._rgb_jpeg = jpeg_bytes
            self._rgb_wh = (int(width), int(height))
            self._rgb_seq += 1
            self._rgb_jpeg_seq = self._rgb_seq
            self._bump('rgb')

    def update_depth_raw(self, arr_u16: np.ndarray):
        with self.lock:
            self._depth_raw = arr_u16
            self._depth_seq += 1
            self._bump('depth')

    def update_costmap(self, grid_i8: np.ndarray, ox: float, oy: float, res: float):
        occ = int(np.sum(grid_i8 >= 50))
        with self.lock:
            self._cm_grid = grid_i8
            self._cm_seq += 1
            # Accumulate persistent SLAM obstacle & mapped cells in odom frame (0.10m bins)
            h, w = grid_i8.shape
            ys, xs = np.where(grid_i8 >= 50)
            for r, c in zip(ys[::2], xs[::2]):
                wx = ox + (c + 0.5) * res
                wy = oy + (r + 0.5) * res
                key = (int(round(wx / 0.10)), int(round(wy / 0.10)))
                self._cm_persistent[key] = min(20, self._cm_persistent.get(key, 0) + 2)
            ky, kx = np.where(grid_i8 >= 0)
            for r, c in zip(ky[::4], kx[::4]):
                wx = ox + (c + 0.5) * res
                wy = oy + (r + 0.5) * res
                self._cm_known.add((int(round(wx / 0.20)), int(round(wy / 0.20))))
            mapped_m2 = round(len(self._cm_known) * 0.04, 1)
            self._cm_meta = {
                'w': int(w), 'h': int(h), 'res': round(float(res), 4),
                'ox': round(float(ox), 3), 'oy': round(float(oy), 3),
                'occ': occ, 'seq': self._cm_seq,
                'persist_obs': len(self._cm_persistent),
                'mapped_m2': mapped_m2,
            }
            # Compute lightweight A* detour preview toward ball if known
            start = (self.leg_odom[0], self.leg_odom[1]) if self.leg_odom else (0.0, 0.0)
            goal = None
            wm = self.ball_status.get('world_model', {}) if isinstance(self.ball_status, dict) else {}
            b_odom = wm.get('position') or wm.get('ball_odom') or wm.get('position_odom')
            if isinstance(b_odom, (list, tuple)) and len(b_odom) >= 2:
                goal = (float(b_odom[0]), float(b_odom[1]))
            elif self.ball_3d is not None and self.leg_odom is not None:
                # Approximate odom target from camera-frame depth if world_model odom not present
                yaw = self.leg_odom[3]
                bx, by = float(self.ball_3d[2]), -float(self.ball_3d[0])
                if 0.05 < math.hypot(bx, by) < 6.0:
                    goal = (start[0] + bx * math.cos(yaw) - by * math.sin(yaw),
                            start[1] + bx * math.sin(yaw) + by * math.cos(yaw))
            if goal is not None:
                blocked, path = _compute_astar_2d(grid_i8, ox, oy, res, start, goal)
                self.astar_blocked = blocked
                self.astar_path = path
            self._bump('costmap')

    def update_mode(self, payload: dict):
        with self.lock:
            self.mode = payload
            mname = str(payload.get('mode', 'unknown')).lower()
            if mname != self.last_mode_name:
                self.mode_hist.append((round(self._rel_t(), 2), mname, str(payload.get('reason', ''))[:48]))
                self.last_mode_name = mname
            self._bump('mode')

    def update_estop(self, tripped: bool):
        with self.lock:
            self.estop = bool(tripped)
            self._bump('estop')

    def update_safety(self, level: int, msg: str):
        with self.lock:
            self.safety = {'level': int(level), 'msg': msg[:120]}
            self._bump('safety')

    def update_bt(self, payload: dict):
        with self.lock:
            self.bt = payload
            self._bump('bt')

    def update_bt_tree(self, payload: dict):
        with self.lock:
            self.bt_tree = payload
            self._bump('bt_tree')

    def update_cmd_direct(self, vx: float, wz: float):
        with self.lock:
            self.cmd_direct = [round(vx, 3), round(wz, 3)]
            self._bump('cmd_direct')

    def update_cmd_vel(self, vx: float, wz: float):
        with self.lock:
            self.cmd_vel = [round(vx, 3), round(wz, 3)]
            self._bump('cmd_vel')

    def update_kick(self, foot: str):
        with self.lock:
            self.kick_cmd = foot
            if foot:
                self.kick_cmd_t = self._rel_t()
            self._bump('kick')

    def update_walk_status(self, payload: dict):
        with self.lock:
            self.walk_status = payload
            self._bump('walk_status')

    def update_global_pose(self, x: float, y: float, yaw: float, cov_xx: float, cov_xy: float, cov_yy: float):
        with self.lock:
            self.global_pose = {
                'x': round(float(x), 3),
                'y': round(float(y), 3),
                'yaw': round(float(yaw), 4),
                'cov': [round(float(cov_xx), 5), round(float(cov_xy), 5), round(float(cov_yy), 5)],
            }
            self._bump('global_pose')

    def update_global_status(self, payload: dict):
        with self.lock:
            self.global_status = payload
            self._bump('global_status')

    def update_goal_pose(self, frame_id: str, x: float, y: float):
        with self.lock:
            self.goal_pose = {'frame': frame_id, 'x': round(float(x), 3), 'y': round(float(y), 3)}
            self._bump('goal_pose')

    def update_track_grid(self, grid_i8: np.ndarray, ox: float, oy: float, res: float):
        ys, xs = np.where(grid_i8 >= 50)
        pts = []
        step = max(1, len(xs) // 160)
        for r, c in zip(ys[::step], xs[::step]):
            pts.append([round(float(ox + (c + 0.5) * res), 2), round(float(oy + (r + 0.5) * res), 2)])
        with self.lock:
            self.track_obs = pts
            self._bump('track_grid')

    def update_global_path(self, pts: list[list[float]]):
        with self.lock:
            self.global_path = pts[:200]
            self._bump('global_path')

    def update_ball_status(self, payload: dict):
        with self.lock:
            self.ball_status = payload
            self._bump('ball_status')

    def update_ball_3d(self, xyz: list[float]):
        with self.lock:
            self.ball_3d = [round(float(v), 3) for v in xyz[:3]]
            self._bump('ball_3d')

    def update_yolo(self, dets: list[dict]):
        with self.lock:
            self.yolo = dets
            self._bump('yolo')

    def update_head_target(self, pt: list[float]):
        with self.lock:
            self.head_target = [round(float(v), 2) for v in pt[:3]]
            self._bump('head_target')

    def update_target_center(self, pt: list[float]):
        with self.lock:
            self.target_center = [round(float(v), 2) for v in pt[:3]]
            self._bump('target_center')

    def update_leg_odom(self, x: float, y: float, z: float, yaw: float):
        with self.lock:
            self.leg_odom = [round(x, 4), round(y, 4), round(z, 4), round(yaw, 4)]
            if not self.leg_trail or math.hypot(x - self.leg_trail[-1][0], y - self.leg_trail[-1][1]) >= 0.025:
                self.leg_trail.append([round(x, 3), round(y, 3)])
            self._bump('odom')

    def update_gt_odom(self, x: float, y: float, z: float, yaw: float):
        with self.lock:
            self.gt_odom = [round(x, 4), round(y, 4), round(z, 4), round(yaw, 4)]
            if not self.gt_trail or math.hypot(x - self.gt_trail[-1][0], y - self.gt_trail[-1][1]) >= 0.025:
                self.gt_trail.append([round(x, 3), round(y, 3)])
            self._bump('gt_odom')

    def update_leg_status(self, payload: dict):
        with self.lock:
            self.leg_status = payload
            self._bump('leg_status')

    def update_body_imu(self, r: float, p: float, y: float, an: float, gn: float):
        with self.lock:
            self.body_imu = {
                'r': round(r, 4), 'p': round(p, 4), 'y': round(y, 4),
                'an': round(an, 3), 'gn': round(gn, 4),
            }
            self.imu_hist.append([round(an, 2), round(gn, 3)])
            self._bump('imu')

    def update_joints(self, mapping: dict[str, float],
                      vel: dict[str, float] | None = None,
                      eff: dict[str, float] | None = None):
        with self.lock:
            self.joints = mapping
            if vel is not None:
                self.joints_vel = vel
            if eff is not None:
                self.joints_eff = eff
            self._bump('joints')

    def update_head_js(self, mapping: dict[str, float]):
        with self.lock:
            self.head_js = mapping
            self._bump('head_js')

    def update_head_yaw_cmd(self, val: float):
        with self.lock:
            self.head_yaw_cmd = round(float(val), 4)

    def get_rgb_jpeg(self) -> tuple[int, bytes | None]:
        with self.lock:
            seq = self._rgb_seq
            if seq == self._rgb_jpeg_seq and self._rgb_jpeg is not None:
                return seq, self._rgb_jpeg
            raw = self._rgb_raw
            q = self.jpeg_quality
        if raw is None:
            return seq, None
        data, w, h, enc = raw
        arr = np.frombuffer(data, dtype=np.uint8)
        if enc == 'rgb8' and arr.size == w * h * 3:
            img = cv2.cvtColor(arr.reshape(h, w, 3), cv2.COLOR_RGB2BGR)
        elif enc == 'bgr8' and arr.size == w * h * 3:
            img = arr.reshape(h, w, 3)
        else:
            return seq, None
        ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, q])
        if not ok:
            return seq, None
        jb = buf.tobytes()
        with self.lock:
            if self._rgb_seq == seq:
                self._rgb_jpeg = jb
                self._rgb_jpeg_seq = seq
        return seq, jb

    def get_depth_jpeg(self) -> tuple[int, bytes | None]:
        with self.lock:
            seq = self._depth_seq
            if seq == self._depth_jpeg_seq and self._depth_jpeg is not None:
                return seq, self._depth_jpeg
            dm = self._depth_raw
        if dm is None:
            return seq, None
        # Colorize 0.3..4.0m aligned depth into compact Turbo/Jet PiP JPEG
        d_m = dm.astype(np.float32) * 0.001
        valid = (d_m > 0.05) & (d_m < 4.5)
        norm = np.clip((4.0 - d_m) / 3.7, 0.0, 1.0)
        u8 = (norm * 255.0).astype(np.uint8)
        color = cv2.applyColorMap(u8, cv2.COLORMAP_JET)
        color[~valid] = (18, 15, 12)
        if color.shape[1] > 320:
            color = cv2.resize(color, (320, 240), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode('.jpg', color, [cv2.IMWRITE_JPEG_QUALITY, 72])
        if not ok:
            return seq, None
        jb = buf.tobytes()
        with self.lock:
            if self._depth_seq == seq:
                self._depth_jpeg = jb
                self._depth_jpeg_seq = seq
        return seq, jb

    def get_costmap_png(self) -> tuple[int, bytes | None]:
        with self.lock:
            seq = self._cm_seq
            if seq == self._cm_png_seq and self._cm_png is not None:
                return seq, self._cm_png
            grid = None if self._cm_grid is None else self._cm_grid.copy()
        if grid is None:
            return seq, None
        h, w = grid.shape
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        known = grid >= 0
        free = (grid >= 0) & (grid < 50)
        occ = grid >= 50
        # OpenCV imencode uses BGRA
        rgba[free] = (46, 54, 34, 110)
        rgba[occ] = (230, 75, 225, 235)
        rgba[~known] = (0, 0, 0, 0)
        # Flip vertically so row 0 (min y) is at bottom of canvas
        rgba = np.flipud(rgba)
        ok, buf = cv2.imencode('.png', rgba)
        if not ok:
            return seq, None
        pb = buf.tobytes()
        with self.lock:
            if self._cm_seq == seq:
                self._cm_png = pb
                self._cm_png_seq = seq
        return seq, pb

    def snapshot(self) -> dict:
        now = time.monotonic()
        with self.lock:
            dt = now - self._last_rate_t
            if dt >= 1.0:
                for k, v in self._counts.items():
                    prev = self._last_counts.get(k, 0)
                    self.topic_hz[k] = round((v - prev) / dt, 1)
                self._last_counts = dict(self._counts)
                self._last_rate_t = now

            persist_pts = [[round(k[0] * 0.10, 2), round(k[1] * 0.10, 2)]
                           for k, v in self._cm_persistent.items() if v >= 2]
            if len(persist_pts) > 400:
                persist_pts = persist_pts[-400:]

            is_full_body = len(self.joints) >= 14 or any('shoulder' in k or 'elbow' in k for k in self.joints)
            stale_s = round(now - self.last_rx_wall, 2) if self.last_rx_wall > 0 else -1.0

            return {
                'source': self.source,
                't': round(self._rel_t(), 2),
                'uptime_s': round(now - self.t_start, 1),
                'stale_s': stale_s,
                'is_full_body': is_full_body,
                'topic_hz': dict(self.topic_hz),
                'estop': self.estop,
                'safety': dict(self.safety),
                'mode': dict(self.mode),
                'mode_hist': list(self.mode_hist)[-6:],
                'bt': dict(self.bt),
                'bt_tree': self.bt_tree,
                'cmd_direct': list(self.cmd_direct),
                'cmd_vel': list(self.cmd_vel),
                'kick_cmd': self.kick_cmd,
                'kick_active': (self._rel_t() - self.kick_cmd_t) < 2.2 or bool(self.walk_status.get('kicking')),
                'walk_status': dict(self.walk_status),
                'ball_status': dict(self.ball_status),
                'ball_3d': list(self.ball_3d) if self.ball_3d is not None else None,
                'yolo': list(self.yolo),
                'head_target': list(self.head_target) if self.head_target is not None else None,
                'target_center': list(self.target_center) if self.target_center is not None else None,
                'leg_odom': list(self.leg_odom) if self.leg_odom is not None else None,
                'gt_odom': list(self.gt_odom) if self.gt_odom is not None else None,
                'leg_trail': list(self.leg_trail),
                'gt_trail': list(self.gt_trail),
                'leg_status': dict(self.leg_status),
                'global_pose': dict(self.global_pose) if self.global_pose is not None else None,
                'global_status': dict(self.global_status),
                'goal_pose': dict(self.goal_pose) if self.goal_pose is not None else None,
                'track_obs': list(self.track_obs),
                'global_path': list(self.global_path),
                'costmap_meta': dict(self._cm_meta) if self._cm_meta is not None else None,
                'persist_obs': persist_pts,
                'astar_blocked': self.astar_blocked,
                'astar_path': list(self.astar_path),
                'body_imu': dict(self.body_imu),
                'imu_hist': list(self.imu_hist),
                'joints': dict(self.joints),
                'head_js': dict(self.head_js),
                'head_yaw_cmd': self.head_yaw_cmd,
                'rgb_meta': {'w': self._rgb_wh[0], 'h': self._rgb_wh[1], 'seq': self._rgb_seq},
                'depth_meta': {'seq': self._depth_seq},
            }


def _start_ros_bridge(store: TelemetryStore, use_sim_time: bool, stop_ev: threading.Event):
    import rclpy
    from diagnostic_msgs.msg import DiagnosticArray
    from geometry_msgs.msg import PointStamped, PoseStamped, PoseWithCovarianceStamped, TwistStamped
    from nav_msgs.msg import OccupancyGrid, Odometry, Path as NavPath
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
    from rosgraph_msgs.msg import Clock
    from sensor_msgs.msg import CompressedImage, Image, Imu, JointState
    from std_msgs.msg import Bool, Float64, String
    from vision_msgs.msg import Detection2DArray

    class HudBridgeNode(Node):
        """Strictly read-only ROS 2 telemetry collector."""

        def __init__(self):
            params = [Parameter('use_sim_time', Parameter.Type.BOOL, use_sim_time)]
            super().__init__('cyber_hud_web_bridge', parameter_overrides=params)
            self._last_rgb_t = 0.0
            self._last_depth_t = 0.0
            self._last_cm_t = 0.0
            self._last_imu_t = 0.0
            self._last_js_t = 0.0
            self._last_odom_t = 0.0
            self._last_gt_t = 0.0

            latched = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE,
                                 durability=DurabilityPolicy.TRANSIENT_LOCAL)
            rel = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)

            self.create_subscription(Clock, '/clock', self._on_clock, qos_profile_sensor_data)
            # Camera RGB (supports both raw double/single namespace and compressed)
            self.create_subscription(CompressedImage, '/camera/camera/color/image_raw/compressed',
                                     self._on_rgb_comp, qos_profile_sensor_data)
            self.create_subscription(CompressedImage, '/camera/color/image_raw/compressed',
                                     self._on_rgb_comp, qos_profile_sensor_data)
            self.create_subscription(Image, '/camera/camera/color/image_raw', self._on_rgb, qos_profile_sensor_data)
            self.create_subscription(Image, '/camera/color/image_raw', self._on_rgb, qos_profile_sensor_data)
            # Depth
            self.create_subscription(Image, '/camera/camera/aligned_depth_to_color/image_raw',
                                     self._on_depth, qos_profile_sensor_data)
            self.create_subscription(Image, '/camera/aligned_depth_to_color/image_raw',
                                     self._on_depth, qos_profile_sensor_data)
            # Perception & Ball Tracker
            self.create_subscription(Detection2DArray, '/isaac_yolo/detections', self._on_yolo, qos_profile_sensor_data)
            self.create_subscription(PointStamped, '/ball_chase/head_target', self._on_head_target, rel)
            self.create_subscription(PointStamped, '/vision/target_center', self._on_target_center, rel)
            self.create_subscription(PointStamped, '/vision/ball_3d_position', self._on_ball_3d, rel)
            self.create_subscription(String, '/ball_chase/status', self._on_ball_status, rel)
            # SLAM Costmap & Odometry
            self.create_subscription(OccupancyGrid, '/local_costmap/costmap', self._on_costmap, rel)
            self.create_subscription(OccupancyGrid, '/local_costmap/costmap', self._on_costmap, qos_profile_sensor_data)
            self.create_subscription(Odometry, '/odom', self._on_odom, qos_profile_sensor_data)
            self.create_subscription(Odometry, '/odom', self._on_odom, rel)
            self.create_subscription(Odometry, '/sim/ground_truth/odom', self._on_gt_odom, qos_profile_sensor_data)
            self.create_subscription(Odometry, '/localization/odom', self._on_vio_odom, rel)
            self.create_subscription(Odometry, '/visual_slam/tracking/odometry', self._on_vio_odom, rel)
            self.create_subscription(String, '/leg_odometry/status', self._on_leg_status, rel)
            self.create_subscription(String, '/localization/leg_odometry/status', self._on_leg_status, rel)
            self.create_subscription(PoseWithCovarianceStamped, '/localization/global_pose',
                                     self._on_global_pose, qos_profile_sensor_data)
            self.create_subscription(PoseWithCovarianceStamped, '/localization/global_pose',
                                     self._on_global_pose, rel)
            self.create_subscription(String, '/localization/global_status', self._on_global_status, rel)
            self.create_subscription(PoseStamped, '/ball_chase/goal', self._on_goal_pose, rel)
            self.create_subscription(OccupancyGrid, '/obstacles/track_grid', self._on_track_grid, rel)
            self.create_subscription(NavPath, '/ball_chase/global_path', self._on_global_path, rel)
            # Body IMU & Joints
            self.create_subscription(Imu, '/imu/data_raw', self._on_imu, qos_profile_sensor_data)
            self.create_subscription(JointState, '/joint_states', self._on_joints, qos_profile_sensor_data)
            self.create_subscription(JointState, '/head/joint_states', self._on_head_joints, qos_profile_sensor_data)
            self.create_subscription(Float64, '/head/servo_target_rad', self._on_head_yaw_cmd, rel)
            # Behavior Tree, Velocity, Walk, Mode, Safety
            self.create_subscription(String, '/task_bt/state', self._on_bt, rel)
            self.create_subscription(String, '/task_bt/tree_snapshot', self._on_bt_tree, rel)
            self.create_subscription(TwistStamped, '/ball_chase/cmd_vel_direct', self._on_cmd_direct, rel)
            self.create_subscription(TwistStamped, '/ball_chase/cmd_vel', self._on_cmd_vel, rel)
            self.create_subscription(String, '/walk/kick', self._on_kick, rel)
            self.create_subscription(String, '/walk/status', self._on_walk_status, rel)
            self.create_subscription(String, '/mode_manager/state', self._on_mode, latched)
            self.create_subscription(Bool, '/safety/estop', self._on_estop, latched)
            self.create_subscription(DiagnosticArray, '/safety/status', self._on_safety, qos_profile_sensor_data)

        def _on_clock(self, msg):
            store.set_sim_time(msg.clock.sec + msg.clock.nanosec * 1e-9)

        def _on_rgb_comp(self, msg):
            now = time.monotonic()
            if now - self._last_rgb_t < 0.055:
                return
            self._last_rgb_t = now
            store.update_rgb_jpeg(bytes(msg.data))

        def _on_rgb(self, msg):
            now = time.monotonic()
            if now - self._last_rgb_t < 0.060:
                return
            self._last_rgb_t = now
            store.update_rgb_raw(bytes(msg.data), msg.width, msg.height, msg.encoding)

        def _on_depth(self, msg):
            now = time.monotonic()
            if now - self._last_depth_t < 0.11:
                return
            self._last_depth_t = now
            if msg.encoding == '16UC1':
                dm = np.frombuffer(msg.data, dtype=np.uint16).reshape(msg.height, msg.width)[::2, ::2].copy()
            elif msg.encoding == '32FC1':
                df = np.frombuffer(msg.data, dtype=np.float32).reshape(msg.height, msg.width)[::2, ::2]
                df = np.nan_to_num(df, nan=0.0, posinf=0.0, neginf=0.0)
                dm = np.clip(df * 1000.0, 0.0, 65535.0).astype(np.uint16)
            else:
                return
            store.update_depth_raw(dm)

        def _on_yolo(self, msg):
            dets = []
            for det in msg.detections:
                if not det.results:
                    continue
                hyp = det.results[0].hypothesis
                dets.append({
                    'c': str(hyp.class_id),
                    's': round(float(hyp.score), 3),
                    'cx': round(float(det.bbox.center.position.x), 1),
                    'cy': round(float(det.bbox.center.position.y), 1),
                    'w': round(float(det.bbox.size_x), 1),
                    'h': round(float(det.bbox.size_y), 1),
                })
            store.update_yolo(dets)

        def _on_head_target(self, msg):
            store.update_head_target([msg.point.x, msg.point.y, msg.point.z])

        def _on_target_center(self, msg):
            store.update_target_center([msg.point.x, msg.point.y, msg.point.z])

        def _on_ball_3d(self, msg):
            store.update_ball_3d([msg.point.x, msg.point.y, msg.point.z])

        def _on_ball_status(self, msg):
            try:
                store.update_ball_status(json.loads(msg.data))
            except Exception:
                pass

        def _on_costmap(self, msg):
            now = time.monotonic()
            if now - self._last_cm_t < 0.14:
                return
            self._last_cm_t = now
            w, h = msg.info.width, msg.info.height
            if w <= 0 or h <= 0:
                return
            arr = np.array(msg.data, dtype=np.int8).reshape(h, w)
            store.update_costmap(arr, msg.info.origin.position.x, msg.info.origin.position.y, msg.info.resolution)

        def _on_odom(self, msg):
            now = time.monotonic()
            if now - self._last_odom_t < 0.045:
                return
            self._last_odom_t = now
            p, q = msg.pose.pose.position, msg.pose.pose.orientation
            _, _, yaw = _quat_to_rpy(q.x, q.y, q.z, q.w)
            store.update_leg_odom(p.x, p.y, p.z, yaw)

        def _on_gt_odom(self, msg):
            now = time.monotonic()
            if now - self._last_gt_t < 0.045:
                return
            self._last_gt_t = now
            self._has_sim_gt = True
            p, q = msg.pose.pose.position, msg.pose.pose.orientation
            _, _, yaw = _quat_to_rpy(q.x, q.y, q.z, q.w)
            store.update_gt_odom(p.x, p.y, p.z, yaw)

        def _on_vio_odom(self, msg):
            if getattr(self, '_has_sim_gt', False):
                return
            now = time.monotonic()
            if now - self._last_gt_t < 0.055:
                return
            self._last_gt_t = now
            p, q = msg.pose.pose.position, msg.pose.pose.orientation
            _, _, yaw = _quat_to_rpy(q.x, q.y, q.z, q.w)
            # Convert REP-105 VIO odom (+X fwd, +Y left) to pitch display (+Y fwd, -X left)
            store.update_gt_odom(-p.y, p.x, p.z, yaw)

        def _on_leg_status(self, msg):
            try:
                store.update_leg_status(json.loads(msg.data))
            except Exception:
                pass

        def _on_imu(self, msg):
            now = time.monotonic()
            if now - self._last_imu_t < 0.030:
                return
            self._last_imu_t = now
            q, a, g = msg.orientation, msg.linear_acceleration, msg.angular_velocity
            r, p, y = _quat_to_rpy(q.x, q.y, q.z, q.w)
            an = math.sqrt(a.x * a.x + a.y * a.y + a.z * a.z)
            gn = math.sqrt(g.x * g.x + g.y * g.y + g.z * g.z)
            store.update_body_imu(r, p, y, an, gn)

        def _on_joints(self, msg):
            now = time.monotonic()
            if now - self._last_js_t < 0.032:
                return
            self._last_js_t = now
            pos = {n: round(float(v), 4) for n, v in zip(msg.name, msg.position)}
            vel = {n: round(float(v), 4) for n, v in zip(msg.name, msg.velocity)} if msg.velocity else {}
            eff = {n: round(float(v), 4) for n, v in zip(msg.name, msg.effort)} if msg.effort else {}
            store.update_joints(pos, vel, eff)

        def _on_head_joints(self, msg):
            store.update_head_js({n: round(float(v), 4) for n, v in zip(msg.name, msg.position)})

        def _on_head_yaw_cmd(self, msg):
            store.update_head_yaw_cmd(msg.data)

        def _on_bt(self, msg):
            try:
                store.update_bt(json.loads(msg.data))
            except Exception:
                pass

        def _on_bt_tree(self, msg):
            try:
                store.update_bt_tree(json.loads(msg.data))
            except Exception:
                pass

        def _on_cmd_direct(self, msg):
            store.update_cmd_direct(msg.twist.linear.x, msg.twist.angular.z)

        def _on_cmd_vel(self, msg):
            store.update_cmd_vel(msg.twist.linear.x, msg.twist.angular.z)

        def _on_kick(self, msg):
            store.update_kick(msg.data)

        def _on_walk_status(self, msg):
            try:
                store.update_walk_status(json.loads(msg.data))
            except Exception:
                pass

        def _on_mode(self, msg):
            try:
                store.update_mode(json.loads(msg.data))
            except Exception:
                pass

        def _on_estop(self, msg):
            store.update_estop(bool(msg.data))

        def _on_safety(self, msg):
            lvl = max((int.from_bytes(s.level, 'little') if isinstance(s.level, (bytes, bytearray)) else int(s.level)
                       for s in msg.status), default=0)
            txt = '; '.join(f'{s.name}:{s.message}' for s in msg.status[:2]) if msg.status else 'ok'
            store.update_safety(lvl, txt)

        def _on_global_pose(self, msg):
            p = msg.pose.pose.position
            q = msg.pose.pose.orientation
            yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
            cov = msg.pose.covariance
            store.update_global_pose(p.x, p.y, yaw, cov[0], cov[1], cov[7])

        def _on_global_status(self, msg):
            try:
                store.update_global_status(json.loads(msg.data))
            except Exception:
                pass

        def _on_goal_pose(self, msg):
            p = msg.pose.position
            store.update_goal_pose(msg.header.frame_id or 'world', p.x, p.y)

        def _on_track_grid(self, msg):
            w, h = msg.info.width, msg.info.height
            if w > 0 and h > 0:
                grid = np.asarray(msg.data, dtype=np.int8).reshape((h, w))
                store.update_track_grid(grid, msg.info.origin.position.x,
                                        msg.info.origin.position.y, msg.info.resolution)

        def _on_global_path(self, msg):
            pts = [[round(float(ps.pose.position.x), 3), round(float(ps.pose.position.y), 3)]
                   for ps in msg.poses]
            store.update_global_path(pts)

    from rclpy.signals import SignalHandlerOptions
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = HudBridgeNode()
    print('[HUD] ROS 2 read-only bridge spinning...', flush=True)
    try:
        while rclpy.ok() and not stop_ev.is_set():
            rclpy.spin_once(node, timeout_sec=0.05)
    except Exception:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def _start_replay_feeder(store: TelemetryStore, cap_dir: Path, start_s: float, speed: float,
                         stop_ev: threading.Event):
    """Feed a recorded capture dir into TelemetryStore in real time (looped) for testing/demos."""
    events_path = cap_dir / 'events.jsonl'
    if not events_path.exists():
        raise FileNotFoundError(f'Missing {events_path}')
    events = []
    with open(events_path, 'r', encoding='utf-8') as fp:
        for line in fp:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    if not events:
        raise ValueError(f'No events in {events_path}')
    max_t = float(events[-1]['t'])
    print(f'[HUD] Replay feeder loaded {len(events)} events ({max_t:.1f}s) from {cap_dir}', flush=True)

    def _apply(ev):
        k, d = ev['k'], ev['d']
        store.set_sim_time(float(ev['t']) + 1.0)
        if k == 'rgb':
            p = cap_dir / d['f']
            if p.exists():
                store.update_rgb_jpeg(p.read_bytes(), d.get('w', 640), d.get('h', 480))
        elif k == 'depth':
            p = cap_dir / d['f']
            if p.exists():
                dm = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
                if dm is not None:
                    store.update_depth_raw(dm)
        elif k == 'costmap':
            p = cap_dir / d['f']
            if p.exists():
                enc = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
                if enc is not None:
                    arr = np.where(enc == 0, -1, enc.astype(np.int16) - 100).astype(np.int8)
                    store.update_costmap(arr, d['ox'], d['oy'], d['res'])
        elif k == 'yolo':
            store.update_yolo(d)
        elif k == 'head_target':
            store.update_head_target(d)
        elif k == 'target_center':
            store.update_target_center(d)
        elif k == 'ball_3d':
            store.update_ball_3d(d)
        elif k == 'ball_status':
            store.update_ball_status(json.loads(d) if isinstance(d, str) else d)
        elif k == 'leg_odom':
            store.update_leg_odom(*d)
        elif k == 'gt_odom':
            store.update_gt_odom(*d)
        elif k == 'leg_status':
            store.update_leg_status(json.loads(d) if isinstance(d, str) else d)
        elif k == 'body_imu':
            store.update_body_imu(d['r'], d['p'], d['y'], d['an'], d['gn'])
        elif k == 'joints':
            store.update_joints(d)
        elif k == 'head_js':
            store.update_head_js(d)
        elif k == 'head_yaw_cmd':
            store.update_head_yaw_cmd(d)
        elif k == 'bt':
            store.update_bt(json.loads(d) if isinstance(d, str) else d)
        elif k == 'cmd_direct':
            store.update_cmd_direct(*d)
        elif k == 'cmd_vel':
            store.update_cmd_vel(*d)
        elif k == 'kick_cmd':
            store.update_kick(d)
        elif k == 'walk_status':
            store.update_walk_status(json.loads(d) if isinstance(d, str) else d)
        elif k == 'mode':
            store.update_mode(json.loads(d) if isinstance(d, str) else d)
        elif k == 'estop':
            store.update_estop(bool(d))
        elif k == 'safety':
            store.update_safety(d['level'], d['msg'])

    while not stop_ev.is_set():
        # Fast-forward up to start_s quickly (skip heavy rgb/depth/costmap decoding until start_s)
        idx = 0
        last_rgb_ev = None
        last_depth_ev = None
        last_cm_ev = None
        while idx < len(events) and float(events[idx]['t']) < start_s:
            ev = events[idx]
            k = ev['k']
            if k == 'rgb':
                last_rgb_ev = ev
            elif k == 'depth':
                last_depth_ev = ev
            elif k == 'costmap':
                last_cm_ev = ev
            else:
                _apply(ev)
            idx += 1
        for ev in (last_rgb_ev, last_depth_ev, last_cm_ev):
            if ev is not None:
                _apply(ev)

        wall0 = time.monotonic()
        sim0 = start_s
        while idx < len(events) and not stop_ev.is_set():
            ev = events[idx]
            target_wall = wall0 + (float(ev['t']) - sim0) / max(0.05, speed)
            rem = target_wall - time.monotonic()
            if rem > 0.004:
                stop_ev.wait(min(rem, 0.05))
                continue
            _apply(ev)
            idx += 1
        # Pause briefly before looping
        stop_ev.wait(1.5)
        with store.lock:
            store.leg_trail.clear()
            store.gt_trail.clear()
            store._cm_persistent.clear()
            store._cm_known.clear()
            store.mode_hist.clear()
            store.last_mode_name = ''


class MotorProxy:
    """Bounded local proxy for safety/humanoid_safety motor_web_node.

    Read-only status is proxied from local motor_web_node (with a read-only
    fallback synthesized from TelemetryStore /joint_states when motor_web_node
    is not running). Action forwarding (POST /api/motor/action) is opt-in via
    --enable-motor-actions and preserves motor_web_node's same-origin guard.
    """

    DEFAULT_CANDIDATES = ('http://127.0.0.1:8081', 'http://127.0.0.1:8091', 'http://127.0.0.1:8080')

    def __init__(self, store: TelemetryStore, motor_url: str = 'auto', enable_actions: bool = False):
        self.store = store
        self.configured_url = motor_url.strip().rstrip('/')
        self.enable_actions = bool(enable_actions)
        self._lock = threading.Lock()
        self._resolved_url: str | None = None if self.configured_url in ('', 'auto') else self.configured_url
        self._last_probe_t = 0.0

    def _probe(self) -> str | None:
        now = time.monotonic()
        with self._lock:
            if self._resolved_url is not None:
                return self._resolved_url
            if self.configured_url not in ('', 'auto'):
                self._resolved_url = self.configured_url
                return self._resolved_url
            if now - self._last_probe_t < 3.0:
                return None
            self._last_probe_t = now
        for cand in self.DEFAULT_CANDIDATES:
            try:
                with urllib.request.urlopen(f'{cand}/api/status', timeout=0.35) as resp:
                    if resp.status == 200:
                        with self._lock:
                            self._resolved_url = cand
                        return cand
            except Exception:
                continue
        return None

    def _fallback_status(self) -> dict:
        with self.store.lock:
            joints = dict(self.store.joints)
            vels = dict(self.store.joints_vel)
            effs = dict(self.store.joints_eff)
            estop = self.store.estop
            safety = dict(self.store.safety)
            stale_s = (time.monotonic() - self.store.last_rx_wall) if self.store.last_rx_wall > 0 else 999.0
        online = bool(joints) and stale_s < 1.5
        motors = [
            {
                'joint_name': name,
                'motor_id': None,
                'model': 'telemetry-only',
                'can_interface': None,
                'online': online,
                'source_age_ms': round(stale_s * 1000.0, 1) if online else None,
                'position_rad': pos,
                'velocity_radps': vels.get(name),
                'effort_nm': effs.get(name),
                'temperature_c': None,
                'temperature_source_age_ms': None,
            }
            for name, pos in joints.items()
        ]
        sup_lvl = int(safety.get('level', -1))
        return {
            'domain_id': int(os.environ.get('ROS_DOMAIN_ID', '0') or 0),
            'source_topic': '/joint_states (Cyber-HUD read-only fallback)',
            'connected': online,
            'estop': estop if sup_lvl >= 0 else None,
            'last_reported_estop': estop,
            'supervisor_online': sup_lvl >= 0 and stale_s < 2.0,
            'supervisor_level': sup_lvl if sup_lvl >= 0 else None,
            'supervisor_message': safety.get('msg', 'waiting'),
            'motors': motors,
            'config': {'path': '', 'parameters': None, 'error': None},
            'control': {'connected': False, 'home_supported': False, 'zero_supported': False, 'busy': False},
            'bridge_proxy': {
                'upstream_connected': False,
                'fallback_readonly': True,
                'motor_url': self.configured_url,
                'actions_enabled': self.enable_actions,
            },
        }

    def get_status(self) -> dict:
        url = self._probe()
        if url:
            try:
                with urllib.request.urlopen(f'{url}/api/status', timeout=0.6) as resp:
                    data = json.loads(resp.read().decode('utf-8'))
                    data['bridge_proxy'] = {
                        'upstream_connected': True,
                        'fallback_readonly': False,
                        'motor_url': url,
                        'actions_enabled': self.enable_actions,
                    }
                    return data
            except Exception:
                if self.configured_url in ('', 'auto'):
                    with self._lock:
                        self._resolved_url = None
        return self._fallback_status()

    def forward_action(self, body_bytes: bytes) -> tuple[int, bytes]:
        if not self.enable_actions:
            err = {'error': 'Motor actions disabled on bridge (pass --enable-motor-actions to forward to motor_web_node)'}
            return 405, json.dumps(err).encode('utf-8')
        url = self._probe()
        if not url:
            return 503, json.dumps({'error': 'motor_web_node is not reachable locally'}).encode('utf-8')
        req = urllib.request.Request(
            f'{url}/api/action',
            data=body_bytes,
            headers={'Content-Type': 'application/json'},
            method='POST',
        )
        try:
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()
        except Exception as e:
            return 502, json.dumps({'error': f'Upstream motor_web_node error: {e}'}).encode('utf-8')


def make_handler(
    store: TelemetryStore,
    motor_proxy: MotorProxy,
    stream_hz: float,
    stop_ev: threading.Event,
    blackbox: BlackboxRecorder | None = None,
):
    period = 1.0 / max(1.0, min(30.0, stream_hz))

    class HudHttpHandler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, fmt, *args):
            pass  # keep terminal clean

        def _cors(self, allow_post: bool = False):
            self.send_header('Access-Control-Allow-Origin', '*')
            self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS' if allow_post else 'GET, OPTIONS')
            self.send_header('Access-Control-Allow-Headers', 'Content-Type')

        def do_OPTIONS(self):
            self.send_response(204)
            self._cors(allow_post=False)
            self.send_header('Content-Length', '0')
            self.end_headers()

        def _send_bytes(self, code: int, ctype: str, body: bytes, cache: str = 'no-store', cors: bool = True):
            self.send_response(code)
            if cors:
                self._cors()
            self.send_header('Content-Type', ctype)
            self.send_header('Cache-Control', cache)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _check_same_origin(self) -> bool:
            origin = self.headers.get('Origin')
            if ((origin and urlsplit(origin).netloc != self.headers.get('Host'))
                    or self.headers.get('Sec-Fetch-Site') == 'cross-site'):
                self._send_bytes(403, 'application/json',
                                 json.dumps({'error': 'Same-origin requests required'}).encode(), cors=False)
                return False
            return True

        def _read_json_body(self, optional: bool = False) -> tuple[bool, bytes, dict]:
            try:
                length = int(self.headers.get('Content-Length', '0'))
            except ValueError:
                self._send_bytes(400, 'application/json', json.dumps({'error': 'Invalid Content-Length'}).encode(), cors=False)
                return False, b'', {}
            if length == 0 and optional:
                return True, b'{}', {}
            try:
                if not 0 < length <= 4096 or self.headers.get_content_type() != 'application/json':
                    raise ValueError('Expected a JSON body of at most 4096 bytes')
                raw = self.rfile.read(length)
                data = json.loads(raw.decode('utf-8'))
                if not isinstance(data, dict):
                    raise ValueError('Expected JSON object')
                return True, raw, data
            except (ValueError, TypeError, UnicodeError) as error:
                self._send_bytes(400, 'application/json', json.dumps({'error': str(error)}).encode(), cors=False)
                return False, b'', {}

        def do_POST(self):
            parsed = urlsplit(self.path)
            path = parsed.path

            if path == '/api/motor/action':
                if not self._check_same_origin():
                    return
                ok, raw, _ = self._read_json_body(optional=False)
                if not ok:
                    return
                code, body = motor_proxy.forward_action(raw)
                self._send_bytes(code, 'application/json', body, cors=False)
                return

            if path.startswith('/api/blackbox/'):
                if blackbox is None:
                    self._send_bytes(503, 'application/json', json.dumps({'error': 'Blackbox disabled'}).encode(), cors=False)
                    return
                if not self._check_same_origin():
                    return
                ok, _, data = self._read_json_body(optional=True)
                if not ok:
                    return
                if path == '/api/blackbox/dump':
                    meta = blackbox.dump_ring(reason=str(data.get('reason', 'manual')))
                    self._send_bytes(200, 'application/json', json.dumps({'ok': True, 'capture': meta}).encode(), cors=False)
                    return
                if path == '/api/blackbox/auto_estop':
                    blackbox.set_auto_estop(bool(data.get('enabled', True)))
                    self._send_bytes(200, 'application/json', json.dumps({'ok': True, 'status': blackbox.status()}).encode(), cors=False)
                    return
                if path == '/api/blackbox/mcap/start':
                    topics = data.get('topics') if isinstance(data.get('topics'), list) else None
                    code, resp = blackbox.start_mcap(topics=topics, tag=str(data.get('tag', 'mcap')))
                    self._send_bytes(code, 'application/json', json.dumps(resp).encode(), cors=False)
                    return
                if path == '/api/blackbox/mcap/stop':
                    code, resp = blackbox.stop_mcap()
                    self._send_bytes(code, 'application/json', json.dumps(resp).encode(), cors=False)
                    return

            self._send_bytes(405, 'application/json', json.dumps({'error': 'Unsupported endpoint'}).encode(), cors=False)

        def do_GET(self):
            parsed = urlsplit(self.path)
            path = parsed.path

            if path in ('/', '/index.html'):
                html_path = STATIC_DIR / 'index.html'
                if not html_path.exists():
                    self._send_bytes(404, 'text/plain', b'Missing static/index.html')
                    return
                self._send_bytes(200, 'text/html; charset=utf-8', html_path.read_bytes())
                return

            if path == '/api/health':
                body = json.dumps({
                    'ok': True, 'source': store.source,
                    'uptime_s': round(time.monotonic() - store.t_start, 1),
                    'motor_actions_enabled': motor_proxy.enable_actions,
                }).encode()
                self._send_bytes(200, 'application/json', body)
                return

            if path == '/api/state':
                body = json.dumps(store.snapshot(), separators=(',', ':')).encode()
                self._send_bytes(200, 'application/json', body)
                return

            if path == '/api/motor/status':
                body = json.dumps(motor_proxy.get_status(), separators=(',', ':')).encode()
                self._send_bytes(200, 'application/json', body)
                return

            if path == '/api/blackbox/status':
                if blackbox is None:
                    self._send_bytes(503, 'application/json', json.dumps({'error': 'Blackbox disabled'}).encode())
                    return
                body = json.dumps(blackbox.status(), separators=(',', ':')).encode()
                self._send_bytes(200, 'application/json', body)
                return

            if path == '/api/blackbox/download':
                if blackbox is None:
                    self._send_bytes(503, 'text/plain', b'Blackbox disabled')
                    return
                qs = parse_qs(parsed.query)
                name = qs.get('name', [''])[0]
                fpath = blackbox.resolve_download_file(name)
                if fpath is None:
                    self._send_bytes(404, 'text/plain', b'Capture not found')
                    return
                data = fpath.read_bytes()
                self.send_response(200)
                self._cors()
                self.send_header('Content-Type', 'application/x-ndjson; charset=utf-8')
                self.send_header('Content-Disposition', f'attachment; filename="{name}_events.jsonl"')
                self.send_header('Cache-Control', 'no-store')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            if path == '/api/stream':
                self.send_response(200)
                self._cors()
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Cache-Control', 'no-cache')
                self.send_header('Connection', 'keep-alive')
                self.send_header('X-Accel-Buffering', 'no')
                self.end_headers()
                try:
                    while not stop_ev.is_set():
                        t0 = time.monotonic()
                        payload = json.dumps(store.snapshot(), separators=(',', ':'))
                        chunk = f'data: {payload}\n\n'.encode('utf-8')
                        self.wfile.write(chunk)
                        self.wfile.flush()
                        sleep_s = period - (time.monotonic() - t0)
                        if sleep_s > 0:
                            stop_ev.wait(sleep_s)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                return

            if path == '/api/camera.jpg':
                _, jb = store.get_rgb_jpeg()
                if jb is None:
                    self._send_bytes(204, 'image/jpeg', b'')
                    return
                self._send_bytes(200, 'image/jpeg', jb)
                return

            if path == '/api/depth.jpg':
                _, jb = store.get_depth_jpeg()
                if jb is None:
                    self._send_bytes(204, 'image/jpeg', b'')
                    return
                self._send_bytes(200, 'image/jpeg', jb)
                return

            if path == '/api/costmap.png':
                _, pb = store.get_costmap_png()
                if pb is None:
                    self._send_bytes(204, 'image/png', b'')
                    return
                self._send_bytes(200, 'image/png', pb)
                return

            if path in ('/api/camera.mjpg', '/api/depth.mjpg'):
                is_depth = (path == '/api/depth.mjpg')
                qs = parse_qs(parsed.query)
                fps = float(qs.get('fps', ['10' if is_depth else '15'])[0])
                mjpeg_dt = 1.0 / max(1.0, min(25.0, fps))
                boundary = b'frame'
                self.send_response(200)
                self._cors()
                self.send_header('Content-Type', f'multipart/x-mixed-replace; boundary={boundary.decode()}')
                self.send_header('Cache-Control', 'no-cache')
                self.send_header('Connection', 'close')
                self.end_headers()
                last_seq = -1
                try:
                    while not stop_ev.is_set():
                        t0 = time.monotonic()
                        seq, jb = store.get_depth_jpeg() if is_depth else store.get_rgb_jpeg()
                        if jb is not None and seq != last_seq:
                            last_seq = seq
                            hdr = (
                                b'--' + boundary + b'\r\n'
                                b'Content-Type: image/jpeg\r\n'
                                b'Content-Length: ' + str(len(jb)).encode() + b'\r\n\r\n'
                            )
                            self.wfile.write(hdr + jb + b'\r\n')
                            self.wfile.flush()
                        sleep_s = mjpeg_dt - (time.monotonic() - t0)
                        if sleep_s > 0:
                            stop_ev.wait(sleep_s)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                return

            self._send_bytes(404, 'text/plain', b'Not found')

    return HudHttpHandler


def main():
    ap = argparse.ArgumentParser(description='Triton Droids Read-Only Cyber-HUD Web Bridge')
    ap.add_argument('--bind', default='0.0.0.0', help='HTTP bind address (default 0.0.0.0)')
    ap.add_argument('--port', type=int, default=8090, help='HTTP port (default 8090)')
    ap.add_argument('--hz', type=float, default=15.0, help='SSE telemetry push rate Hz (default 15)')
    ap.add_argument('--jpeg-quality', type=int, default=75, help='Camera JPEG quality 30..95')
    ap.add_argument('--sim-time', action='store_true', help='Use /clock sim time in ROS 2 node')
    ap.add_argument('--motor-url', default='auto', help='Local motor_web_node URL or "auto" (probes 8081/8091/8080)')
    ap.add_argument('--enable-motor-actions', action='store_true',
                    help='Opt-in: forward same-origin POST /api/motor/action to local motor_web_node')
    ap.add_argument('--replay', default='', help='Optional recorded capture dir to replay without ROS 2')
    ap.add_argument('--start-s', type=float, default=0.0, help='Replay start timestamp (s)')
    ap.add_argument('--speed', type=float, default=1.0, help='Replay speed multiplier')
    ap.add_argument('--blackbox-dir', default=str(REPO_ROOT / 'log' / 'blackbox'),
                    help='Directory for flight recorder ring dumps and MCAP bags')
    ap.add_argument('--blackbox-sec', type=float, default=30.0,
                    help='In-memory blackbox ring buffer window in seconds (default 30)')
    args = ap.parse_args()

    stop_ev = threading.Event()
    source = 'replay' if args.replay else 'ros2'
    store = TelemetryStore(source=source, jpeg_quality=args.jpeg_quality)
    motor_proxy = MotorProxy(store, motor_url=args.motor_url, enable_actions=args.enable_motor_actions)
    blackbox = BlackboxRecorder(store, output_dir=Path(args.blackbox_dir), ring_seconds=args.blackbox_sec)
    blackbox.start()

    if args.replay:
        feeder = threading.Thread(
            target=_start_replay_feeder,
            args=(store, Path(args.replay), args.start_s, args.speed, stop_ev),
            daemon=True,
        )
    else:
        feeder = threading.Thread(
            target=_start_ros_bridge,
            args=(store, args.sim_time, stop_ev),
            daemon=True,
        )
    feeder.start()

    server = ThreadingHTTPServer(
        (args.bind, args.port),
        make_handler(store, motor_proxy, args.hz, stop_ev, blackbox=blackbox),
    )
    server.daemon_threads = True

    def _handle_sig(_sig, _frame):
        stop_ev.set()
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    print(f'[HUD] Cyber-HUD Web Bridge ready ({source}) -> http://{args.bind}:{args.port}/', flush=True)
    print(f'[HUD] Standalone HTML can connect to: http://<this-host-ip>:{args.port}', flush=True)
    try:
        server.serve_forever()
    finally:
        stop_ev.set()
        blackbox.stop()
        server.server_close()
        feeder.join(timeout=2.0)
        print('[HUD] Shutdown complete', flush=True)


if __name__ == '__main__':
    main()
