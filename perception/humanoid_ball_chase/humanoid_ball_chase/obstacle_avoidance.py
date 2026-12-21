"""ROS-independent dynamic-obstacle tracking, planning helpers and arbitration.

Coordinates are expressed in the odometry/map frame unless a camera transform
is explicitly named.  Occupancy grids use ROS row-major layout, with row zero
at ``origin_xy`` and increasing rows along +y.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Sequence

import numpy as np


def _matrix(value, shape):
    try:
        out = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError):
        return None
    return out if out.shape == shape and np.isfinite(out).all() else None


def _wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def _point_segment_distance(point, start, end) -> float:
    point, start, end = (np.asarray(v, dtype=float) for v in (point, start, end))
    delta = end - start
    denom = float(delta @ delta)
    if denom <= 1e-15:
        return float(np.linalg.norm(point - start))
    t = float(np.clip(((point - start) @ delta) / denom, 0.0, 1.0))
    return float(np.linalg.norm(point - (start + t * delta)))


@dataclass
class _Track:
    x: float
    y: float
    radius: float
    vx: float = 0.0
    vy: float = 0.0
    stamp: float = 0.0
    last_seen: float = 0.0

    def position_at(self, stamp: float) -> np.ndarray:
        dt = max(0.0, stamp - self.stamp)
        return np.array([self.x + self.vx * dt, self.y + self.vy * dt])


class RobotObstacleTracker:
    """Nearest-neighbour multi-robot tracker with asymmetric visibility TTLs."""

    association_gate_m = 0.65
    ttl_in_fov_s = 0.5
    ttl_out_of_fov_s = 2.0

    def __init__(self):
        self.tracks: list[_Track] = []
        self._stamp = 0.0

    @staticmethod
    def project_robot_detection(u, v, bw, bh, width, height, K, T_odom_cam,
                                depth_mm=None) -> tuple[float, float, float] | None:
        """Project one robot box to an odometry-frame ground footprint.

        Upright, non-clipped boxes prefer the bottom-centre ground ray and fuse
        it with median box depth when the estimates agree.  Fallen or clipped
        boxes require depth because their bottom edge is not a reliable foot
        contact.  ``depth_mm`` may be the full depth image, a box patch, or a
        scalar median depth, all in millimetres.
        """
        try:
            u, v, bw, bh = map(float, (u, v, bw, bh))
            width, height = int(width), int(height)
        except (TypeError, ValueError, OverflowError):
            return None
        k = _matrix(K, (3, 3))
        if k is None:
            try:
                k = _matrix(np.asarray(K, dtype=float).reshape(3, 3), (3, 3))
            except (TypeError, ValueError, OverflowError):
                return None
        transform = _matrix(T_odom_cam, (4, 4))
        if (k is None or transform is None or width <= 0 or height <= 0
                or bw <= 0.0 or bh <= 0.0 or k[0, 0] <= 0.0 or k[1, 1] <= 0.0
                or not np.isfinite([u, v, bw, bh]).all()):
            return None

        fallen = bw > 1.2 * bh
        clipped = v + bh / 2.0 >= height - 3
        ref_u = float(np.clip(u, 0.0, width - 1.0))
        ref_v = v if fallen else v + bh / 2.0
        ref_v = float(np.clip(ref_v, 0.0, height - 1.0))
        ray_cam = np.array([(ref_u - k[0, 2]) / k[0, 0],
                            (ref_v - k[1, 2]) / k[1, 1], 1.0])
        origin = transform[:3, 3]
        ray_odom = transform[:3, :3] @ ray_cam

        ground_xy = None
        if not fallen and not clipped and ray_odom[2] < -1e-6:
            distance = -origin[2] / ray_odom[2]
            if distance > 0.0:
                point = origin + distance * ray_odom
                if np.isfinite(point).all():
                    ground_xy = point[:2]

        depth_m = None
        if depth_mm is not None:
            try:
                values = np.asarray(depth_mm)
                if values.ndim >= 2 and values.shape[:2] == (height, width):
                    x0 = max(0, int(math.floor(u - bw / 2.0)))
                    x1 = min(width, int(math.ceil(u + bw / 2.0)))
                    y0 = max(0, int(math.floor(v - bh / 2.0)))
                    y1 = min(height, int(math.ceil(v + bh / 2.0)))
                    values = values[y0:y1, x0:x1]
                values = np.asarray(values, dtype=float).reshape(-1)
                valid = values[np.isfinite(values) & (values > 100.0) & (values < 10000.0)]
                if valid.size:
                    depth_m = float(np.median(valid)) * 1e-3
            except (TypeError, ValueError, OverflowError):
                depth_m = None

        depth_xy = None
        if depth_m is not None:
            # Project box-median depth along the box-centre ray (not the foot ray),
            # avoiding downward range-foreshortening on upright robots.
            center_v = float(np.clip(v, 0.0, height - 1.0))
            center_ray_cam = np.array([(ref_u - k[0, 2]) / k[0, 0],
                                       (center_v - k[1, 2]) / k[1, 1], 1.0])
            point = origin + transform[:3, :3] @ (center_ray_cam * depth_m)
            if np.isfinite(point).all():
                depth_xy = point[:2]

        if fallen or clipped:
            xy = depth_xy
        elif ground_xy is not None and depth_xy is not None:
            # Reject background depth rather than dragging a valid foot ray
            # away from the detected robot.  Close estimates are fused with a
            # modest depth preference because the ground ray is pitch-sensitive.
            disagreement = float(np.linalg.norm(ground_xy - depth_xy))
            xy = 0.4 * ground_xy + 0.6 * depth_xy if disagreement <= 0.75 else ground_xy
        else:
            xy = ground_xy if ground_xy is not None else depth_xy
        if xy is None or not np.isfinite(xy).all():
            return None
        return float(xy[0]), float(xy[1]), 0.42 if fallen else 0.25

    @staticmethod
    def _in_fov(track: _Track, T_cam_odom, K, width: int, height: int) -> bool:
        transform = _matrix(T_cam_odom, (4, 4))
        k = _matrix(K, (3, 3))
        if k is None:
            try:
                k = _matrix(np.asarray(K, dtype=float).reshape(3, 3), (3, 3))
            except (TypeError, ValueError, OverflowError):
                return False
        if transform is None or k is None or width <= 0 or height <= 0:
            return False
        point = transform @ np.array([track.x, track.y, 0.0, 1.0])
        if point[2] <= 1e-6:
            return False
        u = k[0, 0] * point[0] / point[2] + k[0, 2]
        v = k[1, 1] * point[1] / point[2] + k[1, 2]
        return 0.0 <= u < width and 0.0 <= v < height

    def update(self, stamp_s, observations_xyr, T_cam_odom, K, width, height):
        """Update tracks from odometry-frame ``(x, y, radius)`` observations."""
        try:
            stamp = float(stamp_s)
            observations = [tuple(map(float, item)) for item in observations_xyr]
        except (TypeError, ValueError, OverflowError):
            return
        if not math.isfinite(stamp) or stamp < self._stamp:
            return
        observations = [o for o in observations
                        if len(o) == 3 and np.isfinite(o).all() and o[2] > 0.0]

        predicted = [track.position_at(stamp) for track in self.tracks]
        pairs = []
        for ti, position in enumerate(predicted):
            for oi, observation in enumerate(observations):
                distance = float(np.linalg.norm(position - np.asarray(observation[:2])))
                if distance <= self.association_gate_m:
                    pairs.append((distance, ti, oi))
        used_tracks, used_observations = set(), set()
        for _, ti, oi in sorted(pairs):
            if ti in used_tracks or oi in used_observations:
                continue
            track, observation = self.tracks[ti], observations[oi]
            dt = stamp - track.stamp
            measurement = np.asarray(observation[:2])
            previous = np.array([track.x, track.y])
            prediction = predicted[ti]
            filtered = 0.65 * measurement + 0.35 * prediction
            if dt > 1e-6:
                measured_velocity = (measurement - previous) / dt
                track.vx = 0.35 * measured_velocity[0] + 0.65 * track.vx
                track.vy = 0.35 * measured_velocity[1] + 0.65 * track.vy
            track.x, track.y = map(float, filtered)
            track.radius = 0.7 * track.radius + 0.3 * observation[2]
            track.stamp = track.last_seen = stamp
            used_tracks.add(ti)
            used_observations.add(oi)

        for oi, observation in enumerate(observations):
            if oi not in used_observations:
                self.tracks.append(_Track(*observation, stamp=stamp, last_seen=stamp))

        kept = []
        for ti, track in enumerate(self.tracks):
            if ti not in used_tracks and track.last_seen < stamp:
                position = track.position_at(stamp)
                track.x, track.y = map(float, position)
                track.stamp = stamp
            ttl = (self.ttl_in_fov_s if self._in_fov(track, T_cam_odom, K, int(width), int(height))
                   else self.ttl_out_of_fov_s)
            if stamp - track.last_seen <= ttl:
                kept.append(track)
        self.tracks = kept
        self._stamp = stamp

    def rasterize(self, width_cells, height_cells, resolution, origin_xy,
                  safety_margin_m=0.10, predict_s=0.4) -> np.ndarray:
        """Rasterize each current-to-predicted footprint as a swept capsule."""
        width, height = int(width_cells), int(height_cells)
        resolution = float(resolution)
        origin = np.asarray(origin_xy, dtype=float)
        if (width <= 0 or height <= 0 or resolution <= 0.0 or origin.shape != (2,)
                or not np.isfinite(origin).all() or safety_margin_m < 0.0 or predict_s < 0.0):
            raise ValueError('Invalid grid or capsule geometry')
        grid = np.zeros((height, width), dtype=np.int8)
        xs = origin[0] + (np.arange(width) + 0.5) * resolution
        ys = origin[1] + (np.arange(height) + 0.5) * resolution
        xx, yy = np.meshgrid(xs, ys)
        points = np.stack((xx, yy), axis=-1)
        for track in self.tracks:
            start = np.array([track.x, track.y])
            end = start + predict_s * np.array([track.vx, track.vy])
            delta = end - start
            denom = float(delta @ delta)
            if denom <= 1e-15:
                distance = np.linalg.norm(points - start, axis=-1)
            else:
                projection = np.clip(((points - start) @ delta) / denom, 0.0, 1.0)
                nearest = start + projection[..., None] * delta
                distance = np.linalg.norm(points - nearest, axis=-1)
            grid[distance <= track.radius + float(safety_margin_m)] = 100
        return grid

    def corridor_status(self, robot_xy, goal_xy, corridor_half_width_m=0.35,
                        external_grid=None, resolution=None, origin_xy=None,
                        extra_grids=None) -> tuple[bool, float]:
        """Return corridor blockage and nearest obstacle-surface distance.

        ``external_grid`` or ``extra_grids`` may add aligned occupancy grids;
        occupied cells are values >= 50.  Grid geometry is required whenever
        external grids are supplied.
        """
        robot = np.asarray(robot_xy, dtype=float)
        goal = np.asarray(goal_xy, dtype=float)
        if robot.shape != (2,) or goal.shape != (2,) or not np.isfinite([*robot, *goal]).all():
            raise ValueError('Invalid corridor endpoints')
        blocked, nearest = False, math.inf
        for track in self.tracks:
            start = np.array([track.x, track.y])
            end = start + 0.4 * np.array([track.vx, track.vy])
            surface = _point_segment_distance(robot, start, end) - track.radius
            nearest = min(nearest, max(0.0, surface))
            if min(_point_segment_distance(start, robot, goal),
                   _point_segment_distance(end, robot, goal)) <= corridor_half_width_m + track.radius:
                blocked = True

        grids = []
        if external_grid is not None:
            grids.extend(external_grid if isinstance(external_grid, (list, tuple)) else [external_grid])
        if extra_grids is not None:
            grids.extend(extra_grids if isinstance(extra_grids, (list, tuple)) else [extra_grids])
        if grids:
            if resolution is None or origin_xy is None or float(resolution) <= 0.0:
                raise ValueError('External grid geometry is required')
            res, origin = float(resolution), np.asarray(origin_xy, dtype=float)
            if origin.shape != (2,) or not np.isfinite(origin).all():
                raise ValueError('Invalid external grid origin')
            for grid in grids:
                cells = np.asarray(grid)
                if cells.ndim != 2:
                    raise ValueError('External grids must be 2-D')
                rows, cols = np.nonzero(cells >= 50)
                if not rows.size:
                    continue
                pts = np.empty((rows.size, 2), dtype=float)
                pts[:, 0] = origin[0] + (cols + 0.5) * res
                pts[:, 1] = origin[1] + (rows + 0.5) * res
                cell_radius = res / math.sqrt(2.0)
                dists = np.linalg.norm(pts - robot[None, :], axis=1) - cell_radius
                nearest = min(nearest, max(0.0, float(np.min(dists))))
                if not blocked:
                    delta = goal - robot
                    denom = float(delta @ delta)
                    if denom <= 1e-15:
                        seg_d = np.linalg.norm(pts - robot[None, :], axis=1)
                    else:
                        t_proj = np.clip(((pts - robot[None, :]) @ delta) / denom, 0.0, 1.0)
                        proj = robot[None, :] + t_proj[:, None] * delta[None, :]
                        seg_d = np.linalg.norm(pts - proj, axis=1)
                    if bool(np.any(seg_d <= corridor_half_width_m + cell_radius)):
                        blocked = True
        return bool(blocked), float(nearest)


def merge_obstacle_grids(base_grid, extra_grids, resolution, origin_xy,
                         ball_xy=None, ball_clear_radius_m=0.22,
                         protected_grids=None) -> np.ndarray:
    """Fuse occupancy grids by maximum, clear the ball disk on geometric layers,
    then overlay semantic protected grids (e.g. tracked robots) so robots next to
    the ball are never erased by ball clearing."""
    base = np.asarray(base_grid)
    resolution = float(resolution)
    origin = np.asarray(origin_xy, dtype=float)
    if (base.ndim != 2 or not base.size or resolution <= 0.0 or origin.shape != (2,)
            or not np.isfinite(origin).all() or ball_clear_radius_m < 0.0):
        raise ValueError('Invalid base grid or geometry')
    if not np.isfinite(base).all() or np.any(base < -1) or np.any(base > 100):
        raise ValueError('Invalid occupancy values')
    merged = base.astype(np.int16, copy=True)
    for extra in extra_grids or []:
        cells = np.asarray(extra)
        if cells.shape != base.shape or not np.isfinite(cells).all():
            raise ValueError('Extra grids must match the base grid')
        if np.any(cells < -1) or np.any(cells > 100):
            raise ValueError('Invalid occupancy values')
        np.maximum(merged, cells.astype(np.int16), out=merged)
    if ball_xy is not None:
        ball = np.asarray(ball_xy, dtype=float)
        if ball.shape != (2,) or not np.isfinite(ball).all():
            raise ValueError('Invalid ball position')
        height, width = merged.shape
        xs = origin[0] + (np.arange(width) + 0.5) * resolution
        ys = origin[1] + (np.arange(height) + 0.5) * resolution
        merged[(ys[:, None] - ball[1]) ** 2 + (xs[None, :] - ball[0]) ** 2
               <= float(ball_clear_radius_m) ** 2] = 0
    for protected in protected_grids or []:
        cells = np.asarray(protected)
        if cells.shape != base.shape or not np.isfinite(cells).all():
            raise ValueError('Protected grids must match the base grid')
        if np.any(cells < -1) or np.any(cells > 100):
            raise ValueError('Invalid occupancy values')
        np.maximum(merged, cells.astype(np.int16), out=merged)
    return merged.astype(np.int8)


class AvoidFollower:
    """Small pure-pursuit follower for cell-centre A* paths."""

    @staticmethod
    def compute(robot_x, robot_y, robot_yaw, path_xy, max_speed=0.2,
                max_yaw_rate=0.5, lookahead_m=0.45) -> tuple[float, float]:
        try:
            pose = np.asarray([robot_x, robot_y, robot_yaw], dtype=float)
            path = np.asarray(path_xy, dtype=float)
            max_speed, max_yaw_rate, lookahead_m = map(
                float, (max_speed, max_yaw_rate, lookahead_m))
        except (TypeError, ValueError, OverflowError):
            return 0.0, 0.0
        if (not np.isfinite(pose).all() or path.ndim != 2 or path.shape[1:] != (2,)
                or not path.size or not np.isfinite(path).all() or max_speed < 0.0
                or max_yaw_rate < 0.0 or lookahead_m <= 0.0):
            return 0.0, 0.0
        distances = np.linalg.norm(path - pose[:2], axis=1)
        candidates = np.flatnonzero(distances >= lookahead_m)
        index = int(candidates[0]) if candidates.size else len(path) - 1
        target = path[index]
        dx, dy = target - pose[:2]
        distance = math.hypot(dx, dy)
        if distance <= 1e-9:
            return 0.0, 0.0
        error = _wrap(math.atan2(dy, dx) - pose[2])
        if abs(error) > 0.7:
            return 0.0, float(np.clip(1.5 * error, -max_yaw_rate, max_yaw_rate))
        yaw_rate = 2.0 * max_speed * math.sin(error) / max(distance, lookahead_m)
        return float(max_speed), float(np.clip(yaw_rate, -max_yaw_rate, max_yaw_rate))


class AvoidArbiter:
    """Fail-closed selector between direct chase and obstacle-avoidance commands."""

    @staticmethod
    def arbitrate(direct_cmd, avoid_cmd, direct_age_s, avoid_age_s,
                  corridor_blocked, nearest_dist_m, max_speed=0.2,
                  max_yaw_rate=0.5, timeout_s=0.30, stop_dist_m=0.35,
                  slow_dist_m=1.0) -> tuple[float, float, str]:
        try:
            direct_vx, direct_wz = map(float, direct_cmd)
            avoid_vx, avoid_wz = map(float, avoid_cmd)
            direct_age_s, avoid_age_s, nearest_dist_m = map(
                float, (direct_age_s, avoid_age_s, nearest_dist_m))
            max_speed, max_yaw_rate, timeout_s, stop_dist_m, slow_dist_m = map(
                float, (max_speed, max_yaw_rate, timeout_s, stop_dist_m, slow_dist_m))
        except (TypeError, ValueError, OverflowError):
            return 0.0, 0.0, 'timeout'
        values = (direct_vx, direct_wz, avoid_vx, avoid_wz, direct_age_s,
                  avoid_age_s, max_speed, max_yaw_rate, timeout_s,
                  stop_dist_m, slow_dist_m)
        if (not np.isfinite(values).all() or math.isnan(nearest_dist_m)
                or max_speed < 0.0 or max_yaw_rate < 0.0
                or timeout_s < 0.0 or stop_dist_m < 0.0 or slow_dist_m <= stop_dist_m
                or direct_age_s < 0.0 or direct_age_s > timeout_s
                or (corridor_blocked and (avoid_age_s < 0.0 or avoid_age_s > timeout_s))):
            return 0.0, 0.0, 'timeout'
        if abs(direct_vx) < 1e-6 and abs(direct_wz) < 1e-6:
            return 0.0, 0.0, 'direct_stop'

        selected_vx, selected_wz = ((avoid_vx, avoid_wz) if corridor_blocked
                                    else (direct_vx, direct_wz))
        # While corridor is clear, never exceed direct chase's requested speed.
        # While detouring around a blocked corridor (and direct is NOT stopped),
        # the detour heading may diverge >40 deg from the ball (causing direct_vx=0),
        # so allow forward detour progress up to max_speed (still gated by distance
        # stop/slowdown and never reversing blindly).
        if corridor_blocked:
            speed_cap = max_speed
            lo_vx = 0.0
        else:
            speed_cap = min(abs(direct_vx), max_speed)
            lo_vx = 0.0 if direct_vx >= 0.0 else -speed_cap
        vx = float(np.clip(selected_vx, lo_vx, speed_cap))
        wz = float(np.clip(selected_wz, -max_yaw_rate, max_yaw_rate))
        reason = 'avoid' if corridor_blocked else 'direct'
        if nearest_dist_m < stop_dist_m:
            vx, reason = 0.0, 'obstacle_stop'
        elif nearest_dist_m < slow_dist_m:
            scale = (nearest_dist_m - stop_dist_m) / (slow_dist_m - stop_dist_m)
            vx *= float(np.clip(scale, 0.0, 1.0))
            reason = 'obstacle_slow'
        if vx == 0.0:
            vx = 0.0
        if wz == 0.0:
            wz = 0.0
        return vx, wz, reason


def _path_length(path_xy: Sequence[tuple[float, float]]) -> float:
    if len(path_xy) < 2:
        return 0.0
    pts = np.asarray(path_xy, dtype=float)
    return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))


def _path_lateral_side(path_xy: Sequence[tuple[float, float]],
                       start_xy: tuple[float, float],
                       goal_xy: tuple[float, float],
                       min_excursion_m: float = 0.12) -> int:
    """Return +1 (left), -1 (right), or 0 (straight) relative to start -> goal."""
    if len(path_xy) < 3:
        return 0
    s = np.asarray(start_xy, dtype=float)
    g = np.asarray(goal_xy, dtype=float)
    d = g - s
    n = float(np.linalg.norm(d))
    if n <= 1e-6:
        return 0
    u = d / n
    left = np.array([-u[1], u[0]])
    pts = np.asarray(path_xy, dtype=float) - s[None, :]
    lat = pts @ left
    idx = int(np.argmax(np.abs(lat)))
    val = float(lat[idx])
    if abs(val) < min_excursion_m:
        return 0
    return 1 if val > 0.0 else -1


class DetourPlanner:
    """A* wrapper with lateral-side commitment (hysteresis) and approach-goal snapping.

    Prevents left/right switching oscillation when an obstacle sits near the
    centre of the robot-to-ball corridor under noisy passive depth.
    """

    def __init__(self, switch_margin_m: float = 0.45, switch_confirm_frames: int = 2,
                 barrier_offset_m: float = 0.10, end_clearance_m: float = 0.30) -> None:
        self.switch_margin_m = float(switch_margin_m)
        self.switch_confirm_frames = max(1, int(switch_confirm_frames))
        self.barrier_offset_m = float(barrier_offset_m)
        self.end_clearance_m = float(end_clearance_m)
        self.committed_side: int = 0
        self._switch_votes: int = 0
        self._axis_anchor: tuple[np.ndarray, np.ndarray] | None = None

    def reset(self) -> None:
        self.committed_side = 0
        self._switch_votes = 0
        self._axis_anchor = None

    @staticmethod
    def _goal_candidates(start_xy, goal_xy, approach_snap: bool) -> list[tuple[float, float]]:
        gx, gy = float(goal_xy[0]), float(goal_xy[1])
        cands = [(gx, gy)]
        if not approach_snap:
            return cands
        vec = np.array([float(start_xy[0]) - gx, float(start_xy[1]) - gy], dtype=float)
        vn = float(np.linalg.norm(vec))
        if vn > 1e-4:
            u = vec / vn
            perp = np.array([-u[1], u[0]])
            for d_off in (0.25, 0.35):
                cands.append((gx + d_off * u[0], gy + d_off * u[1]))
                cands.append((gx + d_off * u[0] + 0.15 * perp[0], gy + d_off * u[1] + 0.15 * perp[1]))
                cands.append((gx + d_off * u[0] - 0.15 * perp[0], gy + d_off * u[1] - 0.15 * perp[1]))
        return cands

    def _plan_any_goal(self, grid: np.ndarray, resolution: float, origin_xy: tuple[float, float],
                       start_xy: tuple[float, float], goals: list[tuple[float, float]],
                       radii: Sequence[float]) -> list[tuple[float, float]]:
        from .astar import plan as astar_plan
        # Bounded expansion budget: on a 120x120 local grid any reachable path expands
        # well under 4000 cells; capping prevents unreachable episodes from stalling.
        max_exp = min(6000, max(1500, grid.size // 2))
        for rad in radii:
            for g in goals:
                route = astar_plan(
                    grid, resolution, origin_xy, start_xy, g,
                    radius=rad, max_expansions=max_exp)
                if route:
                    return route
        return []

    def _apply_side_barrier(self, grid: np.ndarray, resolution: float, origin_xy: tuple[float, float],
                            start_xy: tuple[float, float], goal_xy: tuple[float, float],
                            side: int) -> np.ndarray:
        """Temporarily block cells on the opposite lateral half-plane along the corridor."""
        if side == 0:
            return grid
        s, g = (self._axis_anchor if self._axis_anchor is not None
                else (np.asarray(start_xy, dtype=float), np.asarray(goal_xy, dtype=float)))
        d = g - s
        n = float(np.linalg.norm(d))
        if n <= 2.0 * self.end_clearance_m:
            return grid
        u = d / n
        left = np.array([-u[1], u[0]])
        h, w = grid.shape
        xs = origin_xy[0] + (np.arange(w) + 0.5) * resolution
        ys = origin_xy[1] + (np.arange(h) + 0.5) * resolution
        xx, yy = np.meshgrid(xs, ys)
        rx = xx - s[0]
        ry = yy - s[1]
        along = rx * u[0] + ry * u[1]
        lat = rx * left[0] + ry * left[1]
        # Keep small disks around current robot and goal unblocked so A* endpoints stay valid.
        cur = np.asarray(start_xy, dtype=float)
        gl = np.asarray(goal_xy, dtype=float)
        near_start = (xx - cur[0]) ** 2 + (yy - cur[1]) ** 2 <= (self.end_clearance_m ** 2)
        near_goal = (xx - gl[0]) ** 2 + (yy - gl[1]) ** 2 <= (self.end_clearance_m ** 2)
        in_corridor = (along >= 0.0) & (along <= n) & (~near_start) & (~near_goal)
        # Block the opposite side (signed lateral excursion opposite to committed side).
        opp_side = (lat * float(side)) < (-self.barrier_offset_m)
        masked = grid.copy()
        masked[in_corridor & opp_side] = 100
        return masked

    def plan(self, grid: np.ndarray, resolution: float, origin_xy: tuple[float, float],
             start_xy: tuple[float, float], goal_xy: tuple[float, float],
             corridor_blocked: bool, robot_radius: float = 0.36,
             fallback_radius: float = 0.25, approach_snap: bool = True
             ) -> tuple[list[tuple[float, float]], int]:
        goals = self._goal_candidates(start_xy, goal_xy, approach_snap)
        radii_list = [robot_radius]
        if fallback_radius < robot_radius:
            radii_list.append(fallback_radius)
        if min(radii_list) > 0.20:
            radii_list.append(0.20)
        radii = tuple(radii_list)

        if not corridor_blocked:
            self.reset()
            return self._plan_any_goal(grid, resolution, origin_xy, start_xy, goals, radii), 0

        route_free = self._plan_any_goal(grid, resolution, origin_xy, start_xy, goals, radii)
        if self.committed_side == 0:
            side = _path_lateral_side(route_free, start_xy, goal_xy)
            if side != 0:
                self.committed_side = side
                self._axis_anchor = (np.asarray(start_xy, dtype=float), np.asarray(goal_xy, dtype=float))
                self._switch_votes = 0
            return route_free, self.committed_side

        locked_grid = self._apply_side_barrier(grid, resolution, origin_xy, start_xy, goal_xy, self.committed_side)
        route_locked = self._plan_any_goal(locked_grid, resolution, origin_xy, start_xy, goals, radii)

        if not route_locked:
            # Committed side is completely closed -> switch immediately.
            new_side = _path_lateral_side(route_free, start_xy, goal_xy)
            self.committed_side = new_side
            self._axis_anchor = ((np.asarray(start_xy, dtype=float), np.asarray(goal_xy, dtype=float))
                                 if new_side != 0 else None)
            self._switch_votes = 0
            return route_free, self.committed_side

        if route_free:
            free_side = _path_lateral_side(route_free, start_xy, goal_xy)
            if free_side != 0 and free_side != self.committed_side:
                if _path_length(route_free) + self.switch_margin_m < _path_length(route_locked):
                    self._switch_votes += 1
                    if self._switch_votes >= self.switch_confirm_frames:
                        self.committed_side = free_side
                        self._axis_anchor = (np.asarray(start_xy, dtype=float), np.asarray(goal_xy, dtype=float))
                        self._switch_votes = 0
                        return route_free, self.committed_side
                else:
                    self._switch_votes = 0
            else:
                self._switch_votes = 0
        return route_locked, self.committed_side


class BallDepthMasker:
    """Odom-frame 3D ball tracker + TF re-projection depth masker.

    Eliminates ball false-positives caused by head-pan latency and short YOLO
    dropouts by projecting the tracked 3D ball into each depth frame using the
    exact camera transform at that depth timestamp and holding across brief misses.
    """

    def __init__(self, ball_radius_m: float = 0.10, pad_m: float = 0.11,
                 hold_s: float = 0.45, max_predict_s: float = 0.35,
                 min_radius_px: int = 20, direct_margin_px: int = 18) -> None:
        self.ball_radius_m = float(ball_radius_m)
        self.pad_m = float(pad_m)
        self.hold_s = float(hold_s)
        self.max_predict_s = float(max_predict_s)
        self.min_radius_px = int(min_radius_px)
        self.direct_margin_px = int(direct_margin_px)
        self._pos_odom: np.ndarray | None = None
        self._vel_odom: np.ndarray = np.zeros(3, dtype=float)
        self._last_seen_s: float = -math.inf

    @property
    def has_track(self) -> bool:
        return self._pos_odom is not None

    def _update_point(self, stamp_s: float, point_odom_xyz) -> np.ndarray | None:
        try:
            stamp = float(stamp_s)
            point = np.asarray(point_odom_xyz, dtype=float).reshape(3).copy()
        except (TypeError, ValueError, OverflowError):
            return None
        if not math.isfinite(stamp) or not np.isfinite(point).all():
            return None
        if self._pos_odom is not None and 0.005 < (stamp - self._last_seen_s) <= 0.6:
            dt = stamp - self._last_seen_s
            raw_v = (point - self._pos_odom) / dt
            speed = float(np.linalg.norm(raw_v[:2]))
            if speed > 3.0:
                raw_v[:2] *= 3.0 / speed
            raw_v[2] = 0.0
            self._vel_odom = 0.6 * self._vel_odom + 0.4 * raw_v
            self._pos_odom = 0.35 * self._pos_odom + 0.65 * point
        else:
            self._pos_odom = point
            self._vel_odom = np.zeros(3, dtype=float)
        self._last_seen_s = stamp
        return self._pos_odom.copy()

    def observe_point(self, stamp_s: float, point_odom_xyz) -> np.ndarray | None:
        """Update the ball track directly from an odom-frame 3-D point."""
        try:
            point = np.asarray(point_odom_xyz, dtype=float).reshape(3).copy()
        except (TypeError, ValueError, OverflowError):
            return None
        if not np.isfinite(point).all():
            return None
        point[2] = (self.ball_radius_m if point[2] <= 0.0
                    else float(np.clip(point[2], 0.04, 0.35)))
        return self._update_point(stamp_s, point)

    def observe(self, stamp_s: float, ball_boxes_uvwh: Sequence[tuple[float, float, float, float]],
                width: int, height: int, K, T_odom_cam, depth_mm=None,
                depth_cal=None) -> np.ndarray | None:
        """Update 3D odom ball state from image-pixel [u_center, v_center, bw, bh] boxes."""
        if not ball_boxes_uvwh:
            return None
        k = _matrix(np.asarray(K, dtype=float).reshape(3, 3), (3, 3))
        T = _matrix(T_odom_cam, (4, 4))
        if k is None or T is None or width <= 0 or height <= 0:
            return None
        fx, fy, cx, cy = float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2])
        R_oc, p_oc = T[:3, :3], T[:3, 3]

        best_p = None
        best_dist = math.inf
        for u, v, bw, bh in ball_boxes_uvwh:
            if not np.isfinite([u, v, bw, bh]).all() or bw <= 0.0 or bh <= 0.0:
                continue
            ray_c = np.array([(u - cx) / fx, (v - cy) / fy, 1.0], dtype=float)
            ray_norm = float(np.linalg.norm(ray_c))

            p_depth = None
            if depth_mm is not None:
                arr = np.asarray(depth_mm)
                z_m = None
                if depth_cal is not None and not depth_cal.is_aligned and arr.ndim == 2:
                    from .depth_projection import sample_depth_in_color_roi
                    z_m = sample_depth_in_color_roi(
                        arr.astype(np.float64) * 1e-3,
                        u - 0.25 * bw, v - 0.25 * bh,
                        u + 0.25 * bw, v + 0.25 * bh,
                        depth_cal, z_min=0.25, z_max=6.0, min_samples=3,
                    )
                elif arr.ndim == 2 and arr.shape == (height, width):
                    x0 = max(0, int(math.floor(u - 0.25 * bw)))
                    x1 = min(width, int(math.ceil(u + 0.25 * bw)) + 1)
                    y0 = max(0, int(math.floor(v - 0.25 * bh)))
                    y1 = min(height, int(math.ceil(v + 0.25 * bh)) + 1)
                    patch = arr[y0:y1, x0:x1]
                    valid = patch[(patch >= 250) & (patch <= 6000)]
                    if valid.size >= 3:
                        z_m = float(np.median(valid)) * 1e-3
                if z_m is not None:
                    # Push front surface back by one ball radius along viewing ray.
                    p_c = ray_c * z_m
                    p_c = p_c * (1.0 + self.ball_radius_m / max(1e-6, float(np.linalg.norm(p_c))))
                    p_depth = p_oc + R_oc @ p_c

            p_ground = None
            ray_o = R_oc @ ray_c
            if ray_o[2] < -1e-4 and p_oc[2] > self.ball_radius_m + 0.05:
                s_hit = (p_oc[2] - self.ball_radius_m) / (-ray_o[2])
                if 0.2 <= s_hit * ray_norm <= 6.0:
                    p_ground = p_oc + s_hit * ray_o

            if p_depth is not None and p_ground is not None:
                if float(np.linalg.norm(p_depth[:2] - p_ground[:2])) <= 0.45:
                    cand = 0.6 * p_depth + 0.4 * p_ground
                else:
                    cand = p_ground
            elif p_ground is not None:
                cand = p_ground
            elif p_depth is not None:
                cand = p_depth
            else:
                continue

            cand[2] = self.ball_radius_m
            dist = float(np.linalg.norm(cand[:2] - p_oc[:2]))
            if dist < best_dist:
                best_dist = dist
                best_p = cand

        if best_p is None:
            return None

        return self._update_point(stamp_s, best_p)

    def mask_depth(self, stamp_s: float, depth_mm: np.ndarray, K, T_cam_odom=None,
                   direct_boxes_uvwh: Sequence[tuple[float, float, float, float]] | None = None,
                   depth_cal=None,
                   ) -> np.ndarray:
        """Zero out pixels covering the tracked 3D ball (and any direct 2D detections)."""
        h, w = depth_mm.shape[:2]
        out = depth_mm
        copied = False

        if direct_boxes_uvwh:
            if depth_cal is not None and not depth_cal.is_aligned:
                from .depth_projection import mask_color_boxes_in_native_depth
                out = mask_color_boxes_in_native_depth(
                    depth_mm, direct_boxes_uvwh, depth_cal,
                    margin_depth_px=self.direct_margin_px,
                    z_min=0.20, z_max=6.0, depth_scale=1e-3,
                )
                copied = True
            else:
                out = depth_mm.copy()
                copied = True
                for u, v, bw, bh in direct_boxes_uvwh:
                    x0 = max(0, int(math.floor(u - 0.5 * bw)) - self.direct_margin_px)
                    x1 = min(w, int(math.ceil(u + 0.5 * bw)) + self.direct_margin_px)
                    y0 = max(0, int(math.floor(v - 0.5 * bh)) - self.direct_margin_px)
                    y1 = min(h, int(math.ceil(v + 0.5 * bh)) + self.direct_margin_px)
                    out[y0:y1, x0:x1] = 0

        if self._pos_odom is not None and T_cam_odom is not None:
            dt = float(stamp_s) - self._last_seen_s
            if -0.20 <= dt <= self.hold_s:
                k = _matrix(np.asarray(K, dtype=float).reshape(3, 3), (3, 3))
                T = _matrix(T_cam_odom, (4, 4))
                if k is not None and T is not None:
                    dt_pred = max(0.0, min(dt, self.max_predict_s))
                    p_odom = self._pos_odom + self._vel_odom * dt_pred
                    p_cam = T[:3, :3] @ p_odom + T[:3, 3]
                    z = float(p_cam[2])
                    if 0.20 < z < 6.0:
                        fx, fy, cx, cy = float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2])
                        u = fx * float(p_cam[0]) / z + cx
                        v = fy * float(p_cam[1]) / z + cy
                        speed = float(np.linalg.norm(self._vel_odom[:2]))
                        world_r = self.ball_radius_m + self.pad_m + speed * max(0.0, dt)
                        r_px = max(self.min_radius_px, int(math.ceil(max(fx, fy) * world_r / z)))
                        x0 = max(0, int(math.floor(u)) - r_px)
                        x1 = min(w, int(math.ceil(u)) + r_px + 1)
                        y0 = max(0, int(math.floor(v)) - r_px)
                        y1 = min(h, int(math.ceil(v)) + r_px + 1)
                        if x0 < x1 and y0 < y1:
                            if not copied:
                                out = depth_mm.copy()
                                copied = True
                            out[y0:y1, x0:x1] = 0
        return out


class TemporalVoxelGrid:
    """Small odom-frame temporal voxel grid matching the Route-B STVL policy."""

    def __init__(self, resolution: float = 0.05, width_m: float = 6.0,
                 height_m: float = 6.0, voxel_size: float = 0.06,
                 voxel_decay_s: float = 2.5, min_obstacle_height_m: float = 0.08,
                 max_obstacle_height_m: float = 0.95, mark_threshold: int = 2,
                 min_range_m: float = 0.50, max_range_m: float = 3.0,
                 self_body_radius_m: float = 0.52, stride: int = 4) -> None:
        values = (resolution, width_m, height_m, voxel_size, voxel_decay_s,
                  min_obstacle_height_m, max_obstacle_height_m, min_range_m,
                  max_range_m, self_body_radius_m)
        if (not np.isfinite(values).all() or min(values[:5]) <= 0.0
                or min_obstacle_height_m < 0.0
                or max_obstacle_height_m <= min_obstacle_height_m
                or min_range_m < 0.0 or max_range_m <= min_range_m
                or self_body_radius_m < 0.0 or int(mark_threshold) < 1 or int(stride) < 1):
            raise ValueError('invalid temporal voxel-grid parameters')
        self.resolution = float(resolution)
        self.width_m, self.height_m = float(width_m), float(height_m)
        self.voxel_size, self.voxel_decay_s = float(voxel_size), float(voxel_decay_s)
        self.min_obstacle_height_m = float(min_obstacle_height_m)
        self.max_obstacle_height_m = float(max_obstacle_height_m)
        self.mark_threshold = int(mark_threshold)
        self.min_range_m, self.max_range_m = float(min_range_m), float(max_range_m)
        self.self_body_radius_m, self.stride = float(self_body_radius_m), int(stride)
        self._columns: dict[tuple[int, int], float] = {}

    def _prune(self, stamp_s: float) -> None:
        cutoff = float(stamp_s) - self.voxel_decay_s
        self._columns = {column: seen for column, seen in self._columns.items()
                         if seen >= cutoff}

    def extract_points_cam(self, depth_mm: np.ndarray, K, T_odom_cam=None,
                           robot_xy=None) -> np.ndarray:
        """Back-project sampled millimetre depth while retaining clearing rays."""
        try:
            depth = np.asarray(depth_mm)
            k = _matrix(np.asarray(K, dtype=float).reshape(3, 3), (3, 3))
        except (TypeError, ValueError, OverflowError):
            return np.empty((0, 3), dtype=np.float32)
        if depth.ndim != 2 or k is None or k[0, 0] <= 0.0 or k[1, 1] <= 0.0:
            return np.empty((0, 3), dtype=np.float32)
        sampled = depth[::self.stride, ::self.stride].astype(np.float32, copy=False) * 1e-3
        rows = np.arange(0, depth.shape[0], self.stride, dtype=np.float32)
        cols = np.arange(0, depth.shape[1], self.stride, dtype=np.float32)
        uu, vv = np.meshgrid(cols, rows)
        valid = (np.isfinite(sampled) & (sampled >= self.min_range_m)
                 & (sampled <= self.max_range_m))
        z = sampled[valid]
        if not z.size:
            return np.empty((0, 3), dtype=np.float32)
        points = np.column_stack(((uu[valid] - k[0, 2]) * z / k[0, 0],
                                  (vv[valid] - k[1, 2]) * z / k[1, 1], z)).astype(np.float32)
        transform = _matrix(T_odom_cam, (4, 4)) if T_odom_cam is not None else None
        try:
            robot = np.asarray(robot_xy, dtype=float).reshape(2) if robot_xy is not None else None
        except (TypeError, ValueError, OverflowError):
            robot = None
        if transform is not None and robot is not None and np.isfinite(robot).all():
            odom = points @ transform[:3, :3].T + transform[:3, 3]
            keep = np.hypot(odom[:, 0] - robot[0], odom[:, 1] - robot[1]) >= self.self_body_radius_m
            points = points[keep]
        return points

    def update(self, stamp_s: float, depth_mm: np.ndarray, K, T_odom_cam,
               robot_xy=None) -> None:
        try:
            stamp = float(stamp_s)
        except (TypeError, ValueError, OverflowError):
            return
        transform = _matrix(T_odom_cam, (4, 4))
        if not math.isfinite(stamp) or transform is None:
            return
        points_cam = self.extract_points_cam(depth_mm, K, transform, robot_xy)
        if points_cam.size:
            points = points_cam @ transform[:3, :3].T + transform[:3, 3]
            points = points[(points[:, 2] >= self.min_obstacle_height_m)
                            & (points[:, 2] <= self.max_obstacle_height_m)]
            if points.size:
                voxels = np.floor(points / self.voxel_size).astype(np.int64)
                unique, counts = np.unique(voxels, axis=0, return_counts=True)
                for voxel in unique[counts >= self.mark_threshold]:
                    self._columns[(int(voxel[0]), int(voxel[1]))] = stamp
        self._prune(stamp)

    def to_grid(self, stamp_s: float, center_xy: tuple[float, float]
                ) -> tuple[np.ndarray, tuple[float, float]]:
        stamp = float(stamp_s)
        center = np.asarray(center_xy, dtype=float).reshape(2)
        if not math.isfinite(stamp) or not np.isfinite(center).all():
            raise ValueError('invalid grid stamp or centre')
        self._prune(stamp)
        width = max(1, int(round(self.width_m / self.resolution)))
        height = max(1, int(round(self.height_m / self.resolution)))
        snapped = np.round(center / self.resolution) * self.resolution
        origin = (float(snapped[0] - width * self.resolution / 2.0),
                  float(snapped[1] - height * self.resolution / 2.0))
        grid = np.zeros((height, width), dtype=np.int8)
        if self._columns:
            columns = np.asarray(list(self._columns), dtype=float)
            xy = (columns + 0.5) * self.voxel_size
            cols = np.floor((xy[:, 0] - origin[0]) / self.resolution).astype(int)
            rows = np.floor((xy[:, 1] - origin[1]) / self.resolution).astype(int)
            valid = (cols >= 0) & (cols < width) & (rows >= 0) & (rows < height)
            grid[rows[valid], cols[valid]] = 100
        return grid, origin
