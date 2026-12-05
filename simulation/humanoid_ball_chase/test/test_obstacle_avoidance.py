import math

import numpy as np
import pytest

from humanoid_ball_chase.obstacle_avoidance import (
    AvoidArbiter,
    AvoidFollower,
    BallDepthMasker,
    DetourPlanner,
    RobotObstacleTracker,
    merge_obstacle_grids,
)


K = np.array([[100.0, 0.0, 50.0], [0.0, 100.0, 50.0], [0.0, 0.0, 1.0]])
R_ODOM_CAMERA = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
T_ODOM_CAMERA = np.eye(4)
T_ODOM_CAMERA[:3, :3] = R_ODOM_CAMERA
T_ODOM_CAMERA[:3, 3] = (0.0, 0.0, 1.0)
T_CAMERA_ODOM = np.linalg.inv(T_ODOM_CAMERA)


def test_robot_projection_upright_fuses_ground_and_box_depth():
    depth = np.zeros((120, 100), dtype=np.uint16)
    depth[25:75, 40:60] = 4000
    projected = RobotObstacleTracker.project_robot_detection(
        50, 50, 20, 50, 100, 120, K, T_ODOM_CAMERA, depth)
    assert projected == pytest.approx((4.0, 0.0, 0.25), abs=0.03)


def test_robot_projection_fallen_or_clipped_requires_depth_and_uses_wide_radius():
    depth = np.full((120, 100), 2000, dtype=np.uint16)
    fallen = RobotObstacleTracker.project_robot_detection(
        50, 50, 60, 30, 100, 120, K, T_ODOM_CAMERA, depth)
    assert fallen == pytest.approx((2.0, 0.0, 0.42), abs=0.03)
    assert RobotObstacleTracker.project_robot_detection(
        50, 110, 20, 20, 100, 120, K, T_ODOM_CAMERA, None) is None


def test_tracker_drops_in_fov_at_half_second_but_keeps_out_of_fov_for_two_seconds():
    visible = RobotObstacleTracker()
    visible.update(0.0, [(2.0, 0.0, 0.25)], T_CAMERA_ODOM, K, 100, 120)
    visible.update(0.51, [], T_CAMERA_ODOM, K, 100, 120)
    assert not visible.tracks

    hidden = RobotObstacleTracker()
    hidden.update(0.0, [(-2.0, 0.0, 0.25)], T_CAMERA_ODOM, K, 100, 120)
    hidden.update(0.60, [], T_CAMERA_ODOM, K, 100, 120)
    assert len(hidden.tracks) == 1
    hidden.update(2.01, [], T_CAMERA_ODOM, K, 100, 120)
    assert not hidden.tracks


def test_tracker_rasterizes_swept_capsule_and_corridor():
    tracker = RobotObstacleTracker()
    tracker.update(0.0, [(1.0, 1.0, 0.20)], T_CAMERA_ODOM, K, 100, 120)
    tracker.update(1.0, [(1.5, 1.0, 0.20)], T_CAMERA_ODOM, K, 100, 120)
    grid = tracker.rasterize(40, 30, 0.1, (0.0, 0.0), safety_margin_m=0.1, predict_s=1.0)
    assert grid.dtype == np.int8
    assert grid[10, 13] == 100
    assert grid[10, 16] == 100
    blocked, nearest = tracker.corridor_status((0.0, 1.0), (3.0, 1.0))
    assert blocked
    assert 1.0 < nearest < 1.3


def test_corridor_includes_external_grid():
    tracker = RobotObstacleTracker()
    external = np.zeros((20, 20), dtype=np.int8)
    external[10, 10] = 100
    blocked, nearest = tracker.corridor_status(
        (0.0, 1.05), (2.0, 1.05), external_grid=external,
        resolution=0.1, origin_xy=(0.0, 0.0))
    assert blocked
    assert 0.9 < nearest < 1.1


def test_merge_grids_clears_ball_but_not_opponent_035_m_away():
    resolution = 0.05
    base = np.zeros((60, 60), dtype=np.int8)
    track = np.zeros_like(base)
    local = np.zeros_like(base)
    local[5, 5] = 80
    ball = (1.025, 1.025)       # centre of cell [20, 20]
    track[20, 20] = 100        # false-positive occupancy on the ball
    track[20, 27] = 100        # opponent centre exactly 0.35 m from the ball
    merged = merge_obstacle_grids(base, [track, local], resolution, (0.0, 0.0), ball)
    assert merged[5, 5] == 80
    assert merged[20, 20] == 0
    assert merged[20, 27] == 100


def test_follower_tracks_path_and_turns_in_place_for_large_heading_error():
    follower = AvoidFollower()
    vx, wz = follower.compute(0.0, 0.0, 0.0, [(0.2, 0.0), (1.0, 0.2)])
    assert vx == pytest.approx(0.2)
    assert 0.0 < wz <= 0.5
    vx, wz = follower.compute(0.0, 0.0, math.pi, [(1.0, 0.0)])
    assert vx == 0.0
    assert abs(wz) == pytest.approx(0.5)


def test_arbiter_timeouts_are_fail_closed():
    arbiter = AvoidArbiter()
    assert arbiter.arbitrate((0.1, 0.0), (0.1, 0.2), 0.31, 0.0, False, 2.0) == (
        0.0, 0.0, 'timeout')
    assert arbiter.arbitrate((0.1, 0.0), (0.1, 0.2), 0.0, 0.31, True, 2.0) == (
        0.0, 0.0, 'timeout')
    # Avoid age is irrelevant while the direct corridor is clear.
    assert arbiter.arbitrate((0.1, 0.1), (0.2, 0.2), 0.0, 99.0, False, 2.0) == (
        0.1, 0.1, 'direct')


def test_arbiter_direct_stop_always_wins_and_never_accelerates():
    arbiter = AvoidArbiter()
    assert arbiter.arbitrate((0.0, 0.0), (0.2, 0.5), 0.0, 0.0, True, 2.0) == (
        0.0, 0.0, 'direct_stop')
    # When corridor is clear, never exceed direct_vx.
    vx, wz, reason = arbiter.arbitrate(
        (0.08, 0.1), (0.2, 5.0), 0.0, 0.0, False, 2.0)
    assert reason == 'direct'
    assert vx == pytest.approx(0.08)
    # When corridor is blocked and direct is actively chasing (nonzero), allow
    # forward detour up to max_speed even if direct_vx dropped to 0 during a >40 deg detour turn.
    vx, wz, reason = arbiter.arbitrate(
        (0.0, 0.2), (0.18, 0.4), 0.0, 0.0, True, 2.0)
    assert reason == 'avoid'
    assert vx == pytest.approx(0.18)
    assert wz == pytest.approx(0.4)
    # Never exceed max_speed / max_yaw_rate.
    vx, wz, _ = arbiter.arbitrate(
        (0.08, 0.1), (0.9, 5.0), 0.0, 0.0, True, 2.0)
    assert vx == pytest.approx(0.2)
    assert wz == pytest.approx(0.5)


def test_arbiter_hard_stop_linear_slowdown_and_clear_passthrough():
    arbiter = AvoidArbiter()
    vx, wz, reason = arbiter.arbitrate(
        (0.2, 0.1), (0.2, -0.4), 0.0, 0.0, True, 0.34)
    assert (vx, wz, reason) == (0.0, -0.4, 'obstacle_stop')
    vx, _, reason = arbiter.arbitrate(
        (0.2, 0.1), (0.2, -0.4), 0.0, 0.0, True, 0.675)
    assert reason == 'obstacle_slow'
    assert vx == pytest.approx(0.1)
    assert arbiter.arbitrate((0.15, -0.2), (0.0, 0.0), 0.0, 9.0, False, 1.0) == (
        0.15, -0.2, 'direct')


def test_arbiter_nan_distance_is_fail_closed_and_no_blind_reverse():
    arbiter = AvoidArbiter()
    assert arbiter.arbitrate((0.2, 0.0), (0.2, 0.1), 0.0, 0.0, True, float('nan')) == (
        0.0, 0.0, 'timeout')
    # +inf (no obstacle) remains valid
    assert arbiter.arbitrate((0.15, 0.0), (0.0, 0.0), 0.0, 9.0, False, float('inf')) == (
        0.15, 0.0, 'direct')
    # Never command blind reverse when direct chase moves forward
    vx, wz, reason = arbiter.arbitrate((0.2, 0.0), (-0.15, 0.3), 0.0, 0.0, True, 2.0)
    assert reason == 'avoid'
    assert vx == 0.0
    assert wz == pytest.approx(0.3)


def test_merge_grids_protected_robot_not_erased_by_ball_clear():
    base = np.zeros((40, 40), dtype=np.int8)
    depth_layer = np.zeros((40, 40), dtype=np.int8)
    robot_layer = np.zeros((40, 40), dtype=np.int8)
    # Depth marks ball at (1.0, 1.0); robot tracker marks fallen robot overlapping at (1.15, 1.0)
    depth_layer[20, 20] = 100
    robot_layer[20, 23] = 100
    merged = merge_obstacle_grids(
        base, [depth_layer], 0.05, (0.0, 0.0),
        ball_xy=(1.025, 1.025), ball_clear_radius_m=0.22, protected_grids=[robot_layer])
    assert merged[20, 20] == 0
    assert merged[20, 23] == 100


def test_detour_planner_commits_side_and_resists_small_cost_flips():
    planner = DetourPlanner(switch_margin_m=0.45, switch_confirm_frames=2)
    res = 0.05
    origin = (-1.0, -2.0)
    # 80x80 grid covering x in [-1, 3], y in [-2, 2]
    grid = np.zeros((80, 80), dtype=np.int8)
    # Central obstacle at x=1.2, y=0.0 (radius ~0.25 m)
    xs = origin[0] + (np.arange(80) + 0.5) * res
    ys = origin[1] + (np.arange(80) + 0.5) * res
    xx, yy = np.meshgrid(xs, ys)
    grid[(xx - 1.2) ** 2 + (yy - 0.02) ** 2 <= 0.25 ** 2] = 100

    route1, side1 = planner.plan(grid, res, origin, (0.0, 0.0), (2.4, 0.0), True, robot_radius=0.30)
    assert route1 and side1 in (-1, 1)

    # Slightly perturb obstacle to bias the opposite side by ~0.1 m (< switch_margin_m):
    # planner must hold its committed side instead of oscillating!
    grid2 = np.zeros((80, 80), dtype=np.int8)
    shift = -0.08 * side1
    grid2[(xx - 1.2) ** 2 + (yy - shift) ** 2 <= 0.25 ** 2] = 100
    route2, side2 = planner.plan(grid2, res, origin, (0.15, 0.05 * side1), (2.4, 0.0), True, robot_radius=0.30)
    assert route2 and side2 == side1

    # Completely block the committed side -> planner must switch immediately.
    grid3 = grid2.copy()
    grid3[(xx >= 0.8) & (xx <= 1.6) & ((yy * side1) >= -0.05)] = 100
    route3, side3 = planner.plan(grid3, res, origin, (0.15, 0.0), (2.4, 0.0), True, robot_radius=0.30)
    assert route3 and side3 == -side1

    # Clearing corridor resets commitment.
    _, side_clear = planner.plan(np.zeros((80, 80), dtype=np.int8), res, origin, (1.8, 0.0), (2.4, 0.0), False)
    assert side_clear == 0


def test_ball_depth_masker_tracks_across_head_pan_and_dropouts():
    masker = BallDepthMasker(ball_radius_m=0.10, pad_m=0.10, hold_s=0.45, min_radius_px=16)
    K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
    # Camera at odom (0, 0, 1.0), optical z along odom +x, optical x along odom -y, optical y along odom -z
    R_oc0 = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    T_oc0 = np.eye(4)
    T_oc0[:3, :3] = R_oc0
    T_oc0[:3, 3] = [0.0, 0.0, 1.0]

    # Ball at odom (2.0, 0.0, 0.10) -> cam0 (0.0, 0.90, 2.0) -> pixel (320, 465)
    u_ball = 320.0
    v_ball = 240.0 + 500.0 * (0.90 / 2.0)
    depth0 = np.full((480, 640), 2000, dtype=np.uint16)
    pos = masker.observe(1.0, [(u_ball, v_ball, 50.0, 50.0)], 640, 480, K, T_oc0, depth_mm=depth0)
    assert pos is not None
    assert np.allclose(pos[:2], [2.0, 0.0], atol=0.15)

    # Head pans +15 deg yaw to the left 0.25 s later with NO new YOLO detection (dropout!)
    yaw = math.radians(15.0)
    Rz = np.array([[math.cos(yaw), -math.sin(yaw), 0.0],
                   [math.sin(yaw), math.cos(yaw), 0.0],
                   [0.0, 0.0, 1.0]])
    T_oc1 = np.eye(4)
    T_oc1[:3, :3] = Rz @ R_oc0
    T_oc1[:3, 3] = [0.0, 0.0, 1.0]
    T_co1 = np.linalg.inv(T_oc1)

    p_cam1 = T_co1[:3, :3] @ np.array([2.0, 0.0, 0.10]) + T_co1[:3, 3]
    u1 = int(round(500.0 * p_cam1[0] / p_cam1[2] + 320.0))
    v1 = int(round(500.0 * p_cam1[1] / p_cam1[2] + 240.0))
    depth1 = np.full((480, 640), 2000, dtype=np.uint16)
    masked = masker.mask_depth(1.25, depth1, K, T_cam_odom=T_co1, direct_boxes_uvwh=None)
    # Ball pixels at shifted pan position must be masked to 0 despite YOLO dropout!
    assert masked[min(479, v1), u1] == 0
    # After hold_s expires (1.60 s), masking stops.
    unmasked = masker.mask_depth(1.60, depth1, K, T_cam_odom=T_co1, direct_boxes_uvwh=None)
    assert unmasked[min(479, v1), u1] == 2000


def test_ball_depth_masker_observe_point_and_reject_nonfinite():
    masker = BallDepthMasker(ball_radius_m=0.10, hold_s=0.6)
    assert masker.observe_point(1.0, [math.nan, 0.0, 0.1]) is None
    p0 = masker.observe_point(1.0, [1.5, 0.2, 0.10])
    assert p0 is not None
    assert np.allclose(p0, [1.5, 0.2, 0.10], atol=1e-6)
    p1 = masker.observe_point(1.2, [1.7, 0.2, 0.10])
    assert p1 is not None
    assert p1[0] > p0[0]


def test_temporal_voxel_grid_filters_self_body_floor_flying_pixels_and_decays():
    from humanoid_ball_chase.obstacle_avoidance import TemporalVoxelGrid

    grid = TemporalVoxelGrid(
        resolution=0.10, width_m=4.0, height_m=4.0, voxel_size=0.06,
        voxel_decay_s=1.0, min_obstacle_height_m=0.08, max_obstacle_height_m=0.95,
        mark_threshold=2, min_range_m=0.45, max_range_m=3.0,
        self_body_radius_m=0.42, stride=1)
    K = np.array([[100.0, 0.0, 50.0],
                  [0.0, 100.0, 50.0],
                  [0.0, 0.0, 1.0]])
    # Camera at odom (0, 0, 0.5) looking along +X (cam z -> odom +x, cam x -> odom -y, cam y -> odom -z)
    T_oc = np.eye(4)
    T_oc[:3, :3] = np.array([[0.0, 0.0, 1.0],
                             [-1.0, 0.0, 0.0],
                             [0.0, -1.0, 0.0]])
    T_oc[:3, 3] = [0.0, 0.0, 0.50]

    depth = np.zeros((100, 100), dtype=np.uint16)
    # 1. Floor points at x=1.5 m, z=0.0 m -> cam y=+0.50 -> v=50 + 100*(0.5/1.5) = 83
    depth[82:85, 48:53] = 1500
    # 2. Self-body points at x=0.30 m (inside self_body_radius_m=0.42 and min_range_m=0.45)
    depth[48:52, 48:52] = 350
    # 3. Single isolated flying pixel at x=1.5 m, z=0.50 m (below mark_threshold=2)
    depth[50, 20] = 1500
    # 4. Real obstacle cluster (3x3 pixels) at x=1.5 m, y=0.0 m, z=0.50 m
    depth[49:52, 49:52] = 1500

    # extract_points_cam keeps floor rays (needed for STVL clearing) while filtering self-body
    pts_cam = grid.extract_points_cam(depth, K, T_oc, robot_xy=(0.0, 0.0))
    pts_odom = pts_cam @ T_oc[:3, :3].T + T_oc[:3, 3]
    assert np.any(pts_odom[:, 2] < 0.05)  # floor rays preserved for clearing
    assert np.all(np.hypot(pts_odom[:, 0], pts_odom[:, 1]) >= 0.42)

    grid.update(10.0, depth, K, T_oc, robot_xy=(0.0, 0.0))
    occ, origin = grid.to_grid(10.0, center_xy=(0.0, 0.0))
    # Real obstacle at (1.5, 0.0) marked
    col = int(math.floor((1.5 - origin[0]) / 0.10))
    row = int(math.floor((0.0 - origin[1]) / 0.10))
    assert occ[row, col] == 100
    # Isolated flying pixel at u=20 -> y_odom = -(20-50)*1.5/100 = +0.45 m must NOT be marked
    fly_row = int(math.floor((0.45 - origin[1]) / 0.10))
    assert occ[fly_row, col] == 0
    # After voxel_decay_s (1.0 s), obstacle decays away
    occ_late, _ = grid.to_grid(11.5, center_xy=(0.0, 0.0))
    assert np.all(occ_late == 0)
