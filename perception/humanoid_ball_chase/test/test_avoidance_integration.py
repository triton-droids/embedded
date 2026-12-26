"""Integration tests for Route-B obstacle avoidance wiring and node watchdogs."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest


def _import_ros_launch():
    existing = sys.modules.get('launch')
    if existing is not None and hasattr(existing, 'LaunchContext'):
        return existing
    if existing is not None:
        sys.modules.pop('launch', None)
    saved = list(sys.path)
    try:
        sys.path = [
            entry for entry in saved
            if not (Path(entry or '.').joinpath('launch').is_dir()
                    and not Path(entry or '.').joinpath('launch', '__init__.py').exists())
        ]
        import launch as ros_launch
        return ros_launch
    finally:
        sys.path = saved


BALL_CHASE_LAUNCH = Path(__file__).resolve().parents[1] / 'launch' / 'ball_chase.launch.py'


def _load_ball_chase_launch():
    _import_ros_launch()
    spec = importlib.util.spec_from_file_location('ball_chase_launch_test', BALL_CHASE_LAUNCH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _render(value, context) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return ''.join(_render(part, context) for part in value)
    if hasattr(value, 'perform'):
        return str(value.perform(context))
    return str(value)


def test_pack_pointcloud2_filters_nonfinite_points():
    pytest.importorskip('sensor_msgs.msg')
    from builtin_interfaces.msg import Time as TimeMsg
    from humanoid_ball_chase.depth_obstacle_node import _pack_pointcloud2

    pts = np.array([
        [0.1, 0.2, 1.5],
        [math.nan, 0.0, 1.0],
        [0.3, -0.4, 2.0],
    ], dtype=np.float32)
    msg = _pack_pointcloud2(pts, TimeMsg(sec=1, nanosec=500), 'camera_color_optical_frame')
    assert msg.header.frame_id == 'camera_color_optical_frame'
    assert msg.width == 2
    assert msg.height == 1
    assert msg.point_step == 12
    assert len(msg.data) == 24
    unpacked = np.frombuffer(msg.data, dtype='<f4').reshape(-1, 3)
    assert np.allclose(unpacked, [[0.1, 0.2, 1.5], [0.3, -0.4, 2.0]], atol=1e-6)


def _resolve_params(param_entries, context):
    merged = {}
    for entry in param_entries:
        if isinstance(entry, dict):
            for key, value in entry.items():
                merged[_render(key, context)] = value
    return merged


def test_ball_chase_launch_depth_obstacle_backends():
    launch = _import_ros_launch()
    from ament_index_python.packages import PackageNotFoundError
    from launch import LaunchContext
    from launch.actions import DeclareLaunchArgument
    from launch_ros.actions import Node
    from launch_ros.utilities import evaluate_parameters

    module = _load_ball_chase_launch()
    desc = module.generate_launch_description()

    def eval_depth_actions(overrides, pkg_side_effect=None):
        ctx = LaunchContext()
        for entity in desc.entities:
            if isinstance(entity, DeclareLaunchArgument):
                entity.visit(ctx)
        ctx.launch_configurations.update(overrides)
        if pkg_side_effect is None:
            return module._build_depth_obstacle_actions(ctx), ctx
        with patch.object(module, 'get_package_share_directory', side_effect=pkg_side_effect):
            return module._build_depth_obstacle_actions(ctx), ctx

    def eval_avoidance_actions(overrides, pkg_side_effect=None):
        ctx = LaunchContext()
        for entity in desc.entities:
            if isinstance(entity, DeclareLaunchArgument):
                entity.visit(ctx)
        ctx.launch_configurations.update(overrides)
        if pkg_side_effect is None:
            return module._build_avoidance_actions(ctx), ctx
        with patch.object(module, 'get_package_share_directory', side_effect=pkg_side_effect):
            return module._build_avoidance_actions(ctx), ctx
    # Off or Route A -> no depth obstacle nodes
    actions, _ = eval_depth_actions({'avoidance': 'off'})
    assert actions == []
    actions, _ = eval_depth_actions({'avoidance': 'A'})
    assert actions == []

    # Route B with auto fallback when Nav2 STVL is absent -> python voxel costmap
    actions, ctx = eval_depth_actions(
        {'avoidance': 'B', 'stvl_backend': 'auto', 'avoidance_backend': 'auto'},
        pkg_side_effect=PackageNotFoundError('missing'))
    assert len(actions) == 1
    assert isinstance(actions[0], Node)
    assert _render(actions[0]._Node__node_executable, ctx) == 'ball_chase_depth_obstacles'
    params = _resolve_params(actions[0]._Node__parameters, ctx)
    assert _render(actions[0]._Node__package, ctx) == 'humanoid_ball_chase'
    assert params['publish_local_costmap'] is True
    assert params['publish_cloud'] is False

    # Route B with nav2 available -> cloud + nav2_costmap_2d + lifecycle_manager
    actions, ctx = eval_depth_actions(
        {'avoidance': 'B', 'stvl_backend': 'auto', 'avoidance_backend': 'auto'},
        pkg_side_effect=lambda pkg: f'/fake/{pkg}')
    execs = [_render(a._Node__node_executable, ctx) for a in actions]
    assert execs == ['depth_obstacle_node', 'nav2_costmap_2d', 'lifecycle_manager']
    params = _resolve_params(actions[0]._Node__parameters, ctx)
    assert params['publish_local_costmap'] is False
    assert params['publish_cloud'] is True
    assert _render(actions[0]._Node__package, ctx) == 'humanoid_obstacle_cpp'

    # Route B with external container STVL -> only cloud publisher on host
    actions, ctx = eval_depth_actions(
        {'avoidance': 'B', 'stvl_backend': 'external', 'avoidance_backend': 'python'})
    execs = [_render(a._Node__node_executable, ctx) for a in actions]
    assert execs == ['ball_chase_depth_obstacles']
    params = _resolve_params(actions[0]._Node__parameters, ctx)
    assert params['publish_local_costmap'] is False
    assert params['publish_cloud'] is True

    # Both final avoidance executables are selected explicitly and off launches neither.
    actions, _ = eval_avoidance_actions({'avoidance': 'off', 'avoidance_backend': 'cpp'})
    assert actions == []
    actions, ctx = eval_avoidance_actions({'avoidance': 'A', 'avoidance_backend': 'cpp'})
    assert len(actions) == 1
    assert _render(actions[0]._Node__package, ctx) == 'humanoid_obstacle_cpp'
    assert _render(actions[0]._Node__node_executable, ctx) == 'avoidance_node'
    actions, ctx = eval_avoidance_actions({'avoidance': 'A', 'avoidance_backend': 'python'})
    assert len(actions) == 1
    assert _render(actions[0]._Node__package, ctx) == 'humanoid_ball_chase'
    assert _render(actions[0]._Node__node_executable, ctx) == 'ball_chase_avoidance'

    # The K1's camera topics reach both nodes; without them the nodes keep their own defaults.
    k1_topics = {
        'vision_depth_topic': '/boostercamera/head/depth',
        'vision_camera_info_topic': '/boostercamera/head/raw/rgb/camera_info',
        'vision_depth_camera_info_topic': '/boostercamera/head/depth/camera_info',
    }
    names = [key.removeprefix('vision_') for key in k1_topics]
    for evaluate in (eval_depth_actions, eval_avoidance_actions):
        for backend in ('cpp', 'python'):
            route_b = {'avoidance': 'B', 'stvl_backend': 'python', 'avoidance_backend': backend}
            actions, ctx = evaluate({**route_b, **k1_topics})
            params = evaluate_parameters(ctx, actions[0]._Node__parameters)[0]
            assert [params[name] for name in names] == list(k1_topics.values())
            actions, ctx = evaluate(route_b)
            params = evaluate_parameters(ctx, actions[0]._Node__parameters)[0]
            assert not set(names) & set(params)

    with pytest.raises(ValueError, match='avoidance_backend'):
        module._resolve_avoidance_backend('invalid')


def test_avoidance_node_ball_clear_corridor_watchdogs_and_floating_base_yaw():
    rclpy = pytest.importorskip('rclpy')
    from geometry_msgs.msg import TwistStamped
    from nav_msgs.msg import OccupancyGrid, Odometry
    from humanoid_ball_chase.avoidance_node import BallChaseAvoidance

    rclpy.init()
    node = None
    try:
        node = BallChaseAvoidance()
        published = []
        node.command_pub = SimpleNamespace(publish=lambda msg: published.append(msg))
        now = 100.0
        node._clock_s = lambda: now

        # 1. floating_base yaw auto-converts +Y forward to +X forward (+pi/2)
        odom_msg = Odometry()
        odom_msg.header.frame_id = 'odom'
        odom_msg.child_frame_id = 'floating_base'
        odom_msg.pose.pose.orientation.w = 1.0
        node._on_odom(odom_msg)
        assert node._odom is not None
        assert math.isclose(node._odom[2], math.pi / 2.0, abs_tol=1e-6)

        # Reset to standard base_footprint at origin facing +X
        odom_msg.child_frame_id = 'base_footprint'
        node._on_odom(odom_msg)
        assert math.isclose(node._odom[2], 0.0, abs_tol=1e-6)

        # 2. External costmap marks ONLY the ball position (0.5, 0.0); corridor_status
        #    must use merged (ball-cleared) grid and NOT stop on the ball!
        node.mode = 'b'
        node._ball = (0.5, 0.0)
        node._ball_receipt = now
        ext = OccupancyGrid()
        ext.header.frame_id = 'odom'
        ext.info.resolution = 0.10
        ext.info.width, ext.info.height = 20, 20
        ext.info.origin.position.x = -1.0
        ext.info.origin.position.y = -1.0
        ext.info.origin.orientation.w = 1.0
        cells = np.zeros((20, 20), dtype=np.int8)
        cells[10, 15] = 100  # x = 0.55, y = 0.05 (at ball)
        ext.data = cells.reshape(-1).tolist()
        node._on_external(ext)
        direct = TwistStamped()
        direct.twist.linear.x = 0.15
        node._on_direct(direct)
        node._tick()
        assert published[-1].twist.linear.x > 0.10

        # 3. Stale odom must fail closed -> zero velocity
        now = 101.0
        node._on_direct(direct)  # direct fresh, odom stale (1.0 s > 0.5 s)
        node._tick()
        assert published[-1].twist.linear.x == 0.0
        assert published[-1].twist.angular.z == 0.0

        # 4. Route B AND STVL modes with stale external costmap must fail closed on forward cmd
        for mode_name in ('b', 'stvl'):
            node.mode = mode_name
            now = 102.0  # external costmap is now 2.0 s old (> 1.5 s)
            node._on_odom(odom_msg)
            node._on_direct(direct)
            node._tick()
            assert published[-1].twist.linear.x == 0.0
            assert published[-1].twist.angular.z == 0.0
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


def test_ball_chase_launch_localization_backends():
    _import_ros_launch()
    from ament_index_python.packages import PackageNotFoundError
    from launch import LaunchContext
    from launch.actions import DeclareLaunchArgument

    module = _load_ball_chase_launch()
    desc = module.generate_launch_description()

    def eval_loc_actions(overrides, pkg_side_effect=None):
        ctx = LaunchContext()
        for entity in desc.entities:
            if isinstance(entity, DeclareLaunchArgument):
                entity.visit(ctx)
        ctx.launch_configurations.update(overrides)
        if pkg_side_effect is None:
            return module._build_localization_actions(ctx), ctx
        with patch.object(module, 'get_package_share_directory', side_effect=pkg_side_effect):
            return module._build_localization_actions(ctx), ctx

    actions, _ = eval_loc_actions({'enable_vio': 'false', 'enable_leg_odometry': 'false'})
    assert actions == []

    actions, ctx = eval_loc_actions(
        {'enable_vio': 'true', 'enable_leg_odometry': 'true', 'localization_backend': 'auto'},
        pkg_side_effect=lambda pkg: f'/fake/{pkg}')
    pairs = [(_render(a._Node__package, ctx), _render(a._Node__node_executable, ctx)) for a in actions]
    assert pairs == [
        ('humanoid_localization_cpp', 'vio_localizer'),
        ('humanoid_localization_cpp', 'leg_odometry'),
    ]

    actions, ctx = eval_loc_actions(
        {'enable_vio': 'true', 'enable_leg_odometry': 'true', 'localization_backend': 'auto'},
        pkg_side_effect=PackageNotFoundError('missing'))
    pairs = [(_render(a._Node__package, ctx), _render(a._Node__node_executable, ctx)) for a in actions]
    assert pairs == [
        ('humanoid_localization', 'vio_localizer'),
        ('humanoid_localization', 'leg_odometry'),
    ]

    actions, ctx = eval_loc_actions(
        {'enable_vio': 'false', 'enable_leg_odometry': 'true', 'localization_backend': 'python'})
    pairs = [(_render(a._Node__package, ctx), _render(a._Node__node_executable, ctx)) for a in actions]
    assert pairs == [('humanoid_localization', 'leg_odometry')]

    with pytest.raises(ValueError, match='localization_backend'):
        module._resolve_localization_backend('invalid')
