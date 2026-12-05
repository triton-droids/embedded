import importlib.util
from pathlib import Path
import sys
from unittest.mock import patch

import pytest


def _import_ros_launch():
    """Import ROS 2 ``launch`` even when a workspace ``launch/`` dir sits on sys.path."""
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


try:
    launch = _import_ros_launch()
    from launch import LaunchContext
    from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
    from launch_ros.actions import ComposableNodeContainer
except ImportError as exc:
    pytest.skip(f'ROS 2 launch packages unavailable: {exc}', allow_module_level=True)

LAUNCH_FILE = Path(__file__).resolve().parents[1] / 'launch' / 'isaac_yolo.launch.py'


def _load_launch_module():
    spec = importlib.util.spec_from_file_location('isaac_yolo_launch', LAUNCH_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _evaluate(args):
    module = _load_launch_module()
    description = module.generate_launch_description()
    context = LaunchContext()
    for entity in description.entities:
        if isinstance(entity, DeclareLaunchArgument):
            entity.visit(context)
    for key, value in args.items():
        context.launch_configurations[key] = value
    opaque = [e for e in description.entities if isinstance(e, OpaqueFunction)]
    assert len(opaque) == 1
    with patch.object(module, 'get_package_share_directory', return_value='/tmp/fake_encoder'):
        actions = opaque[0].execute(context)
    container = next(a for a in actions if isinstance(a, ComposableNodeContainer))
    encoder = next(a for a in actions if isinstance(a, IncludeLaunchDescription))
    return container, encoder, context


def _render(value, context) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return ''.join(_render(part, context) for part in value)
    if hasattr(value, 'perform'):
        return str(value.perform(context))
    return str(value)


def _nodes_by_plugin(container, context):
    return {
        _render(desc.node_plugin, context): desc
        for desc in container._ComposableNodeContainer__composable_node_descriptions
    }


def _resolve_params(param_entries, context):
    merged = {}
    for entry in param_entries:
        if isinstance(entry, dict):
            for key, value in entry.items():
                merged[_render(key, context)] = value
    return merged


def _param_files(param_entries, context):
    return [_render(entry.param_file, context) for entry in param_entries if hasattr(entry, 'param_file')]


def _encoder_args(encoder, context):
    return {
        _render(key, context): _render(val, context)
        for key, val in encoder.launch_arguments
    }


def test_external_d435_defaults_use_physical_topics_and_profile():
    container, encoder, context = _evaluate({"with_cuvslam": "true"})
    nodes = _nodes_by_plugin(container, context)
    assert "realsense2_camera::RealSenseNodeFactory" not in nodes
    slam = nodes["nvidia::isaac_ros::visual_slam::VisualSlamNode"]
    slam_params = _resolve_params(slam._ComposableNode__parameters, context)
    assert slam_params["enable_imu_fusion"] is False
    assert slam_params["tracking_mode"] == 0
    assert _param_files(slam._ComposableNode__parameters, context)[0].endswith("cuvslam_d435.yaml")
    remaps = {_render(src, context): _render(dst, context) for src, dst in slam._ComposableNode__remappings}
    assert remaps["visual_slam/image_0"] == "/camera/camera/infra1/image_rect_raw"
    assert remaps["visual_slam/image_1"] == "/camera/camera/infra2/image_rect_raw"
    enc = _encoder_args(encoder, context)
    assert enc["input_image_width"] == "640"
    assert enc["input_image_height"] == "480"


def test_realsense_d435_zero_copy_container_defaults():
    container, encoder, context = _evaluate({'enable_realsense': 'true', 'with_cuvslam': 'true'})
    nodes = _nodes_by_plugin(container, context)
    assert 'realsense2_camera::RealSenseNodeFactory' in nodes
    rs = nodes['realsense2_camera::RealSenseNodeFactory']
    rs_params = _resolve_params(rs._ComposableNode__parameters, context)
    assert rs_params['enable_color'] is True
    assert rs_params['enable_depth'] is True
    assert rs_params['align_depth.enable'] is True
    assert rs_params['enable_infra1'] is True
    assert rs_params['enable_infra2'] is True
    assert rs_params['depth_module.emitter_enabled'] == 0

    slam = nodes['nvidia::isaac_ros::visual_slam::VisualSlamNode']
    slam_params = _resolve_params(slam._ComposableNode__parameters, context)
    assert slam_params['enable_imu_fusion'] is False
    assert slam_params['tracking_mode'] == 0
    assert _param_files(slam._ComposableNode__parameters, context)[0].endswith('cuvslam_d435.yaml')
    remaps = {_render(src, context): _render(dst, context) for src, dst in slam._ComposableNode__remappings}
    assert remaps['visual_slam/image_0'] == '/camera/camera/infra1/image_rect_raw'
    assert remaps['visual_slam/camera_info_0'] == '/camera/camera/infra1/camera_info'
    assert remaps['visual_slam/image_1'] == '/camera/camera/infra2/image_rect_raw'
    assert remaps['visual_slam/camera_info_1'] == '/camera/camera/infra2/camera_info'
    enc = _encoder_args(encoder, context)
    assert enc['input_image_width'] == '640'
    assert enc['input_image_height'] == '480'


def test_realsense_yolo_only_disables_infra_streams_and_accepts_comma_profile():
    container, encoder, context = _evaluate({
        'enable_realsense': 'true',
        'with_cuvslam': 'false',
        'realsense_color_profile': '1280,720,30',
        'realsense_emitter_enabled': '2',
    })
    nodes = _nodes_by_plugin(container, context)
    assert 'nvidia::isaac_ros::visual_slam::VisualSlamNode' not in nodes
    rs_params = _resolve_params(nodes['realsense2_camera::RealSenseNodeFactory']._ComposableNode__parameters, context)
    assert rs_params['enable_infra1'] is False
    assert rs_params['enable_infra2'] is False
    assert rs_params['depth_module.emitter_enabled'] == 2
    enc = _encoder_args(encoder, context)
    assert enc['input_image_width'] == '1280'
    assert enc['input_image_height'] == '720'


def test_invalid_profile_raises():
    with pytest.raises(ValueError):
        _evaluate({'enable_realsense': 'true', 'realsense_color_profile': 'bad_profile'})


def test_with_stvl_spawns_nav2_costmap_and_lifecycle_manager():
    module = _load_launch_module()
    description = module.generate_launch_description()
    context = LaunchContext()
    for entity in description.entities:
        if isinstance(entity, DeclareLaunchArgument):
            entity.visit(context)
    context.launch_configurations['with_stvl'] = 'true'
    context.launch_configurations['enable_realsense'] = 'true'
    opaque = [e for e in description.entities if isinstance(e, OpaqueFunction)]
    with patch.object(module, 'get_package_share_directory', return_value='/tmp/fake_encoder'):
        actions = opaque[0].execute(context)
    from launch_ros.actions import Node
    nodes = [a for a in actions if isinstance(a, Node)]
    executables = {(_render(n._Node__package, context), _render(n._Node__node_executable, context)) for n in nodes}
    assert ('nav2_costmap_2d', 'nav2_costmap_2d') in executables
    assert ('nav2_lifecycle_manager', 'lifecycle_manager') in executables
    costmap = next(n for n in nodes if _render(n._Node__node_executable, context) == 'nav2_costmap_2d')
    assert _param_files(costmap._Node__parameters, context)[0].endswith(
        'perception/humanoid_ball_chase/config/stvl_local_costmap.yaml')
    assert _resolve_params(costmap._Node__parameters, context)['use_sim_time'] is False
