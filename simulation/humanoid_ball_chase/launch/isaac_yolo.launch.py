"""GPU YOLO pipeline with Isaac ROS 4.6 (runs in the Isaac container).

  color image -> DnnImageEncoder (resize with padding, /255) -> TensorRTNode -> YoloV8DecoderNode
  -> /isaac_yolo/detections (vision_msgs/Detection2DArray, boxes in network pixels)

Every stage is a composable node in one container (``isaac_yolo_container``), so
tensors stay on the GPU (NITROS). The models in assets/ are Ultralytics YOLO11n
detect exports whose output [1, 4 + classes, 8400] has the YOLOv8 layout the
decoder expects.
td-perception classes: 0 ball, 1 goalpost, 2 robot, 3 L-, 4 T-, 5 X-intersection,
6 penalty mark.

with_cuvslam:=true also loads cuVSLAM (VisualSlamNode) into the same container.
enable_realsense:=true loads a physical RealSense D435 driver
(realsense2_camera::RealSenseNodeFactory) into the same container for NITROS
zero-copy on Jetson hardware (scripts/run_real_perception.sh).
"""
import os
import re

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import ComposableNodeContainer, Node
from launch_ros.descriptions import ComposableNode

ASSETS = '/workspaces/humanoid/simulation/humanoid_ball_chase/assets'
_CONTAINER_LOCALIZATION_CONFIG = '/workspaces/humanoid/perception/humanoid_localization/config'
_REPO_LOCALIZATION_CONFIG = os.path.normpath(
    os.path.join(os.path.dirname(os.path.realpath(__file__)), '..', '..', '..',
                 'perception', 'humanoid_localization', 'config'))
_CONTAINER_BALL_CHASE_CONFIG = '/workspaces/humanoid/simulation/humanoid_ball_chase/config'
_REPO_BALL_CHASE_CONFIG = os.path.normpath(
    os.path.join(os.path.dirname(os.path.realpath(__file__)), '..', 'config'))


def _parse_bool(text: str, name: str) -> bool:
    """Parse strict true/false launch argument strings."""
    lowered = text.strip().lower()
    if lowered not in ('true', 'false'):
        raise ValueError(f'{name} must be true or false, got {text!r}')
    return lowered == 'true'


def _parse_auto_bool(text: str, default_value: bool, name: str) -> bool:
    """Parse true/false/auto launch argument strings."""
    if text.strip().lower() == 'auto':
        return default_value
    return _parse_bool(text, name)


def _parse_profile(profile: str, name: str) -> tuple[int, int, int]:
    """Parse ``WIDTHxHEIGHTxFPS`` or ``WIDTH,HEIGHT,FPS`` RealSense profile strings."""
    parts = re.split(r'[x,]', profile.strip())
    if len(parts) != 3:
        raise ValueError(f'{name} must be WIDTHxHEIGHTxFPS or WIDTH,HEIGHT,FPS, got {profile!r}')
    try:
        width, height, fps = (int(part) for part in parts)
    except ValueError as exc:
        raise ValueError(f'{name} has non-integer dimensions: {profile!r}') from exc
    if min(width, height, fps) <= 0:
        raise ValueError(f'{name} values must be positive, got {profile!r}')
    return width, height, fps


def _resolve_cuvslam_params(explicit: str, enable_realsense: bool) -> str:
    """Pick the simulation or physical-D435 cuVSLAM parameter YAML."""
    if explicit.strip():
        return explicit
    filename = 'cuvslam_d435.yaml' if enable_realsense else 'cuvslam.yaml'
    container_path = os.path.join(_CONTAINER_LOCALIZATION_CONFIG, filename)
    if os.path.exists(container_path):
        return container_path
    return os.path.join(_REPO_LOCALIZATION_CONFIG, filename)


def _resolve_stvl_params(explicit: str) -> str:
    """Pick the Nav2 STVL local costmap YAML for container or repo launch."""
    if explicit.strip():
        return explicit
    filename = 'stvl_local_costmap.yaml'
    container_path = os.path.join(_CONTAINER_BALL_CHASE_CONFIG, filename)
    if os.path.exists(container_path):
        return container_path
    return os.path.join(_REPO_BALL_CHASE_CONFIG, filename)


def _resolve_dimensions(width_arg: str, height_arg: str, enable_realsense: bool,
                        color_profile: str) -> tuple[str, str]:
    """Resolve DnnImageEncoder input dimensions for sim (424x240) or D435."""
    if enable_realsense:
        rs_w, rs_h, _ = _parse_profile(color_profile, 'realsense_color_profile')
        default_w, default_h = str(rs_w), str(rs_h)
    else:
        default_w, default_h = '424', '240'
    w_str = default_w if width_arg.strip().lower() in ('auto', '0', '') else width_arg.strip()
    h_str = default_h if height_arg.strip().lower() in ('auto', '0', '') else height_arg.strip()
    if int(w_str) <= 0 or int(h_str) <= 0:
        raise ValueError(f'input_image_width/height must be positive, got {w_str}x{h_str}')
    return w_str, h_str


def _build_actions(context):
    """Construct the composable container and DnnImageEncoder actions."""
    def val(name: str) -> str:
        return LaunchConfiguration(name).perform(context)

    enable_realsense = _parse_bool(val('enable_realsense'), 'enable_realsense')
    with_cuvslam = _parse_bool(val('with_cuvslam'), 'with_cuvslam')
    with_stvl = _parse_bool(val('with_stvl'), 'with_stvl')
    imu_fusion = _parse_auto_bool(val('imu_fusion'), not enable_realsense, 'imu_fusion')
    use_sim_time = _parse_auto_bool(val('use_sim_time'), not enable_realsense, 'use_sim_time')
    color_profile = val('realsense_color_profile')
    depth_profile = val('realsense_depth_profile')
    infra_profile = val('realsense_infra_profile')
    _parse_profile(depth_profile, 'realsense_depth_profile')
    _parse_profile(infra_profile, 'realsense_infra_profile')
    input_w, input_h = _resolve_dimensions(
        val('input_image_width'), val('input_image_height'), enable_realsense, color_profile)
    emitter_enabled = int(val('realsense_emitter_enabled'))
    if emitter_enabled not in (0, 1, 2):
        raise ValueError(f'realsense_emitter_enabled must be 0, 1, or 2, got {emitter_enabled}')

    composable_nodes = []
    if enable_realsense:
        composable_nodes.append(ComposableNode(
            package='realsense2_camera',
            plugin='realsense2_camera::RealSenseNodeFactory',
            name='camera',
            namespace='camera',
            parameters=[{
                'enable_color': True,
                'enable_depth': True,
                'align_depth.enable': True,
                'enable_infra1': with_cuvslam,
                'enable_infra2': with_cuvslam,
                'enable_gyro': False,
                'enable_accel': False,
                'enable_sync': True,
                'pointcloud.enable': False,
                'publish_tf': True,
                'initial_reset': _parse_bool(val('realsense_initial_reset'), 'realsense_initial_reset'),
                'depth_module.emitter_enabled': emitter_enabled,
                'rgb_camera.color_profile': color_profile,
                'depth_module.depth_profile': depth_profile,
                'depth_module.infra_profile': infra_profile,
                'use_sim_time': False,
            }],
        ))

    composable_nodes.extend([
        ComposableNode(
            name='tensor_rt',
            package='isaac_ros_tensor_rt',
            plugin='nvidia::isaac_ros::dnn_inference::TensorRTNode',
            parameters=[{
                'engine_file_path': val('engine_file_path'),
                'model_file_path': val('model_file_path'),
                'input_tensor_names': ['input_tensor'],
                'input_binding_names': ['images'],
                'output_tensor_names': ['output_tensor'],
                'output_binding_names': ['output0'],
                'force_engine_update': False,
            }],
            # Isaac naming: TensorRTNode reads 'tensor_pub' and writes 'tensor_sub'.
            remappings=[('tensor_pub', '/isaac_yolo/input_tensor'),
                        ('tensor_sub', '/isaac_yolo/tensor')],
        ),
        ComposableNode(
            name='yolov8_decoder',
            package='isaac_ros_yolov8',
            plugin='nvidia::isaac_ros::yolov8::YoloV8DecoderNode',
            parameters=[{
                'tensor_name': 'output_tensor',
                'num_classes': int(val('num_classes')),
                'confidence_threshold': float(val('confidence_threshold')),
                'nms_threshold': float(val('nms_threshold')),
            }],
            remappings=[('tensor_sub', '/isaac_yolo/tensor'),
                        ('detections_output', '/isaac_yolo/detections')],
        ),
    ])

    if with_cuvslam:
        cuvslam_params = _resolve_cuvslam_params(val('cuvslam_params'), enable_realsense)
        if enable_realsense:
            slam_remappings = [
                ('visual_slam/image_0', '/camera/camera/infra1/image_rect_raw'),
                ('visual_slam/camera_info_0', '/camera/camera/infra1/camera_info'),
                ('visual_slam/image_1', '/camera/camera/infra2/image_rect_raw'),
                ('visual_slam/camera_info_1', '/camera/camera/infra2/camera_info'),
                ('visual_slam/imu', '/head/imu'),
            ]
        else:
            slam_remappings = [
                ('visual_slam/image_0', '/stereo/left/image_raw'),
                ('visual_slam/camera_info_0', '/stereo/left/camera_info'),
                ('visual_slam/image_1', '/stereo/right/image_raw'),
                ('visual_slam/camera_info_1', '/stereo/right/camera_info'),
                ('visual_slam/imu', '/head/imu'),
            ]
        composable_nodes.append(ComposableNode(
            package='isaac_ros_visual_slam',
            plugin='nvidia::isaac_ros::visual_slam::VisualSlamNode',
            name='visual_slam_node',
            parameters=[cuvslam_params, {
                'enable_imu_fusion': imu_fusion,                # Isaac ROS 3.2
                'tracking_mode': 1 if imu_fusion else 0,        # Isaac ROS 4.6
                'use_sim_time': use_sim_time,
            }],
            remappings=slam_remappings,
        ))

    container = ComposableNodeContainer(
        name='isaac_yolo_container',
        namespace='',
        package='rclcpp_components',
        executable='component_container_mt',
        output='screen',
        composable_node_descriptions=composable_nodes,
    )

    encoder = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('isaac_ros_dnn_image_encoder'),
            'launch', 'dnn_image_encoder.launch.py')),
        launch_arguments={
            'input_image_width': input_w,
            'input_image_height': input_h,
            'network_image_width': '640',
            'network_image_height': '640',
            'image_mean': '[0.0, 0.0, 0.0]',
            'image_stddev': '[1.0, 1.0, 1.0]',
            'enable_padding': 'True',
            'attach_to_shared_component_container': 'True',
            'component_container_name': 'isaac_yolo_container',
            'dnn_image_encoder_namespace': 'isaac_yolo_encoder',
            'image_input_topic': val('image_topic'),
            'camera_info_input_topic': val('camera_info_topic'),
            'tensor_output_topic': '/isaac_yolo/input_tensor',
            # Isaac ROS 4.6 names the encoder output 'output_tensor' by default;
            # TensorRTNode above expects 'input_tensor'. Older releases ignore it.
            'tensor_name': 'input_tensor',
        }.items(),
    )
    actions = [container, encoder]
    if with_stvl:
        stvl_yaml = _resolve_stvl_params(val('stvl_params'))
        actions.extend([
            Node(
                package='nav2_costmap_2d',
                executable='nav2_costmap_2d',
                name='local_costmap',
                namespace='local_costmap',
                output='screen',
                parameters=[stvl_yaml, {'use_sim_time': use_sim_time}],
            ),
            Node(
                package='nav2_lifecycle_manager',
                executable='lifecycle_manager',
                name='lifecycle_manager_obstacles',
                output='screen',
                parameters=[{
                    'use_sim_time': False,
                    'autostart': True,
                    'node_names': ['/local_costmap/local_costmap'],
                }],
            ),
        ])
    return actions


def generate_launch_description():
    args = [
        DeclareLaunchArgument('engine_file_path', default_value=f'{ASSETS}/td-perception-fp16.engine'),
        DeclareLaunchArgument('model_file_path', default_value=f'{ASSETS}/td-perception.onnx'),
        DeclareLaunchArgument('num_classes', default_value='7'),
        DeclareLaunchArgument('confidence_threshold', default_value='0.30'),
        DeclareLaunchArgument('nms_threshold', default_value='0.45'),
        DeclareLaunchArgument('image_topic', default_value='/camera/camera/color/image_raw'),
        DeclareLaunchArgument('camera_info_topic', default_value='/camera/camera/color/camera_info'),
        DeclareLaunchArgument(
            'input_image_width', default_value='auto',
            description='Encoder input width (auto: 424 in sim, or width from realsense_color_profile)'),
        DeclareLaunchArgument(
            'input_image_height', default_value='auto',
            description='Encoder input height (auto: 240 in sim, or height from realsense_color_profile)'),
        DeclareLaunchArgument(
            'with_cuvslam', default_value='false',
            description='Also run cuVSLAM in this container'),
        DeclareLaunchArgument(
            'imu_fusion', default_value='auto',
            description='auto: true in sim (/head/imu), false with D435 (no IMU); or true/false'),
        DeclareLaunchArgument(
            'use_sim_time', default_value='auto',
            description='auto: true in sim (/clock), false with D435 (wall clock); or true/false'),
        DeclareLaunchArgument(
            'enable_realsense', default_value='false',
            description='Run physical RealSense D435 driver in this container (NITROS zero-copy)'),
        DeclareLaunchArgument('realsense_color_profile', default_value='640x480x15'),
        DeclareLaunchArgument('realsense_depth_profile', default_value='640x480x15'),
        DeclareLaunchArgument('realsense_infra_profile', default_value='640x480x15'),
        DeclareLaunchArgument(
            'realsense_emitter_enabled', default_value='0',
            description='D435 IR projector: 0=off (RoboCup / passive stereo), 1=on, 2=auto'),
        DeclareLaunchArgument(
            'realsense_initial_reset', default_value='false',
            description='Reset the D435 USB device on startup'),
        DeclareLaunchArgument(
            'cuvslam_params', default_value='',
            description='Optional cuVSLAM YAML override (auto: cuvslam.yaml or cuvslam_d435.yaml)'),
        DeclareLaunchArgument(
            'with_stvl', default_value='false',
            description='Also run Nav2 STVL local_costmap_2d consuming /obstacles/depth_points'),
        DeclareLaunchArgument(
            'stvl_params', default_value='',
            description='Optional Nav2 STVL YAML override (default: stvl_local_costmap.yaml)'),
    ]
    return LaunchDescription(args + [OpaqueFunction(function=_build_actions)])
