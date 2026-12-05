"""Unified ROS 2 launch file for Stage 1 obstacle benchmark inside the Jetson container.

Supports four benchmark configurations on identical replayed MCAP rosbags:
  C0: cuVSLAM + YOLO11n + Route A YOLO robot projection/tracking grid (baseline)
  C1: cuVSLAM + YOLO11n + downsampled depth PointCloud2 + Nav2 STVL costmap
  C2: cuVSLAM + YOLO11n + isaac_ros_nvblox (static_tsdf) + NvbloxCostmapLayer
  C3: cuVSLAM + YOLO11n + isaac_ros_nvblox (dynamic)     + NvbloxCostmapLayer
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import ComposableNodeContainer, Node
from launch_ros.descriptions import ComposableNode


BENCH_DIR = os.path.dirname(os.path.realpath(__file__))
CONFIGS_DIR = os.path.join(BENCH_DIR, 'configs')
BENCH_NODES = os.path.join(BENCH_DIR, 'bench_nodes.py')


def _build(context):
    val = lambda k: LaunchConfiguration(k).perform(context)
    cfg = val('config').strip()
    pose = val('pose').strip()
    ball_mask = val('ball_mask').strip().lower() == 'true'
    out_trace = val('out_trace').strip()
    engine_path = val('engine_file_path').strip()
    model_path = val('model_file_path').strip()

    composable = [
        ComposableNode(
            name='tensor_rt',
            package='isaac_ros_tensor_rt',
            plugin='nvidia::isaac_ros::dnn_inference::TensorRTNode',
            parameters=[{
                'engine_file_path': engine_path,
                'model_file_path': model_path,
                'input_tensor_names': ['input_tensor'],
                'input_binding_names': ['images'],
                'output_tensor_names': ['output_tensor'],
                'output_binding_names': ['output0'],
                'force_engine_update': False,
                'use_sim_time': True,
            }],
            remappings=[
                ('tensor_pub', '/isaac_yolo/input_tensor'),
                ('tensor_sub', '/isaac_yolo/tensor'),
            ],
        ),
        ComposableNode(
            name='yolov8_decoder',
            package='isaac_ros_yolov8',
            plugin='nvidia::isaac_ros::yolov8::YoloV8DecoderNode',
            parameters=[{
                'tensor_name': 'output_tensor',
                'num_classes': 7,
                'confidence_threshold': 0.25,
                'nms_threshold': 0.45,
                'use_sim_time': True,
            }],
            remappings=[
                ('tensor_sub', '/isaac_yolo/tensor'),
                ('detections_output', '/isaac_yolo/detections'),
            ],
        ),
        ComposableNode(
            package='isaac_ros_visual_slam',
            plugin='nvidia::isaac_ros::visual_slam::VisualSlamNode',
            name='visual_slam_node',
            parameters=[os.path.join(CONFIGS_DIR, 'cuvslam_bench.yaml')],
            remappings=[
                ('visual_slam/image_0', '/stereo/left/image_raw'),
                ('visual_slam/camera_info_0', '/stereo/left/camera_info'),
                ('visual_slam/image_1', '/stereo/right/image_raw'),
                ('visual_slam/camera_info_1', '/stereo/right/camera_info'),
            ],
        ),
    ]

    if cfg in ('C2', 'C3'):
        mapping_type = 'static_tsdf' if cfg == 'C2' else 'dynamic'
        depth_topic = '/bench/depth_filtered/image_raw' if ball_mask else '/camera/camera/aligned_depth_to_color/image_raw'
        info_topic = '/bench/depth_filtered/camera_info' if ball_mask else '/camera/camera/color/camera_info'
        composable.append(ComposableNode(
            package='nvblox_ros',
            plugin='nvblox::NvbloxNode',
            name='nvblox_node',
            parameters=[{
                'use_sim_time': True,
                'global_frame': 'odom',
                'pose_frame': 'base_footprint',
                'mapping_type': mapping_type,
                'voxel_size': 0.05,
                'esdf_mode': '2d',
                'publish_esdf_distance_slice': True,
                'use_depth': True,
                'use_color': False,
                'use_lidar': False,
                'num_cameras': 1,
                'map_clearing_radius_m': 5.0,
                'map_clearing_frame_id': 'base_footprint',
                'update_mesh_rate_hz': 0.0,
                'update_esdf_rate_hz': 10.0,
                'integrate_depth_rate_hz': 15.0,
                'static_mapper.projective_integrator_max_integration_distance_m': 4.0,
                'static_mapper.esdf_slice_min_height': 0.08,
                'static_mapper.esdf_slice_max_height': 0.95,
                'static_mapper.esdf_slice_height': 0.25,
                'static_mapper.tsdf_decay_factor': 0.95,
                'dynamic_mapper.esdf_slice_min_height': 0.08,
                'dynamic_mapper.esdf_slice_max_height': 0.95,
                'dynamic_mapper.esdf_slice_height': 0.25,
            }],
            remappings=[
                ('camera_0/depth/image', depth_topic),
                ('camera_0/depth/camera_info', info_topic),
            ],
        ))

    actions = [
        ComposableNodeContainer(
            name='bench_perception_container',
            namespace='',
            package='rclcpp_components',
            executable='component_container_mt',
            output='screen',
            composable_node_descriptions=composable,
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                get_package_share_directory('isaac_ros_dnn_image_encoder'),
                'launch', 'dnn_image_encoder.launch.py')),
            launch_arguments={
                'input_image_width': '640',
                'input_image_height': '480',
                'network_image_width': '640',
                'network_image_height': '640',
                'image_mean': '[0.0, 0.0, 0.0]',
                'image_stddev': '[1.0, 1.0, 1.0]',
                'enable_padding': 'True',
                'attach_to_shared_component_container': 'True',
                'component_container_name': 'bench_perception_container',
                'dnn_image_encoder_namespace': 'isaac_yolo_encoder',
                'image_input_topic': '/camera/camera/color/image_raw',
                'camera_info_input_topic': '/camera/camera/color/camera_info',
                'tensor_output_topic': '/isaac_yolo/input_tensor',
                'tensor_name': 'input_tensor',
            }.items(),
        ),
    ]

    # Static TFs with guaranteed TRANSIENT_LOCAL QoS before bag playback starts
    actions.extend([
        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            name='static_tf_base_to_fb',
            arguments=['--x', '0', '--y', '0', '--z', '0',
                       '--qx', '0', '--qy', '0', '--qz', '-0.70710678', '--qw', '0.70710678',
                       '--frame-id', 'base_link', '--child-frame-id', 'floating_base'],
        ),
        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            name='static_tf_rig_to_left',
            arguments=['--x', '0', '--y', '0', '--z', '0',
                       '--qx', '-0.5', '--qy', '0.5', '--qz', '-0.5', '--qw', '0.5',
                       '--frame-id', 'stereo_rig', '--child-frame-id', 'stereo_left_optical'],
        ),
        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            name='static_tf_rig_to_right',
            arguments=['--x', '0', '--y', '-0.050', '--z', '0',
                       '--qx', '-0.5', '--qy', '0.5', '--qz', '-0.5', '--qw', '0.5',
                       '--frame-id', 'stereo_rig', '--child-frame-id', 'stereo_right_optical'],
        ),
    ])

    # Odometry TF source
    odom_role = 'gt-tf-relay' if pose == 'gt' else 'cuvslam-bridge'
    actions.append(ExecuteProcess(
        cmd=['python3', BENCH_NODES, odom_role, '--ros-args', '-p', 'use_sim_time:=true'],
        output='screen',
    ))

    # Depth preprocessing
    if cfg == 'C1' or (cfg in ('C2', 'C3') and ball_mask):
        actions.append(ExecuteProcess(
            cmd=[
                'python3', BENCH_NODES, 'depth-preprocess', '--ros-args',
                '-p', 'use_sim_time:=true',
                '-p', f'ball_mask:={"true" if ball_mask else "false"}',
                '-p', f'publish_cloud:={"true" if cfg == "C1" else "false"}',
                '-p', f'publish_filtered_depth:={"true" if cfg in ("C2", "C3") else "false"}',
                '-p', 'stride:=3',
                '-p', 'min_range_m:=0.35',
                '-p', 'max_range_m:=3.0',
                '-p', 'cloud_rate_hz:=10.0',
            ],
            output='screen',
        ))

    # Costmap producer
    if cfg == 'C0':
        actions.append(ExecuteProcess(
            cmd=['python3', BENCH_NODES, 'yolo-robot-grid', '--ros-args', '-p', 'use_sim_time:=true'],
            output='screen',
        ))
    else:
        cm_yaml = {
            'C1': 'stvl_costmap.yaml',
            'C2': 'nvblox_costmap_static.yaml',
            'C3': 'nvblox_costmap_dynamic.yaml',
        }[cfg]
        actions.extend([
            Node(
                package='nav2_costmap_2d',
                executable='nav2_costmap_2d',
                name='local_costmap',
                namespace='local_costmap',
                output='screen',
                parameters=[os.path.join(CONFIGS_DIR, cm_yaml)],
            ),
            Node(
                package='nav2_lifecycle_manager',
                executable='lifecycle_manager',
                name='bench_lifecycle_manager',
                output='screen',
                parameters=[{
                    'use_sim_time': False,
                    'autostart': True,
                    'bond_timeout': 0.0,
                    'node_names': ['/local_costmap/local_costmap'],
                }],
            ),
        ])

    # Recorder + 200 Hz scheduling jitter probe
    actions.append(ExecuteProcess(
        cmd=['python3', BENCH_NODES, 'grid-recorder', '--out', out_trace, '--ros-args', '-p', 'use_sim_time:=true'],
        output='screen',
    ))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('config', default_value='C1', choices=['C0', 'C1', 'C2', 'C3']),
        DeclareLaunchArgument('pose', default_value='cuvslam', choices=['cuvslam', 'gt']),
        DeclareLaunchArgument('ball_mask', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('out_trace', default_value='/out/trace.jsonl'),
        DeclareLaunchArgument('engine_file_path', default_value='/bench_assets/td-perception-fp16.engine'),
        DeclareLaunchArgument('model_file_path', default_value='/bench_assets/td-perception.onnx'),
        OpaqueFunction(function=_build),
    ])
