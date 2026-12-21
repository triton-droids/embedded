"""Host side of VIO on the robot: D435 infrared pair, head TF/IMU, vio_localizer.

cuVSLAM runs in the Isaac ROS container (scripts/run_cuvslam.sh) and publishes
/visual_slam/tracking/odometry, the pose of camera_link. vio_localizer turns VO
steps into base displacements with the TF base_frame -> camera_link and publishes
/localization/odom.

head_source:=static (default):
  Uses static_transform_publisher with camera_x .. camera_yaw (backward compatible
  with bench/stationary tests without head encoder feedback).

head_source:=pico:
  Runs pico_head_bridge on pico_port (default /dev/ttyACM0), streaming read-only
  STS3215 yaw/pitch encoders (/joint_states + dynamic TF base_frame -> camera_link)
  and LSM6DSO head IMU (/head/imu + static TF camera_link -> head_imu_link) using
  the existing head kinematics (without modifying any URDF model).

start_camera:=false when another launch already owns the D435 (for example
head_tracking.launch.py with enable_infra:=true): one process per camera.
"""
import math
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

MOUNT = ('camera_x', 'camera_y', 'camera_z', 'camera_roll', 'camera_pitch', 'camera_yaw')


def _build_head_nodes(context):
    val = lambda name: LaunchConfiguration(name).perform(context)
    source = val('head_source').strip().lower()
    if source == 'static':
        for name in MOUNT:
            if not val(name).strip():
                raise ValueError(
                    f"head_source:=static requires '{name}' (m / rad); "
                    "pass camera_x..camera_yaw or use head_source:=pico."
                )
        return [Node(
            package='tf2_ros', executable='static_transform_publisher', name='camera_mount_tf',
            arguments=['--x', val('camera_x'), '--y', val('camera_y'), '--z', val('camera_z'),
                       '--roll', val('camera_roll'), '--pitch', val('camera_pitch'),
                       '--yaw', val('camera_yaw'),
                       '--frame-id', val('base_frame'), '--child-frame-id', 'camera_link'])]
    if source == 'pico':
        return [Node(
            package='humanoid_localization', executable='pico_head_bridge', output='screen',
            parameters=[{
                'port': val('pico_port'),
                'base_frame': val('base_frame'),
                'camera_frame': 'camera_link',
                'imu_frame': 'head_imu_link',
                'yaw_sign': float(val('yaw_sign')),
                'pitch_sign': float(val('pitch_sign')),
                'enable_head_imu': val('enable_head_imu').strip().lower() == 'true',
                'head_imu_rate_hz': float(val('head_imu_rate_hz')),
                'mount_x': float(val('camera_x') or 0.0),
                'mount_y': float(val('camera_y') or 0.0),
                'mount_z': float(val('camera_z') or 0.0),
                'mount_roll': float(val('camera_roll') or 0.0),
                'mount_pitch': float(val('camera_pitch') or 0.0),
                'mount_yaw': float(val('camera_yaw') or 0.0),
                'head_imu_roll': float(val('head_imu_roll')),
                'head_imu_pitch': float(val('head_imu_pitch')),
                'camera_roll': math.pi if val('camera_upside_down').strip().lower() == 'true' else 0.0,
                'head_imu_yaw': float(val('head_imu_yaw')),
                'enable_web_ui': val('enable_web_ui').strip().lower() == 'true',
                'web_host': val('web_host'),
                'web_port': int(val('web_port')),
                'align_depth': val('align_depth').strip().lower() == 'true',
            }])]
    raise ValueError(f"head_source must be 'static' or 'pico', got {source!r}")


def generate_launch_description():
    arg = LaunchConfiguration
    camera = Node(
        package='realsense2_camera', executable='realsense2_camera_node',
        namespace='camera', name='camera', output='screen',
        condition=IfCondition(arg('start_camera')),
        parameters=[{
            'enable_color': ParameterValue(arg('enable_color'), value_type=bool),
            'enable_depth': ParameterValue(arg('enable_depth'), value_type=bool),
            'align_depth.enable': ParameterValue(arg('align_depth'), value_type=bool),
            'depth_module.depth_profile': arg('infra_profile'),
            'rgb_camera.color_profile': arg('color_profile'),
            'enable_infra1': True, 'enable_infra2': True,
            'publish_tf': True,
            # Passive stereo: the projected pattern moves with the camera and would
            # be tracked as static scenery.
            'depth_module.emitter_enabled': 0,
            'depth_module.infra_profile': arg('infra_profile'),
            'enable_gyro': False, 'enable_accel': False, 'pointcloud.enable': False,
        }])
    localizer = Node(
        package='humanoid_localization', executable='vio_localizer', output='screen',
        parameters=[{
            'attitude_source': arg('attitude_source'),
            'imu_topic': arg('imu_topic'),
            'base_frame': arg('base_frame'), 'rig_frame': 'camera_link',
            'initial_x': ParameterValue(arg('initial_x'), value_type=float),
            'initial_y': ParameterValue(arg('initial_y'), value_type=float),
            'initial_yaw': ParameterValue(arg('initial_yaw'), value_type=float),
        }])
    return LaunchDescription([
        DeclareLaunchArgument('start_camera', default_value='true'),
        DeclareLaunchArgument('enable_depth', default_value='false',
                              description='Enable passive D435 native depth stream (emitter stays OFF for VIO)'),
        DeclareLaunchArgument('align_depth', default_value='false',
                              description='Enable legacy align_depth_to_color (false uses native depth + extrinsic projection)'),
        DeclareLaunchArgument('enable_color', default_value='false',
                              description='Enable D435 RGB color stream (for ball detection / RGB view)'),
        DeclareLaunchArgument('color_profile', default_value='1280,720,30',
                              description='D435 RGB width,height,fps'),
        DeclareLaunchArgument('infra_profile', default_value='640,480,30',
                              description='D435 infrared and native depth width,height,fps (must match)'),
        DeclareLaunchArgument('attitude_source', default_value='vo', choices=['vo', 'imu'],
                              description='vo: attitude from VO; imu: quaternion on imu_topic'),
        DeclareLaunchArgument('imu_topic', default_value='/imu/data_raw',
                              description='Body IMU with an orientation quaternion (imu only)'),
        DeclareLaunchArgument('base_frame', default_value='base_link'),
        DeclareLaunchArgument('head_source', default_value='static', choices=['static', 'pico'],
                              description='static: static camera mount TF; pico: STS3215 FK + LSM6DSO /head/imu'),
        DeclareLaunchArgument('pico_port', default_value='/dev/ttyACM0',
                              description='RP2040 MicroPython serial port (head_source:=pico)'),
        DeclareLaunchArgument('yaw_sign', default_value='-1.0',
                              description='STS3215 yaw sign to match ROS +Z left-turn convention'),
        DeclareLaunchArgument('pitch_sign', default_value='1.0',
                              description='STS3215 pitch sign to match ROS +X tilt-up convention'),
        DeclareLaunchArgument('enable_head_imu', default_value='true',
                              description='Stream LSM6DSO on /head/imu (head_source:=pico)'),
        DeclareLaunchArgument('head_imu_rate_hz', default_value='100.0',
                              description='/head/imu publish rate in Hz (matches cuvslam.yaml)'),
        DeclareLaunchArgument('head_imu_roll', default_value='0.0'),
        DeclareLaunchArgument('head_imu_pitch', default_value='0.0'),
        DeclareLaunchArgument('head_imu_yaw', default_value='0.0'),
        DeclareLaunchArgument('enable_web_ui', default_value='false',
                              description='Serve STS3215 Web Slider UI on web_host:web_port (head_source:=pico)'),
        DeclareLaunchArgument('web_host', default_value='127.0.0.1'),
        DeclareLaunchArgument('web_port', default_value='8765'),
        DeclareLaunchArgument('camera_upside_down', default_value='false',
                              description='Set true if D435 is mounted upside-down (180 deg roll around optical X)'),
        *[DeclareLaunchArgument(name, default_value='',
                                description='Camera/head mount on base_frame (m / rad); required for static')
          for name in MOUNT],
        DeclareLaunchArgument('initial_x', default_value='0.0'),
        DeclareLaunchArgument('initial_y', default_value='0.0'),
        DeclareLaunchArgument('initial_yaw', default_value='0.0'),
        camera, OpaqueFunction(function=_build_head_nodes), localizer,
    ])
