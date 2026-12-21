"""Standalone real-robot head VIO + dual-axis VOR ball-tracking bench launch.

Runs without leg CAN motors or body BNO085 so the head stack (D435 + Pico
LSM6DSO IMU + STS3215 pan/tilt + cuVSLAM VIO + yaw/pitch VOR tracking) can be
brought up and tested independently on the bench or on the robot head:

  1. robot_state_publisher (URDF with head_imu_link & camera_link TF)
  2. pico_head_bridge (/dev/ttyACM0 -> /head/imu @ 208 Hz + STS3215 yaw/pitch)
  3. head_state_node (open-loop /head/joint_states fallback when head_state_source:=command)
  4. Dual-axis VOR head tracking (yaw_tracker + pitch_tracker from humanoid_vision)
  5. Optional vio_localizer (consumes /visual_slam/tracking/odometry from cuVSLAM)

Pair with the Jetson Isaac ROS perception container:
  scripts/run_real_perception.sh imu_fusion:=true
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _parse_bool(text: str, name: str) -> bool:
    low = text.strip().lower()
    if low not in ('true', 'false', '1', '0'):
        raise ValueError(f'{name} must be true/false, got {text!r}')
    return low in ('true', '1')


def _build_actions(context):
    def val(name: str) -> str:
        return LaunchConfiguration(name).perform(context)

    actions = []
    start_rsp = _parse_bool(val('start_robot_state_publisher'), 'start_robot_state_publisher')
    start_pico = _parse_bool(val('start_pico_bridge'), 'start_pico_bridge')
    start_trackers = _parse_bool(val('start_head_tracking'), 'start_head_tracking')
    enable_pitch = _parse_bool(val('enable_pitch_tracking'), 'enable_pitch_tracking')
    enable_vio = _parse_bool(val('enable_vio'), 'enable_vio')
    head_state_source = val('head_state_source').strip().lower()
    if head_state_source not in ('command', 'mcu', 'none'):
        raise ValueError(f'head_state_source must be command, mcu, or none, got {head_state_source!r}')

    if start_rsp:
        urdf_path = val('urdf_path').strip()
        if not urdf_path:
            urdf_path = os.path.join(
                get_package_share_directory('humanoid_leg_description'),
                'urdf',
                'human_offset_corrected_with_head.urdf',
            )
        with open(urdf_path, 'r', encoding='utf-8') as fh:
            robot_description = fh.read()
        actions.append(Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            name='head_robot_state_publisher',
            output='screen',
            parameters=[{'robot_description': robot_description}],
            remappings=[('/joint_states', '/head/joint_states')],
        ))

    if start_pico:
        actions.append(Node(
            package='humanoid_bringup',
            executable='pico_head_bridge',
            name='pico_head_bridge',
            output='screen',
            parameters=[{
                'serial_port': val('serial_port'),
                'baud': int(val('baud')),
                'auto_boot_repl': _parse_bool(val('auto_boot_repl'), 'auto_boot_repl'),
                'imu_topic': '/head/imu',
                'imu_frame': 'head_imu_link',
                'joint_states_topic': '/head/joint_states',
                'yaw_command_topic': '/head/servo_target_rad',
                'pitch_command_topic': '/head/tilt_target_rad',
                'enable_torque': _parse_bool(val('enable_torque'), 'enable_torque'),
                'max_speed_rad_s': float(val('servo_max_speed_rad_s')),
                'yaw_min_rad': float(val('head_min_angle_rad')),
                'yaw_max_rad': float(val('head_max_angle_rad')),
                'pitch_min_rad': float(val('head_pitch_min_rad')),
                'pitch_max_rad': float(val('head_pitch_max_rad')),
            }],
        ))

    if head_state_source == 'command':
        actions.append(Node(
            package='humanoid_vision',
            executable='head_state_node',
            name='head_state_node',
            output='screen',
        ))

    if start_trackers:
        target_topic = val('target_topic')
        actions.append(Node(
            package='humanoid_vision',
            executable='track_node',
            name='yaw_tracker',
            output='screen',
            parameters=[{
                'axis': 'yaw',
                'command_topic': '/head/servo_target_rad',
                'target_topic': target_topic,
                'imu_topic': '/head/imu',
                'vor_gain': float(val('head_vor_gain')),
                'allow_off_image': True,
                'min_angle_rad': float(val('head_min_angle_rad')),
                'max_angle_rad': float(val('head_max_angle_rad')),
                'max_speed_rad_s': float(val('head_max_speed_rad_s')),
                'max_accel_rad_s2': float(val('head_max_accel_rad_s2')),
                'control_rate_hz': 50.0,
            }],
        ))
        if enable_pitch:
            actions.append(Node(
                package='humanoid_vision',
                executable='track_node',
                name='pitch_tracker',
                output='screen',
                parameters=[{
                    'axis': 'pitch',
                    'command_topic': '/head/tilt_target_rad',
                    'target_topic': target_topic,
                    'imu_topic': '/head/imu',
                    'direction': 1.0,
                    'initial_angle_rad': 0.0,
                    'min_angle_rad': float(val('head_pitch_min_rad')),
                    'max_angle_rad': float(val('head_pitch_max_rad')),
                    'allow_off_image': True,
                    'vor_gain': float(val('head_pitch_vor_gain')),
                    'vor_axis': 'x',
                    'vor_sign': 1.0,
                    'yaw_angle_topic': '/head/servo_target_rad',
                    'max_speed_rad_s': float(val('head_pitch_max_speed_rad_s')),
                    'max_accel_rad_s2': float(val('head_pitch_max_accel_rad_s2')),
                    'control_rate_hz': 50.0,
                }],
            ))

    if enable_vio:
        actions.append(Node(
            package='humanoid_localization',
            executable='vio_localizer',
            name='vio_localizer',
            output='screen',
            parameters=[{
                'imu_topic': val('vio_imu_topic'),
                'vo_topic': '/visual_slam/tracking/odometry',
            }],
        ))

    return actions


def generate_launch_description():
    args = [
        DeclareLaunchArgument('serial_port', default_value='/dev/ttyACM0'),
        DeclareLaunchArgument('baud', default_value='115200'),
        DeclareLaunchArgument('auto_boot_repl', default_value='true'),
        DeclareLaunchArgument('enable_torque', default_value='false',
                              description='Enable STS3215 torque (default false for bench safety)'),
        DeclareLaunchArgument('servo_max_speed_rad_s', default_value='0.50'),
        DeclareLaunchArgument('start_robot_state_publisher', default_value='true'),
        DeclareLaunchArgument('urdf_path', default_value=''),
        DeclareLaunchArgument('start_pico_bridge', default_value='true'),
        DeclareLaunchArgument('head_state_source', default_value='command',
                              description='command (open-loop fallback), mcu (STS3215 feedback), or none'),
        DeclareLaunchArgument('start_head_tracking', default_value='true'),
        DeclareLaunchArgument('enable_pitch_tracking', default_value='true'),
        DeclareLaunchArgument('target_topic', default_value='/vision/target_center'),
        DeclareLaunchArgument('head_vor_gain', default_value='0.8'),
        DeclareLaunchArgument('head_pitch_vor_gain', default_value='0.25'),
        DeclareLaunchArgument('head_min_angle_rad', default_value='-1.65'),
        DeclareLaunchArgument('head_max_angle_rad', default_value='1.65'),
        DeclareLaunchArgument('head_pitch_min_rad', default_value='-1.0'),
        DeclareLaunchArgument('head_pitch_max_rad', default_value='0.75'),
        DeclareLaunchArgument('head_max_speed_rad_s', default_value='1.2'),
        DeclareLaunchArgument('head_max_accel_rad_s2', default_value='3.0'),
        DeclareLaunchArgument('head_pitch_max_speed_rad_s', default_value='0.6'),
        DeclareLaunchArgument('head_pitch_max_accel_rad_s2', default_value='1.5'),
        DeclareLaunchArgument('enable_vio', default_value='false'),
        DeclareLaunchArgument('vio_imu_topic', default_value='/head/imu'),
    ]
    return LaunchDescription(args + [OpaqueFunction(function=_build_actions)])
