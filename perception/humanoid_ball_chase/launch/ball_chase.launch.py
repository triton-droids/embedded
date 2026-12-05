"""Physical-robot ball perception, world model, task BT and pursuit planning."""
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, GroupAction, IncludeLaunchDescription,
                            OpaqueFunction, SetEnvironmentVariable, SetLaunchConfiguration)
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import (EnvironmentVariable, LaunchConfiguration,
                                  PathJoinSubstitution, PythonExpression)
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


ROBOT_FORWARD = (
    'log_level', 'robot', 'motor_config_file', 'safety_config_file', 'model_path',
    'model_paths', 'can_backend', 'can_command_timeout_s', 'can_feedback_timeout_s',
    'can_tx_rt_priority', 'can_rx_rt_priority', 'cmd_timeout_s', 'pd_profile',
    'control_rate_hz', 'enable_policy', 'connect_policy', 'policy_output_lifetime_s',
    'policy_joint_phase_lock', 'policy_wait_for_release', 'reference_end_behavior',
    'reference_loop_start_frame', 'reference_loop_end_frame', 'orientation_source',
    'hold_first_frame', 'calibration_seconds', 'policy_imu_accel_outlier', 'realtime',
    'dds_realtime', 'policy_rt_priority', 'control_rt_priority', 'cpu_pinning',
    'control_cpus', 'app_cpus', 'mode_manager', 'mode_manager_dry_run',
    'mode_manager_gate_cmd_vel', 'fall_detection_enabled', 'trip_on_imu_timeout',
    'fall_predictor', 'fall_predictor_log', 'start_joint_state_monitor',
    'start_robot_state_publisher', 'use_rviz',
    'web_port', 'enable_head_tracking', 'start_camera', 'start_agent',
    'head_agent_mode', 'head_agent_image', 'head_serial_port',
    'start_body_imu_agent', 'body_imu_agent_mode', 'body_imu_agent_image',
    'body_imu_serial_port', 'body_imu_baud',
    'start_detector', 'use_cuda', 'vision_target_timeout_s', 'head_target_topic',
    'head_state_source', 'head_fallback_topic',
    'ros_domain_id', 'localhost_only', 'blas_threads')


def app_pinning(context):
    if LaunchConfiguration('cpu_pinning').perform(context).lower() != 'true':
        return []
    return [SetLaunchConfiguration(
        'launch-prefix', f"taskset -c {LaunchConfiguration('app_cpus').perform(context)}")]


def generate_launch_description():
    arg = LaunchConfiguration
    head_target = PythonExpression([
        "'/ball_chase/head_target' if '", arg('world_model'),
        "' == 'true' else '/vision/target_center'"])
    vision_params = [{
        'target_timeout_s': ParameterValue(arg('vision_target_timeout_s'), value_type=float),
        'model_path': ParameterValue(arg('vision_model_path'), value_type=str),
        'device': ParameterValue(arg('vision_device'), value_type=str),
        'detector': ParameterValue(arg('vision_detector'), value_type=str),
        'target_class_id': ParameterValue(arg('vision_target_class'), value_type=int),
        'world_model': ParameterValue(arg('world_model'), value_type=bool),
        'kick': ParameterValue(arg('kick'), value_type=bool),
        'shoot': ParameterValue(arg('shoot'), value_type=bool),
        'shoot_goal_frame': ParameterValue(arg('shoot_goal_frame'), value_type=str),
        'shoot_goal_x_m': ParameterValue(arg('shoot_goal_x_m'), value_type=float),
        'shoot_goal_y_m': ParameterValue(arg('shoot_goal_y_m'), value_type=float),
    }]

    robot_defaults = [
        ('log_level', 'warn'), ('robot', 'legs'), ('model_paths', '[]'),
        ('can_backend', 'cpp'), ('can_command_timeout_s', '0.5'),
        ('can_feedback_timeout_s', '0.1'), ('can_tx_rt_priority', '20'),
        ('can_rx_rt_priority', '21'), ('cmd_timeout_s', '0.5'),
        ('pd_profile', 'tuned'), ('control_rate_hz', 'auto'),
        ('enable_policy', 'true'), ('connect_policy', 'true'),
        ('policy_output_lifetime_s', '0.15'), ('policy_joint_phase_lock', 'true'),
        ('policy_wait_for_release', 'auto'), ('reference_end_behavior', 'auto'),
        ('reference_loop_start_frame', '50'), ('reference_loop_end_frame', '251'),
        ('orientation_source', 'message'), ('hold_first_frame', 'false'),
        ('calibration_seconds', '2.0'), ('policy_imu_accel_outlier', 'auto'),
        ('realtime', 'false'), ('dds_realtime', 'true'), ('policy_rt_priority', '15'),
        ('control_rt_priority', '18'), ('cpu_pinning', 'false'),
        ('control_cpus', '4,5'), ('app_cpus', '0-3'), ('mode_manager', 'false'),
        ('mode_manager_dry_run', 'true'), ('mode_manager_gate_cmd_vel', 'false'),
        ('fall_detection_enabled', ''), ('trip_on_imu_timeout', ''),
        ('fall_predictor', 'false'), ('fall_predictor_log', ''),
        ('start_joint_state_monitor', 'false'), ('start_robot_state_publisher', 'true'),
        ('use_rviz', 'false'),
        ('web_port', '8080'), ('enable_head_tracking', 'true'),
        ('start_camera', 'false'), ('start_agent', 'false'),
        ('head_agent_mode', 'native'), ('head_agent_image', 'microros/micro-ros-agent:jazzy'),
        ('head_serial_port', '/dev/ttyACM0'),
        ('start_body_imu_agent', 'false'), ('body_imu_agent_mode', 'native'),
        ('body_imu_agent_image', 'microros/micro-ros-agent:jazzy'),
        ('body_imu_serial_port', '/dev/ttyACM0'), ('body_imu_baud', '460800'),
        ('start_detector', 'false'),
        ('use_cuda', 'false'), ('head_target_topic', ''),
        ('head_state_source', 'command'), ('head_fallback_topic', ''),
        ('localhost_only', '1'),
    ]
    perception_defaults = [
        ('start_robot_stack', 'true'),
        ('ros_domain_id', EnvironmentVariable('ROS_DOMAIN_ID', default_value='0')),
        ('blas_threads', EnvironmentVariable('OPENBLAS_NUM_THREADS', default_value='1')),
        ('enable_astar', 'false'), ('enable_field_loc', 'false'),
        ('field_loc_init', 'pose'), ('enable_vio', 'false'),
        ('enable_leg_odometry', 'true'), ('enable_pitch_tracking', 'true'),
        ('shoot', 'false'), ('shoot_goal_frame', 'world'),
        ('shoot_goal_x_m', '0.35'), ('shoot_goal_y_m', '1.8'), ('kick', 'false'),
        ('vision_target_timeout_s', '1.0'), ('vision_detector', 'football_yolo'),
        ('vision_target_class', '0'), ('vision_device', 'gpu'),
        ('vision_model_path', ''), ('world_model', 'true'), ('use_bt', 'true'),
        ('bt_web', 'false'), ('bt_web_port', '8082'), ('bt_head_search', 'true'),
    ]
    paths = [
        ('motor_config_file', [FindPackageShare('motor_control_hybrid'), 'config', 'motors.yaml']),
        ('safety_config_file', [FindPackageShare('humanoid_safety'), 'config', 'safety.yaml']),
        ('model_path', [FindPackageShare('motor_control_hybrid'), 'models', '20260914_170827',
                        '20260914_170827.onnx']),
    ]

    resolved_head_target = PythonExpression([
        "'", arg('head_target_topic'), "' if '", arg('head_target_topic'),
        "' != '' else ('/ball_chase/head_target' if '", arg('world_model'),
        "' == 'true' else '/vision/target_center')"])
    resolved_head_fallback = PythonExpression([
        "'", arg('head_fallback_topic'), "' if '", arg('head_fallback_topic'),
        "' != '' else ('/task_bt/head_yaw_rad' if '", arg('use_bt'),
        "' == 'true' and '", arg('bt_head_search'), "' == 'true' else '')"])
    robot_args = {name: arg(name) for name in ROBOT_FORWARD}
    robot_args['head_target_topic'] = resolved_head_target
    robot_args['head_fallback_topic'] = resolved_head_fallback
    robot_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([
            FindPackageShare('humanoid_bringup'), 'launch', 'robot.launch.py'])),
        condition=IfCondition(arg('start_robot_stack')),
        launch_arguments=robot_args.items())

    perception = GroupAction(actions=[
        Node(package='humanoid_localization', executable='vio_localizer', output='screen',
             condition=IfCondition(arg('enable_vio')),
             parameters=[{'base_frame': 'base_link', 'rig_frame': 'camera_link',
                          'odom_frame': 'odom', 'publish_tf': True,
                          'initial_x': 0.0, 'initial_y': 0.0, 'initial_yaw': 0.0}]),
        Node(package='humanoid_localization', executable='field_localizer', output='screen',
             condition=IfCondition(arg('enable_field_loc')),
             parameters=[{'initial_mode': arg('field_loc_init'),
                          'initial_x': -2.0, 'initial_y': 0.0, 'initial_yaw': 0.0,
                          'base_frame': 'base_link',
                          'base_yaw_offset': 0.0,
                          'base_height_m': 0.63}]),
        Node(package='humanoid_ball_chase', executable='ball_chase_vision', output='screen',
             condition=UnlessCondition(arg('use_bt')), parameters=vision_params),
        Node(package='humanoid_ball_chase', executable='ball_chase_vision', output='screen',
             condition=IfCondition(arg('use_bt')), parameters=vision_params,
             remappings=[('/ball_chase/cmd_vel', '/ball_chase/legacy_cmd_vel'),
                         ('/walk/kick', '/ball_chase/legacy_kick')]),
        Node(package='humanoid_task_bt', executable='task_bt_node', name='task_bt_node',
             condition=IfCondition(arg('use_bt')), output='screen', parameters=[{
                 'cmd_vel_topic': '/ball_chase/cmd_vel',
                 # Never /head/servo_target_rad directly: the yaw tracker forwards this
                 # angle only while it has no fresh target (bt_head_search:=true).
                 'head_yaw_topic': '/task_bt/head_yaw_rad',
                 'walk_kick_topic': '/walk/kick',
                 'publish_walk_kick': ParameterValue(arg('kick'), value_type=bool),
                 'publish_mode_requests': False,
                 'require_mode_manager': ParameterValue(arg('mode_manager'), value_type=bool),
                 'kick_enabled': ParameterValue(arg('kick'), value_type=bool),
                 'has_goal': ParameterValue(arg('shoot'), value_type=bool),
                 'goal_frame': ParameterValue(arg('shoot_goal_frame'), value_type=str),
                 'goal_x_m': ParameterValue(arg('shoot_goal_x_m'), value_type=float),
                 'goal_y_m': ParameterValue(arg('shoot_goal_y_m'), value_type=float),
                 'allow_test_override': False,
             }]),
        Node(package='humanoid_task_bt', executable='bt_web_monitor', name='bt_web_monitor',
             condition=IfCondition(PythonExpression([
                 "'", arg('use_bt'), "' == 'true' and '", arg('bt_web'), "' == 'true'"])),
             output='screen', parameters=[{
                 'host': '127.0.0.1',
                 'port': ParameterValue(arg('bt_web_port'), value_type=int)}]),
        Node(package='humanoid_ball_chase', executable='ball_chase_astar',
             condition=IfCondition(arg('enable_astar')), output='screen',
             parameters=[{'odom_topic': PythonExpression([
                 "'/localization/odom' if '", arg('enable_vio'), "' == 'true' else '/odom'"])}]),
        Node(package='humanoid_localization', executable='leg_odometry', output='screen',
             condition=IfCondition(arg('enable_leg_odometry')),
             parameters=[{'base_forward_axis': 'positive_y', 'odom_topic': '/odom'}]),
        Node(package='humanoid_vision', executable='track_node', name='pitch_tracker',
             condition=IfCondition(arg('enable_pitch_tracking')), output='screen', parameters=[{
                 'axis': 'pitch', 'command_topic': '/head/tilt_target_rad',
                 'target_topic': head_target, 'direction': 1.0, 'initial_angle_rad': 0.0,
                 'target_timeout_s': ParameterValue(arg('vision_target_timeout_s'), value_type=float),
                 'max_speed_rad_s': 0.3, 'max_accel_rad_s2': 0.6,
             }]),
    ])

    return LaunchDescription(
        [DeclareLaunchArgument(name, default_value=value) for name, value in robot_defaults]
        + [DeclareLaunchArgument(name, default_value=value) for name, value in perception_defaults]
        + [DeclareLaunchArgument(name, default_value=PathJoinSubstitution(parts))
           for name, parts in paths]
        + [SetEnvironmentVariable('ROS_DOMAIN_ID', arg('ros_domain_id')),
           SetEnvironmentVariable('ROS_LOCALHOST_ONLY', arg('localhost_only')),
           SetEnvironmentVariable('OPENBLAS_NUM_THREADS', arg('blas_threads')),
           OpaqueFunction(function=app_pinning), robot_launch, perception])
