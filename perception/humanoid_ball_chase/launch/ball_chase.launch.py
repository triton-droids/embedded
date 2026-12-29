"""Physical-robot ball perception, world model, task BT and pursuit planning."""
import os
from pathlib import Path
import yaml

from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, GroupAction, IncludeLaunchDescription,
                            OpaqueFunction, SetEnvironmentVariable, SetLaunchConfiguration)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import (EnvironmentVariable, LaunchConfiguration,
                                  PathJoinSubstitution, PythonExpression)
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


ROBOT_FORWARD = (
    'log_level', 'platform', 'booster_dry_run', 'booster_sdk_backend',
    'booster_network_interface', 'booster_use_soccer_mode', 'booster_estop_mode',
    'booster_require_estop_mode', 'booster_caps_file', 'booster_restamp_imu',
    'booster_topic_prefix', 'booster_imu_topic', 'booster_odom_topic', 'booster_safety_config_file', 'enable_safety',
    'booster_odom_tf_max_rate_hz', 'booster_head_only', 'booster_camera_pitch_up_deg',
    'robot', 'motor_config_file', 'safety_config_file', 'model_path',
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
    'head_state_source', 'head_fallback_topic', 'head_vor_gain',
    'head_min_angle_rad', 'head_max_angle_rad',
    'head_max_speed_rad_s', 'head_max_accel_rad_s2',
    'ros_domain_id', 'localhost_only', 'blas_threads')


def app_pinning(context):
    if LaunchConfiguration('cpu_pinning').perform(context).lower() != 'true':
        return []
    return [SetLaunchConfiguration(
        'launch-prefix', f"taskset -c {LaunchConfiguration('app_cpus').perform(context)}")]


def _resolve_stvl_backend(requested: str) -> str:
    """Select nav2 STVL when installed, otherwise fall back to the Python voxel node."""
    mode = requested.strip().lower()
    if mode in ('nav2', 'python', 'external'):
        return mode
    if mode != 'auto':
        raise ValueError(f'stvl_backend must be auto, nav2, python or external, got {requested!r}')
    try:
        get_package_share_directory('nav2_costmap_2d')
        get_package_share_directory('spatio_temporal_voxel_layer')
        return 'nav2'
    except PackageNotFoundError:
        return 'python'


def _resolve_avoidance_backend(requested: str) -> str:
    """Select the C++ obstacle backend when installed, with Python fallback."""
    mode = requested.strip().lower()
    if mode in ('cpp', 'python'):
        return mode
    if mode != 'auto':
        raise ValueError(
            f'avoidance_backend must be auto, cpp or python, got {requested!r}')
    try:
        get_package_share_directory('humanoid_obstacle_cpp')
        return 'cpp'
    except PackageNotFoundError:
        return 'python'


def _resolve_localization_backend(requested: str) -> str:
    """Select the C++ localization backend when installed, with Python fallback."""
    mode = requested.strip().lower()
    if mode in ('cpp', 'python'):
        return mode
    if mode != 'auto':
        raise ValueError(
            f'localization_backend must be auto, cpp or python, got {requested!r}')
    try:
        get_package_share_directory('humanoid_localization_cpp')
        return 'cpp'
    except PackageNotFoundError:
        return 'python'


def _build_localization_actions(context):
    """Start vio_localizer and/or leg_odometry using the selected localization backend."""
    platform = LaunchConfiguration('platform').perform(context).strip().lower()
    enable_vio = LaunchConfiguration('enable_vio').perform(context).strip().lower() == 'true'
    enable_leg = (
        LaunchConfiguration('enable_leg_odometry').perform(context).strip().lower() == 'true'
        and platform == 'triton'
    )
    if not enable_vio and not enable_leg:
        return []
    backend = _resolve_localization_backend(
        LaunchConfiguration('localization_backend').perform(context))
    pkg = 'humanoid_localization_cpp' if backend == 'cpp' else 'humanoid_localization'
    actions = []
    if enable_vio:
        attitude_source = LaunchConfiguration('vio_attitude_source').perform(context).strip().lower()
        if attitude_source not in ('imu', 'vo'):
            raise ValueError(
                f'vio_attitude_source must be imu or vo, got {attitude_source!r}')
        rig_frame = LaunchConfiguration('vio_rig_frame').perform(context).strip() or 'camera_link'
        vo_topic = (
            LaunchConfiguration('vio_vo_topic').perform(context).strip()
            or '/visual_slam/tracking/odometry'
        )
        actions.append(Node(
            package=pkg, executable='vio_localizer', output='screen',
            parameters=[{'base_frame': 'base_link', 'rig_frame': rig_frame,
                         'odom_frame': 'odom', 'attitude_source': attitude_source,
                         'vo_topic': vo_topic, 'publish_tf': True,
                         'initial_x': 0.0, 'initial_y': 0.0, 'initial_yaw': 0.0}]))
    if enable_leg:
        actions.append(Node(
            package=pkg, executable='leg_odometry', output='screen',
            parameters=[{'base_forward_axis': 'positive_y', 'odom_topic': '/odom'}]))
    return actions


def _stvl_config_path() -> str:
    try:
        share = get_package_share_directory('humanoid_ball_chase')
        installed = os.path.join(share, 'config', 'stvl_local_costmap.yaml')
        if os.path.exists(installed):
            return installed
    except PackageNotFoundError:
        pass
    return os.path.normpath(os.path.join(
        os.path.dirname(os.path.realpath(__file__)), '..', 'config', 'stvl_local_costmap.yaml'))


def _obstacle_camera_params(context):
    """Camera topics the profile sets for vision; unset ones keep the nodes' RealSense defaults."""
    topics = {name: LaunchConfiguration(f'vision_{name}').perform(context).strip()
              for name in ('depth_topic', 'camera_info_topic', 'depth_camera_info_topic')}
    return {name: topic for name, topic in topics.items() if topic}


def _build_depth_obstacle_actions(context):
    """Start depth ball-mask preprocessing and (when selected) local Nav2 STVL."""
    avoidance = LaunchConfiguration('avoidance').perform(context).strip().lower()
    if avoidance not in ('b', 'stvl'):
        return []
    backend = _resolve_stvl_backend(LaunchConfiguration('stvl_backend').perform(context))
    avoidance_backend = _resolve_avoidance_backend(
        LaunchConfiguration('avoidance_backend').perform(context))
    depth_package = ('humanoid_obstacle_cpp' if avoidance_backend == 'cpp'
                     else 'humanoid_ball_chase')
    depth_executable = ('depth_obstacle_node' if avoidance_backend == 'cpp'
                        else 'ball_chase_depth_obstacles')
    actions = [
        Node(
            package=depth_package,
            executable=depth_executable,
            output='screen',
            parameters=[{
                'odom_frame': 'odom',
                'base_frame': 'base_footprint',
                'align_depth': LaunchConfiguration('align_depth').perform(context).strip().lower() == 'true',
                'publish_cloud': backend != 'python',
                'publish_local_costmap': backend == 'python',
                **_obstacle_camera_params(context),
            }],
        )
    ]
    if backend == 'nav2':
        actions.extend([
            Node(
                package='nav2_costmap_2d',
                executable='nav2_costmap_2d',
                name='local_costmap',
                namespace='local_costmap',
                output='screen',
                parameters=[_stvl_config_path(), {'use_sim_time': False}],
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


def _build_avoidance_actions(context):
    """Start the selected final avoidance backend whenever avoidance is enabled."""
    avoidance = LaunchConfiguration('avoidance').perform(context).strip().lower()
    if avoidance == 'off':
        return []
    backend = _resolve_avoidance_backend(
        LaunchConfiguration('avoidance_backend').perform(context))
    return [Node(
        package='humanoid_obstacle_cpp' if backend == 'cpp' else 'humanoid_ball_chase',
        executable='avoidance_node' if backend == 'cpp' else 'ball_chase_avoidance',
        output='screen',
        parameters=[{
            'mode': LaunchConfiguration('avoidance'),
            'odom_topic': '/odom',
            'odom_frame': 'odom',
            'align_depth': LaunchConfiguration('align_depth').perform(context).strip().lower() == 'true',
            **_obstacle_camera_params(context),
        }],
    )]

def _resolve_auto_flag(requested: str, platform: str) -> bool:
    """Resolve 'auto' to True for non-Triton platforms, False for Triton (legacy unchanged)."""
    mode = requested.strip().lower()
    if mode in ('true', '1'):
        return True
    if mode in ('false', '0'):
        return False
    if mode == 'auto':
        return platform != 'triton'
    raise ValueError(f'Expected auto, true or false, got {requested!r}')


def _load_platform_head_caps(platform: str) -> dict:
    """Read head yaw/pitch limits from platform_caps YAML without importing platform packages.

    The Booster manifests ship with ``booster_sdk_client`` (triton-droids/robocup-simulations,
    ``booster/ros/``), installed under its share directory. Without it, the gaze limits fall back
    to the defaults in ``_build_platform_interface_actions``.
    """
    if platform not in ('booster_k1', 'booster_t1'):
        return {}
    suffix = 'k1' if platform == 'booster_k1' else 't1'
    filename = f'platform_caps_{suffix}.yaml'
    candidates = []
    try:
        candidates.append(
            Path(get_package_share_directory('booster_sdk_client')) / 'caps' / filename
        )
    except PackageNotFoundError:
        pass
    for path in candidates:
        if path.is_file():
            try:
                data = yaml.safe_load(path.read_text(encoding='utf-8'))
                if isinstance(data, dict) and isinstance(data.get('head'), dict):
                    return data['head']
            except Exception:
                return {}
    return {}


def _build_platform_interface_actions(context):
    """Start generic GazeTrackerNode (P0) and ActionMuxNode (P1) when enabled.

    Default 'auto' enables both for non-Triton platforms (e.g. booster_k1 / booster_t1)
    while leaving default platform:=triton 100% unchanged (legacy track_node + direct topics).
    """
    platform = LaunchConfiguration('platform').perform(context).strip().lower()
    gaze_enabled = _resolve_auto_flag(
        LaunchConfiguration('enable_gaze_tracking').perform(context), platform)
    mux_enabled = _resolve_auto_flag(
        LaunchConfiguration('enable_platform_mux').perform(context), platform)
    if not gaze_enabled and not mux_enabled:
        return []

    world_model = LaunchConfiguration('world_model').perform(context).strip().lower() == 'true'
    use_bt = LaunchConfiguration('use_bt').perform(context).strip().lower() == 'true'
    bt_head_search = LaunchConfiguration('bt_head_search').perform(context).strip().lower() == 'true'

    raw_target = LaunchConfiguration('head_target_topic').perform(context).strip()
    target_topic = raw_target if raw_target else (
        '/ball_chase/head_target' if world_model else '/vision/target_center')
    raw_fallback = LaunchConfiguration('head_fallback_topic').perform(context).strip()
    fallback_topic = raw_fallback if raw_fallback else (
        '/task_bt/head_yaw_rad' if (use_bt and bt_head_search) else '')

    head_caps = _load_platform_head_caps(platform)
    yaw_min = float(LaunchConfiguration('head_min_angle_rad').perform(context))
    yaw_max = float(LaunchConfiguration('head_max_angle_rad').perform(context))
    pitch_min = float(LaunchConfiguration('head_pitch_min_rad').perform(context))
    pitch_max = float(LaunchConfiguration('head_pitch_max_rad').perform(context))
    if platform != 'triton' and head_caps:
        if head_caps.get('yaw_min_rad') is not None:
            yaw_min = max(yaw_min, float(head_caps['yaw_min_rad']))
        if head_caps.get('yaw_max_rad') is not None:
            yaw_max = min(yaw_max, float(head_caps['yaw_max_rad']))
        if head_caps.get('pitch_min_rad') is not None:
            pitch_min = float(head_caps['pitch_min_rad'])
        if head_caps.get('pitch_max_rad') is not None:
            pitch_max = float(head_caps['pitch_max_rad'])

    actions = []
    if gaze_enabled:
        gaze_imu_topic = '/imu/data_raw' if platform == 'triton' else '/imu/data'
        gaze_cam_info = (
            LaunchConfiguration('gaze_camera_info_topic').perform(context).strip()
            or LaunchConfiguration('vision_camera_info_topic').perform(context).strip()
        )
        gaze_params = {
            'target_topic': target_topic,
            'fallback_yaw_topic': fallback_topic,
            'imu_topic': gaze_imu_topic,
            'gaze_topic': '/platform/gaze_target',
            'allow_off_image': world_model,
            'enable_pitch': True,
            'kp_yaw': float(LaunchConfiguration('gaze_kp_yaw').perform(context)),
            'kp_pitch': float(LaunchConfiguration('gaze_kp_pitch').perform(context)),
            'delay_compensation_s': float(
                LaunchConfiguration('gaze_delay_compensation_s').perform(context)),
            'target_timeout_s': float(LaunchConfiguration('vision_target_timeout_s').perform(context)),
            'vor_yaw_gain': float(LaunchConfiguration('head_vor_gain').perform(context)),
            'vor_pitch_gain': float(LaunchConfiguration('head_pitch_vor_gain').perform(context)),
            'yaw_min_rad': yaw_min,
            'yaw_max_rad': yaw_max,
            'pitch_min_rad': pitch_min,
            'pitch_max_rad': pitch_max,
            'max_yaw_speed_rad_s': float(LaunchConfiguration('head_max_speed_rad_s').perform(context)),
            'max_yaw_accel_rad_s2': float(LaunchConfiguration('head_max_accel_rad_s2').perform(context)),
            'max_pitch_speed_rad_s': float(LaunchConfiguration('head_pitch_max_speed_rad_s').perform(context)),
            'max_pitch_accel_rad_s2': float(LaunchConfiguration('head_pitch_max_accel_rad_s2').perform(context)),
        }
        if gaze_cam_info:
            gaze_params['camera_info_topic'] = gaze_cam_info
        actions.append(Node(
            package='humanoid_vision',
            executable='gaze_tracker_node',
            name='gaze_tracker_node',
            output='screen',
            parameters=[gaze_params],
        ))
    if mux_enabled:
        actions.append(Node(
            package='humanoid_bringup',
            executable='action_mux_node',
            name='action_mux_node',
            output='screen',
            parameters=[{
                'cmd_vel_topic': '/ball_chase/cmd_vel',
                'gaze_topic': '/platform/gaze_target',
                'head_yaw_fallback_topic': fallback_topic,
                'walk_kick_topic': '/walk/kick',
                # A live mode manager decides which requests reach the platform; in dry run the
                # operator's requests still go straight to the mux.
                'mode_request_topic': ('/platform/mode_request' if _mode_manager_live(context)
                                       else '/mode_manager/request'),
                'estop_topic': '/safety/estop',
                'require_estop_signal': LaunchConfiguration('enable_safety').perform(context).strip().lower() == 'true',
                # booster_estop_mode kPrepare holds the robot up; damping it here would drop it.
                'estop_damping': ('on_fall' if LaunchConfiguration('booster_estop_mode').perform(context)
                                  .strip() == 'kPrepare' else 'always'),
                'output_topic': '/platform/high_level_action',
            }],
        ))
    return actions


def _mode_manager_live(context):
    """Whether humanoid_mode_manager executes its actions on a platform behind action_mux_node."""
    value = lambda name: LaunchConfiguration(name).perform(context).strip().lower()  # noqa: E731
    return (value('platform') != 'triton' and value('mode_manager') == 'true'
            and value('mode_manager_dry_run') == 'false')


def _build_vision_actions(context, vision_params):
    platform = LaunchConfiguration('platform').perform(context).strip().lower()
    package = LaunchConfiguration('vision_package').perform(context)
    if package == 'booster_k1_vision' or (platform == 'booster_k1' and package == 'auto'):
        try:
            share = get_package_share_directory('booster_k1_vision')
        except PackageNotFoundError:
            if package != 'auto':
                raise
        else:
            params = LaunchConfiguration('vision_params_file').perform(context).strip()
            if not params:
                params_path = str(Path(share) / 'config' / 'k1_vision_lab_int8.yaml')
            elif '/' not in params and not Path(params).is_file():
                params_path = str(Path(share) / 'config' / params)
            else:
                params_path = params
            return [IncludeLaunchDescription(
                PythonLaunchDescriptionSource(str(Path(share) / 'launch' / 'k1_vision.launch.py')),
                launch_arguments={
                    'params_file': params_path,
                    'enable_gaze_tracking': 'false',
                }.items())]

    remappings = []
    if IfCondition(LaunchConfiguration('use_bt')).evaluate(context):
        remappings = [('/ball_chase/cmd_vel', '/ball_chase/legacy_cmd_vel'),
                      ('/walk/kick', '/ball_chase/legacy_kick')]
    elif LaunchConfiguration('avoidance').perform(context) != 'off':
        remappings = [('/ball_chase/cmd_vel', '/ball_chase/cmd_vel_direct')]
    return [Node(package='humanoid_ball_chase', executable='ball_chase_vision', output='screen',
                 parameters=vision_params, remappings=remappings)]


def generate_launch_description():
    arg = LaunchConfiguration
    head_target = PythonExpression([
        "'/ball_chase/head_target' if '", arg('world_model'),
        "' == 'true' else '/vision/target_center'"])
    vision_params = [{
        'target_timeout_s': ParameterValue(arg('vision_target_timeout_s'), value_type=float),
        'model_path': ParameterValue(arg('vision_model_path'), value_type=str),
        'confidence': ParameterValue(arg('vision_confidence'), value_type=float),
        'tracker.confirm_window': ParameterValue(arg('vision_confirm_window_s'), value_type=float),
        'odom_tf_max_lag_s': ParameterValue(arg('vision_odom_tf_max_lag_s'), value_type=float),
        'sensor_thread': ParameterValue(arg('vision_sensor_thread'), value_type=bool),
        'near_model_path': ParameterValue(arg('vision_near_model_path'), value_type=str),
        'max_detection_rate_hz': ParameterValue(arg('vision_max_rate_hz'), value_type=float),
        'tf_ignored_frames': ParameterValue(arg('vision_tf_ignored_frames'), value_type=str),
        'tracker.tentative_timeout': ParameterValue(arg('vision_tentative_timeout_s'), value_type=float),
        'device': ParameterValue(arg('vision_device'), value_type=str),
        'detector': ParameterValue(arg('vision_detector'), value_type=str),
        'target_class_id': ParameterValue(arg('vision_target_class'), value_type=int),
        'align_depth': ParameterValue(arg('align_depth'), value_type=bool),
        'require_depth': ParameterValue(arg('vision_require_depth'), value_type=bool),
        'restamp_image_to_local_clock': ParameterValue(arg('vision_restamp_image'), value_type=bool),
        'rgb_topic': ParameterValue(arg('vision_rgb_topic'), value_type=str),
        'depth_topic': ParameterValue(arg('vision_depth_topic'), value_type=str),
        'camera_info_topic': ParameterValue(arg('vision_camera_info_topic'), value_type=str),
        'depth_camera_info_topic': ParameterValue(arg('vision_depth_camera_info_topic'), value_type=str),
        'extrinsics_topic': ParameterValue(arg('vision_extrinsics_topic'), value_type=str),
        'ball_diameter_m': ParameterValue(arg('vision_ball_diameter_m'), value_type=float),
        'ball_radius': ParameterValue(arg('vision_ball_radius_m'), value_type=float),
        'mono_box_scale': ParameterValue(arg('vision_box_scale'), value_type=float),
        'world_model': ParameterValue(arg('world_model'), value_type=bool),
        'kick': ParameterValue(arg('kick'), value_type=bool),
        'shoot': ParameterValue(arg('shoot'), value_type=bool),
        'shoot_goal_frame': ParameterValue(arg('shoot_goal_frame'), value_type=str),
        'shoot_goal_x_m': ParameterValue(arg('shoot_goal_x_m'), value_type=float),
        'shoot_goal_y_m': ParameterValue(arg('shoot_goal_y_m'), value_type=float),
    }]

    robot_defaults = [
        ('log_level', 'warn'), ('platform', 'triton'), ('booster_dry_run', 'true'),
        ('booster_sdk_backend', 'auto'), ('booster_network_interface', ''),
        ('booster_use_soccer_mode', 'false'), ('booster_estop_mode', 'kDamping'),
        ('booster_require_estop_mode', 'auto'), ('booster_caps_file', ''),
        ('booster_restamp_imu', 'false'), ('booster_topic_prefix', ''),
        ('booster_imu_topic', 'rt/imu/data'),
        ('booster_odom_tf_max_rate_hz', '0.0'), ('booster_head_only', 'false'),
        ('booster_camera_pitch_up_deg', '0.0'),
        ('booster_odom_topic', 'rt/odom'), ('booster_safety_config_file', ''),
        ('enable_safety', 'true'),
        ('robot', 'legs'), ('motor_config_file', ''), ('model_path', ''), ('model_paths', '[]'),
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
        ('head_vor_gain', '0.8'),
        ('head_min_angle_rad', '-1.65'), ('head_max_angle_rad', '1.65'),
        ('head_max_speed_rad_s', '1.2'), ('head_max_accel_rad_s2', '3.0'),
        ('localhost_only', '1'),
    ]
    perception_defaults = [
        ('start_robot_stack', 'true'),
        ('ros_domain_id', EnvironmentVariable('ROS_DOMAIN_ID', default_value='0')),
        ('blas_threads', EnvironmentVariable('OPENBLAS_NUM_THREADS', default_value='1')),
        ('enable_astar', 'false'), ('enable_field_loc', 'false'),
        ('field_loc_init', 'pose'), ('enable_vio', 'false'),
        ('vio_attitude_source', 'imu'), ('vio_rig_frame', 'camera_link'),
        ('vio_vo_topic', '/visual_slam/tracking/odometry'),
        ('enable_leg_odometry', 'true'), ('enable_pitch_tracking', 'true'),
        ('shoot', 'false'), ('shoot_goal_frame', 'world'),
        ('shoot_goal_x_m', '0.35'), ('shoot_goal_y_m', '1.8'), ('kick', 'false'), ('kick_walk_in', 'false'),
        ('vision_params_file', ''), ('enable_game_compliance', 'false'),
        ('vision_target_timeout_s', '1.0'), ('vision_detector', 'football_yolo'),
        ('vision_target_class', '0'), ('vision_device', 'gpu'),
        ('vision_model_path', ''), ('vision_confidence', '0.30'), ('align_depth', 'false'),
        ('vision_confirm_window_s', '0.6'), ('vision_tentative_timeout_s', '0.4'),
        ('vision_odom_tf_max_lag_s', '0.0'),
        ('vision_near_model_path', ''), ('vision_max_rate_hz', '0.0'),
        ('vision_sensor_thread', 'false'), ('vision_tf_ignored_frames', ''),
        ('vision_require_depth', 'true'), ('vision_restamp_image', 'false'),
        ('vision_rgb_topic', ''), ('vision_depth_topic', ''),
        ('vision_camera_info_topic', ''), ('vision_depth_camera_info_topic', ''),
        ('vision_extrinsics_topic', '/camera/camera/extrinsics/depth_to_color'),
        ('vision_ball_diameter_m', '0.19'), ('vision_ball_radius_m', '0.095'),
        ('vision_box_scale', '1.0'),
        ('world_model', 'true'), ('use_bt', 'true'),
        ('bt_web', 'false'), ('bt_web_port', '8082'), ('bt_head_search', 'true'),
        ('head_pitch_vor_gain', '0.25'),
        ('head_pitch_min_rad', '-1.00'), ('head_pitch_max_rad', '0.75'),
        ('head_pitch_max_speed_rad_s', '0.6'), ('head_pitch_max_accel_rad_s2', '1.5'),
        ('gaze_camera_info_topic', ''), ('gaze_delay_compensation_s', '-1.0'), ('gaze_kp_yaw', '1.0'), ('gaze_kp_pitch', '1.0'),
        ('field_base_height_m', ''),
    ]
    paths = [
        ('safety_config_file', [FindPackageShare('humanoid_safety'), 'config', 'safety.yaml']),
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
    robot_args['head_allow_off_image'] = arg('world_model')
    robot_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([
            FindPackageShare('humanoid_bringup'), 'launch', 'robot.launch.py'])),
        condition=IfCondition(arg('start_robot_stack')),
        launch_arguments=robot_args.items())

    perception = GroupAction(actions=[
        OpaqueFunction(function=_build_localization_actions),
        Node(package='humanoid_localization', executable='field_localizer', output='screen',
             condition=IfCondition(arg('enable_field_loc')),
             parameters=[{'initial_mode': arg('field_loc_init'),
                          'initial_x': -2.0, 'initial_y': 0.0, 'initial_yaw': 0.0,
                          'odom_topic': PythonExpression([
                              "'/localization/odom' if '", arg('enable_vio'), "' == 'true' else '/odom'"
                          ]),
                          'odom_frame': PythonExpression([
                              "'world' if '", arg('enable_vio'), "' == 'true' else 'odom'"
                          ]),
                          'depth_topic': arg('vision_depth_topic'),
                          'camera_info_topic': PythonExpression([
                              "'", arg('vision_camera_info_topic'), "' if '",
                              arg('vision_camera_info_topic'), "' != '' else '/camera/camera/color/camera_info'"
                          ]),
                          'depth_camera_info_topic': PythonExpression([
                              "'", arg('vision_depth_camera_info_topic'), "' if '",
                              arg('vision_depth_camera_info_topic'), "' != '' else '/camera/camera/depth/camera_info'"
                          ]),
                          'base_frame': 'base_link',
                          'base_yaw_offset': 0.0,
                          'base_height_m': ParameterValue(PythonExpression([
                              "float('", arg('field_base_height_m'), "') if '", arg('field_base_height_m'),
                              "' != '' else (0.50 if '", arg('platform'), "' == 'booster_k1' else "
                              "(0.65 if '", arg('platform'), "' == 'booster_t1' else 0.63))"
                          ]), value_type=float),
                          'align_depth': ParameterValue(arg('align_depth'), value_type=bool)}]),
        OpaqueFunction(function=_build_vision_actions, kwargs={'vision_params': vision_params}),
        Node(package='humanoid_robocup_game', executable='robocup_game_node', output='screen',
             condition=IfCondition(arg('enable_game_compliance'))),
        Node(package='humanoid_task_bt', executable='task_bt_node', name='task_bt_node',
             condition=IfCondition(arg('use_bt')), output='screen', parameters=[{
                 'cmd_vel_topic': PythonExpression([
                     "'/ball_chase/cmd_vel_direct' if '", arg('avoidance'), "' != 'off' else '/ball_chase/cmd_vel'"
                 ]),
                 # Never /head/servo_target_rad directly: the yaw tracker forwards this
                 # angle only while it has no fresh target (bt_head_search:=true).
                 'head_yaw_topic': '/task_bt/head_yaw_rad',
                 'walk_kick_topic': '/walk/kick',
                 'publish_walk_kick': ParameterValue(arg('kick'), value_type=bool),
                 # Kicks go through a live mode manager on platforms that kick by themselves.
                 'publish_mode_requests': ParameterValue(PythonExpression([
                     "'", arg('platform'), "' != 'triton' and '", arg('kick'), "'.lower() == 'true' and '",
                     arg('mode_manager'), "'.lower() == 'true' and '",
                     arg('mode_manager_dry_run'), "'.lower() == 'false'"]), value_type=bool),
                 'require_mode_manager': ParameterValue(arg('mode_manager'), value_type=bool),
                 'kick_enabled': ParameterValue(arg('kick'), value_type=bool),
                 # booster_deploy's kick walks to the ball by itself, for up to 5 s in all.
                 'kick_walk_in': ParameterValue(arg('kick_walk_in'), value_type=bool),
                 'kick_cooldown_s': ParameterValue(PythonExpression([
                     "4.0 if '", arg('kick_walk_in'), "'.lower() == 'true' else 1.0"]), value_type=float),
                 'has_goal': ParameterValue(arg('shoot'), value_type=bool),
                 'goal_frame': ParameterValue(arg('shoot_goal_frame'), value_type=str),
                 'goal_x_m': ParameterValue(arg('shoot_goal_x_m'), value_type=float),
                 'goal_y_m': ParameterValue(arg('shoot_goal_y_m'), value_type=float),
                 'allow_test_override': False,
             }]),
        OpaqueFunction(function=_build_depth_obstacle_actions),
        # Local avoidance stays in REP-105 odom (shared with vision_node,
        # ball_chase_depth_obstacles and Nav2 STVL) so it never depends on a
        # world -> odom transform even when enable_vio:=true.
        OpaqueFunction(function=_build_avoidance_actions),
        OpaqueFunction(function=_build_platform_interface_actions),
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
        Node(package='humanoid_vision', executable='track_node', name='pitch_tracker',
             condition=IfCondition(PythonExpression([
                 "'", arg('enable_pitch_tracking'), "' == 'true' and '", arg('platform'), "' == 'triton'"
             ])), output='screen', parameters=[{
                 'axis': 'pitch', 'command_topic': '/head/tilt_target_rad',
                 'target_topic': head_target, 'direction': 1.0, 'initial_angle_rad': 0.0,
                 'min_angle_rad': ParameterValue(arg('head_pitch_min_rad'), value_type=float),
                 'max_angle_rad': ParameterValue(arg('head_pitch_max_rad'), value_type=float),
                 'allow_off_image': ParameterValue(arg('world_model'), value_type=bool),
                 'vor_gain': ParameterValue(arg('head_pitch_vor_gain'), value_type=float),
                 'vor_axis': 'x', 'vor_sign': 1.0,
                 'yaw_angle_topic': '/head/servo_target_rad',
                 'target_timeout_s': ParameterValue(arg('vision_target_timeout_s'), value_type=float),
                 'max_speed_rad_s': ParameterValue(arg('head_pitch_max_speed_rad_s'), value_type=float),
                 'max_accel_rad_s2': ParameterValue(arg('head_pitch_max_accel_rad_s2'), value_type=float),
             }]),
    ])

    return LaunchDescription(
        [DeclareLaunchArgument(name, default_value=value) for name, value in robot_defaults]
        + [DeclareLaunchArgument(name, default_value=value) for name, value in perception_defaults]
        + [DeclareLaunchArgument(
               'vision_package', default_value='auto',
               choices=['auto', 'humanoid_ball_chase', 'booster_k1_vision']),
           DeclareLaunchArgument(
               'avoidance', default_value='off',
               choices=['off', 'A', 'B', 'stvl'],
               description='Robot obstacle avoidance mode: off (legacy), A (YOLO tracks), '
                           'B (recommended: YOLO + STVL + ball mask), or stvl (depth STVL + ball mask)'),
           DeclareLaunchArgument(
               'avoidance_backend', default_value='auto',
               choices=['auto', 'cpp', 'python'],
               description='Obstacle processing backend: auto picks C++ when installed, '
                           'otherwise Python'),
           DeclareLaunchArgument(
               'localization_backend', default_value='auto',
               choices=['auto', 'cpp', 'python'],
               description='VIO and leg odometry backend: auto picks C++ when installed, '
                           'otherwise Python'),
           DeclareLaunchArgument(
               'stvl_backend', default_value='auto',
               choices=['auto', 'nav2', 'python', 'external'],
               description='With avoidance:=B|stvl: auto picks nav2 STVL if installed else '
                           'python voxel fallback; external assumes a perception container runs Nav2 STVL'),
           DeclareLaunchArgument(
               'enable_gaze_tracking', default_value='auto',
               choices=['auto', 'true', 'false'],
               description='Start generic 2-axis gaze_tracker_node (/platform/gaze_target): '
                           'auto enables on non-Triton platforms and keeps Triton legacy track_node unchanged'),
           DeclareLaunchArgument(
               'enable_platform_mux', default_value='auto',
               choices=['auto', 'true', 'false'],
               description='Start generic action_mux_node (/platform/high_level_action): '
                           'auto enables on non-Triton platforms and keeps Triton legacy topics unchanged')]
        + [DeclareLaunchArgument(name, default_value=PathJoinSubstitution(parts))
           for name, parts in paths]
        + [SetEnvironmentVariable('ROS_DOMAIN_ID', arg('ros_domain_id')),
           SetEnvironmentVariable('ROS_LOCALHOST_ONLY', arg('localhost_only')),
           SetEnvironmentVariable('OPENBLAS_NUM_THREADS', arg('blas_threads')),
           OpaqueFunction(function=app_pinning), robot_launch, perception])
