"""Camera/ball pursuit integration.

controller:=policy (default): the bundled tracking policy does not consume
velocity commands. controller:=model_walk: the model-based walking controller
follows /ball_chase/cmd_vel (forward speed and yaw rate, converted per step).
"""
import os

from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, GroupAction, IncludeLaunchDescription,
                            OpaqueFunction, SetEnvironmentVariable)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node, SetParameter
from launch_ros.substitutions import FindPackageShare
from launch_ros.parameter_descriptions import ParameterValue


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


def _build_depth_obstacle_actions(context):
    """Start depth ball-mask preprocessing and (when selected) local Nav2 STVL."""
    avoidance = LaunchConfiguration('avoidance').perform(context).strip().lower()
    role = LaunchConfiguration('role').perform(context).strip().lower()
    if role in ('sim', 'sim_control') or avoidance not in ('b', 'stvl'):
        return []
    backend = _resolve_stvl_backend(LaunchConfiguration('stvl_backend').perform(context))
    sim_time = LaunchConfiguration('sim_time').perform(context).strip().lower() == 'true'
    actions = [
        Node(
            package='humanoid_ball_chase',
            executable='ball_chase_depth_obstacles',
            output='screen',
            parameters=[{
                'odom_frame': 'odom',
                'base_frame': 'base_footprint',
                'publish_cloud': backend != 'python',
                'publish_local_costmap': backend == 'python',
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
                parameters=[_stvl_config_path(), {'use_sim_time': sim_time}],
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
    arg = LaunchConfiguration
    # With the world model the head follows the detection when seen and the prediction while coasting.
    head_target = PythonExpression(["'/ball_chase/head_target' if '", arg('world_model'),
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
        # Measured in this scene (2026-11-10): the MuJoCo ball's speed decays at
        # ~0.06/s, far less than turf (~0.4/s, the tracker default).
        'tracker.friction': 0.06,
    }]
    return LaunchDescription([
        DeclareLaunchArgument('use_viewer', default_value='true'),
        DeclareLaunchArgument('robot', default_value='legs',
                              choices=['legs', 'full_body', 'full_body_arms'],
                              description='Robot MJCF model forwarded to sim.launch.py'),
        DeclareLaunchArgument('controller', default_value='policy',
                              description='policy (no pursuit locomotion) or model_walk (follows /ball_chase/cmd_vel)'),
        DeclareLaunchArgument('auto_start', default_value='false',
                              description='Run bundled reference motion; does not enable velocity pursuit'),
        DeclareLaunchArgument('pd_profile', default_value='tuned',
                              description='Policy/C++ PD settings passed to sim.launch.py: tuned or original'),
        DeclareLaunchArgument('ros_domain_id', default_value='61'),
        DeclareLaunchArgument('web_port', default_value='8081'),
        DeclareLaunchArgument('dds_tuning', default_value='on',
                              description='Bound Fast DDS publication blocking in simulation'),
        DeclareLaunchArgument('imu_split', default_value='true',
                              description='Publish body IMU from a separate process'),
        DeclareLaunchArgument('enable_astar', default_value='false',
                              description='Plan paths from external OccupancyGrid and PoseStamped goals'),
        DeclareLaunchArgument('avoidance', default_value='off',
                              choices=['off', 'A', 'B', 'stvl'],
                              description='Robot obstacle avoidance mode: off (legacy), A (YOLO tracks), '
                                          'B (recommended: YOLO + STVL + ball mask), or stvl (depth STVL + ball mask)'),
        DeclareLaunchArgument('stvl_backend', default_value='auto',
                              choices=['auto', 'nav2', 'python', 'external'],
                              description='With avoidance:=B|stvl: auto picks nav2 STVL if installed else '
                                          'python voxel fallback; external assumes a perception container runs Nav2 STVL'),
        DeclareLaunchArgument('depth_model', default_value='ideal',
                              choices=['ideal', 'd435_passive'],
                              description='Simulated aligned depth model for sim_camera'),
        DeclareLaunchArgument('enable_field_loc', default_value='false',
                              description='Run field_localizer (needs enable_vio and /isaac_yolo/detections): '
                                          'global pose on the field from VIO motion and detected landmarks'),
        DeclareLaunchArgument('field_loc_init', default_value='pose',
                              description="field_localizer start: pose (kickoff spawn), own_half, candidates, field"),
        DeclareLaunchArgument('enable_vio', default_value='false',
                              description='Render the passive stereo pair and run vio_localizer (body IMU + '
                                          'cuVSLAM with /head/imu from scripts/run_cuvslam.sh); '
                                          'A* then uses /localization/odom'),
        DeclareLaunchArgument('walk_slow_log_ms', default_value='0.0',
                              description='model_walk diagnostics: log cycles and cycle gaps longer than this (ms)'),
        DeclareLaunchArgument('share_state', default_value='false',
                              description='Share the simulator kinematic state in shared memory (for recorders)'),
        DeclareLaunchArgument('imu_yaw_drift_deg_min', default_value='0.0',
                              description='One-way body IMU heading drift (deg/min)'),
        DeclareLaunchArgument('imu_yaw_error_deg', default_value='0.0',
                              description='Body IMU heading error amplitude (sine, degrees; 0 = off)'),
        DeclareLaunchArgument('imu_yaw_error_period_s', default_value='60.0',
                              description='Period of the body IMU heading error'),
        DeclareLaunchArgument('remote_viewer', default_value='false',
                              description='Stream read-only state to humanoid_sim remote_viewer.py on another computer'),
        DeclareLaunchArgument('remote_viewer_host', default_value='127.0.0.1',
                              description='Stream bind address; use an SSH tunnel or a trusted LAN'),
        DeclareLaunchArgument('remote_viewer_port', default_value='8765'),
        DeclareLaunchArgument('remote_viewer_rate_hz', default_value='15.0'),
        DeclareLaunchArgument('walk_contact_kp', default_value='100.0',
                              description='controller:=model_walk: WBC contact task gain'),
        # Faster than the walking controller's own defaults (0.06 m / 0.08 rad): with the GPU detector
        # (~0.15 s image latency) and the world model the heading loop no longer limit-cycles at
        # 0.15 rad/step; 2026-11-10 Jetson runs: no falls, ball circling at 0.4 m/s kept in view.
        # With vision_device:=cpu (0.4 s+ latency) use 0.06 / 0.08.
        DeclareLaunchArgument('odometry', default_value='ground_truth', choices=['ground_truth', 'leg'],
                              description='Source of odom -> base_footprint -> base_link: ground_truth '
                                          '(sim_odom_tf) or leg (walking_controller leg_odometry: body IMU '
                                          'attitude + stance-foot kinematics, what the robot has)'),
        DeclareLaunchArgument('shoot', default_value='false'),
        DeclareLaunchArgument('shoot_goal_frame', default_value='world'),
        DeclareLaunchArgument('shoot_goal_x_m', default_value='0.35'),
        DeclareLaunchArgument('shoot_goal_y_m', default_value='1.8'),
        DeclareLaunchArgument('kick', default_value='false', choices=['true', 'false'],
                              description='Near a still ball line a foot up, stand and kick it (/walk/kick; '
                                          'needs controller:=model_walk and world_model:=true)'),
        DeclareLaunchArgument('walk_max_step_m', default_value='0.08',
                              description='controller:=model_walk: step cap per 0.5 s step (m; node max 0.10)'),
        DeclareLaunchArgument('walk_max_turn_rad', default_value='0.15',
                              description='controller:=model_walk: turn cap per step (rad; node max 0.15)'),
        DeclareLaunchArgument('vision_target_timeout_s', default_value='1.0',
                              description='Maximum image/receipt age for CPU football inference; seconds'),
        DeclareLaunchArgument('scene', default_value='clean', choices=['clean', 'hard', 'shoot', 'field', 'bench'],
                              description='clean: ball on a plain pitch. hard: visual-only clutter (robots, '
                                          'people, lines, goal, boards, shadows) plus camera blur/noise/'
                                          'exposure/JPEG; physics unchanged. bench: KidSize pitch with standing, '
                                          'moving and fallen visual-only opponent robots for avoidance testing'),
        DeclareLaunchArgument('vision_detector', default_value='football_yolo',
                              choices=['football_yolo', 'isaac', 'orange_test'],
                              description='isaac: chase vision_target_class from /isaac_yolo/detections '
                                          '(start scripts/run_isaac_yolo.sh on the same ROS_DOMAIN_ID)'),
        DeclareLaunchArgument('vision_target_class', default_value='0',
                              description='With vision_detector:=isaac: class id to chase (td-perception: '
                                          '0 ball, 1 goalpost, 2 robot, 3 L-, 4 T-, 5 X-intersection, 6 penalty mark)'),
        DeclareLaunchArgument('vision_device', default_value='gpu', choices=['gpu', 'cpu'],
                              description='gpu: TensorRT FP16 engine next to the ONNX (build with '
                                          'scripts/build_ball_chase_engines.sh); cpu: ONNX Runtime, one thread'),
        DeclareLaunchArgument('vision_model_path', default_value='',
                              description='YOLO11 ONNX for ball detection (class 0 = ball); empty = assets/td-perception.onnx'),
        DeclareLaunchArgument('world_model', default_value='true', choices=['true', 'false'],
                              description='true: track the ball in odom (coast through misses, chase a '
                                          'moving ball a little ahead, head looks at the prediction); '
                                          'false: stateless per-frame chase'),
        DeclareLaunchArgument('stereo_shadows', default_value='true', choices=['true', 'false'],
                              description='Shadows in the VIO stereo pair (false: ~4x faster under software GL)'),
        DeclareLaunchArgument('role', default_value='all',
                              choices=['all', 'sim', 'robot', 'sim_control', 'perception'],
                              description='Two hosts (scripts/ball_chase_split.sh): sim = simulator only, '
                                          'robot = everything else; or sim_control = simulator + 200 Hz '
                                          'control, perception = vision, localization and planning'),
        DeclareLaunchArgument('sim_time', default_value='true', choices=['true', 'false'],
                              description='Every node on simulated time (/clock from mujoco_sim); '
                                          'host-clock safety timeouts off. false: wall clock, real time'),
        # Orin Nano, hard scene with VIO (2026-11-14): at 0.5 the walking controller's
        # cycle p99 (~10-11 ms wall) used the whole 10 ms per 5 ms step and the robot
        # fell in 3 of 3 runs with IMU fusion; at 0.3 both fusion on and off finished
        # the 16-leg route (input age max 5-10 ms).
        DeclareLaunchArgument('real_time_factor', default_value='0.3',
                              description='With sim_time: physics pace relative to real time'),
        DeclareLaunchArgument('use_bt', default_value='false', choices=['true', 'false'],
                              description='Route /ball_chase/cmd_vel and /walk/kick through humanoid_task_bt'),
        DeclareLaunchArgument('bt_web', default_value='false', choices=['true', 'false'],
                              description='With use_bt:=true: start bt_web_monitor workbench UI'),
        DeclareLaunchArgument('bt_web_port', default_value='8082',
                              description='With use_bt:=true bt_web:=true: HTTP port for bt_web_monitor'),
        DeclareLaunchArgument('bt_head_search', default_value='true', choices=['true', 'false'],
                              description='With use_bt:=true: sweep /head/servo_target_rad while ball is lost'),
        DeclareLaunchArgument('head_vor_gain', default_value='0.8',
                              description='IMU VOR stabilization feedforward gain for yaw head tracker (0 = off)'),
        DeclareLaunchArgument('head_pitch_vor_gain', default_value='0.25',
                              description='IMU VOR stabilization feedforward gain for pitch head tracker (lower to avoid step-frequency phase lag)'),
        # Matches STS3215 + D435 pan-tilt head URDF limits (±100 deg yaw, ±75 deg pitch around 30 deg downward mount)
        # with ~3-5 deg software margin.
        DeclareLaunchArgument('head_yaw_min_rad', default_value='-1.65',
                              description='Yaw head tracker lower soft limit (rad; STS3215 mech limit -1.7453)'),
        DeclareLaunchArgument('head_yaw_max_rad', default_value='1.65',
                              description='Yaw head tracker upper soft limit (rad; STS3215 mech limit +1.7453)'),
        DeclareLaunchArgument('head_pitch_min_rad', default_value='-1.00',
                              description='Pitch head tracker upward soft limit relative to 30 deg down neutral (rad)'),
        DeclareLaunchArgument('head_pitch_max_rad', default_value='0.75',
                              description='Pitch head tracker downward soft limit relative to 30 deg down neutral (rad)'),
        DeclareLaunchArgument('head_max_speed_rad_s', default_value='1.2',
                              description='Maximum angular speed for yaw head tracker (rad/s)'),
        DeclareLaunchArgument('head_max_accel_rad_s2', default_value='3.0',
                              description='Maximum angular acceleration for yaw head tracker (rad/s^2)'),
        DeclareLaunchArgument('head_pitch_max_speed_rad_s', default_value='0.6',
                              description='Maximum angular speed for pitch head tracker (rad/s; smooth under 6 Hz ZOH)'),
        DeclareLaunchArgument('head_pitch_max_accel_rad_s2', default_value='1.5',
                              description='Maximum angular acceleration for pitch head tracker (rad/s^2)'),
        SetEnvironmentVariable('ROS_DOMAIN_ID', arg('ros_domain_id')),
        SetEnvironmentVariable('ROS_LOCALHOST_ONLY', '1'),
        SetParameter(name='use_sim_time', value=ParameterValue(arg('sim_time'), value_type=bool)),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(PathJoinSubstitution([
            FindPackageShare('humanoid_sim'), 'launch', 'sim.launch.py'])), launch_arguments={
                'scene_builder': PythonExpression(["'humanoid_ball_chase.scene:build_scene' + "
                                                   "('_hard' if '", arg('scene'), "' == 'hard' else '_shoot' if '", arg('scene'), "' == 'shoot' else '_field' if '", arg('scene'), "' == 'field' else '_bench' if '", arg('scene'), "' == 'bench' else '')"]),
                'sim_config_file': PathJoinSubstitution([
                    FindPackageShare('humanoid_ball_chase'), 'config',
                    PythonExpression(["'scene_hard.yaml' if '", arg('scene'), "' == 'hard' else 'scene.yaml'"])]),
                'enable_vision': 'true', 'enable_depth': 'true', 'depth_model': arg('depth_model'), 'start_detector': 'false',
                'vision_target_timeout_s': arg('vision_target_timeout_s'),
                'head_target_topic': head_target,
                'head_allow_off_image': arg('world_model'),
                'head_vor_gain': arg('head_vor_gain'),
                'head_min_angle_rad': arg('head_yaw_min_rad'),
                'head_max_angle_rad': arg('head_yaw_max_rad'),
                'head_max_speed_rad_s': arg('head_max_speed_rad_s'),
                'head_max_accel_rad_s2': arg('head_max_accel_rad_s2'),
                'use_viewer': arg('use_viewer'), 'auto_start': arg('auto_start'),
                'robot': arg('robot'),
                'pd_profile': arg('pd_profile'), 'controller': arg('controller'),
                'walk_cmd_vel_topic': PythonExpression(["'/ball_chase/cmd_vel' if '", arg('controller'),
                                                        "' == 'model_walk' else ''"]),
                'walk_contact_kp': arg('walk_contact_kp'),
                'walk_max_step_m': arg('walk_max_step_m'), 'walk_max_turn_rad': arg('walk_max_turn_rad'),
                'odom_tf_robot': PythonExpression(["'true' if '", arg('odometry'), "' == 'ground_truth' else 'false'"]),
                'ros_domain_id': arg('ros_domain_id'), 'web_port': arg('web_port'),
                'dds_tuning': arg('dds_tuning'), 'imu_split': arg('imu_split'),
                'remote_viewer': arg('remote_viewer'), 'remote_viewer_host': arg('remote_viewer_host'),
                'remote_viewer_port': arg('remote_viewer_port'),
                'remote_viewer_rate_hz': arg('remote_viewer_rate_hz'),
                'enable_stereo': arg('enable_vio'),
                'sim_time': arg('sim_time'), 'real_time_factor': arg('real_time_factor'),
                'role': arg('role'),
                'stereo_shadows': arg('stereo_shadows'),
                'share_state': arg('share_state'),
                'walk_slow_log_ms': arg('walk_slow_log_ms'),
                'imu_yaw_error_deg': arg('imu_yaw_error_deg'),
                'imu_yaw_error_period_s': arg('imu_yaw_error_period_s'),
                'imu_yaw_drift_deg_min': arg('imu_yaw_drift_deg_min'),
            }.items()),
        # Perception and planning (15-50 Hz): every role but the simulator-only hosts.
        GroupAction(condition=IfCondition(PythonExpression(["'", arg('role'), "' not in ('sim', 'sim_control')"])), actions=[
            # Start pose = the spawn placement (known, like a kickoff position), not ground truth.
            Node(package='humanoid_localization', executable='vio_localizer', output='screen',
                 condition=IfCondition(arg('enable_vio')),
                 parameters=[{'initial_x': 0.0, 'initial_y': 0.0, 'initial_yaw': 0.0}]),
            # Field frame of scene:=field: spawn = field (-2, 0) facing +x; base_link x = body +y.
            Node(package='humanoid_localization', executable='field_localizer', output='screen',
                 condition=IfCondition(arg('enable_field_loc')),
                 parameters=[{'initial_mode': arg('field_loc_init'),
                              'initial_x': -2.0, 'initial_y': 0.0, 'initial_yaw': 0.0,
                              'base_yaw_offset': 1.5707963267948966,
                              # floating_base height when standing in this model (measured 0.632 m).
                              'base_height_m': 0.63}]),
            Node(package='humanoid_ball_chase', executable='ball_chase_vision', output='screen',
                 condition=IfCondition(PythonExpression([
                     "'", arg('use_bt'), "'.lower() not in ('true', '1') and '", arg('avoidance'), "' == 'off'"
                 ])),
                 parameters=vision_params),
            Node(package='humanoid_ball_chase', executable='ball_chase_vision', output='screen',
                 condition=IfCondition(PythonExpression([
                     "'", arg('use_bt'), "'.lower() not in ('true', '1') and '", arg('avoidance'), "' != 'off'"
                 ])),
                 parameters=vision_params,
                 remappings=[('/ball_chase/cmd_vel', '/ball_chase/cmd_vel_direct')]),
            Node(package='humanoid_ball_chase', executable='ball_chase_vision', output='screen',
                 condition=IfCondition(arg('use_bt')),
                 parameters=vision_params,
                 remappings=[('/ball_chase/cmd_vel', '/ball_chase/legacy_cmd_vel'),
                             ('/walk/kick', '/ball_chase/legacy_kick')]),
            Node(package='humanoid_task_bt', executable='task_bt_node', name='task_bt_node',
                 condition=IfCondition(arg('use_bt')), output='screen',
                 parameters=[{
                     'cmd_vel_topic': PythonExpression([
                         "'/ball_chase/cmd_vel_direct' if '", arg('avoidance'), "' != 'off' else '/ball_chase/cmd_vel'"
                     ]),
                     'head_yaw_topic': PythonExpression([
                         "'/head/servo_target_rad' if '", arg('bt_head_search'), "' == 'true' else '/task_bt/head_yaw_rad'"
                     ]),
                     'walk_kick_topic': '/walk/kick',
                     'publish_walk_kick': ParameterValue(arg('kick'), value_type=bool),
                     'publish_mode_requests': False,
                     'kick_enabled': ParameterValue(arg('kick'), value_type=bool),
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
            Node(package='humanoid_ball_chase', executable='ball_chase_avoidance', output='screen',
                 condition=IfCondition(PythonExpression(["'", arg('avoidance'), "' != 'off'"])),
                 parameters=[{
                     'mode': arg('avoidance'),
                     'odom_topic': '/odom',
                     'odom_frame': 'odom',
                 }]),
            Node(package='humanoid_task_bt', executable='bt_web_monitor', name='bt_web_monitor',
                 condition=IfCondition(PythonExpression([
                     "'", arg('use_bt'), "' == 'true' and '", arg('bt_web'), "' == 'true'"
                 ])),
                 output='screen',
                 parameters=[{'host': '127.0.0.1',
                              'port': ParameterValue(arg('bt_web_port'), value_type=int)}]),
            Node(package='humanoid_ball_chase', executable='ball_chase_astar',
                 condition=IfCondition(arg('enable_astar')), output='screen',
                 parameters=[{'odom_topic': PythonExpression(["'/localization/odom' if '", arg('enable_vio'),
                                                              "' == 'true' else '/sim/ground_truth/odom'"])}]),
        ]),
        # Robot-side nodes next to the control stack: every role but the simulator-only
        # host and the perception host.
        GroupAction(condition=IfCondition(PythonExpression(["'", arg('role'), "' not in ('sim', 'perception')"])), actions=[
            Node(package='walking_controller', executable='leg_odometry', prefix='python3', output='screen',
                 condition=IfCondition(PythonExpression(["'", arg('odometry'), "' == 'leg'"])),
                 parameters=[{'base_forward_axis': 'positive_y'}]),
            Node(package='humanoid_vision', executable='track_node', name='pitch_tracker',
                 parameters=[{'axis':'pitch', 'command_topic':'/head/tilt_target_rad',
                              'target_topic':head_target,
                              'direction':1.0, 'initial_angle_rad':0.0,
                              'min_angle_rad':ParameterValue(arg('head_pitch_min_rad'), value_type=float),
                              'max_angle_rad':ParameterValue(arg('head_pitch_max_rad'), value_type=float),
                              'allow_off_image':ParameterValue(arg('world_model'), value_type=bool),
                              'vor_gain':ParameterValue(arg('head_pitch_vor_gain'), value_type=float),
                              'vor_axis':'x', 'vor_sign':1.0,
                              'yaw_angle_topic':'/head/servo_target_rad',
                              'target_timeout_s':ParameterValue(arg('vision_target_timeout_s'), value_type=float),
                              'max_speed_rad_s':ParameterValue(arg('head_pitch_max_speed_rad_s'), value_type=float),
                              'max_accel_rad_s2':ParameterValue(arg('head_pitch_max_accel_rad_s2'), value_type=float)}],
                 output='screen'),
        ]),
    ])
