"""Bring up the physical-robot control, safety and optional head stack."""
import math
import os
from typing import List

from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, GroupAction,
                            IncludeLaunchDescription, LogInfo, OpaqueFunction,
                            SetEnvironmentVariable, SetLaunchConfiguration)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import EnvironmentVariable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare
import yaml


def include(package, filename, arguments, condition=None):
    return GroupAction(scoped=True, condition=condition, actions=[IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([
            FindPackageShare(package), 'launch', filename])),
        launch_arguments=arguments.items())])


def flag(context, name):
    value = LaunchConfiguration(name).perform(context).strip().lower()
    if value not in ('true', 'false'):
        raise ValueError(f'{name} must be true or false')
    return value == 'true'


def control_prefix(context):
    if not flag(context, 'cpu_pinning'):
        return None
    return f"taskset -c {LaunchConfiguration('control_cpus').perform(context)}"


DDS_RT_THREADS = ('recv', 'dq.user', 'tev')


def dds_rt_env(context, priority):
    if not (flag(context, 'realtime') and flag(context, 'dds_realtime')):
        return {}, None
    import resource
    soft, _hard = resource.getrlimit(resource.RLIMIT_RTPRIO)
    if os.geteuid() != 0 and soft != resource.RLIM_INFINITY and soft < priority:
        return {}, (f'dds_realtime: RLIMIT_RTPRIO {soft} < {priority}; CycloneDDS threads stay on '
                    'normal scheduling')
    threads = ''.join(f'<Thread Name="{name}"><Scheduling><Class>realtime</Class>'
                      f'<Priority>{priority}</Priority></Scheduling></Thread>' for name in DDS_RT_THREADS)
    fragment = ('<CycloneDDS><Domain Id="any"><Internal><MultipleReceiveThreads>false</MultipleReceiveThreads>'
                f'</Internal><Threads>{threads}</Threads></Domain></CycloneDDS>')
    environment = getattr(context, 'environment', None) or os.environ
    base = environment.get('CYCLONEDDS_URI', '')
    return {'CYCLONEDDS_URI': f'{base},{fragment}' if base else fragment}, None


def app_pinning(context):
    if not flag(context, 'cpu_pinning'):
        return []
    actions = [SetLaunchConfiguration(
        'launch-prefix', f"taskset -c {LaunchConfiguration('app_cpus').perform(context)}")]
    if not flag(context, 'realtime'):
        actions.append(LogInfo(msg='WARNING: cpu_pinning without realtime:=true is not recommended'))
    return actions


PLATFORMS = ('triton', 'booster_k1', 'booster_t1')
ROBOTS = ('legs', 'full_body_arms')


def _booster_stack(context, platform):
    # booster_platform_adapter (and the booster_sdk_client it uses) live in
    # triton-droids/robocup-simulations under booster/ros/; build them into the same workspace.
    arg = LaunchConfiguration
    enable_safety = flag(context, 'enable_safety')
    req_estop = arg('booster_require_estop_mode').perform(context).strip().lower()
    if not enable_safety and req_estop == 'auto':
        req_estop = 'false'
    stack = [Node(
        package='booster_platform_adapter',
        executable='booster_adapter_node',
        name='booster_adapter_node',
        output='screen',
        ros_arguments=['--log-level', arg('log_level')],
        parameters=[{
            'platform_model': platform,
            'dry_run': flag(context, 'booster_dry_run'),
            'sdk_backend': arg('booster_sdk_backend').perform(context),
            'network_interface': arg('booster_network_interface').perform(context),
            'use_soccer_mode': flag(context, 'booster_use_soccer_mode'),
            'estop_mode': arg('booster_estop_mode').perform(context),
            'require_estop_mode': req_estop,
            'caps_file': arg('booster_caps_file').perform(context),
            'restamp_imu_to_local_clock': flag(context, 'booster_restamp_imu'),
            'booster_topic_prefix': arg('booster_topic_prefix').perform(context),
            'booster_imu_topic': arg('booster_imu_topic').perform(context),
            'booster_odom_topic': arg('booster_odom_topic').perform(context),
            'odom_tf_max_rate_hz': float(arg('booster_odom_tf_max_rate_hz').perform(context)),
            'head_only': flag(context, 'booster_head_only'),
            'gaze_point_tf': False,  # this stack only sends gaze angles
            # One publisher of /mode_manager/state: the mode manager when it runs.
            'publish_mode_state': not flag(context, 'mode_manager'),
        }],
    )]
    if platform == 'booster_k1':
        # The K1 firmware stamps raw/rgb `default_cam`, a frame missing from its /tf. It is the
        # left stereo lens (measured baseline 0.070 m = 2 x this link's URDF y offset, 0.035 m).
        # Optical axes (x right, y down, z ahead): a positive roll tilts the view up.
        pitch_up = math.radians(float(arg('booster_camera_pitch_up_deg').perform(context)))
        stack.append(Node(
            package='tf2_ros', executable='static_transform_publisher', name='k1_camera_frame_tf',
            arguments=['--frame-id', 'head_booster_stereo_rgb_link', '--child-frame-id', 'default_cam',
                       '--roll', f'{pitch_up:.6f}'],
        ))
    if enable_safety:
        booster_safety_cfg = arg('booster_safety_config_file').perform(context).strip()
        if not booster_safety_cfg:
            booster_safety_cfg = PathJoinSubstitution([
                FindPackageShare('booster_platform_adapter'), 'config', 'safety_booster.yaml'])
        stack.append(include('humanoid_safety', 'safety.launch.py', {
            'mode': 'supervisor',
            'log_level': arg('log_level'),
            'safety_config': booster_safety_cfg,
            'fall_detection_enabled': arg('fall_detection_enabled'),
            'trip_on_imu_timeout': arg('trip_on_imu_timeout'),
            'fall_predictor': arg('fall_predictor'),
            'fall_predictor_log': arg('fall_predictor_log'),
            'status_reliability': 'best_effort',
            'ros_domain_id': arg('ros_domain_id'),
            'supervisor_prefix': control_prefix(context) or '',
        }))
    if flag(context, 'mode_manager'):
        if not enable_safety:
            raise ValueError('mode_manager:=true needs enable_safety:=true: without /safety/estop '
                             'and /safety/status it never leaves boot')
        stack.append(Node(
            package='humanoid_mode_manager', executable='mode_manager', name='mode_manager',
            output='screen', ros_arguments=['--log-level', arg('log_level')],
            parameters=[PathJoinSubstitution([
                FindPackageShare('humanoid_mode_manager'), 'config', 'mode_manager.yaml']), {
                    'dry_run': flag(context, 'mode_manager_dry_run'),
                    'controller': 'platform',
                    'rate_hz': 20.0,  # The rate of action_mux_node, which carries its requests.
                    'gate_cmd_vel': flag(context, 'mode_manager_gate_cmd_vel'),
                    'getup': 'none',
                }]))
    return stack


def _registry_path(robot, given):
    if robot not in ROBOTS:
        raise ValueError(f'robot must be one of {ROBOTS}, not {robot!r}')
    from ament_index_python.packages import get_package_share_directory
    default = os.path.join(get_package_share_directory('motor_control_hybrid'), 'config', 'motors.yaml')
    resolved_given = given.strip() if isinstance(given, str) else ''
    if not resolved_given:
        resolved_given = default
    if robot != 'full_body_arms' or os.path.realpath(resolved_given) != os.path.realpath(default):
        return resolved_given
    return os.path.join(get_package_share_directory('humanoid_full_body_description'),
                        'config', 'motors_full_body.yaml')


def _default_triton_model_path(given):
    resolved_given = given.strip() if isinstance(given, str) else ''
    if resolved_given:
        return resolved_given
    from ament_index_python.packages import get_package_share_directory
    return os.path.join(
        get_package_share_directory('motor_control_hybrid'),
        'models', '20260914_170827', '20260914_170827.onnx')


def can_backend_nodes(context, registry_path):
    backend = LaunchConfiguration('can_backend').perform(context).strip().lower()
    if backend == 'none':
        return []
    if backend not in ('cpp', 'python'):
        raise ValueError('can_backend must be cpp, python or none')
    executable = {'cpp': 'robstride_can_node', 'python': 'python_can_node'}[backend]
    realtime = flag(context, 'realtime')
    tx_priority = int(LaunchConfiguration('can_tx_rt_priority').perform(context))
    dds_env, warning = dds_rt_env(context, tx_priority)
    return ([LogInfo(msg=f'WARNING: {warning}')] if warning else []) + [Node(
        package='motor_control_hybrid', executable=executable, name=executable,
        output='screen', prefix=control_prefix(context), additional_env=dds_env,
        ros_arguments=['--log-level', LaunchConfiguration('log_level')],
        parameters=[{
            'motor_config_file': registry_path,
            'publish_rate_hz': 50.0,
            'feedback_poll_hz': 50.0,
            'feedback_poll_when_idle': True,
            'command_timeout_s': float(LaunchConfiguration('can_command_timeout_s').perform(context)),
            'feedback_timeout_s': float(LaunchConfiguration('can_feedback_timeout_s').perform(context)),
            'can_rt_enabled': realtime,
            'can_tx_rt_priority': tx_priority,
            'can_rx_rt_priority': int(LaunchConfiguration('can_rx_rt_priority').perform(context)),
        }])]


def body_imu_agent_nodes(context):
    if not flag(context, 'start_body_imu_agent'):
        return []
    arg = LaunchConfiguration
    mode = arg('body_imu_agent_mode').perform(context).strip().lower()
    port = arg('body_imu_serial_port').perform(context).strip()
    baud = arg('body_imu_baud').perform(context).strip()
    if not port:
        raise ValueError('body_imu_serial_port must not be empty when start_body_imu_agent:=true')
    if flag(context, 'enable_head_tracking') and flag(context, 'start_agent'):
        head_port = arg('head_serial_port').perform(context).strip()
        if head_port and os.path.realpath(port) == os.path.realpath(head_port):
            raise ValueError(
                f'body_imu_serial_port ({port}) and head_serial_port ({head_port}) resolve to the '
                'same device; pass distinct /dev/serial/by-id/... paths when running both agents')
    if mode == 'native':
        return [Node(
            package='micro_ros_agent', executable='micro_ros_agent',
            name='body_imu_micro_ros_agent', output='screen',
            prefix=control_prefix(context),
            ros_arguments=['--log-level', arg('log_level')],
            arguments=['serial', '--dev', port, '-b', baud, '-v4'])]
    if mode == 'docker':
        domain_id = arg('ros_domain_id').perform(context).strip()
        localhost_only = arg('localhost_only').perform(context).strip()
        # Resolve symlinks before docker --device so by-id paths containing MAC
        # colons (e.g. ESP32-S3 native USB) do not break docker device parsing.
        device_path = os.path.realpath(port)
        cmd = ['docker', 'run', '--rm', '--init',
               '--name', 'body-imu-micro-ros-agent', '--network', 'host',
               '--ipc', 'host', '--device', f'{device_path}:/dev/body_imu_mcu',
               '--env', f'ROS_DOMAIN_ID={domain_id}',
               '--env', f'ROS_LOCALHOST_ONLY={localhost_only}']
        if flag(context, 'cpu_pinning'):
            cmd.extend(['--cpuset-cpus', arg('control_cpus').perform(context).strip()])
        environment = getattr(context, 'environment', None) or os.environ
        fastdds_profile = (environment.get('FASTDDS_DEFAULT_PROFILES_FILE')
                           or environment.get('FASTRTPS_DEFAULT_PROFILES_FILE', '')).strip()
        if fastdds_profile and os.path.isfile(fastdds_profile):
            cmd.extend([
                '-v', f'{os.path.realpath(fastdds_profile)}:/tmp/DEFAULT_FASTRTPS_PROFILES.xml:ro',
                '-w', '/tmp',
                '--env', 'FASTRTPS_DEFAULT_PROFILES_FILE=/tmp/DEFAULT_FASTRTPS_PROFILES.xml',
                '--env', 'FASTDDS_DEFAULT_PROFILES_FILE=/tmp/DEFAULT_FASTRTPS_PROFILES.xml',
            ])
        cmd.extend([arg('body_imu_agent_image').perform(context).strip(),
                    'serial', '--dev', '/dev/body_imu_mcu', '-b', baud, '-v4'])
        return [ExecuteProcess(cmd=cmd, output='screen')]
    raise ValueError('body_imu_agent_mode must be native or docker')


def robot_stack(context):
    arg = LaunchConfiguration
    platform = arg('platform').perform(context).strip().lower()
    if platform not in PLATFORMS:
        raise ValueError(f'platform must be one of {PLATFORMS}, not {platform!r}')
    if platform != 'triton':
        return _booster_stack(context, platform)
    robot = arg('robot').perform(context).strip()
    registry_path = _registry_path(robot, arg('motor_config_file').perform(context))
    with open(registry_path, encoding='utf-8') as stream:
        registry = yaml.safe_load(stream)
    params = registry.get('motor_control_node', {}).get('ros__parameters', registry)
    motors = params['motors']
    contract = params['model_contract']

    pd_profile = arg('pd_profile').perform(context).strip().lower()
    if pd_profile not in ('tuned', 'original'):
        raise ValueError('pd_profile must be tuned or original')
    tuned = pd_profile == 'tuned'
    control_rate = arg('control_rate_hz').perform(context).strip().lower()
    if control_rate == 'auto':
        control_rate = '200.0' if tuned else '50.0'
    mode_manager_enabled = flag(context, 'mode_manager')
    connect_policy = flag(context, 'enable_policy') and flag(context, 'connect_policy')
    head_state_source = arg('head_state_source').perform(context).strip().lower()
    if head_state_source not in ('command', 'mcu', 'none'):
        raise ValueError('head_state_source must be command, mcu or none')
    head_model = head_state_source != 'none' and robot == 'legs'

    wait_value = arg('policy_wait_for_release').perform(context).strip().lower()
    if wait_value == 'auto':
        wait_for_release = mode_manager_enabled and tuned
    elif wait_value in ('true', 'false'):
        wait_for_release = wait_value == 'true'
    else:
        raise ValueError('policy_wait_for_release must be auto, true or false')

    end_behavior = arg('reference_end_behavior').perform(context).strip().lower()
    if end_behavior == 'auto':
        end_behavior = 'loop' if tuned else 'hold_last_frame'
    if end_behavior not in ('loop', 'hold_last_frame'):
        raise ValueError('reference_end_behavior must be auto, loop or hold_last_frame')

    accel_outlier = arg('policy_imu_accel_outlier').perform(context).strip().lower()
    if accel_outlier == 'auto':
        accel_outlier = 'skip' if tuned else 'latch'
    if accel_outlier not in ('skip', 'latch'):
        raise ValueError('policy_imu_accel_outlier must be auto, skip or latch')

    stack = can_backend_nodes(context, registry_path)
    stack.extend(body_imu_agent_nodes(context))
    control_env, warning = dds_rt_env(context, int(arg('control_rt_priority').perform(context)))
    if warning:
        stack.append(LogInfo(msg=f'WARNING: {warning}'))
    cpp_params = {
        'joint_names': list(motors),
        'simulation_zero_enabled': False,
        'home_joint_lower': [float(cfg.get('min_position', float('nan'))) for cfg in motors.values()],
        'home_joint_upper': [float(cfg.get('max_position', float('nan'))) for cfg in motors.values()],
        'control_rate_hz': float(control_rate),
        'cmd_timeout_s': float(arg('cmd_timeout_s').perform(context)),
        'control_rt_enabled': flag(context, 'realtime'),
        'control_rt_priority': int(arg('control_rt_priority').perform(context)),
    }
    if connect_policy and mode_manager_enabled:
        cpp_params.update({
            'default_source': 'policy',
            'policy_topic': '/policy/desired_motor_subset',
            'home_kp': 100.0 if robot == 'full_body_arms' else 20.0,
            'home_kd': 2.0 if robot == 'full_body_arms' else 1.0,
            'home_limit_tolerance_rad': 0.01,
            'home_disable_on_complete': False,
        })
    stack.append(Node(
        package='motor_control_hybrid', executable='cpp_control_node', name='cpp_control_node',
        output='screen', prefix=control_prefix(context), additional_env=control_env,
        ros_arguments=['--log-level', arg('log_level')], parameters=[cpp_params],
        remappings=[('/desired_motor_subset', '/policy/desired_motor_subset')]
        if connect_policy and not mode_manager_enabled else []))

    if flag(context, 'enable_policy'):
        policy_model_path = _default_triton_model_path(arg('model_path').perform(context))
        policy_env, warning = dds_rt_env(context, int(arg('policy_rt_priority').perform(context)))
        if warning:
            stack.append(LogInfo(msg=f'WARNING: {warning}'))
        stack.append(Node(
            package='motor_control_hybrid', executable='tracking_policy_node', output='screen',
            prefix=control_prefix(context), additional_env=policy_env,
            ros_arguments=['--log-level', arg('log_level')],
            parameters=[{
                'model_path': policy_model_path,
                'model_paths': ParameterValue(arg('model_paths'), value_type=List[str]),
                'control_rate_hz': float(contract['control_hz']),
                'motor_config_file': registry_path,
                'imu_topic': '/imu/data_raw',
                'orientation_source': arg('orientation_source'),
                'hold_first_frame': ParameterValue(arg('hold_first_frame'), value_type=bool),
                'joint_states_topic': '/joint_states',
                'joint_feedback_mode': 'joint_states',
                'output_lifetime_s': float(arg('policy_output_lifetime_s').perform(context)),
                'rt_priority': int(arg('policy_rt_priority').perform(context))
                if flag(context, 'realtime') else 0,
                'joint_phase_lock': flag(context, 'policy_joint_phase_lock'),
                'calibration_seconds': ParameterValue(arg('calibration_seconds'), value_type=float),
                'imu_accel_outlier': accel_outlier,
                'wait_for_release': wait_for_release,
                'reference_end_behavior': end_behavior,
                'reference_loop_start_frame': ParameterValue(
                    arg('reference_loop_start_frame'), value_type=int),
                'reference_loop_end_frame': ParameterValue(
                    arg('reference_loop_end_frame'), value_type=int),
            }]))

    if mode_manager_enabled:
        stack.append(Node(
            package='humanoid_mode_manager', executable='mode_manager', name='mode_manager',
            output='screen', ros_arguments=['--log-level', arg('log_level')],
            parameters=[PathJoinSubstitution([
                FindPackageShare('humanoid_mode_manager'), 'config', 'mode_manager.yaml']), {
                    'dry_run': flag(context, 'mode_manager_dry_run'),
                    'controller': 'policy',
                    'gate_cmd_vel': flag(context, 'mode_manager_gate_cmd_vel'),
                    'use_fall_warning': flag(context, 'fall_predictor'),
                    'getup': 'none',
                }]))

    stack.append(include('humanoid_safety', 'safety.launch.py', {
        'mode': 'all',
        'log_level': arg('log_level'),
        'motor_config_file': registry_path,
        'safety_config': arg('safety_config_file'),
        'fall_detection_enabled': arg('fall_detection_enabled'),
        'trip_on_imu_timeout': arg('trip_on_imu_timeout'),
        'fall_predictor': arg('fall_predictor'),
        'fall_predictor_log': arg('fall_predictor_log'),
        'status_reliability': 'best_effort',
        'ros_domain_id': arg('ros_domain_id'),
        'source_topic': '/joint_states',
        'port': arg('web_port'),
        'start_joint_state_monitor': arg('start_joint_state_monitor'),
        'start_display': 'true' if (flag(context, 'start_robot_state_publisher') or flag(context, 'use_rviz')) else 'false',
        'use_rviz': arg('use_rviz'),
        'display_model': PathJoinSubstitution([
            FindPackageShare('humanoid_leg_description'), 'urdf',
            'human_offset_corrected_with_head.urdf']).perform(context) if head_model else '',
        'display_extra_source_topic': '/head/joint_states' if head_model else '',
        'supervisor_prefix': control_prefix(context) or '',
    }))
    if head_model and head_state_source == 'command':
        # Open-loop head joint states from yaw/pitch commands until the STS3215 MCU
        # publishes measured /head/joint_states (head_state_source:=mcu).
        stack.append(Node(
            package='humanoid_vision', executable='head_state_node', output='screen',
            ros_arguments=['--log-level', arg('log_level')]))
    stack.append(include('humanoid_vision', 'head_tracking.launch.py', {
        'log_level': arg('log_level'),
        'start_camera': arg('start_camera'),
        'start_agent': arg('start_agent'),
        'agent_mode': arg('head_agent_mode'),
        'agent_image': arg('head_agent_image'),
        'serial_port': arg('head_serial_port'),
        'start_detector': arg('start_detector'),
        'start_tracker': 'true',
        'use_cuda': arg('use_cuda'),
        'target_timeout_s': arg('vision_target_timeout_s'),
        'target_topic': arg('head_target_topic'),
        'fallback_topic': arg('head_fallback_topic'),
        'allow_off_image': arg('head_allow_off_image'),
        'vor_gain': arg('head_vor_gain'),
        'min_angle_rad': arg('head_min_angle_rad'),
        'max_angle_rad': arg('head_max_angle_rad'),
        'max_speed_rad_s': arg('head_max_speed_rad_s'),
        'max_accel_rad_s2': arg('head_max_accel_rad_s2'),
        'control_rate_hz': '50.0',
    }, condition=IfCondition(arg('enable_head_tracking'))))
    return stack


def generate_launch_description():
    arg = LaunchConfiguration
    share = FindPackageShare
    defaults = [
        ('log_level', 'warn', 'ROS log severity'),
        ('platform', 'triton', 'Target robot platform: triton, booster_k1 or booster_t1'),
        ('booster_dry_run', 'true', 'Run Booster adapter SDK stub (dry-run mode)'),
        ('booster_sdk_backend', 'auto', 'Booster SDK backend when dry_run:=false (auto, python_sdk, ros2_rpc, stub)'),
        ('booster_network_interface', '', 'Booster FastDDS network interface (e.g. eth0)'),
        ('booster_use_soccer_mode', 'false', 'Use Booster RobotMode::kSoccer instead of kWalking'),
        ('booster_estop_mode', 'kDamping', 'Booster RobotMode requested on /safety/estop=True: kDamping (limp) or '
         'kPrepare (stays up; action_mux_node still damps a robot that falls)'),
        ('booster_require_estop_mode', 'auto', 'Booster adapter fail-closed before first /safety/estop (auto, true, false)'),
        ('booster_caps_file', '', 'Optional path override for Booster platform_caps_*.yaml (e.g. platform_caps_k1_slow.yaml)'),
        ('booster_restamp_imu', 'false', 'Re-stamp relayed Booster IMU to local ROS clock if host clocks differ'),
        ('booster_topic_prefix', '', 'Optional prefix override for all native Booster topics (e.g. "/" rewrites rt/X -> /X)'),
        ('booster_imu_topic', 'rt/imu/data', 'Booster native IMU topic name'),
        ('booster_odom_topic', 'rt/odom', 'Booster native odometry topic name'),
        ('booster_odom_tf_max_rate_hz', '0.0', 'Max odom TF broadcast rate from native /odom (<= 0: every message, ~450 Hz on the K1)'),
        ('booster_camera_pitch_up_deg', '0.0', 'K1 only: how far the head camera really looks above its URDF pose [deg]'),
        ('booster_head_only', 'false', 'Forward only RotateHead to the Booster SDK: the legs are never commanded, not even on e-stop'),
        ('booster_safety_config_file', '', 'Optional safety YAML override for Booster (defaults to safety_booster.yaml)'),
        ('enable_safety', 'true', 'Start generic humanoid_safety supervisor on Booster platforms'),
        ('robot', 'legs', 'Triton internal robot registry: legs or full_body_arms'),
        ('motor_config_file', '', 'Triton motor registry YAML (resolved lazily in Triton branch when empty)'),
        ('model_path', '', 'Triton tracking policy ONNX model (resolved lazily in Triton branch when empty)'),
        ('model_paths', '[]', 'YAML list of extra preloaded tracking models'),
        ('can_backend', 'cpp', 'CAN owner: cpp, python or none'),
        ('can_command_timeout_s', '0.5', 'CAN command timeout; expiry disables motors'),
        ('can_feedback_timeout_s', '0.1', 'CAN feedback freshness timeout'),
        ('can_tx_rt_priority', '20', 'CAN TX real-time priority'),
        ('can_rx_rt_priority', '21', 'CAN RX real-time priority'),
        ('cmd_timeout_s', '0.5', 'C++ policy command timeout'),
        ('pd_profile', 'tuned', 'tuned or original policy/C++ rate defaults'),
        ('control_rate_hz', 'auto', 'C++ scheduler rate or auto'),
        ('enable_policy', 'true', 'Start tracking_policy_node'),
        ('connect_policy', 'true', 'Connect policy output to cpp_control_node'),
        ('policy_output_lifetime_s', '0.15', 'Policy MotorCommand validity from publication'),
        ('policy_joint_phase_lock', 'true', 'Lock policy ticks to joint feedback'),
        ('policy_wait_for_release', 'auto', 'auto, true or false'),
        ('reference_end_behavior', 'auto', 'auto, loop or hold_last_frame'),
        ('reference_loop_start_frame', '50', 'Loop start frame'),
        ('reference_loop_end_frame', '251', 'Exclusive loop end frame'),
        ('orientation_source', 'message', 'message or complementary gravity source'),
        ('hold_first_frame', 'false', 'Hold policy reference frame zero'),
        ('calibration_seconds', '2.0', 'Stationary gyro calibration duration'),
        ('policy_imu_accel_outlier', 'auto', 'auto, skip or latch'),
        ('realtime', 'false', 'Enable control-chain real-time scheduling'),
        ('dds_realtime', 'true', 'Apply real-time scheduling to CycloneDDS data threads'),
        ('policy_rt_priority', '15', 'Policy SCHED_FIFO priority'),
        ('control_rt_priority', '18', 'C++ control SCHED_RR priority'),
        ('cpu_pinning', 'false', 'Pin control and application processes'),
        ('control_cpus', '4,5', 'Control-chain CPUs'),
        ('app_cpus', '0-3', 'Application CPUs'),
        ('mode_manager', 'false', 'Start humanoid_mode_manager'),
        ('mode_manager_dry_run', 'true', 'Publish mode without executing actions'),
        ('mode_manager_gate_cmd_vel', 'false', 'Gate task velocity in mode manager'),
        ('fall_detection_enabled', '', 'Override safety fall detection; empty keeps YAML'),
        ('trip_on_imu_timeout', '', 'Override safety IMU-timeout trip; empty keeps YAML'),
        ('fall_predictor', 'false', 'Start advisory-only learned fall predictor'),
        ('fall_predictor_log', '', 'Optional advisory predictor JSONL log'),
        ('start_joint_state_monitor', 'false', 'Start visualization relay'),
        ('start_robot_state_publisher', 'true', 'Publish URDF kinematics TF via robot_state_publisher even when headless'),
        ('use_rviz', 'false', 'Start RViz visualization'),
        ('web_port', '8080', 'Read-only motor Web monitor port'),
        ('enable_head_tracking', 'false', 'Start the physical head-tracking stack'),
        ('start_camera', 'false', 'Start the camera driver in head stack'),
        ('start_agent', 'false', 'Start the head micro-ROS agent'),
        ('head_agent_mode', 'native', 'Head micro-ROS agent mode: native or docker'),
        ('head_agent_image', 'microros/micro-ros-agent:jazzy', 'Docker image for head micro-ROS agent'),
        ('head_serial_port', '/dev/ttyACM0', 'Head MCU serial device; use /dev/serial/by-id when running both agents'),
        ('start_body_imu_agent', 'false', 'Start body BNO085 micro-ROS Agent (/imu/data_raw, /imu/status)'),
        ('body_imu_agent_mode', 'native', 'Body IMU micro-ROS Agent mode: native or docker'),
        ('body_imu_agent_image', 'microros/micro-ros-agent:jazzy', 'Docker image for body IMU micro-ROS Agent'),
        ('body_imu_serial_port', '/dev/ttyACM0', 'Body BNO085 ESP32-S3 device; prefer /dev/serial/by-id'),
        ('body_imu_baud', '460800', 'Body IMU UART baud rate (must match policy_imu_microros firmware)'),
        ('start_detector', 'true', 'Start detector in head stack'),
        ('use_cuda', 'false', 'Use CUDA detector backend'),
        ('vision_target_timeout_s', '0.15', 'Head target freshness limit'),
        ('head_target_topic', '/vision/target_center', 'Head tracker target topic'),
        ('head_state_source', 'command',
         'Head joint-state TF source (robot:=legs): command (head_state_node), mcu, or none'),
        ('head_fallback_topic', '',
         'Optional lower-priority yaw angle topic (Float32) followed when no fresh target exists'),
        ('head_allow_off_image', 'false', 'Accept off-image predicted pixels in yaw head tracker'),
        ('head_vor_gain', '0.0', 'IMU VOR stabilization feedforward gain for yaw head tracker (0 = off)'),
        ('head_min_angle_rad', '-0.6', 'Yaw head tracker lower soft limit (rad)'),
        ('head_max_angle_rad', '0.6', 'Yaw head tracker upper soft limit (rad)'),
        ('head_max_speed_rad_s', '0.3', 'Maximum angular speed for yaw head tracker (rad/s)'),
        ('head_max_accel_rad_s2', '0.8', 'Maximum angular acceleration for yaw head tracker (rad/s^2)'),
        ('ros_domain_id', EnvironmentVariable('ROS_DOMAIN_ID', default_value='0'), 'ROS domain'),
        ('localhost_only', '1', 'Confine DDS discovery to this host'),
        ('blas_threads', EnvironmentVariable('OPENBLAS_NUM_THREADS', default_value='1'),
         'OpenBLAS thread count for launched processes'),
    ]
    paths = [
        ('safety_config_file', [share('humanoid_safety'), 'config', 'safety.yaml']),
    ]
    return LaunchDescription(
        [DeclareLaunchArgument(name, default_value=value, description=description)
         for name, value, description in defaults]
        + [DeclareLaunchArgument(name, default_value=PathJoinSubstitution(parts))
           for name, parts in paths]
        + [
            SetEnvironmentVariable('ROS_DOMAIN_ID', arg('ros_domain_id')),
            SetEnvironmentVariable('ROS_LOCALHOST_ONLY', arg('localhost_only')),
            SetEnvironmentVariable('OPENBLAS_NUM_THREADS', arg('blas_threads')),
            OpaqueFunction(function=app_pinning),
            OpaqueFunction(function=robot_stack),
        ])
