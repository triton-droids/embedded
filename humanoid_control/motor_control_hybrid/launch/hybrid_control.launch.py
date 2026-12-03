from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare
import os
import yaml

# CycloneDDS 0.10 threads that carry a node's incoming data: the receive thread
# (one for all sockets once MultipleReceiveThreads is off; recvUC itself cannot
# be configured, and naming it fails the domain), the user-data delivery queue
# and the timed-event thread (heartbeats, acknowledgements, retransmits).
DDS_RT_THREADS = ('recv', 'dq.user', 'tev')


def dds_rt_env(context, enabled_arg, priority_arg):
    """dds_realtime:=true and the node's own RT switch on: its CycloneDDS data
    threads at SCHED_FIFO at the node's priority, through a fragment appended to
    CYCLONEDDS_URI. Returns (additional_env, [LogInfo warning]).

    CycloneDDS refuses to create the domain (the node exits) when it cannot set
    the scheduling class, so without an RLIMIT_RTPRIO that allows the priority
    the threads stay on normal scheduling and a warning is logged instead.
    """
    def on(name):
        return LaunchConfiguration(name).perform(context).lower() == 'true'
    if not (on('dds_realtime') and on(enabled_arg)):
        return {}, []
    priority = int(LaunchConfiguration(priority_arg).perform(context))
    import resource
    soft, _hard = resource.getrlimit(resource.RLIMIT_RTPRIO)
    if os.geteuid() != 0 and soft != resource.RLIM_INFINITY and soft < priority:
        return {}, [LogInfo(msg=f'WARNING: dds_realtime: RLIMIT_RTPRIO {soft} < {priority}; '
                                'CycloneDDS threads stay on normal scheduling')]
    threads = ''.join(f'<Thread Name="{name}"><Scheduling><Class>realtime</Class>'
                      f'<Priority>{priority}</Priority></Scheduling></Thread>' for name in DDS_RT_THREADS)
    fragment = ('<CycloneDDS><Domain Id="any"><Internal><MultipleReceiveThreads>false</MultipleReceiveThreads>'
                f'</Internal><Threads>{threads}</Threads></Domain></CycloneDDS>')
    environment = getattr(context, 'environment', None) or os.environ
    base = environment.get('CYCLONEDDS_URI', '')
    return {'CYCLONEDDS_URI': f'{base},{fragment}' if base else fragment}, []


def registry_joint_names(context):
    """Read the selected registry's complete order, including custom bench files."""
    with open(LaunchConfiguration('motor_config_file').perform(context)) as stream:
        registry = yaml.safe_load(stream)
    params = registry.get('motor_control_node', {}).get('ros__parameters', registry)
    return list(params['motors'])


def make_cpp_control(context):
    """Configure the control watchdog with the full expected robot."""
    with open(LaunchConfiguration('motor_config_file').perform(context)) as stream:
        registry = yaml.safe_load(stream)
    params = registry.get('motor_control_node', {}).get('ros__parameters', registry)
    motors = params['motors']
    dds_env, warnings = dds_rt_env(context, 'control_rt_enabled', 'control_rt_priority')
    return warnings + [Node(
        package='motor_control_hybrid', executable='cpp_control_node',
        name='cpp_control_node', output='screen', additional_env=dds_env,
        condition=IfCondition(LaunchConfiguration('enable_cpp_control')),
        parameters=[{
            'joint_names': registry_joint_names(context),
            'simulation_zero_enabled': LaunchConfiguration('enable_fake_motor').perform(context).lower() == 'true',
            # SET_MECHANICAL_ZERO admission (fake or real CAN) is an explicit opt-in.
            'abstract_actions_enabled': LaunchConfiguration('abstract_actions_enabled').perform(context).lower() == 'true',
            'home_joint_lower': [float(cfg.get('min_position', float('nan'))) for cfg in motors.values()],
            'home_joint_upper': [float(cfg.get('max_position', float('nan'))) for cfg in motors.values()],
            'home_disable_on_complete': LaunchConfiguration('home_disable_on_complete').perform(context).lower() == 'true',
            'control_rate_hz': float(LaunchConfiguration('control_rate_hz').perform(context)),
            'cmd_timeout_s': float(LaunchConfiguration('cmd_timeout_s').perform(context)),
            'control_rt_enabled': ParameterValue(LaunchConfiguration('control_rt_enabled'), value_type=bool),
            'control_rt_priority': ParameterValue(LaunchConfiguration('control_rt_priority'), value_type=int),
            'enable_rl': LaunchConfiguration('enable_rl'),
            'rl_model_path': LaunchConfiguration('rl_model_path'),
        }],
    )]


def make_fake_motor(context):
    """Keep fake feedback consistent with the controller's expected joints."""
    return [Node(
        package='motor_control_hybrid', executable='fake_motor_node',
        name='fake_motor_node', output='screen',
        condition=IfCondition(LaunchConfiguration('enable_fake_motor')),
        parameters=[{
            'joint_names': registry_joint_names(context),
            'publish_rate_hz': float(LaunchConfiguration('control_rate_hz').perform(context)),
        }],
    )]


def generate_launch_description():
    # -------------------- Arguments --------------------
    motor_config_arg = DeclareLaunchArgument(
        'motor_config_file',
        default_value=PathJoinSubstitution([
            FindPackageShare('motor_control_hybrid'),
            'config',
            'motors.yaml'
        ]),
        description='Path to motor configuration YAML file'
    )

    control_rate_arg = DeclareLaunchArgument(
        'control_rate_hz',
        default_value='50.0',
        description='Control loop rate in Hz'
    )

    home_disable_on_complete_arg = DeclareLaunchArgument(
        'home_disable_on_complete', default_value='true', choices=['true', 'false'],
        description='Disable HOME-selected joints after verified completion'
    )

    feedback_poll_rate_arg = DeclareLaunchArgument(
        'feedback_poll_hz',
        default_value='50.0',
        description='Feedback probe rate for enabled joints without a motion command '
                    '(zero-gain, zero-torque frame) and disabled joints (disable frame); '
                    'CAN RX runs continuously'
    )

    cmd_timeout_arg = DeclareLaunchArgument(
        'cmd_timeout_s',
        default_value='0.5',
        description='Command timeout in seconds. 0.0 holds the last command indefinitely.'
    )

    can_cmd_timeout_arg = DeclareLaunchArgument(
        'can_command_timeout_s', default_value='0.5',
        description='Positive CAN-local command lifetime; expiry requires explicit re-enable'
    )

    enable_safety_arg = DeclareLaunchArgument(
        'enable_safety',
        default_value='true',
        description='Start the latched humanoid safety supervisor'
    )

    safety_config_arg = DeclareLaunchArgument(
        'safety_config_file',
        default_value=PathJoinSubstitution([
            FindPackageShare('humanoid_safety'),
            'config',
            'safety.yaml'
        ]),
        description='Path to safety supervisor YAML config'
    )

    enable_rl_arg = DeclareLaunchArgument(
        'enable_rl',
        default_value='false',
        description='Enable RL policy inference'
    )

    enable_cpp_control_arg = DeclareLaunchArgument(
        'enable_cpp_control',
        default_value='true',
        description='Start C++ control node'
    )

    enable_sdk_gateway_arg = DeclareLaunchArgument(
        'enable_sdk_gateway',
        default_value='false',
        description='Start gRPC SDK motor gateway node'
    )

    enable_fake_motor_arg = DeclareLaunchArgument(
        'enable_fake_motor',
        default_value='false',
        description='Start fake motor node instead of real CAN hardware for local testing'
    )

    enable_websocket_ui_arg = DeclareLaunchArgument(
        'enable_websocket_ui',
        default_value='true',
        description='Start browser websocket double-pendulum UI'
    )

    enable_policy_bridge_arg = DeclareLaunchArgument(
        'enable_policy_bridge',
        default_value='false',
        description='Start Torch policy bridge node'
    )

    policy_config_path_arg = DeclareLaunchArgument(
        'policy_config_path',
        default_value=PathJoinSubstitution([
            FindPackageShare('motor_control_hybrid'),
            'config',
            'policy_bridge_config.json'
        ]),
        description='Path to policy bridge JSON config'
    )

    rl_model_path_arg = DeclareLaunchArgument(
        'rl_model_path',
        default_value='',
        description='Path to RL model/policy file'
    )

    sdk_grpc_addr_arg = DeclareLaunchArgument(
        'sdk_grpc_addr',
        default_value='127.0.0.1:50052',
        description='gRPC bind address for the SDK motor gateway'
    )

    websocket_host_arg = DeclareLaunchArgument(
        'websocket_host',
        default_value='0.0.0.0',
        description='Double-pendulum websocket UI host'
    )

    websocket_port_arg = DeclareLaunchArgument(
        'websocket_port',
        default_value='8765',
        description='Double-pendulum websocket UI port'
    )

    imu_topic_arg = DeclareLaunchArgument(
        'imu_topic',
        default_value='/imu/data_raw',
        description='sensor_msgs/Imu topic used by policy bridge; must match the body IMU producer'
    )

    # -------------------- Safety supervisor --------------------
    safety_node = Node(
        package='humanoid_safety',
        executable='safety_node',
        name='safety_node',
        condition=IfCondition(LaunchConfiguration('enable_safety')),
        output='screen',
        # The supervisor's joint lists, limits and torque limits must come from
        # the same registry the CAN node drives, not the package default.
        parameters=[LaunchConfiguration('safety_config_file'),
                    {'motor_config_file': LaunchConfiguration('motor_config_file')}],
    )

    # -------------------- Fake motor node --------------------
    fake_motor_node = OpaqueFunction(function=make_fake_motor)

    # -------------------- RobStride CAN node (Python or C++ backend) --------------------
    # Both backends share the topic/service contract and parameters; the C++ one
    # (robstride_can_node) is frame-identical on vcan but not yet bench-verified.
    def make_can_node(context):
        if LaunchConfiguration('enable_fake_motor').perform(context).lower() == 'true':
            return []
        # Its DDS threads at the CAN TX priority (commands arrive through them).
        dds_env, warnings = dds_rt_env(context, 'can_rt_enabled', 'can_tx_rt_priority')
        return warnings + [can_node(context, dds_env)]

    def can_node(context, dds_env):
        return Node(
            package='motor_control_hybrid', additional_env=dds_env,
            executable={'python': 'python_can_node', 'cpp': 'robstride_can_node'}[
                LaunchConfiguration('can_backend').perform(context)],
            name={'python': 'python_can_node', 'cpp': 'robstride_can_node'}[
                LaunchConfiguration('can_backend').perform(context)],
            output='screen',
            parameters=[
                {'motor_config_file': LaunchConfiguration('motor_config_file')},
                {'publish_rate_hz': LaunchConfiguration('control_rate_hz')},
                {'feedback_poll_hz': LaunchConfiguration('feedback_poll_hz')},
                {'feedback_poll_when_idle': True},
                {'command_timeout_s': LaunchConfiguration('can_command_timeout_s')},
                {'can_rt_enabled': ParameterValue(LaunchConfiguration('can_rt_enabled'), value_type=bool)},
                {'can_tx_rt_priority': ParameterValue(LaunchConfiguration('can_tx_rt_priority'), value_type=int)},
                {'can_rx_rt_priority': ParameterValue(LaunchConfiguration('can_rx_rt_priority'), value_type=int)},
            ],
        )

    real_python_can_node = OpaqueFunction(function=make_can_node)

    # -------------------- C++ Control node --------------------
    cpp_control_node = OpaqueFunction(function=make_cpp_control)

    # -------------------- SDK gRPC Gateway node --------------------
    sdk_gateway_node = Node(
        package='motor_control_hybrid',
        executable='motor_sdk_gateway_node',
        name='motor_sdk_gateway_node',
        condition=IfCondition(LaunchConfiguration('enable_sdk_gateway')),
        output='screen',
        parameters=[
            {'grpc_addr': LaunchConfiguration('sdk_grpc_addr')},
        ],
    )

    # -------------------- Browser WebSocket double-pendulum UI --------------------
    websocket_ui_node = Node(
        package='motor_control_hybrid',
        executable='double_pendulum_websocket_node',
        name='double_pendulum_websocket_node',
        condition=IfCondition(LaunchConfiguration('enable_websocket_ui')),
        output='screen',
        parameters=[
            {'host': LaunchConfiguration('websocket_host')},
            {'port': LaunchConfiguration('websocket_port')},
            {'joint_names': ['test_joint', 'test_joint2']},
        ],
    )

    # -------------------- Torch policy bridge --------------------
    policy_bridge_node = Node(
        package='motor_control_hybrid',
        executable='policy_bridge_node',
        name='policy_bridge_node',
        condition=IfCondition(LaunchConfiguration('enable_policy_bridge')),
        output='screen',
        parameters=[
            {'config_path': LaunchConfiguration('policy_config_path')},
            {'policy_path': LaunchConfiguration('rl_model_path')},
            {'imu_topic': LaunchConfiguration('imu_topic')},
            {'control_rate_hz': LaunchConfiguration('control_rate_hz')},
            {'output_topic': '/desired_motor_subset'},
            {'publish_mode': 'motion'},
        ],
    )

    return LaunchDescription([
        DeclareLaunchArgument('can_backend', default_value='python', choices=['python', 'cpp'],
                              description='RobStride CAN backend: python_can_node or robstride_can_node'),
        DeclareLaunchArgument('can_rt_enabled', default_value='false'),
        DeclareLaunchArgument('can_tx_rt_priority', default_value='20'),
        DeclareLaunchArgument('can_rx_rt_priority', default_value='21'),
        DeclareLaunchArgument('control_rt_enabled', default_value='false'),
        # Above the tracking policy (SCHED_FIFO 15 where it runs real-time), below CAN TX/RX.
        DeclareLaunchArgument('control_rt_priority', default_value='18'),
        DeclareLaunchArgument(
            'dds_realtime', default_value='true', choices=['true', 'false'],
            description='With can_rt_enabled / control_rt_enabled: also run that node\'s CycloneDDS '
                        'receive, delivery and timed-event threads at SCHED_FIFO at its priority '
                        '(CAN TX, control); skipped with a warning without rtprio'),
        DeclareLaunchArgument(
            'abstract_actions_enabled', default_value='false', choices=['true', 'false'],
            description='Admit SET_MECHANICAL_ZERO in cpp_control_node. Real CAN additionally '
                        'requires hardware_verified: true in the registry; keep false on hardware '
                        'unless commissioning'),
        motor_config_arg,
        control_rate_arg,
        home_disable_on_complete_arg,
        feedback_poll_rate_arg,
        cmd_timeout_arg,
        can_cmd_timeout_arg,
        enable_safety_arg,
        safety_config_arg,
        enable_rl_arg,
        enable_cpp_control_arg,
        enable_sdk_gateway_arg,
        enable_fake_motor_arg,
        enable_websocket_ui_arg,
        enable_policy_bridge_arg,
        policy_config_path_arg,
        rl_model_path_arg,
        sdk_grpc_addr_arg,
        websocket_host_arg,
        websocket_port_arg,
        imu_topic_arg,
        safety_node,
        fake_motor_node,
        real_python_can_node,
        cpp_control_node,
        sdk_gateway_node,
        websocket_ui_node,
        policy_bridge_node,
        LogInfo(msg=[
            'Hybrid control system launched:\n',
            '  - Safety supervisor enabled: ', LaunchConfiguration('enable_safety'), '\n',
            '  - Python CAN node: handles CAN communication\n',
            '  - C++ Control node: schedules /motor_commands (no RL inference inside)\n',
            '  - SDK gRPC gateway (legacy, opt-in): ', LaunchConfiguration('sdk_grpc_addr'), '\n',
            '  - Policy bridge enabled: ', LaunchConfiguration('enable_policy_bridge'), '\n',
            '  - Double-pendulum UI: http://', LaunchConfiguration('websocket_host'), ':', LaunchConfiguration('websocket_port'), '\n',
            '  - Control rate: ', LaunchConfiguration('control_rate_hz'), ' Hz\n',
            '  - Legacy debug node can still run separately if needed\n',
        ]),
    ])
