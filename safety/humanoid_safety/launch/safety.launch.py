"""Safety supervisor and ROS network Web/RViz operator/monitoring modes."""
from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription, LogInfo, OpaqueFunction,
                            SetEnvironmentVariable)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import EnvironmentVariable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare




def node_scoped(context, node, values):
    """A parameter file with ``values`` under ``node:``.

    A launch dictionary becomes a ``/**`` section, and on Humble a node's own
    section in an earlier file (safety.yaml's ``safety_node:``) beats a wildcard
    regardless of order, so dictionary overrides of keys in safety.yaml were
    silently ignored. A node-scoped file given last does override them.
    """
    import tempfile
    import yaml
    resolved = {}
    for key, value in values.items():
        if isinstance(value, ParameterValue):
            value = value.evaluate(context)
        elif hasattr(value, 'perform'):
            value = yaml.safe_load(value.perform(context))
        resolved[key] = value
    with tempfile.NamedTemporaryFile('w', prefix=f'{node}_overrides_', suffix='.yaml',
                                     delete=False) as stream:
        yaml.safe_dump({node: {'ros__parameters': resolved}}, stream)
    return stream.name


def supervisor_package(backend):
    """The package whose safety_node to start: both have the same parameters and topics."""
    if backend == 'python':
        return 'humanoid_safety'
    try:
        get_package_share_directory('humanoid_safety_cpp')
    except PackageNotFoundError:
        if backend == 'cpp':
            raise
        return 'humanoid_safety'
    return 'humanoid_safety_cpp'


def mode_nodes(context):
    mode = LaunchConfiguration('mode').perform(context)
    nodes = []
    joint_monitor = LaunchConfiguration('start_joint_state_monitor').perform(context).lower() == 'true'
    if mode in ('supervisor', 'all'):
        overrides = {'status_reliability': LaunchConfiguration('status_reliability')}
        for name in ('fall_detection_enabled', 'trip_on_imu_timeout'):
            if LaunchConfiguration(name).perform(context):
                overrides[name] = ParameterValue(LaunchConfiguration(name), value_type=bool)
        # Rendering and publishing the DiagnosticArray in the supervisor process
        # let a 317 ms status write delay its IMU callback past the freshness
        # check. A separate process removes that queue; inline restores it.
        external = LaunchConfiguration('start_diagnostics').perform(context).lower() == 'true'
        overrides['status_publisher'] = 'external' if external else 'inline'
        # supervisor_prefix (e.g. taskset -c 4,5) puts only the supervisor with
        # the control chain; diagnostics and web views keep the launch-prefix.
        supervisor_prefix = LaunchConfiguration('supervisor_prefix').perform(context) or None
        package = supervisor_package(LaunchConfiguration('safety_backend').perform(context))
        nodes.append(LogInfo(msg=f'safety supervisor: {package}'))
        nodes.append(Node(package=package, executable='safety_node',
            name='safety_node', output='screen', prefix=supervisor_prefix,
            ros_arguments=['--log-level', LaunchConfiguration('log_level')],
            parameters=[LaunchConfiguration('safety_config'), node_scoped(context, 'safety_node', overrides)]))
        if external:
            nodes.append(Node(package='humanoid_safety',
                executable='safety_diagnostics_node', name='safety_diagnostics',
                output='screen',
                ros_arguments=['--log-level', LaunchConfiguration('log_level')],
                parameters=[{
                    'state_topic': LaunchConfiguration('supervisor_state_topic'),
                    'status_topic': LaunchConfiguration('supervisor_status_topic'),
                    'status_reliability': LaunchConfiguration('status_reliability'),
                    'stale_after_s': ParameterValue(
                        LaunchConfiguration('diagnostics_stale_after_s'), value_type=float),
                }]))
        if LaunchConfiguration('fall_predictor').perform(context).lower() == 'true':
            # Advisory only: publishes /safety/fall_warning, never trips the estop.
            nodes.append(Node(package='humanoid_safety', executable='fall_predictor_node',
                name='fall_predictor', output='screen',
                ros_arguments=['--log-level', LaunchConfiguration('log_level')],
                parameters=[{'log_path': LaunchConfiguration('fall_predictor_log')}]))
    if mode in ('web', 'monitor', 'all'):
        parameters = {
            'source_topic': LaunchConfiguration('source_topic'),
            'motor_status_topic': LaunchConfiguration('motor_status_topic'),
            'supervisor_status_topic': LaunchConfiguration('supervisor_status_topic'),
            'host': LaunchConfiguration('host'),
            'port': ParameterValue(LaunchConfiguration('port'), value_type=int),
        }
        # Empty means auto-detect the optional installed motor registry in the node.
        config = LaunchConfiguration('motor_config_file').perform(context)
        if config:
            parameters['motor_config_file'] = config
        nodes.append(Node(package='humanoid_safety', executable='motor_web_node',
                          output='screen', ros_arguments=['--log-level', LaunchConfiguration('log_level')],
                          parameters=[parameters]))
    if mode in ('rviz', 'monitor', 'all'):
        # A second JointState source (e.g. /head/joint_states) is merged into the display
        # topic by its own relay; robot_state_publisher accepts partial messages.
        extra_source = LaunchConfiguration('display_extra_source_topic').perform(context).strip()
        joint_monitor = joint_monitor or bool(extra_source)
        sources = [LaunchConfiguration('display_source_topic')] + ([extra_source] if extra_source else [])
        for index, source in enumerate(sources if joint_monitor else []):
            nodes.append(Node(package='humanoid_safety', executable='joint_state_monitor_node',
                name='joint_state_monitor_node' if index == 0 else f'joint_state_monitor_node_{index}',
                output='screen', ros_arguments=['--log-level', LaunchConfiguration('log_level')],
                parameters=[{
                    'source_topic': source,
                    'output_topic': LaunchConfiguration('display_topic'),
                }]))
        if LaunchConfiguration('start_display').perform(context).lower() == 'true':
            nodes.append(IncludeLaunchDescription(PythonLaunchDescriptionSource(
                PathJoinSubstitution([FindPackageShare('humanoid_leg_description'),
                                      'launch', 'display.launch.py'])),
                launch_arguments={
                    **({'model': LaunchConfiguration('display_model')}
                       if LaunchConfiguration('display_model').perform(context) else {}),
                    'use_joint_state_gui': 'false',
                    'use_rviz': LaunchConfiguration('use_rviz'),
                    'joint_states_topic': LaunchConfiguration(
                        'display_topic' if joint_monitor else 'display_source_topic'),
                }.items()))
    return nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('log_level', default_value='warn',
            description='ROS diagnostic severity'),
        DeclareLaunchArgument('mode', default_value='supervisor',
            choices=['supervisor', 'web', 'rviz', 'monitor', 'all'],
            description='supervisor; web/rviz (RViz is visualization-only; Web actions go through control_core); monitor=both views; all=supervisor+views'),
        DeclareLaunchArgument('safety_backend', default_value='auto', choices=['auto', 'cpp', 'python'],
            description='safety_node from humanoid_safety_cpp or humanoid_safety; auto: C++ if installed'),
        DeclareLaunchArgument('ros_domain_id', default_value=EnvironmentVariable('ROS_DOMAIN_ID', default_value='0')),
        SetEnvironmentVariable('ROS_DOMAIN_ID', LaunchConfiguration('ros_domain_id')),
        DeclareLaunchArgument('source_topic', default_value='/joint_states'),
        DeclareLaunchArgument('display_source_topic', default_value=LaunchConfiguration('source_topic'),
                             description='JointState source for model display; Web keeps source_topic'),
        DeclareLaunchArgument('motor_status_topic', default_value='/motor_telemetry'),
        DeclareLaunchArgument('supervisor_status_topic', default_value='/safety/status'),
        DeclareLaunchArgument('supervisor_state_topic', default_value='/safety/supervisor_state',
            description='Compact snapshot the supervisor publishes for the diagnostics process'),
        DeclareLaunchArgument('start_diagnostics', default_value='true', choices=['true', 'false'],
            description='Render /safety/status in a separate process; false publishes inline'),
        DeclareLaunchArgument('diagnostics_stale_after_s', default_value='3.0',
            description='Publish a latched diagnostic when no snapshot arrives for this long'),
        DeclareLaunchArgument('status_reliability', default_value='reliable',
                             choices=['reliable', 'best_effort']),
        DeclareLaunchArgument('display_topic', default_value='/safety/visualization/joint_states'),
        DeclareLaunchArgument('display_model', default_value='',
            description='URDF for the display robot_state_publisher; empty = humanoid_leg_description default'),
        DeclareLaunchArgument('display_extra_source_topic', default_value='',
            description='Second JointState source relayed into display_topic (e.g. /head/joint_states); '
                        'starts the relays even with start_joint_state_monitor:=false'),
        DeclareLaunchArgument('supervisor_prefix', default_value='',
            description='Command prefix for safety_node only (e.g. taskset -c 4,5); empty keeps launch-prefix'),
        DeclareLaunchArgument('host', default_value='127.0.0.1'),
        DeclareLaunchArgument('port', default_value='8080'),
        DeclareLaunchArgument('motor_config_file', default_value=''),
        DeclareLaunchArgument('start_joint_state_monitor', default_value='true', choices=['true', 'false'],
                             description='Start the joint-state visualization relay'),
        DeclareLaunchArgument('start_display', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('use_rviz', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('fall_detection_enabled', default_value='', choices=['', 'true', 'false'],
                             description='Override YAML fall detection; empty preserves configuration'),
        DeclareLaunchArgument('trip_on_imu_timeout', default_value='', choices=['', 'true', 'false'],
                             description='Override YAML IMU timeout trip; empty preserves configuration'),
        DeclareLaunchArgument('fall_predictor', default_value='false', choices=['true', 'false'],
                             description='Advisory learned fall predictor next to the supervisor'),
        DeclareLaunchArgument('fall_predictor_log', default_value='',
                             description='Optional JSONL shadow log path for the fall predictor'),
        DeclareLaunchArgument('safety_config', default_value=PathJoinSubstitution(
            [FindPackageShare('humanoid_safety'), 'config', 'safety.yaml'])),
        OpaqueFunction(function=mode_nodes),
    ])
