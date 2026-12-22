"""Launch the Booster K1/T1 platform adapter (dry-run stub or real SDK/ROS2-RPC)."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    arg = LaunchConfiguration
    return LaunchDescription([
        DeclareLaunchArgument(
            'platform_model', default_value='booster_k1',
            choices=['booster_k1', 'booster_t1'],
            description='Booster model identifier (booster_k1 or booster_t1)',
        ),
        DeclareLaunchArgument(
            'dry_run', default_value='true',
            description='true: SDK stub (zero SDK deps); false: real Booster SDK / ROS 2 RPC',
        ),
        DeclareLaunchArgument(
            'sdk_backend', default_value='auto',
            choices=['auto', 'stub', 'python_sdk', 'ros2_rpc'],
            description='Backend when dry_run:=false (auto tries python_sdk then ros2_rpc)',
        ),
        DeclareLaunchArgument(
            'sdk_domain_id', default_value='0',
            description='FastDDS domain ID for booster_robotics_sdk_python ChannelFactory',
        ),
        DeclareLaunchArgument(
            'network_interface', default_value='',
            description='Network interface / IP for ChannelFactory (e.g. eth0 or 127.0.0.1)',
        ),
        DeclareLaunchArgument(
            'robot_name', default_value='',
            description='Optional robot_name suffix for multi-robot LocoApiTopic/<name>Req',
        ),
        DeclareLaunchArgument(
            'use_soccer_mode', default_value='false',
            description='Use RobotMode::kSoccer instead of kWalking for STAND/WALK requests',
        ),
        DeclareLaunchArgument(
            'estop_mode', default_value='kDamping',
            choices=['kDamping', 'kPrepare'],
            description='Booster RobotMode requested on /safety/estop=True',
        ),
        DeclareLaunchArgument(
            'require_estop_mode', default_value='auto',
            choices=['auto', 'true', 'false'],
            description='Fail-closed before first /safety/estop (auto=true when dry_run:=false)',
        ),
        DeclareLaunchArgument(
            'caps_file', default_value='',
            description='Optional override path to platform_caps_*.yaml',
        ),
        DeclareLaunchArgument('log_level', default_value='info'),
        Node(
            package='booster_platform_adapter',
            executable='booster_adapter_node',
            name='booster_adapter_node',
            output='screen',
            ros_arguments=['--log-level', arg('log_level')],
            parameters=[{
                'platform_model': arg('platform_model'),
                'dry_run': ParameterValue(arg('dry_run'), value_type=bool),
                'sdk_backend': arg('sdk_backend'),
                'sdk_domain_id': ParameterValue(arg('sdk_domain_id'), value_type=int),
                'network_interface': arg('network_interface'),
                'robot_name': arg('robot_name'),
                'use_soccer_mode': ParameterValue(arg('use_soccer_mode'), value_type=bool),
                'estop_mode': arg('estop_mode'),
                'require_estop_mode': arg('require_estop_mode'),
                'caps_file': arg('caps_file'),
            }],
        ),
    ])
