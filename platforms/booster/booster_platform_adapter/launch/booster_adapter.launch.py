"""Standalone dry-run launch for the Booster K1/T1 platform adapter skeleton."""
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
            description='Run SDK stub without booster_robotics_sdk hardware calls',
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
                'caps_file': arg('caps_file'),
            }],
        ),
    ])
