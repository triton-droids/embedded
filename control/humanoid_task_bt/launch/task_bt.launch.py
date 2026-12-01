from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg_share = FindPackageShare('humanoid_task_bt')
    default_params = PathJoinSubstitution([pkg_share, 'config', 'soccer_bt.yaml'])
    default_tree_xml = PathJoinSubstitution([pkg_share, 'config', 'soccer_bt.xml'])
    auto_override = PythonExpression(["'true' if '", LaunchConfiguration('use_sim_time'), "' == 'false' else 'false'"])

    return LaunchDescription([
        DeclareLaunchArgument('params_file', default_value=default_params),
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('enable_groot2', default_value='false'),
        DeclareLaunchArgument('tree_xml', default_value=default_tree_xml,
                              description='BT XML loaded (and hot-reloaded) by task_bt_node'),
        DeclareLaunchArgument('allow_test_override', default_value=auto_override,
                              description='Allow /task_bt/test_override sandbox input (auto true only when use_sim_time:=false)'),
        # Optional read-only live monitor + XML workbench (task layer only).
        DeclareLaunchArgument('enable_web', default_value='false'),
        DeclareLaunchArgument('web_host', default_value='127.0.0.1'),
        DeclareLaunchArgument('web_port', default_value='8082'),
        Node(
            package='humanoid_task_bt',
            executable='task_bt_node',
            name='task_bt_node',
            output='screen',
            parameters=[
                LaunchConfiguration('params_file'),
                {
                    'use_sim_time': ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool),
                    'enable_groot2': ParameterValue(LaunchConfiguration('enable_groot2'), value_type=bool),
                    'tree_xml': LaunchConfiguration('tree_xml'),
                    'allow_test_override': ParameterValue(LaunchConfiguration('allow_test_override'), value_type=bool),
                },
            ],
        ),
        Node(
            package='humanoid_task_bt',
            executable='bt_web_monitor',
            name='bt_web_monitor',
            output='screen',
            condition=IfCondition(LaunchConfiguration('enable_web')),
            parameters=[{
                'use_sim_time': ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool),
                'host': LaunchConfiguration('web_host'),
                'port': ParameterValue(LaunchConfiguration('web_port'), value_type=int),
                'tree_xml': LaunchConfiguration('tree_xml'),
            }],
        ),
    ])
