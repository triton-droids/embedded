"""Launch a single HSL referee bridge with typed parameter overrides."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from humanoid_robocup_game.robocup_game_node import DEFAULTS


def _default_str(value) -> str:
    if isinstance(value, bool):
        return 'true' if value else 'false'
    return str(value)


def generate_launch_description():
    args = [DeclareLaunchArgument(k, default_value=_default_str(v)) for k, v in DEFAULTS.items()]
    params = {k: ParameterValue(LaunchConfiguration(k), value_type=type(v))
              for k, v in DEFAULTS.items()}
    return LaunchDescription(args + [
        Node(package='humanoid_robocup_game', executable='robocup_game_node', parameters=[params])
    ])
