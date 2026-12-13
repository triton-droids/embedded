"""Unified JSON-profile launch entry point for real-port-from-sim.

Usage:
  ros2 launch launch/run.launch.py profile:=soccer_real
  ros2 launch launch/run.launch.py profile:=soccer_dry_run
  ros2 launch launch/run.launch.py config:=/path/to/custom.json profile:=soccer_real
  ros2 launch launch/run.launch.py profile:=soccer_dry_run override:='{"avoidance":"off"}'
"""
import json
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, LogInfo, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare

from humanoid_bringup.launch_profiles import resolve_profile

_RESERVED_ARGS = {'profile', 'config', 'override'}


def _build_actions(context):
    profile_name = context.launch_configurations.get('profile', '').strip() or None
    config_raw = context.launch_configurations.get('config', '').strip()
    if not config_raw:
        repo_cfg = Path(__file__).resolve().parents[1] / 'config' / 'launch_profiles.json'
        config_path = repo_cfg if repo_cfg.is_file() else None
    else:
        config_path = Path(config_raw)

    overrides = {}
    override_json = context.launch_configurations.get('override', '').strip()
    if override_json:
        parsed = json.loads(override_json)
        if not isinstance(parsed, dict):
            raise ValueError('override must be a JSON object, e.g. \'{"avoidance":"off"}\'')
        overrides.update(parsed)

    # Also allow direct `key:=value` CLI overrides on top of the JSON profile.
    for key, val in context.launch_configurations.items():
        if key not in _RESERVED_ARGS:
            overrides[key] = val

    resolved = resolve_profile(profile_name=profile_name, config_path=config_path, overrides=overrides)
    return [
        LogInfo(msg=(
            f'[run.launch] profile="{resolved.name}" -> '
            f'{resolved.package}/{resolved.launch_file} '
            f'({len(resolved.args)} args)'
        )),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(PathJoinSubstitution([
                FindPackageShare(resolved.package), 'launch', resolved.launch_file,
            ])),
            launch_arguments=resolved.args.items(),
        ),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'profile', default_value='',
            description='Profile name in config/launch_profiles.json (empty uses default_profile)',
        ),
        DeclareLaunchArgument(
            'config', default_value='',
            description='Optional path to a custom launch profile JSON file',
        ),
        DeclareLaunchArgument(
            'override', default_value='',
            description='Optional JSON object overriding profile args, e.g. \'{"avoidance":"off"}\'',
        ),
        OpaqueFunction(function=_build_actions),
    ])
