"""Tests for JSON-driven launch profile resolution and config/launch_profiles.json."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from humanoid_bringup.launch_profiles import (
    format_launch_value,
    list_profiles,
    load_profiles_document,
    resolve_profile,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_JSON = REPO_ROOT / 'config' / 'launch_profiles.json'

PACKAGE_ROOTS = {
    'humanoid_bringup': REPO_ROOT / 'bringup' / 'humanoid_bringup',
    'humanoid_ball_chase': REPO_ROOT / 'perception' / 'humanoid_ball_chase',
    'humanoid_vision': REPO_ROOT / 'perception' / 'humanoid_vision',
}
# Launched by profiles but kept in triton-droids/robocup-simulations (booster/ros/), not here.
EXTERNAL_PACKAGES = {'booster_platform_adapter'}


def test_default_profiles_json_is_valid_and_all_targets_exist():
    doc = load_profiles_document(DEFAULT_JSON)
    profiles = list_profiles(DEFAULT_JSON)
    assert doc['default_profile'] in profiles
    assert {'robot_base', 'robot_vcan', 'soccer_real', 'soccer_dry_run', 'head_tracking'} <= set(profiles)

    for name in profiles:
        resolved = resolve_profile(name, DEFAULT_JSON)
        if resolved.package not in EXTERNAL_PACKAGES:
            assert resolved.package in PACKAGE_ROOTS
            launch_path = PACKAGE_ROOTS[resolved.package] / 'launch' / resolved.launch_file
            assert launch_path.is_file(), f'Missing launch target for {name}: {launch_path}'
        for k, v in resolved.args.items():
            assert isinstance(k, str) and isinstance(v, str)


def test_inheritance_and_override_precedence():
    base = resolve_profile('soccer_real', DEFAULT_JSON)
    child = resolve_profile('soccer_dry_run', DEFAULT_JSON)
    assert base.args['can_backend'] == 'cpp'
    assert child.args['can_backend'] == 'none'
    # Inherited VOR settings from soccer_real are preserved in soccer_dry_run.
    assert child.args['head_vor_gain'] == '0.8'
    assert child.args['vision_detector'] == 'isaac'

    overridden = resolve_profile(
        'soccer_dry_run', DEFAULT_JSON, overrides={'avoidance': 'off', 'head_vor_gain': 0.0}
    )
    assert overridden.args['avoidance'] == 'off'
    assert overridden.args['head_vor_gain'] == '0.0'


def test_format_launch_value_types():
    assert format_launch_value(True) == 'true'
    assert format_launch_value(False) == 'false'
    assert format_launch_value(8080) == '8080'
    assert format_launch_value(0.8) == '0.8'
    assert format_launch_value(None) == ''
    assert format_launch_value(['a', 'b']) == '["a","b"]'


def test_circular_inheritance_raises(tmp_path):
    cfg = tmp_path / 'bad.json'
    cfg.write_text(json.dumps({
        'profiles': {
            'a': {'extends': 'b', 'package': 'p', 'launch_file': 'x.launch.py'},
            'b': {'extends': 'a'},
        }
    }))
    with pytest.raises(ValueError, match='Circular'):
        resolve_profile('a', cfg)


def test_unknown_profile_raises():
    with pytest.raises(KeyError, match='Unknown launch profile'):
        resolve_profile('does_not_exist', DEFAULT_JSON)


def test_booster_k1_profiles_configure_pure_vo():
    dry = resolve_profile('booster_k1_dry_run', DEFAULT_JSON)
    assert dry.args['enable_vio'] == 'false'
    assert dry.args['vio_attitude_source'] == 'vo'
    assert dry.args['vio_rig_frame'] == 'camera_link'
    assert dry.args['vio_vo_topic'] == '/visual_slam/tracking/odometry'
    assert dry.args['vision_rgb_topic'] == '/StereoNetNode/rectified_image'
    assert dry.args['vision_depth_topic'] == '/StereoNetNode/stereonet_depth'
    assert dry.args['vision_camera_info_topic'] == '/StereoNetNode/stereonet_depth/camera_info'
    assert dry.args['gaze_camera_info_topic'] == '/StereoNetNode/stereonet_depth/camera_info'

    real = resolve_profile('booster_k1_real', DEFAULT_JSON)
    assert real.args['enable_vio'] == 'true'
    assert real.args['vio_attitude_source'] == 'vo'
    assert real.args['vio_rig_frame'] == 'camera_link'
    assert real.args['vio_vo_topic'] == '/visual_slam/tracking/odometry'
    assert real.args['vision_rgb_topic'] == '/StereoNetNode/rectified_image'

    t1_real = resolve_profile('booster_t1_real', DEFAULT_JSON)
    assert t1_real.args['enable_vio'] == 'true'
    assert t1_real.args['vio_attitude_source'] == 'vo'
    assert t1_real.args['vision_rgb_topic'] == ''
    assert t1_real.args['vision_depth_topic'] == ''
    assert t1_real.args['gaze_camera_info_topic'] == ''
