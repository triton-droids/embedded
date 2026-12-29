"""Tests for JSON-driven launch profile resolution and config/launch_profiles.json."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from humanoid_bringup.launch_profiles import (
    format_launch_value,
    list_profiles,
    load_profiles_document,
    resolve_platform_profile,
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


def test_booster_k1_profiles_disable_cuvslam_and_match_head_camera():
    dry = resolve_profile('booster_k1_dry_run', DEFAULT_JSON)
    assert dry.args['enable_vio'] == 'false'
    assert dry.args['booster_topic_prefix'] == '/'
    assert dry.args['vision_rgb_topic'] == '/boostercamera/head/raw/rgb'
    assert dry.args['vision_depth_topic'] == '/boostercamera/head/depth'
    assert dry.args['vision_camera_info_topic'] == '/boostercamera/head/raw/rgb/camera_info'
    assert dry.args['vision_depth_camera_info_topic'] == '/boostercamera/head/depth/camera_info'
    assert dry.args['gaze_camera_info_topic'] == '/boostercamera/head/raw/rgb/camera_info'

    real = resolve_profile('booster_k1_real', DEFAULT_JSON)
    assert real.args['enable_vio'] == 'false'
    assert real.args['booster_topic_prefix'] == '/'
    assert real.args['vision_rgb_topic'] == '/boostercamera/head/raw/rgb'

    first = resolve_profile('booster_k1_first_boot', DEFAULT_JSON)
    assert first.args['enable_vio'] == 'false'
    assert first.args['booster_topic_prefix'] == '/'

    for k1 in (dry, real, first):
        assert k1.args['vision_model_path'] == 'td-perception-vio-544x640.onnx'
        assert k1.args['vision_near_model_path'] == 'td-perception-vio-320x320.onnx'
        assert k1.args['vision_max_rate_hz'] == '5.0'
        assert k1.args['vision_confidence'] == '0.45'
        assert k1.args['booster_odom_tf_max_rate_hz'] == '50.0'
        # About 1 s of image delay: a gain of 1.0 overshoots without the compensation.
        assert (k1.args['gaze_kp_yaw'], k1.args['gaze_kp_pitch']) == ('1.0', '1.0')
        assert k1.args['gaze_delay_compensation_s'] == '0.15'
        assert k1.args.get('booster_head_only', 'false') == 'false'
        # The K1's CPU detects about every 0.7 s: two hits never fit the 0.6 s default.
        assert (k1.args['vision_confirm_window_s'], k1.args['vision_tentative_timeout_s']) == ('2.0', '1.5')
        assert k1.args['vision_odom_tf_max_lag_s'] == '0.3'
        assert k1.args['vision_sensor_thread'] == 'true'
        # Same clock as the camera: place the ball with the head's pose when the image was taken.
        assert k1.args['vision_restamp_image'] == 'false'
        # Fitted together on the robot: either one alone moves the ball by 4-9 cm.
        assert (k1.args['booster_camera_pitch_up_deg'], k1.args['vision_box_scale']) == ('2.4', '1.042')
    head = resolve_profile('booster_k1_head_only', DEFAULT_JSON)
    assert head.args['booster_head_only'] == 'true'
    assert head.args['booster_dry_run'] == 'false'
    assert head.args['booster_caps_file'] == 'platform_caps_k1_slow.yaml'

    for name in ('booster_t1_dry_run', 'booster_t1_real'):  # a different camera: unchanged
        t1 = resolve_profile(name, DEFAULT_JSON)
        assert (t1.args['vision_model_path'], t1.args['vision_confidence']) == ('', '0.3')
        assert (t1.args['vision_confirm_window_s'], t1.args['vision_tentative_timeout_s']) == ('0.6', '0.4')
        assert t1.args['vision_odom_tf_max_lag_s'] == '0.0'
        assert t1.args['vision_sensor_thread'] == 'false'
        assert (t1.args['vision_near_model_path'], t1.args['vision_max_rate_hz']) == ('', '0.0')
        assert (t1.args['gaze_kp_yaw'], t1.args['gaze_kp_pitch']) == ('1.0', '1.0')
        assert t1.args['gaze_delay_compensation_s'] == '-1.0'
        assert t1.args['booster_odom_tf_max_rate_hz'] == '0.0'
        assert (t1.args['booster_camera_pitch_up_deg'], t1.args['vision_box_scale']) == ('0.0', '1.0')

    t1_real = resolve_profile('booster_t1_real', DEFAULT_JSON)
    assert t1_real.args['enable_vio'] == 'true'
    assert t1_real.args['vio_attitude_source'] == 'vo'
    assert t1_real.args['vision_rgb_topic'] == ''
    assert t1_real.args['vision_depth_topic'] == ''
    assert t1_real.args['gaze_camera_info_topic'] == ''


def test_k1_profiles_run_the_mode_manager_without_letting_it_act():
    for name in ('booster_k1_dry_run', 'booster_k1_first_boot', 'booster_k1_real'):
        args = resolve_profile(name, DEFAULT_JSON).args
        assert args['mode_manager'] == 'true' and args['mode_manager_dry_run'] == 'true', name
        assert args.get('enable_safety', 'true') == 'true', name  # The mode manager needs it.
    for name in ('booster_k1_head_only', 'booster_k1_rl_soccer', 'booster_t1_dry_run', 'booster_t1_real'):
        assert resolve_profile(name, DEFAULT_JSON).args['mode_manager'] == 'false', name


def test_k1_rl_soccer_kicks_with_booster_deploy_only():
    args = resolve_profile('booster_k1_rl_soccer', DEFAULT_JSON).args
    # The adapter may not touch the legs: deploy.py drives them in Custom mode.
    assert args['booster_head_only'] == args['enable_safety'] == args['use_bt'] == 'true'
    assert args['kick'] == args['kick_walk_in'] == 'true'
    for name in ('booster_k1_first_boot', 'booster_k1_head_only', 'booster_k1_real', 'soccer_real'):
        assert resolve_profile(name, DEFAULT_JSON).args.get('kick_walk_in', 'false') == 'false', name


@pytest.mark.parametrize('platform,mode,name', [
    ('triton', 'real', 'soccer_real'),
    ('triton', 'dry_run', 'soccer_dry_run'),
    ('triton', 'base', 'robot_base'),
    ('booster_k1', 'real', 'booster_k1_real'),
    ('booster_k1', 'dry_run', 'booster_k1_dry_run'),
    ('booster_k1', 'rl_soccer', 'booster_k1_rl_soccer'),
    ('booster_k1', 'base', 'booster_k1_base'),
    ('booster_t1', 'real', 'booster_t1_real'),
    ('booster_t1', 'dry_run', 'booster_t1_dry_run'),
    ('booster_t1', 'base', 'booster_t1_base'),
])
def test_platform_route_matches_named_profile(platform, mode, name):
    overrides = {'localhost_only': False}
    resolved = resolve_platform_profile(platform, mode, DEFAULT_JSON, overrides)
    assert resolved == resolve_profile(name, DEFAULT_JSON, overrides)
    assert resolved.args['localhost_only'] == 'false'


@pytest.mark.parametrize('platform', ['triton', 'booster_k1', 'booster_t1'])
def test_platform_cli_defaults_to_real(platform):
    script = str(REPO_ROOT / 'scripts/launch_profile.py')
    args = ['--dry-run', 'kick=true', 'localhost_only:=0']
    routed = subprocess.check_output([script, '--platform', platform, *args], text=True)
    name = resolve_platform_profile(platform, config_path=DEFAULT_JSON).name
    assert routed == subprocess.check_output([script, name, *args], text=True)
    assert 'kick:=true' in routed and 'localhost_only:=0' in routed


def test_platform_cli_mode_and_errors():
    script = str(REPO_ROOT / 'scripts/launch_profile.py')
    cmd = subprocess.check_output(
        [script, '--platform', 'booster_k1', '--mode', 'rl_soccer', '--dry-run'], text=True)
    assert 'booster_head_only:=true' in cmd and 'kick_walk_in:=true' in cmd
    with pytest.raises(ValueError, match='Unknown platform'):
        resolve_platform_profile('unknown', config_path=DEFAULT_JSON)
    with pytest.raises(ValueError, match='Unsupported mode'):
        resolve_platform_profile('booster_t1', 'rl_soccer', DEFAULT_JSON)
    result = subprocess.run([script, '--platform', 'unknown', '--dry-run'], capture_output=True, text=True)
    assert result.returncode == 2 and 'unknown' in result.stderr
