"""Architecture boundary, platform_caps schema, and launch platform-dispatch tests."""
from __future__ import annotations

import importlib.util
import shutil
import subprocess
from pathlib import Path
import sys

import pytest

from humanoid_bringup.launch_profiles import resolve_profile

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_JSON = REPO_ROOT / 'config' / 'launch_profiles.json'


def _load_script_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _import_ros_launch():
    """Import ROS 2 `launch` safely even when repo root has a `launch/` folder."""
    existing = sys.modules.get('launch')
    if existing is not None and hasattr(existing, 'LaunchContext'):
        return existing
    if existing is not None:
        sys.modules.pop('launch', None)
    saved = list(sys.path)
    try:
        sys.path = [
            entry for entry in saved
            if not (Path(entry or '.').joinpath('launch').is_dir()
                    and not Path(entry or '.').joinpath('launch', '__init__.py').exists())
        ]
        import launch as ros_launch
        return ros_launch
    finally:
        sys.path = saved


# ------------------------------------------------------------------ 1. Dep check
def test_generic_layer_has_no_forbidden_platform_dependencies():
    checker = _load_script_module('check_platform_deps', REPO_ROOT / 'scripts' / 'check_platform_deps.py')
    scanned, violations = checker.check_repository(REPO_ROOT)
    assert scanned >= 20
    assert violations == [], '\n'.join(v.format() for v in violations)


def test_platform_dep_checker_positive_controls():
    checker = _load_script_module('check_platform_deps', REPO_ROOT / 'scripts' / 'check_platform_deps.py')

    py_bad = (
        'import booster_robotics_sdk\n'
        'from unitree_sdk2.core import Channel\n'
        'import motor_control_hybrid.can_transport\n'
        'from scripts.sts3215_uart import bus\n'
    )
    py_hits = checker.scan_python_source(py_bad, 'synthetic.py')
    assert len(py_hits) == 4

    cpp_bad = (
        '#include <rclcpp/rclcpp.hpp>\n'
        '#include "motor_control_hybrid/robstride_codec.hpp"\n'
        '#include <booster_robotics_sdk/b1_loco_client.hpp>\n'
        '#include <unitree_sdk2/dds/channel.hpp>\n'
    )
    cpp_hits = checker.scan_cpp_source(cpp_bad, 'synthetic.cpp')
    assert len(cpp_hits) == 3

    xml_bad = '<package><exec_depend>booster_robotics_sdk</exec_depend></package>'
    xml_hits = checker.scan_package_xml(xml_bad, 'package.xml')
    assert len(xml_hits) == 1


# ------------------------------------------------------------------ 2. Caps YAML
def test_all_platform_caps_yaml_files_are_valid():
    validator = _load_script_module(
        'validate_platform_caps', REPO_ROOT / 'scripts' / 'validate_platform_caps.py'
    )
    files = validator.discover_caps_files(REPO_ROOT)
    names = {p.name for p in files}
    # The Booster manifests moved to triton-droids/robocup-simulations
    # (booster/ros/booster_sdk_client/booster_sdk_client/caps/); validate them with
    # scripts/validate_platform_caps.py <path>...
    assert {'platform_caps.yaml'} <= names
    for path in files:
        errors = validator.validate_caps_file(path)
        assert errors == [], f'{path}: {errors}'


def test_platform_caps_validator_catches_invalid_entries():
    validator = _load_script_module(
        'validate_platform_caps', REPO_ROOT / 'scripts' / 'validate_platform_caps.py'
    )
    bad = {
        'schema_version': 2,
        'platform_id': '',
        'display_name': 'Bad',
        'size_class': 'tiny',
        'has_arms': 'yes',
        'dof': {'total': 5, 'legs': 10, 'arms': 0, 'head': 2},
        'locomotion': {'max_vx_m_s': -1.0, 'max_vy_m_s': 0.0, 'max_wz_rad_s': 0.5},
        'head': {
            'dof': 2,
            'yaw_min_rad': 1.0,
            'yaw_max_rad': -1.0,
            'pitch_min_rad': -0.5,
            'pitch_max_rad': 0.5,
            'max_yaw_speed_rad_s': 0.0,
            'max_pitch_speed_rad_s': None,
        },
        'camera': {
            'model': 'TestCam',
            'color_width': 640, 'color_height': 480, 'color_fps': 30,
            'depth_width': 640, 'depth_height': 480, 'depth_fps': 30,
            'hfov_deg': 200.0, 'vfov_deg': 40.0,
        },
        'kick': {'supported': True, 'max_distance_m': -2.0, 'max_ball_speed_m_s': None},
    }
    errors = validator.validate_caps_dict(bad)
    assert len(errors) >= 8


# ------------------------------------------------------------------ 3. Profiles
def test_booster_dry_run_profiles_extend_soccer_dry_run():
    k1 = resolve_profile('booster_k1_dry_run', DEFAULT_JSON)
    t1 = resolve_profile('booster_t1_dry_run', DEFAULT_JSON)
    assert k1.package == 'humanoid_ball_chase'
    assert k1.launch_file == 'ball_chase.launch.py'
    assert k1.args['platform'] == 'booster_k1'
    assert k1.args['booster_dry_run'] == 'true'
    assert k1.args['can_backend'] == 'none'
    assert k1.args['use_bt'] == 'true'
    assert k1.args['enable_head_tracking'] == 'false'
    assert k1.args['enable_pitch_tracking'] == 'false'
    assert k1.args['enable_leg_odometry'] == 'false'

    assert t1.args['platform'] == 'booster_t1'
    assert t1.args['booster_dry_run'] == 'true'

    k1_base = resolve_profile('booster_k1_base', DEFAULT_JSON)
    assert k1_base.package == 'booster_platform_adapter'
    assert k1_base.launch_file == 'booster_robot.launch.py'
    assert k1_base.args['platform_model'] == 'booster_k1'
    assert k1_base.args['enable_safety'] == 'true'

    k1_real = resolve_profile('booster_k1_real', DEFAULT_JSON)
    assert k1_real.args['platform'] == 'booster_k1'
    assert k1_real.args['booster_dry_run'] == 'false'
    assert k1_real.args['localhost_only'] == '0'

    k1_first = resolve_profile('booster_k1_first_boot', DEFAULT_JSON)
    assert k1_first.args['booster_estop_mode'] == 'kPrepare'
    assert k1_first.args['avoidance'] == 'off'
    assert k1_first.args['kick'] == 'false'
    assert k1_first.args['localhost_only'] == '0'
    assert k1_first.args['booster_caps_file'] == 'platform_caps_k1_slow.yaml'


# ------------------------------------------------------------------ 4. Launch dispatch
def _eval_robot_launch(overrides: dict[str, str]):
    _import_ros_launch()
    from launch import LaunchContext
    from launch.actions import DeclareLaunchArgument, OpaqueFunction

    mod = _load_script_module(
        'robot_launch_under_test',
        REPO_ROOT / 'bringup' / 'humanoid_bringup' / 'launch' / 'robot.launch.py',
    )
    desc = mod.generate_launch_description()
    ctx = LaunchContext()
    for ent in desc.entities:
        if isinstance(ent, DeclareLaunchArgument):
            ent.visit(ctx)
    for k, v in overrides.items():
        ctx.launch_configurations[k] = v
    opaques = [e for e in desc.entities if isinstance(e, OpaqueFunction)]
    # Last OpaqueFunction is robot_stack
    return opaques[-1].execute(ctx), ctx


def _node_executables(actions, ctx) -> set[tuple[str, str]]:
    from launch_ros.actions import Node

    out = set()
    for act in actions:
        if isinstance(act, Node):
            pkg = act._Node__package
            exe = act._Node__node_executable
            pkg_s = ''.join(p.perform(ctx) if hasattr(p, 'perform') else str(p) for p in pkg) if isinstance(pkg, list) else str(pkg)
            exe_s = ''.join(p.perform(ctx) if hasattr(p, 'perform') else str(p) for p in exe) if isinstance(exe, list) else str(exe)
            out.add((pkg_s, exe_s))
    return out


def test_robot_launch_platform_dispatch():
    try:
        _import_ros_launch()
        import launch_ros  # noqa: F401
    except ImportError as exc:
        pytest.skip(f'ROS 2 launch unavailable: {exc}')

    # Default (triton) keeps cpp_control_node + robstride_can_node, no booster adapter.
    triton_actions, triton_ctx = _eval_robot_launch({})
    triton_nodes = _node_executables(triton_actions, triton_ctx)
    assert ('motor_control_hybrid', 'cpp_control_node') in triton_nodes
    assert ('motor_control_hybrid', 'robstride_can_node') in triton_nodes
    assert ('booster_platform_adapter', 'booster_adapter_node') not in triton_nodes

    # booster_k1 / booster_t1 start booster_adapter_node + generic safety, skip Triton CAN/control.
    for plat in ('booster_k1', 'booster_t1'):
        actions, ctx = _eval_robot_launch({'platform': plat})
        nodes = _node_executables(actions, ctx)
        assert ('booster_platform_adapter', 'booster_adapter_node') in nodes
        assert ('motor_control_hybrid', 'cpp_control_node') not in nodes
        assert ('motor_control_hybrid', 'robstride_can_node') not in nodes
        # Generic humanoid_safety supervisor must be included on Booster platforms!
        from launch.actions import GroupAction
        assert any(isinstance(a, GroupAction) for a in actions)
        # Only the K1 firmware uses `default_cam`, a camera frame its own /tf lacks.
        assert (('tf2_ros', 'static_transform_publisher') in nodes) == (plat == 'booster_k1')

    with pytest.raises(ValueError, match='platform must be one of'):
        _eval_robot_launch({'platform': 'unknown_bot'})


def test_k1_camera_pitch_correction_puts_the_measured_balls_on_the_floor():
    try:
        _import_ros_launch()
    except ImportError:
        pytest.skip('ros2 launch system not installed')
    import math
    from launch.utilities import perform_substitutions
    from launch_ros.actions import Node

    def roll(args):
        actions, ctx = _eval_robot_launch({'platform': 'booster_k1', **args})
        node = next(a for a in actions if isinstance(a, Node)
                    and a._Node__node_executable == 'static_transform_publisher')
        # Node.cmd also contains ROS remaps that Jazzy only resolves at process start.
        words = [
            perform_substitutions(ctx, c) if isinstance(c, list) else str(c)
            for c in node._Node__arguments
        ]
        return float(words[words.index('--roll') + 1])

    assert roll({}) == 0.0
    tilt = roll({'booster_camera_pitch_up_deg': '2.4'})
    assert tilt == pytest.approx(math.radians(2.4), abs=1e-5)
    # Standing K1, 0.22 m ball, head level: tape distance, then the uncorrected position [m] in
    # base_link. Camera at (0.064, 0.341), soles 0.55 below base_link, body leaning back 0.93 deg.
    for tape, ahead, up in ((1.10, 1.117, -0.539), (1.38, 1.382, -0.554), (2.00, 2.050, -0.592)):
        forward, down = (ahead - 0.064) / 1.042, (0.341 - up) / 1.042
        # The roll about the optical x axis (right), with y down and z ahead.
        x = 0.064 + forward * math.cos(tilt) + down * math.sin(tilt)
        z = 0.341 - (down * math.cos(tilt) - forward * math.sin(tilt))
        assert x == pytest.approx(tape, abs=0.03)
        assert z == pytest.approx(-0.55 - tape * math.tan(math.radians(0.93)) + 0.11, abs=0.02)


def _node_params(actions, ctx, executable) -> dict:
    from launch_ros.actions import Node
    from launch_ros.utilities import evaluate_parameters

    node = next(a for a in actions if isinstance(a, Node)
                and a._Node__node_executable == executable)
    merged = {}
    for item in evaluate_parameters(ctx, node._Node__parameters):
        if isinstance(item, dict):
            merged.update(item)
    return merged


def test_mode_manager_on_booster_platforms():
    try:
        _import_ros_launch()
        from ament_index_python.packages import get_package_share_directory
        get_package_share_directory('humanoid_mode_manager')
        from launch import LaunchContext
        from launch.actions import DeclareLaunchArgument, GroupAction
        from launch_ros.actions import Node
        from launch_ros.utilities import evaluate_parameters
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f'built ROS 2 workspace unavailable: {exc}')

    # /mode_manager/state has one publisher: the adapter only without a mode manager.
    actions, ctx = _eval_robot_launch({'platform': 'booster_k1'})
    assert _node_params(actions, ctx, 'booster_adapter_node')['publish_mode_state'] is True
    assert not any(exe == 'mode_manager' for _, exe in _node_executables(actions, ctx))
    actions, ctx = _eval_robot_launch({'platform': 'booster_k1', 'mode_manager': 'true'})
    assert _node_params(actions, ctx, 'booster_adapter_node')['publish_mode_state'] is False
    params = _node_params(actions, ctx, 'mode_manager')
    assert params['controller'] == 'platform' and params['dry_run'] is True
    with pytest.raises(ValueError, match='needs enable_safety'):
        _eval_robot_launch({'platform': 'booster_k1', 'mode_manager': 'true', 'enable_safety': 'false'})

    # Only a live mode manager stands between the behaviour tree or the operator and the mux.
    mod = _load_script_module('ball_chase_launch_mode_manager', REPO_ROOT / 'perception'
                              / 'humanoid_ball_chase' / 'launch' / 'ball_chase.launch.py')
    for platform, dry_run, topic, through in (
            ('booster_k1', 'true', '/mode_manager/request', False),
            ('booster_k1', 'false', '/platform/mode_request', True),
            ('triton', 'false', '/mode_manager/request', False)):
        desc = mod.generate_launch_description()  # Parameters keep their first evaluation.
        ctx = LaunchContext()
        for ent in desc.entities:
            if isinstance(ent, DeclareLaunchArgument):
                ent.visit(ctx)
        ctx.launch_configurations.update({
            'platform': platform, 'mode_manager': 'true', 'mode_manager_dry_run': dry_run,
            'kick': 'true', 'enable_platform_mux': 'true'})
        mux = _node_params(mod._build_platform_interface_actions(ctx), ctx, 'action_mux_node')
        assert mux['mode_request_topic'] == topic
        assert mux['estop_damping'] == 'always'
        ctx.launch_configurations['booster_estop_mode'] = 'kPrepare'
        mux = _node_params(mod._build_platform_interface_actions(ctx), ctx, 'action_mux_node')
        assert mux['estop_damping'] == 'on_fall'
        tree = next(e for group in desc.entities if isinstance(group, GroupAction)
                    for e in group.get_sub_entities() if isinstance(e, Node)
                    and e._Node__node_executable == 'task_bt_node')
        params = {k: v for d in evaluate_parameters(ctx, tree._Node__parameters) for k, v in d.items()}
        assert params['publish_mode_requests'] is through
        assert params['require_mode_manager'] is True


def test_booster_launches_succeed_without_any_triton_packages(monkeypatch):
    """Simulate an isolated Booster-only install where Triton packages do not exist."""
    try:
        _import_ros_launch()
        import launch_ros  # noqa: F401
        import ament_index_python.packages as aip
        from launch import LaunchContext
        from launch.actions import DeclareLaunchArgument, OpaqueFunction
    except ImportError as exc:
        pytest.skip(f'ROS 2 launch unavailable: {exc}')

    forbidden_triton = {
        'motor_control_hybrid',
        'motor_control_interfaces',
        'humanoid_leg_description',
        'humanoid_full_body_description',
    }
    real_get_share = aip.get_package_share_directory

    def _blocked_get_share(pkg_name: str, *args, **kwargs):
        if pkg_name in forbidden_triton:
            raise aip.PackageNotFoundError(f'Triton package absent in isolated Booster env: {pkg_name}')
        return real_get_share(pkg_name, *args, **kwargs)

    monkeypatch.setattr(aip, 'get_package_share_directory', _blocked_get_share)

    # 1. robot.launch.py platform:=booster_k1 evaluates cleanly with zero Triton packages
    actions, ctx = _eval_robot_launch({'platform': 'booster_k1'})
    assert ('booster_platform_adapter', 'booster_adapter_node') in _node_executables(actions, ctx)

    # 2. ball_chase.launch.py platform:=booster_k1 DeclareLaunchArguments evaluate with zero Triton packages
    bc_mod = _load_script_module(
        'ball_chase_launch_isolated',
        REPO_ROOT / 'perception' / 'humanoid_ball_chase' / 'launch' / 'ball_chase.launch.py',
    )
    bc_desc = bc_mod.generate_launch_description()
    bc_ctx = LaunchContext()
    for ent in bc_desc.entities:
        if isinstance(ent, DeclareLaunchArgument):
            ent.visit(bc_ctx)
    bc_ctx.launch_configurations['platform'] = 'booster_k1'
    bc_nodes = _node_executables(bc_mod._build_platform_interface_actions(bc_ctx), bc_ctx)
    assert ('humanoid_vision', 'gaze_tracker_node') in bc_nodes
    assert ('humanoid_bringup', 'action_mux_node') in bc_nodes

    # booster_robot.launch.py itself is tested in triton-droids/robocup-simulations
    # (booster/ros/booster_platform_adapter/test/).


def test_ball_chase_launch_platform_dispatch():
    try:
        _import_ros_launch()
        import launch_ros  # noqa: F401
        from launch import LaunchContext
        from launch.actions import DeclareLaunchArgument
    except ImportError as exc:
        pytest.skip(f'ROS 2 launch unavailable: {exc}')

    mod = _load_script_module(
        'ball_chase_launch_under_test',
        REPO_ROOT / 'perception' / 'humanoid_ball_chase' / 'launch' / 'ball_chase.launch.py',
    )
    desc = mod.generate_launch_description()

    def _eval_loc(overrides: dict[str, str]):
        ctx = LaunchContext()
        for ent in desc.entities:
            if isinstance(ent, DeclareLaunchArgument):
                ent.visit(ctx)
        for k, v in overrides.items():
            ctx.launch_configurations[k] = v
        return _node_executables(mod._build_localization_actions(ctx), ctx)

    # Default (triton) starts leg_odometry; booster_k1 / booster_t1 skip Triton leg_odometry.
    assert any(exe == 'leg_odometry' for _, exe in _eval_loc({}))
    assert not any(exe == 'leg_odometry' for _, exe in _eval_loc({'platform': 'booster_k1'}))
    assert not any(exe == 'leg_odometry' for _, exe in _eval_loc({'platform': 'booster_t1'}))
    assert 'platform' in mod.ROBOT_FORWARD
    assert 'booster_dry_run' in mod.ROBOT_FORWARD

    def _eval_plat_if(overrides: dict[str, str]):
        ctx = LaunchContext()
        for ent in desc.entities:
            if isinstance(ent, DeclareLaunchArgument):
                ent.visit(ctx)
        for k, v in overrides.items():
            ctx.launch_configurations[k] = v
        return _node_executables(mod._build_platform_interface_actions(ctx), ctx)

    # P0/P1 wiring: default Triton launches NEITHER gaze_tracker_node NOR action_mux_node.
    assert _eval_plat_if({}) == set()
    # Non-Triton platforms automatically wire both gaze_tracker_node and action_mux_node.
    for plat in ('booster_k1', 'booster_t1'):
        nodes = _eval_plat_if({'platform': plat})
        assert ('humanoid_vision', 'gaze_tracker_node') in nodes
        assert ('humanoid_bringup', 'action_mux_node') in nodes
    # Explicit opt-in on Triton and opt-out on Booster.
    assert ('humanoid_vision', 'gaze_tracker_node') in _eval_plat_if(
        {'platform': 'triton', 'enable_gaze_tracking': 'true'}
    )
    assert ('humanoid_bringup', 'action_mux_node') in _eval_plat_if(
        {'platform': 'triton', 'enable_platform_mux': 'true'}
    )
    assert _eval_plat_if(
        {'platform': 'booster_k1', 'enable_gaze_tracking': 'false', 'enable_platform_mux': 'false'}
    ) == set()


# ------------------------------------------------------------------ 5. Package partition & build_platform.sh
def _read_manifest(path: Path) -> list[str]:
    return [
        line.strip()
        for line in path.read_text(encoding='utf-8').splitlines()
        if line.strip() and not line.strip().startswith('#')
    ]


def _discover_workspace_packages(repo_root: Path) -> set[str]:
    import xml.etree.ElementTree as ET

    ignored_roots = {'build', 'install', 'log', 'hardware', '.git'}
    names: set[str] = set()
    for pkg_xml in repo_root.rglob('package.xml'):
        rel = pkg_xml.relative_to(repo_root)
        if any(part in ignored_roots for part in rel.parts):
            continue
        root = ET.fromstring(pkg_xml.read_text(encoding='utf-8'))
        name_el = root.find('name')
        if name_el is not None and name_el.text:
            names.add(name_el.text.strip())
    # Pure-CMake non-ament library (libraries/control_core) is also built by colcon.
    if (repo_root / 'libraries' / 'control_core' / 'CMakeLists.txt').is_file():
        names.add('control_core')
    return names


def test_universal_and_platform_package_manifests_partition_workspace():
    universal = _read_manifest(REPO_ROOT / 'platforms' / 'universal_packages.txt')
    triton = _read_manifest(REPO_ROOT / 'platforms' / 'triton' / 'packages.txt')
    # The Booster packages live in triton-droids/robocup-simulations (booster/ros/), not here.

    # No duplicates within or across manifests.
    all_listed = universal + triton
    assert len(all_listed) == len(set(all_listed)), f'Duplicate package in manifests: {all_listed}'

    # Exact 1:1 coverage of every colcon-discoverable package in the workspace.
    discovered = _discover_workspace_packages(REPO_ROOT)
    assert set(all_listed) == discovered, (
        f'Manifest mismatch. Missing: {discovered - set(all_listed)}; Extra: {set(all_listed) - discovered}'
    )

    # Hard separation checks.
    assert 'motor_control_hybrid' in triton and 'motor_control_hybrid' not in universal
    assert 'booster_platform_adapter' not in discovered
    assert 'booster_platform_adapter' not in universal
    assert 'platform_interfaces' in universal


def test_build_platform_script_dry_run_selection(tmp_path, monkeypatch):
    root = tmp_path / 'repo'
    script = root / 'scripts' / 'build_platform.sh'
    script.parent.mkdir(parents=True)
    shutil.copy2(REPO_ROOT / 'scripts' / 'build_platform.sh', script)
    shutil.copytree(REPO_ROOT / 'platforms', root / 'platforms')

    # Booster targets need the robocup-simulations booster/ros directory.
    monkeypatch.delenv('BOOSTER_ROS_DIR', raising=False)
    missing = subprocess.run([str(script), 'booster', '--dry-run'], capture_output=True, text=True)
    assert missing.returncode == 2
    assert 'robocup-simulations' in missing.stderr
    sibling = tmp_path / 'robocup-simulations/booster/ros'
    (sibling / 'booster_platform_adapter').mkdir(parents=True)
    (sibling / 'booster_k1_vision').mkdir()
    for target in ('booster_k1', 'booster', 'booster_t1', 'all'):
        cmd = subprocess.check_output([str(script), target, '--dry-run'], text=True)
        assert f'--base-paths {root} {sibling}' in cmd
        packages = cmd.split('--packages-select ')[1].split()
        assert {'humanoid_robocup_game', 'booster_sdk_client', 'booster_platform_adapter'} <= set(packages)
        assert packages.count('booster_k1_vision') == (0 if target == 'booster_t1' else 1)
        assert cmd.count('colcon build') == 1

    booster_ros = tmp_path / 'booster' / 'ros'
    (booster_ros / 'booster_platform_adapter').mkdir(parents=True)
    monkeypatch.setenv('BOOSTER_ROS_DIR', str(booster_ros))

    booster_cmd = subprocess.check_output([str(script), 'booster', '--dry-run'], text=True).strip()
    assert f'--base-paths {root} {booster_ros}' in booster_cmd
    assert 'booster_k1_vision' not in booster_cmd
    assert 'booster_sdk_client' in booster_cmd
    assert '--build-base build/booster' in booster_cmd
    assert '--install-base install/booster' in booster_cmd
    assert 'platform_interfaces' in booster_cmd
    assert 'booster_platform_adapter' in booster_cmd
    assert 'motor_control_hybrid' not in booster_cmd
    assert 'motor_control_interfaces' not in booster_cmd
    assert 'humanoid_leg_description' not in booster_cmd

    booster_seq = subprocess.check_output(
        [str(script), 'booster_k1', '--sequential', '--dry-run'], text=True
    ).strip()
    assert 'MAKEFLAGS=-j1' in booster_seq
    assert '--build-base build/booster' in booster_seq
    assert '--executor sequential --parallel-workers 1' in booster_seq
    assert '-DCMAKE_BUILD_TYPE=Release' in booster_seq

    booster_shared = subprocess.check_output(
        [str(script), 'booster', '--shared', '--dry-run'], text=True
    ).strip()
    assert '--build-base' not in booster_shared

    triton_cmd = subprocess.check_output([str(script), 'triton', '--dry-run'], text=True).strip()
    assert '--build-base build/triton' in triton_cmd
    assert '--install-base install/triton' in triton_cmd
    assert 'motor_control_hybrid' in triton_cmd
    assert 'booster_platform_adapter' not in triton_cmd

    univ_cmd = subprocess.check_output([str(script), 'universal', '--dry-run'], text=True).strip()
    assert '--build-base build/universal' in univ_cmd
    assert 'platform_interfaces' in univ_cmd
    assert 'motor_control_hybrid' not in univ_cmd
    assert 'booster_platform_adapter' not in univ_cmd




@pytest.mark.parametrize('platform,package,installed,expected', [
    ('triton', 'auto', True, 'legacy'),
    ('booster_t1', 'auto', True, 'legacy'),
    ('booster_k1', 'humanoid_ball_chase', True, 'legacy'),
    ('booster_k1', 'auto', False, 'legacy'),
    ('booster_k1', 'auto', True, 'k1'),
    ('booster_k1', 'booster_k1_vision', True, 'k1'),
    ('booster_k1', 'booster_k1_vision', False, 'error'),
])
def test_ball_chase_vision_routing(monkeypatch, tmp_path, platform, package, installed, expected):
    pytest.importorskip('launch_ros')
    launch = _import_ros_launch()
    from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription

    mod = _load_script_module(
        'ball_chase_vision_routing',
        REPO_ROOT / 'perception/humanoid_ball_chase/launch/ball_chase.launch.py')
    ctx = launch.LaunchContext()
    desc = mod.generate_launch_description()
    for entity in desc.entities:
        if isinstance(entity, DeclareLaunchArgument):
            entity.visit(ctx)
    assert ctx.launch_configurations['vision_package'] == 'auto'
    assert ctx.launch_configurations['vision_params_file'] == ''
    assert ctx.launch_configurations['enable_game_compliance'] == 'false'
    from launch.actions import GroupAction
    group = next(entity for entity in desc.entities if isinstance(entity, GroupAction))
    game = next(action for action in group.get_sub_entities()
                if _node_executables([action], ctx) == {('humanoid_robocup_game', 'robocup_game_node')})
    assert not game.condition.evaluate(ctx)
    ctx.launch_configurations['enable_game_compliance'] = 'true'
    assert game.condition.evaluate(ctx)
    ctx.launch_configurations.update(platform=platform, vision_package=package)

    def lookup(name):
        assert name == 'booster_k1_vision'
        if not installed:
            raise mod.PackageNotFoundError(name)
        return str(tmp_path)

    monkeypatch.setattr(mod, 'get_package_share_directory', lookup)
    if expected == 'error':
        with pytest.raises(mod.PackageNotFoundError):
            mod._build_vision_actions(ctx, [])
        return

    actions = mod._build_vision_actions(ctx, [])
    assert len(actions) == 1
    if expected == 'legacy':
        assert _node_executables(actions, ctx) == {('humanoid_ball_chase', 'ball_chase_vision')}
    else:
        assert isinstance(actions[0], IncludeLaunchDescription)
        assert dict(actions[0].launch_arguments) == {
            'params_file': str(tmp_path / 'config' / 'k1_vision_lab_int8.yaml'),
            'enable_gaze_tracking': 'false',
        }
        ctx.launch_configurations['vision_params_file'] = '/custom/vision.yaml'
        custom = mod._build_vision_actions(ctx, [])[0]
        assert dict(custom.launch_arguments)['params_file'] == '/custom/vision.yaml'
