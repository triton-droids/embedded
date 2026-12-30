"""Triton manifests, build_platform.sh and the Triton launch on top of humanoid_universal."""
from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
UNIVERSAL_ROOT = REPO_ROOT / 'humanoid_universal'
if not (UNIVERSAL_ROOT / 'platforms' / 'universal_packages.txt').is_file():
    pytest.fail('humanoid_universal is empty; run: git submodule update --init humanoid_universal',
                pytrace=False)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_triton_platform_caps_are_valid():
    validator = _load_module(
        'validate_platform_caps', REPO_ROOT / 'scripts' / 'validate_platform_caps.py')
    files = validator.discover_caps_files(REPO_ROOT)
    assert REPO_ROOT / 'platforms' / 'triton' / 'platform_caps.yaml' in files
    for path in files:
        errors = validator.validate_caps_file(path)
        assert errors == [], f'{path}: {errors}'


def test_robot_launch_defaults_to_the_triton_stack():
    pytest.importorskip('launch_ros')
    from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
    from launch import LaunchContext
    from launch.actions import DeclareLaunchArgument, OpaqueFunction
    from launch.utilities import perform_substitutions
    from launch_ros.actions import Node
    try:
        for package in ('motor_control_hybrid', 'humanoid_leg_description'):
            get_package_share_directory(package)
    except PackageNotFoundError as exc:
        pytest.skip(f'built Triton workspace unavailable: {exc}')

    mod = _load_module('robot_launch_under_test', UNIVERSAL_ROOT / 'bringup' / 'humanoid_bringup'
                       / 'launch' / 'robot.launch.py')
    desc = mod.generate_launch_description()
    ctx = LaunchContext()
    for entity in desc.entities:
        if isinstance(entity, DeclareLaunchArgument):
            entity.visit(ctx)
    # The last OpaqueFunction is robot_stack.
    actions = [e for e in desc.entities if isinstance(e, OpaqueFunction)][-1].execute(ctx)

    def text(value):
        return value if isinstance(value, str) else perform_substitutions(ctx, value)

    nodes = {(text(a.node_package), text(a.node_executable)) for a in actions if isinstance(a, Node)}
    assert ('motor_control_hybrid', 'cpp_control_node') in nodes
    assert ('motor_control_hybrid', 'robstride_can_node') in nodes
    assert ('booster_platform_adapter', 'booster_adapter_node') not in nodes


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
    universal = _read_manifest(UNIVERSAL_ROOT / 'platforms' / 'universal_packages.txt')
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
    universal = root / 'humanoid_universal'
    unset = subprocess.run([str(script), 'universal', '--dry-run'], capture_output=True, text=True)
    assert unset.returncode == 2
    assert 'submodule' in unset.stderr
    shutil.copytree(UNIVERSAL_ROOT / 'platforms', universal / 'platforms')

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
        assert f'--base-paths {root} {universal} {sibling}' in cmd
        packages = cmd.split('--packages-select ')[1].split()
        assert {'humanoid_robocup_game', 'booster_sdk_client', 'booster_platform_adapter'} <= set(packages)
        assert packages.count('booster_k1_vision') == (0 if target == 'booster_t1' else 1)
        assert cmd.count('colcon build') == 1

    booster_ros = tmp_path / 'booster' / 'ros'
    (booster_ros / 'booster_platform_adapter').mkdir(parents=True)
    monkeypatch.setenv('BOOSTER_ROS_DIR', str(booster_ros))

    booster_cmd = subprocess.check_output([str(script), 'booster', '--dry-run'], text=True).strip()
    assert f'--base-paths {root} {universal} {booster_ros}' in booster_cmd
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
