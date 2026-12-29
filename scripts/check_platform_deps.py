#!/usr/bin/env python3
"""Verify the hard architectural rule: the generic layer must not include or import
any robot platform SDK or hardware-specific driver package.

Usage:
  python3 scripts/check_platform_deps.py
"""
from __future__ import annotations

import ast
import re
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]

# Forbidden platform SDK / driver identifiers in generic-layer imports or #includes.
FORBIDDEN_TOKENS: tuple[str, ...] = (
    'robstride',
    'encos',
    'motor_control_hybrid',
    'motor_control_interfaces',
    'control_core',
    'humanoid_leg_description',
    'humanoid_full_body_description',
    'sts3215',
    'pico_head_bridge',
    'pico_head_stream_mpy',
    'booster_robotics_sdk',
    'booster_interface',
    'booster_platform_adapter',
    'booster_sdk_client',
    'unitree_sdk2',
    'unitree_go',
    'unitree_hg',
)

# Files and directories belonging to the cross-platform generic layer.
GENERIC_SOURCE_PATHS: tuple[str, ...] = (
    'control/humanoid_robocup_game/humanoid_robocup_game',
    'control/humanoid_task_bt/src',
    'control/humanoid_task_bt/include',
    'control/humanoid_task_bt/scripts',
    'control/humanoid_mode_manager/humanoid_mode_manager/core',
    'perception/humanoid_ball_chase/humanoid_ball_chase',
    'perception/humanoid_obstacle_cpp/src',
    'perception/humanoid_obstacle_cpp/include',
    'perception/humanoid_vision/algorithm',
    'perception/humanoid_vision/src/ball_detection_node.cpp',
    'perception/humanoid_vision/src/gaze_tracker_node.cpp',
    'perception/humanoid_vision/src/image_viewer_node.cpp',
    'perception/humanoid_vision/src/track_node.cpp',
    'bringup/humanoid_bringup/humanoid_bringup/action_mux_node.py',
    'perception/humanoid_localization/humanoid_localization/ball_ekf.py',
    'perception/humanoid_localization/humanoid_localization/causal_tracker.py',
    'perception/humanoid_localization/humanoid_localization/depth_projection.py',
    'perception/humanoid_localization/humanoid_localization/feature_projection.py',
    'perception/humanoid_localization/humanoid_localization/field_model.py',
    'perception/humanoid_localization/humanoid_localization/field_node.py',
    'perception/humanoid_localization/humanoid_localization/fusion.py',
    'perception/humanoid_localization/humanoid_localization/mcl.py',
    'perception/humanoid_localization/humanoid_localization/node.py',
    'perception/humanoid_localization/humanoid_localization/vio_stream.py',
    'perception/humanoid_localization_cpp/src/vio_fusion.cpp',
    'perception/humanoid_localization_cpp/src/vio_localizer_node.cpp',
    'safety/humanoid_safety/humanoid_safety/checks/base.py',
    'safety/humanoid_safety/humanoid_safety/checks/supervisor.py',
    'safety/humanoid_safety/humanoid_safety/checks/imu.py',
    'safety/humanoid_safety/humanoid_safety/checks/power.py',
    'safety/humanoid_safety_cpp/src',
    'safety/humanoid_safety_cpp/include',
    'scripts/cyber_hud',
    'evaluation/bt_jetson/tools',
)

# Universal packages whose package.xml must remain free of platform-specific deps.
GENERIC_PACKAGE_XMLS: tuple[str, ...] = (
    'control/platform_interfaces/package.xml',
    'control/humanoid_robocup_game/package.xml',
    'control/humanoid_task_bt/package.xml',
    'control/humanoid_mode_manager/package.xml',
    'perception/humanoid_ball_chase/package.xml',
    'perception/humanoid_localization/package.xml',
    'perception/humanoid_localization_cpp/package.xml',
    'perception/humanoid_obstacle_cpp/package.xml',
    'perception/humanoid_vision/package.xml',
    'safety/humanoid_safety/package.xml',
    'safety/humanoid_safety_cpp/package.xml',
    'bringup/humanoid_bringup/package.xml',
)

# Explicit platform-specific bench helper scripts living inside generic tool trees
# (documented in docs/architecture/platform_layers.md).
EXCLUDED_PLATFORM_HELPERS: frozenset[str] = frozenset({
    'evaluation/bt_jetson/tools/fake_motors_runner.py',  # Triton vcan RobStride bench emulator
    'evaluation/bt_jetson/tools/startup_trace.py',       # Triton control_core startup tracer
    'evaluation/bt_jetson/tools/system_monitor.py',      # Triton motor telemetry bench monitor
    'evaluation/bt_jetson/tools/test_operator.py',       # Triton motor_control_interfaces test helper
})

_CPP_SUFFIXES = {'.c', '.cc', '.cpp', '.cxx', '.h', '.hh', '.hpp', '.hxx'}
_CPP_INCLUDE_RE = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]')


@dataclass(frozen=True)
class Violation:
    path: str
    line: int
    dependency: str
    matched_token: str

    def format(self) -> str:
        return (
            f'{self.path}:{self.line}: forbidden platform dependency '
            f'"{self.dependency}" (matched "{self.matched_token}")'
        )


def _match_forbidden(target: str, tokens: Sequence[str] = FORBIDDEN_TOKENS) -> str | None:
    lowered = target.lower()
    for token in tokens:
        if token in lowered:
            return token
    return None


def scan_python_source(
    source: str,
    path_label: str,
    tokens: Sequence[str] = FORBIDDEN_TOKENS,
) -> List[Violation]:
    """Inspect Python AST imports for forbidden platform modules."""
    violations: List[Violation] = []
    tree = ast.parse(source, filename=path_label)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                hit = _match_forbidden(alias.name, tokens)
                if hit:
                    violations.append(Violation(path_label, node.lineno, alias.name, hit))
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ''
            candidates = [mod] + [f'{mod}.{a.name}' if mod else a.name for a in node.names]
            for cand in candidates:
                hit = _match_forbidden(cand, tokens)
                if hit:
                    violations.append(Violation(path_label, node.lineno, cand, hit))
                    break
    return violations


def scan_cpp_source(
    source: str,
    path_label: str,
    tokens: Sequence[str] = FORBIDDEN_TOKENS,
) -> List[Violation]:
    """Inspect C/C++ #include directives for forbidden platform headers."""
    violations: List[Violation] = []
    for lineno, line in enumerate(source.splitlines(), start=1):
        match = _CPP_INCLUDE_RE.match(line)
        if not match:
            continue
        header = match.group(1)
        hit = _match_forbidden(header, tokens)
        if hit:
            violations.append(Violation(path_label, lineno, header, hit))
    return violations


def scan_package_xml(
    xml_text: str,
    path_label: str,
    tokens: Sequence[str] = FORBIDDEN_TOKENS,
) -> List[Violation]:
    """Inspect ROS 2 package.xml dependency tags for forbidden platform packages."""
    violations: List[Violation] = []
    root = ET.fromstring(xml_text)
    dep_tags = {'depend', 'build_depend', 'build_export_depend', 'exec_depend', 'test_depend'}
    for elem in root:
        if elem.tag in dep_tags and elem.text:
            dep = elem.text.strip()
            hit = _match_forbidden(dep, tokens)
            if hit:
                violations.append(Violation(path_label, 1, dep, hit))
    return violations


def _iter_source_files(root: Path, rel_paths: Iterable[str]) -> List[Path]:
    files: List[Path] = []
    for rel in rel_paths:
        target = root / rel
        if not target.exists():
            continue
        if target.is_file():
            files.append(target)
        else:
            for item in sorted(target.rglob('*')):
                if not item.is_file():
                    continue
                if '__pycache__' in item.parts or 'test' in item.parts:
                    continue
                if item.suffix == '.py' or item.suffix in _CPP_SUFFIXES:
                    files.append(item)
    return files


def check_repository(repo_root: Path = REPO_ROOT) -> tuple[int, List[Violation]]:
    """Scan all generic-layer source files and package manifests under repo_root."""
    violations: List[Violation] = []
    scanned = 0
    for path in _iter_source_files(repo_root, GENERIC_SOURCE_PATHS):
        rel = str(path.relative_to(repo_root))
        if rel in EXCLUDED_PLATFORM_HELPERS:
            continue
        text = path.read_text(encoding='utf-8', errors='replace')
        scanned += 1
        if path.suffix == '.py':
            violations.extend(scan_python_source(text, rel))
        elif path.suffix in _CPP_SUFFIXES:
            violations.extend(scan_cpp_source(text, rel))

    for rel_xml in GENERIC_PACKAGE_XMLS:
        xml_path = repo_root / rel_xml
        if xml_path.is_file():
            scanned += 1
            violations.extend(scan_package_xml(xml_path.read_text(encoding='utf-8'), rel_xml))

    return scanned, violations


def main() -> int:
    scanned, violations = check_repository(REPO_ROOT)
    if violations:
        print(f'FAIL: found {len(violations)} platform dependency violation(s) across {scanned} files:')
        for v in violations:
            print('  ' + v.format())
        return 1
    print(f'OK: checked {scanned} generic-layer files; zero forbidden platform dependencies found.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
