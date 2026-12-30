#!/usr/bin/env python3
"""Validate all platforms/*/platform_caps*.yaml manifests against the platform_caps schema.

Usage:
  python3 scripts/validate_platform_caps.py
  python3 scripts/validate_platform_caps.py platforms/triton/platform_caps.yaml
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, List

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]

_VALID_SIZE_CLASSES = ('mid', 'large')


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _check_optional_non_negative(data: dict[str, Any], key: str, prefix: str, errors: List[str]) -> None:
    if key not in data:
        errors.append(f'{prefix}.{key}: missing key')
        return
    val = data[key]
    if val is None:
        return
    if not _is_finite_number(val) or val < 0:
        errors.append(f'{prefix}.{key}: must be a non-negative number or null, got {val!r}')


def _check_optional_positive(data: dict[str, Any], key: str, prefix: str, errors: List[str]) -> None:
    if key not in data:
        errors.append(f'{prefix}.{key}: missing key')
        return
    val = data[key]
    if val is None:
        return
    if not _is_finite_number(val) or val <= 0:
        errors.append(f'{prefix}.{key}: must be a positive number or null, got {val!r}')


def _check_optional_pos_int(data: dict[str, Any], key: str, prefix: str, errors: List[str]) -> None:
    if key not in data:
        errors.append(f'{prefix}.{key}: missing key')
        return
    val = data[key]
    if val is None:
        return
    if not isinstance(val, int) or isinstance(val, bool) or val <= 0:
        errors.append(f'{prefix}.{key}: must be a positive integer or null, got {val!r}')


def validate_caps_dict(data: Any) -> List[str]:
    """Validate a parsed platform_caps YAML dictionary and return a list of errors."""
    errors: List[str] = []
    if not isinstance(data, dict):
        return ['Root document must be a YAML mapping']

    if data.get('schema_version') != 1:
        errors.append(f'schema_version must be 1, got {data.get("schema_version")!r}')

    for field in ('platform_id', 'display_name'):
        val = data.get(field)
        if not isinstance(val, str) or not val.strip():
            errors.append(f'{field} must be a non-empty string, got {val!r}')

    size_class = data.get('size_class')
    if size_class not in _VALID_SIZE_CLASSES:
        errors.append(f'size_class must be one of {_VALID_SIZE_CLASSES}, got {size_class!r}')

    if not isinstance(data.get('has_arms'), bool):
        errors.append(f'has_arms must be a boolean, got {data.get("has_arms")!r}')

    # dof
    dof = data.get('dof')
    if not isinstance(dof, dict):
        errors.append('dof must be a mapping')
    else:
        for k in ('total', 'legs', 'arms', 'head'):
            if k not in dof:
                errors.append(f'dof.{k}: missing key')
            else:
                v = dof[k]
                if v is not None and (not isinstance(v, int) or isinstance(v, bool) or v < 0):
                    errors.append(f'dof.{k}: must be a non-negative integer or null, got {v!r}')
        if all(isinstance(dof.get(k), int) for k in ('total', 'legs', 'arms', 'head')):
            if dof['total'] < dof['legs'] + dof['arms'] + dof['head']:
                errors.append('dof.total must be >= legs + arms + head')

    # locomotion
    loco = data.get('locomotion')
    if not isinstance(loco, dict):
        errors.append('locomotion must be a mapping')
    else:
        for k in ('max_vx_m_s', 'max_vy_m_s', 'max_wz_rad_s'):
            _check_optional_non_negative(loco, k, 'locomotion', errors)

    # head
    head = data.get('head')
    if not isinstance(head, dict):
        errors.append('head must be a mapping')
    else:
        hdof = head.get('dof')
        if not isinstance(hdof, int) or isinstance(hdof, bool) or hdof not in (0, 1, 2):
            errors.append(f'head.dof must be 0, 1, or 2, got {hdof!r}')
        for lo_key, hi_key in (('yaw_min_rad', 'yaw_max_rad'), ('pitch_min_rad', 'pitch_max_rad')):
            if lo_key not in head or hi_key not in head:
                errors.append(f'head.{lo_key}/{hi_key}: missing key')
                continue
            lo, hi = head[lo_key], head[hi_key]
            if lo is None and hi is None:
                continue
            if not (_is_finite_number(lo) and _is_finite_number(hi)):
                errors.append(f'head.{lo_key}/{hi_key}: both must be finite numbers or both null')
            elif lo >= hi:
                errors.append(f'head.{lo_key} ({lo}) must be < head.{hi_key} ({hi})')
        _check_optional_positive(head, 'max_yaw_speed_rad_s', 'head', errors)
        _check_optional_positive(head, 'max_pitch_speed_rad_s', 'head', errors)

    # camera
    cam = data.get('camera')
    if not isinstance(cam, dict):
        errors.append('camera must be a mapping')
    else:
        if not isinstance(cam.get('model'), str) or not cam['model'].strip():
            errors.append(f'camera.model must be a non-empty string, got {cam.get("model")!r}')
        for k in ('color_width', 'color_height', 'color_fps',
                  'depth_width', 'depth_height', 'depth_fps'):
            _check_optional_pos_int(cam, k, 'camera', errors)
        for k in ('hfov_deg', 'vfov_deg'):
            if k not in cam:
                errors.append(f'camera.{k}: missing key')
            elif cam[k] is not None:
                if not _is_finite_number(cam[k]) or not (0.0 < cam[k] < 180.0):
                    errors.append(f'camera.{k}: must be in (0, 180) or null, got {cam[k]!r}')

    # kick
    kick = data.get('kick')
    if not isinstance(kick, dict):
        errors.append('kick must be a mapping')
    else:
        if not isinstance(kick.get('supported'), bool):
            errors.append(f'kick.supported must be a boolean, got {kick.get("supported")!r}')
        _check_optional_positive(kick, 'max_distance_m', 'kick', errors)
        _check_optional_positive(kick, 'max_ball_speed_m_s', 'kick', errors)

    return errors


def validate_caps_file(path: Path) -> List[str]:
    data = yaml.safe_load(path.read_text(encoding='utf-8'))
    return validate_caps_dict(data)


def discover_caps_files(repo_root: Path = REPO_ROOT) -> List[Path]:
    return sorted((repo_root / 'platforms').glob('*/platform_caps*.yaml'))


def main(argv: List[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    paths = [Path(a) for a in args] if args else discover_caps_files(REPO_ROOT)
    if not paths:
        print('FAIL: no platform_caps*.yaml files found under platforms/')
        return 1
    failed = 0
    for path in paths:
        errs = validate_caps_file(path)
        if errs:
            failed += 1
            print(f'FAIL: {path}')
            for err in errs:
                print(f'  - {err}')
        else:
            print(f'OK: {path}')
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
