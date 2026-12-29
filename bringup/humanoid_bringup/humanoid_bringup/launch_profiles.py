"""JSON-driven launch profile loader for real-port-from-sim.

Allows editing launch arguments in a single JSON file (config/launch_profiles.json)
instead of passing dozens of `key:=value` flags on every `ros2 launch` invocation.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True)
class ResolvedProfile:
    name: str
    description: str
    package: str
    launch_file: str
    args: dict[str, str]


def default_config_path() -> Path:
    """Locate `<repo_root>/config/launch_profiles.json` relative to this package or cwd."""
    here = Path(__file__).resolve()
    for parent in [here.parent, *here.parents]:
        candidate = parent / 'config' / 'launch_profiles.json'
        if candidate.is_file():
            return candidate
    cwd_candidate = Path.cwd() / 'config' / 'launch_profiles.json'
    if cwd_candidate.is_file():
        return cwd_candidate
    raise FileNotFoundError(
        'Could not locate config/launch_profiles.json; pass config:=/path/to/launch_profiles.json'
    )


def format_launch_value(value: Any) -> str:
    """Convert JSON scalar/list values to ROS 2 launch argument strings."""
    if isinstance(value, bool):
        return 'true' if value else 'false'
    if value is None:
        return ''
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        return value
    if isinstance(value, (list, dict)):
        return json.dumps(value, separators=(',', ':'))
    raise TypeError(f'Unsupported launch arg value type: {type(value).__name__}')


def load_profiles_document(config_path: str | Path | None = None) -> dict[str, Any]:
    path = Path(config_path) if config_path else default_config_path()
    if not path.is_file():
        raise FileNotFoundError(f'Launch profile JSON not found: {path}')
    doc = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(doc, dict) or not isinstance(doc.get('profiles'), dict):
        raise ValueError(f'Invalid launch profile JSON (missing "profiles" object): {path}')
    return doc


def list_profiles(config_path: str | Path | None = None) -> dict[str, str]:
    doc = load_profiles_document(config_path)
    return {
        name: str(spec.get('description', ''))
        for name, spec in doc['profiles'].items()
        if isinstance(spec, dict)
    }


def resolve_platform_profile(
    platform: str,
    mode: str = 'real',
    config_path: str | Path | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> ResolvedProfile:
    """Resolve a platform and mode through the same inheritance as named profiles."""
    doc = load_profiles_document(config_path)
    defaults = doc.get('platform_defaults', {})
    if platform not in defaults:
        raise ValueError(f'Unknown platform "{platform}". Available: {", ".join(sorted(defaults))}')
    modes = defaults[platform]
    if mode not in modes:
        raise ValueError(f'Unsupported mode "{mode}" for {platform}. Available: {", ".join(sorted(modes))}')
    return _resolve_profile(doc, modes[mode], overrides)


def resolve_profile(
    profile_name: str | None = None,
    config_path: str | Path | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> ResolvedProfile:
    """Resolve a named profile with `extends` inheritance and optional overrides.

    Precedence: `overrides` > child profile `args` > parent profile `args`.
    """
    return _resolve_profile(load_profiles_document(config_path), profile_name, overrides)


def _resolve_profile(
    doc: dict[str, Any],
    profile_name: str | None,
    overrides: Mapping[str, Any] | None,
) -> ResolvedProfile:
    profiles = doc['profiles']
    name = (profile_name or doc.get('default_profile') or '').strip()
    if not name:
        raise ValueError('No profile specified and no "default_profile" set in JSON')
    if name not in profiles:
        available = ', '.join(sorted(profiles))
        raise KeyError(f'Unknown launch profile "{name}". Available: {available}')

    chain: list[tuple[str, dict[str, Any]]] = []
    seen: set[str] = set()
    cur = name
    while cur:
        if cur in seen:
            raise ValueError(f'Circular profile inheritance detected at "{cur}"')
        seen.add(cur)
        spec = profiles.get(cur)
        if not isinstance(spec, dict):
            raise ValueError(f'Profile "{cur}" must be a JSON object')
        chain.append((cur, spec))
        parent = spec.get('extends')
        if parent is not None and parent not in profiles:
            raise KeyError(f'Profile "{cur}" extends unknown profile "{parent}"')
        cur = parent

    package = ''
    launch_file = ''
    description = ''
    merged_args: dict[str, str] = {}

    for _, spec in reversed(chain):
        if spec.get('package'):
            package = str(spec['package'])
        if spec.get('launch_file'):
            launch_file = str(spec['launch_file'])
        if 'description' in spec:
            description = str(spec['description'])
        raw_args = spec.get('args', {})
        if not isinstance(raw_args, dict):
            raise ValueError(f'Profile "args" must be a JSON object in "{name}"')
        for k, v in raw_args.items():
            merged_args[str(k)] = format_launch_value(v)

    if overrides:
        for k, v in overrides.items():
            merged_args[str(k)] = format_launch_value(v)

    if not package or not launch_file:
        raise ValueError(f'Profile "{name}" must define "package" and "launch_file"')

    return ResolvedProfile(
        name=name,
        description=description,
        package=package,
        launch_file=launch_file,
        args=merged_args,
    )
