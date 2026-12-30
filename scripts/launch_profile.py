#!/usr/bin/env python3
"""CLI helper for inspecting or launching JSON profiles in config/launch_profiles.json.

Examples:
  scripts/launch_profile.py --platform booster_k1 --mode dry_run --dry-run
  scripts/launch_profile.py --list
  scripts/launch_profile.py --show soccer_real
  scripts/launch_profile.py soccer_dry_run --dry-run
  scripts/launch_profile.py soccer_dry_run avoidance=off head_vor_gain=0.0
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
UNIVERSAL_ROOT = REPO_ROOT / 'humanoid_universal'
if (UNIVERSAL_ROOT / 'bringup' / 'humanoid_bringup').is_dir():
    sys.path.insert(0, str(UNIVERSAL_ROOT / 'bringup' / 'humanoid_bringup'))
else:
    sys.path.insert(0, str(REPO_ROOT / 'bringup' / 'humanoid_bringup'))

from humanoid_bringup.launch_profiles import (  # noqa: E402
    list_profiles, resolve_platform_profile, resolve_profile,
)


def _parse_kv(items: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items:
        if ':=' in item:
            k, v = item.split(':=', 1)
        elif '=' in item:
            k, v = item.split('=', 1)
        else:
            raise ValueError(f'Override must be key=value or key:=value, got "{item}"')
        out[k.strip()] = v.strip()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description='Inspect or launch real-port JSON profiles.')
    ap.add_argument('profile', nargs='?', default='', help='Profile name (empty uses default_profile)')
    ap.add_argument('overrides', nargs='*', help='Optional key=value or key:=value overrides')
    ap.add_argument('--platform', choices=['triton', 'booster_k1', 'booster_t1'])
    ap.add_argument('--mode', choices=['real', 'dry_run', 'rl_soccer', 'base'],
                    help='Platform launch mode (default: real)')
    ap.add_argument('--config', default=str(REPO_ROOT / 'config' / 'launch_profiles.json'),
                    help='Path to launch_profiles.json')
    ap.add_argument('--list', action='store_true', help='List available profiles and exit')
    ap.add_argument('--show', metavar='PROFILE', help='Print resolved JSON args for PROFILE and exit')
    ap.add_argument('--dry-run', action='store_true', help='Print the resolved ros2 launch command without running')
    args = ap.parse_intermixed_args()

    if args.list:
        for name, desc in list_profiles(args.config).items():
            print(f'{name:16s}  {desc}')
        return 0

    if args.mode and not args.platform:
        ap.error('--mode requires --platform')
    try:
        if args.platform or args.show is not None:
            # The optional positional profile slot holds the first override in these modes.
            items = [args.profile, *args.overrides] if args.profile else args.overrides
        if args.platform:
            if args.show is not None:
                ap.error('--platform cannot be combined with --show PROFILE')
            resolved = resolve_platform_profile(
                args.platform, args.mode or 'real', args.config, _parse_kv(items))
        elif args.show is not None:
            resolved = resolve_profile(args.show, args.config, _parse_kv(items))
        else:
            resolved = resolve_profile(args.profile or None, args.config, _parse_kv(args.overrides))
    except (ValueError, KeyError, FileNotFoundError) as exc:
        ap.error(str(exc))

    if args.show is not None:
        print(json.dumps({
            'profile': resolved.name,
            'description': resolved.description,
            'package': resolved.package,
            'launch_file': resolved.launch_file,
            'args': resolved.args,
        }, indent=2))
        return 0

    cmd = ['ros2', 'launch', resolved.package, resolved.launch_file] + [
        f'{k}:={v}' for k, v in resolved.args.items()
    ]
    if args.dry_run:
        print(' '.join(shlex.quote(c) for c in cmd))
        return 0

    os.execvp(cmd[0], cmd)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
