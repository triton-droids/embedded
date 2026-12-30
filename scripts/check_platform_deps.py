#!/usr/bin/env python3
"""Delegate platform-dependency boundary check to the humanoid_universal submodule."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TARGET = REPO_ROOT / 'humanoid_universal' / 'scripts' / 'check_platform_deps.py'


def main() -> int:
    if not TARGET.is_file():
        print(
            'ERROR: humanoid_universal submodule not initialized.\n'
            '       Run: git submodule update --init humanoid_universal',
            file=sys.stderr,
        )
        return 2
    return subprocess.call([sys.executable, str(TARGET), *sys.argv[1:]])


if __name__ == '__main__':
    raise SystemExit(main())
