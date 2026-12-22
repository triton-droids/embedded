#!/usr/bin/env python3
"""One-command preflight diagnostic before first boot on a physical Booster K1/T1.

Checks:
  1. Installed Booster SDK / ROS 2 message packages (`booster_robotics_sdk_python`,
     `booster_msgs`, `booster_interface`, `brain`)
  2. ROS 2 DDS environment (`RMW_IMPLEMENTATION`, `ROS_DOMAIN_ID`, `ROS_LOCALHOST_ONLY`)
  3. Live `ros2 topic list -t` matching IMU, LowState, Odom, TF, FallDown, Battery,
     LocoApiTopicReq, and camera streams
  4. Prints exact ready-to-copy launch commands with detected topic overrides

Usage:
  source install/booster/setup.bash
  python3 scripts/check_booster_host.py
"""
from __future__ import annotations

import importlib
import os
import re
import subprocess
import sys

_MODULES = (
    ('booster_robotics_sdk_python', 'Native FastDDS B1LocoClient Python SDK'),
    ('booster_msgs.msg', 'robocup_demo ROS 2 RpcReqMsg transport'),
    ('booster_interface.msg', 'Booster native FallDownState / BatteryState / LowState msgs'),
    ('brain.msg', 'robocup_demo Kick reference msg (rt/kick_ball)'),
)

_TOPIC_PATTERNS = re.compile(
    r'imu|low_state|odom|tf|fall|battery|locoapi|kick|camera|color|depth|zed',
    re.IGNORECASE,
)


def _check_imports() -> dict[str, bool]:
    found: dict[str, bool] = {}
    print('=== 1. Booster Python / ROS 2 Packages ===')
    for mod, desc in _MODULES:
        try:
            importlib.import_module(mod)
            found[mod] = True
            print(f'  [OK]   {mod:30s} ({desc})')
        except Exception:
            found[mod] = False
            print(f'  [MISS] {mod:30s} ({desc})')
    return found


def _check_env() -> None:
    print('\n=== 2. ROS 2 / DDS Environment ===')
    for key in ('ROS_DISTRO', 'RMW_IMPLEMENTATION', 'ROS_DOMAIN_ID', 'ROS_LOCALHOST_ONLY', 'CYCLONEDDS_URI'):
        print(f'  {key}={os.environ.get(key, "<unset>")}')
    if os.environ.get('ROS_LOCALHOST_ONLY') == '1':
        print('  [WARN] ROS_LOCALHOST_ONLY=1 may block cross-board Booster DDS topics; use localhost_only:=0!')


def _check_topics() -> list[tuple[str, str]]:
    print('\n=== 3. Live ROS 2 Topics (filtered) ===')
    try:
        out = subprocess.check_output(
            ['ros2', 'topic', 'list', '-t'],
            text=True,
            stderr=subprocess.STDOUT,
            timeout=5.0,
        )
    except Exception as exc:
        print(f'  [WARN] Could not query `ros2 topic list -t`: {exc}')
        return []

    matches: list[tuple[str, str]] = []
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        topic = parts[0]
        types = parts[1] if len(parts) > 1 else ''
        if _TOPIC_PATTERNS.search(topic) or _TOPIC_PATTERNS.search(types):
            matches.append((topic, types))
            print(f'  {topic:42s} {types}')
    if not matches:
        print('  (No matching Booster/sensor topics visible yet)')
    return matches


def _suggest_commands(found: dict[str, bool], topics: list[tuple[str, str]]) -> None:
    print('\n=== 4. Recommended First-Boot Commands (keep robot on gantry!) ===')
    imu_topic = next(
        (t for t, ty in topics if 'sensor_msgs/msg/Imu' in ty and t not in ('/imu/data', '/imu/data_raw')),
        'rt/imu/data',
    )
    odom_topic = next(
        (t for t, ty in topics if 'nav_msgs/msg/Odometry' in ty and t != '/odom'),
        'rt/odom',
    )
    if found.get('booster_robotics_sdk_python'):
        backend = 'python_sdk'
    elif found.get('booster_msgs.msg'):
        backend = 'ros2_rpc'
    else:
        backend = 'stub'
        print('  [INFO] Neither python_sdk nor ros2_rpc detected; start with dry_run:=true.')

    prefix_arg = ''
    if any(t in ('/low_state', '/fall_down', '/battery_state') for t, _ in topics):
        prefix_arg = 'booster_topic_prefix:=/ '

    dry = 'true' if backend == 'stub' else 'false'
    print(
        '  # Step 1: Standalone Booster base (adapter + generic IMU safety):\n'
        f'  ros2 launch booster_platform_adapter booster_robot.launch.py \\\n'
        f'    platform_model:=booster_k1 dry_run:={dry} sdk_backend:={backend} \\\n'
        f'    estop_mode:=kPrepare localhost_only:=0 {prefix_arg}\\\n'
        f'    booster_imu_topic:={imu_topic} booster_odom_topic:={odom_topic} \\\n'
        f'    caps_file:=platform_caps_k1_slow.yaml\n'
    )
    print(
        '  # Step 2: Safe first-boot ball chase (slow caps 0.3/0.1/0.5, avoidance=off, kick=false):\n'
        f'  ros2 launch launch/run.launch.py profile:=booster_k1_first_boot \\\n'
        f'    booster_dry_run:={dry} booster_sdk_backend:={backend} {prefix_arg}\\\n'
        f'    booster_imu_topic:={imu_topic} booster_odom_topic:={odom_topic}'
    )


def main() -> int:
    found = _check_imports()
    _check_env()
    topics = _check_topics()
    _suggest_commands(found, topics)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
