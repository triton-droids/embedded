"""Verified Booster Robotics SDK protocol constants and JSON payload builders.

All enum values, API IDs, JSON keys, and topic names are verified directly
against upstream repositories:
  - BoosterRobotics/booster_robotics_sdk:
      include/booster/robot/b1/b1_loco_api.hpp
      include/booster/robot/b1/b1_api_const.hpp
      include/booster/robot/common/robot_shared.hpp
      example/low_level/battery_state_subscriber.cpp
  - BoosterRobotics/robocup_demo:
      src/brain/src/robot_client.cpp
      src/brain/msg/Kick.msg
      src/interface/booster_ros2_interface/msg/FallDownState.msg
      src/interface/booster_msgs/msg/RpcReqMsg.msg
"""
from __future__ import annotations

from enum import IntEnum
import json
from typing import Any


class LocoApiId(IntEnum):
    """Exact RPC API IDs from booster/robot/b1/b1_loco_api.hpp."""

    kChangeMode = 2000
    kMove = 2001
    kRotateHead = 2004
    kWaveHand = 2005
    kRotateHeadWithDirection = 2006
    kLieDown = 2007
    kGetUp = 2008
    kGetMode = 2017
    kGetStatus = 2018
    kShoot = 2024
    kGetUpWithMode = 2025
    kResetOdometry = 2031
    kVisualKick = 2038
    kRotateHeadWithTime = 2043


class RobotMode(IntEnum):
    """Exact mode IDs from booster/robot/common/robot_shared.hpp."""

    kUnknown = -1
    kDamping = 0
    kPrepare = 1
    kWalking = 2
    kCustom = 3
    kSoccer = 4


class GetUpVersion(IntEnum):
    """GetUpVersion from b1_loco_api.hpp (kV2 is K1-only; kV1 works on K1/T1/T2)."""

    kV1 = 0
    kV2 = 1


class VisualKickVersion(IntEnum):
    """VisualKickVersion from b1_loco_api.hpp."""

    kV1 = 0
    kV2 = 1


class FallDownStateCode(IntEnum):
    """Exact state codes from booster_interface/msg/FallDownState.msg."""

    IS_READY = 0
    IS_FALLING = 1
    HAS_FALLEN = 2
    IS_GETTING_UP = 3


ROBOT_MODE_BY_NAME: dict[str, RobotMode] = {
    'kUnknown': RobotMode.kUnknown,
    'kDamping': RobotMode.kDamping,
    'kPrepare': RobotMode.kPrepare,
    'kWalking': RobotMode.kWalking,
    'kCustom': RobotMode.kCustom,
    'kSoccer': RobotMode.kSoccer,
}

# Verified native DDS/ROS topic constants from b1_api_const.hpp & robocup_demo
TOPIC_ROS_IMU = 'rt/imu/data'
TOPIC_ROS_ODOM = 'rt/odom'
TOPIC_ROS_JOINT_STATES = 'rt/joint_states'
TOPIC_TF = 'rt/tf'
TOPIC_LOW_STATE = 'rt/low_state'
TOPIC_FALL_DOWN = 'rt/fall_down'
TOPIC_BATTERY_STATE = 'rt/battery_state'
TOPIC_KICK_REFERENCE = 'rt/kick_ball'
TOPIC_ROBOT_STATES = 'rt/robot_states'
TOPIC_LOCO_API_REQ_PREFIX = 'LocoApiTopic'


def loco_api_req_topic(robot_name: str = '') -> str:
    """Return ROS 2 RpcReqMsg topic matching robocup_demo RobotClient::init()."""
    suffix = f'/{robot_name.strip()}' if robot_name.strip() else ''
    return f'{TOPIC_LOCO_API_REQ_PREFIX}{suffix}Req'


def build_rpc_header(api_id: LocoApiId) -> str:
    return json.dumps({'api_id': int(api_id)}, separators=(',', ':'))


def build_change_mode_body(mode: RobotMode) -> str:
    return json.dumps({'mode': int(mode)}, separators=(',', ':'))


def build_move_body(vx: float, vy: float, vyaw: float) -> str:
    return json.dumps(
        {'vx': float(vx), 'vy': float(vy), 'vyaw': float(vyaw)},
        separators=(',', ':'),
    )


def build_rotate_head_body(pitch: float, yaw: float) -> str:
    return json.dumps(
        {'pitch': float(pitch), 'yaw': float(yaw)},
        separators=(',', ':'),
    )


def build_get_up_body(version: GetUpVersion = GetUpVersion.kV1) -> str:
    return json.dumps({'version': int(version)}, separators=(',', ':'))


def build_visual_kick_body(
    start: bool,
    version: VisualKickVersion = VisualKickVersion.kV1,
) -> str:
    return json.dumps(
        {'start': bool(start), 'version': int(version)},
        separators=(',', ':'),
    )


def resolve_robot_mode(mode_name: str) -> RobotMode:
    if mode_name not in ROBOT_MODE_BY_NAME:
        raise ValueError(
            f'Unknown Booster RobotMode {mode_name!r}; expected one of {tuple(ROBOT_MODE_BY_NAME)}'
        )
    return ROBOT_MODE_BY_NAME[mode_name]


def parse_rpc_payload(api_id: LocoApiId, body: str) -> dict[str, Any]:
    return {'api_id': int(api_id), 'body': json.loads(body) if body else {}}
