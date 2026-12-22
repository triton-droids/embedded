"""Real Booster Robotics SDK client implementations (optional lazy imports).

Provides two verified production transports matching upstream Booster stacks:
  1. BoosterPythonSdkClient:
       Uses `booster_robotics_sdk_python` (`ChannelFactory.Instance().Init(...)`
       and `B1LocoClient`: `ChangeMode`, `MoveCommand`/`Move`, `RotateHead`,
       `GetUp`, `VisualKick`, `Shoot`).
  2. BoosterRos2RpcClient:
       Uses the ROS 2 RPC bridge from `BoosterRobotics/robocup_demo`
       (`booster_msgs/msg/RpcReqMsg` published onto `LocoApiTopicReq`), plus
       optional `rt/kick_ball` (`brain/msg/Kick`) reference publishing.

Both backends import their Booster packages lazily at runtime so this package
continues to build and pass unit tests on hosts without the Booster SDK.
"""
from __future__ import annotations

import importlib
import uuid
from typing import Any, Callable, Optional

from .sdk_protocol import (
    GetUpVersion,
    LocoApiId,
    RobotMode,
    TOPIC_KICK_REFERENCE,
    VisualKickVersion,
    build_change_mode_body,
    build_get_up_body,
    build_move_body,
    build_rotate_head_body,
    build_rpc_header,
    build_visual_kick_body,
    loco_api_req_topic,
    resolve_robot_mode,
)

_CHANNEL_FACTORY_INITIALIZED = False


def _default_log(msg: str) -> None:  # pragma: no cover
    print(msg)


def _try_create_kick_publisher(ros_node: Any, kick_topic: str) -> tuple[Any, Any]:
    """Lazily create a publisher for `brain/msg/Kick` on `rt/kick_ball` if installed."""
    if ros_node is None:
        return None, None
    try:
        kick_mod = importlib.import_module('brain.msg')
        kick_cls = getattr(kick_mod, 'Kick')
    except (ImportError, AttributeError):
        return None, None
    return ros_node.create_publisher(kick_cls, kick_topic, 10), kick_cls


def _publish_kick_reference(
    kick_pub: Any,
    kick_cls: Any,
    ros_node: Any,
    direction_rad: float,
    ball_speed_m_s: float,
    ball_xy: Optional[tuple[float, float]] = None,
) -> bool:
    """Publish a `brain/msg/Kick` reference onto `rt/kick_ball` when available."""
    if kick_pub is None or kick_cls is None:
        return False
    msg = kick_cls()
    if hasattr(msg, 'header') and ros_node is not None:
        msg.header.stamp = ros_node.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'
    if ball_xy is not None:
        msg.x = float(ball_xy[0])
        msg.y = float(ball_xy[1])
    msg.dir = float(direction_rad)
    # Kick.msg `power` represents desired kick range/strength.
    msg.power = float(ball_speed_m_s)
    kick_pub.publish(msg)
    return True


class BoosterPythonSdkClient:
    """Real `booster_robotics_sdk_python` B1LocoClient wrapper."""

    def __init__(
        self,
        domain_id: int = 0,
        network_interface: str = '',
        robot_name: str = '',
        use_fire_and_forget_move: bool = True,
        visual_kick_version: VisualKickVersion = VisualKickVersion.kV1,
        get_up_version: GetUpVersion = GetUpVersion.kV1,
        ros_node: Any = None,
        kick_topic: str = TOPIC_KICK_REFERENCE,
        logger: Optional[Callable[[str], None]] = None,
        warn_logger: Optional[Callable[[str], None]] = None,
        sdk_module: Any = None,
    ) -> None:
        global _CHANNEL_FACTORY_INITIALIZED
        self._log = logger or _default_log
        self._warn = warn_logger or self._log
        self._ros_node = ros_node
        self._use_fire_and_forget_move = use_fire_and_forget_move
        self._visual_kick_version = visual_kick_version
        self._get_up_version = get_up_version

        sdk_module_injected = sdk_module is not None
        if not sdk_module_injected:
            try:
                sdk_module = importlib.import_module('booster_robotics_sdk_python')
            except ImportError as exc:
                raise RuntimeError(
                    'booster_robotics_sdk_python is not installed. Install BoosterRobotics '
                    'booster_robotics_sdk Python bindings on the Booster host, or run with '
                    'dry_run:=true / sdk_backend:=stub.'
                ) from exc
        self._sdk = sdk_module

        # Initialize FastDDS ChannelFactory once per process unless injected in unit tests.
        if not _CHANNEL_FACTORY_INITIALIZED or sdk_module_injected:
            factory = self._sdk.ChannelFactory.Instance()
            if network_interface:
                factory.Init(int(domain_id), str(network_interface))
            else:
                factory.Init(int(domain_id))
            _CHANNEL_FACTORY_INITIALIZED = True

        self._client = self._sdk.B1LocoClient()
        if robot_name:
            self._client.Init(str(robot_name))
        else:
            self._client.Init()

        self._kick_pub, self._kick_cls = _try_create_kick_publisher(ros_node, kick_topic)
        self._log(
            f'[BOOSTER_SDK] Connected B1LocoClient '
            f'(domain_id={domain_id}, iface={network_interface or "default"}, '
            f'robot_name={robot_name or "default"})'
        )

    def _check_ret(self, op: str, ret: Any) -> str:
        code = int(ret) if ret is not None else 0
        if code != 0:
            msg = f'[BOOSTER_SDK] {op} returned error code {code}'
            self._warn(msg)
            return msg
        return f'[BOOSTER_SDK] {op} -> OK'

    def move(self, vx: float, vy: float, vyaw: float) -> str:
        # Prefer fire-and-forget MoveCommand() when exposed by SDK to avoid RPC blocking at control rate.
        if self._use_fire_and_forget_move and hasattr(self._client, 'MoveCommand'):
            ret = self._client.MoveCommand(float(vx), float(vy), float(vyaw))
            return self._check_ret(f'MoveCommand({vx:.3f}, {vy:.3f}, {vyaw:.3f})', ret)
        ret = self._client.Move(float(vx), float(vy), float(vyaw))
        return self._check_ret(f'Move({vx:.3f}, {vy:.3f}, {vyaw:.3f})', ret)

    def rotate_head(self, pitch_rad: float, yaw_rad: float) -> str:
        ret = self._client.RotateHead(float(pitch_rad), float(yaw_rad))
        return self._check_ret(f'RotateHead(pitch={pitch_rad:.3f}, yaw={yaw_rad:.3f})', ret)

    def rotate_head_to_point(self, frame_id: str, x: float, y: float, z: float) -> str:
        msg = (
            f'[BOOSTER_SDK] RotateHead 3D point ({frame_id}: {x:.3f}, {y:.3f}, {z:.3f}) '
            'skipped: TF transform to base_link unavailable'
        )
        self._warn(msg)
        return msg

    def visual_kick(
        self,
        kick_type: str,
        foot: str,
        direction_rad: float,
        ball_speed_m_s: float,
    ) -> str:
        published_ref = _publish_kick_reference(
            self._kick_pub, self._kick_cls, self._ros_node, direction_rad, ball_speed_m_s
        )
        if hasattr(self._client, 'VisualKick'):
            version_enum = getattr(self._sdk, 'VisualKickVersion', None)
            if version_enum is not None:
                ver = getattr(version_enum, self._visual_kick_version.name)
                ret = self._client.VisualKick(True, ver)
            else:
                ret = self._client.VisualKick(True)
            return self._check_ret(
                f'VisualKick(start=True, type={kick_type}, foot={foot}, ref_pub={published_ref})',
                ret,
            )
        if hasattr(self._client, 'SendApiRequest'):
            api_enum = getattr(self._sdk, 'LocoApiId', None)
            api_id = getattr(api_enum, 'kVisualKick', int(LocoApiId.kVisualKick))
            ret = self._client.SendApiRequest(
                api_id,
                build_visual_kick_body(True, self._visual_kick_version),
            )
            return self._check_ret(
                f'SendApiRequest(kVisualKick, type={kick_type}, foot={foot}, ref_pub={published_ref})',
                ret,
            )
        if hasattr(self._client, 'Shoot'):
            ret = self._client.Shoot()
            return self._check_ret(f'Shoot(type={kick_type}, foot={foot})', ret)
        msg = '[BOOSTER_SDK] Neither VisualKick nor SendApiRequest/Shoot available on B1LocoClient'
        self._warn(msg)
        return msg

    def stop_visual_kick(self) -> str:
        if hasattr(self._client, 'VisualKick'):
            version_enum = getattr(self._sdk, 'VisualKickVersion', None)
            if version_enum is not None:
                ver = getattr(version_enum, self._visual_kick_version.name)
                ret = self._client.VisualKick(False, ver)
            else:
                ret = self._client.VisualKick(False)
            return self._check_ret('VisualKick(start=False)', ret)
        if hasattr(self._client, 'SendApiRequest'):
            api_enum = getattr(self._sdk, 'LocoApiId', None)
            api_id = getattr(api_enum, 'kVisualKick', int(LocoApiId.kVisualKick))
            ret = self._client.SendApiRequest(
                api_id,
                build_visual_kick_body(False, self._visual_kick_version),
            )
            return self._check_ret('SendApiRequest(kVisualKick, start=False)', ret)
        return '[BOOSTER_SDK] VisualKick(start=False) skipped: API unavailable'

    def get_up(self) -> str:
        version_enum = getattr(self._sdk, 'GetUpVersion', None)
        if version_enum is not None and self._get_up_version != GetUpVersion.kV1:
            ver = getattr(version_enum, self._get_up_version.name)
            ret = self._client.GetUp(ver)
        else:
            ret = self._client.GetUp()
        return self._check_ret('GetUp()', ret)

    def change_mode(self, mode_name: str) -> str:
        mode = resolve_robot_mode(mode_name)
        sdk_mode_enum = getattr(self._sdk, 'RobotMode', None)
        if sdk_mode_enum is not None and hasattr(sdk_mode_enum, mode.name):
            sdk_mode = getattr(sdk_mode_enum, mode.name)
        else:
            sdk_mode = int(mode)
        ret = self._client.ChangeMode(sdk_mode)
        return self._check_ret(f'ChangeMode({mode.name})', ret)

    def get_mode(self) -> Optional[RobotMode]:
        """Query current RobotMode via B1LocoClient.GetMode when exposed by the SDK."""
        if not hasattr(self._client, 'GetMode'):
            return None
        try:
            resp_cls = getattr(self._sdk, 'GetModeResponse', None)
            if resp_cls is not None:
                resp = resp_cls()
                ret = self._client.GetMode(resp)
                if int(ret) != 0:
                    return None
                raw_mode = getattr(resp, 'mode', None)
            else:
                raw_mode = self._client.GetMode()
            if raw_mode is None:
                return None
            if isinstance(raw_mode, RobotMode):
                return raw_mode
            if hasattr(raw_mode, 'name') and raw_mode.name in (m.name for m in RobotMode):
                return RobotMode[raw_mode.name]
            return RobotMode(int(raw_mode))
        except Exception:
            return None


class BoosterRos2RpcClient:
    """Real ROS 2 RPC client matching BoosterRobotics/robocup_demo RobotClient.

    Publishes `booster_msgs/msg/RpcReqMsg` onto `LocoApiTopic[<robot_name>]Req`
    with exact `LocoApiId` headers and JSON parameter bodies.
    """

    def __init__(
        self,
        ros_node: Any,
        robot_name: str = '',
        visual_kick_version: VisualKickVersion = VisualKickVersion.kV1,
        get_up_version: GetUpVersion = GetUpVersion.kV1,
        kick_topic: str = TOPIC_KICK_REFERENCE,
        logger: Optional[Callable[[str], None]] = None,
        warn_logger: Optional[Callable[[str], None]] = None,
        rpc_msg_cls: Any = None,
    ) -> None:
        self._ros_node = ros_node
        self._log = logger or _default_log
        self._warn = warn_logger or self._log
        self._visual_kick_version = visual_kick_version
        self._get_up_version = get_up_version

        if rpc_msg_cls is None:
            try:
                rpc_mod = importlib.import_module('booster_msgs.msg')
                rpc_msg_cls = getattr(rpc_mod, 'RpcReqMsg')
            except (ImportError, AttributeError) as exc:
                raise RuntimeError(
                    'booster_msgs (RpcReqMsg) is not installed. Build BoosterRobotics '
                    'booster_msgs/booster_ros2_interface on the Booster host, or run with '
                    'dry_run:=true / sdk_backend:=stub.'
                ) from exc
        self._rpc_cls = rpc_msg_cls
        self.rpc_topic = loco_api_req_topic(robot_name)
        self._pub = ros_node.create_publisher(self._rpc_cls, self.rpc_topic, 10)
        self._kick_pub, self._kick_cls = _try_create_kick_publisher(ros_node, kick_topic)
        self._log(f'[BOOSTER_ROS2_RPC] Publishing RpcReqMsg on {self.rpc_topic}')

    def _send_rpc(self, api_id: LocoApiId, body: str) -> str:
        msg = self._rpc_cls()
        msg.uuid = uuid.uuid4().hex
        msg.header = build_rpc_header(api_id)
        msg.body = body
        self._pub.publish(msg)
        return f'[BOOSTER_ROS2_RPC] {api_id.name}({int(api_id)}) {body}'

    def move(self, vx: float, vy: float, vyaw: float) -> str:
        return self._send_rpc(LocoApiId.kMove, build_move_body(vx, vy, vyaw))

    def rotate_head(self, pitch_rad: float, yaw_rad: float) -> str:
        return self._send_rpc(LocoApiId.kRotateHead, build_rotate_head_body(pitch_rad, yaw_rad))

    def rotate_head_to_point(self, frame_id: str, x: float, y: float, z: float) -> str:
        msg = (
            f'[BOOSTER_ROS2_RPC] RotateHead 3D point ({frame_id}: {x:.3f}, {y:.3f}, {z:.3f}) '
            'skipped: TF transform to base_link unavailable'
        )
        self._warn(msg)
        return msg

    def visual_kick(
        self,
        kick_type: str,
        foot: str,
        direction_rad: float,
        ball_speed_m_s: float,
    ) -> str:
        _publish_kick_reference(
            self._kick_pub, self._kick_cls, self._ros_node, direction_rad, ball_speed_m_s
        )
        return self._send_rpc(
            LocoApiId.kVisualKick,
            build_visual_kick_body(True, self._visual_kick_version),
        )

    def stop_visual_kick(self) -> str:
        return self._send_rpc(
            LocoApiId.kVisualKick,
            build_visual_kick_body(False, self._visual_kick_version),
        )

    def get_up(self) -> str:
        return self._send_rpc(LocoApiId.kGetUp, build_get_up_body(self._get_up_version))

    def change_mode(self, mode_name: str) -> str:
        mode = resolve_robot_mode(mode_name)
        return self._send_rpc(LocoApiId.kChangeMode, build_change_mode_body(mode))

    def get_mode(self) -> Optional[RobotMode]:
        return None
