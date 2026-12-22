"""SDK-free interface and dry-run stub for Booster K1/T1 (B1LocoClient).

Replace or subclass BoosterSdkInterface with a real booster_robotics_sdk wrapper
when deploying on Booster K1/T1 hardware (see platforms/booster/README.md and
BoosterRobotics/robocup_demo).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Protocol

from .sdk_protocol import RobotMode


@dataclass(frozen=True)
class SdkCallRecord:
    """Recorded SDK call emitted by the dry-run stub (for logging and tests)."""

    api: str
    args: dict[str, object]
    formatted: str


class BoosterSdkInterface(Protocol):
    """Minimal Booster B1LocoClient call surface required by BoosterAdapterNode."""

    def move(self, vx: float, vy: float, vyaw: float) -> str: ...
    def rotate_head(self, pitch_rad: float, yaw_rad: float) -> str: ...
    def rotate_head_to_point(self, frame_id: str, x: float, y: float, z: float) -> str: ...
    def visual_kick(
        self,
        kick_type: str,
        foot: str,
        direction_rad: float,
        ball_speed_m_s: float,
    ) -> str: ...
    def stop_visual_kick(self) -> str: ...
    def get_up(self) -> str: ...
    def change_mode(self, mode_name: str) -> str: ...
    def get_mode(self) -> Optional[RobotMode]: ...


class BoosterSdkStub:
    """Dry-run stub logging exact Booster SDK methods without importing booster_robotics_sdk."""

    def __init__(self, logger: Optional[Callable[[str], None]] = None) -> None:
        self._logger = logger
        self.calls: List[SdkCallRecord] = []

    def _emit(self, api: str, args: dict[str, object], formatted: str) -> str:
        rec = SdkCallRecord(api=api, args=args, formatted=formatted)
        self.calls.append(rec)
        if self._logger is not None:
            self._logger(formatted)
        return formatted

    def move(self, vx: float, vy: float, vyaw: float) -> str:
        # TODO(booster_robotics_sdk): call B1LocoClient::Move(vx, vy, vyaw)
        msg = (
            f'[BOOSTER_SDK_STUB] B1LocoClient::Move('
            f'vx={vx:.3f}, vy={vy:.3f}, vyaw={vyaw:.3f})'
        )
        return self._emit('Move', {'vx': vx, 'vy': vy, 'vyaw': vyaw}, msg)

    def rotate_head(self, pitch_rad: float, yaw_rad: float) -> str:
        # TODO(booster_robotics_sdk): call B1LocoClient::RotateHead(pitch_rad, yaw_rad)
        msg = (
            f'[BOOSTER_SDK_STUB] B1LocoClient::RotateHead('
            f'pitch={pitch_rad:.3f}, yaw={yaw_rad:.3f})'
        )
        return self._emit('RotateHead', {'pitch': pitch_rad, 'yaw': yaw_rad}, msg)

    def rotate_head_to_point(self, frame_id: str, x: float, y: float, z: float) -> str:
        # TODO(booster_robotics_sdk): transform 3D target via TF into head/trunk frame,
        # then invoke B1LocoClient::RotateHead(pitch, yaw) or RotateHeadWithDirection().
        msg = (
            f'[BOOSTER_SDK_STUB] B1LocoClient::RotateHead('
            f'point_frame={frame_id}, x={x:.3f}, y={y:.3f}, z={z:.3f})'
        )
        return self._emit(
            'RotateHead',
            {'frame_id': frame_id, 'x': x, 'y': y, 'z': z},
            msg,
        )

    def visual_kick(
        self,
        kick_type: str,
        foot: str,
        direction_rad: float,
        ball_speed_m_s: float,
    ) -> str:
        # TODO(booster_robotics_sdk): call B1LocoClient::VisualKick(...) and/or
        # publish kick parameters to Booster native topic rt/kick_ball.
        msg = (
            f'[BOOSTER_SDK_STUB] B1LocoClient::VisualKick + rt/kick_ball('
            f'type={kick_type}, foot={foot}, dir={direction_rad:.3f}rad, '
            f'speed={ball_speed_m_s:.2f}m/s)'
        )
        return self._emit(
            'VisualKick',
            {
                'kick_type': kick_type,
                'foot': foot,
                'direction_rad': direction_rad,
                'ball_speed_m_s': ball_speed_m_s,
            },
            msg,
        )

    def stop_visual_kick(self) -> str:
        msg = '[BOOSTER_SDK_STUB] B1LocoClient::VisualKick(start=False)'
        return self._emit('StopVisualKick', {'start': False}, msg)

    def get_up(self) -> str:
        # TODO(booster_robotics_sdk): call B1LocoClient::GetUp()
        msg = '[BOOSTER_SDK_STUB] B1LocoClient::GetUp()'
        return self._emit('GetUp', {}, msg)

    def change_mode(self, mode_name: str) -> str:
        # TODO(booster_robotics_sdk): call B1LocoClient::ChangeMode(RobotMode::<mode_name>)
        msg = f'[BOOSTER_SDK_STUB] B1LocoClient::ChangeMode(mode={mode_name})'
        return self._emit('ChangeMode', {'mode': mode_name}, msg)

    def get_mode(self) -> Optional[RobotMode]:
        return None
