"""Offline unit tests for scripts/sts3215_uart.py (protocol, safety guards, cosine profile)."""
from __future__ import annotations

import math
import struct
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT / 'scripts'))

import sts3215_uart as u  # noqa: E402


class FakeHalfDuplexSerial:
    """Simulates a 7.4 V STS3215 servo on a single-wire half-duplex bus with TX echo."""

    def __init__(self, servo_id: int = 1, pos_ticks: int = 2048, volt_01v: int = 74, temp_c: int = 32, echo: bool = True):
        self.servo_id = servo_id
        self.pos_ticks = pos_ticks
        self.volt_01v = volt_01v
        self.temp_c = temp_c
        self.echo = echo
        self.torque_writes: list[int] = []
        self.goal_writes: list[tuple[int, int]] = []
        self._rx = bytearray()

    def reset_input_buffer(self):
        self._rx.clear()

    def flush(self):
        pass

    def write(self, data: bytes):
        if self.echo:
            self._rx.extend(data)
        sid, inst, params = data[2], data[4], data[5:-1]
        if sid != self.servo_id:
            return len(data)
        if inst == u.INST_PING:
            self._rx.extend(u.build_packet(sid, 0, b''))
        elif inst == u.INST_READ:
            addr, count = params[0], params[1]
            if addr == u.REG_PRESENT_POSITION and count == 8:
                payload = struct.pack('<HHHBB', self.pos_ticks, 0, 0, self.volt_01v, self.temp_c)
                self._rx.extend(u.build_packet(sid, 0, payload))
        elif inst == u.INST_WRITE:
            addr, payload = params[0], params[1:]
            if addr == u.REG_TORQUE_ENABLE:
                val = payload[0]
                self.torque_writes.append(val)
                if val == 128:
                    self.pos_ticks = 2048
            elif addr == u.REG_ACC:
                _, goal_ticks, _, speed_steps = struct.unpack('<BHHH', payload)
                self.goal_writes.append((goal_ticks, speed_steps))
                self.pos_ticks = goal_ticks
            self._rx.extend(u.build_packet(sid, 0, b''))
        return len(data)

    def read(self, n: int) -> bytes:
        out = bytes(self._rx[:n])
        del self._rx[:n]
        return out


def test_packet_build_and_parse_roundtrip():
    pkt = u.build_packet(1, u.INST_PING)
    assert pkt == bytes([0xFF, 0xFF, 0x01, 0x02, 0x01, 0xFB])
    sid, err, params = u.parse_response(b'\x00\xff\xff\x01\x02\x00\xfc', expected_id=1)
    assert (sid, err, params) == (1, 0, b'')


def test_ticks_rad_conversion_roundtrip():
    assert u.ticks_to_rad(2048) == pytest.approx(0.0, abs=1e-9)
    assert u.rad_to_ticks(0.0) == 2048
    for rad in (-1.65, -0.5, 0.25, 1.65):
        t = u.rad_to_ticks(rad)
        assert u.ticks_to_rad(t) == pytest.approx(rad, abs=u.RAD_PER_TICK)


def test_bus_ping_telemetry_and_set_zero_with_echo():
    fake = FakeHalfDuplexSerial(servo_id=2, pos_ticks=2300, volt_01v=74, temp_c=31, echo=True)
    with u.STS3215Bus(ser=fake) as bus:
        assert bus.ping(2) is True
        assert bus.ping(3) is False
        t0 = bus.read_telemetry(2)
        assert t0.position_ticks == 2300
        assert t0.voltage_v == pytest.approx(7.4)
        assert t0.temp_c == pytest.approx(31.0)
        t1 = bus.calibrate_zero(2)
        assert t1.position_ticks == 2048
        assert fake.torque_writes == [128]


def test_speed_and_voltage_safety_guards():
    fake = FakeHalfDuplexSerial(servo_id=1, volt_01v=120)  # 12.0 V overvoltage for 7.4 V servo!
    with u.STS3215Bus(ser=fake) as bus:
        with pytest.raises(RuntimeError, match='outside safe 7.4 V range'):
            u.check_power_safety(bus.read_telemetry(1))
        with pytest.raises(ValueError, match='hard safety limit'):
            bus.write_goal(1, 2048, speed_rad_s=0.80)


def test_cosine_profile_respects_peak_speed():
    dt = 0.02
    wps = u.cosine_profile(0.0, 0.30, speed_rad_s=0.40, dt=dt)
    assert wps[-1] == pytest.approx(0.30)
    prev = 0.0
    max_vel = 0.0
    for wp in wps:
        max_vel = max(max_vel, abs(wp - prev) / dt)
        prev = wp
    assert max_vel <= 0.40 + 1e-3
