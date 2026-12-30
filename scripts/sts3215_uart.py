#!/usr/bin/env python3
"""Zero-dependency Feetech STS3215 UART (SMS/STS protocol) calibration & safety test CLI.

Supports:
  - scan      : Read-only ping scan (IDs 1..20) with position, voltage, and temperature.
  - monitor   : Read-only live readout while hand-positioning (torque remains OFF).
  - set-zero  : Calibrate current physical position as 2048 center (register 0x28 = 128).
  - test-move : Guarded cosine-ramped small-angle sweep (<= 0.50 rad/s), smooth return
                to start pose on completion or SIGINT/SIGTERM before disabling torque.

Voltage guard defaults to the 7.4 V STS3215 variant (5.5 V .. 8.8 V).
"""
from __future__ import annotations

import argparse
import math
import signal
import struct
import sys
import time
from dataclasses import dataclass
from typing import Optional

# Feetech SMS/STS instructions
INST_PING = 0x01
INST_READ = 0x02
INST_WRITE = 0x03

# STS3215 control-table registers (Little-Endian)
REG_ID = 0x05                # 1B: EEPROM servo ID (1..253)
REG_TORQUE_ENABLE = 0x28     # 1B: 0=off, 1=on, 128=calibrate current pos to 2048
REG_ACC = 0x29               # 1B
REG_GOAL_POSITION = 0x2A     # 2B (0..4095)
REG_GOAL_TIME = 0x2C         # 2B
REG_GOAL_SPEED = 0x2E        # 2B (steps/s)
REG_LOCK = 0x37              # 1B: 0=unlock EEPROM, 1=lock EEPROM
REG_PRESENT_POSITION = 0x38  # 2B (0..4095)
REG_PRESENT_SPEED = 0x3A     # 2B (bit15 = sign)
REG_PRESENT_LOAD = 0x3C      # 2B
REG_PRESENT_VOLTAGE = 0x3E   # 1B (0.1 V units)
REG_PRESENT_TEMP = 0x3F      # 1B (deg C)

TICKS_PER_REV = 4096
CENTER_TICK = 2048
RAD_PER_TICK = (2.0 * math.pi) / TICKS_PER_REV
TICKS_PER_RAD = TICKS_PER_REV / (2.0 * math.pi)

# Safety ceilings (physical_robot_safety.md + 7.4 V STS3215)
HARD_MAX_SPEED_RAD_S = 0.50
DEFAULT_SPEED_RAD_S = 0.35
DEFAULT_MIN_VOLT = 5.5
DEFAULT_MAX_VOLT = 8.8
DEFAULT_MAX_TEMP_C = 65.0


def checksum(body: bytes) -> int:
    return (~sum(body)) & 0xFF


def build_packet(servo_id: int, inst: int, params: bytes = b'') -> bytes:
    if not 0 <= servo_id <= 254:
        raise ValueError(f'servo_id out of range: {servo_id}')
    length = len(params) + 2
    body = bytes([servo_id, length, inst]) + params
    return b'\xff\xff' + body + bytes([checksum(body)])


def parse_response(raw: bytes, expected_id: Optional[int] = None) -> tuple[int, int, bytes]:
    """Extract and validate one SMS/STS response packet from raw bytes."""
    idx = raw.find(b'\xff\xff')
    if idx < 0 or len(raw) - idx < 6:
        raise TimeoutError(f'No valid header in response ({len(raw)} bytes)')
    buf = raw[idx:]
    servo_id = buf[2]
    length = buf[3]
    total = 4 + length
    if length < 2 or len(buf) < total:
        raise TimeoutError(f'Incomplete response (need {total} bytes, got {len(buf)})')
    body = buf[2:total - 1]
    rx_cksum = buf[total - 1]
    if checksum(body) != rx_cksum:
        raise ValueError(f'Checksum mismatch: got 0x{rx_cksum:02x}, expected 0x{checksum(body):02x}')
    if expected_id is not None and servo_id != expected_id:
        raise ValueError(f'Unexpected responder ID {servo_id} (expected {expected_id})')
    err = buf[4]
    params = buf[5:total - 1]
    return servo_id, err, params


def ticks_to_rad(ticks: int, zero_tick: int = CENTER_TICK, sign: float = 1.0) -> float:
    return sign * (int(ticks) - int(zero_tick)) * RAD_PER_TICK


def rad_to_ticks(rad: float, zero_tick: int = CENTER_TICK, sign: float = 1.0) -> int:
    ticks = int(round(zero_tick + sign * rad * TICKS_PER_RAD))
    return max(0, min(TICKS_PER_REV - 1, ticks))


def cosine_profile(start: float, target: float, speed_rad_s: float, dt: float = 0.02) -> list[float]:
    """Generate zero-endpoint-velocity cosine-eased waypoints from start to target."""
    if speed_rad_s <= 0.0 or speed_rad_s > HARD_MAX_SPEED_RAD_S:
        raise ValueError(f'speed_rad_s must be in (0, {HARD_MAX_SPEED_RAD_S}], got {speed_rad_s}')
    dist = abs(target - start)
    if dist < 1e-4:
        return [target]
    # Cosine profile peak velocity is (pi/2) * (dist / T), so T = (pi/2) * dist / speed_rad_s.
    duration = max(dt, (math.pi / 2.0) * dist / speed_rad_s)
    steps = max(1, int(math.ceil(duration / dt)))
    return [
        start + (target - start) * 0.5 * (1.0 - math.cos(math.pi * k / steps))
        for k in range(1, steps + 1)
    ]


@dataclass(frozen=True)
class ServoTelemetry:
    servo_id: int
    position_ticks: int
    position_rad: float
    voltage_v: float
    temp_c: float
    error_flags: int


class STS3215Bus:
    """Minimal half-duplex UART driver for Feetech STS3215 servos."""

    def __init__(self, port: str = '/dev/ttyACM0', baudrate: int = 1_000_000, timeout_s: float = 0.05,
                 ser=None):
        if ser is not None:
            self._ser = ser
            self._owns_ser = False
        else:
            import serial  # pyserial
            self._ser = serial.Serial(port=port, baudrate=baudrate, timeout=timeout_s)
            self._owns_ser = True

    def close(self) -> None:
        if self._owns_ser and self._ser is not None:
            self._ser.close()
            self._ser = None

    def __enter__(self) -> 'STS3215Bus':
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def _transact(self, servo_id: int, inst: int, params: bytes, expect_params: int) -> tuple[int, bytes]:
        pkt = build_packet(servo_id, inst, params)
        self._ser.reset_input_buffer()
        self._ser.write(pkt)
        self._ser.flush()
        # Some single-wire USB adapters echo TX bytes; read enough for optional echo + response.
        expected_rx = 6 + expect_params
        raw = self._ser.read(expected_rx + len(pkt))
        if raw.startswith(pkt):
            raw = raw[len(pkt):]
        _, err, rx_params = parse_response(raw, expected_id=servo_id)
        return err, rx_params

    def ping(self, servo_id: int) -> bool:
        try:
            self._transact(servo_id, INST_PING, b'', expect_params=0)
            return True
        except (TimeoutError, ValueError):
            return False

    def read_bytes(self, servo_id: int, addr: int, count: int) -> tuple[int, bytes]:
        err, data = self._transact(servo_id, INST_READ, bytes([addr, count]), expect_params=count)
        if len(data) != count:
            raise TimeoutError(f'Short read from ID {servo_id} addr 0x{addr:02x}: got {len(data)}/{count}B')
        return err, data

    def write_bytes(self, servo_id: int, addr: int, payload: bytes) -> int:
        err, _ = self._transact(servo_id, INST_WRITE, bytes([addr]) + payload, expect_params=0)
        return err

    def read_telemetry(self, servo_id: int) -> ServoTelemetry:
        # Read 0x38..0x3F (8 bytes): pos(2), speed(2), load(2), volt(1), temp(1)
        err, data = self.read_bytes(servo_id, REG_PRESENT_POSITION, 8)
        pos_ticks = struct.unpack_from('<H', data, 0)[0] & 0x0FFF
        voltage_v = data[6] * 0.1
        temp_c = float(data[7])
        return ServoTelemetry(
            servo_id=servo_id,
            position_ticks=pos_ticks,
            position_rad=ticks_to_rad(pos_ticks),
            voltage_v=round(voltage_v, 2),
            temp_c=temp_c,
            error_flags=err,
        )

    def set_torque(self, servo_id: int, enabled: bool) -> None:
        self.write_bytes(servo_id, REG_TORQUE_ENABLE, bytes([1 if enabled else 0]))

    def calibrate_zero(self, servo_id: int) -> ServoTelemetry:
        """Set current physical angle as 2048 center (EEPROM offset; torque stays off)."""
        self.write_bytes(servo_id, REG_TORQUE_ENABLE, bytes([128]))
        time.sleep(0.05)
        return self.read_telemetry(servo_id)

    def set_id(self, from_id: int, to_id: int) -> ServoTelemetry:
        """Change a servo's EEPROM ID (torque stays off; verifies no target ID collision)."""
        if not (1 <= to_id <= 253):
            raise ValueError(f'to_id must be in 1..253, got {to_id}')
        if from_id == to_id:
            return self.read_telemetry(to_id)
        if not self.ping(from_id):
            raise RuntimeError(f'Source servo ID {from_id} did not respond')
        if self.ping(to_id):
            raise RuntimeError(f'Target servo ID {to_id} already responds on bus; refusing to collide')
        self.set_torque(from_id, False)
        self.write_bytes(from_id, REG_LOCK, bytes([0]))
        time.sleep(0.02)
        try:
            self.write_bytes(from_id, REG_ID, bytes([to_id]))
        except (TimeoutError, ValueError):
            # Some firmware versions reply with the new ID immediately.
            pass
        time.sleep(0.05)
        self.write_bytes(to_id, REG_LOCK, bytes([1]))
        time.sleep(0.02)
        return self.read_telemetry(to_id)

    def write_goal(self, servo_id: int, ticks: int, speed_rad_s: float = DEFAULT_SPEED_RAD_S, acc: int = 20) -> None:
        if speed_rad_s <= 0.0 or speed_rad_s > HARD_MAX_SPEED_RAD_S:
            raise ValueError(f'speed_rad_s {speed_rad_s} exceeds hard safety limit {HARD_MAX_SPEED_RAD_S}')
        ticks = max(0, min(TICKS_PER_REV - 1, int(ticks)))
        speed_steps = max(1, int(round(speed_rad_s * TICKS_PER_RAD)))
        payload = struct.pack('<BHHH', max(0, min(254, int(acc))), ticks, 0, speed_steps)
        self.write_bytes(servo_id, REG_ACC, payload)


def check_power_safety(telem: ServoTelemetry, min_v: float = DEFAULT_MIN_VOLT,
                       max_v: float = DEFAULT_MAX_VOLT, max_temp_c: float = DEFAULT_MAX_TEMP_C) -> None:
    if not (min_v <= telem.voltage_v <= max_v):
        raise RuntimeError(
            f'ID {telem.servo_id} voltage {telem.voltage_v:.2f} V outside safe 7.4 V range '
            f'[{min_v:.1f}, {max_v:.1f}] V; refusing to enable torque'
        )
    if telem.temp_c > max_temp_c:
        raise RuntimeError(
            f'ID {telem.servo_id} temperature {telem.temp_c:.1f} C > {max_temp_c:.1f} C; refusing to enable torque'
        )


def cmd_scan(args) -> int:
    bauds = [args.baud] if args.baud else [1_000_000, 115200]
    found_any = False
    for baud in bauds:
        print(f'Scanning {args.port} @ {baud} bps (IDs {args.id_min}..{args.id_max}, read-only)...')
        with STS3215Bus(args.port, baudrate=baud, timeout_s=0.03) as bus:
            for sid in range(args.id_min, args.id_max + 1):
                if bus.ping(sid):
                    found_any = True
                    t = bus.read_telemetry(sid)
                    print(
                        f'  FOUND ID={sid:2d}  pos={t.position_ticks:4d} ticks '
                        f'({t.position_rad:+.3f} rad / {math.degrees(t.position_rad):+6.1f} deg)  '
                        f'V={t.voltage_v:.1f}V  T={t.temp_c:.0f}C  err=0x{t.error_flags:02x}'
                    )
        if found_any:
            break
    if not found_any:
        print('No servos responded. Check external 7.4 V bus power, wiring, and baudrate.')
        return 1
    return 0


def cmd_monitor(args) -> int:
    ids = [int(x) for x in args.ids.split(',') if x.strip()]
    print(f'Monitoring IDs {ids} on {args.port} @ {args.baud} bps (read-only, Ctrl+C to stop)...')
    with STS3215Bus(args.port, baudrate=args.baud) as bus:
        try:
            while True:
                parts = []
                for sid in ids:
                    t = bus.read_telemetry(sid)
                    parts.append(
                        f'ID{sid}:{t.position_ticks:4d} ({math.degrees(t.position_rad):+6.1f}deg, {t.voltage_v:.1f}V, {t.temp_c:.0f}C)'
                    )
                print('\r' + '  |  '.join(parts) + '   ', end='', flush=True)
                time.sleep(0.05)
        except KeyboardInterrupt:
            print('\nStopped.')
    return 0


def cmd_set_zero(args) -> int:
    with STS3215Bus(args.port, baudrate=args.baud) as bus:
        before = bus.read_telemetry(args.id)
        print(f'ID {args.id} before: {before.position_ticks} ticks ({math.degrees(before.position_rad):+.1f} deg), {before.voltage_v:.1f} V')
        after = bus.calibrate_zero(args.id)
        print(f'ID {args.id} after : {after.position_ticks} ticks ({math.degrees(after.position_rad):+.1f} deg) [calibrated to 2048]')
    return 0


def cmd_set_id(args) -> int:
    with STS3215Bus(args.port, baudrate=args.baud) as bus:
        telem = bus.set_id(args.from_id, args.to_id)
        print(
            f'Changed ID {args.from_id} -> {args.to_id}: '
            f'pos={telem.position_ticks} ticks ({math.degrees(telem.position_rad):+.1f} deg), '
            f'V={telem.voltage_v:.1f}V, T={telem.temp_c:.0f}C, err=0x{telem.error_flags:02x}'
        )
    return 0


def cmd_test_move(args) -> int:
    if args.speed > HARD_MAX_SPEED_RAD_S:
        raise ValueError(f'--speed {args.speed} exceeds hard safety ceiling {HARD_MAX_SPEED_RAD_S} rad/s')
    if abs(args.delta) > 0.50:
        raise ValueError(f'--delta {args.delta} exceeds safe bench test cap 0.50 rad')

    stop_requested = False

    def _on_sig(_signum, _frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    with STS3215Bus(args.port, baudrate=args.baud) as bus:
        start_telem = bus.read_telemetry(args.id)
        check_power_safety(start_telem, args.min_volt, args.max_volt)
        start_rad = start_telem.position_rad
        print(
            f'ID {args.id} start={start_telem.position_ticks} ticks ({math.degrees(start_rad):+.1f} deg), '
            f'V={start_telem.voltage_v:.1f}V, T={start_telem.temp_c:.0f}C; '
            f'sweeping +/-{args.delta:.2f} rad @ {args.speed:.2f} rad/s'
        )
        bus.set_torque(args.id, True)
        try:
            targets = [start_rad + args.delta, start_rad - args.delta, start_rad]
            cur = start_rad
            for tgt in targets:
                if stop_requested:
                    break
                for wp in cosine_profile(cur, tgt, args.speed, dt=0.02):
                    if stop_requested:
                        break
                    bus.write_goal(args.id, rad_to_ticks(wp), speed_rad_s=args.speed)
                    time.sleep(0.02)
                cur = tgt
                time.sleep(0.2)
        finally:
            # Guard-proof homing: read actual pose, smoothly interpolate back to start_rad, then disable torque.
            try:
                now_telem = bus.read_telemetry(args.id)
                for wp in cosine_profile(now_telem.position_rad, start_rad, min(args.speed, 0.35), dt=0.02):
                    bus.write_goal(args.id, rad_to_ticks(wp), speed_rad_s=min(args.speed, 0.35))
                    time.sleep(0.02)
                time.sleep(0.15)
            finally:
                bus.set_torque(args.id, False)
                print(f'ID {args.id} returned to start pose and torque disabled.')
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description='Feetech STS3215 UART calibration & safety test tool')
    ap.add_argument('--port', default='/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B90149721-if00')
    ap.add_argument('--baud', type=int, default=1_000_000)
    sub = ap.add_subparsers(dest='cmd', required=True)

    p_scan = sub.add_parser('scan', help='Read-only ping scan')
    p_scan.add_argument('--id-min', type=int, default=1)
    p_scan.add_argument('--id-max', type=int, default=20)
    p_scan.set_defaults(baud=0)  # try 1 Mbps then 115200

    p_mon = sub.add_parser('monitor', help='Read-only live angle monitor for hand calibration')
    p_mon.add_argument('--ids', default='1,2', help='Comma-separated servo IDs')

    p_zero = sub.add_parser('set-zero', help='Calibrate current physical position as 2048 center')
    p_zero.add_argument('--id', type=int, required=True)

    p_id = sub.add_parser('set-id', help='Change servo EEPROM ID (checks no collision)')
    p_id.add_argument('--from-id', type=int, required=True)
    p_id.add_argument('--to-id', type=int, required=True)

    p_move = sub.add_parser('test-move', help='Guarded cosine-ramped small-angle sweep')
    p_move.add_argument('--id', type=int, required=True)
    p_move.add_argument('--delta', type=float, default=0.15, help='Sweep amplitude rad (max 0.50)')
    p_move.add_argument('--speed', type=float, default=DEFAULT_SPEED_RAD_S, help='Max speed rad/s (max 0.50)')
    p_move.add_argument('--min-volt', type=float, default=DEFAULT_MIN_VOLT)
    p_move.add_argument('--max-volt', type=float, default=DEFAULT_MAX_VOLT)

    args = ap.parse_args()
    if args.cmd == 'scan':
        return cmd_scan(args)
    if args.cmd == 'monitor':
        return cmd_monitor(args)
    if args.cmd == 'set-zero':
        return cmd_set_zero(args)
    if args.cmd == 'set-id':
        return cmd_set_id(args)
    if args.cmd == 'test-move':
        return cmd_test_move(args)
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
