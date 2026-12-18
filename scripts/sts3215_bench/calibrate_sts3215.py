#!/usr/bin/env python3
"""SO-101-style interactive zero & limit calibration for Feetech STS3215 servos.

Pure pyserial implementation (Protocol 0, default 1,000,000 baud) with zero
external SDK dependencies. Keeps Torque OFF throughout calibration.

Usage:
  # Scan bus for responding STS3215 IDs (read-only):
  python3 scripts/sts3215_bench/calibrate_sts3215.py --scan

  # Read-only status & EEPROM check (default motors: yaw:1,pitch:2):
  python3 scripts/sts3215_bench/calibrate_sts3215.py --check

  # Interactive calibration (Enter to set zero -> sweep -> Enter to save limits):
  python3 scripts/sts3215_bench/calibrate_sts3215.py --motors yaw:1,pitch:2

  # Specify port / baud / inward limit margin (ticks):
  python3 scripts/sts3215_bench/calibrate_sts3215.py --port /dev/ttyACM0 --baud 1000000 --motors yaw:1,pitch:2 --margin 20
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import threading
import time
from typing import Any

import serial
from serial.tools import list_ports

# Feetech STS3215 Protocol 0 instructions
_INST_PING = 0x01
_INST_READ = 0x02
_INST_WRITE = 0x03

# Feetech STS3215 registers (little-endian for 2-byte registers)
_ADDR_MIN_POS = 9       # 2 bytes, EEPROM
_ADDR_MAX_POS = 11      # 2 bytes, EEPROM
_ADDR_HOMING_OFFSET = 31  # 2 bytes, EEPROM, bit 11 sign-magnitude
_ADDR_OP_MODE = 33      # 1 byte, EEPROM (0 = position servo mode)
_ADDR_TORQUE_ENABLE = 40  # 1 byte, SRAM
_ADDR_LOCK = 55         # 1 byte, SRAM (0 = unlock EEPROM, 1 = lock)
_ADDR_PRESENT_POS = 56  # 2 bytes, SRAM (0..4095)
_ADDR_PRESENT_VOLT = 62  # 1 byte, SRAM (0.1 V units)

_SIGN_BIT_HOMING = 11
_TICKS_PER_REV = 4096
_CENTER_TICK = 2048


def _encode_sign_magnitude(value: int, sign_bit: int) -> int:
  max_mag = (1 << sign_bit) - 1
  mag = min(abs(int(value)), max_mag)
  return ((1 << sign_bit) | mag) if value < 0 else mag


def _decode_sign_magnitude(raw: int, sign_bit: int) -> int:
  mag = int(raw) & ((1 << sign_bit) - 1)
  return -mag if (int(raw) & (1 << sign_bit)) else mag


def _ticks_to_deg(ticks: int, center: int = _CENTER_TICK) -> float:
  return (ticks - center) * 360.0 / _TICKS_PER_REV


def _checksum(body: bytes) -> int:
  return (~sum(body)) & 0xFF


def _build_packet(mid: int, inst: int, params: bytes = b"") -> bytes:
  length = len(params) + 2
  body = bytes([mid, length, inst]) + params
  return b"\xFF\xFF" + body + bytes([_checksum(body)])


class STSBus:
  """Minimal half-duplex Feetech STS3215 Protocol 0 client over pyserial."""

  def __init__(self, port: str, baudrate: int = 1_000_000, timeout: float = 0.05):
    self.port = port
    self.baudrate = baudrate
    self.ser = serial.Serial(
        port=port,
        baudrate=baudrate,
        bytesize=serial.EIGHTBITS,
        parity=serial.PARITY_NONE,
        stopbits=serial.STOPBITS_ONE,
        timeout=timeout,
    )
    time.sleep(0.05)
    self.ser.reset_input_buffer()

  def close(self) -> None:
    if self.ser and self.ser.is_open:
      self.ser.close()

  def _txrx(self, mid: int, inst: int, params: bytes, expected_params: int) -> bytes:
    tx = _build_packet(mid, inst, params)
    expected_rx_len = 6 + expected_params
    self.ser.reset_input_buffer()
    self.ser.write(tx)
    self.ser.flush()

    # Read enough bytes to accommodate optional single-wire TX echo + RX packet.
    buf = bytearray()
    deadline = time.monotonic() + max(self.ser.timeout or 0.05, 0.05)
    while time.monotonic() < deadline:
      waiting = self.ser.in_waiting
      chunk = self.ser.read(waiting if waiting > 0 else 1)
      if chunk:
        buf.extend(chunk)
        parsed = self._extract_response(buf, mid, expected_params, tx)
        if parsed is not None:
          return parsed
    raise TimeoutError(f"Motor ID {mid} did not respond (inst=0x{inst:02X})")

  @staticmethod
  def _extract_response(
      buf: bytearray, mid: int, expected_params: int, tx: bytes
  ) -> bytes | None:
    # Skip leading TX echo if the adapter ties TX and RX together.
    start = 0
    if len(buf) >= len(tx) and bytes(buf[: len(tx)]) == tx:
      start = len(tx)

    i = start
    while i + 6 <= len(buf):
      if buf[i] != 0xFF or buf[i + 1] != 0xFF:
        i += 1
        continue
      rx_id = buf[i + 2]
      rx_len = buf[i + 3]
      total = 4 + rx_len
      if rx_len < 2 or i + total > len(buf):
        break
      body = bytes(buf[i + 2 : i + total - 1])
      cs = buf[i + total - 1]
      if _checksum(body) == cs and rx_id == mid and rx_len == expected_params + 2:
        # body = [id, length, error, *params]
        return body[3:]
      i += 1
    return None

  def ping(self, mid: int) -> bool:
    try:
      self._txrx(mid, _INST_PING, b"", expected_params=0)
      return True
    except TimeoutError:
      return False

  def read1(self, mid: int, addr: int, retries: int = 5) -> int:
    for _ in range(retries):
      try:
        data = self._txrx(mid, _INST_READ, bytes([addr, 1]), expected_params=1)
        return data[0]
      except TimeoutError:
        time.sleep(0.005)
    raise RuntimeError(f"Motor ID {mid} read1 failed (addr={addr})")

  def read2(self, mid: int, addr: int, retries: int = 5) -> int:
    for _ in range(retries):
      try:
        data = self._txrx(mid, _INST_READ, bytes([addr, 2]), expected_params=2)
        return data[0] | (data[1] << 8)
      except TimeoutError:
        time.sleep(0.005)
    raise RuntimeError(f"Motor ID {mid} read2 failed (addr={addr})")

  def write1(self, mid: int, addr: int, val: int, retries: int = 3) -> None:
    val = int(val) & 0xFF
    for _ in range(retries):
      try:
        self._txrx(mid, _INST_WRITE, bytes([addr, val]), expected_params=0)
        if addr < 40:
          time.sleep(0.015)  # EEPROM write settle time
        return
      except TimeoutError:
        time.sleep(0.015)
    raise RuntimeError(f"Motor ID {mid} write1 failed (addr={addr}, val={val})")

  def write2(self, mid: int, addr: int, val: int, retries: int = 3) -> None:
    val = int(val) & 0xFFFF
    lo, hi = val & 0xFF, (val >> 8) & 0xFF
    for _ in range(retries):
      try:
        self._txrx(mid, _INST_WRITE, bytes([addr, lo, hi]), expected_params=0)
        if addr < 40:
          time.sleep(0.015)  # EEPROM write settle time
        return
      except TimeoutError:
        time.sleep(0.015)
    raise RuntimeError(f"Motor ID {mid} write2 failed (addr={addr}, val={val})")


def detect_serial_port() -> str:
  candidates: list[str] = []
  for p in list_ports.comports():
    dev = str(p.device)
    desc = f"{p.description or ''} {p.hwid or ''}".lower()
    if "bluetooth" in dev.lower() or "bluetooth" in desc:
      continue
    if p.vid is not None or any(
        tok in dev.lower() for tok in ("ttyacm", "ttyusb", "usbmodem", "usbserial")
    ):
      candidates.append(dev)
  if len(candidates) == 1:
    return candidates[0]
  if not candidates:
    raise RuntimeError("No USB serial port found. Check USB cable.")
  raise RuntimeError(
      f"Multiple serial ports found ({candidates}). Pass --port explicitly."
  )


def parse_motors(spec: str) -> dict[str, int]:
  motors: dict[str, int] = {}
  for item in spec.split(","):
    item = item.strip()
    if not item:
      continue
    if ":" in item:
      name, id_str = item.split(":", 1)
      name = name.strip()
      mid = int(id_str.strip())
    else:
      mid = int(item)
      name = f"id{mid}"
    if not 0 <= mid <= 253:
      raise ValueError(f"Invalid servo ID {mid} (expected 0..253)")
    motors[name] = mid
  if not motors:
    raise ValueError("No motors specified.")
  return motors


def default_output_path() -> pathlib.Path:
  return pathlib.Path.home() / ".cache" / "humanoid_head" / "sts3215_calibration.json"


def run_scan(port: str, baud: int, max_id: int) -> None:
  bus = STSBus(port, baudrate=baud, timeout=0.02)
  found: list[tuple[int, int, float]] = []
  try:
    print(f"Scanning {port} @ {baud} bps for IDs 1..{max_id} ...")
    for mid in range(1, max_id + 1):
      if bus.ping(mid):
        pos = bus.read2(mid, _ADDR_PRESENT_POS)
        volt = bus.read1(mid, _ADDR_PRESENT_VOLT) / 10.0
        found.append((mid, pos, volt))
  finally:
    bus.close()

  if not found:
    print("No STS3215 servos responded. Check power (7.4V/12V), GND, baudrate, and UART wiring.")
    sys.exit(1)

  print(f"Found {len(found)} servo(s):")
  for mid, pos, volt in found:
    print(f"  ID {mid:3d} | pos={pos:4d} ({_ticks_to_deg(pos):+6.1f} deg) | {volt:.1f} V")


def run_check(port: str, baud: int, motors: dict[str, int]) -> None:
  bus = STSBus(port, baudrate=baud)
  try:
    print(f"Port: {port} @ {baud} bps (read-only check)")
    print(f"{'Name':<10} {'ID':>3} {'Volt':>6} {'Trq':>4} {'Pos':>5} {'Deg':>7} {'Offset':>7} {'Min':>5} {'Max':>5} {'Span':>7}")
    print("-" * 72)
    for name, mid in motors.items():
      pos = bus.read2(mid, _ADDR_PRESENT_POS)
      volt = bus.read1(mid, _ADDR_PRESENT_VOLT) / 10.0
      trq = bus.read1(mid, _ADDR_TORQUE_ENABLE)
      r_min = bus.read2(mid, _ADDR_MIN_POS)
      r_max = bus.read2(mid, _ADDR_MAX_POS)
      hoff = _decode_sign_magnitude(bus.read2(mid, _ADDR_HOMING_OFFSET), _SIGN_BIT_HOMING)
      span_deg = (r_max - r_min) * 360.0 / _TICKS_PER_REV
      print(
          f"{name:<10} {mid:>3d} {volt:>5.1f}V {trq:>4d} {pos:>5d} "
          f"{_ticks_to_deg(pos):>+6.1f}° {hoff:>+7d} {r_min:>5d} {r_max:>5d} {span_deg:>6.1f}°"
      )
  finally:
    bus.close()


def run_calibrate(
    port: str,
    baud: int,
    motors: dict[str, int],
    margin: int,
    output_path: pathlib.Path,
) -> None:
  bus = STSBus(port, baudrate=baud)
  try:
    # 1. Verify connectivity, disable torque, unlock EEPROM, reset offset & limits.
    print(f"Connected to {port} @ {baud} bps")
    for name, mid in motors.items():
      volt = bus.read1(mid, _ADDR_PRESENT_VOLT) / 10.0
      print(f"  [{name}] ID={mid} OK ({volt:.1f} V)")
      bus.write1(mid, _ADDR_TORQUE_ENABLE, 0)
      bus.write1(mid, _ADDR_LOCK, 0)
      bus.write1(mid, _ADDR_OP_MODE, 0)
      bus.write2(mid, _ADDR_HOMING_OFFSET, 0)
      bus.write2(mid, _ADDR_MIN_POS, 0)
      bus.write2(mid, _ADDR_MAX_POS, 4095)

    # 2. Zero / center calibration on ENTER (SO-101 style).
    input(
        "\n[Step 1/2] 扭矩已关闭 (Torque OFF)。\n"
        "请手动把所有舵机摆到机械 0 位（中位），然后按 ENTER 写入零位..."
    )

    homings: dict[str, int] = {}
    for name, mid in motors.items():
      raw_pos = bus.read2(mid, _ADDR_PRESENT_POS)
      offset = raw_pos - 2047
      homings[name] = offset
      bus.write2(
          mid,
          _ADDR_HOMING_OFFSET,
          _encode_sign_magnitude(offset, _SIGN_BIT_HOMING),
      )
    time.sleep(0.05)

    print("零位已写入，当前读数验证：")
    mins: dict[str, int] = {}
    maxes: dict[str, int] = {}
    for name, mid in motors.items():
      pos = bus.read2(mid, _ADDR_PRESENT_POS)
      mins[name] = pos
      maxes[name] = pos
      print(
          f"  [{name}] ID={mid} | homing_offset={homings[name]:+d} | "
          f"now={pos} ({_ticks_to_deg(pos):+.1f}°)"
      )

    # 3. Sweep full range and save limits on ENTER (SO-101 style).
    print(
        "\n[Step 2/2] 请慢慢手动拨动每个关节走完整个机械行程 (min -> max)。\n"
        "完成后按 ENTER 保存限位..."
    )
    stop_event = threading.Event()

    def _wait_enter() -> None:
      try:
        sys.stdin.readline()
      finally:
        stop_event.set()

    threading.Thread(target=_wait_enter, daemon=True).start()

    consecutive_errors = 0
    while not stop_event.is_set():
      read_ok = False
      parts: list[str] = []
      for name, mid in motors.items():
        try:
          pos = bus.read2(mid, _ADDR_PRESENT_POS, retries=2)
          mins[name] = min(mins[name], pos)
          maxes[name] = max(maxes[name], pos)
          read_ok = True
          parts.append(
              f"{name}:[{mins[name]}, {pos}, {maxes[name]}] "
              f"({_ticks_to_deg(mins[name]):+.0f}°..{_ticks_to_deg(maxes[name]):+.0f}°)"
          )
        except RuntimeError:
          parts.append(f"{name}:ERR")
      if read_ok:
        consecutive_errors = 0
      else:
        consecutive_errors += 1
        if consecutive_errors >= 30:
          print()
          raise RuntimeError("Lost communication with all servos during sweep.")
      print("\r" + " | ".join(parts) + "   ", end="", flush=True)
      time.sleep(0.03)
    print()

    # 4. Write min/max limits and lock EEPROM.
    cal: dict[str, dict[str, Any]] = {}
    print("\n写入 EEPROM 限位并上锁：")
    for name, mid in motors.items():
      r_min = mins[name] + margin
      r_max = maxes[name] - margin
      if r_min >= r_max:
        print(f"  WARNING [{name}]: 行程太小 ([{mins[name]}, {maxes[name]}])，忽略 margin={margin}")
        r_min, r_max = mins[name], maxes[name]
      if not (0 <= r_min < r_max <= 4095):
        raise RuntimeError(f"[{name}] invalid bounds [{r_min}, {r_max}]")

      bus.write2(mid, _ADDR_MIN_POS, r_min)
      bus.write2(mid, _ADDR_MAX_POS, r_max)
      bus.write1(mid, _ADDR_LOCK, 1)

      # Read back to verify EEPROM persistence.
      rb_min = bus.read2(mid, _ADDR_MIN_POS)
      rb_max = bus.read2(mid, _ADDR_MAX_POS)
      rb_off = _decode_sign_magnitude(
          bus.read2(mid, _ADDR_HOMING_OFFSET), _SIGN_BIT_HOMING
      )
      rb_pos = bus.read2(mid, _ADDR_PRESENT_POS)

      cal[name] = {
          "id": mid,
          "homing_offset": rb_off,
          "range_min": rb_min,
          "range_max": rb_max,
          "range_min_deg": round(_ticks_to_deg(rb_min), 2),
          "range_max_deg": round(_ticks_to_deg(rb_max), 2),
          "span_deg": round((rb_max - rb_min) * 360.0 / _TICKS_PER_REV, 2),
      }
      print(
          f"  [{name}] ID={mid} | offset={rb_off:+d} | "
          f"limits=[{rb_min}, {rb_max}] ({cal[name]['range_min_deg']:+.1f}° .. "
          f"{cal[name]['range_max_deg']:+.1f}°, span={cal[name]['span_deg']:.1f}°) | "
          f"now={rb_pos}"
      )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(cal, indent=2) + "\n", encoding="utf-8")
    print(f"\n标定完成！已写入舵机 EEPROM，并备份到: {output_path}")
    print("建议断电重启后运行 --check 再次确认掉电保存生效。")
  finally:
    for mid in motors.values():
      try:
        bus.write1(mid, _ADDR_LOCK, 1)
      except Exception:
        pass
    bus.close()


def main() -> None:
  parser = argparse.ArgumentParser(
      description="SO-101-style interactive zero & limit calibration for STS3215."
  )
  parser.add_argument(
      "--port",
      default="auto",
      help="Serial port (e.g. /dev/ttyACM0, /dev/ttyUSB0) or 'auto'.",
  )
  parser.add_argument(
      "--baud",
      type=int,
      default=1_000_000,
      help="UART baudrate (default: 1000000).",
  )
  parser.add_argument(
      "--motors",
      default="yaw:1,pitch:2",
      help="Comma-separated name:id list (default: yaw:1,pitch:2).",
  )
  parser.add_argument(
      "--margin",
      type=int,
      default=0,
      help="Optional inward safety margin in ticks from swept min/max (default: 0).",
  )
  parser.add_argument(
      "--scan",
      action="store_true",
      help="Scan IDs 1..20 on the bus (read-only).",
  )
  parser.add_argument(
      "--scan-max-id",
      type=int,
      default=20,
      help="Upper ID bound for --scan (default: 20).",
  )
  parser.add_argument(
      "--check",
      action="store_true",
      help="Read-only check of current pos, voltage, torque, and EEPROM limits.",
  )
  parser.add_argument(
      "--output",
      type=pathlib.Path,
      default=default_output_path(),
      help="Path to save calibration JSON backup.",
  )
  args = parser.parse_args()

  port = detect_serial_port() if args.port == "auto" else args.port
  if args.scan:
    run_scan(port, args.baud, args.scan_max_id)
    return

  motors = parse_motors(args.motors)
  if args.check:
    run_check(port, args.baud, motors)
  else:
    run_calibrate(port, args.baud, motors, args.margin, args.output)


if __name__ == "__main__":
  main()
