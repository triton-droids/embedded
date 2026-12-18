#!/usr/bin/env python3
"""Run calibrate_sts3215_mpy.py directly on a MicroPython board over /dev/ttyACM0.

Uses MicroPython friendly-REPL paste mode (RAM execution only; does NOT touch
main.py on flash) and bridges interactive stdin/stdout so you can press ENTER
as prompted.

Usage:
  # Scan STS3215 IDs via RP2040 UART1 (TX=GP20, RX=GP21):
  python3 ~/Github/Humanoid_ros2_simulation/scripts/sts3215_bench/run_mpy_on_board.py --scan

  # Interactive zero + limit calibration:
  python3 ~/Github/Humanoid_ros2_simulation/scripts/sts3215_bench/run_mpy_on_board.py --motors yaw:1,pitch:2

  # Read-only check after power cycle:
  python3 ~/Github/Humanoid_ros2_simulation/scripts/sts3215_bench/run_mpy_on_board.py --check --motors yaw:1,pitch:2
"""

from __future__ import annotations

import argparse
import pathlib
import select
import sys
import threading
import time

import serial


def parse_motors(spec: str) -> list[tuple[str, int]]:
  out: list[tuple[str, int]] = []
  for item in spec.split(","):
    item = item.strip()
    if not item:
      continue
    if ":" in item:
      name, mid_str = item.split(":", 1)
      out.append((name.strip(), int(mid_str.strip())))
    else:
      mid = int(item)
      out.append((f"id{mid}", mid))
  if not out:
    raise ValueError("No motors specified.")
  return out


def _read_until(ser: serial.Serial, marker: bytes, timeout: float = 1.5) -> bytes:
  buf = bytearray()
  deadline = time.monotonic() + timeout
  while time.monotonic() < deadline:
    chunk = ser.read(ser.in_waiting or 1)
    if chunk:
      buf.extend(chunk)
      if marker in buf:
        return bytes(buf)
  return bytes(buf)


def _enter_paste_mode(ser: serial.Serial) -> None:
  # 1. Interrupt running code (Ctrl-C x2) and exit Raw REPL if active (Ctrl-B).
  ser.write(b"\x03\x03")
  time.sleep(0.1)
  ser.reset_input_buffer()

  ser.write(b"\x02")  # Ctrl-B: ensure Friendly REPL (not Raw REPL)
  _read_until(ser, b">>> ", timeout=0.6)
  ser.reset_input_buffer()

  # 2. Enter Paste Mode (Ctrl-E) and confirm MicroPython replies with "=== ".
  ser.write(b"\x05")
  reply = _read_until(ser, b"=== ", timeout=1.0)
  if b"=== " not in reply:
    raise RuntimeError(
        f"Board did not enter MicroPython paste mode (got: {reply!r}). "
        "Close Thonny/other serial monitors and retry."
    )


def _paste_lines(ser: serial.Serial, script: str) -> None:
  # Stream line-by-line and drain echo so RP2040's small USB-CDC RX buffer never overflows.
  lines = script.replace("\r\n", "\n").split("\n")
  for line in lines:
    data = line.encode("utf-8") + b"\r"
    ser.write(data)
    ser.flush()
    # Wait briefly for MicroPython paste mode to echo the next "=== " prompt.
    _read_until(ser, b"=== ", timeout=0.25)


def main() -> None:
  parser = argparse.ArgumentParser(
      description="Run STS3215 calibration directly on a MicroPython board."
  )
  parser.add_argument("--port", default="/dev/ttyACM0", help="MicroPython REPL serial port.")
  parser.add_argument("--uart", type=int, default=1, help="MCU UART peripheral ID (default: 1).")
  parser.add_argument("--tx", type=int, default=20, help="MCU TX GPIO pin (RP2040 UART1: 20).")
  parser.add_argument("--rx", type=int, default=21, help="MCU RX GPIO pin (RP2040 UART1: 21).")
  parser.add_argument("--baud", type=int, default=1_000_000, help="STS3215 baudrate (default: 1000000).")
  parser.add_argument("--motors", default="yaw:1,pitch:2", help="Comma-separated name:id list.")
  parser.add_argument("--margin", type=int, default=0, help="Inward limit margin in ticks.")
  parser.add_argument("--scan", action="store_true", help="Scan IDs 1..20 (read-only).")
  parser.add_argument("--check", action="store_true", help="Read-only check of EEPROM and pos.")
  args = parser.parse_args()

  mpy_path = pathlib.Path(__file__).with_name("calibrate_sts3215_mpy.py")
  code = mpy_path.read_text(encoding="utf-8")

  mode = "scan" if args.scan else ("check" if args.check else "calibrate")
  motors = parse_motors(args.motors)

  if code.rstrip().endswith("main()"):
    code = code.rstrip()[:-6]
  override = (
      f"\nUART_ID = {args.uart}\n"
      f"TX_PIN = {args.tx}\n"
      f"RX_PIN = {args.rx}\n"
      f"BAUDRATE = {args.baud}\n"
      f"MOTORS = {motors!r}\n"
      f"MARGIN = {args.margin}\n"
      f"MODE = {mode!r}\n"
      f"try:\n"
      f"    main()\n"
      f"except Exception as _e:\n"
      f"    sys.print_exception(_e)\n"
      f"finally:\n"
      f"    print('__MPY_DONE__')\n"
  )

  ser = serial.Serial(args.port, 115200, timeout=0.05)
  done_event = threading.Event()
  try:
    _enter_paste_mode(ser)
    _paste_lines(ser, code + override)
    ser.reset_input_buffer()
    ser.write(b"\x04")  # Ctrl-D: execute pasted code
    ser.flush()

    def _reader() -> None:
      marker = b"__MPY_DONE__"
      prompt = b"\r\n>>> "
      pending = b""
      while not done_event.is_set():
        data = ser.read(ser.in_waiting or 1)
        if not data:
          continue
        pending += data

        # Stop cleanly on our completion marker or returned REPL prompt.
        for stop_tok in (marker, prompt):
          idx = pending.find(stop_tok)
          if idx != -1:
            if idx > 0:
              sys.stdout.buffer.write(pending[:idx])
              sys.stdout.buffer.flush()
            done_event.set()
            return

        # Keep only a small suffix in case marker/prompt splits across reads.
        keep = max(len(marker), len(prompt)) - 1
        if b"\n" in pending:
          # Flush complete lines immediately while keeping only partial trailing line if short.
          last_nl = pending.rfind(b"\n")
          tail = pending[last_nl + 1 :]
          if len(tail) > keep:
            sys.stdout.buffer.write(pending[:-keep])
            sys.stdout.buffer.flush()
            pending = pending[-keep:]
          else:
            sys.stdout.buffer.write(pending[: last_nl + 1])
            sys.stdout.buffer.flush()
            pending = tail
        elif b"\r" in pending:
          # Live single-line sweep updates end with spaces + next \r; flush immediately.
          sys.stdout.buffer.write(pending)
          sys.stdout.buffer.flush()
          pending = b""
        elif len(pending) > 64:
          sys.stdout.buffer.write(pending[:-keep])
          sys.stdout.buffer.flush()
          pending = pending[-keep:]

    t = threading.Thread(target=_reader, daemon=True)
    t.start()

    if mode in ("scan", "check"):
      while not done_event.is_set():
        time.sleep(0.05)
    else:
      while not done_event.is_set():
        rlist, _, _ = select.select([sys.stdin], [], [], 0.1)
        if not rlist:
          continue
        line = sys.stdin.readline()
        if not line or done_event.is_set():
          break
        ser.write(line.rstrip("\r\n").encode("utf-8") + b"\r")
        ser.flush()
      t.join(timeout=2.0)
  except KeyboardInterrupt:
    ser.write(b"\x03")
    ser.flush()
    print("\nInterrupted.")
  finally:
    done_event.set()
    ser.close()


if __name__ == "__main__":
  main()
