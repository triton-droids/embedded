#!/usr/bin/env python3
"""STS3215 2-DOF pan-tilt gimbal web controller backend.

Pure stdlib HTTP server (+ pyserial in real mode). Talks to a Raspberry Pi Pico
running ``pico_bridge_mpy.py`` in RAM (uploaded via MicroPython paste mode).

  python3 server.py --mock                    # simulated servos, no hardware access
  python3 server.py --port /dev/ttyACM0       # real hardware

Concurrency model
-----------------
* ``_state_lock`` guards all controller state (motors, estop, speed, pending moves).
* ``_io_lock`` serializes every bridge transaction (serial port is single-owner).
* Lock order is always io_lock -> state_lock; state_lock is never held while
  waiting for io_lock.
* The worker pops pending moves *while holding io_lock* and re-checks ``estop``
  right before each send. E-STOP / torque-off update state first, then take
  io_lock and send. Therefore any move popped before the E-STOP is on the wire
  before the torque-off, and no move can be sent after it.
"""

from __future__ import annotations

import argparse
import atexit
import json
import math
import mimetypes
import pathlib
import signal
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlsplit

HERE = pathlib.Path(__file__).resolve().parent
STATIC_DIR = pathlib.Path(__file__).with_name("static")
BRIDGE_PATH = pathlib.Path(__file__).with_name("pico_bridge_mpy.py")

SPEED_DEFAULT = 300  # ticks/s  (~26.4 deg/s, ~0.46 rad/s)
SPEED_MIN = 30
SPEED_MAX = 650  # ~57 deg/s, <= 1.00 rad/s
ACC_DEFAULT = 25
CENTER_TICK = 2048
TICKS_PER_REV = 4096

WORKER_PERIOD_S = 0.04  # 25 Hz: move coalescing / send
STATUS_PERIOD_S = 0.10  # 10 Hz telemetry
FULL_STATUS_PERIOD_S = 5.0  # re-read EEPROM limits / homing offset
RECONNECT_PERIOD_S = 3.0
LINK_FAILS_BEFORE_DISCONNECT = 3
ERROR_HOLD_S = 5.0
MAX_BODY_BYTES = 64 * 1024

ESTOP_MSG = "E-STOP is latched; release E-STOP first."


def ticks_to_deg(ticks):
  if ticks is None:
    return None
  return round((ticks - CENTER_TICK) * 360.0 / TICKS_PER_REV, 2)


def clamp(v, lo, hi):
  return lo if v < lo else hi if v > hi else v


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
  names = [n for n, _ in out]
  ids = [i for _, i in out]
  if len(set(names)) != len(names) or len(set(ids)) != len(ids):
    raise ValueError("Duplicate motor names or IDs.")
  for mid in ids:
    if not 0 <= mid <= 253:
      raise ValueError(f"Invalid servo ID {mid}.")
  return out


# ----------------------------------------------------------------------------
# Bridges (same JSON command protocol for real and mock)
# ----------------------------------------------------------------------------


class BridgeLinkError(Exception):
  """Transport-level failure (timeout, serial error, bridge not running)."""


class SerialBridge:
  """Uploads pico_bridge_mpy.py into RP2040 RAM and exchanges JSON lines."""

  def __init__(self, port, uart_id, tx, rx, baud, motors):
    self.port = port
    self.uart_id = uart_id
    self.tx = tx
    self.rx = rx
    self.baud = baud
    self.motors = motors
    self._ser = None
    self._buf = bytearray()
    self._seq = 0

  # -- paste-mode upload (same flow as ref/run_mpy_on_board.py) --
  @staticmethod
  def _read_until(ser, marker: bytes, timeout: float) -> bytes:
    buf = bytearray()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
      chunk = ser.read(ser.in_waiting or 1)
      if chunk:
        buf.extend(chunk)
        if marker in buf:
          return bytes(buf)
    return bytes(buf)

  def _enter_paste_mode(self):
    ser = self._ser
    ser.write(b"\x03\x03")  # Ctrl-C x2: interrupt running code (old bridge relaxes torque)
    time.sleep(0.1)
    ser.reset_input_buffer()
    ser.write(b"\x02")  # Ctrl-B: friendly REPL
    self._read_until(ser, b">>> ", timeout=0.6)
    ser.reset_input_buffer()
    ser.write(b"\x05")  # Ctrl-E: paste mode
    reply = self._read_until(ser, b"=== ", timeout=1.0)
    if b"=== " not in reply:
      raise BridgeLinkError(
          f"Board did not enter MicroPython paste mode (got: {reply!r}). "
          "Close Thonny/other serial monitors and retry.")

  def _paste_lines(self, script: str):
    for line in script.replace("\r\n", "\n").split("\n"):
      self._ser.write(line.encode("utf-8") + b"\r")
      self._ser.flush()
      self._read_until(self._ser, b"=== ", timeout=0.25)

  def build_script(self) -> str:
    code = BRIDGE_PATH.read_text(encoding="utf-8")
    lines = []
    for line in code.replace("\r\n", "\n").split("\n"):
      s = line.strip()
      if not s or s.startswith("#"):
        continue  # bridge has no multi-line strings, so this is safe and halves paste time
      lines.append(line.rstrip())
    while lines and lines[-1].strip() == "main()":
      lines.pop()
    lines += [
        f"UART_ID = {int(self.uart_id)}",
        f"TX_PIN = {int(self.tx)}",
        f"RX_PIN = {int(self.rx)}",
        f"BAUDRATE = {int(self.baud)}",
        f"MOTORS = {[(str(n), int(i)) for n, i in self.motors]!r}",
        "main()",
    ]
    return "\n".join(lines) + "\n"

  def open(self, timeout=8.0) -> dict:
    import serial  # lazy: --mock must not need pyserial or the port

    self.close_port()
    self._ser = serial.Serial(self.port, 115200, timeout=0.05, exclusive=True)
    self._buf.clear()
    self._enter_paste_mode()
    self._paste_lines(self.build_script())
    self._ser.reset_input_buffer()
    self._ser.write(b"\x04")  # Ctrl-D: compile & run
    self._ser.flush()
    deadline = time.monotonic() + timeout
    junk = []
    while time.monotonic() < deadline:
      line = self._readline(deadline)
      if line is None:
        break
      obj = self._parse_json_line(line)
      if obj is not None and obj.get("ready"):
        return obj
      junk.append(line)
      if "Traceback" in line or "Error" in line:
        deadline = min(deadline, time.monotonic() + 0.5)  # collect a bit more context
    tail = " | ".join(junk[-6:])
    raise BridgeLinkError(f"Bridge did not report ready: {tail[:400]}")

  def _readline(self, deadline):
    while True:
      nl = self._buf.find(b"\n")
      if nl != -1:
        raw = bytes(self._buf[:nl])
        del self._buf[:nl + 1]
        return raw.decode("utf-8", "replace").strip("\r\n")
      if time.monotonic() >= deadline:
        return None
      try:
        chunk = self._ser.read(self._ser.in_waiting or 1)
      except Exception as e:  # serial.SerialException, OSError
        raise BridgeLinkError(f"serial read failed: {e}") from e
      if chunk:
        self._buf.extend(chunk)
        if len(self._buf) > 1 << 16:
          self._buf.clear()

  @staticmethod
  def _parse_json_line(line):
    idx = line.find("@JSON:")
    if idx == -1:
      return None
    try:
      obj = json.loads(line[idx + 6:])
    except ValueError:
      return None
    return obj if isinstance(obj, dict) else None

  def request(self, cmd: dict, timeout: float = 1.0) -> dict:
    if self._ser is None:
      raise BridgeLinkError("serial port not open")
    self._seq = (self._seq + 1) % 1_000_000
    seq = self._seq
    payload = dict(cmd, seq=seq)
    try:
      self._ser.write(json.dumps(payload, separators=(",", ":")).encode() + b"\r\n")
      self._ser.flush()
    except Exception as e:
      raise BridgeLinkError(f"serial write failed: {e}") from e
    deadline = time.monotonic() + timeout
    while True:
      line = self._readline(deadline)
      if line is None:
        raise BridgeLinkError(f"bridge timeout on {cmd.get('cmd')}")
      obj = self._parse_json_line(line)
      if obj is None:
        if "Traceback" in line or line.startswith(">>>"):
          raise BridgeLinkError(f"bridge exited: {line[:200]}")
        continue
      if obj.get("seq") == seq:
        return obj
      # stale reply from an earlier timed-out request: discard

  def close_port(self):
    if self._ser is not None:
      try:
        self._ser.close()
      except Exception:
        pass
      self._ser = None

  def close(self):
    """Ctrl-C the bridge (its finally-block relaxes all servos) and close the port."""
    if self._ser is None:
      return
    try:
      self._ser.write(b"\x03")
      self._ser.flush()
      self._read_until(self._ser, b"bye", timeout=0.5)
      self._ser.write(b"\x03")
      self._ser.flush()
    except Exception:
      pass
    self.close_port()


class MockBridge:
  """In-process simulation of pico_bridge_mpy.py + two STS3215 servos."""

  DEFAULTS = {
      "yaw": (1306, 3408, 722),
      "pitch": (638, 2712, -415),
  }

  def __init__(self, motors):
    self.motors = motors
    self.servos = {}
    for i, (name, mid) in enumerate(motors):
      lo, hi, off = self.DEFAULTS.get(name, (1024 - 200 * i, 3072 + 200 * i, 0))
      self.servos[mid] = {
          "pos": 2048.0, "goal": 2048, "speed": SPEED_DEFAULT, "acc": ACC_DEFAULT,
          "torque": 0, "min": lo, "max": hi, "off": off, "vel": 0.0,
      }
    self._t = time.monotonic()
    self.is_open = False

  def open(self, timeout=8.0):
    self.is_open = True
    self._t = time.monotonic()
    return {"ready": True, "ids": [m for _, m in self.motors]}

  def _integrate(self):
    now = time.monotonic()
    dt = min(now - self._t, 0.5)
    self._t = now
    for s in self.servos.values():
      s["vel"] = 0.0
      if not s["torque"]:
        continue
      err = s["goal"] - s["pos"]
      step = s["speed"] * dt
      if abs(err) <= step:
        s["pos"] = float(s["goal"])
      else:
        s["pos"] += math.copysign(step, err)
        s["vel"] = math.copysign(s["speed"], err)

  def _ids(self, cmd):
    ids = cmd.get("ids")
    return [m for _, m in self.motors] if ids is None else [int(i) for i in ids]

  def request(self, cmd: dict, timeout: float = 1.0) -> dict:
    if not self.is_open:
      raise BridgeLinkError("mock bridge closed")
    self._integrate()
    c = cmd.get("cmd")
    if c == "ping":
      return {"ok": True}
    if c == "status":
      out = []
      for mid in self._ids(cmd):
        s = self.servos.get(mid)
        if s is None:
          out.append({"id": mid, "online": False, "error": "timeout"})
          continue
        moving = int(s["torque"] and abs(s["goal"] - s["pos"]) > 1)
        out.append({
            "id": mid, "online": True, "pos": int(round(s["pos"])), "speed": int(s["vel"]),
            "load": (40 if moving else 8) if s["torque"] else 0,
            "volt": 6.4, "temp": 28, "moving": moving, "torque": s["torque"],
            "min": s["min"], "max": s["max"], "homing_offset": s["off"],
        })
      return {"ok": True, "servos": out}
    if c == "move":
      mid = int(cmd["id"])
      s = self.servos.get(mid)
      if s is None:
        return {"ok": False, "id": mid, "error": f"Motor ID {mid} timeout"}
      s["goal"] = int(clamp(int(cmd["goal"]), s["min"], s["max"]))
      s["speed"] = int(clamp(int(cmd.get("speed", 300)), 1, 650))
      s["acc"] = int(clamp(int(cmd.get("acc", 25)), 1, 100))
      s["torque"] = 1
      return {"ok": True, "id": mid, "goal": s["goal"], "speed": s["speed"], "acc": s["acc"]}
    if c == "torque":
      en = 1 if cmd.get("enable") else 0
      res = []
      for mid in self._ids(cmd):
        s = self.servos.get(mid)
        if s is None:
          res.append({"id": mid, "ok": False, "error": "timeout"})
          continue
        r = {"id": mid, "ok": True, "torque": en}
        if en:
          s["goal"] = int(round(s["pos"]))
          r["pos"] = s["goal"]
        s["torque"] = en
        res.append(r)
      return {"ok": all(r["ok"] for r in res), "results": res}
    if c == "stop":
      res = []
      for mid in set(self._ids(cmd)) | set(self.servos):
        if mid in self.servos:
          self.servos[mid]["torque"] = 0
        res.append({"id": mid, "ok": mid in self.servos})
      return {"ok": all(r["ok"] for r in res), "results": res}
    return {"ok": False, "error": f"unknown cmd: {c}"}

  def close(self):
    if self.is_open:
      for s in self.servos.values():
        s["torque"] = 0
    self.is_open = False


# ----------------------------------------------------------------------------
# Controller
# ----------------------------------------------------------------------------


class ApiError(Exception):
  def __init__(self, status: int, message: str):
    super().__init__(message)
    self.status = status
    self.message = message


class Motor:
  def __init__(self, name: str, mid: int):
    self.name = name
    self.id = mid
    self.pos = None
    self.target = None
    self.eeprom_min = None
    self.eeprom_max = None
    self.soft_min = None
    self.soft_max = None
    self.homing_offset = None
    self.volt = None
    self.temp = None
    self.load = None
    self.torque = 0
    self.moving = 0
    self.invert = False
    self.online = False

  @property
  def limits_known(self) -> bool:
    return (self.eeprom_min is not None and self.eeprom_max is not None
            and self.eeprom_min < self.eeprom_max)

  def to_dict(self) -> dict:
    return {
        "name": self.name, "id": self.id,
        "pos": self.pos, "target": self.target,
        "deg": ticks_to_deg(self.pos), "target_deg": ticks_to_deg(self.target),
        "eeprom_min": self.eeprom_min, "eeprom_max": self.eeprom_max,
        "soft_min": self.soft_min, "soft_max": self.soft_max,
        "homing_offset": self.homing_offset,
        "volt": self.volt, "temp": self.temp, "load": self.load,
        "torque": self.torque, "moving": self.moving,
        "invert": self.invert, "online": self.online,
    }


def _number(value, what: str) -> float:
  if isinstance(value, bool) or value is None:
    raise ApiError(400, f"'{what}' must be a number.")
  if isinstance(value, str):
    try:
      value = float(value.strip())
    except ValueError:
      raise ApiError(400, f"'{what}' must be a number.") from None
  if not isinstance(value, (int, float)) or not math.isfinite(value):
    raise ApiError(400, f"'{what}' must be a finite number.")
  return value


def _bool(value, what: str) -> bool:
  if isinstance(value, bool):
    return value
  if isinstance(value, (int, float)) and value in (0, 1):
    return bool(value)
  if isinstance(value, str) and value.strip().lower() in ("true", "false", "1", "0", "on", "off"):
    return value.strip().lower() in ("true", "1", "on")
  raise ApiError(400, f"'{what}' must be a boolean.")


class Controller:
  def __init__(self, bridge, motors, port: str, mock: bool, log=print):
    self.bridge = bridge
    self.port = port
    self.mock = mock
    self.log = log
    self.motors = [Motor(n, i) for n, i in motors]
    self._by_name = {m.name: m for m in self.motors}
    self._by_id = {m.id: m for m in self.motors}
    self._state_lock = threading.Lock()
    self._io_lock = threading.Lock()
    self._pending: dict[str, tuple[int, int]] = {}
    self._stop_evt = threading.Event()
    self._worker = None
    self._shutdown_done = False
    self._shutdown_lock = threading.Lock()
    self.estop = False
    self.speed = SPEED_DEFAULT
    self.connected = False
    self._link_fails = 0
    self._error = None
    self._error_t = 0.0
    self._last_full = 0.0

  # ---------------- helpers ----------------
  def _set_error(self, msg):
    with self._state_lock:
      self._error = msg
      self._error_t = time.monotonic()
    self.log(f"[error] {msg}")

  def _call(self, cmd: dict, timeout: float = 1.0) -> dict:
    """Must be called with _io_lock held."""
    try:
      reply = self.bridge.request(cmd, timeout=timeout)
    except BridgeLinkError as e:
      self._link_fails += 1
      if self._link_fails >= LINK_FAILS_BEFORE_DISCONNECT:
        with self._state_lock:
          self.connected = False
          self._pending.clear()
          for m in self.motors:
            m.online = False
      self._set_error(f"link: {e}")
      raise
    self._link_fails = 0
    return reply

  def _ids(self):
    return [m.id for m in self.motors]

  def resolve_motor(self, body: dict) -> Motor:
    if "name" in body and body["name"] is not None:
      m = self._by_name.get(str(body["name"]))
      if m is None:
        raise ApiError(400, f"Unknown motor name: {body['name']!r}.")
      return m
    if "id" in body and body["id"] is not None:
      try:
        mid = int(_number(body["id"], "id"))
      except ApiError:
        raise ApiError(400, f"Unknown motor id: {body['id']!r}.") from None
      m = self._by_id.get(mid)
      if m is None:
        raise ApiError(400, f"Unknown motor id: {body['id']!r}.")
      return m
    raise ApiError(400, "Specify motor 'name' or 'id'.")

  def _lookup_key(self, key) -> Motor:
    m = self._by_name.get(str(key))
    if m is None:
      try:
        m = self._by_id.get(int(str(key)))
      except ValueError:
        m = None
    if m is None:
      raise ApiError(400, f"Unknown motor: {key!r}.")
    return m

  def _require_ready_locked(self, motors):
    if self.estop:
      raise ApiError(409, ESTOP_MSG)
    if not self.connected:
      raise ApiError(503, "Servo bridge is not connected.")
    for m in motors:
      if not m.limits_known:
        raise ApiError(503, f"EEPROM limits for '{m.name}' not loaded yet.")

  # ---------------- state ----------------
  def state(self) -> dict:
    with self._state_lock:
      err = self._error
      if err is not None and self.connected and time.monotonic() - self._error_t > ERROR_HOLD_S:
        err = self._error = None
      return {
          "connected": self.connected, "mock": self.mock, "port": self.port,
          "estop": self.estop, "speed": self.speed,
          "speed_min": SPEED_MIN, "speed_max": SPEED_MAX,
          "timestamp": round(time.time(), 3), "error": err,
          "motors": [m.to_dict() for m in self.motors],
      }

  def _merge_status(self, reply: dict):
    with self._state_lock:
      for s in reply.get("servos", []):
        m = self._by_id.get(s.get("id"))
        if m is None:
          continue
        m.online = bool(s.get("online"))
        if not m.online:
          continue
        m.pos = int(s["pos"])
        m.volt = s.get("volt")
        m.temp = s.get("temp")
        m.load = s.get("load")
        m.moving = int(s.get("moving", 0))
        m.torque = int(s.get("torque", 0))
        m.homing_offset = s.get("homing_offset")
        emin, emax = s.get("min"), s.get("max")
        if emin is not None and emax is not None:
          was_known = m.limits_known
          m.eeprom_min, m.eeprom_max = int(emin), int(emax)
          if m.limits_known:
            if not was_known or m.soft_min is None:
              m.soft_min, m.soft_max = m.eeprom_min, m.eeprom_max
            else:  # EEPROM changed under us: keep soft range inside it
              m.soft_min = clamp(m.soft_min, m.eeprom_min, m.eeprom_max)
              m.soft_max = clamp(m.soft_max, m.eeprom_min, m.eeprom_max)
              if m.soft_min >= m.soft_max:
                m.soft_min, m.soft_max = m.eeprom_min, m.eeprom_max
        if m.target is None:
          m.target = m.pos

  # ---------------- connection ----------------
  def connect(self) -> bool:
    with self._io_lock:
      try:
        info = self.bridge.open()
        self.log(f"[bridge] ready: {info}")
        self._link_fails = 0
        # Fail-safe start: torque OFF on every servo, then load telemetry/limits.
        self.bridge.request({"cmd": "stop", "ids": self._ids()}, timeout=2.0)
        reply = self.bridge.request({"cmd": "status", "ids": self._ids(), "full": True}, timeout=2.0)
      except Exception as e:  # BridgeLinkError, serial.SerialException, OSError
        with self._state_lock:
          self.connected = False
        self._set_error(f"connect failed: {e}")
        return False
      self._last_full = time.monotonic()
      with self._state_lock:
        self._pending.clear()
        for m in self.motors:
          m.target = None
      self._merge_status(reply)
      with self._state_lock:
        self.connected = True
        self._error = None
      return True

  def start(self):
    self.connect()
    self._worker = threading.Thread(target=self._run, name="servo-worker", daemon=True)
    self._worker.start()

  def _run(self):
    next_status = 0.0
    next_reconnect = time.monotonic() + RECONNECT_PERIOD_S
    while not self._stop_evt.wait(WORKER_PERIOD_S):
      now = time.monotonic()
      if not self.connected:
        if now >= next_reconnect:
          next_reconnect = now + RECONNECT_PERIOD_S
          self.log("[bridge] reconnecting ...")
          self.connect()
        continue
      try:
        self._flush_moves()
        if now >= next_status:
          next_status = now + STATUS_PERIOD_S
          self._poll_status()
      except BridgeLinkError:
        pass  # already recorded; disconnect handled by _call
      except Exception as e:  # never let the worker die
        self._set_error(f"worker: {type(e).__name__}: {e}")

  def _flush_moves(self):
    with self._io_lock:
      with self._state_lock:
        if self.estop or not self.connected:
          self._pending.clear()
          return
        batch = list(self._pending.items())
        self._pending.clear()
      for name, (goal, speed) in batch:
        m = self._by_name[name]
        with self._state_lock:
          if self.estop:  # latched while we were sending: drop everything
            return
        reply = self._call({"cmd": "move", "id": m.id, "goal": goal,
                            "speed": speed, "acc": ACC_DEFAULT})
        if reply.get("ok"):
          with self._state_lock:
            m.torque = 1
        else:
          self._set_error(f"move {name}: {reply.get('error')}")

  def _poll_status(self):
    now = time.monotonic()
    full = now - self._last_full >= FULL_STATUS_PERIOD_S
    with self._io_lock:
      reply = self._call({"cmd": "status", "ids": self._ids(), "full": full})
    if full:
      self._last_full = now
    if reply.get("ok"):
      self._merge_status(reply)

  # ---------------- commands (called from HTTP threads) ----------------
  def move(self, body: dict) -> dict:
    items = []
    if "targets" in body:
      targets = body["targets"]
      if not isinstance(targets, dict) or not targets:
        raise ApiError(400, "'targets' must be a non-empty object {name: ticks}.")
      for key, val in targets.items():
        items.append((self._lookup_key(key), _number(val, f"targets.{key}")))
    else:
      m = self.resolve_motor(body)
      if "target" not in body:
        raise ApiError(400, "Missing 'target'.")
      items.append((m, _number(body["target"], "target")))
    speed_req = body.get("speed")
    with self._state_lock:
      self._require_ready_locked([m for m, _ in items])
      speed = self.speed if speed_req is None else int(round(
          clamp(_number(speed_req, "speed"), SPEED_MIN, SPEED_MAX)))
      clamped = {}
      for m, t in items:
        goal = int(clamp(int(round(t)), m.soft_min, m.soft_max))
        self._pending[m.name] = (goal, speed)  # coalesce: newest target wins
        m.target = goal
        clamped[m.name] = goal
    return {"clamped_targets": clamped, "speed": speed}

  def center(self, body: dict) -> dict:
    targets = {m.name: CENTER_TICK for m in self.motors}
    req = {"targets": targets}
    if body.get("speed") is not None:
      req["speed"] = body["speed"]
    return self.move(req)

  def set_speed(self, body: dict) -> dict:
    if "speed" not in body:
      raise ApiError(400, "Missing 'speed'.")
    sp = int(round(clamp(_number(body["speed"], "speed"), SPEED_MIN, SPEED_MAX)))
    with self._state_lock:
      self.speed = sp
    return {"speed": sp}

  def set_limits(self, body: dict) -> dict:
    m = self.resolve_motor(body)
    smin = body.get("soft_min")
    smax = body.get("soft_max")
    inv = body.get("invert")
    smin = None if smin is None else int(round(_number(smin, "soft_min")))
    smax = None if smax is None else int(round(_number(smax, "soft_max")))
    inv = None if inv is None else _bool(inv, "invert")
    with self._state_lock:
      if (smin is not None or smax is not None) and not m.limits_known:
        raise ApiError(503, f"EEPROM limits for '{m.name}' not loaded yet.")
      if m.limits_known:
        new_min = m.soft_min if smin is None else clamp(smin, m.eeprom_min, m.eeprom_max)
        new_max = m.soft_max if smax is None else clamp(smax, m.eeprom_min, m.eeprom_max)
        if new_min >= new_max:
          raise ApiError(400, f"soft_min ({new_min}) must be < soft_max ({new_max}) "
                         f"within EEPROM [{m.eeprom_min}, {m.eeprom_max}].")
        m.soft_min, m.soft_max = new_min, new_max
        # Re-clamp anything not yet sent; do NOT move the joint on our own.
        if m.name in self._pending:
          goal, sp = self._pending[m.name]
          self._pending[m.name] = (clamp(goal, new_min, new_max), sp)
          m.target = self._pending[m.name][0]
      if inv is not None:
        m.invert = inv
    return {}

  def torque(self, body: dict) -> dict:
    if "enable" not in body:
      raise ApiError(400, "Missing 'enable'.")
    enable = _bool(body["enable"], "enable")
    has_sel = body.get("name") is not None or body.get("id") is not None
    targets = [self.resolve_motor(body)] if has_sel else list(self.motors)
    with self._state_lock:
      if enable:
        self._require_ready_locked([])
      else:
        for m in targets:
          self._pending.pop(m.name, None)
    with self._io_lock:
      with self._state_lock:  # re-check under io_lock: E-STOP may have latched meanwhile
        if enable and self.estop:
          raise ApiError(409, ESTOP_MSG)
        if not self.connected:
          raise ApiError(503, "Servo bridge is not connected.")
      try:
        reply = self._call({"cmd": "torque", "ids": [m.id for m in targets],
                            "enable": 1 if enable else 0})
      except BridgeLinkError as e:
        raise ApiError(503, f"Bridge error: {e}") from None
    with self._state_lock:
      for r in reply.get("results", []):
        m = self._by_id.get(r.get("id"))
        if m is None or not r.get("ok"):
          continue
        m.torque = 1 if enable else 0
        if enable and r.get("pos") is not None:
          m.pos = m.target = int(r["pos"])
    if not reply.get("ok"):
      raise ApiError(502, f"Torque command partially failed: {reply}")
    return {}

  def estop_cmd(self, body: dict) -> dict:
    release = _bool(body.get("release", False), "release")
    with self._state_lock:
      if release:
        self.estop = False  # torque stays OFF until user explicitly moves/enables
        self.log("[estop] released (torque remains OFF)")
        return {}
      self.estop = True
      self._pending.clear()
    self.log("[estop] LATCHED -> torque OFF")
    sent = self._send_stop()
    with self._state_lock:
      for m in self.motors:
        if m.pos is not None:
          m.target = m.pos
    if not sent:
      raise ApiError(503, "E-STOP latched, but torque-off could not be confirmed by the bridge!")
    return {}

  def _send_stop(self, timeout=1.5) -> bool:
    with self._io_lock:
      # Always attempt, even if the link is flagged down: best-effort beats silence.
      try:
        reply = self._call({"cmd": "stop", "ids": self._ids()}, timeout=timeout)
      except BridgeLinkError:
        return False
    with self._state_lock:
      for r in reply.get("results", []):
        m = self._by_id.get(r.get("id"))
        if m is not None and r.get("ok"):
          m.torque = 0
    return bool(reply.get("ok"))

  # ---------------- shutdown ----------------
  def shutdown(self):
    with self._shutdown_lock:
      if self._shutdown_done:
        return
      self._shutdown_done = True
    self._stop_evt.set()
    with self._state_lock:
      self._pending.clear()
    try:
      ok = self._send_stop(timeout=1.0)
      self.log(f"[shutdown] torque OFF sent to all motors (confirmed={ok})")
    except Exception as e:
      self.log(f"[shutdown] torque OFF failed: {e}")
    with self._io_lock:
      try:
        self.bridge.close()
      except Exception as e:
        self.log(f"[shutdown] bridge close failed: {e}")
      with self._state_lock:
        self.connected = False
    if self._worker is not None and self._worker is not threading.current_thread():
      self._worker.join(timeout=2.0)
    self.log("[shutdown] done")


# ----------------------------------------------------------------------------
# HTTP
# ----------------------------------------------------------------------------


class Handler(BaseHTTPRequestHandler):
  server_version = "STS3215Gimbal/1.0"
  protocol_version = "HTTP/1.1"
  controller: Controller = None  # set by make_server
  verbose = False

  def log_message(self, fmt, *args):
    if self.verbose:
      sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

  # ---- responses ----
  def _send(self, status, body: bytes, ctype: str, extra=None):
    self.send_response(status)
    self.send_header("Content-Type", ctype)
    self.send_header("Content-Length", str(len(body)))
    self.send_header("Cache-Control", "no-store")
    self.send_header("X-Content-Type-Options", "nosniff")
    for k, v in (extra or {}).items():
      self.send_header(k, v)
    self.end_headers()
    if self.command != "HEAD":
      self.wfile.write(body)

  def _json(self, status, obj):
    self._send(status, json.dumps(obj).encode("utf-8"), "application/json; charset=utf-8")

  def _error(self, status, msg):
    self._json(status, {"ok": False, "error": msg, "state": self.controller.state()})

  def _read_json(self) -> dict:
    length = self.headers.get("Content-Length")
    try:
      n = int(length) if length else 0
    except ValueError:
      raise ApiError(400, "Invalid Content-Length.") from None
    if n < 0 or n > MAX_BODY_BYTES:
      raise ApiError(413, "Request body too large.")
    raw = self.rfile.read(n) if n else b""
    if not raw.strip():
      return {}
    try:
      body = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
      raise ApiError(400, "Invalid JSON body.") from None
    if not isinstance(body, dict):
      raise ApiError(400, "JSON body must be an object.")
    return body

  # ---- static ----
  def _serve_file(self, rel: str):
    rel = unquote(rel)
    parts = rel.replace("\\", "/").split("/")
    if "\x00" in rel or ".." in parts or rel.startswith("/") or "\\" in rel:
      return self._json(403, {"ok": False, "error": "Forbidden path."})
    root = STATIC_DIR.resolve()
    try:
      target = (root / rel).resolve()
    except (OSError, RuntimeError):
      return self._json(404, {"ok": False, "error": "Not found."})
    if not target.is_relative_to(root):
      return self._json(403, {"ok": False, "error": "Forbidden path."})
    if not target.is_file():
      return self._json(404, {"ok": False, "error": "Not found."})
    ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
    if ctype.startswith("text/") or ctype in ("application/javascript", "application/json",
                                              "image/svg+xml"):
      ctype += "; charset=utf-8"
    try:
      data = target.read_bytes()
    except OSError:
      return self._json(404, {"ok": False, "error": "Not found."})
    self._send(200, data, ctype)

  # ---- routing ----
  def do_HEAD(self):
    self.do_GET()

  def do_GET(self):
    path = urlsplit(self.path).path
    if path == "/api/state":
      return self._json(200, self.controller.state())
    if path in ("/", "/index.html"):
      return self._serve_file("index.html")
    if path.startswith("/static/"):
      return self._serve_file(path[len("/static/"):])
    if path == "/favicon.ico":
      return self._send(204, b"", "image/x-icon")
    self._json(404, {"ok": False, "error": "Not found."})

  ROUTES = {
      "/api/move": "move",
      "/api/center": "center",
      "/api/torque": "torque",
      "/api/estop": "estop_cmd",
      "/api/limits": "set_limits",
      "/api/speed": "set_speed",
  }

  def do_POST(self):
    path = urlsplit(self.path).path
    meth = self.ROUTES.get(path)
    if meth is None:
      # drain body to keep the connection sane
      try:
        self._read_json()
      except ApiError:
        pass
      return self._json(404, {"ok": False, "error": "Not found."})
    try:
      body = self._read_json()
      result = getattr(self.controller, meth)(body)
    except ApiError as e:
      return self._error(e.status, e.message)
    except Exception as e:  # defensive: never leak a traceback page
      return self._error(500, f"{type(e).__name__}: {e}")
    resp = {"ok": True}
    resp.update(result or {})
    resp["state"] = self.controller.state()
    self._json(200, resp)


def make_server(controller, host, port, verbose=False):
  handler = type("BoundHandler", (Handler,), {"controller": controller, "verbose": verbose})
  httpd = ThreadingHTTPServer((host, port), handler)
  httpd.daemon_threads = True
  return httpd


def build_arg_parser():
  p = argparse.ArgumentParser(description="STS3215 pan-tilt gimbal web controller backend.")
  p.add_argument("--host", default="127.0.0.1", help="HTTP bind address (default 127.0.0.1).")
  p.add_argument("--http-port", type=int, default=8765, help="HTTP port (0 = ephemeral).")
  p.add_argument("--port", default="/dev/ttyACM0", help="Pico MicroPython serial port.")
  p.add_argument("--uart", type=int, default=1, help="RP2040 UART id (default 1).")
  p.add_argument("--tx", type=int, default=20, help="UART TX GPIO (RP2040 UART1: 20).")
  p.add_argument("--rx", type=int, default=21, help="UART RX GPIO (RP2040 UART1: 21).")
  p.add_argument("--baud", type=int, default=1_000_000, help="STS3215 bus baudrate.")
  p.add_argument("--motors", default="yaw:1,pitch:2", help="Comma-separated name:id list.")
  p.add_argument("--mock", action="store_true", help="Simulated servos, zero hardware access.")
  p.add_argument("--verbose", action="store_true", help="Log every HTTP request.")
  return p


def main(argv=None):
  args = build_arg_parser().parse_args(argv)
  motors = parse_motors(args.motors)

  def log(msg):
    print(msg, flush=True)

  if args.mock:
    bridge = MockBridge(motors)
    port_label = "mock"
  else:
    bridge = SerialBridge(args.port, args.uart, args.tx, args.rx, args.baud, motors)
    port_label = args.port

  controller = Controller(bridge, motors, port_label, args.mock, log=log)
  atexit.register(controller.shutdown)
  controller.start()
  if not controller.connected:
    log("[warn] bridge not connected yet; serving UI anyway and retrying in background")

  httpd = make_server(controller, args.host, args.http_port, args.verbose)

  def on_signal(signum, _frame):
    log(f"[signal] {signal.Signals(signum).name}: stopping")

    def _stop():
      controller.shutdown()  # torque OFF first
      httpd.shutdown()
    threading.Thread(target=_stop, daemon=True).start()

  signal.signal(signal.SIGINT, on_signal)
  signal.signal(signal.SIGTERM, on_signal)

  host, port = httpd.server_address[:2]
  log(f"LISTENING http://{host}:{port}/  (mock={args.mock}, serial={port_label})")
  try:
    httpd.serve_forever(poll_interval=0.2)
  finally:
    controller.shutdown()
    httpd.server_close()
  return 0


if __name__ == "__main__":
  sys.exit(main())
