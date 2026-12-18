#!/usr/bin/env python3
"""Tests for server.py (--mock over real HTTP) and pico_bridge_mpy.py (fake UART bus).

Never touches /dev/ttyACM0.
"""

import http.client
import json
import os
import pathlib
import py_compile
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
SERVER = HERE / "server.py"
BRIDGE = HERE / "pico_bridge_mpy.py"

YAW_MIN, YAW_MAX = 1306, 3408
PITCH_MIN, PITCH_MAX = 638, 2712


class MockServer:
  def __init__(self):
    self.proc = subprocess.Popen(
        [sys.executable, str(SERVER), "--mock", "--host", "127.0.0.1", "--http-port", "0"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=str(HERE))
    self.lines = []
    self._ready = threading.Event()
    self.base = None
    threading.Thread(target=self._drain, daemon=True).start()
    if not self._ready.wait(10):
      self.stop()
      raise RuntimeError("server did not start:\n" + "".join(self.lines))

  def _drain(self):
    for line in self.proc.stdout:
      self.lines.append(line)
      if line.startswith("LISTENING "):
        self.base = line.split()[1].rstrip("/")
        self._ready.set()

  def output(self):
    return "".join(self.lines)

  def stop(self, sig=signal.SIGTERM, timeout=5):
    if self.proc.poll() is None:
      self.proc.send_signal(sig)
      try:
        self.proc.wait(timeout)
      except subprocess.TimeoutExpired:
        self.proc.kill()
        self.proc.wait()
    return self.proc.returncode

  def request(self, method, path, body=None, raw=None):
    data = raw if raw is not None else (None if body is None else json.dumps(body).encode())
    req = urllib.request.Request(self.base + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
      with urllib.request.urlopen(req, timeout=5) as r:
        return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
      payload = e.read()
      try:
        return e.code, json.loads(payload)
      except ValueError:
        return e.code, payload

  def get(self, path):
    return self.request("GET", path)

  def post(self, path, body=None, raw=None):
    return self.request("POST", path, {} if body is None and raw is None else body, raw)


def motor(state, name):
  return next(m for m in state["motors"] if m["name"] == name)


class ServerTestBase(unittest.TestCase):
  def setUp(self):
    self.srv = MockServer()

  def tearDown(self):
    self.srv.stop()
    self.srv.proc.stdout.close()

  def wait_for(self, pred, timeout=5.0):
    deadline = time.monotonic() + timeout
    st = None
    while time.monotonic() < deadline:
      _, st = self.srv.get("/api/state")
      if pred(st):
        return st
      time.sleep(0.05)
    self.fail(f"condition not reached; last state: {json.dumps(st)}")


class TestState(ServerTestBase):
  def test_initial_state(self):
    code, st = self.srv.get("/api/state")
    self.assertEqual(code, 200)
    self.assertTrue(st["connected"])
    self.assertTrue(st["mock"])
    self.assertFalse(st["estop"])
    self.assertEqual((st["speed"], st["speed_min"], st["speed_max"]), (300, 30, 650))
    self.assertIsNone(st["error"])
    self.assertIsInstance(st["timestamp"], float)
    self.assertEqual([(m["name"], m["id"]) for m in st["motors"]], [("yaw", 1), ("pitch", 2)])
    keys = {"name", "id", "pos", "target", "deg", "target_deg", "eeprom_min", "eeprom_max",
            "soft_min", "soft_max", "homing_offset", "volt", "temp", "load", "torque",
            "moving", "invert", "online"}
    for m in st["motors"]:
      self.assertTrue(keys.issubset(m), keys - set(m))
      self.assertEqual(m["torque"], 0, "torque must be OFF on startup")
      self.assertTrue(m["online"])
      self.assertEqual(m["pos"], 2048)
      self.assertEqual(m["deg"], 0.0)
      self.assertFalse(m["invert"])
    y, p = motor(st, "yaw"), motor(st, "pitch")
    self.assertEqual((y["eeprom_min"], y["eeprom_max"], y["soft_min"], y["soft_max"]),
                     (YAW_MIN, YAW_MAX, YAW_MIN, YAW_MAX))
    self.assertEqual((p["eeprom_min"], p["eeprom_max"], p["soft_min"], p["soft_max"]),
                     (PITCH_MIN, PITCH_MAX, PITCH_MIN, PITCH_MAX))

  def test_unknown_route_and_bad_json(self):
    self.assertEqual(self.srv.get("/api/nope")[0], 404)
    code, body = self.srv.post("/api/move", raw=b"{not json")
    self.assertEqual(code, 400)
    self.assertFalse(body["ok"])
    code, _ = self.srv.post("/api/move", raw=b"[1,2]")
    self.assertEqual(code, 400)


class TestMove(ServerTestBase):
  def test_move_clamps_to_soft_limits(self):
    code, r = self.srv.post("/api/move", {"name": "yaw", "target": 9999})
    self.assertEqual(code, 200)
    self.assertTrue(r["ok"])
    self.assertEqual(r["clamped_targets"], {"yaw": YAW_MAX})
    self.assertEqual(motor(r["state"], "yaw")["target"], YAW_MAX)

    code, r = self.srv.post("/api/move", {"id": 2, "target": -50})
    self.assertEqual(code, 200)
    self.assertEqual(r["clamped_targets"], {"pitch": PITCH_MIN})

  def test_move_targets_dict_and_speed_clamp(self):
    code, r = self.srv.post("/api/move", {"targets": {"yaw": 2100.4, "pitch": 5000}, "speed": 5000})
    self.assertEqual(code, 200)
    self.assertEqual(r["clamped_targets"], {"yaw": 2100, "pitch": PITCH_MAX})
    self.assertEqual(r["speed"], 650)
    self.assertEqual(r["state"]["speed"], 300, "per-move speed must not change global speed")

  def test_move_with_tightened_limits(self):
    self.assertEqual(self.srv.post("/api/limits", {"name": "yaw", "soft_min": 1800, "soft_max": 2300})[0], 200)
    _, r = self.srv.post("/api/move", {"name": "yaw", "target": 3000})
    self.assertEqual(r["clamped_targets"]["yaw"], 2300)
    _, r = self.srv.post("/api/move", {"name": "yaw", "target": 1500})
    self.assertEqual(r["clamped_targets"]["yaw"], 1800)

  def test_move_invalid_inputs(self):
    for body in ({"name": "roll", "target": 2048}, {"id": 9, "target": 2048},
                 {"name": "yaw"}, {"name": "yaw", "target": "abc"},
                 {"name": "yaw", "target": True}, {"target": 2048},
                 {"targets": {}}, {"targets": {"yaw": None}}, {"name": "yaw", "target": float("nan")}):
      raw = json.dumps(body).encode()  # NaN serializes as NaN; server must reject
      code, r = self.srv.post("/api/move", raw=raw)
      self.assertEqual(code, 400, body)
      self.assertFalse(r["ok"])

  def test_mock_motion_reaches_target_and_torque_on(self):
    self.srv.post("/api/speed", {"speed": 650})
    self.srv.post("/api/move", {"name": "yaw", "target": 2248})
    st = self.wait_for(lambda s: motor(s, "yaw")["pos"] == 2248, timeout=3)
    y = motor(st, "yaw")
    self.assertEqual(y["torque"], 1)
    self.assertEqual(y["deg"], round(200 * 360 / 4096, 2))

  def test_rapid_moves_coalesce(self):
    for t in range(2000, 2400, 4):  # 100 rapid slider updates
      self.srv.post("/api/move", {"name": "pitch", "target": t, "speed": 650})
    st = self.wait_for(lambda s: motor(s, "pitch")["pos"] == 2396, timeout=3)
    self.assertEqual(motor(st, "pitch")["target"], 2396)


class TestLimits(ServerTestBase):
  def test_tighten_soft_limits(self):
    code, r = self.srv.post("/api/limits", {"name": "pitch", "soft_min": 1000, "soft_max": 2000, "invert": True})
    self.assertEqual(code, 200)
    p = motor(r["state"], "pitch")
    self.assertEqual((p["soft_min"], p["soft_max"], p["invert"]), (1000, 2000, True))
    self.assertEqual((p["eeprom_min"], p["eeprom_max"]), (PITCH_MIN, PITCH_MAX))

  def test_soft_limits_clamped_to_eeprom(self):
    code, r = self.srv.post("/api/limits", {"id": 1, "soft_min": 0, "soft_max": 4095})
    self.assertEqual(code, 200)
    y = motor(r["state"], "yaw")
    self.assertEqual((y["soft_min"], y["soft_max"]), (YAW_MIN, YAW_MAX))

  def test_reject_inverted_or_equal(self):
    for body in ({"name": "yaw", "soft_min": 3000, "soft_max": 2000},
                 {"name": "yaw", "soft_min": 2000, "soft_max": 2000},
                 {"name": "yaw", "soft_min": 5000, "soft_max": 6000}):  # both clamp to 3408
      code, r = self.srv.post("/api/limits", body)
      self.assertEqual(code, 400, body)
      self.assertFalse(r["ok"])
      y = motor(r["state"], "yaw")
      self.assertEqual((y["soft_min"], y["soft_max"]), (YAW_MIN, YAW_MAX), "rejected update must not apply")

  def test_unknown_motor(self):
    self.assertEqual(self.srv.post("/api/limits", {"name": "roll", "soft_min": 1})[0], 400)


class TestSpeed(ServerTestBase):
  def test_speed_clamp(self):
    for req, exp in ((5, 30), (10000, 650), (250, 250), (-1, 30), (299.6, 300)):
      code, r = self.srv.post("/api/speed", {"speed": req})
      self.assertEqual(code, 200)
      self.assertEqual(r["state"]["speed"], exp, req)
    self.assertEqual(self.srv.post("/api/speed", {"speed": "fast"})[0], 400)
    self.assertEqual(self.srv.post("/api/speed", {})[0], 400)


class TestEstop(ServerTestBase):
  def test_estop_latch_reject_release(self):
    self.srv.post("/api/move", {"name": "yaw", "target": 2600, "speed": 650})
    self.wait_for(lambda s: motor(s, "yaw")["torque"] == 1)

    code, r = self.srv.post("/api/estop", {})
    self.assertEqual(code, 200)
    self.assertTrue(r["state"]["estop"])
    self.assertTrue(all(m["torque"] == 0 for m in r["state"]["motors"]))

    for path, body in (("/api/move", {"name": "yaw", "target": 2048}),
                       ("/api/move", {"targets": {"yaw": 2048}}),
                       ("/api/center", {}),
                       ("/api/torque", {"enable": True}),
                       ("/api/torque", {"name": "pitch", "enable": True})):
      code, r = self.srv.post(path, body)
      self.assertEqual(code, 409, path)
      self.assertEqual(r, {"ok": False, "error": "E-STOP is latched; release E-STOP first.", "state": r["state"]})
      self.assertTrue(r["state"]["estop"])

    # torque OFF is still allowed while latched; {"release": false} keeps it latched
    self.assertEqual(self.srv.post("/api/torque", {"enable": False})[0], 200)
    code, r = self.srv.post("/api/estop", {"release": False})
    self.assertEqual(code, 200)
    self.assertTrue(r["state"]["estop"])

    # torque must stay off while latched (no stale queued move gets through)
    time.sleep(0.4)
    _, st = self.srv.get("/api/state")
    self.assertTrue(all(m["torque"] == 0 for m in st["motors"]))
    pos_frozen = motor(st, "yaw")["pos"]

    code, r = self.srv.post("/api/estop", {"release": True})
    self.assertEqual(code, 200)
    self.assertFalse(r["state"]["estop"])
    time.sleep(0.3)
    _, st = self.srv.get("/api/state")
    self.assertTrue(all(m["torque"] == 0 for m in st["motors"]), "release must keep torque OFF")
    self.assertEqual(motor(st, "yaw")["pos"], pos_frozen)

    self.assertEqual(self.srv.post("/api/move", {"name": "yaw", "target": 2048})[0], 200)

  def test_estop_clears_queued_moves(self):
    # Queue a move and latch immediately; the move must never be applied afterwards.
    self.srv.post("/api/move", {"name": "pitch", "target": 2700, "speed": 30})
    self.srv.post("/api/estop", {})
    time.sleep(0.3)
    _, st = self.srv.get("/api/state")
    self.assertEqual(motor(st, "pitch")["torque"], 0)


class TestCenterTorque(ServerTestBase):
  def test_center(self):
    self.srv.post("/api/limits", {"name": "yaw", "soft_min": 2500, "soft_max": 3000})
    code, r = self.srv.post("/api/center", {"speed": 650})
    self.assertEqual(code, 200)
    self.assertTrue(r["ok"])
    self.assertEqual(r["clamped_targets"], {"yaw": 2500, "pitch": 2048})
    self.wait_for(lambda s: motor(s, "yaw")["pos"] == 2500 and motor(s, "pitch")["torque"] == 1)

  def test_torque_enable_disable(self):
    code, r = self.srv.post("/api/torque", {"name": "yaw", "enable": True})
    self.assertEqual(code, 200)
    self.assertEqual(motor(r["state"], "yaw")["torque"], 1)
    self.assertEqual(motor(r["state"], "pitch")["torque"], 0)
    self.assertEqual(motor(r["state"], "yaw")["target"], motor(r["state"], "yaw")["pos"])

    code, r = self.srv.post("/api/torque", {"enable": True})
    self.assertTrue(all(m["torque"] == 1 for m in r["state"]["motors"]))
    code, r = self.srv.post("/api/torque", {"id": 2, "enable": False})
    self.assertEqual(motor(r["state"], "pitch")["torque"], 0)
    code, r = self.srv.post("/api/torque", {"enable": False})
    self.assertTrue(all(m["torque"] == 0 for m in r["state"]["motors"]))
    self.assertEqual(self.srv.post("/api/torque", {})[0], 400)
    self.assertEqual(self.srv.post("/api/torque", {"name": "roll", "enable": True})[0], 400)


class TestStaticAndShutdown(ServerTestBase):
  def _raw_get(self, path):
    host, port = self.srv.base.split("//")[1].split(":")
    c = http.client.HTTPConnection(host, int(port), timeout=5)
    c.request("GET", path)  # http.client sends the path verbatim (no normalization)
    r = c.getresponse()
    body = r.read()
    c.close()
    return r.status, body

  def test_path_traversal_blocked(self):
    for p in ("/static/../server.py", "/static/%2e%2e/server.py", "/static/..%2fserver.py",
              "/static/../../etc/passwd", "/static//etc/passwd", "/static/%2fetc%2fpasswd"):
      code, body = self._raw_get(p)
      self.assertIn(code, (403, 404), p)
      self.assertNotIn(b"ThreadingHTTPServer", body)
      self.assertNotIn(b"root:", body)

  def test_index_served_if_present(self):
    code, _ = self._raw_get("/")
    if (HERE / "static" / "index.html").is_file():
      self.assertEqual(code, 200)
    else:
      self.assertEqual(code, 404)

  def test_sigterm_clean_shutdown(self):
    self.srv.post("/api/torque", {"enable": True})
    rc = self.srv.stop(signal.SIGTERM)
    self.assertEqual(rc, 0)
    out = self.srv.output()
    self.assertIn("[shutdown] torque OFF sent to all motors (confirmed=True)", out)
    self.assertIn("[shutdown] done", out)

  def test_sigint_clean_shutdown(self):
    rc = self.srv.stop(signal.SIGINT)
    self.assertEqual(rc, 0)
    self.assertIn("torque OFF sent", self.srv.output())


class TestCli(unittest.TestCase):
  def test_defaults_and_motor_parsing(self):
    sys.path.insert(0, str(HERE))
    try:
      import server
    finally:
      sys.path.pop(0)
    a = server.build_arg_parser().parse_args([])
    self.assertEqual((a.host, a.http_port, a.port, a.uart, a.tx, a.rx, a.baud, a.motors, a.mock),
                     ("127.0.0.1", 8765, "/dev/ttyACM0", 1, 20, 21, 1000000, "yaw:1,pitch:2", False))
    self.assertEqual(server.parse_motors("yaw:1,pitch:2"), [("yaw", 1), ("pitch", 2)])
    with self.assertRaises(ValueError):
      server.parse_motors("a:1,b:1")
    # The pasted script: config overrides placed before main(), no comments/blank lines.
    b = server.SerialBridge("/dev/null", 1, 20, 21, 1000000, [("yaw", 1), ("pitch", 2)])
    script = b.build_script()
    self.assertTrue(script.rstrip().endswith("main()"))
    self.assertEqual(script.count("\nmain()"), 1)
    self.assertIn("MOTORS = [('yaw', 1), ('pitch', 2)]", script)
    self.assertFalse(any(l.strip().startswith("#") or not l.strip() for l in script.splitlines()))
    compile(script, "pasted", "exec")
    self.assertFalse(any(ord(ch) < 32 and ch not in "\n" for ch in script), "no control chars in paste")


# ---------------------------------------------------------------------------
# MicroPython bridge on a simulated STS3215 bus (CPython + fake machine.UART)
# ---------------------------------------------------------------------------

FAKE_RUNNER = r'''
import json, sys, time, types
bridge_path = sys.argv[1]

def cks(body): return (~sum(body)) & 0xFF

class Servo:
    def __init__(self, mid, lo, hi, hoff_raw, pos):
        self.m = bytearray(256)
        self.m[9:11] = bytes([lo & 255, lo >> 8]); self.m[11:13] = bytes([hi & 255, hi >> 8])
        self.m[31:33] = bytes([hoff_raw & 255, hoff_raw >> 8])
        self.m[56:58] = bytes([pos & 255, pos >> 8])
        self.m[58:60] = bytes([0x10, 0x80])   # speed: -16 (bit15 sign)
        self.m[60:62] = bytes([0x05, 0x04])   # load: -5 (bit10 sign)
        self.m[62] = 74; self.m[63] = 31; self.m[66] = 0
        self.m[42:44] = bytes([0x00, 0x08])   # stale goal 2048

SERVOS = {1: Servo(1, 1306, 3408, 722, 2100), 2: Servo(2, 638, 2712, (1 << 11) | 415, 1500)}
LOG = []

class FakeUART:
    def __init__(self, *a, **k): self.rx = bytearray()
    def any(self): return len(self.rx)
    def read(self, n=None):
        if not self.rx: return None
        d = bytes(self.rx); self.rx = bytearray(); return d
    def write(self, data):
        data = bytes(data)
        self.rx += data                       # half-duplex echo of our own TX
        assert data[:2] == b"\xff\xff" and cks(data[2:-1]) == data[-1], data
        mid, ln, inst = data[2], data[3], data[4]
        params = data[5:-1]
        LOG.append([mid, inst, list(params)])
        if mid == 0xFE:
            if inst == 3:
                for s in SERVOS.values(): s.m[params[0]:params[0] + len(params) - 1] = params[1:]
            return len(data)
        s = SERVOS.get(mid)
        if s is None: return len(data)       # offline: silence
        out = b""
        if inst == 2:
            out = bytes(s.m[params[0]:params[0] + params[1]])
        elif inst == 3:
            s.m[params[0]:params[0] + len(params) - 1] = params[1:]
        body = bytes([mid, len(out) + 2, 0]) + out
        self.rx += b"\xff\xff" + body + bytes([cks(body)])
        return len(data)

machine = types.ModuleType("machine")
machine.UART = FakeUART
machine.Pin = lambda n: n
sys.modules["machine"] = machine
time.sleep_ms = lambda ms: time.sleep(ms / 1000.0)
time.ticks_ms = lambda: int(time.monotonic() * 1000)
time.ticks_diff = lambda a, b: a - b

code = open(bridge_path).read()
exec(compile(code, bridge_path, "exec"), {"__name__": "__main__"})
sys.stdout.write("@MEM:" + json.dumps({k: list(v.m[:70]) for k, v in SERVOS.items()}) + "\n")
sys.stdout.write("@LOG:" + json.dumps(LOG) + "\n")
'''


class TestPicoBridge(unittest.TestCase):
  def test_py_compile(self):
    with tempfile.TemporaryDirectory() as d:
      py_compile.compile(str(BRIDGE), cfile=os.path.join(d, "b.pyc"), doraise=True)

  def test_bridge_protocol_on_fake_bus(self):
    cmds = [
        {"cmd": "ping", "seq": 1},
        {"cmd": "status", "ids": [1, 2, 3], "seq": 2},
        {"cmd": "move", "id": 1, "goal": 9999, "speed": 5000, "acc": 0, "seq": 3},
        {"cmd": "move", "id": 2, "goal": 100, "speed": 300, "acc": 25, "seq": 4},
        {"cmd": "torque", "ids": [1], "enable": 0, "seq": 5},
        {"cmd": "torque", "ids": [2], "enable": 1, "seq": 6},
        {"cmd": "stop", "ids": [1], "seq": 7},
        {"cmd": "bogus", "seq": 8},
    ]
    stdin = "\r\n".join(json.dumps(c) for c in cmds) + "\r\n\r\nnot json\r\n"
    with tempfile.TemporaryDirectory() as d:
      runner = pathlib.Path(d) / "runner.py"
      runner.write_text(FAKE_RUNNER)
      p = subprocess.run([sys.executable, "-I", str(runner), str(BRIDGE)], input=stdin,
                         capture_output=True, text=True, timeout=30)
    self.assertEqual(p.returncode, 0, p.stderr)
    replies = [json.loads(l[6:]) for l in p.stdout.splitlines() if l.startswith("@JSON:")]
    mem = {int(k): v for k, v in json.loads(next(l[5:] for l in p.stdout.splitlines() if l.startswith("@MEM:"))).items()}
    log = json.loads(next(l[5:] for l in p.stdout.splitlines() if l.startswith("@LOG:")))
    self.assertEqual(replies[0], {"ready": True, "ids": [1, 2]})
    by_seq = {r.get("seq"): r for r in replies}

    self.assertEqual(by_seq[1], {"ok": True, "seq": 1})

    st = {s["id"]: s for s in by_seq[2]["servos"]}
    self.assertEqual(st[1]["pos"], 2100)
    self.assertEqual((st[1]["min"], st[1]["max"], st[1]["homing_offset"]), (1306, 3408, 722))
    self.assertEqual(st[2]["homing_offset"], -415)
    self.assertEqual((st[1]["speed"], st[1]["load"], st[1]["volt"], st[1]["temp"]), (-16, -5, 7.4, 31))
    self.assertEqual(st[1]["torque"], 0)
    self.assertFalse(st[3]["online"])

    self.assertEqual(by_seq[3], {"ok": True, "id": 1, "goal": 3408, "speed": 650, "acc": 1, "seq": 3})
    self.assertEqual(by_seq[4]["goal"], 638)
    # contiguous 41..47 write for ID 1: acc, goal lo/hi, time 0 0, speed lo/hi
    self.assertIn([1, 3, [41, 1, 3408 & 255, 3408 >> 8, 0, 0, 650 & 255, 650 >> 8]], log)

    # torque enable on ID2 synced Goal_Pos to Present_Pos (1500) before enabling
    self.assertTrue(by_seq[6]["ok"])
    self.assertEqual(by_seq[6]["results"][0]["pos"], 1500)
    i_goal = log.index([2, 3, [42, 1500 & 255, 1500 >> 8]])
    i_trq = max(i for i, e in enumerate(log) if e == [2, 3, [40, 1]])
    self.assertLess(i_goal, i_trq)

    # stop covers configured IDs even if only [1] requested, plus broadcast backstop
    self.assertEqual({r["id"] for r in by_seq[7]["results"]}, {1, 2})
    self.assertIn([0xFE, 3, [40, 0]], log)

    self.assertFalse(by_seq[8]["ok"])
    self.assertFalse(replies[-2]["ok"])        # "not json" line -> error reply (no seq)
    self.assertEqual(replies[-1], {"bye": True})
    # final fail-safe: torque off on every servo
    self.assertEqual(mem[1][40], 0)
    self.assertEqual(mem[2][40], 0)


if __name__ == "__main__":
  unittest.main(verbosity=2)
