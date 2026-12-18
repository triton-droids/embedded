# MicroPython JSON-line bridge for STS3215 servos (runs in RP2040 RAM via paste mode).
# Never writes flash; never writes EEPROM registers (< 40).
#
# Host -> Pico : one JSON object per line on sys.stdin, e.g. {"cmd":"ping","seq":1}
# Pico -> Host : one line "@JSON:{...}" per command (echoes "seq" if given).
#
# Wiring (RP2040 hardware UART1): TX=GP20 -> adapter RX, RX=GP21 <- adapter TX, common GND.
# NOTE: keep this file free of triple-quoted strings and control characters
# (the host strips comment/blank lines before pasting).

import sys
import time
import json
from machine import Pin, UART

# --- Default config (overridden by server.py before main() is called) ---
UART_ID = 1
TX_PIN = 20
RX_PIN = 21
BAUDRATE = 1000000
MOTORS = [("yaw", 1), ("pitch", 2)]

_INST_PING = 0x01
_INST_READ = 0x02
_INST_WRITE = 0x03
_BROADCAST_ID = 0xFE

_ADDR_MIN_POS = 9
_ADDR_HOMING_OFFSET = 31
_ADDR_TORQUE_ENABLE = 40
_ADDR_ACC = 41
_ADDR_GOAL_POS = 42
_ADDR_PRESENT_POS = 56

_SIGN_BIT_HOMING = 11
_SIGN_BIT_SPEED = 15
_SIGN_BIT_LOAD = 10

_SPEED_MIN = 1
_SPEED_MAX = 650
_ACC_MIN = 1
_ACC_MAX = 100

# id -> (min_pos, max_pos, homing_offset)
_limits = {}


def _decode_sign_magnitude(raw, sign_bit):
    mag = int(raw) & ((1 << sign_bit) - 1)
    return -mag if (int(raw) & (1 << sign_bit)) else mag


def _clamp(v, lo, hi):
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


def _checksum(body):
    return (~sum(body)) & 0xFF


def _build_packet(mid, inst, params=b""):
    length = len(params) + 2
    body = bytes([mid, length, inst]) + params
    return b"\xFF\xFF" + body + bytes([_checksum(body)])


class STSBusMPY:
    def __init__(self, uart_id, tx_pin, rx_pin, baudrate):
        self.uart = UART(
            uart_id,
            baudrate=baudrate,
            bits=8,
            parity=None,
            stop=1,
            tx=Pin(tx_pin),
            rx=Pin(rx_pin),
            timeout=30,
            timeout_char=5,
        )
        time.sleep_ms(30)
        self._flush_rx()

    def _flush_rx(self):
        while self.uart.any():
            self.uart.read()

    @staticmethod
    def _extract_response(buf, mid, expected_params, tx):
        # Strip half-duplex echo of our own TX packet, then search a valid status packet.
        start = 0
        if len(buf) >= len(tx) and bytes(buf[: len(tx)]) == tx:
            start = len(tx)
        i = start
        n = len(buf)
        while i + 6 <= n:
            if buf[i] != 0xFF or buf[i + 1] != 0xFF:
                i += 1
                continue
            rx_id = buf[i + 2]
            rx_len = buf[i + 3]
            total = 4 + rx_len
            if rx_len < 2 or i + total > n:
                break
            body = bytes(buf[i + 2 : i + total - 1])
            cs = buf[i + total - 1]
            if _checksum(body) == cs and rx_id == mid and rx_len == expected_params + 2:
                return body[3:]
            i += 1
        return None

    def _txrx(self, mid, inst, params, expected_params, timeout_ms=40):
        tx = _build_packet(mid, inst, params)
        self._flush_rx()
        self.uart.write(tx)
        buf = bytearray()
        t0 = time.ticks_ms()
        while time.ticks_diff(time.ticks_ms(), t0) < timeout_ms:
            if self.uart.any():
                chunk = self.uart.read()
                if chunk:
                    buf.extend(chunk)
                    parsed = self._extract_response(buf, mid, expected_params, tx)
                    if parsed is not None:
                        return parsed
            time.sleep_ms(1)
        raise OSError("Motor ID {} timeout (inst=0x{:02X})".format(mid, inst))

    def send_noreply(self, mid, inst, params):
        self._flush_rx()
        self.uart.write(_build_packet(mid, inst, params))
        time.sleep_ms(2)
        self._flush_rx()

    def ping(self, mid):
        try:
            self._txrx(mid, _INST_PING, b"", 0, timeout_ms=20)
            return True
        except OSError:
            return False

    def read(self, mid, addr, n, retries=3):
        for _ in range(retries):
            try:
                return self._txrx(mid, _INST_READ, bytes([addr, n]), n)
            except OSError:
                time.sleep_ms(3)
        raise OSError("Motor ID {} read failed (addr={}, n={})".format(mid, addr, n))

    def write(self, mid, addr, data, retries=3):
        for _ in range(retries):
            try:
                self._txrx(mid, _INST_WRITE, bytes([addr]) + bytes(data), 0)
                return
            except OSError:
                time.sleep_ms(5)
        raise OSError("Motor ID {} write failed (addr={})".format(mid, addr))


def _u16(d, i):
    return d[i] | (d[i + 1] << 8)


def _refresh_limits(bus, mid):
    d = bus.read(mid, _ADDR_MIN_POS, 4, retries=2)
    h = bus.read(mid, _ADDR_HOMING_OFFSET, 2, retries=2)
    _limits[mid] = (_u16(d, 0), _u16(d, 2), _decode_sign_magnitude(_u16(h, 0), _SIGN_BIT_HOMING))
    return _limits[mid]


def _status_one(bus, mid, full):
    try:
        # One block read of 56..66: pos(2) speed(2) load(2) volt temp async status moving
        blk = bus.read(mid, _ADDR_PRESENT_POS, 11, retries=2)
        trq = bus.read(mid, _ADDR_TORQUE_ENABLE, 1, retries=2)[0]
        if full or mid not in _limits:
            _refresh_limits(bus, mid)
    except OSError as e:
        return {"id": mid, "online": False, "error": str(e)}
    lim = _limits[mid]
    return {
        "id": mid,
        "online": True,
        "pos": _u16(blk, 0),
        "speed": _decode_sign_magnitude(_u16(blk, 2), _SIGN_BIT_SPEED),
        "load": _decode_sign_magnitude(_u16(blk, 4), _SIGN_BIT_LOAD),
        "volt": blk[6] / 10.0,
        "temp": blk[7],
        "moving": blk[10],
        "torque": trq,
        "min": lim[0],
        "max": lim[1],
        "homing_offset": lim[2],
    }


def _ids_of(req):
    ids = req.get("ids")
    if ids is None:
        return [m[1] for m in MOTORS]
    return [int(i) for i in ids]


def _cmd_move(bus, req):
    mid = int(req["id"])
    goal = int(req["goal"])
    speed = _clamp(int(req.get("speed", 300)), _SPEED_MIN, _SPEED_MAX)
    acc = _clamp(int(req.get("acc", 25)), _ACC_MIN, _ACC_MAX)
    lim = _limits.get(mid)
    if lim is None:
        lim = _refresh_limits(bus, mid)
    lo = lim[0]
    hi = lim[1]
    if lo >= hi:
        return {"ok": False, "id": mid, "error": "invalid EEPROM limits [{}, {}]".format(lo, hi)}
    goal = _clamp(goal, lo, hi)
    # 41 Acc, 42-43 Goal_Pos, 44-45 Goal_Time=0, 46-47 Goal_Speed (one contiguous write)
    bus.write(mid, _ADDR_ACC, bytes([acc, goal & 0xFF, (goal >> 8) & 0xFF, 0, 0, speed & 0xFF, (speed >> 8) & 0xFF]))
    bus.write(mid, _ADDR_TORQUE_ENABLE, b"\x01")
    return {"ok": True, "id": mid, "goal": goal, "speed": speed, "acc": acc}


def _cmd_torque(bus, req):
    en = 1 if req.get("enable") else 0
    results = []
    ok = True
    for mid in _ids_of(req):
        try:
            r = {"id": mid, "ok": True, "torque": en}
            if en:
                # Sync Goal_Pos to Present_Pos first so enabling torque never jumps to a stale goal.
                pos = _u16(bus.read(mid, _ADDR_PRESENT_POS, 2), 0)
                bus.write(mid, _ADDR_GOAL_POS, bytes([pos & 0xFF, (pos >> 8) & 0xFF]))
                r["pos"] = pos
            bus.write(mid, _ADDR_TORQUE_ENABLE, bytes([en]))
        except OSError as e:
            ok = False
            r = {"id": mid, "ok": False, "error": str(e)}
        results.append(r)
    return {"ok": ok, "results": results}


def _all_off(bus, ids):
    results = []
    ok = True
    for mid in ids:
        try:
            bus.write(mid, _ADDR_TORQUE_ENABLE, b"\x00", retries=3)
            results.append({"id": mid, "ok": True})
        except OSError as e:
            ok = False
            results.append({"id": mid, "ok": False, "error": str(e)})
    # Backstop: broadcast Torque_Enable=0 (servos do not reply to broadcast).
    try:
        bus.send_noreply(_BROADCAST_ID, _INST_WRITE, bytes([_ADDR_TORQUE_ENABLE, 0]))
    except Exception:
        pass
    return {"ok": ok, "results": results}


def _handle(bus, req):
    cmd = req.get("cmd")
    if cmd == "ping":
        return {"ok": True}
    if cmd == "status":
        full = bool(req.get("full", False))
        return {"ok": True, "servos": [_status_one(bus, mid, full) for mid in _ids_of(req)]}
    if cmd == "move":
        return _cmd_move(bus, req)
    if cmd == "torque":
        return _cmd_torque(bus, req)
    if cmd == "stop":
        ids = _ids_of(req)
        for m in MOTORS:
            if m[1] not in ids:
                ids.append(m[1])
        return _all_off(bus, ids)
    return {"ok": False, "error": "unknown cmd: {}".format(cmd)}


def _reply(obj):
    sys.stdout.write("@JSON:" + json.dumps(obj) + "\n")


def main():
    bus = STSBusMPY(UART_ID, TX_PIN, RX_PIN, BAUDRATE)
    ids = [m[1] for m in MOTORS]
    for mid in ids:
        try:
            _refresh_limits(bus, mid)
        except OSError:
            pass
    _reply({"ready": True, "ids": ids})
    try:
        while True:
            line = sys.stdin.readline()
            if not line:
                break
            line = line.strip()
            if not line:
                continue
            seq = None
            try:
                req = json.loads(line)
                if not isinstance(req, dict):
                    raise ValueError("command must be a JSON object")
                seq = req.get("seq")
                resp = _handle(bus, req)
            except Exception as e:
                resp = {"ok": False, "error": "{}: {}".format(type(e).__name__, e)}
            if seq is not None:
                resp["seq"] = seq
            _reply(resp)
    finally:
        # Fail-safe: relax every servo on any exit (Ctrl-C / exception / EOF).
        _all_off(bus, ids)
        _reply({"bye": True})


main()
