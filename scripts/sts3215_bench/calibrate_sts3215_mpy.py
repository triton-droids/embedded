"""MicroPython SO-101-style STS3215 zero & limit calibration (runs on RP2040/MCU).

Default hardware UART1 on RP2040: TX=GP20, RX=GP21, 1,000,000 bps.
(Note: RP2040 hardware UART1 requires TX=GP20, RX=GP21; GP21 cannot be TX.)
Connect:
  MCU TX (GP20) -> Servo Adapter RX
  MCU RX (GP21) -> Servo Adapter TX
  MCU GND       -> Servo Adapter GND
"""

import sys
import time
from machine import Pin, UART

try:
    import select
except ImportError:
    import uselect as select

# --- Default config (can be overridden by run_mpy_on_board.py) ---
UART_ID = 1
TX_PIN = 20
RX_PIN = 21
BAUDRATE = 1000000
MOTORS = [("yaw", 1), ("pitch", 2)]
MARGIN = 0
MODE = "calibrate"  # "scan", "check", or "calibrate"
SCAN_MAX_ID = 20

# Feetech STS3215 Protocol 0 instructions & registers
_INST_PING = 0x01
_INST_READ = 0x02
_INST_WRITE = 0x03

_ADDR_MIN_POS = 9
_ADDR_MAX_POS = 11
_ADDR_HOMING_OFFSET = 31
_ADDR_OP_MODE = 33
_ADDR_TORQUE_ENABLE = 40
_ADDR_LOCK = 55
_ADDR_PRESENT_POS = 56
_ADDR_PRESENT_VOLT = 62

_SIGN_BIT_HOMING = 11
_TICKS_PER_REV = 4096
_CENTER_TICK = 2048


def _encode_sign_magnitude(value, sign_bit):
    max_mag = (1 << sign_bit) - 1
    mag = abs(int(value))
    if mag > max_mag:
        mag = max_mag
    return ((1 << sign_bit) | mag) if value < 0 else mag


def _decode_sign_magnitude(raw, sign_bit):
    mag = int(raw) & ((1 << sign_bit) - 1)
    return -mag if (int(raw) & (1 << sign_bit)) else mag


def _ticks_to_deg(ticks):
    return (ticks - _CENTER_TICK) * 360.0 / _TICKS_PER_REV


def _checksum(body):
    return (~sum(body)) & 0xFF


def _build_packet(mid, inst, params=b""):
    length = len(params) + 2
    body = bytes([mid, length, inst]) + params
    return b"\xFF\xFF" + body + bytes([_checksum(body)])


class STSBusMPY:
    def __init__(self, uart_id, tx_pin, rx_pin, baudrate):
        try:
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
        except ValueError as e:
            raise ValueError(
                "UART({}, tx=GP{}, rx=GP{}) 初始化失败: {}。"
                "如果是 RP2040，硬件 UART1 必须是 TX=GP20, RX=GP21（不能反接成 TX=21, RX=20）！".format(
                    uart_id, tx_pin, rx_pin, e
                )
            )
        time.sleep_ms(30)
        self._flush_rx()

    def _flush_rx(self):
        while self.uart.any():
            self.uart.read()

    @staticmethod
    def _extract_response(buf, mid, expected_params, tx):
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

    def ping(self, mid):
        try:
            self._txrx(mid, _INST_PING, b"", 0, timeout_ms=20)
            return True
        except OSError:
            return False

    def read1(self, mid, addr, retries=5):
        for _ in range(retries):
            try:
                return self._txrx(mid, _INST_READ, bytes([addr, 1]), 1)[0]
            except OSError:
                time.sleep_ms(5)
        raise OSError("Motor ID {} read1 failed (addr={})".format(mid, addr))

    def read2(self, mid, addr, retries=5):
        for _ in range(retries):
            try:
                d = self._txrx(mid, _INST_READ, bytes([addr, 2]), 2)
                return d[0] | (d[1] << 8)
            except OSError:
                time.sleep_ms(5)
        raise OSError("Motor ID {} read2 failed (addr={})".format(mid, addr))

    def write1(self, mid, addr, val, retries=3):
        val = int(val) & 0xFF
        for _ in range(retries):
            try:
                self._txrx(mid, _INST_WRITE, bytes([addr, val]), 0)
                if addr < 40:
                    time.sleep_ms(15)
                return
            except OSError:
                time.sleep_ms(15)
        raise OSError("Motor ID {} write1 failed (addr={})".format(mid, addr))

    def write2(self, mid, addr, val, retries=3):
        val = int(val) & 0xFFFF
        lo = val & 0xFF
        hi = (val >> 8) & 0xFF
        for _ in range(retries):
            try:
                self._txrx(mid, _INST_WRITE, bytes([addr, lo, hi]), 0)
                if addr < 40:
                    time.sleep_ms(15)
                return
            except OSError:
                time.sleep_ms(15)
        raise OSError("Motor ID {} write2 failed (addr={})".format(mid, addr))


def run_scan(bus, max_id=20):
    print("Scanning UART{} (TX=GP{}, RX=GP{}) @ {} bps for IDs 1..{} ...".format(
        UART_ID, TX_PIN, RX_PIN, BAUDRATE, max_id
    ))
    found = []
    for mid in range(1, max_id + 1):
        if bus.ping(mid):
            pos = bus.read2(mid, _ADDR_PRESENT_POS)
            volt = bus.read1(mid, _ADDR_PRESENT_VOLT) / 10.0
            found.append((mid, pos, volt))
    if not found:
        print("No STS3215 responded! 检查: 1)舵机独立电源 2)共地 3)TX/RX交叉 4)转接板是否在UART模式")
        return
    print("Found {} servo(s):".format(len(found)))
    for mid, pos, volt in found:
        print("  ID {:3d} | pos={:4d} ({:+6.1f} deg) | {:.1f} V".format(
            mid, pos, _ticks_to_deg(pos), volt
        ))


def run_check(bus, motors):
    print("UART{} (TX=GP{}, RX=GP{}) @ {} bps (read-only check)".format(
        UART_ID, TX_PIN, RX_PIN, BAUDRATE
    ))
    print("{:<8} {:>3} {:>6} {:>3} {:>5} {:>7} {:>7} {:>5} {:>5} {:>7}".format(
        "Name", "ID", "Volt", "Trq", "Pos", "Deg", "Offset", "Min", "Max", "Span"
    ))
    print("-" * 68)
    for name, mid in motors:
        pos = bus.read2(mid, _ADDR_PRESENT_POS)
        volt = bus.read1(mid, _ADDR_PRESENT_VOLT) / 10.0
        trq = bus.read1(mid, _ADDR_TORQUE_ENABLE)
        r_min = bus.read2(mid, _ADDR_MIN_POS)
        r_max = bus.read2(mid, _ADDR_MAX_POS)
        hoff = _decode_sign_magnitude(bus.read2(mid, _ADDR_HOMING_OFFSET), _SIGN_BIT_HOMING)
        span = (r_max - r_min) * 360.0 / _TICKS_PER_REV
        print("{:<8} {:>3d} {:>5.1f}V {:>3d} {:>5d} {:>+6.1f}° {:>+7d} {:>5d} {:>5d} {:>6.1f}°".format(
            name, mid, volt, trq, pos, _ticks_to_deg(pos), hoff, r_min, r_max, span
        ))


def run_calibrate(bus, motors, margin=0):
    print("UART{} (TX=GP{}, RX=GP{}) @ {} bps".format(UART_ID, TX_PIN, RX_PIN, BAUDRATE))
    try:
        for name, mid in motors:
            volt = bus.read1(mid, _ADDR_PRESENT_VOLT) / 10.0
            print("  [{}] ID={} OK ({:.1f} V)".format(name, mid, volt))
            bus.write1(mid, _ADDR_TORQUE_ENABLE, 0)
            bus.write1(mid, _ADDR_LOCK, 0)
            bus.write1(mid, _ADDR_OP_MODE, 0)
            bus.write2(mid, _ADDR_HOMING_OFFSET, 0)
            bus.write2(mid, _ADDR_MIN_POS, 0)
            bus.write2(mid, _ADDR_MAX_POS, 4095)

        input(
            "\n[Step 1/2] 扭矩已关闭 (Torque OFF)。\n"
            "请手动把所有舵机摆到机械 0 位（中位），然后按 ENTER 写入零位..."
        )

        homings = {}
        for name, mid in motors:
            raw_pos = bus.read2(mid, _ADDR_PRESENT_POS)
            offset = raw_pos - 2047
            homings[name] = offset
            bus.write2(
                mid,
                _ADDR_HOMING_OFFSET,
                _encode_sign_magnitude(offset, _SIGN_BIT_HOMING),
            )
        time.sleep_ms(50)

        print("零位已写入，当前读数验证：")
        mins = {}
        maxes = {}
        for name, mid in motors:
            pos = bus.read2(mid, _ADDR_PRESENT_POS)
            mins[name] = pos
            maxes[name] = pos
            print("  [{}] ID={} | homing_offset={:+d} | now={} ({:+.1f} deg)".format(
                name, mid, homings[name], pos, _ticks_to_deg(pos)
            ))

        print(
            "\n[Step 2/2] 请慢慢手动拨动每个关节走完整个机械行程 (min -> max)。\n"
            "完成后按 ENTER 保存限位..."
        )
        poll = select.poll()
        poll.register(sys.stdin, select.POLLIN)

        while True:
            if poll.poll(0):
                sys.stdin.readline()
                break
            parts = []
            for name, mid in motors:
                try:
                    pos = bus.read2(mid, _ADDR_PRESENT_POS, retries=2)
                    if pos < mins[name]:
                        mins[name] = pos
                    if pos > maxes[name]:
                        maxes[name] = pos
                    parts.append("{}:[{},{},{}] ({:+.0f}..{:+.0f}deg)".format(
                        name,
                        mins[name],
                        pos,
                        maxes[name],
                        _ticks_to_deg(mins[name]),
                        _ticks_to_deg(maxes[name]),
                    ))
                except OSError:
                    parts.append("{}:ERR".format(name))
            sys.stdout.write("\r" + " | ".join(parts) + "   ")
            time.sleep_ms(30)
        print("")

        print("\n写入 EEPROM 限位并上锁：")
        for name, mid in motors:
            r_min = mins[name] + margin
            r_max = maxes[name] - margin
            if r_min >= r_max:
                print("  WARNING [{}]: 行程太小 ([{}, {}])，忽略 margin={}".format(
                    name, mins[name], maxes[name], margin
                ))
                r_min, r_max = mins[name], maxes[name]
            bus.write2(mid, _ADDR_MIN_POS, r_min)
            bus.write2(mid, _ADDR_MAX_POS, r_max)
            bus.write1(mid, _ADDR_LOCK, 1)

            rb_min = bus.read2(mid, _ADDR_MIN_POS)
            rb_max = bus.read2(mid, _ADDR_MAX_POS)
            rb_off = _decode_sign_magnitude(
                bus.read2(mid, _ADDR_HOMING_OFFSET), _SIGN_BIT_HOMING
            )
            rb_pos = bus.read2(mid, _ADDR_PRESENT_POS)
            span = (rb_max - rb_min) * 360.0 / _TICKS_PER_REV
            print(
                "  [{}] ID={} | offset={:+d} | limits=[{}, {}] ({:+.1f}..{:+.1f} deg, span={:.1f} deg) | now={}".format(
                    name,
                    mid,
                    rb_off,
                    rb_min,
                    rb_max,
                    _ticks_to_deg(rb_min),
                    _ticks_to_deg(rb_max),
                    span,
                    rb_pos,
                )
            )
        print("\n标定完成！已写入舵机 EEPROM。建议断电重启后用 --check 复检。")
    finally:
        for _, mid in motors:
            try:
                bus.write1(mid, _ADDR_LOCK, 1)
            except Exception:
                pass


def main():
    bus = STSBusMPY(UART_ID, TX_PIN, RX_PIN, BAUDRATE)
    if MODE == "scan":
        run_scan(bus, SCAN_MAX_ID)
    elif MODE == "check":
        run_check(bus, MOTORS)
    else:
        run_calibrate(bus, MOTORS, MARGIN)


main()
