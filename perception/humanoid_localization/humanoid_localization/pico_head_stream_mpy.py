# MicroPython unified head sensor streamer + brownout-aware STS3215 bridge (RP2040 RAM).
# Streams LSM6DSO IMU (I2C0 GP4/GP5 @ 0x6B) at ~100 Hz and STS3215 encoders
# (UART1 GP20/GP21 @ 1 Mbps) at ~50 Hz over USB-CDC, while accepting newline-terminated
# host commands on stdin (starts strictly Torque OFF):
#   M,<id>,<goal>,<speed>,<acc>   -> move clamped inside EEPROM [min, max] & speed <= 650
#   T,<id>,<0|1>                  -> torque enable/disable (id=0 means all; syncs Goal=Pos on enable)
#   X                             -> immediate E-STOP (all Torque OFF + broadcast 0xFE)
#   L                             -> refresh & report EEPROM limits + volt/temp/load/torque

import sys
import time
import struct
from machine import I2C, Pin, UART

try:
    import select
except ImportError:
    import uselect as select

UART_ID = 1
TX_PIN = 20
RX_PIN = 21
BAUDRATE = 1000000
YAW_ID = 1
PITCH_ID = 2
I2C_ID = 0
SDA_PIN = 4
SCL_PIN = 5
I2C_FREQ = 400000
IMU_ADDR = 0x6B
ENABLE_IMU = True
IMU_RATE_HZ = 100
SERVO_DIV = 2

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
_SIGN_BIT_LOAD = 10
_SPEED_MAX = 650
_ACC_MAX = 150

_REG_WHO_AM_I = 0x0F
_WHO_AM_I_LSM6DSO = 0x6C
_REG_CTRL1_XL = 0x10
_REG_CTRL2_G = 0x11
_REG_CTRL3_C = 0x12
_REG_OUTX_L_G = 0x22


def _checksum(body):
    return (~sum(body)) & 0xFF


def _build_pkt(mid, inst, params):
    body = bytes([mid, len(params) + 2, inst]) + params
    return b"\xFF\xFF" + body + bytes([_checksum(body)])


def _decode_sm(raw, sign_bit):
    mag = int(raw) & ((1 << sign_bit) - 1)
    return -mag if (int(raw) & (1 << sign_bit)) else mag


def _u16(b, i=0):
    return b[i] | (b[i + 1] << 8)


def _clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


class _FastSTSBus:
    def __init__(self, uart_id, tx_pin, rx_pin, baudrate):
        self.uart = UART(
            uart_id,
            baudrate=baudrate,
            bits=8,
            parity=None,
            stop=1,
            tx=Pin(tx_pin),
            rx=Pin(rx_pin),
            timeout=0,
            timeout_char=0,
            rxbuf=256,
        )
        time.sleep_ms(10)
        self._flush()

    def _flush(self):
        while self.uart.any():
            self.uart.read()

    def _txrx(self, mid, tx_pkt, expected_params, timeout_us=3500):
        self._flush()
        self.uart.write(tx_pkt)
        self.uart.flush()
        buf = bytearray()
        t0 = time.ticks_us()
        exp_len = expected_params + 2
        while time.ticks_diff(time.ticks_us(), t0) < timeout_us:
            n = self.uart.any()
            if n:
                chunk = self.uart.read(n)
                if chunk:
                    buf.extend(chunk)
                    start = len(tx_pkt) if (len(buf) >= len(tx_pkt) and bytes(buf[: len(tx_pkt)]) == tx_pkt) else 0
                    i = start
                    blen = len(buf)
                    while i + 4 + exp_len <= blen:
                        if buf[i] == 0xFF and buf[i + 1] == 0xFF and buf[i + 2] == mid and buf[i + 3] == exp_len:
                            total = 4 + exp_len
                            body = buf[i + 2 : i + total - 1]
                            if _checksum(body) == buf[i + total - 1]:
                                return bytes(buf[i + 5 : i + total - 1])
                        i += 1
        return None

    def read(self, mid, addr, n, retries=3):
        pkt = _build_pkt(mid, _INST_READ, bytes([addr, n]))
        for _ in range(retries):
            r = self._txrx(mid, pkt, n, timeout_us=4500)
            if r is not None:
                return r
            time.sleep_us(200)
        return None

    def read_pos_fast(self, mid, pkt):
        for _ in range(2):
            r = self._txrx(mid, pkt, 2, timeout_us=2500)
            if r is not None:
                return r[0] | (r[1] << 8)
            time.sleep_us(150)
        return -1

    def write(self, mid, addr, data, retries=4):
        pkt = _build_pkt(mid, _INST_WRITE, bytes([addr]) + bytes(data))
        for _ in range(retries):
            if self._txrx(mid, pkt, 0, timeout_us=4500) is not None:
                return True
            time.sleep_us(200)
        return False

    def broadcast_torque_off(self):
        self._flush()
        self.uart.write(_build_pkt(_BROADCAST_ID, _INST_WRITE, bytes([_ADDR_TORQUE_ENABLE, 0])))
        self.uart.flush()
        time.sleep_ms(2)
        self._flush()


def _init_lsm6dso(i2c, addr):
    try:
        if i2c.readfrom_mem(addr, _REG_WHO_AM_I, 1)[0] != _WHO_AM_I_LSM6DSO:
            return False
        i2c.writeto_mem(addr, _REG_CTRL3_C, b"\x44")
        i2c.writeto_mem(addr, _REG_CTRL1_XL, b"\x58")
        i2c.writeto_mem(addr, _REG_CTRL2_G, b"\x54")
        time.sleep_ms(15)
        return True
    except OSError:
        return False


def _init_mpu9250(i2c):
    """Auto-detect optional 6-axis MPU9250/6500/6050 on I2C0 (0x68/0x69); magnetometer stays OFF."""
    for addr in (0x68, 0x69):
        try:
            who = i2c.readfrom_mem(addr, 0x75, 1)[0]
            if who not in (0x71, 0x70, 0x73, 0x68):
                continue
            i2c.writeto_mem(addr, 0x6B, b"\x01")  # PWR_MGMT_1: wake, PLL clock
            time.sleep_ms(15)
            i2c.writeto_mem(addr, 0x1A, b"\x03")  # CONFIG: gyro DLPF 41 Hz
            i2c.writeto_mem(addr, 0x1B, b"\x08")  # GYRO_CONFIG: +-500 dps
            i2c.writeto_mem(addr, 0x1C, b"\x08")  # ACCEL_CONFIG: +-4g
            i2c.writeto_mem(addr, 0x1D, b"\x03")  # ACCEL_CONFIG2: accel DLPF 41 Hz
            time.sleep_ms(10)
            return addr
        except OSError:
            continue
    return 0


def _query_full_meta(sts, mid, limits_map, off_map, torque_map, volt_map):
    lim = sts.read(mid, _ADDR_MIN_POS, 4, retries=3)
    hoff = sts.read(mid, _ADDR_HOMING_OFFSET, 2, retries=3)
    blk = sts.read(mid, _ADDR_PRESENT_POS, 11, retries=3)
    trq = sts.read(mid, _ADDR_TORQUE_ENABLE, 1, retries=3)
    if lim is None or hoff is None or blk is None or trq is None:
        return
    lo, hi = _u16(lim, 0), _u16(lim, 2)
    off = _decode_sm(_u16(hoff, 0), _SIGN_BIT_HOMING)
    load = _decode_sm(_u16(blk, 4), _SIGN_BIT_LOAD)
    volt10 = blk[6]
    temp = blk[7]
    en = trq[0]
    limits_map[mid] = (lo, hi)
    off_map[mid] = off
    torque_map[mid] = en
    volt_map[mid] = volt10
    sys.stdout.write("@L,{},{},{},{},{},{},{},{}\n".format(
        mid, lo, hi, off, volt10, temp, load, en
    ))


def _query_fast_telemetry(sts, mid, limits_map, off_map, torque_map, volt_map):
    lim = limits_map.get(mid)
    if lim is None:
        _query_full_meta(sts, mid, limits_map, off_map, torque_map, volt_map)
        return
    blk = sts.read(mid, _ADDR_PRESENT_POS, 11, retries=2)
    trq = sts.read(mid, _ADDR_TORQUE_ENABLE, 1, retries=2)
    if blk is None or trq is None:
        return
    load = _decode_sm(_u16(blk, 4), _SIGN_BIT_LOAD)
    volt10 = blk[6]
    temp = blk[7]
    real_en = trq[0]
    volt_map[mid] = volt10
    if torque_map.get(mid, 0) == 1 and real_en == 0:
        sys.stdout.write("@W,brownout,{},{}\n".format(mid, volt10))
    torque_map[mid] = real_en
    sys.stdout.write("@L,{},{},{},{},{},{},{},{}\n".format(
        mid, lim[0], lim[1], off_map.get(mid, 0), volt10, temp, load, real_en
    ))


def _all_off(sts, ids, torque_map):
    for mid in ids:
        sts.write(mid, _ADDR_TORQUE_ENABLE, b"\x00", retries=4)
        torque_map[mid] = 0
    sts.broadcast_torque_off()


def _handle_cmd(line, sts, ids, limits_map, off_map, torque_map, volt_map):
    parts = line.strip().split(",")
    if not parts or not parts[0]:
        return
    op = parts[0]
    if op == "X":
        _all_off(sts, ids, torque_map)
        for mid in ids:
            _query_fast_telemetry(sts, mid, limits_map, off_map, torque_map, volt_map)
    elif op == "L":
        for mid in ids:
            _query_full_meta(sts, mid, limits_map, off_map, torque_map, volt_map)
    elif op == "T" and len(parts) >= 3:
        target_id = int(parts[1])
        en = 1 if int(parts[2]) else 0
        mids = ids if target_id == 0 else [target_id]
        for mid in mids:
            if en:
                pos_b = sts.read(mid, _ADDR_PRESENT_POS, 2, retries=3)
                if pos_b is not None:
                    sts.write(mid, _ADDR_GOAL_POS, pos_b, retries=4)
            if sts.write(mid, _ADDR_TORQUE_ENABLE, bytes([en]), retries=4):
                torque_map[mid] = en
        for mid in mids:
            _query_fast_telemetry(sts, mid, limits_map, off_map, torque_map, volt_map)
    elif op == "M" and len(parts) >= 5:
        mid = int(parts[1])
        goal = int(parts[2])
        speed = _clamp(int(parts[3]), 1, _SPEED_MAX)
        acc = _clamp(int(parts[4]), 1, _ACC_MAX)
        lim = limits_map.get(mid)
        if lim is None:
            _query_full_meta(sts, mid, limits_map, off_map, torque_map, volt_map)
            lim = limits_map.get(mid)
        if lim is None or lim[0] >= lim[1]:
            return
        goal = _clamp(goal, lim[0], lim[1])
        # Dynamically cap Torque_Limit, speed & acc by rail voltage to prevent inrush brownouts.
        min_v10 = min(volt_map.values()) if volt_map else 74
        if min_v10 < 67:
            _trq_lim = 260
            speed = min(speed, 240)
            acc = min(acc, 8)
        elif min_v10 < 70:
            _trq_lim = 320
            speed = min(speed, 280)
            acc = min(acc, 8)
        elif min_v10 < 85:
            _trq_lim = 360
            speed = min(speed, 380)
            acc = min(acc, 10)
        else:
            _trq_lim = 480
        # Keep UART retries short and skip torque-enable write if goal write already failed,
        # so an offline/browned-out servo cannot starve the 100 Hz IMU & encoder loop.
        ok1 = sts.write(
            mid,
            _ADDR_ACC,
            bytes([
                acc,
                goal & 0xFF, (goal >> 8) & 0xFF,
                0, 0,
                speed & 0xFF, (speed >> 8) & 0xFF,
                _trq_lim & 0xFF, (_trq_lim >> 8) & 0xFF,
            ]),
            retries=2,
        )
        ok2 = sts.write(mid, _ADDR_TORQUE_ENABLE, b"\x01", retries=2) if ok1 else False
        if ok1 and ok2:
            torque_map[mid] = 1
        else:
            sys.stdout.write("@W,move_fail,{},{},{}\n".format(mid, 1 if ok1 else 0, 1 if ok2 else 0))


def main():
    sts = _FastSTSBus(UART_ID, TX_PIN, RX_PIN, BAUDRATE)
    ids = [YAW_ID, PITCH_ID]
    yaw_pkt = _build_pkt(YAW_ID, _INST_READ, bytes([_ADDR_PRESENT_POS, 2]))
    pitch_pkt = _build_pkt(PITCH_ID, _INST_READ, bytes([_ADDR_PRESENT_POS, 2]))

    limits_map = {}
    off_map = {}
    torque_map = {YAW_ID: 0, PITCH_ID: 0}
    volt_map = {}
    _all_off(sts, ids, torque_map)

    imu_ok = False
    body_addr = 0
    i2c = None
    imu_buf = bytearray(12)
    body_buf = bytearray(14)
    if ENABLE_IMU:
        i2c = I2C(I2C_ID, sda=Pin(SDA_PIN), scl=Pin(SCL_PIN), freq=I2C_FREQ)
        imu_ok = _init_lsm6dso(i2c, IMU_ADDR)
        body_addr = _init_mpu9250(i2c)

    period_us = max(4000, int(1000000 // max(1, int(IMU_RATE_HZ))))
    servo_div = max(1, int(SERVO_DIV))

    sys.stdout.write("@R,{},{},{},{}\n".format(1 if imu_ok else 0, YAW_ID, PITCH_ID, body_addr))
    for mid in ids:
        _query_full_meta(sts, mid, limits_map, off_map, torque_map, volt_map)

    poll = select.poll()
    poll.register(sys.stdin, select.POLLIN)

    next_tick = time.ticks_us()
    step = 0
    meta_idx = 0
    try:
        while True:
            while poll.poll(0):
                cmd_line = sys.stdin.readline()
                if not cmd_line:
                    return
                try:
                    _handle_cmd(cmd_line, sts, ids, limits_map, off_map, torque_map, volt_map)
                except Exception as e:
                    sys.stdout.write("@W,cmd_err,{}\n".format(e))

            now = time.ticks_us()
            rem = time.ticks_diff(next_tick, now)
            if rem > 1500:
                time.sleep_us(min(rem - 500, 1500))
                continue
            if rem > 0:
                while time.ticks_diff(next_tick, time.ticks_us()) > 0:
                    pass

            t_sample = time.ticks_us()
            next_tick = time.ticks_add(next_tick, period_us)
            if time.ticks_diff(t_sample, next_tick) > period_us * 2:
                next_tick = time.ticks_add(t_sample, period_us)

            if imu_ok:
                try:
                    i2c.readfrom_mem_into(IMU_ADDR, _REG_OUTX_L_G, imu_buf)
                    gx, gy, gz, ax, ay, az = struct.unpack("<hhhhhh", imu_buf)
                    sys.stdout.write("@I,{},{},{},{},{},{},{}\n".format(
                        t_sample, gx, gy, gz, ax, ay, az
                    ))
                except OSError:
                    pass

            if body_addr:
                try:
                    i2c.readfrom_mem_into(body_addr, 0x3B, body_buf)
                    bax, bay, baz, _bt, bgx, bgy, bgz = struct.unpack(">hhhhhhh", body_buf)
                    sys.stdout.write("@B,{},{},{},{},{},{},{}\n".format(
                        t_sample, bgx, bgy, bgz, bax, bay, baz
                    ))
                except OSError:
                    pass

            if (step % servo_div) == 0:
                t_servo = time.ticks_us()
                yp = sts.read_pos_fast(YAW_ID, yaw_pkt)
                pp = sts.read_pos_fast(PITCH_ID, pitch_pkt)
                sys.stdout.write("@S,{},{},{},{},{}\n".format(
                    t_servo, yp, pp, torque_map.get(YAW_ID, 0), torque_map.get(PITCH_ID, 0)
                ))
            elif (step % 50) == 25:
                _query_fast_telemetry(sts, ids[meta_idx % len(ids)], limits_map, off_map, torque_map, volt_map)
                meta_idx += 1
            step += 1
    finally:
        _all_off(sts, ids, torque_map)


main()
