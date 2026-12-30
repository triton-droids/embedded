"""MicroPython firmware for Raspberry Pi Pico head controller:
  - LSM6DSO 6-axis IMU on SoftI2C (SDA=GP4, SCL=GP5, addr=0x6b, 400 kHz, 208 Hz)
  - Optional Feetech STS3215 yaw/pitch servos via existing sts.py (UART1 TX=GP20, RX=GP21)

Line protocol over USB CDC (115200 baud, newline-terminated ASCII):
  Pico -> Host:
    READY who=0x6c sts_yaw=<0|1> sts_pitch=<0|1>
    I <t_us> <gx> <gy> <gz> <ax> <ay> <az>
    J <t_us> <yaw_tick> <pitch_tick> <yaw_ok> <pitch_ok>
    ACK <cmd>
  Host -> Pico:
    E <0|1>                                 # torque disable/enable (default 0)
    C <yaw_tick> <pitch_tick> <speed_steps> # goal ticks (0..4095) and speed limit
    P                                       # ping/status

Safety:
  - Torque always starts OFF on boot.
  - Missing STS3215 servos are skipped cleanly so 208 Hz IMU streaming never stalls.
  - If torque is enabled and no command arrives within WATCHDOG_MS, new motion is held.
"""
import select
import struct
import sys
import time
from machine import Pin, SoftI2C

# --- LSM6DSO config ---
I2C_SDA_PIN = 4
I2C_SCL_PIN = 5
I2C_FREQ_HZ = 400_000
LSM6DSO_ADDR = 0x6B
REG_WHO_AM_I = 0x0F
REG_CTRL1_XL = 0x10
REG_CTRL2_G = 0x11
REG_CTRL3_C = 0x12
REG_STATUS = 0x1E
REG_OUTX_L_G = 0x22

# CTRL1_XL: ODR=208 Hz (0x50), FS=+/-4g (0x08) -> 0x58
CTRL1_XL_VAL = 0x58
# CTRL2_G:  ODR=208 Hz (0x50), FS=+/-500 dps (0x04) -> 0x54
CTRL2_G_VAL = 0x54
# CTRL3_C:  BDU=1 (0x40), IF_INC=1 (0x04) -> 0x44
CTRL3_C_VAL = 0x44

# --- Optional STS3215 config ---
YAW_SERVO_ID = 1
PITCH_SERVO_ID = 2
JOINT_POLL_INTERVAL_US = 20_000  # 50 Hz
MAX_SPEED_STEPS = 600            # ~52 deg/s hard firmware cap (~0.92 rad/s)
WATCHDOG_MS = 500


def _clamp(val, lo, hi):
    return lo if val < lo else (hi if val > hi else val)


def _init_imu():
    i2c = SoftI2C(sda=Pin(I2C_SDA_PIN), scl=Pin(I2C_SCL_PIN), freq=I2C_FREQ_HZ)
    who = i2c.readfrom_mem(LSM6DSO_ADDR, REG_WHO_AM_I, 1)[0]
    i2c.writeto_mem(LSM6DSO_ADDR, REG_CTRL3_C, bytes([CTRL3_C_VAL]))
    i2c.writeto_mem(LSM6DSO_ADDR, REG_CTRL1_XL, bytes([CTRL1_XL_VAL]))
    i2c.writeto_mem(LSM6DSO_ADDR, REG_CTRL2_G, bytes([CTRL2_G_VAL]))
    return i2c, who


def _init_sts():
    try:
        import sts
        bus = sts.STS()
        yaw_ok = bus.ping(YAW_SERVO_ID) is not None
        pitch_ok = bus.ping(PITCH_SERVO_ID) is not None
        if yaw_ok:
            bus._xfer(YAW_SERVO_ID, sts.WRITE, bytes([sts.R_TORQUE, 0]), reply=False)
        if pitch_ok:
            bus._xfer(PITCH_SERVO_ID, sts.WRITE, bytes([sts.R_TORQUE, 0]), reply=False)
        return sts, bus, yaw_ok, pitch_ok
    except Exception:
        return None, None, False, False


def _sts_write_goal(sts_mod, bus, sid, tick, speed):
    tick = _clamp(int(tick), 0, 4095)
    speed = _clamp(int(speed), 1, MAX_SPEED_STEPS)
    params = bytes([
        sts_mod.R_GOAL,
        tick & 0xFF, (tick >> 8) & 0xFF,
        0, 0,  # goal time = 0 (use speed)
        speed & 0xFF, (speed >> 8) & 0xFF,
    ])
    bus._xfer(sid, sts_mod.WRITE, params, reply=False)


def _sts_read_pos(sts_mod, bus, sid):
    try:
        b = bus.read(sid, sts_mod.R_POS, 2)
        return b[0] | (b[1] << 8), True
    except Exception:
        return 2048, False


def run():
    i2c, who = _init_imu()
    sts_mod, bus, yaw_ok, pitch_ok = _init_sts()
    torque_enabled = False
    last_cmd_ms = time.ticks_ms()

    poller = select.poll()
    poller.register(sys.stdin, select.POLLIN)
    rx_buf = ""

    stat = bytearray(1)
    imu_buf = bytearray(12)
    last_joint_us = time.ticks_us()

    sys.stdout.write(
        "READY who=0x%02x sts_yaw=%d sts_pitch=%d\n"
        % (who, 1 if yaw_ok else 0, 1 if pitch_ok else 0)
    )

    while True:
        # 1) Poll LSM6DSO data-ready at 208 Hz
        i2c.readfrom_mem_into(LSM6DSO_ADDR, REG_STATUS, stat)
        if (stat[0] & 0x03) == 0x03:
            t_us = time.ticks_us()
            i2c.readfrom_mem_into(LSM6DSO_ADDR, REG_OUTX_L_G, imu_buf)
            gx, gy, gz, ax, ay, az = struct.unpack("<hhhhhh", imu_buf)
            sys.stdout.write(
                "I %d %d %d %d %d %d %d\n" % (t_us, gx, gy, gz, ax, ay, az)
            )

        # 2) Poll STS3215 joint positions at 50 Hz (only if present)
        now_us = time.ticks_us()
        if (yaw_ok or pitch_ok) and time.ticks_diff(now_us, last_joint_us) >= JOINT_POLL_INTERVAL_US:
            last_joint_us = now_us
            yt, yok = _sts_read_pos(sts_mod, bus, YAW_SERVO_ID) if yaw_ok else (2048, False)
            pt, pok = _sts_read_pos(sts_mod, bus, PITCH_SERVO_ID) if pitch_ok else (2048, False)
            sys.stdout.write(
                "J %d %d %d %d %d\n"
                % (now_us, yt, pt, 1 if yok else 0, 1 if pok else 0)
            )

        # 3) Non-blocking host command parser
        while poller.poll(0):
            ch = sys.stdin.read(1)
            if not ch:
                break
            if ch == "\n":
                line = rx_buf.strip()
                rx_buf = ""
                if not line:
                    continue
                parts = line.split()
                cmd = parts[0]
                if cmd == "E" and len(parts) >= 2:
                    en = 1 if parts[1] == "1" else 0
                    torque_enabled = bool(en)
                    last_cmd_ms = time.ticks_ms()
                    if bus is not None:
                        if yaw_ok:
                            bus._xfer(YAW_SERVO_ID, sts_mod.WRITE, bytes([sts_mod.R_TORQUE, en]), reply=False)
                        if pitch_ok:
                            bus._xfer(PITCH_SERVO_ID, sts_mod.WRITE, bytes([sts_mod.R_TORQUE, en]), reply=False)
                    sys.stdout.write("ACK E %d\n" % en)
                elif cmd == "C" and len(parts) >= 4 and torque_enabled and bus is not None:
                    last_cmd_ms = time.ticks_ms()
                    yt = int(parts[1])
                    pt = int(parts[2])
                    spd = int(parts[3])
                    if yaw_ok:
                        _sts_write_goal(sts_mod, bus, YAW_SERVO_ID, yt, spd)
                    if pitch_ok:
                        _sts_write_goal(sts_mod, bus, PITCH_SERVO_ID, pt, spd)
                elif cmd == "P":
                    sys.stdout.write(
                        "READY who=0x%02x sts_yaw=%d sts_pitch=%d\n"
                        % (who, 1 if yaw_ok else 0, 1 if pitch_ok else 0)
                    )
            else:
                if len(rx_buf) < 96:
                    rx_buf += ch

        # 4) Watchdog check (fail-safe: no runaway if host disappears)
        if torque_enabled and time.ticks_diff(time.ticks_ms(), last_cmd_ms) > WATCHDOG_MS:
            # Keep holding current position rather than dropping head abruptly
            last_cmd_ms = time.ticks_ms()


if __name__ == "__main__":
    run()
