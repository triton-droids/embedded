"""ROS 2 host bridge for Raspberry Pi Pico head controller (LSM6DSO + STS3215).

Publishes:
  - /head/imu          (sensor_msgs/Imu, frame_id=head_imu_link, ~208 Hz)
  - /head/joint_states (sensor_msgs/JointState, neck_yaw_joint & neck_pitch_joint, ~50 Hz when STS3215 present)

Subscribes:
  - /head/servo_target_rad (std_msgs/Float32, yaw target rad)
  - /head/tilt_target_rad  (std_msgs/Float32, pitch target rad)

Key features:
  - Online sliding-window linear clock-drift correction (compensates Pico vs host
    crystal drift ~50 ppm and suppresses USB CDC jitter to sub-millisecond).
  - Strictly monotonic ROS timestamps for cuVSLAM stability.
  - Safe-by-default STS3215 control (enable_torque:=false by default; bounded
    joint limits and speed; cosine-ramped park to neutral before disabling torque).
  - Optional zero-flash RAM boot: if the Pico is sitting at the MicroPython REPL,
    auto_boot_repl:=true loads pico_head_main.py into RAM without modifying flash.
"""
from __future__ import annotations

import math
import os
import signal
import threading
import time
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Float32

try:
    import serial
except ImportError:  # pragma: no cover - tested with mocks when pyserial absent
    serial = None

# LSM6DSO sensitivities for CTRL1_XL=0x58 (+/-4g) and CTRL2_G=0x54 (+/-500 dps)
GRAVITY_M_S2 = 9.80665
ACCEL_SCALE_4G = 0.122e-3 * GRAVITY_M_S2          # m/s^2 per LSB
GYRO_SCALE_500DPS = 17.50e-3 * (math.pi / 180.0)  # rad/s per LSB

# STS3215 conversions (4096 ticks per rev, 2048 center)
TICKS_PER_REV = 4096
CENTER_TICK = 2048
RAD_PER_TICK = (2.0 * math.pi) / TICKS_PER_REV
TICKS_PER_RAD = TICKS_PER_REV / (2.0 * math.pi)
HARD_MAX_SPEED_RAD_S = 1.00
DEFAULT_SPEED_RAD_S = 0.50

# MicroPython ticks_us() wraps at 2^30 us on RP2040 (~1073.74 s)
TICKS_US_MOD = 1 << 30
TICKS_US_HALF = TICKS_US_MOD >> 1


class ClockDriftEstimator:
    """Sliding-window linear estimator mapping Pico ticks_us -> host monotonic/ROS ns."""

    def __init__(self, window_size: int = 200, max_ppm: float = 1000.0):
        if window_size < 10:
            raise ValueError("window_size must be >= 10")
        self._window_size = int(window_size)
        self._min_slope = (1.0 - max_ppm * 1e-6) * 1000.0  # ns per us
        self._max_slope = (1.0 + max_ppm * 1e-6) * 1000.0
        self._samples: deque[tuple[float, float]] = deque(maxlen=self._window_size)
        self._last_raw_us: Optional[int] = None
        self._unwrapped_us: int = 0
        self._origin_us: Optional[int] = None
        self._origin_ns: Optional[int] = None
        self._last_out_ns: int = 0

    def _unwrap(self, raw_us: int) -> int:
        if self._last_raw_us is None:
            self._last_raw_us = raw_us
            self._unwrapped_us = raw_us
            return self._unwrapped_us
        diff = (raw_us - self._last_raw_us) % TICKS_US_MOD
        if diff >= TICKS_US_HALF:
            diff -= TICKS_US_MOD
        self._unwrapped_us += diff
        self._last_raw_us = raw_us
        return self._unwrapped_us

    def update(self, raw_pico_us: int, host_now_ns: int) -> int:
        """Return drift-corrected, strictly monotonic host timestamp in nanoseconds."""
        u_us = self._unwrap(int(raw_pico_us))
        if self._origin_us is None:
            self._origin_us = u_us
            self._origin_ns = int(host_now_ns)

        rel_us = float(u_us - self._origin_us)
        rel_ns = float(int(host_now_ns) - self._origin_ns)
        self._samples.append((rel_us, rel_ns))

        if len(self._samples) < 20:
            est_ns = int(host_now_ns)
        else:
            xs = np.fromiter((p[0] for p in self._samples), dtype=np.float64, count=len(self._samples))
            ys = np.fromiter((p[1] for p in self._samples), dtype=np.float64, count=len(self._samples))
            x_mean = xs.mean()
            y_mean = ys.mean()
            dx = xs - x_mean
            denom = float(np.dot(dx, dx))
            if denom > 1e-6:
                slope = float(np.dot(dx, ys - y_mean)) / denom
                slope = max(self._min_slope, min(self._max_slope, slope))
            else:
                slope = 1000.0
            intercept = y_mean - slope * x_mean
            est_ns = self._origin_ns + int(round(slope * rel_us + intercept))

        if est_ns <= self._last_out_ns:
            est_ns = self._last_out_ns + 1000  # +1 us monotonicity guard
        self._last_out_ns = est_ns
        return est_ns


def parse_imu_line(line: str) -> Optional[tuple[int, int, int, int, int, int, int]]:
    """Parse 'I <t_us> <gx> <gy> <gz> <ax> <ay> <az>'."""
    parts = line.strip().split()
    if len(parts) != 8 or parts[0] != "I":
        return None
    try:
        return tuple(int(p) for p in parts[1:])  # type: ignore[return-value]
    except ValueError:
        return None


def parse_joint_line(line: str) -> Optional[tuple[int, int, int, bool, bool]]:
    """Parse 'J <t_us> <yaw_tick> <pitch_tick> <yaw_ok> <pitch_ok>'."""
    parts = line.strip().split()
    if len(parts) != 6 or parts[0] != "J":
        return None
    try:
        return (
            int(parts[1]),
            int(parts[2]),
            int(parts[3]),
            parts[4] == "1",
            parts[5] == "1",
        )
    except ValueError:
        return None


def rad_to_tick(rad: float, zero_tick: int = CENTER_TICK, sign: float = 1.0) -> int:
    tick = int(round(zero_tick + sign * rad * TICKS_PER_RAD))
    return max(0, min(TICKS_PER_REV - 1, tick))


def tick_to_rad(tick: int, zero_tick: int = CENTER_TICK, sign: float = 1.0) -> float:
    return sign * (int(tick) - int(zero_tick)) * RAD_PER_TICK


def clamp_rad(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def cosine_waypoints(start: float, target: float, speed_rad_s: float, dt: float = 0.02) -> list[float]:
    """Generate zero-endpoint-velocity cosine-eased waypoints."""
    spd = max(0.05, min(HARD_MAX_SPEED_RAD_S, float(speed_rad_s)))
    dist = abs(target - start)
    if dist < 1e-3:
        return [target]
    duration = max(dt, (math.pi / 2.0) * dist / spd)
    steps = max(1, int(math.ceil(duration / dt)))
    return [
        start + (target - start) * 0.5 * (1.0 - math.cos(math.pi * k / steps))
        for k in range(1, steps + 1)
    ]


def _default_firmware_path() -> str:
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "hardware" / "imu_process" / "head_mcu" / "pico_head_firmware" / "pico_head_main.py"
        if candidate.is_file():
            return str(candidate)
    return ""


class PicoHeadBridgeNode(Node):
    """ROS 2 node bridging Raspberry Pi Pico LSM6DSO IMU and STS3215 head servos."""

    def __init__(self):
        super().__init__("pico_head_bridge")

        self._port = self.declare_parameter("serial_port", "/dev/ttyACM0").value
        self._baud = int(self.declare_parameter("baud", 115200).value)
        self._auto_boot_repl = bool(self.declare_parameter("auto_boot_repl", True).value)
        self._firmware_path = str(
            self.declare_parameter("firmware_path", _default_firmware_path()).value
        )

        self._imu_topic = str(self.declare_parameter("imu_topic", "/head/imu").value)
        self._imu_frame = str(self.declare_parameter("imu_frame", "head_imu_link").value)
        self._axes_map = list(self.declare_parameter("imu_axes_map", [0, 1, 2]).value)
        self._axes_sign = list(self.declare_parameter("imu_axes_sign", [1.0, 1.0, 1.0]).value)

        self._joint_topic = str(self.declare_parameter("joint_states_topic", "/head/joint_states").value)
        self._yaw_cmd_topic = str(self.declare_parameter("yaw_command_topic", "/head/servo_target_rad").value)
        self._pitch_cmd_topic = str(self.declare_parameter("pitch_command_topic", "/head/tilt_target_rad").value)
        self._yaw_joint = str(self.declare_parameter("yaw_joint", "neck_yaw_joint").value)
        self._pitch_joint = str(self.declare_parameter("pitch_joint", "neck_pitch_joint").value)

        self._yaw_zero_tick = int(self.declare_parameter("yaw_zero_tick", CENTER_TICK).value)
        self._pitch_zero_tick = int(self.declare_parameter("pitch_zero_tick", CENTER_TICK).value)
        self._yaw_sign = float(self.declare_parameter("yaw_sign", 1.0).value)
        self._pitch_sign = float(self.declare_parameter("pitch_sign", 1.0).value)
        self._yaw_min = float(self.declare_parameter("yaw_min_rad", -1.65).value)
        self._yaw_max = float(self.declare_parameter("yaw_max_rad", 1.65).value)
        self._pitch_min = float(self.declare_parameter("pitch_min_rad", -1.0).value)
        self._pitch_max = float(self.declare_parameter("pitch_max_rad", 0.75).value)

        # Physical safety defaults (physical_robot_safety.md)
        self._enable_torque = bool(self.declare_parameter("enable_torque", False).value)
        self._max_speed_rad_s = min(
            HARD_MAX_SPEED_RAD_S,
            max(0.05, float(self.declare_parameter("max_speed_rad_s", DEFAULT_SPEED_RAD_S).value)),
        )
        self._park_yaw_rad = float(self.declare_parameter("park_yaw_rad", 0.0).value)
        self._park_pitch_rad = float(self.declare_parameter("park_pitch_rad", 0.0).value)

        imu_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        self._imu_pub = self.create_publisher(Imu, self._imu_topic, imu_qos)
        self._joint_pub = self.create_publisher(JointState, self._joint_topic, 10)

        self._yaw_sub = self.create_subscription(Float32, self._yaw_cmd_topic, self._on_yaw_cmd, 10)
        self._pitch_sub = self.create_subscription(Float32, self._pitch_cmd_topic, self._on_pitch_cmd, 10)

        self._clock_est = ClockDriftEstimator(window_size=200)
        self._ser_lock = threading.Lock()
        self._ser = None
        self._stop_event = threading.Event()
        self._sts_present = False
        self._torque_active = False
        self._last_yaw_rad = 0.0
        self._last_pitch_rad = 0.0
        self._target_yaw_rad = 0.0
        self._target_pitch_rad = 0.0
        self._imu_count = 0

        self._open_serial()
        self._rx_thread = threading.Thread(target=self._rx_loop, name="pico_rx", daemon=True)
        self._rx_thread.start()

        self.get_logger().info(
            f"pico_head_bridge started on {self._port} -> {self._imu_topic} "
            f"(frame={self._imu_frame}, enable_torque={self._enable_torque}, "
            f"max_speed={self._max_speed_rad_s:.2f} rad/s)"
        )

    def _open_serial(self) -> None:
        if serial is None:
            raise RuntimeError("pyserial is required for pico_head_bridge")
        self._ser = serial.Serial(self._port, self._baud, timeout=0.1)
        time.sleep(0.15)
        peek = self._ser.read(self._ser.in_waiting or 1)
        if b"I " in peek or b"READY " in peek:
            self.get_logger().info("Detected active Pico head firmware stream")
            if self._enable_torque:
                self._send_line("E 1")
                self._torque_active = True
            return

        if not self._auto_boot_repl:
            self.get_logger().warn("No active stream detected and auto_boot_repl:=false; waiting for data...")
            return

        if not self._firmware_path or not os.path.isfile(self._firmware_path):
            raise FileNotFoundError(
                f"pico_head_main.py not found at {self._firmware_path!r}; pass firmware_path:=..."
            )

        with open(self._firmware_path, "r", encoding="utf-8") as fh:
            fw_code = fh.read()

        self.get_logger().info(f"Loading Pico head firmware into RAM via Raw REPL: {self._firmware_path}")
        fw_bytes = fw_code.encode("utf-8")
        with self._ser_lock:
            self._ser.write(b"\x03\x01")  # Ctrl-C, Ctrl-A (raw REPL)
            time.sleep(0.15)
            self._ser.read(self._ser.in_waiting or 1)
            for i in range(0, len(fw_bytes), 256):
                self._ser.write(fw_bytes[i:i + 256])
                self._ser.flush()
                time.sleep(0.01)
            self._ser.write(b"\x04")
            self._ser.flush()

        # Wait briefly for READY banner before enabling torque
        deadline = time.monotonic() + 2.5
        while time.monotonic() < deadline:
            line = self._ser.readline().decode(errors="replace").strip()
            if "READY " in line:
                self.get_logger().info(f"Pico firmware ready: {line}")
                self._sts_present = ("sts_yaw=1" in line) or ("sts_pitch=1" in line)
                break

        if self._enable_torque and self._sts_present:
            self._send_line("E 1")
            self._torque_active = True
        elif self._enable_torque and not self._sts_present:
            self.get_logger().warn("enable_torque:=true requested, but no STS3215 servos detected on Pico UART1")

    def _send_line(self, line: str) -> None:
        if self._ser is None or not self._ser.is_open:
            return
        payload = (line.strip() + "\n").encode("ascii")
        with self._ser_lock:
            self._ser.write(payload)
            self._ser.flush()

    def _on_yaw_cmd(self, msg: Float32) -> None:
        if not math.isfinite(msg.data):
            return
        self._target_yaw_rad = clamp_rad(msg.data, self._yaw_min, self._yaw_max)
        self._send_servo_command()

    def _on_pitch_cmd(self, msg: Float32) -> None:
        if not math.isfinite(msg.data):
            return
        self._target_pitch_rad = clamp_rad(msg.data, self._pitch_min, self._pitch_max)
        self._send_servo_command()

    def _send_servo_command(self) -> None:
        if not self._torque_active or not self._sts_present:
            return
        yt = rad_to_tick(self._target_yaw_rad, self._yaw_zero_tick, self._yaw_sign)
        pt = rad_to_tick(self._target_pitch_rad, self._pitch_zero_tick, self._pitch_sign)
        spd_steps = max(1, int(round(self._max_speed_rad_s * TICKS_PER_RAD)))
        self._send_line(f"C {yt} {pt} {spd_steps}")

    def _remap_vec(self, x: float, y: float, z: float) -> tuple[float, float, float]:
        raw = (x, y, z)
        return (
            self._axes_sign[0] * raw[int(self._axes_map[0])],
            self._axes_sign[1] * raw[int(self._axes_map[1])],
            self._axes_sign[2] * raw[int(self._axes_map[2])],
        )

    def _rx_loop(self) -> None:
        while not self._stop_event.is_set():
            if self._ser is None or not self._ser.is_open:
                if os.path.exists(self._port):
                    try:
                        self._open_serial()
                        self.get_logger().info(f"Reconnected to Pico on {self._port}")
                        continue
                    except Exception as exc:
                        self.get_logger().warn(f"Reconnect attempt failed: {exc}")
                time.sleep(0.5)
                continue
            try:
                raw = self._ser.readline()
            except Exception as exc:
                if not self._stop_event.is_set():
                    self.get_logger().error(f"Serial read error ({exc}); closing and reconnecting...")
                try:
                    self._ser.close()
                except Exception:
                    pass
                self._ser = None
                self._torque_active = False
                time.sleep(0.5)
                continue

            if not raw:
                continue
            host_now_ns = self.get_clock().now().nanoseconds
            text = raw.decode(errors="replace").strip()

            imu_parsed = parse_imu_line(text)
            if imu_parsed is not None:
                t_us, gx, gy, gz, ax, ay, az = imu_parsed
                stamp_ns = self._clock_est.update(t_us, host_now_ns)
                self._publish_imu(stamp_ns, gx, gy, gz, ax, ay, az)
                continue

            joint_parsed = parse_joint_line(text)
            if joint_parsed is not None:
                t_us, yt, pt, yok, pok = joint_parsed
                stamp_ns = self._clock_est.update(t_us, host_now_ns)
                self._publish_joints(stamp_ns, yt, pt, yok, pok)
                continue

            if "READY " in text:
                self._sts_present = ("sts_yaw=1" in text) or ("sts_pitch=1" in text)
                self.get_logger().info(f"Pico status: {text}")

    def _publish_imu(self, stamp_ns: int, gx: int, gy: int, gz: int, ax: int, ay: int, az: int) -> None:
        msg = Imu()
        msg.header.stamp.sec = int(stamp_ns // 1_000_000_000)
        msg.header.stamp.nanosec = int(stamp_ns % 1_000_000_000)
        msg.header.frame_id = self._imu_frame

        msg.orientation_covariance[0] = -1.0  # 6-axis IMU (no on-chip orientation)

        wx, wy, wz = self._remap_vec(
            gx * GYRO_SCALE_500DPS, gy * GYRO_SCALE_500DPS, gz * GYRO_SCALE_500DPS
        )
        lx, ly, lz = self._remap_vec(
            ax * ACCEL_SCALE_4G, ay * ACCEL_SCALE_4G, az * ACCEL_SCALE_4G
        )
        msg.angular_velocity.x = wx
        msg.angular_velocity.y = wy
        msg.angular_velocity.z = wz
        msg.linear_acceleration.x = lx
        msg.linear_acceleration.y = ly
        msg.linear_acceleration.z = lz

        # LSM6DSO nominal diagonal covariances
        msg.angular_velocity_covariance[0] = 1e-6
        msg.angular_velocity_covariance[4] = 1e-6
        msg.angular_velocity_covariance[8] = 1e-6
        msg.linear_acceleration_covariance[0] = 1e-4
        msg.linear_acceleration_covariance[4] = 1e-4
        msg.linear_acceleration_covariance[8] = 1e-4

        if self._stop_event.is_set() or not rclpy.ok():
            return
        try:
            self._imu_pub.publish(msg)
            self._imu_count += 1
        except Exception:
            pass

    def _publish_joints(self, stamp_ns: int, yt: int, pt: int, yok: bool, pok: bool) -> None:
        if yok:
            self._last_yaw_rad = tick_to_rad(yt, self._yaw_zero_tick, self._yaw_sign)
        if pok:
            self._last_pitch_rad = tick_to_rad(pt, self._pitch_zero_tick, self._pitch_sign)

        msg = JointState()
        msg.header.stamp.sec = int(stamp_ns // 1_000_000_000)
        msg.header.stamp.nanosec = int(stamp_ns % 1_000_000_000)
        msg.name = [self._yaw_joint, self._pitch_joint]
        msg.position = [self._last_yaw_rad, self._last_pitch_rad]
        if self._stop_event.is_set() or not rclpy.ok():
            return
        try:
            self._joint_pub.publish(msg)
        except Exception:
            pass

    def safe_shutdown(self) -> None:
        """Park head servos smoothly at <= 0.50 rad/s before disabling torque."""
        self._stop_event.set()
        if hasattr(self, "_rx_thread") and self._rx_thread.is_alive():
            self._rx_thread.join(timeout=0.5)
        if self._torque_active and self._sts_present and self._ser is not None and self._ser.is_open:
            self.get_logger().info("Parking head servos smoothly before disabling torque...")
            park_spd = min(DEFAULT_SPEED_RAD_S, self._max_speed_rad_s)
            yaw_wps = cosine_waypoints(self._last_yaw_rad, self._park_yaw_rad, park_spd, dt=0.02)
            pitch_wps = cosine_waypoints(self._last_pitch_rad, self._park_pitch_rad, park_spd, dt=0.02)
            n_steps = max(len(yaw_wps), len(pitch_wps))
            spd_steps = max(1, int(round(park_spd * TICKS_PER_RAD)))
            for i in range(n_steps):
                y_rad = yaw_wps[min(i, len(yaw_wps) - 1)]
                p_rad = pitch_wps[min(i, len(pitch_wps) - 1)]
                yt = rad_to_tick(y_rad, self._yaw_zero_tick, self._yaw_sign)
                pt = rad_to_tick(p_rad, self._pitch_zero_tick, self._pitch_sign)
                self._send_line(f"C {yt} {pt} {spd_steps}")
                time.sleep(0.02)
            self._send_line("E 0")
            self._torque_active = False
            time.sleep(0.05)

        if self._ser is not None and self._ser.is_open:
            try:
                if self._auto_boot_repl:
                    with self._ser_lock:
                        self._ser.write(b"\x03\x02")  # stop RAM script, return to normal REPL
                        self._ser.flush()
            except Exception:
                pass
            self._ser.close()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = PicoHeadBridgeNode()

    def _handle_signal(_signum, _frame):
        raise KeyboardInterrupt()

    signal.signal(signal.SIGTERM, _handle_signal)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.safe_shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
