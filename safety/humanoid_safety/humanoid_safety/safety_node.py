#!/usr/bin/env python3
"""ROS 2 safety supervisor with a latched emergency-stop output."""
# Reset: ros2 service call /safety/reset std_srvs/srv/Trigger "{}"
from __future__ import annotations

import json
import math
import time
import os
import importlib
import threading
from pathlib import Path

from diagnostic_msgs.msg import DiagnosticArray
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy._rclpy_pybind11 import RCLError
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import BatteryState, Imu, JointState
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger

from .status_messages import SCHEMA_VERSION, render

from .checks import (
    BatteryVoltageCheck,
    CanLinkCheck,
    CanObservation,
    FallDetectionCheck,
    ImuFreshnessCheck,
    ImuObservation,
    ImuStuckCheck,
    JointObservation,
    JointPositionLimitCheck,
    JointVelocityLimitCheck,
    MotorFaultCheck,
    MotorFeedbackCheck,
    MotorObservation,
    MotorTemperatureCheck,
    MotorTorqueCheck,
    PowerObservation,
    SafetyCheck,
    SafetySupervisor,
    quaternion_to_roll_pitch,
)


class SafetyNode(Node):
    """Own the safety checks, latch, diagnostics, and estop signal."""

    def __init__(self, diagnostics_node=None) -> None:
        super().__init__("safety_node")
        status_node = diagnostics_node if diagnostics_node is not None else self
        # The periodic diagnostics timer may run on its own thread while a trip
        # or reset publishes from the supervisor thread.
        self._status_lock = threading.Lock()

        self.declare_parameter("imu_topic", "/imu/data_raw")
        self.declare_parameter("estop_topic", "/safety/estop")
        self.declare_parameter("status_topic", "/safety/status")
        self.declare_parameter("status_reliability", "reliable")
        # inline: this process renders and publishes /safety/status itself.
        # external: publish a compact snapshot for safety_diagnostics to render.
        self.declare_parameter("status_publisher", "inline")
        self.declare_parameter("state_topic", "/safety/supervisor_state")
        self.declare_parameter("evaluation_rate_hz", 100.0)
        self.declare_parameter("status_rate_hz", 1.0)
        self.declare_parameter("fall_detection_enabled", True)
        self.declare_parameter("fall_roll_deg", 40.0)
        self.declare_parameter("fall_pitch_deg", 40.0)
        self.declare_parameter("fall_confirm_samples", 3)
        self.declare_parameter("reset_roll_deg", 30.0)
        self.declare_parameter("reset_pitch_deg", 30.0)
        self.declare_parameter("fall_glitch_jump_deg", 20.0)
        self.declare_parameter("fall_glitch_max_gyro_rad_s", 0.5)
        self.declare_parameter("fall_glitch_max_samples", 10)
        self.declare_parameter("trip_on_imu_stuck", True)
        self.declare_parameter("imu_stuck_samples", 50)
        self.declare_parameter("trip_on_imu_timeout", True)
        self.declare_parameter("imu_timeout_s", 0.25)
        self.declare_parameter("imu_future_tolerance_s", 0.01)
        self.declare_parameter("startup_grace_s", 3.0)

        # Motor, joint, CAN and battery checks. All are off by default.
        self.declare_parameter("joint_states_topic", "/joint_states")
        self.declare_parameter("motor_telemetry_topic", "/motor_telemetry")
        self.declare_parameter("can_timing_topic", "/can_timing")
        self.declare_parameter("battery_topic", "/battery_state")
        self.declare_parameter("motor_config_file", "")
        self.declare_parameter("motor_temperature_enabled", False)
        self.declare_parameter("motor_max_temp_c", 80.0)
        self.declare_parameter("motor_reset_temp_c", 70.0)
        self.declare_parameter("motor_fault_enabled", False)
        self.declare_parameter("motor_torque_enabled", False)
        self.declare_parameter("motor_max_torque_nm", 60.0)
        self.declare_parameter("motor_torque_confirm_samples", 5)
        self.declare_parameter("motor_feedback_enabled", False)
        self.declare_parameter("motor_feedback_timeout_s", 0.25)
        self.declare_parameter("joint_position_enabled", False)
        self.declare_parameter("joint_position_margin_rad", 0.05)
        self.declare_parameter("joint_velocity_enabled", False)
        self.declare_parameter("joint_max_velocity_rad_s", 8.0)
        self.declare_parameter("joint_velocity_confirm_samples", 3)
        self.declare_parameter("can_link_enabled", False)
        self.declare_parameter("can_timeout_s", 3.0)
        self.declare_parameter("battery_enabled", False)
        self.declare_parameter("battery_min_voltage_v", 42.0)
        self.declare_parameter("battery_reset_voltage_v", 44.0)
        self.declare_parameter("battery_confirm_samples", 10)

        imu_topic = str(self.get_parameter("imu_topic").value)
        estop_topic = str(self.get_parameter("estop_topic").value)
        status_topic = str(self.get_parameter("status_topic").value)
        evaluation_rate_hz = float(self.get_parameter("evaluation_rate_hz").value)
        self._imu_timeout_s = float(self.get_parameter("imu_timeout_s").value)
        self._imu_future_tolerance_s = float(
            self.get_parameter("imu_future_tolerance_s").value
        )
        # Keep source validation bounded even when legacy timeout_s<=0 disables
        # the receipt watchdog; fall detection still requires current attitude.
        if self._imu_timeout_s <= 0.0:
            self._imu_timeout_s = 0.25
        self._last_imu_stamp_ns = None
        self._imu_received = 0
        self._imu_rejected_source = 0
        self._imu_rejected_orientation = 0
        started_at = self._now_seconds()

        checks: list[SafetyCheck] = []
        if bool(self.get_parameter("fall_detection_enabled").value):
            checks.append(
                FallDetectionCheck(
                    roll_limit_deg=float(self.get_parameter("fall_roll_deg").value),
                    pitch_limit_deg=float(self.get_parameter("fall_pitch_deg").value),
                    reset_roll_deg=float(self.get_parameter("reset_roll_deg").value),
                    reset_pitch_deg=float(self.get_parameter("reset_pitch_deg").value),
                    confirm_samples=int(
                        self.get_parameter("fall_confirm_samples").value
                    ),
                    glitch_jump_deg=float(
                        self.get_parameter("fall_glitch_jump_deg").value
                    ),
                    glitch_max_gyro_rad_s=float(
                        self.get_parameter("fall_glitch_max_gyro_rad_s").value
                    ),
                    glitch_max_samples=int(
                        self.get_parameter("fall_glitch_max_samples").value
                    ),
                )
            )
        checks.append(
            ImuFreshnessCheck(
                timeout_s=float(self.get_parameter("imu_timeout_s").value),
                startup_grace_s=float(
                    self.get_parameter("startup_grace_s").value
                ),
                started_at=started_at,
                enabled=bool(self.get_parameter("trip_on_imu_timeout").value),
            )
        )
        checks.append(
            ImuStuckCheck(
                stuck_samples=int(self.get_parameter("imu_stuck_samples").value),
                enabled=bool(self.get_parameter("trip_on_imu_stuck").value),
            )
        )
        checks.extend(self._build_hardware_checks(started_at))
        self.supervisor = SafetySupervisor(checks)

        estop_qos = QoSProfile(
            depth=2,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self._estop_pub = self.create_publisher(Bool, estop_topic, estop_qos)
        self._last_published_estop = None
        self._announced_healthy = False
        status_reliability = str(self.get_parameter("status_reliability").value)
        if status_reliability not in ("reliable", "best_effort"):
            raise ValueError("status_reliability must be reliable or best_effort")
        publisher_mode = str(self.get_parameter("status_publisher").value)
        if publisher_mode not in ("inline", "external"):
            raise ValueError("status_publisher must be inline or external")
        # external: this process only writes a compact JSON snapshot; a separate
        # process renders and publishes the DiagnosticArray. inline: unchanged.
        self._publish_external = publisher_mode == "external"
        if self._publish_external:
            self._status_pub = None
            self._state_pub = self.create_publisher(
                String, str(self.get_parameter("state_topic").value),
                QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
        else:
            self._state_pub = None
            # Diagnostics describe current health; emergency stops use their own
            # reliable, transient-local publisher regardless of this setting.
            status_qos = (QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT)
                          if status_reliability == "best_effort" else QoSProfile(depth=2))
            self._status_pub = status_node.create_publisher(
                DiagnosticArray, status_topic, status_qos)
        self._imu_sub = self.create_subscription(
            # Safety consumes current attitude, not a 200 ms history at 100 Hz.
            Imu, imu_topic, self._imu_callback, 2
        )
        # Only listen to streams that an enabled check uses.
        def uses(hook: str) -> bool:
            return any(getattr(type(check), hook) is not getattr(SafetyCheck, hook)
                       for check in checks)

        if uses("observe_joints"):
            self.create_subscription(
                JointState, str(self.get_parameter("joint_states_topic").value),
                self._joint_state_callback, 2)
        if uses("observe_motors"):
            self.create_subscription(
                String, str(self.get_parameter("motor_telemetry_topic").value),
                self._motor_telemetry_callback, 2)
        if uses("observe_can"):
            self.create_subscription(
                String, str(self.get_parameter("can_timing_topic").value),
                self._can_timing_callback, 2)
        if uses("observe_power"):
            self.create_subscription(
                BatteryState, str(self.get_parameter("battery_topic").value),
                self._battery_callback, 2)
        self._reset_srv = self.create_service(
            Trigger, "/safety/reset", self._reset_callback
        )

        period = 1.0 / max(1.0, evaluation_rate_hz)
        # A ROS-time timer would stop evaluating when /clock pauses. Both the
        # watchdog timer and receipt/reset/grace accounting use steady time.
        self._watchdog_clock = Clock(clock_type=ClockType.STEADY_TIME)
        self._timer = self.create_timer(
            period, self._evaluate, clock=self._watchdog_clock
        )
        status_rate = float(self.get_parameter("status_rate_hz").value)
        self._status_timer = status_node.create_timer(
            1.0 / max(1.0, status_rate), self._publish_status, clock=self._watchdog_clock)
        self._publish_estop()
        self.get_logger().info(
            f"Safety node started: imu={imu_topic}, estop={estop_topic}, "
            f"checks={[check.name for check in checks]}"
        )

    def _now_seconds(self) -> float:
        return time.monotonic()

    def _param(self, name: str):
        return self.get_parameter(name).value

    def _build_hardware_checks(self, started_at: float) -> list[SafetyCheck]:
        checks: list[SafetyCheck] = []
        grace = float(self._param("startup_grace_s"))
        needs_motor_config = any(self._param(name) for name in (
            "motor_torque_enabled", "motor_feedback_enabled", "joint_position_enabled"))
        motors = self._load_motor_config() if needs_motor_config else {}

        if self._param("motor_temperature_enabled"):
            checks.append(MotorTemperatureCheck(
                max_temp_c=float(self._param("motor_max_temp_c")),
                reset_temp_c=float(self._param("motor_reset_temp_c"))))
        if self._param("motor_fault_enabled"):
            checks.append(MotorFaultCheck())
        if self._param("motor_torque_enabled"):
            checks.append(MotorTorqueCheck(
                default_limit_nm=float(self._param("motor_max_torque_nm")),
                limits_nm={joint: cfg["max_torque_nm"] for joint, cfg in motors.items()
                           if cfg.get("max_torque_nm") is not None},
                confirm_samples=int(self._param("motor_torque_confirm_samples"))))
        if self._param("motor_feedback_enabled"):
            checks.append(MotorFeedbackCheck(
                expected_joints=list(motors),
                timeout_s=float(self._param("motor_feedback_timeout_s")),
                startup_grace_s=grace,
                started_at=started_at))
        if self._param("joint_position_enabled"):
            checks.append(JointPositionLimitCheck(
                limits_rad={joint: (cfg["min_position"], cfg["max_position"])
                            for joint, cfg in motors.items()
                            if cfg.get("min_position") is not None
                            and cfg.get("max_position") is not None},
                margin_rad=float(self._param("joint_position_margin_rad"))))
        if self._param("joint_velocity_enabled"):
            checks.append(JointVelocityLimitCheck(
                max_velocity_rad_s=float(self._param("joint_max_velocity_rad_s")),
                confirm_samples=int(self._param("joint_velocity_confirm_samples"))))
        if self._param("can_link_enabled"):
            checks.append(CanLinkCheck(
                timeout_s=float(self._param("can_timeout_s")),
                startup_grace_s=grace,
                started_at=started_at))
        if self._param("battery_enabled"):
            checks.append(BatteryVoltageCheck(
                min_voltage_v=float(self._param("battery_min_voltage_v")),
                reset_voltage_v=float(self._param("battery_reset_voltage_v")),
                confirm_samples=int(self._param("battery_confirm_samples"))))
        return checks

    def _load_motor_config(self) -> dict:
        """Return the motors: table from motor_control_hybrid's motors.yaml."""
        import yaml

        path = str(self._param("motor_config_file"))
        if not path:
            from ament_index_python.packages import get_package_share_directory
            path = str(Path(get_package_share_directory("motor_control_hybrid"))
                       / "config" / "motors.yaml")
        data = yaml.safe_load(Path(path).read_text()) or {}
        for node_config in data.values():
            motors = (node_config or {}).get("ros__parameters", {}).get("motors")
            if motors:
                return dict(motors)
        # Fail loudly: an enabled check with no joints would silently pass.
        raise ValueError(f"no motors table found in {path}")

    def _source_age_s(self, stamp) -> float:
        stamp_ns = stamp.sec * 1_000_000_000 + stamp.nanosec
        if stamp_ns <= 0:
            return 0.0
        return max(0.0, (self.get_clock().now().nanoseconds - stamp_ns) * 1.0e-9)

    def _joint_state_callback(self, msg: JointState) -> None:
        def by_name(values) -> dict:
            return {name: float(value) for name, value in zip(msg.name, values)}

        self.supervisor.observe(JointObservation(
            received_at=self._now_seconds(),
            positions=by_name(msg.position),
            velocities=by_name(msg.velocity),
            efforts=by_name(msg.effort),
            source_age_s=self._source_age_s(msg.header.stamp),
        ))

    def _motor_telemetry_callback(self, msg: String) -> None:
        # python_can_node publishes {"schema_version": 1, "motors": [{...}]}.
        try:
            motors = json.loads(msg.data)["motors"]
            temperatures = {m["joint_name"]: float(m.get("temperature_c", math.nan))
                            for m in motors}
            faults = {m["joint_name"]: int(m["fault_bits"])
                      for m in motors if "fault_bits" in m}
        except (ValueError, KeyError, TypeError) as exc:
            self.get_logger().warn(f"ignoring bad motor telemetry: {exc}",
                                   throttle_duration_sec=1.0)
            return
        self.supervisor.observe(MotorObservation(
            received_at=self._now_seconds(),
            temperatures_c=temperatures,
            fault_bits=faults,
        ))

    def _can_timing_callback(self, msg: String) -> None:
        try:
            payload = json.loads(msg.data)
            tx_errors = sum(int(iface.get("tx_errors", 0))
                            for iface in payload.get("interfaces", {}).values())
            transport_fault = bool(payload.get("transport_fault", False))
        except (ValueError, AttributeError, TypeError) as exc:
            self.get_logger().warn(f"ignoring bad CAN status: {exc}",
                                   throttle_duration_sec=1.0)
            return
        self.supervisor.observe(CanObservation(
            received_at=self._now_seconds(),
            transport_fault=transport_fault,
            tx_errors=tx_errors,
        ))

    def _battery_callback(self, msg: BatteryState) -> None:
        percentage = float(msg.percentage)
        self.supervisor.observe(PowerObservation(
            received_at=self._now_seconds(),
            voltage_v=float(msg.voltage),
            percentage=percentage if math.isfinite(percentage) else None,
        ))

    def _imu_callback(self, msg: Imu) -> None:
        # Source age is measured in the publisher's synchronized ROS epoch;
        # receipt age is measured independently on the host's steady clock.
        # Rejected packets never reach either safety check or renew freshness.
        self._imu_received += 1
        received_at = self._now_seconds()
        stamp_ns = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        source_age_s = (self.get_clock().now().nanoseconds - stamp_ns) * 1.0e-9
        if (stamp_ns <= 0
                or not 0 <= msg.header.stamp.nanosec < 1_000_000_000
                or source_age_s < -self._imu_future_tolerance_s
                or source_age_s > self._imu_timeout_s
                or (self._last_imu_stamp_ns is not None
                    and stamp_ns <= self._last_imu_stamp_ns)):
            self._imu_rejected_source += 1
            return
        self._last_imu_stamp_ns = stamp_ns
        orientation_unavailable = (
            len(msg.orientation_covariance) > 0
            and msg.orientation_covariance[0] < 0.0
        )
        roll, pitch, valid = quaternion_to_roll_pitch(
            msg.orientation.x,
            msg.orientation.y,
            msg.orientation.z,
            msg.orientation.w,
        )
        # A covariance[0] of -1 means the field is not reported (REP 145).
        gyro_unavailable = (
            len(msg.angular_velocity_covariance) > 0
            and msg.angular_velocity_covariance[0] < 0.0
        )
        accel_unavailable = (
            len(msg.linear_acceleration_covariance) > 0
            and msg.linear_acceleration_covariance[0] < 0.0
        )
        observation = ImuObservation(
            received_at=received_at,
            source_age_s=max(0.0, source_age_s),
            roll_rad=roll,
            pitch_rad=pitch,
            valid=valid and not orientation_unavailable,
            angular_velocity=None if gyro_unavailable else (
                msg.angular_velocity.x,
                msg.angular_velocity.y,
                msg.angular_velocity.z,
            ),
            linear_acceleration=None if accel_unavailable else (
                msg.linear_acceleration.x,
                msg.linear_acceleration.y,
                msg.linear_acceleration.z,
            ),
        )
        if not observation.valid:
            self._imu_rejected_orientation += 1
        self.supervisor.observe(observation)

    def _evaluate(self) -> None:
        newly_tripped = self.supervisor.evaluate(self._now_seconds())
        # Deliver the latch before potentially blocking diagnostic/log output.
        self._publish_estop()
        if newly_tripped:
            self._announced_healthy = False
            # Event-time diagnostics stay on this thread: the routine status
            # timer runs on its own thread and may be a period late.
            self._publish_status()
            self.get_logger().fatal(
                f"SAFETY ESTOP LATCHED: {self.supervisor.reason}"
            )
            return
        all_clear = (
            not self.supervisor.latched
            and bool(self.supervisor.results)
            and all(result.healthy and not result.active for result in self.supervisor.results)
        )
        if all_clear and not self._announced_healthy:
            self._announced_healthy = True
            # Emit the first clear snapshot immediately so control_core/mode_manager
            # need not wait an extra status period after IMU startup.
            self._publish_status()
        elif not all_clear:
            self._announced_healthy = False

    def _publish_estop(self) -> None:
        state = self.supervisor.latched
        if state == self._last_published_estop:
            return
        msg = Bool()
        msg.data = state
        try:
            self._estop_pub.publish(msg)
        except RCLError as error:
            self._estop_publish_failures = getattr(self, '_estop_publish_failures', 0) + 1
            self.get_logger().error(
                f'ESTOP publication failed; state remains pending, retrying next evaluation: {error}',
                throttle_duration_sec=5.0)
            return
        self._last_published_estop = state

    def _status_snapshot(self) -> dict:
        """Plain data the diagnostics renderer needs; also the external payload."""
        return dict(
            schema_version=SCHEMA_VERSION,
            latched=bool(self.supervisor.latched),
            reason=self.supervisor.reason,
            imu_received=self._imu_received,
            imu_rejected_source=self._imu_rejected_source,
            imu_rejected_orientation=self._imu_rejected_orientation,
            estop_publish_failures=getattr(self, '_estop_publish_failures', 0),
            checks=[dict(name=result.name, active=bool(result.active),
                         healthy=bool(result.healthy), clearable=bool(result.clearable),
                         reason=result.reason)
                    for result in self.supervisor.results],
        )

    def _publish_status(self) -> None:
        with self._status_lock:
            if self._publish_external:
                self._publish_state_locked()
            else:
                self._publish_status_unlocked()

    def _publish_state_locked(self) -> None:
        message = String(data=json.dumps(self._status_snapshot()))
        try:
            self._state_pub.publish(message)
        except RCLError as error:
            self.get_logger().error(f'Safety state publication failed: {error}',
                                    throttle_duration_sec=5.0)

    def _publish_status_unlocked(self) -> None:
        try:
            self._status_pub.publish(render(self._status_snapshot(),
                                            stamp=self.get_clock().now().to_msg()))
        except RCLError as error:
            self.get_logger().error(f'Safety diagnostics publication failed: {error}',
                                    throttle_duration_sec=5.0)

    def _reset_callback(
        self,
        request: Trigger.Request,
        response: Trigger.Response,
    ) -> Trigger.Response:
        del request
        success, message = self.supervisor.try_reset(self._now_seconds())
        response.success = success
        response.message = message
        if success:
            self.get_logger().warn(message)
        else:
            self.get_logger().error(message)
        self._publish_estop()
        self._publish_status()
        return response


def make_executor():
    """rclpy executor for this node's main loop.

    The default SingleThreadedExecutor rebuilds its wait set in Python on every
    wake-up; on the Jetson that costs about 1 ms per callback, with empty
    callbacks (evaluation/bt_jetson, round 7). rclpy.experimental.EventsExecutor
    dispatches from a native event queue at about a quarter of that.
    HUMANOID_ROS_EXECUTOR=single selects the SingleThreadedExecutor.
    """
    if os.environ.get('HUMANOID_ROS_EXECUTOR', 'events') != 'single':
        try:
            from rclpy.experimental import EventsExecutor
            return EventsExecutor()
        except ImportError:
            pass
    from rclpy.executors import SingleThreadedExecutor
    return SingleThreadedExecutor()


def main(args=None) -> None:
    rclpy.init(args=args)
    scheduler = os.environ.get('HUMANOID_THREAD_SCHEDULER', '')
    # Building and serialising a DiagnosticArray holds the GIL for the whole
    # native write. Sharing one executor with the IMU subscription puts that
    # write in the same queue as safety input, so a slow status publication can
    # delay IMU receipt past the freshness timeout. The routine status timer
    # therefore runs on its own node and thread; trip and reset still publish
    # immediately from the supervisor thread.
    diagnostics = Node('safety_status_worker', start_parameter_services=False,
                       enable_rosout=False, use_global_arguments=False)
    node = SafetyNode(diagnostics_node=diagnostics)
    executor = make_executor()
    executor.add_node(diagnostics)
    main_executor = make_executor()
    main_executor.add_node(node)

    def spin_diagnostics():
        if scheduler:
            importlib.import_module(scheduler).configure_current_thread('other')
        try:
            executor.spin()
        except ExternalShutdownException:
            pass

    worker = threading.Thread(target=spin_diagnostics, name='safety_status_worker', daemon=True)
    worker.start()
    try:
        main_executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            # Publish a final fail-closed state only while the ROS context is valid.
            if rclpy.ok():
                node.supervisor.latched = True
                if not node.supervisor.reason:
                    node.supervisor.reason = "safety node shutting down"
                node._publish_estop()
            executor.shutdown(timeout_sec=2.0)
            main_executor.shutdown(timeout_sec=2.0)
            worker.join(timeout=2.0)
            node.destroy_node()
            diagnostics.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
        except KeyboardInterrupt:
            # ros2 launch can deliver a second SIGINT while cleanup is in progress.
            pass


if __name__ == "__main__":
    main()
