#!/usr/bin/env python3
"""Record message timing during start-up, for the start-up lockup diagnosis.

  python3 startup_trace.py --ros-args -p duration_s:=20.0 -p out:=trace.csv

One CSV row per message: host monotonic receipt, topic, header stamp age at
receipt (ms, ROS clock), number of joints. Topics: /joint_states (CAN backend),
/imu/data_raw, /motor_commands (cpp_control -> CAN; modes and valid_until - now), /policy/desired_motor_subset
/policy/status (state and skew_skips only) and
/control_core/abstract_command_status (cpp_control lifecycle stage and message).
"""
import csv
import json
import time

import rclpy
from motor_control_interfaces.msg import MotorCommand
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rcl_interfaces.msg import ParameterDescriptor
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import String


class Trace(Node):
    def __init__(self):
        super().__init__('startup_trace')
        self.declare_parameter('duration_s', 20.0, ParameterDescriptor(dynamic_typing=True))
        self.declare_parameter('out', 'startup_trace.csv')
        self.end = time.monotonic() + float(self.get_parameter('duration_s').value)
        self.file = open(str(self.get_parameter('out').value), 'w', newline='')
        self.csv = csv.writer(self.file)
        self.csv.writerow(['t_mono', 'topic', 'stamp_age_ms', 'n', 'extra'])
        be = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(JointState, '/joint_states', lambda m: self.row('/joint_states', m, len(m.name)), 10)
        self.create_subscription(Imu, '/imu/data_raw', lambda m: self.row('/imu/data_raw', m, 1), be)
        self.create_subscription(MotorCommand, '/motor_commands',
                                 lambda m: self.row('/motor_commands', m, len(m.joint_name),
                                                    ','.join(str(x) for x in sorted(set(m.mode)))
                                                    + f'|ttl_ms={self.ttl_ms(m):.1f}'), 10)
        self.create_subscription(MotorCommand, '/policy/desired_motor_subset',
                                 lambda m: self.row('/policy/desired_motor_subset', m, len(m.joint_name)), be)
        self.create_subscription(String, '/policy/status', self.on_status, be)
        try:  # cpp_control's enable/disable lifecycle (stage and message)
            from motor_control_interfaces.msg import AbstractCommandStatus as ActionStatus
            self.create_subscription(
                ActionStatus, '/control_core/abstract_command_status', self.on_action,
                QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE,
                           durability=DurabilityPolicy.TRANSIENT_LOCAL))
        except ImportError:
            pass
        self.create_timer(0.5, self.check_end)

    def row(self, topic, msg, n, extra=''):
        now_ros = self.get_clock().now().nanoseconds * 1e-9
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self.csv.writerow([f'{time.monotonic():.6f}', topic, f'{(now_ros - stamp) * 1000:.2f}', n, extra])

    def ttl_ms(self, msg):
        """valid_until - now at receipt (ms); the CAN backend rejects <= 0."""
        expiry = msg.valid_until.sec + msg.valid_until.nanosec * 1e-9
        return (expiry - self.get_clock().now().nanoseconds * 1e-9) * 1000 if expiry else float('nan')

    def on_status(self, msg):
        try:
            st = json.loads(msg.data)
        except ValueError:
            return
        self.csv.writerow([f'{time.monotonic():.6f}', '/policy/status', '', st.get('iterations'),
                           f"{st.get('state')}|skew_skips={st.get('skew_skips')}"])

    def on_action(self, msg):
        self.csv.writerow([f'{time.monotonic():.6f}', '/control_core/abstract_command_status', '', msg.stage,
                           f'{msg.request_id}|{msg.message}'.replace(',', ';')])

    def check_end(self):
        if time.monotonic() > self.end:
            self.file.close()
            raise SystemExit


def main():
    rclpy.init()
    node = Trace()
    try:
        rclpy.spin(node)
    except SystemExit:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
