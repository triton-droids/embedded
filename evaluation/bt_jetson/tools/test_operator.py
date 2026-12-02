#!/usr/bin/env python3
"""The operator's two steps in the real-stack test, done through ROS.

1. ENABLE every motor through cpp_control_node's abstract command service
   (/control_core/submit_abstract_command), the call the safety Web console
   makes. Retried until accepted or timeout_s; each reply is logged.
2. Release the gantry: publish /sim/status {"base_held": false} at 2 Hz.
   sim.launch.py fixes the mode manager to gantry:=sim and the tracking policy
   to wait for that release; with no simulator this stands in for the operator.
"""
import json
import time
import uuid

import rclpy
from motor_control_interfaces.msg import AbstractCommand
from motor_control_interfaces.srv import SubmitAbstractCommand
from rclpy.node import Node
from std_msgs.msg import String


class Operator(Node):
    def __init__(self):
        super().__init__('test_operator')
        self.timeout = float(self.declare_parameter('timeout_s', 90.0).value)
        self.release_delay = float(self.declare_parameter('release_delay_s', 3.0).value)
        self.client = self.create_client(SubmitAbstractCommand, '/control_core/submit_abstract_command')
        self.status_pub = self.create_publisher(String, '/sim/status', 2)
        self.t0 = time.monotonic()
        self.enabled_at = None
        self.pending = None
        self.create_timer(1.0, self.try_enable)
        self.create_timer(0.5, self.release)

    def try_enable(self):
        if self.enabled_at is not None or self.pending is not None:
            return
        if time.monotonic() - self.t0 > self.timeout:
            self.get_logger().error('ENABLE not accepted before timeout')
            return
        if not self.client.service_is_ready():
            self.get_logger().info('waiting for /control_core/submit_abstract_command')
            return
        req = SubmitAbstractCommand.Request()
        now = self.get_clock().now()
        req.command.header.stamp = now.to_msg()
        req.command.valid_until = (now + rclpy.duration.Duration(seconds=1.0)).to_msg()
        req.command.request_id = f'bt-test-{uuid.uuid4().hex[:8]}'
        req.command.joint_name = '*'
        req.command.operation = AbstractCommand.ENABLE
        self.pending = self.client.call_async(req)
        self.pending.add_done_callback(self.on_reply)

    def on_reply(self, future):
        self.pending = None
        res = future.result()
        t = round(time.monotonic() - self.t0, 2)
        self.get_logger().info(f't={t} ENABLE accepted={res.accepted} message={res.message!r}')
        if res.accepted:
            self.enabled_at = time.monotonic()

    def release(self):
        if self.enabled_at is not None and time.monotonic() - self.enabled_at >= self.release_delay:
            self.status_pub.publish(String(data=json.dumps(
                {'base_held': False, 'operator_release': True})))


def main():
    rclpy.init()
    node = Operator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
