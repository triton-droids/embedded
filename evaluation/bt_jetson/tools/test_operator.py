#!/usr/bin/env python3
"""The operator's two steps in the real-stack test, done through ROS.

1. ENABLE every motor through cpp_control_node's abstract command service
   (/control_core/submit_abstract_command), the call the safety Web console
   makes. Like a person at the console, the operator waits until the tracking
   policy has finished its IMU calibration (the stack is up; enabling during the
   start-up load lets cpp_control abort the enable on stale feedback), then
   watches /control_core/abstract_command_status for its request: COMPLETED
   means the enable is verified; FAILED/CANCELLED/REJECTED means it is retried.
2. Call /mode_manager/release through std_srvs/Trigger release_delay_s after
   ENABLE is verified. Retry at 2 Hz until the mode manager accepts the release.

wait_for_ready:=false and verify_enable:=false restore the first rounds'
behaviour (enable as soon as the service accepts, release 3 s after acceptance).
"""
import json
import time
import uuid

import rclpy
from motor_control_interfaces.msg import AbstractCommand, AbstractCommandStatus
from motor_control_interfaces.srv import SubmitAbstractCommand
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from std_srvs.srv import Trigger

NOT_READY = (None, 'calibrating')
GIVE_UP = (AbstractCommandStatus.FAILED, AbstractCommandStatus.CANCELLED, AbstractCommandStatus.REJECTED)


class Operator(Node):
    def __init__(self):
        super().__init__('test_operator')
        self.timeout = float(self.declare_parameter('timeout_s', 90.0).value)
        self.release_delay = float(self.declare_parameter('release_delay_s', 3.0).value)
        self.wait_for_ready = bool(self.declare_parameter('wait_for_ready', True).value)
        self.verify = bool(self.declare_parameter('verify_enable', True).value)
        self.client = self.create_client(SubmitAbstractCommand, '/control_core/submit_abstract_command')
        self.release_client = self.create_client(Trigger, '/mode_manager/release')
        self.release_pending = None
        self.released = False
        self.create_subscription(String, '/policy/status', self.on_policy, QoSProfile(
            depth=2, reliability=ReliabilityPolicy.BEST_EFFORT))
        self.create_subscription(AbstractCommandStatus, '/control_core/abstract_command_status',
                                 self.on_action, QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE,
                                                            durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.t0 = time.monotonic()
        self.policy_state = None
        self.request_id = None   # the accepted ENABLE being verified
        self.enabled_at = None   # when that ENABLE was verified (or accepted, verify_enable:=false)
        self.pending = None
        self.attempts = 0
        self.create_timer(1.0, self.try_enable)
        self.create_timer(0.5, self.release)

    def t(self):
        return round(time.monotonic() - self.t0, 2)

    def on_policy(self, msg):
        try:
            self.policy_state = json.loads(msg.data).get('state')
        except (ValueError, AttributeError):
            pass

    def try_enable(self):
        if self.enabled_at is not None or self.request_id is not None or self.pending is not None:
            return
        if time.monotonic() - self.t0 > self.timeout:
            self.get_logger().error('ENABLE not verified before timeout')
            return
        if self.wait_for_ready and self.policy_state in NOT_READY:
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
        self.attempts += 1
        self.pending = self.client.call_async(req)
        self.pending.add_done_callback(lambda f, rid=req.command.request_id: self.on_reply(f, rid))

    def on_reply(self, future, request_id):
        self.pending = None
        res = future.result()
        self.get_logger().info(f't={self.t()} ENABLE accepted={res.accepted} attempt={self.attempts} '
                               f'policy={self.policy_state} message={res.message!r}')
        if not res.accepted:
            return
        if self.verify:
            self.request_id = request_id
        else:
            self.enabled_at = time.monotonic()

    def on_action(self, msg):
        if self.request_id is None or msg.request_id != self.request_id:
            return
        if msg.stage == AbstractCommandStatus.COMPLETED:
            self.get_logger().info(f't={self.t()} ENABLE verified: {msg.message!r}')
            self.enabled_at = time.monotonic()
            self.request_id = None
        elif msg.stage in GIVE_UP:
            self.get_logger().warning(f't={self.t()} ENABLE stage={msg.stage}: {msg.message!r}; retrying')
            self.request_id = None

    def release(self):
        if self.released or self.release_pending is not None or self.enabled_at is None:
            return
        if time.monotonic() - self.enabled_at < self.release_delay:
            return
        if not self.release_client.service_is_ready():
            self.get_logger().info('waiting for /mode_manager/release')
            return
        self.release_pending = self.release_client.call_async(Trigger.Request())
        self.release_pending.add_done_callback(self.on_release)

    def on_release(self, future):
        self.release_pending = None
        response = future.result()
        if response.success:
            self.released = True
            self.get_logger().info(f't={self.t()} operator release accepted: {response.message!r}')
        else:
            self.get_logger().warning(f't={self.t()} operator release rejected: {response.message!r}; retrying')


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
