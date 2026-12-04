#!/usr/bin/env python3
"""Stand-in for the body IMU (ESP32-S3 + BNO085) of a robot standing still.

Publishes sensor_msgs/Imu on /imu/data_raw at rate_hz: gravity on +z,
white noise and a constant gyro bias like the real board, identity
orientation. Optional /head/imu with the same model.
"""
import random

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu


class FakeImu(Node):
    def __init__(self):
        super().__init__('fake_imu')
        self.rate = float(self.declare_parameter('rate_hz', 200.0).value)
        self.frame = self.declare_parameter('frame_id', 'imu_link').value
        head = bool(self.declare_parameter('head_imu', True).value)
        self.rng = random.Random(7)
        # Reliable, like the micro-ROS IMU publisher: matches the safety node's
        # reliable subscription and every best-effort one.
        self.pubs = [self.create_publisher(Imu, '/imu/data_raw', 10)]
        if head:
            self.pubs.append(self.create_publisher(Imu, '/head/imu', 10))
        self.create_timer(1.0 / self.rate, self.tick)

    def tick(self):
        g = self.rng.gauss
        msg = Imu()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.frame
        msg.orientation.w = 1.0
        msg.angular_velocity.x = 0.002 + g(0, 0.003)
        msg.angular_velocity.y = -0.001 + g(0, 0.003)
        msg.angular_velocity.z = 0.003 + g(0, 0.003)
        msg.linear_acceleration.x = g(0, 0.02)
        msg.linear_acceleration.y = g(0, 0.02)
        msg.linear_acceleration.z = 9.81 + g(0, 0.02)
        for pub in self.pubs:
            pub.publish(msg)


def main():
    rclpy.init()
    node = FakeImu()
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
