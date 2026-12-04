#!/usr/bin/env python3
"""Measure what rclpy's executor costs on its own, next to a running stack.

  python3 executor_overhead.py --seconds 30 --out overhead.json

Runs one variant after another in this process. Each variant is a node with
mode_manager's subscriptions and timers (the same topics, QoS and rates) whose
callbacks do nothing but count. Its CPU time is then the cost of receiving,
deserialising and dispatching those messages in rclpy, i.e. the floor for any
Python node with that interface.

Variants:
  mm_single  mode_manager's interface, SingleThreadedExecutor (what rclpy.spin uses)
  mm_events  the same, rclpy.experimental.EventsExecutor
  imu_single only /imu/data_raw (200 Hz), SingleThreadedExecutor
  imu_events only /imu/data_raw, EventsExecutor
  quiet_single  mode_manager's interface minus /imu/data_raw, SingleThreadedExecutor
"""
import argparse
import json
import time

import rclpy
from diagnostic_msgs.msg import DiagnosticArray
from geometry_msgs.msg import TwistStamped
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Bool, String

LATCHED = QoSProfile(depth=2, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
BEST_EFFORT = QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT)


def build(name, imu=True, others=True):
    node = Node(name)
    counts = {}

    def counter(topic):
        counts[topic] = 0

        def cb(*_msg):  # subscriptions pass the message, timers nothing
            counts[topic] += 1
        return cb
    if imu:
        node.create_subscription(Imu, '/imu/data_raw', counter('/imu/data_raw'), qos_profile_sensor_data)
    if others:
        node.create_subscription(Bool, '/safety/estop', counter('/safety/estop'), LATCHED)
        node.create_subscription(DiagnosticArray, '/safety/status', counter('/safety/status'), BEST_EFFORT)
        node.create_subscription(JointState, '/joint_states', counter('/joint_states'), qos_profile_sensor_data)
        node.create_subscription(String, '/policy/status', counter('/policy/status'), BEST_EFFORT)
        node.create_subscription(String, '/mode_manager/state', counter('/mode_manager/state'), 10)
        node.create_subscription(Bool, '/safety/fall_warning', counter('/safety/fall_warning'), LATCHED)
        node.create_subscription(TwistStamped, '/cmd_vel', counter('/cmd_vel'), BEST_EFFORT)
        node.create_subscription(String, '/localization/status', counter('/localization/status'), 10)
        node.create_subscription(String, '/mode_manager/request', counter('/mode_manager/request'), 10)
        node.create_timer(0.02, counter('timer_50hz'))
        node.create_timer(0.2, counter('timer_5hz'))
    return node, counts


def run(variant, seconds):
    events = variant.endswith('_events')
    imu = not variant.startswith('quiet')
    others = not variant.startswith('imu')
    node, counts = build(f'overhead_{variant}', imu=imu, others=others)
    if events:
        from rclpy.experimental import EventsExecutor
        executor = EventsExecutor()
    else:
        executor = SingleThreadedExecutor()
    executor.add_node(node)
    warm = time.monotonic() + 3.0
    while time.monotonic() < warm:
        executor.spin_once(timeout_sec=0.1)
    for k in counts:
        counts[k] = 0
    t0, c0 = time.monotonic(), time.process_time()
    end = t0 + seconds
    while time.monotonic() < end:
        executor.spin_once(timeout_sec=0.1)
    wall, cpu = time.monotonic() - t0, time.process_time() - c0
    executor.shutdown()
    node.destroy_node()
    msgs = sum(v for k, v in counts.items() if not k.startswith('timer'))
    wakes = sum(counts.values())
    return {'variant': variant, 'wall_s': round(wall, 2), 'cpu_pct_of_core': round(100 * cpu / wall, 1),
            'callbacks_per_s': round(wakes / wall, 1), 'messages_per_s': round(msgs / wall, 1),
            'cpu_us_per_callback': round(1e6 * cpu / max(wakes, 1), 1),
            'rates': {k: round(v / wall, 1) for k, v in counts.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seconds', type=float, default=30.0)
    ap.add_argument('--out', default='executor_overhead.json')
    ap.add_argument('--variants', default='mm_single,mm_events,imu_single,imu_events,quiet_single')
    args = ap.parse_args()
    rclpy.init()
    results = []
    for variant in args.variants.split(','):
        results.append(run(variant, args.seconds))
        print(json.dumps(results[-1]), flush=True)
    json.dump(results, open(args.out, 'w'), indent=1)
    rclpy.shutdown()


if __name__ == '__main__':
    main()
