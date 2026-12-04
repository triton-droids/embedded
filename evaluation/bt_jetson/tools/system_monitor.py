#!/usr/bin/env python3
"""Passive ROS 2 monitor for a behavior-tree system run; writes one JSON summary.

Subscribes only (never publishes) to the task, safety, mode, walking, vision,
motor and simulator topics, and records rates, state changes and faults
against both the wall clock and the ROS clock (simulated time when the run
uses /clock).

  python3 system_monitor.py --ros-args -p duration_s:=300.0 -p out:=summary.json \
      [-p use_sim_time:=true] [-p clock_source:=sim]
"""

import json
import math
import time
from collections import Counter, defaultdict

import rclpy
from diagnostic_msgs.msg import DiagnosticArray
from motor_control_interfaces.msg import MotorCommand
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import (DurabilityPolicy, QoSProfile, ReliabilityPolicy,
                       qos_profile_sensor_data)
from sensor_msgs.msg import Image, Imu, JointState
from std_msgs.msg import Bool, String

LATCHED = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.TRANSIENT_LOCAL)
LEVELS = {0: 'OK', 1: 'WARN', 2: 'ERROR', 3: 'STALE'}


def pct(xs, q):
    if not xs:
        return None
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(q * len(xs)))], 3)


class Monitor(Node):
    def __init__(self):
        super().__init__('bt_system_monitor')
        self.duration = float(self.declare_parameter(
            'duration_s', 300.0, ParameterDescriptor(dynamic_typing=True)).value)
        self.out = self.declare_parameter('out', 'summary.json').value
        self.fall_z = float(self.declare_parameter(
            'fall_base_z_m', 0.30, ParameterDescriptor(dynamic_typing=True)).value)
        self.wall0 = time.monotonic()
        self.ros0 = None
        self.rx = defaultdict(list)       # topic -> wall receipt times
        self.bt_state = Counter()
        self.bt_transitions = []
        self.bt_tick_us = []
        self.bt_ball_state = Counter()
        self.bt_kick_block = Counter()
        self.bt_prev = None
        self.bt_cmd_nonzero = 0
        self.bt_kick_requests = 0
        self.mode_seen = Counter()
        self.mode_transitions = []
        self.mode_prev = None
        self.safety_worst = 0
        self.safety_msgs = Counter()
        self.estop_true = 0
        self.estop_last = None
        self.walk_keys = set()
        self.walk_kicks_max = 0
        self.walk_faults = Counter()
        self.ball_wm = Counter()
        self.ball_state = Counter()
        self.sim_rtf = []
        self.sim_overruns = None
        self.sim_faults = Counter()
        self.sim_time_first = None
        self.sim_time_last = None
        self.base_z = []
        self.motor_cmd_modes = Counter()
        self.joint_names = None
        self.snap_n = 0
        self.policy_series = []
        self.walk_tilt = []
        self.walk_com_z = []
        self.walk_states = Counter()
        self.walk_standing = Counter()
        self.snap_reject = Counter()
        self.snap_ball_d = []
        self.snap_ball_goal = []
        self.snap_ball_speed = []
        self.snap_pos_std = []
        self.snap_samples = []

        def sub(msg_type, topic, cb=None, qos=10):
            def handler(msg, topic=topic):
                self.rx[topic].append(time.monotonic())
                if cb:
                    cb(msg)
            # Topics only counted are taken serialized (raw=True): no Python deserialization.
            return self.create_subscription(msg_type, topic, handler, qos, raw=cb is None)
        self._sub = sub

        # Low-rate topics (<= 20 Hz): the whole run.
        sub(String, '/task_bt/state', self.on_bt)
        sub(String, '/task_bt/tree_snapshot', self.on_snapshot)
        sub(String, '/mode_manager/state', self.on_mode, LATCHED)
        sub(DiagnosticArray, '/safety/status', self.on_safety, qos_profile_sensor_data)  # best effort
        sub(Bool, '/safety/estop', self.on_estop, LATCHED)
        sub(String, '/walk/status', self.on_walk)
        sub(String, '/policy/status', self.on_policy, qos_profile_sensor_data)  # published best effort
        sub(String, '/ball_chase/status', self.on_ball)
        sub(String, '/sim/status', self.on_sim)
        sub(String, '/walk/kick', self.on_kick)
        # High-rate topics (100-650 Hz) cost a Python executor a whole core: subscribe
        # them only in a short window in the middle of the run, for their rates.
        self.window_s = float(self.declare_parameter(
            'rate_window_s', 20.0, ParameterDescriptor(dynamic_typing=True)).value)
        self.window_at = self.duration * 0.5
        self.window = None          # (start, end, subscriptions)
        self.window_rates = {}
        # Steady clock, not the node's (simulated) clock: the simulation pauses its
        # clock on a safety estop, which would otherwise stop the run from ending.
        self.create_timer(1.0, self.check_done, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.get_logger().info(f'monitoring for {self.duration:.0f} s wall -> {self.out}')

    def ros_now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def t(self):
        return round(time.monotonic() - self.wall0, 2)

    def on_bt(self, msg):
        try:
            st = json.loads(msg.data)
        except ValueError:
            return
        hl = st.get('high_level_state', '?')
        self.bt_state[hl] += 1
        self.bt_ball_state[st.get('ball_state', '?')] += 1
        if hl == 'kick' or st.get('kick_block'):
            self.bt_kick_block[f"{hl}:{st.get('kick_block', '')}"] += 1
        if st.get('tick_us') is not None:
            self.bt_tick_us.append(float(st['tick_us']))
        if abs(st.get('vx', 0.0)) > 1e-4 or abs(st.get('wz', 0.0)) > 1e-4:
            self.bt_cmd_nonzero += 1
        key = (hl, st.get('active_node', ''))
        if key != self.bt_prev:
            if len(self.bt_transitions) < 400:
                self.bt_transitions.append([self.t(), hl, key[1], st.get('robot_mode'),
                                            st.get('ball_state')])
            self.bt_prev = key

    def on_snapshot(self, msg):
        self.snap_n += 1
        if self.snap_n % 10:        # parse 2 per second at 20 Hz
            return
        try:
            j = json.loads(msg.data)
        except ValueError:
            return
        obs, mem = j.get('obs', {}), j.get('memory', {})
        def xy(p):   # optPoint: {"x", "y"} or null
            return (p['x'], p['y']) if isinstance(p, dict) and 'x' in p else None
        ball, goal = xy(obs.get('ball_base_xy')), xy(obs.get('goal_base_xy'))
        d = math.hypot(*ball) if ball else None
        g = math.hypot(*goal) if goal else None
        self.snap_reject[mem.get('reject_reason') or ''] += 1
        if d is not None:
            self.snap_ball_d.append(d)
        if d is not None and g is not None:
            self.snap_ball_goal.append(math.hypot(goal[0] - ball[0], goal[1] - ball[1]))
        if obs.get('ball_speed') is not None:
            self.snap_ball_speed.append(obs['ball_speed'])
        if obs.get('ball_pos_std') is not None:
            self.snap_pos_std.append(obs['ball_pos_std'])
        if len(self.snap_samples) < 2000:
            self.snap_samples.append([self.t(), j.get('intent', {}).get('active_node'),
                                      None if ball is None else [round(ball[0], 3), round(ball[1], 3)],
                                      None if g is None else round(g, 2),
                                      obs.get('ball_speed'), obs.get('ball_pos_std'),
                                      mem.get('reject_reason')])

    def on_policy(self, msg):
        try:
            st = json.loads(msg.data)
        except ValueError:
            return
        if len(self.policy_series) < 3000:
            def stat(key):
                v = st.get(key) or {}
                return [round(v.get(k), 2) if isinstance(v.get(k), (int, float)) else None
                        for k in ('mean', 'p99', 'max')]
            # [t, state, fault, iterations, inference_ms mean/p99/max (last 60 s),
            #  tick_interval_ms mean/p99/max, callback overruns > 20 ms,
            #  skew_skips, joint phase error ms (None when the node lacks them)]
            phase = st.get('joint_phase_error_ms')
            self.policy_series.append([self.t(), st.get('state'), st.get('fault'),
                                       st.get('iterations'), stat('inference_ms'),
                                       stat('tick_interval_ms'), st.get('callback_overruns_20ms'),
                                       st.get('skew_skips'),
                                       round(phase, 2) if isinstance(phase, (int, float)) else None])

    def on_kick(self, msg):
        self.bt_kick_requests += 1

    def on_mode(self, msg):
        try:
            st = json.loads(msg.data)
        except ValueError:
            st = {'mode': msg.data}
        mode = f"{st.get('mode')}/{st.get('nav', '')}"
        self.mode_seen[mode] += 1
        if mode != self.mode_prev:
            self.mode_transitions.append([self.t(), mode])
            self.mode_prev = mode

    def on_safety(self, msg):
        for s in msg.status:
            lvl = int.from_bytes(s.level, 'little') if isinstance(s.level, bytes) else int(s.level)
            self.safety_worst = max(self.safety_worst, lvl)
            if lvl > 0:
                self.safety_msgs[f'{LEVELS.get(lvl, lvl)} {s.name}: {s.message}'[:160]] += 1

    def on_estop(self, msg):
        if msg.data:
            self.estop_true += 1
        if msg.data != self.estop_last:
            self.mode_transitions.append([self.t(), f'estop={msg.data}'])
            self.estop_last = msg.data

    def on_walk(self, msg):
        try:
            st = json.loads(msg.data)
        except ValueError:
            return
        self.walk_keys.update(st.keys())
        if isinstance(st.get('kicks'), int):
            self.walk_kicks_max = max(self.walk_kicks_max, st['kicks'])
        if isinstance(st.get('tilt'), (int, float)):
            self.walk_tilt.append(float(st['tilt']))
        if isinstance(st.get('com_z'), (int, float)):
            self.walk_com_z.append(float(st['com_z']))
        if st.get('state') is not None:
            self.walk_states[str(st['state'])] += 1
        if 'standing' in st:
            self.walk_standing[bool(st['standing'])] += 1
        for k in ('fault', 'error', 'fallen'):
            if st.get(k):
                self.walk_faults[f'{k}={st[k]}'] += 1

    def on_ball(self, msg):
        try:
            st = json.loads(msg.data)
        except ValueError:
            return
        wm = st.get('world_model') or {}
        # world_model.status is the tracker's peek(): COASTING between camera frames by
        # design; 'state' (tracking / coasting / none) is the chase plan's freshness.
        self.ball_wm[wm.get('status', 'none')] += 1
        self.ball_state[str(st.get('state'))] += 1

    def on_sim(self, msg):
        try:
            st = json.loads(msg.data)
        except ValueError:
            return
        t = st.get('sim_time_s')
        if t is not None:
            self.sim_time_first = t if self.sim_time_first is None else self.sim_time_first
            self.sim_time_last = t
        if st.get('real_time_factor'):
            self.sim_rtf.append(float(st['real_time_factor']))
        self.sim_overruns = st.get('physics_overruns', self.sim_overruns)
        if st.get('control_fault'):
            self.sim_faults[str(st['control_fault'])[:120]] += 1
        if st.get('estop_active'):
            self.sim_faults['estop_active'] += 1

    def on_odom(self, msg):
        self.base_z.append(msg.pose.pose.position.z)

    def on_joints(self, msg):
        if self.joint_names is None:
            self.joint_names = list(msg.name)

    def on_motor_cmd(self, msg):
        for m in msg.mode:
            self.motor_cmd_modes[int(m)] += 1

    def check_done(self):
        if self.ros0 is None and self.ros_now() > 0:
            self.ros0 = self.ros_now()
        el = time.monotonic() - self.wall0
        if self.window is None and el >= self.window_at:
            subs = [self._sub(t, n, None, qos_profile_sensor_data) for t, n in (
                (JointState, '/joint_states'), (MotorCommand, '/motor_commands'),
                (Imu, '/imu/data_raw'), (Odometry, '/sim/ground_truth/odom'),
                (Image, '/camera/camera/color/image_raw'),
                (Image, '/camera/camera/aligned_depth_to_color/image_raw'))]
            self.window = [time.monotonic(), None, subs]
        elif self.window and self.window[1] is None and el >= self.window_at + self.window_s:
            self.window[1] = time.monotonic()
            for sub in self.window[2]:
                self.destroy_subscription(sub)
            span = self.window[1] - self.window[0]
            for topic in ('/joint_states', '/motor_commands', '/imu/data_raw',
                          '/sim/ground_truth/odom', '/camera/camera/color/image_raw',
                          '/camera/camera/aligned_depth_to_color/image_raw'):
                ts = [x for x in self.rx.pop(topic, []) if x >= self.window[0] + 1.0]
                gaps = [b - a for a, b in zip(ts, ts[1:])]
                self.window_rates[topic] = {
                    'wall_hz': round(len(ts) / (span - 1.0), 2),
                    'max_gap_wall_s': round(max(gaps), 3) if gaps else None}
        if time.monotonic() - self.wall0 >= self.duration:
            self.write()
            raise SystemExit(0)

    def write(self):
        wall = time.monotonic() - self.wall0
        ros_span = (self.ros_now() - self.ros0) if self.ros0 else None
        rates = {}
        for topic, ts in sorted(self.rx.items()):
            gaps = [b - a for a, b in zip(ts, ts[1:])]
            rates[topic] = {
                'msgs': len(ts),
                'wall_hz': round(len(ts) / wall, 2),
                'ros_hz': round(len(ts) / ros_span, 2) if ros_span else None,
                'max_gap_wall_s': round(max(gaps), 3) if gaps else None,
            }
        total = sum(self.bt_state.values()) or 1
        fallen = None
        if self.base_z:
            z0 = pct(self.base_z, 0.5)
            fallen = {'base_z_median_m': z0, 'base_z_min_m': round(min(self.base_z), 3),
                      'fell': min(self.base_z) < self.fall_z}
        summary = {
            'wall_s': round(wall, 1),
            'ros_clock_s': round(ros_span, 1) if ros_span else None,
            'sim': {'sim_time_s': [self.sim_time_first, self.sim_time_last],
                    'rtf_median': pct(self.sim_rtf, 0.5), 'rtf_min': pct(self.sim_rtf, 0.0),
                    'physics_overruns': self.sim_overruns, 'faults': dict(self.sim_faults)},
            'base': fallen,
            'bt': {'state_share': {k: round(v / total, 3) for k, v in self.bt_state.most_common()},
                   'ball_state_share': {k: round(v / total, 3)
                                        for k, v in self.bt_ball_state.most_common()},
                   'tick_us': {'median': pct(self.bt_tick_us, 0.5), 'p99': pct(self.bt_tick_us, 0.99),
                               'max': pct(self.bt_tick_us, 1.0)},
                   'cmd_nonzero_share': round(self.bt_cmd_nonzero / total, 3),
                   'kick_requests_msgs': self.bt_kick_requests,
                   'kick_block': dict(self.bt_kick_block.most_common(20)),
                   'transitions_count': len(self.bt_transitions),
                   'transitions': self.bt_transitions},
            'walk': {'keys': sorted(self.walk_keys), 'kicks': self.walk_kicks_max,
                     'faults': dict(self.walk_faults), 'states': dict(self.walk_states),
                     'standing': {str(k): v for k, v in self.walk_standing.items()},
                     'tilt_rad': {'median': pct(self.walk_tilt, 0.5), 'max': pct(self.walk_tilt, 1.0)},
                     'com_z_m': {'median': pct(self.walk_com_z, 0.5), 'min': pct(self.walk_com_z, 0.0)}},
            'mode': {'seen': dict(self.mode_seen), 'transitions': self.mode_transitions},
            'safety': {'worst_level': LEVELS.get(self.safety_worst, self.safety_worst),
                       'estop_true_msgs': self.estop_true,
                       'non_ok': dict(self.safety_msgs.most_common(20))},
            'ball_world_model': dict(self.ball_wm),
            'ball_chase_state': dict(self.ball_state),
            'motor_command_modes': {str(k): v for k, v in self.motor_cmd_modes.items()},
            'joints': self.joint_names,
            'rates': rates,
            'policy_status': self.policy_series,
            'rates_window': {'start_wall_s': round(self.window_at, 1), 'length_s': self.window_s,
                             'note': 'subscribed only in this window; first second dropped',
                             'topics': self.window_rates},
            'bt_snapshot': {
                'samples': len(self.snap_samples),
                'reject_reason': dict(self.snap_reject.most_common()),
                'ball_dist_m': {'min': pct(self.snap_ball_d, 0.0), 'median': pct(self.snap_ball_d, 0.5)},
                'ball_to_goal_m': {'min': pct(self.snap_ball_goal, 0.0),
                                   'median': pct(self.snap_ball_goal, 0.5)},
                'ball_speed': {'median': pct(self.snap_ball_speed, 0.5),
                               'p10': pct(self.snap_ball_speed, 0.1)},
                'ball_pos_std': {'median': pct(self.snap_pos_std, 0.5),
                                 'p10': pct(self.snap_pos_std, 0.1)},
                'series': self.snap_samples},
        }
        with open(self.out, 'w') as f:
            json.dump(summary, f, indent=1)
        self.get_logger().info(f'wrote {self.out}')


def main():
    rclpy.init()
    node = Monitor()
    try:
        rclpy.spin(node)
    except (SystemExit, KeyboardInterrupt):
        pass
    finally:
        try:
            node.write()
        except Exception:  # noqa: BLE001
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
