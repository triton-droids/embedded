#!/usr/bin/env python3
"""Closed-loop kinematic stand-in for every input task_bt_node reads.

Replaces the vision pipeline, locomotion status publisher, mode
manager and humanoid_safety with a 2D model, so the behavior tree can be
exercised (and its CPU cost measured) on the robot computer without the
rest of the stack.

Publishes                    (what normally publishes it)
  /safety/estop       Bool   latched   humanoid_safety
  /mode_manager/state String latched   humanoid_mode_manager  {"mode","nav"}
  /walk/status        String 50 Hz     /walk/status publisher (none on this branch) {"standing","kick","kicks"}
  /ball_chase/status  String 30 Hz     ball_chase world model {"world_model":{...}}
  /ball_chase/goal    PoseStamped 1 Hz ball_chase planner
  TF world -> base_footprint  50 Hz    localization

Consumes the tree's outputs
  /task_bt/cmd_vel      TwistStamped  integrated into the robot pose
  /task_bt/head_yaw_rad Float32       points the camera field of view
  /walk/kick            String        starts a kick (run the tree with publish_walk_kick:=true)
  /task_bt/state        String        logged; summarised at the end

The scenario injects the faults the tree must handle: e-stop, mode
manager in damp, localization hold, mode-manager silence, detection
dropout and the ball being moved (kidnapped) while the robot looks at it.
"""

import json
import math
import random
import statistics
import time
from collections import Counter, defaultdict

import rclpy
from geometry_msgs.msg import PoseStamped, TransformStamped, TwistStamped
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool, Float32, String
from tf2_ros import TransformBroadcaster

LATCHED = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.TRANSIENT_LOCAL)

# (start_s, end_s, event)  -- times relative to scenario start
MATCH_EVENTS = [
    (20.0, 23.0, 'estop'),
    (35.0, 38.0, 'mode_damp'),
    (50.0, 53.0, 'nav_hold'),
    (65.0, 69.0, 'mode_silent'),
    (80.0, 82.0, 'vision_dropout'),
    (95.0, 95.1, 'kidnap_ball'),
]


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


class BtInputSim(Node):
    def __init__(self):
        super().__init__('bt_input_sim')
        p = self.declare_parameter
        self.duration = p('duration_s', 120.0).value
        self.scenario = p('scenario', 'match').value  # match | nominal
        self.seed = p('seed', 1).value
        self.fov = math.radians(p('camera_hfov_deg', 87.0).value)
        self.max_range = p('detect_range_m', 6.0).value
        self.goal_xy = (p('goal_x_m', 0.0).value, p('goal_y_m', 4.5).value)
        self.summary_path = p('summary_json', '').value
        self.rng = random.Random(self.seed)

        # world state (world frame, metres / radians)
        self.rx, self.ry, self.ryaw = 0.0, 0.0, math.pi / 2
        self.vx_act, self.wz_act = 0.0, 0.0
        self.cmd_vx, self.cmd_wz = 0.0, 0.0
        self.head_yaw = 0.0
        self.bx = p('ball_x_m', 0.6).value
        self.by = p('ball_y_m', 2.6).value
        self.bvx, self.bvy = 0.0, 0.0
        self.kick_until = None
        self.kick_foot = ''
        self.kicks = 0
        self.goals = 0
        self.last_seen = None
        self.last_est = None

        self.t0 = time.monotonic()
        self.last_step = self.t0

        self.estop_pub = self.create_publisher(Bool, '/safety/estop', LATCHED)
        self.mode_pub = self.create_publisher(String, '/mode_manager/state', LATCHED)
        self.walk_pub = self.create_publisher(String, '/walk/status', 5)
        self.ball_pub = self.create_publisher(String, '/ball_chase/status', 5)
        self.goal_pub = self.create_publisher(PoseStamped, '/ball_chase/goal', 2)
        self.tf = TransformBroadcaster(self)

        self.create_subscription(TwistStamped, '/task_bt/cmd_vel', self.on_cmd, 2)
        self.create_subscription(Float32, '/task_bt/head_yaw_rad', self.on_head, 2)
        self.create_subscription(String, '/walk/kick', self.on_kick, 2)
        self.create_subscription(String, '/task_bt/state', self.on_state, 10)

        self.last_estop = None
        self.last_mode = None
        self.state_count = Counter()
        self.transitions = []
        self.prev_state = None
        self.tick_us = []
        self.state_rx = []
        self.event_log = []
        self.response = defaultdict(list)  # event -> seconds until tree reacted

        self.create_timer(1 / 50, self.step)
        self.create_timer(1 / 30, self.pub_ball)
        self.create_timer(1 / 5, self.pub_mode)
        self.create_timer(1.0, self.pub_goal)
        self.get_logger().info(
            f'bt_input_sim: scenario={self.scenario} duration={self.duration:.0f}s')

    # ---------------- helpers
    def t(self):
        return time.monotonic() - self.t0

    def active(self, name):
        if self.scenario != 'match':
            return False
        now = self.t()
        return any(s <= now < e and n == name for s, e, n in MATCH_EVENTS)

    # ---------------- tree outputs
    def on_cmd(self, msg):
        self.cmd_vx = max(-0.3, min(0.3, msg.twist.linear.x))
        self.cmd_wz = max(-1.0, min(1.0, msg.twist.angular.z))

    def on_head(self, msg):
        self.head_yaw = max(-1.2, min(1.2, float(msg.data)))

    def on_kick(self, msg):
        if self.kick_until is not None:
            return
        self.kick_foot = msg.data
        self.kick_until = self.t() + 0.8
        self.event_log.append((round(self.t(), 2), f'kick request {msg.data}'))

    def on_state(self, msg):
        try:
            st = json.loads(msg.data)
        except ValueError:
            return
        hl = st.get('high_level_state', '?')
        self.state_count[hl] += 1
        self.state_rx.append(time.monotonic())
        if st.get('tick_us') is not None:
            self.tick_us.append(float(st['tick_us']))
        if hl != self.prev_state:
            self.transitions.append((round(self.t(), 2), hl, st.get('active_node', '')))
            self.prev_state = hl
        # reaction time to safety events: first 'safety' state after start
        for s, e, n in MATCH_EVENTS if self.scenario == 'match' else []:
            if n in ('estop', 'mode_damp') and s <= self.t() < e and hl == 'safety' \
                    and not self.response[n]:
                self.response[n].append(round(self.t() - s, 3))
            if n == 'nav_hold' and s <= self.t() < e and \
                    st.get('active_node') == 'HoldAndScanFeatures' and not self.response[n]:
                self.response[n].append(round(self.t() - s, 3))

    # ---------------- world model
    def step(self):
        now_m = time.monotonic()
        dt = now_m - self.last_step
        self.last_step = now_m
        now = self.t()
        if now >= self.duration:
            self.finish()
            return

        moving_allowed = not (self.active('estop') or self.active('mode_damp')) \
            and self.kick_until is None
        tvx = self.cmd_vx if moving_allowed else 0.0
        twz = self.cmd_wz if moving_allowed else 0.0
        a = min(1.0, dt / 0.25)  # first-order lag of the walking controller
        self.vx_act += a * (tvx - self.vx_act)
        self.wz_act += a * (twz - self.wz_act)
        self.ryaw = wrap(self.ryaw + self.wz_act * dt)
        self.rx += self.vx_act * math.cos(self.ryaw) * dt
        self.ry += self.vx_act * math.sin(self.ryaw) * dt

        # kick: after 0.8 s the walking controller reports it done
        if self.kick_until is not None and now >= self.kick_until:
            dx, dy = self.bx - self.rx, self.by - self.ry
            fwd = dx * math.cos(self.ryaw) + dy * math.sin(self.ryaw)
            lat = -dx * math.sin(self.ryaw) + dy * math.cos(self.ryaw)
            if 0.05 < fwd < 0.45 and abs(lat) < 0.25:
                spd = 1.6
                self.bvx = spd * math.cos(self.ryaw)
                self.bvy = spd * math.sin(self.ryaw)
                self.event_log.append((round(now, 2), 'kick hit'))
            else:
                self.event_log.append((round(now, 2), f'kick miss fwd={fwd:.2f} lat={lat:.2f}'))
            self.kicks += 1
            self.kick_until = None
            self.kick_foot = ''

        # dribble: robot body pushes the ball
        dx, dy = self.bx - self.rx, self.by - self.ry
        d = math.hypot(dx, dy)
        if d < 0.18:
            push = max(self.vx_act, 0.05)
            self.bvx = push * dx / max(d, 1e-3) * 1.3
            self.bvy = push * dy / max(d, 1e-3) * 1.3
        self.bx += self.bvx * dt
        self.by += self.bvy * dt
        decay = math.exp(-1.2 * dt)  # rolling friction on artificial grass
        self.bvx *= decay
        self.bvy *= decay
        if math.hypot(self.bx - self.goal_xy[0], self.by - self.goal_xy[1]) < 0.4:
            self.goals += 1
            self.event_log.append((round(now, 2), 'GOAL, ball reset'))
            self.respawn_ball()

        if self.scenario == 'match' and self.active('kidnap_ball'):
            if not any(e[1] == 'ball kidnapped' for e in self.event_log):
                self.respawn_ball()
                self.event_log.append((round(now, 2), 'ball kidnapped'))

        # TF world -> base_footprint
        tf = TransformStamped()
        tf.header.stamp = self.get_clock().now().to_msg()
        tf.header.frame_id = 'world'
        tf.child_frame_id = 'base_footprint'
        tf.transform.translation.x = self.rx
        tf.transform.translation.y = self.ry
        tf.transform.rotation.z = math.sin(self.ryaw / 2)
        tf.transform.rotation.w = math.cos(self.ryaw / 2)
        self.tf.sendTransform(tf)

        estop = self.active('estop')
        if estop != self.last_estop:
            self.estop_pub.publish(Bool(data=estop))
            self.last_estop = estop

        walk = {'standing': self.kick_until is None and abs(self.vx_act) < 0.02
                and abs(self.wz_act) < 0.05,
                'kicks': self.kicks}
        if self.kick_until is not None:
            walk['kick'] = self.kick_foot
        self.walk_pub.publish(String(data=json.dumps(walk)))

    def respawn_ball(self):
        self.bx = self.rng.uniform(-2.5, 2.5)
        self.by = self.rng.uniform(-1.0, 3.0)
        self.bvx = self.bvy = 0.0

    def pub_mode(self):
        if self.active('mode_silent'):
            return
        mode = 'damp' if self.active('mode_damp') else (
            'kick' if self.kick_until is not None else 'walk')
        nav = 'hold' if self.active('nav_hold') else 'navigate'
        self.mode_pub.publish(String(data=json.dumps({'mode': mode, 'nav': nav})))

    def pub_ball(self):
        now = self.t()
        dx, dy = self.bx - self.rx, self.by - self.ry
        dist = math.hypot(dx, dy)
        bearing = wrap(math.atan2(dy, dx) - self.ryaw - self.head_yaw)
        visible = (dist < self.max_range and abs(bearing) < self.fov / 2
                   and not self.active('vision_dropout'))
        wm = {'frame_id': 'world'}
        if visible:
            std = 0.02 + 0.015 * dist
            ex = self.bx + self.rng.gauss(0, std)
            ey = self.by + self.rng.gauss(0, std)
            self.last_seen, self.last_est = now, (ex, ey)
            wm.update(status='tracking', position=[ex, ey, 0.0],
                      velocity=[self.bvx, self.bvy, 0.0], position_std_m=std)
        elif self.last_seen is not None and now - self.last_seen < 1.0:
            age = now - self.last_seen
            wm.update(status='coasting', position=[*self.last_est, 0.0],
                      velocity=[0.0, 0.0, 0.0], position_std_m=0.05 + 0.3 * age)
        else:
            wm.update(status='lost', position=None, velocity=None, position_std_m=None)
        self.ball_pub.publish(String(data=json.dumps({'world_model': wm})))

    def pub_goal(self):
        g = PoseStamped()
        g.header.stamp = self.get_clock().now().to_msg()
        g.header.frame_id = 'world'
        g.pose.position.x, g.pose.position.y = self.goal_xy
        g.pose.orientation.w = 1.0
        self.goal_pub.publish(g)

    # ---------------- report
    def finish(self):
        total = sum(self.state_count.values()) or 1
        gaps = [b - a for a, b in zip(self.state_rx, self.state_rx[1:])]
        tick = sorted(self.tick_us)

        def pct(xs, q):
            return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None

        summary = {
            'scenario': self.scenario,
            'duration_s': self.duration,
            'state_msgs': total,
            'state_rate_hz': round(total / self.duration, 2),
            'state_gap_max_ms': round(1000 * max(gaps), 1) if gaps else None,
            'time_share': {k: round(v / total, 3) for k, v in self.state_count.most_common()},
            'tick_us': {'median': pct(tick, 0.5), 'p99': pct(tick, 0.99),
                        'max': tick[-1] if tick else None,
                        'mean': round(statistics.fmean(tick), 1) if tick else None},
            'kicks': self.kicks,
            'goals': self.goals,
            'safety_reaction_s': dict(self.response),
            'transitions': self.transitions,
            'events': self.event_log,
        }
        text = json.dumps(summary, indent=1)
        print(text, flush=True)
        if self.summary_path:
            with open(self.summary_path, 'w') as f:
                f.write(text)
        raise SystemExit(0)


def main():
    rclpy.init()
    node = BtInputSim()
    try:
        rclpy.spin(node)
    except (SystemExit, KeyboardInterrupt):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
