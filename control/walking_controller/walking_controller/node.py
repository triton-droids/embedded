"""ROS wrapper of the model-based walking controller (LIPM MPC + TSID WBC).

Inputs (simulation ground truth): /joint_states, /sim/ground_truth/odom,
/sim/ground_truth/feet, /sim/status (gantry), /safety/estop.
Commands: /walk/step_length (std_msgs/Float64, m per step; 0 = step in place),
/walk/turn (std_msgs/Float64, rad per step, + = left; 0 = straight), or with
cmd_vel_topic set a geometry_msgs/TwistStamped velocity (linear.x m/s,
angular.z rad/s) converted per step; a stale velocity stops (step 0, turn 0).
With velocity input, a command that stays at rest (no step, almost no turn)
for cmd_vel_stand_after_s finishes the current step and stands in double
support instead of stepping in place; any motion command walks again.
Kick: /walk/kick (std_msgs/String, left_foot / right_foot) kicks with that
foot at its next swing (standing: after shifting onto the other foot); the
kick state is in /walk/status ('kick', 'kicks').
Output: MotorCommand (MODE_MOTION) on /walk/desired_motor_subset, forwarded
by cpp_control_node. Any fault sends DISABLE and latches; restart the node.
With fall_recovery (full body, simulation; see recovery.py) a fall instead starts the get-up MPC:
a controller fault after the gantry release (torso tilt) -> 'rise' -> 'straight' -> a new walking
controller from the standing robot (GaitController.start_from_stand), and again after the next fall.
Input, safety and estop faults still latch.
"""
from __future__ import annotations

from collections import deque
import json
from pathlib import Path
import threading
import time
import xml.etree.ElementTree as ET

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from rclpy._rclpy_pybind11 import RCLError
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64, String
from std_srvs.srv import Trigger

from motor_control_interfaces.msg import MotorCommand

from .gait import FAULT
from .stepping import SS
from .robot import FEET, RobotModel, load_limits
from .velocity import step_command
from .stepping import StepParams, SteppingController
from .wbc import WBCGains

MAX_STEP_M = 0.10  # largest step length validated offline (see README)
MAX_TURN_RAD = 0.15  # per step; design limit (docs/model_based_walking_design.md 4.2)


def stamp_ns(stamp) -> int:
    return stamp.sec * 10**9 + stamp.nanosec


def ordered(names, values, wanted) -> np.ndarray:
    index = {name: i for i, name in enumerate(names)}
    if any(n not in index for n in wanted) or len(values) != len(names):
        raise ValueError('Missing or malformed entries')
    return np.array([values[index[n]] for n in wanted], dtype=float)


def _mjcf_joint_limits(mjcf_path, names, limits):
    """Clip registry limits to the simulator MJCF joint ranges (joints without a range stay at 0)."""
    lo, hi = limits.lower.copy(), limits.upper.copy()
    if not mjcf_path or not Path(mjcf_path).is_file():
        return lo, hi
    ranges = {}
    for j in ET.parse(mjcf_path).getroot().iter('joint'):
        if 'name' in j.attrib:
            r = j.attrib.get('range')
            ranges[j.attrib['name']] = tuple(map(float, r.split())) if r else (0.0, 0.0)
    for i, name in enumerate(names):
        if name in ranges:
            j_lo, j_hi = ranges[name]
            if 'ankle' in name:
                lo[i], hi[i] = max(j_lo, lo[i]), min(j_hi, hi[i])
            else:
                lo[i], hi[i] = j_lo, j_hi
    return lo, hi


def _behaviour_now(node):
    """Seconds for behaviour timing: node (simulated) time with use_sim_time,
    else host monotonic time as before. Cycle compute time stays host time."""
    if getattr(node, '_sim_time', False):
        return node.get_clock().now().nanoseconds * 1e-9
    return time.monotonic()


class WalkingControllerNode(Node):
    def __init__(self):
        super().__init__('walking_controller')
        self._sim_time = bool(self.get_parameter('use_sim_time').value)
        defaults = {
            'urdf_path': '', 'motor_config_file': '',
            'output_topic': '/walk/desired_motor_subset',
            'control_rate_hz': 200.0, 'input_timeout_s': 0.1,
            # sim_autostart releases the gantry only while commands stay valid > 40 ms.
            'output_lifetime_s': 0.08,
            # A single slow cycle is harmless while the last command is valid.
            'max_cycle_s': 0.03,
            # Diagnostics: > 0 logs every cycle slower than this and every gap between
            # cycles longer than this (ms), with input ages (0 = off).
            'slow_log_ms': 0.0,
            'step_length_m': 0.0,
            # 'state': one cycle per physics sample, as soon as its odom, feet and
            # joint states have all arrived (lowest latency); 'timer': fixed-rate
            # timer as before.
            'trigger': 'state',
            # 'state' fallback: if no complete sample (odom, feet and joints with
            # one stamp) for this long, run once on the latest of each. Under
            # load joints and odom/feet arrived from alternating samples for
            # 50-85 ms, no cycle ran and the 80 ms commands expired (3 of 8
            # chase runs; design doc section 20). 0 = wait for a match.
            'trigger_fallback_s': 0.015,
            # Optional velocity input (e.g. /ball_chase/cmd_vel); '' = off.
            'cmd_vel_topic': '',
            'cmd_vel_timeout_s': 0.5,
            # Velocity input is capped below MAX_STEP_M: at the ROS chain's ~15 ms
            # latency 0.10 m steps fall offline after ~15 s, 0.08 m with a turn
            # falls at 20 ms; 0.06 m walks with +-0.12 rad turns at 15 and 20 ms.
            'cmd_vel_max_step_m': 0.06,
            # Turn cap for velocity input. Ball chase's heading loop (gain 1.5 rad/s
            # per rad, 0.5-1 s vision delay) limit-cycles at 0.15 rad/step: yaw swings
            # +-20 deg; at 0.08 rad/step ~6 deg (offline, same pursuit law).
            'cmd_vel_max_turn_rad': 0.08,
            # WBC contact task gain (TSID contact kp). At lift-off the stance
            # contact is pulled flat with it; 100 makes the single-support
            # force swing ~40-250 N (design doc section 17).
            'contact_kp': 100.0,
            # WBC torso orientation task. The defaults suit the 16 kg leg model. A heavy upper body (the
            # full-body robot, 32 kg) needs a stiffer one: the legs have no ankle roll, and with weight
            # 0.5 the QP moved the CoM sideways by leaning the torso (15-25 deg in ROS); 5 / 150 keeps it
            # within ~4 deg offline (sim.launch.py sets them for robot:=full_body*).
            # 'step' (walk / step in place) or 'squat' (both feet down: squat squat_depth_m lower
            # and stand up again, squat_cycles times, 0 = forever).
            'activity': 'step',
            'squat_depth_m': 0.07,
            'squat_cycles': 1,
            # Stance: start-up squat knee angle (rad) and torso back lean (rad, + = back). A straighter stance
            # (-0.3) leaning back 0.16 kept the hip pitch below 15 deg walking 0.04 m/step in ROS, for a robot
            # whose hip flexion is limited.
            'knee_rad': -0.9,
            'torso_pitch_rad': 0.0,
            'torso_kp': 50.0,
            'torso_weight': 0.5,
            # Turn first (velocity input): the step is full while |turn| <=
            # cmd_vel_turn_free_rad, 0 from cmd_vel_turn_stop_rad, linear in
            # between, so a large heading error is turned out in place. All
            # four chase falls came in the first approach with the full step
            # and the full turn together. 0.04 / 0.10: at the 0.08 turn cap the
            # step is a third (0.02 m); offline the worst sideways tilt fell from
            # 22 to 8.5 deg (design doc section 20). 0, 0: off.
            'cmd_vel_turn_free_rad': 0.04,
            'cmd_vel_turn_stop_rad': 0.10,
            # Stand still when the velocity command has been at rest this long
            # (step < cmd_vel_rest_step_m and |turn| < cmd_vel_rest_turn_rad per
            # step). Stepping in place drifted 3-6 mm/s forward in the ball chase,
            # which only walks forward, so it crept up to the ball. 0 = never
            # stand (step in place, the previous behaviour).
            'cmd_vel_stand_after_s': 1.0,
            # Torso tilt that counts as a fall (controller fault; with fall_recovery: start the get-up).
            'max_tilt_rad': 0.5,
            # Fall recovery (recovery.py): get up with a sampling MPC on the simulator's MJCF, then walk on.
            # Each plan takes ~0.8 s of CPU: run with sim_time:=true and real_time_factor ~0.03.
            'fall_recovery': False,
            'recovery_robot_xml': '', 'recovery_mesh_dir': '',
            'recovery_threads': 8, 'recovery_seed': 0,
            'recovery_straight_timeout_s': 6.0,
            # Get-up student policy (npz from tools/getup_bc.py) instead of the MPC: runs in real time, the
            # planner model only judges rise -> straight -> ready. '' = MPC.
            'recovery_policy': '',
            # Balance policy (tools/rl_train.py --task balance) for the straight phase instead of the MPC.
            'recovery_balance_policy': '',
            # RL walking policy (tools/rl_train.py --task walk) instead of the MPC + WBC stepping controller:
            # tracks cmd_vel (linear.x, linear.y, angular.z). '' = model-based walking.
            'walk_policy': '',
            # Gait-clock period (s) the walking policy was trained with (5-value command policies).
            'walk_policy_period': 0.7,
            # TEST ONLY (simulation): steady the base via /sim/assist during the straight phase (balance), off at
            # the hand-over to walking. Never available on hardware.
            'recovery_sim_assist': False,
            # Recovery phases the assist is on in (comma separated: rise, straight).
            'recovery_sim_assist_phases': 'straight',
            # Keep the assist on this long (s) after the hand-over to walking, then off (0 = off at once).
            'recovery_sim_assist_walk_s': 0.0,
            'cmd_vel_rest_step_m': 0.005,
            'cmd_vel_rest_turn_rad': 0.01,
            'walk_reset_service': '/walk/reset',
        }
        for key, value in defaults.items():
            self.declare_parameter(key, value)
        p = self.params = {key: self.get_parameter(key).value for key in defaults}
        urdf = p['urdf_path'] or str(Path(get_package_share_directory('humanoid_leg_description'))
                                     / 'urdf/human_offset_corrected.urdf')
        registry = p['motor_config_file'] or str(Path(get_package_share_directory('motor_control_hybrid'))
                                                 / 'config/motors.yaml')
        self.robot = RobotModel(urdf)
        self.names = self.robot.joint_names
        self.limits = limits = load_limits(registry, self.names)
        self.controller = self._make_controller(self._clamp(p['step_length_m']), 0.0)
        # Fall recovery: mode 'walk' (the walking controller) or the planner's 'rise' / 'straight'.
        self.mode, self.recoveries, self.recovery_events = 'walk', 0, deque(maxlen=20)
        self.planner = None
        self._planner_reset_lock = threading.Lock()
        if p['fall_recovery']:
            from .recovery import GetUpPlanner, RecoveryParams
            if not p['recovery_robot_xml']:
                raise ValueError('fall_recovery needs recovery_robot_xml (the simulator MJCF) and recovery_mesh_dir')
            self.planner = GetUpPlanner(
                p['recovery_robot_xml'], p['recovery_mesh_dir'], registry, self.names,
                self.controller.q_nominal, limits.torque,
                RecoveryParams(threads=int(p['recovery_threads']), seed=int(p['recovery_seed']),
                               straight_timeout_s=float(p['recovery_straight_timeout_s'])))
            self._plan_state, self._plan_event = None, threading.Event()
            self._handoff = False
            # RL policies per recovery phase (tools/rl_train.py): 'rise' = get-up, 'straight' = balance (the
            # hand-over to walking). A phase without a policy uses the MPC. The planner then only judges the
            # phase transitions (rise -> straight -> ready).
            from .getup_policy import GetUpPolicy
            self.phase_policies = {}
            for phase, key in (('rise', 'recovery_policy'), ('straight', 'recovery_balance_policy')):
                if p[key]:
                    policy = GetUpPolicy(p[key])
                    if policy.joint_names != list(self.names) or policy.command_dim:
                        raise ValueError(f'{key}: joint order differs from the controller or not a recovery policy')
                    self.phase_policies[phase] = policy
            self._policy_t0, self._policy_next, self._policy_q = 0.0, 0.0, None
            threading.Thread(target=self._plan_loop, name='recovery_planner', daemon=True).start()
            if hasattr(self.controller, 'set_velocity'):  # created before the planner: use its joint ranges
                self.controller.lo, self.controller.hi = self.planner.lo.copy(), self.planner.hi.copy()
        self.assist_pub, self.sim_assist = None, False
        self.assist_phases = {s.strip() for s in str(p['recovery_sim_assist_phases']).split(',') if s.strip()}
        if p['recovery_sim_assist']:
            self.assist_pub = self.create_publisher(Bool, '/sim/assist', 2)
            self.get_logger().warn('recovery_sim_assist: a TEST-ONLY simulator assist steadies the base during '
                                   f'{p["recovery_sim_assist_phases"]} (results with it are not the policy\'s own)')
        self.inputs, self.base_held, self.estop = {}, None, True
        self.started, self.fault, self.cycles = False, '', 0
        self._slow_log_last = None  # Start of the previous cycle (slow_log_ms gap).
        # Last 400 cycles (2 s) for /walk/status.
        self.cycle_ms, self.input_age_ms, self.joint_age_ms = (deque(maxlen=400) for _ in range(3))
        self._last_sample = None   # stamp of the last physics sample computed ('state')
        if p['activity'] not in ('step', 'squat'):
            raise ValueError("activity must be 'step' or 'squat'")
        if p['trigger'] not in ('state', 'timer'):
            raise ValueError("trigger must be 'state' or 'timer'")
        # Depth 1: a cycle always uses the newest sample, never a queued older one.
        sensors = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        stream = QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT)
        safety = QoSProfile(depth=2, reliability=ReliabilityPolicy.RELIABLE,
                            durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.output = self.create_publisher(MotorCommand, p['output_topic'], stream)
        self.status_pub = self.create_publisher(String, '/walk/status', 2)
        self.create_service(Trigger, p['walk_reset_service'], self._reset)
        # Stance foot at the start of each single-support phase (left_foot / right_foot), latched:
        # the swing foot clears the floor by only ~1 cm, so kinematics alone cannot tell (leg_odometry).
        self.stance_pub = self.create_publisher(
            String, '/walk/stance', QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                               durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self._published_stance = None
        self.create_subscription(JointState, '/joint_states', self._on_joints, sensors)
        self.create_subscription(Odometry, '/sim/ground_truth/odom', lambda m: self._store('odom', m), sensors)
        self.create_subscription(JointState, '/sim/ground_truth/feet', self._on_feet, sensors)
        self.create_subscription(String, '/sim/status', self._sim_status, 2)
        self.create_subscription(Bool, '/safety/estop', self._on_estop, safety)
        self.create_subscription(Float64, '/walk/step_length', self._on_step_length, 2)
        self.create_subscription(Float64, '/walk/turn', self._on_turn, 2)
        self.create_subscription(String, '/walk/kick', self._on_kick, 2)
        self.cmd_vel = None            # (step_length, turn, receipt monotonic)
        self._rest_since = None        # monotonic time the velocity command came to rest
        if p['cmd_vel_topic']:
            self.create_subscription(TwistStamped, p['cmd_vel_topic'], self._on_cmd_vel, 2)
            self.create_timer(0.1, self._check_cmd_vel)
        if p['trigger'] == 'timer':
            self.create_timer(1.0 / p['control_rate_hz'], self.tick)
        else:
            # Cycles run from _try_tick; this only catches inputs that stop arriving.
            self.create_timer(0.05, self._watchdog)
        self.create_timer(0.5, self._publish_status)
        self.get_logger().info(f'Model-based walking (MPC + WBC) → {p["output_topic"]}; '
                               'step length on /walk/step_length')

    def _policy_joint_limits(self):
        """Return (lower, upper) clipped to the simulator MJCF ranges when available."""
        planner = getattr(self, 'planner', None)
        if planner is not None:
            return planner.lo, planner.hi
        p = self.params
        mjcf = p.get('recovery_robot_xml') or ''
        if not mjcf and p.get('urdf_path'):
            candidate = Path(p['urdf_path']).resolve().parents[1] / 'mjcf' / 'full_body_sim.xml'
            if candidate.is_file():
                mjcf = str(candidate)
        return _mjcf_joint_limits(mjcf, self.names, self.limits)

    def _make_controller(self, step_length, turn):
        p = self.params
        if p['walk_policy']:
            from .policy_walk import PolicyWalkController
            from .recovery import KP
            kp = np.array([next(v for k, v in KP.items() if k in n) for n in self.names], float)
            # Clip targets to the simulator model's joint ranges, as in training (rl_env): the registry allows
            # e.g. +-3.14 rad shoulder pitch where the MJCF locks it at 0, and PD torque against a locked joint
            # yanks the torso.
            lower, upper = self._policy_joint_limits()
            controller = PolicyWalkController(p['walk_policy'], self.names, kp, 0.24 * np.sqrt(kp),
                                              lower, upper, float(p['max_tilt_rad']),
                                              period=float(p['walk_policy_period']))
            controller.set_velocity(*getattr(self, '_last_velocity', (0.0, 0.0, 0.0)))
            return controller
        controller = SteppingController(self.robot, self.limits.torque, StepParams(
            dt=1.0 / p['control_rate_hz'], step_length_m=step_length,
            activity=str(p['activity']), squat_depth_m=float(p['squat_depth_m']),
            squat_cycles=int(p['squat_cycles']), knee_rad=float(p['knee_rad']),
            max_tilt_rad=float(p['max_tilt_rad']),
            gains=WBCGains(com_kp_z=100.0, com_weight=10.0, contact_kp=float(p['contact_kp']),
                          torso_kp=float(p['torso_kp']), torso_weight=float(p['torso_weight']),
                          torso_pitch_rad=float(p['torso_pitch_rad']))))
        controller.p.turn_rad = turn
        return controller

    @staticmethod
    def _clamp(length):
        # Backward steps were not tested; 0 .. MAX_STEP_M only.
        return float(np.clip(length, 0.0, MAX_STEP_M))

    def _on_step_length(self, msg):
        if not np.isfinite(msg.data):
            return
        self.controller.p.step_length_m = self._clamp(msg.data)

    def step_period_s(self):
        return self.controller.p.t_ds + self.controller.p.t_ss

    def _on_cmd_vel(self, msg):
        v, w = msg.twist.linear.x, msg.twist.angular.z
        if not (np.isfinite(v) and np.isfinite(w)):
            return
        if hasattr(self.controller, 'set_velocity'):  # walk_policy: the policy takes the velocity directly
            vy = msg.twist.linear.y if np.isfinite(msg.twist.linear.y) else 0.0
            self._last_velocity = (v, w, vy)
            self.controller.set_velocity(v, w, vy)
        step, turn = step_command(
            v, w, self.step_period_s(), min(MAX_STEP_M, float(self.params['cmd_vel_max_step_m'])),
            min(MAX_TURN_RAD, float(self.params['cmd_vel_max_turn_rad'])),
            float(self.params['cmd_vel_turn_free_rad']), float(self.params['cmd_vel_turn_stop_rad']))
        self.cmd_vel = (step, turn, _behaviour_now(self))
        self.controller.p.step_length_m, self.controller.p.turn_rad = self.cmd_vel[:2]
        self._update_stand(step, turn)

    def _update_stand(self, step, turn):
        """Velocity input: stand after a while at rest, walk again on any motion."""
        p, c, now = self.params, self.controller, _behaviour_now(self)
        if float(p['cmd_vel_stand_after_s']) <= 0.0:
            return
        if step < float(p['cmd_vel_rest_step_m']) and abs(turn) < float(p['cmd_vel_rest_turn_rad']):
            if self._rest_since is None:
                self._rest_since = now
            elif now - self._rest_since >= float(p['cmd_vel_stand_after_s']) and not c.stop_requested:
                c.p.step_length_m = c.p.turn_rad = 0.0
                c.request_stop()
                self.get_logger().info('Velocity command at rest: finishing the step, then standing')
        else:
            self._rest_since = None
            if c.stop_requested:
                c.resume()
                self.get_logger().info('Velocity command: walking again')

    def _check_cmd_vel(self):
        """A velocity source that stops publishing stops the robot."""
        if self.cmd_vel is not None and _behaviour_now(self) - self.cmd_vel[2] > self.params['cmd_vel_timeout_s']:
            self.cmd_vel = None
            self.controller.p.step_length_m = self.controller.p.turn_rad = 0.0
            self._last_velocity = (0.0, 0.0, 0.0)
            if hasattr(self.controller, 'set_velocity'):
                self.controller.set_velocity(0.0, 0.0)
            self.get_logger().warn('cmd_vel stale: stopping')
        if self.cmd_vel is None:
            self._update_stand(0.0, 0.0)

    def _on_kick(self, msg):
        try:
            self.controller.request_kick(msg.data)
        except ValueError as exc:
            self.get_logger().warn(f'Kick ignored: {exc}')
            return
        self.get_logger().info(f'Kick requested: {msg.data}')

    def _on_turn(self, msg):
        if not np.isfinite(msg.data):
            return
        self.controller.p.turn_rad = float(np.clip(msg.data, -MAX_TURN_RAD, MAX_TURN_RAD))

    def _store(self, name, msg):
        self.inputs[name] = (msg, stamp_ns(msg.header.stamp), _behaviour_now(self))

    def _on_feet(self, msg):
        self._store('feet', msg)
        self._try_tick()

    def _on_joints(self, msg):
        self._store('joints', msg)
        self._try_tick()

    def _try_tick(self):
        """'state' trigger: one cycle per physics sample, once its odom, feet and
        joints (same header stamp) have all arrived, whichever arrives last.

        Samples whose messages never all match are skipped; after
        trigger_fallback_s without a complete sample one cycle runs on the
        latest message of each (mixed samples, at most one physics step apart
        in practice), then again only on a newer one. The watchdog catches
        inputs that stop arriving.
        """
        if self.params['trigger'] != 'state':
            return
        stamps = [self.inputs[k][1] for k in ('odom', 'feet', 'joints') if k in self.inputs]
        if len(stamps) != 3:
            return
        now = _behaviour_now(self)
        if stamps[0] == stamps[1] == stamps[2] != self._last_sample:
            self._last_sample = stamps[0]
        else:
            fallback = self.params.get('trigger_fallback_s', 0.0)
            newest = max(stamps)
            if not (fallback > 0 and now - getattr(self, '_last_tick_mono', now) > fallback
                    and newest != self._last_sample):
                return
            self._last_sample = newest
            self.mixed_ticks = getattr(self, 'mixed_ticks', 0) + 1
        self._last_tick_mono = now
        self.tick()

    def _stale(self, now_ns, now_mono):
        timeout = self.params['input_timeout_s']
        return [k for k, (_, stamp, received) in self.inputs.items()
                if (now_ns - stamp) * 1e-9 > timeout or now_mono - received > timeout]

    def _watchdog(self):
        if self.fault:
            self._send_disable()
            return
        if not self.started or self.estop:
            return
        missing = [k for k in ('joints', 'odom', 'feet') if k not in self.inputs]
        stale = missing or self._stale(self.get_clock().now().nanoseconds, _behaviour_now(self))
        if stale:
            self._fail(f'Stale inputs: {stale}')

    def _sim_status(self, msg):
        try:
            held = json.loads(msg.data).get('base_held')
        except (ValueError, TypeError, AttributeError):
            return
        if isinstance(held, bool):
            self.base_held = held
            self.started = self.started or not held

    def _on_estop(self, msg):
        self.estop = bool(msg.data)
        if self.estop and self.started:
            self._fail('Safety estop; restart the node after /sim/reset')

    def _reset(self, _request, response):
        if self.estop:
            response.success = False
            response.message = 'Cannot reset walking controller while /safety/estop is active'
            return response
        self._set_assist(False)
        with self._planner_reset_lock:
            self.fault = ''
            self.started = False
            self.mode = 'walk'
            self._handoff = False
            self._assist_off_at = None
            self.inputs.clear()
            self.cmd_vel = None
            self._rest_since = None
            self._last_sample = None
            self.controller = self._make_controller(self._clamp(self.params['step_length_m']), 0.0)
            if self.planner is not None:
                self._plan_state = None
                self._plan_event.clear()
                self.planner.reset('rise', self.get_clock().now().nanoseconds * 1e-9, None)
                for policy in self.phase_policies.values():
                    policy.reset()
                self._policy_q = None
        self._publish_status()
        response.success = True
        response.message = 'Walking controller fault cleared'
        return response

    def _fail(self, reason):
        self._set_assist(False)
        if self.fault:
            return
        self.fault = reason
        self.get_logger().error(reason)
        self._send_disable()

    def _send_disable(self):
        msg = MotorCommand()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.joint_name = list(self.names)
        msg.mode = [MotorCommand.MODE_DISABLE]
        try:
            self.output.publish(msg)
        except RCLError as error:
            self.get_logger().error(f'DISABLE publication failed: {error}', throttle_duration_sec=5.0)

    def tick(self):
        if self.fault:
            self._send_disable()
            return
        off_at = getattr(self, '_assist_off_at', None)
        if off_at is not None and self.get_clock().now().nanoseconds * 1e-9 >= off_at:
            self._assist_off_at = None
            self._set_assist(False)
        if self.estop or self.base_held is None or not all(k in self.inputs for k in ('joints', 'odom', 'feet')):
            return
        begin = time.monotonic()
        now_ns = self.get_clock().now().nanoseconds
        snapshot = dict(self.inputs)
        stale = self._stale(now_ns, begin)
        if stale:
            if self.started:
                self._fail(f'Stale inputs: {stale}')
            return
        try:
            joints, odom, feet = (snapshot[k][0] for k in ('joints', 'odom', 'feet'))
            pose, twist = odom.pose.pose, odom.twist.twist
            q, v = self.robot.state_from_sim(
                [pose.position.x, pose.position.y, pose.position.z],
                [pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w],
                [twist.linear.x, twist.linear.y, twist.linear.z],
                [twist.angular.x, twist.angular.y, twist.angular.z],
                ordered(joints.name, joints.position, self.names),
                ordered(joints.name, joints.velocity, self.names))
            forces = ordered(feet.name, feet.effort, list(FEET))
            self.input_age_ms.append((now_ns - snapshot['odom'][1]) * 1e-6)
            self.joint_age_ms.append((now_ns - snapshot['joints'][1]) * 1e-6)
        except ValueError as exc:
            self._fail(str(exc))
            return
        # Latency compensation (GaitParams.predict_s): the state is this old now.
        age_s = (now_ns - snapshot['odom'][1]) * 1e-9
        if self.planner is not None:
            measured = (snapshot['odom'][1] * 1e-9, pose, twist, joints, forces)
            if self.mode != 'walk' and self._handoff:
                self._handoff = False
                old = self.controller.p
                self.controller = self._make_controller(old.step_length_m, old.turn_rad)
                self.controller.start_from_stand(now_ns * 1e-9, q, v, forces)
                self._set_mode('walk', self.planner.ready_why)
            if self.mode != 'walk':
                self._recovery_tick(now_ns, measured, begin)
                return
        if hasattr(self.controller, 'measured'):  # walk_policy: IMU-like base state and encoders
            o, w = pose.orientation, twist.angular
            self.controller.measured = ([o.w, o.x, o.y, o.z], [w.x, w.y, w.z],
                                        ordered(joints.name, joints.position, self.names),
                                        ordered(joints.name, joints.velocity, self.names))
        command = self.controller.step(now_ns * 1e-9, q, v, forces, self.base_held, age_s=age_s)
        if command is None or self.controller.phase == FAULT:
            if self.planner is not None and self.started and not self.base_held:
                self._set_mode('rise', f'controller fault: {self.controller.fault}')
                self.planner.reset('rise', snapshot['odom'][1] * 1e-9, ordered(joints.name, joints.position, self.names))
                self._recovery_tick(now_ns, measured, begin)
                return
            self._fail(f'Controller fault: {self.controller.fault}')
            return
        self._publish_stance()
        cycle = time.monotonic() - begin
        self.cycle_ms.append(cycle * 1e3)
        slow_ms = float(self.params['slow_log_ms'])
        if slow_ms > 0.0:
            gap_ms = 0.0 if self._slow_log_last is None else (begin - self._slow_log_last) * 1e3
            if cycle * 1e3 > slow_ms or gap_ms > slow_ms:
                self.get_logger().warn(
                    f'Slow: cycle {cycle * 1e3:.1f} ms, gap {gap_ms:.1f} ms, input age '
                    f'{self.input_age_ms[-1]:.1f} ms, joint age {self.joint_age_ms[-1]:.1f} ms, '
                    f'phase {self.controller.phase}')
        self._slow_log_last = begin
        if cycle > self.params['max_cycle_s']:
            self._fail(f'Cycle took {cycle * 1e3:.1f} ms')
            return
        msg = MotorCommand()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.valid_until.sec, msg.valid_until.nanosec = divmod(
            now_ns + int(self.params['output_lifetime_s'] * 1e9), 10**9)
        msg.joint_name = list(self.names)
        msg.mode = [MotorCommand.MODE_MOTION] * len(self.names)
        msg.position, msg.velocity = command.q_ref.tolist(), command.dq_ref.tolist()
        msg.acceleration = [0.0] * len(self.names)
        msg.torque, msg.kp, msg.kd = command.tau_ff.tolist(), command.kp.tolist(), command.kd.tolist()
        try:
            self.output.publish(msg)
        except RCLError as error:
            self._fail(f'Command publication failed: {error}')
            return
        self.cycles += 1

    # ------------------------------------------------------------------ fall recovery
    def _set_mode(self, mode, why=''):
        t = self.get_clock().now().nanoseconds * 1e-9
        if self.planner is not None and mode in self.phase_policies and mode != self.mode:
            self.phase_policies[mode].reset()
            self._policy_t0, self._policy_next, self._policy_q = t, t, None
        self.mode = mode
        hold = float(self.params['recovery_sim_assist_walk_s'])
        if mode == 'walk' and self.sim_assist and hold > 0.0:
            self._assist_off_at = t + hold          # walking starts with the assist; tick() turns it off
        else:
            self._assist_off_at = None
            self._set_assist(mode in self.assist_phases)
        if mode == 'rise':
            self.recoveries += 1
        self.recovery_events.append((round(t, 2), mode, why))
        self.get_logger().warn(f'Fall recovery: -> {mode} at {t:.2f} s ({why})')

    def _set_assist(self, enabled):
        if self.assist_pub is None or enabled == self.sim_assist:
            return
        self.sim_assist = enabled
        try:
            self.assist_pub.publish(Bool(data=enabled))
        except RCLError:
            pass
        self.get_logger().warn(f'TEST ASSIST {"ON" if enabled else "OFF"}')

    def _recovery_tick(self, now_ns, measured, begin):
        """Hand the newest sample to the planner thread and command the current plan's targets."""
        self._plan_state = measured
        self._plan_event.set()
        policy = self.phase_policies.get(self.mode)
        if policy is not None:
            q_ref = self._policy_target(policy, now_ns * 1e-9, measured)
        else:
            q_ref = self.planner.target(now_ns * 1e-9)
        n = len(self.names)
        msg = MotorCommand()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.valid_until.sec, msg.valid_until.nanosec = divmod(
            now_ns + int(self.params['output_lifetime_s'] * 1e9), 10**9)
        msg.joint_name = list(self.names)
        msg.mode = [MotorCommand.MODE_MOTION] * n
        msg.position, msg.velocity, msg.acceleration = q_ref.tolist(), [0.0] * n, [0.0] * n
        msg.torque, msg.kp, msg.kd = [0.0] * n, self.planner.kp.tolist(), self.planner.kd.tolist()
        try:
            self.output.publish(msg)
        except RCLError as error:
            self._fail(f'Command publication failed: {error}')
            return
        self.cycle_ms.append((time.monotonic() - begin) * 1e3)
        self.cycles += 1

    def _policy_target(self, policy, t, measured):
        """Recovery policy at 50 Hz (as trained); the target is held between its ticks."""
        if self._policy_q is None or t + 1e-6 >= self._policy_next:
            from .getup_policy import CONTROL_DT, frame, quat_rotate_inverse
            _, pose, twist, joints, _ = measured
            o = pose.orientation
            quat = np.array([o.w, o.x, o.y, o.z])
            ang = quat_rotate_inverse(quat / np.linalg.norm(quat),
                                      [twist.angular.x, twist.angular.y, twist.angular.z])
            current = frame(ang, quat, ordered(joints.name, joints.position, self.names),
                            ordered(joints.name, joints.velocity, self.names), policy.q_nominal)
            _, q = policy.step(current, t - self._policy_t0)
            self._policy_q = np.clip(q, self.planner.lo, self.planner.hi)
            self._policy_next = max(self._policy_next + CONTROL_DT, t)
        return self._policy_q

    def _plan_loop(self):
        """Planner thread: one plan per newest sample while recovering (MuJoCo rollouts release the GIL)."""
        while rclpy.ok():
            if not self._plan_event.wait(0.5):
                continue
            self._plan_event.clear()
            try:
                with self._planner_reset_lock:
                    if self.mode == 'walk' or self.fault or self._plan_state is None:
                        continue
                    stamp, pose, twist, joints, forces = self._plan_state
                    joint_q = ordered(joints.name, joints.position, self.names)
                    self.planner.set_state(
                        [pose.position.x, pose.position.y, pose.position.z],
                        [pose.orientation.w, pose.orientation.x, pose.orientation.y, pose.orientation.z],
                        [twist.linear.x, twist.linear.y, twist.linear.z],
                        [twist.angular.x, twist.angular.y, twist.angular.z],
                        joint_q, ordered(joints.name, joints.velocity, self.names))
                    if self.mode in self.phase_policies:
                        transition = self.planner.check(stamp, forces)
                    else:
                        transition = self.planner.plan(stamp, forces)
            except Exception as error:  # noqa: BLE001 - report and stop the robot, never hang
                self._fail(f'Recovery planner failed: {error!r}')
                continue
            if self.mode == 'walk':
                continue
            if transition in ('rise', 'straight'):
                why = self.planner.ready_why if transition == 'straight' else 'lost the stand while straightening'
                self.planner.reset(transition, stamp, joint_q)
                self._set_mode(transition, why)
            elif transition == 'ready':
                self._handoff = True

    def _publish_stance(self):
        c = self.controller
        stance = getattr(c, 'stance', None) if getattr(c, 'gphase', None) == SS else None
        if stance is not None and stance != self._published_stance:
            self._published_stance = stance
            try:
                self.stance_pub.publish(String(data=stance))
            except RCLError:
                pass  # Diagnostic/odometry input only; the motor command path has its own checks.

    def _publish_status(self):
        c = self.controller
        def stats(values):
            a = np.array(values) if values else np.zeros(1)
            return {'mean': float(a.mean()), 'p99': float(np.percentile(a, 99)), 'max': float(a.max())}
        status = {'state': 'fault' if self.fault else c.phase, 'fault': self.fault,
                  'base_held': self.base_held, 'estop': self.estop, 'cycles': self.cycles,
                  'step_length_m': c.p.step_length_m, 'turn_rad': c.p.turn_rad, 'standing': bool(getattr(c, 'holding', False)),
                  'cmd_vel_active': self.cmd_vel is not None,
                  'contact_kp': float(self.params['contact_kp']),
                  'mixed_ticks': getattr(self, 'mixed_ticks', 0),
                  'heading_deg': float(np.degrees(getattr(c, 'heading', 0.0))),
                  'steps': getattr(c, 'steps', 0),
                  'trigger': self.params['trigger'], 'cycle_ms': stats(self.cycle_ms),
                  # Age of the odom / joint sample at cycle start (sample stamp -> now).
                  'input_age_ms': stats(self.input_age_ms), 'joint_age_ms': stats(self.joint_age_ms),
                  'predict_ms': 1e3 * getattr(c, 'horizon_s', 0.0),
                  'recovery': self.mode if self.planner is not None else 'off',
                  'recoveries': self.recoveries, 'recovery_events': list(self.recovery_events),
                  'sim_assist': self.sim_assist,
                  **{k: v for k, v in c.status.items() if k not in ('forces',)}}
        try:
            self.status_pub.publish(String(data=json.dumps(status, default=str)))
        except RCLError as error:
            self.get_logger().error(f'Status publication failed: {error}', throttle_duration_sec=5.0)


def main(args=None):
    import faulthandler, signal
    faulthandler.register(signal.SIGUSR1, all_threads=True)  # kill -USR1: thread stacks to stderr.
    rclpy.init(args=args)
    node = WalkingControllerNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
