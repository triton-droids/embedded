"""ROS wrapper of the mode machine (machine.py). Safe dry_run by default.

Inputs
  /safety/estop                         std_msgs/Bool (reliable, transient local)
  /safety/status                        diagnostic_msgs/DiagnosticArray, 'humanoid_safety/supervisor'
  /joint_states                         sensor_msgs/JointState (freshness only)
  /imu/data_raw                         sensor_msgs/Imu (tilt, |gyro|)
  controller_status_topic               std_msgs/String JSON (/walk/status or /policy/status)
  /safety/fall_warning                  std_msgs/Bool (learned fall predictor; optional)
  cmd_vel_in_topic                      geometry_msgs/TwistStamped (task layer, e.g. /ball_chase/cmd_vel)
  /control_core/abstract_command_status motor_control_interfaces/AbstractCommandStatus
  /localization/status                  std_msgs/String JSON (VIO health -> nav sub-mode)
  /mode_manager/request                 std_msgs/String: enable, disable, reset, release,
                                        kick_left, kick_right, squat
Services
  /mode_manager/{enable,disable,reset,release}   std_srvs/Trigger (same as the requests)
Outputs
  /mode_manager/state                   std_msgs/String JSON (latched): mode, reason, history, ...
  cmd_vel_out_topic                     TwistStamped, the task velocity passed on only while
                                        motion is allowed (gate_cmd_vel); else a zero command
  /walk/kick                            std_msgs/String
  /control_core/submit_abstract_command ENABLE / DISABLE / HOME
  /safety/reset                         std_srvs/Trigger
  /policy/switch_model                  SwitchPolicyModel (only where the interface is built)
  /control_core/select_source             SelectControlSource
  /control_core/damp                      DampControl
  walk_reset_service                      std_srvs/Trigger
  localization_reset_service              std_srvs/Trigger

With controller 'platform' (Booster K1/T1) the inputs are /platform/status, /safety/estop,
/safety/status and cmd_vel only, the extra requests are 'stop', 'damping' and 'prepare', and the outputs are
/platform/mode_request (std_msgs/String, for action_mux_node) and /walk/kick.

With dry_run (the default) the node computes and publishes the mode but executes no action
that reaches the motors or other nodes' state: every action is logged and listed in the
state JSON. With dry_run false, actions are dispatched through the ROS interfaces above.
"""
from __future__ import annotations

from collections import deque
import json
import os
import math
import time
import uuid

import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.duration import Duration
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus
from geometry_msgs.msg import TwistStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger

try:  # Triton control_core interfaces; optional on non-Triton builds (e.g. Booster dry-run).
    from motor_control_interfaces.msg import AbstractCommand, AbstractCommandStatus
    from motor_control_interfaces.srv import SubmitAbstractCommand
except ImportError:  # pragma: no cover - absent on non-Triton platform builds
    AbstractCommand = AbstractCommandStatus = SubmitAbstractCommand = None

try:  # SwitchPolicyModel; absent where motor_control_interfaces predates the model switch.
    from motor_control_interfaces.srv import SwitchPolicyModel
except ImportError:  # pragma: no cover - depends on the built interfaces
    SwitchPolicyModel = None

try:  # Safe source-tree fallback until generated interfaces have been built.
    from motor_control_interfaces.srv import DampControl, SelectControlSource
except ImportError:  # pragma: no cover - depends on the built interfaces
    DampControl = SelectControlSource = None

try:  # PlatformStatus: controller 'platform' only.
    from platform_interfaces.msg import PlatformStatus
except ImportError:  # pragma: no cover - depends on the built interfaces
    PlatformStatus = None

from ..core.actions import (Damp, Kick, RequestPlatformMode, ResetController, ResetLocalization, ResetSafety, SelectSource,
                      SubmitCommand, SwitchModel)
from ..core.machine import MachineParams, ModeMachine
from ..core.observation import (Observation, PlatformObservation, parse_controller_status,
                          parse_localization_status, tilt_from_quaternion)

OPERATIONS = ({'enable': AbstractCommand.ENABLE, 'disable': AbstractCommand.DISABLE,
               'home': AbstractCommand.HOME, 'cancel': AbstractCommand.CANCEL,
               'reset': AbstractCommand.RESET} if AbstractCommand is not None else {})
STAGES = ({AbstractCommandStatus.IDLE: 'idle', AbstractCommandStatus.DECELERATING: 'decelerating',
           AbstractCommandStatus.SETTLING: 'settling', AbstractCommandStatus.WAITING_BACKEND: 'waiting_backend',
           AbstractCommandStatus.WAITING_REBIND: 'waiting_rebind', AbstractCommandStatus.RESUMING: 'resuming',
           AbstractCommandStatus.COMPLETED: 'completed', AbstractCommandStatus.FAILED: 'failed',
           AbstractCommandStatus.CANCELLED: 'cancelled', AbstractCommandStatus.REJECTED: 'rejected'}
          if AbstractCommandStatus is not None else {})
PLATFORM_STATES = ({getattr(PlatformStatus, 'STATE_' + name.upper()): name for name in (
    'unknown', 'damping', 'prepare', 'stand', 'walk', 'kick', 'falling', 'fallen', 'getup', 'fault',
    'estop')} if PlatformStatus is not None else {})
SUPERVISOR = 'humanoid_safety/supervisor'
ENABLE_PRECONDITION_REFUSAL = 'Enable requires fresh complete feedback, healthy released safety and no active operation'
ENABLE_RETRY_PERIOD_S = 0.2
LATCHED = QoSProfile(depth=2, reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.TRANSIENT_LOCAL)
BEST_EFFORT = QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT)


def _level(level) -> int:
    """A diagnostic level as an int: rclpy gives both the field and the constants as bytes."""
    return level[0] if isinstance(level, (bytes, bytearray)) else int(level)


ERROR, WARN = _level(DiagnosticStatus.ERROR), _level(DiagnosticStatus.WARN)


class ModeManagerNode(Node):
    def __init__(self) -> None:
        super().__init__('mode_manager')
        defaults = MachineParams()
        machine_params = {name: getattr(defaults, name) for name in vars(defaults)}
        for name, value in machine_params.items():
            if name not in ('external_enable', 'wait_disable_before_enable'):
                self.declare_parameter(name, value)
        node_params = {
            'dry_run': True,
            'rate_hz': 50.0,
            'controller_status_topic': '',      # Empty: /walk/status or /policy/status by controller.
            'joint_timeout_s': 0.2,
            'imu_timeout_s': 0.2,
            'status_timeout_s': 3.0,            # /walk/status is 2 Hz, /policy/status 1 Hz.
            'cmd_vel_timeout_s': 0.5,
            'cmd_vel_deadband': 1e-3,
            'cmd_vel_in_topic': '/ball_chase/cmd_vel',
            'cmd_vel_out_topic': '/mode_manager/cmd_vel',
            'gate_cmd_vel': False,
            'walk_reset_service': '/walk/reset',
            'localization_reset_service': '/localization/reset',
            'platform_status_topic': '/platform/status',         # Controller 'platform' only.
            'platform_mode_request_topic': '/platform/mode_request',
            'platform_timeout_s': 1.0,
        }
        for name, value in node_params.items():
            self.declare_parameter(name, value)
        get = lambda name: self.get_parameter(name).value  # noqa: E731
        # external_enable: default true in dry run, where this node enables nothing itself.
        self.declare_parameter('external_enable', bool(get('dry_run')))
        self.declare_parameter('wait_disable_before_enable', not bool(get('dry_run')))
        self.machine = ModeMachine(MachineParams(**{n: get(n) for n in machine_params}),
                                   request_prefix='mode_manager_' + uuid.uuid4().hex[:8])
        self.dry_run = bool(get('dry_run'))
        self.cfg = {n: get(n) for n in node_params}
        self.on_platform = self.machine.p.controller == 'platform'
        if self.on_platform and PlatformStatus is None:
            raise RuntimeError("controller 'platform' needs platform_interfaces: build it first")
        status_topic = self.cfg['platform_status_topic'] if self.on_platform else self.cfg['controller_status_topic'] or (
            '/walk/status' if self.machine.p.controller == 'walk' else '/policy/status')

        # Latest inputs: value plus receipt time on the host's steady clock.
        self.estop = None
        self.supervisor = (None, '', False)
        self.supervisor_at = self.platform_at = None
        self.platform = None
        self.joints_at = self.imu_at = self.status_at = self.cmd_vel_at = None
        self.tilt = self.angular_speed = None
        self.controller = None
        self.fall_warning = False
        self.cmd_vel = None
        self.command_stages = {}
        self.localization = None
        self.executed = deque(maxlen=30)
        self._enable_retry_timer = None

        self.create_subscription(Bool, '/safety/estop', self._on_estop, LATCHED)
        self.create_subscription(DiagnosticArray, '/safety/status', self._on_supervisor, BEST_EFFORT)
        if self.on_platform:  # Its status covers balance and falls: no 500 Hz IMU here.
            self.create_subscription(PlatformStatus, status_topic, self._on_platform, BEST_EFFORT)
        else:
            self.create_subscription(JointState, '/joint_states', self._on_joints, qos_profile_sensor_data)
            self.create_subscription(Imu, '/imu/data_raw', self._on_imu, qos_profile_sensor_data)
            self.create_subscription(String, status_topic, self._on_controller, BEST_EFFORT)
        self.create_subscription(Bool, '/safety/fall_warning', self._on_fall_warning, LATCHED)
        self.create_subscription(TwistStamped, self.cfg['cmd_vel_in_topic'], self._on_cmd_vel, BEST_EFFORT)
        if AbstractCommandStatus is not None and not self.on_platform:
            self.create_subscription(AbstractCommandStatus, '/control_core/abstract_command_status',
                                     self._on_command_status, LATCHED)
        self.create_subscription(String, '/localization/status', self._on_localization, 10)
        self.create_subscription(String, '/mode_manager/request', self._on_request, 10)
        for name in ('enable', 'disable', 'reset', 'stop' if self.on_platform else 'release'):
            self.create_service(Trigger, f'/mode_manager/{name}',
                                lambda req, res, name=name: self._on_trigger(name, res))

        self.state_pub = self.create_publisher(String, '/mode_manager/state', LATCHED)
        self.kick_pub = self.create_publisher(String, '/walk/kick', 10)
        self.platform_mode_pub = (self.create_publisher(String, self.cfg['platform_mode_request_topic'], 2)
                                  if self.on_platform else None)
        self.cmd_vel_pub = (self.create_publisher(TwistStamped, self.cfg['cmd_vel_out_topic'], 2)
                            if self.cfg['gate_cmd_vel'] else None)
        self.command_client = (self.create_client(SubmitAbstractCommand, '/control_core/submit_abstract_command')
                               if SubmitAbstractCommand is not None else None)
        self.safety_reset_client = self.create_client(Trigger, '/safety/reset')
        self.walk_reset_client = self.create_client(Trigger, self.cfg['walk_reset_service'])
        self.localization_reset_client = self.create_client(Trigger, self.cfg['localization_reset_service'])
        self.select_source_client = (self.create_client(SelectControlSource, '/control_core/select_source')
                                     if SelectControlSource is not None else None)
        self.damp_client = (self.create_client(DampControl, '/control_core/damp')
                            if DampControl is not None else None)
        self.switch_client = (self.create_client(SwitchPolicyModel, '/policy/switch_model')
                              if SwitchPolicyModel is not None else None)

        # Steady timers: ROS-time ones stand still when the system clock is set back.
        self._steady = Clock(clock_type=ClockType.STEADY_TIME)
        self.create_timer(1.0 / float(self.cfg['rate_hz']), self._tick, clock=self._steady)
        self.create_timer(0.2, self._publish_state, clock=self._steady)
        self.get_logger().warn(
            f'Mode manager ({"DRY RUN: no actions executed" if self.dry_run else "LIVE"}), '
            f'controller {self.machine.p.controller}, status {status_topic}')

    # ------------------------------------------------------------------ inputs
    def _now(self) -> float:
        # Host time: when NTP sets the wall clock, inputs must neither look stale nor stay fresh.
        return time.monotonic()

    def _on_estop(self, msg):
        self.estop = bool(msg.data)

    def _on_supervisor(self, msg):
        for status in msg.status:
            if status.name == SUPERVISOR:
                # ERROR: latched (the estop follows); WARN: a check initializing or unhealthy.
                level = _level(status.level)
                self.supervisor_at = self._now()
                self.supervisor = (level != ERROR, status.message,
                                   level == WARN)

    def _on_platform(self, msg):
        self.platform = PlatformObservation(
            state=PLATFORM_STATES.get(msg.state, 'unknown'), fallen=bool(msg.fallen),
            ready=bool(msg.ready_for_commands), fault=msg.fault_reason)
        self.platform_at = self._now()

    def _on_joints(self, msg):
        self.joints_at = self._now()

    def _on_imu(self, msg):
        q, w = msg.orientation, msg.angular_velocity
        if msg.orientation_covariance[0] >= 0:
            self.tilt = tilt_from_quaternion(q.x, q.y, q.z, q.w)
        speed = math.sqrt(w.x * w.x + w.y * w.y + w.z * w.z)
        self.angular_speed = speed if math.isfinite(speed) else None
        self.imu_at = self._now()

    def _on_controller(self, msg):
        status = parse_controller_status(msg.data)
        if status is not None:
            self.controller, self.status_at = status, self._now()

    def _on_fall_warning(self, msg):
        self.fall_warning = bool(msg.data)

    def _on_cmd_vel(self, msg):
        self.cmd_vel, self.cmd_vel_at = msg, self._now()

    def _on_command_status(self, msg):
        if msg.request_id:
            self.command_stages[msg.request_id] = STAGES.get(msg.stage, str(msg.stage))
            while len(self.command_stages) > 32:
                self.command_stages.pop(next(iter(self.command_stages)))

    def _on_localization(self, msg):
        self.localization = parse_localization_status(msg.data)

    def _on_request(self, msg):
        if not self.machine.request(msg.data.strip()):
            if self.dry_run and self.on_platform:
                return  # The mux hears this topic too, with tokens of its own ('walk').
            self.get_logger().warn(f'Unknown request {msg.data!r}')

    def _on_trigger(self, name, response):
        response.success = self.machine.request(name)
        response.message = f'{name} queued in mode {self.machine.mode.value}'
        return response

    def _observation(self) -> Observation:
        now = self._now()
        def fresh(at, timeout):
            return at is not None and now - at <= timeout
        if self.on_platform:
            checks = {'platform_status': fresh(self.platform_at, self.cfg['platform_timeout_s']),
                      'safety_status': fresh(self.supervisor_at, self.cfg['status_timeout_s'])}
        else:
            checks = self._triton_checks(fresh)
        stale = tuple(name for name, ok in checks.items() if not ok)
        moving = False
        if self.cmd_vel is not None and fresh(self.cmd_vel_at, self.cfg['cmd_vel_timeout_s']):
            t = self.cmd_vel.twist
            moving = max(abs(t.linear.x), abs(t.linear.y), abs(t.angular.z)) > self.cfg['cmd_vel_deadband']
        return Observation(
            now=now, estop=self.estop, supervisor_ok=self.supervisor[0],
            supervisor_reason=self.supervisor[1], supervisor_warn=self.supervisor[2], inputs_fresh=not stale, stale_inputs=stale,
            controller=self.controller, tilt_rad=self.tilt,
            angular_speed=self.angular_speed, fall_warning=self.fall_warning, cmd_vel_active=moving,
            command_stages=dict(self.command_stages), localization=self.localization,
            platform=self.platform)

    def _triton_checks(self, fresh) -> dict:
        checks = {'joint_states': fresh(self.joints_at, self.cfg['joint_timeout_s']),
                  'imu': fresh(self.imu_at, self.cfg['imu_timeout_s']),
                  'controller_status': fresh(self.status_at, self.cfg['status_timeout_s'])}
        if not self.dry_run and self.machine.mode.value == 'boot':
            checks['control_core'] = (
                self.command_client is not None
                and self.command_client.service_is_ready()
                and (self.select_source_client is None or self.select_source_client.service_is_ready())
                and (self.damp_client is None or self.damp_client.service_is_ready())
            )
        return checks

    # ------------------------------------------------------------------ tick
    def _tick(self):
        before = self.machine.mode
        actions = self.machine.step(self._observation())
        if self.machine.mode != before:
            if before.value == 'enabling':
                self._cancel_enable_retry()
            self.get_logger().warn(f'{before.value} -> {self.machine.mode.value}: {self.machine.reason}')
            self._publish_state()
        for action in actions:
            self._execute(action)
        self._gate_cmd_vel()

    def _gate_cmd_vel(self):
        if self.cmd_vel_pub is None:
            return
        out = TwistStamped()
        out.header.stamp = self.get_clock().now().to_msg()
        if self.machine.motion_allowed and self.cmd_vel is not None:
            out.header.frame_id = self.cmd_vel.header.frame_id
            out.twist = self.cmd_vel.twist
        if not self.dry_run:
            self.cmd_vel_pub.publish(out)

    def _log_action(self, tag, action):
        name = type(action).__name__
        self.executed.append([round(self._now(), 3), tag, name, vars(action)])
        self.get_logger().info(f'[{tag}] {name} {vars(action)}')

    def _execute(self, action):
        if self.dry_run:
            self._log_action('dry run', action)
            return
        if ((isinstance(action, SubmitCommand) and self.command_client is None) or
                (isinstance(action, SelectSource) and self.select_source_client is None) or
                (isinstance(action, Damp) and self.damp_client is None) or
                (isinstance(action, SwitchModel) and self.switch_client is None)):
            self._log_action('interface unavailable', action)
            return
        self._log_action('sent', action)
        if isinstance(action, SubmitCommand):
            self._submit(action)
        elif isinstance(action, SelectSource):
            request = SelectControlSource.Request()
            request.source = action.source
            self._call(self.select_source_client, '/control_core/select_source', request)
        elif isinstance(action, Damp):
            request = DampControl.Request()
            request.duration_s, request.kd = action.duration_s, 0.0
            self._call(self.damp_client, '/control_core/damp', request)
        elif isinstance(action, RequestPlatformMode):
            self.platform_mode_pub.publish(String(data=action.mode))
        elif isinstance(action, Kick):
            self.kick_pub.publish(String(data=action.foot))
        elif isinstance(action, ResetSafety):
            self._call(self.safety_reset_client, '/safety/reset', Trigger.Request())
        elif isinstance(action, ResetController):
            if action.source == 'walk':  # The policy node has no latched fault to clear.
                self._call(self.walk_reset_client, self.cfg['walk_reset_service'], Trigger.Request())
        elif isinstance(action, ResetLocalization):
            self._call(self.localization_reset_client, self.cfg['localization_reset_service'],
                       Trigger.Request())
        elif isinstance(action, SwitchModel):
            request = SwitchPolicyModel.Request()
            request.model_name, request.restart_reference = action.model_name, action.restart_reference
            self._call(self.switch_client, '/policy/switch_model', request)

    def _cancel_enable_retry(self):
        timer = getattr(self, '_enable_retry_timer', None)
        if timer is not None:
            timer.cancel()
            self.destroy_timer(timer)
            self._enable_retry_timer = None

    def _schedule_enable_retry(self, action: SubmitCommand):
        self._cancel_enable_retry()
        def retry():
            self._cancel_enable_retry()
            if (self.machine.mode.value == 'enabling'
                    and self.machine._pending_id == action.request_id
                    and self.estop is False
                    and self.supervisor[0] is True
                    and not self.supervisor[2]):
                self._submit(action)
        self._enable_retry_timer = self.create_timer(ENABLE_RETRY_PERIOD_S, retry, clock=self._steady)

    def _retry_transient_enable(self, action: SubmitCommand, result) -> bool:
        message = str(getattr(result, 'message', '') or '')
        if message != ENABLE_PRECONDITION_REFUSAL:
            return False
        if self.machine.mode.value != 'enabling' or self.machine._pending_id != action.request_id:
            return True
        if self.estop is not False or self.supervisor[0] is not True or self.supervisor[2]:
            return False
        self.get_logger().info(
            f'control_core waiting on safety/feedback for {action.request_id}; retrying enable')
        self._schedule_enable_retry(action)
        return True

    def _submit(self, action: SubmitCommand):
        if action.operation == 'enable':
            self._cancel_enable_retry()
        request = SubmitAbstractCommand.Request()
        now = self.get_clock().now()
        request.command.header.stamp = now.to_msg()
        request.command.valid_until = (now + Duration(seconds=0.3)).to_msg()
        request.command.request_id = action.request_id
        request.command.joint_name = action.joint_name
        request.command.operation = OPERATIONS[action.operation]
        on_refused = ((lambda result: self._retry_transient_enable(action, result))
                      if action.operation == 'enable' else None)
        self._call(self.command_client, '/control_core/submit_abstract_command', request,
                   on_refused=on_refused)

    def _call(self, client, name, request, *, on_refused=None):
        if not client.service_is_ready():
            self.get_logger().warn(f'{name} is not available; action skipped')
            return
        def done(future):
            try:
                result = future.result()
            except Exception as error:  # noqa: BLE001 - report, never crash the mode manager
                self.get_logger().error(f'{name} failed: {error!r}')
                return
            ok = getattr(result, 'success', getattr(result, 'accepted', True))
            if not ok:
                if on_refused is not None and on_refused(result):
                    return
                status = getattr(result, 'status', None)
                if status is not None and getattr(status, 'request_id', ''):
                    self._on_command_status(status)
                self.get_logger().warn(f'{name} refused: {getattr(result, "message", "")}')
        client.call_async(request).add_done_callback(done)

    def destroy_node(self):
        self._cancel_enable_retry()
        return super().destroy_node()

    # ------------------------------------------------------------------ outputs
    def _publish_state(self):
        state = self.machine.status()
        state.update({'dry_run': self.dry_run, 'estop': self.estop,
                      'supervisor_ok': self.supervisor[0],
                      'supervisor_warn': self.supervisor[2],
                      'tilt_rad': None if self.tilt is None else round(self.tilt, 3),
                      'actions': list(self.executed)})
        self.state_pub.publish(String(data=json.dumps(state, default=str)))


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


def main(args=None):
    rclpy.init(args=args)
    node = ModeManagerNode()
    executor = make_executor()
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            executor.shutdown()
            node.destroy_node()
        except KeyboardInterrupt:  # A second SIGINT from launch during teardown.
            pass
        if rclpy.ok():
            rclpy.shutdown()
