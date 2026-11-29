"""End to end: Web UI HTTP -> cpp_control_node -> RobStride CAN backend -> fake motors.

  GET /api/status, POST /api/action (enable, home, zero, cancel, reset, disable)
  -> motor_web_node -> /control_core/submit_abstract_command -> cpp_control_node
  (abstract_actions_enabled:=true) -> python_can_node | robstride_can_node
  -> FakeRobStrideMotors (types 1/2/3/4/6/17/18).

Cases:
  python/virtual  python_can_node in this process on python-can's in-process
                  'virtual' bus: always runs, needs no kernel interface or sudo.
  python/vcan, cpp/vcan
                  both backends as real processes on SocketCAN. They run only on
                  an existing kernel vcan interface (ZERO_E2E_VCAN or the first
                  `ip link show type vcan`, verified info_kind == vcan) and are
                  skipped with instructions otherwise. Physical CAN is refused.

Registries are temporary copies (hardware_verified: true, CAN interface
replaced); the tracked config/motors.yaml stays hardware_verified: false.
"""
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

if os.environ.get('ROS_DOMAIN_ID') in (None, '', '0'):
    os.environ['ROS_DOMAIN_ID'] = '186'
os.environ.setdefault('ROS_LOCALHOST_ONLY', '1')

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from fake_robstride_motors import FakeRobStrideMotors, require_vcan, vcan_interfaces  # noqa: E402

JOINTS = ('left_hip1_joint', 'left_hip2_joint')  # motor IDs 1 (rs-04) and 2 (rs-03)
VCAN_HINT = ('no kernel vcan interface on this host; to run the live SocketCAN case: '
             'sudo modprobe vcan && sudo ip link add vcan0 type vcan && sudo ip link set vcan0 up')


def vcan_channel():
    wanted = os.environ.get('ZERO_E2E_VCAN')
    available = vcan_interfaces()
    if wanted:
        if wanted not in available:
            pytest.fail(f'ZERO_E2E_VCAN={wanted} is not a vcan interface; refusing physical CAN')
        return wanted
    if not available:
        pytest.skip(VCAN_HINT)
    return available[0]


def write_configs(directory, channel, port, transport='vcan'):
    source = Path(__file__).resolve().parents[1] / 'config' / 'motors.yaml'
    raw = yaml.safe_load(source.read_text())
    params = raw['motor_control_node']['ros__parameters']
    params['motors'] = {name: params['motors'][name] for name in JOINTS}
    params.pop('model_contract', None)
    params['hardware_verified'] = True  # temporary vcan/virtual copy only
    params['default_can_interface'] = channel
    for cfg in params['motors'].values():
        cfg['can_interface'] = channel
    registry = Path(directory) / 'motors_e2e.yaml'
    registry.write_text(yaml.safe_dump(raw, sort_keys=False))
    motors = params['motors']
    cpp_params = dict(
        joint_names=list(JOINTS), abstract_actions_enabled=True,
        home_joint_lower=[float(m['min_position']) for m in motors.values()],
        home_joint_upper=[float(m['max_position']) for m in motors.values()],
        zero_settle_s=1.0)
    if transport == 'virtual':
        # In-process Python GIL holds FakeRobStrideMotors, PythonCanNode and probe together.
        cpp_params['state_timeout_s'] = 0.4
    nodes = {
        'cpp_control_node': cpp_params,
        'motor_web_node': dict(port=port, host='127.0.0.1', motor_config_file=str(registry)),
        'python_can_node': dict(motor_config_file=str(registry), command_timeout_s=0.5),
        'robstride_can_node': dict(motor_config_file=str(registry), command_timeout_s=0.5),
    }
    files = {}
    for name, values in nodes.items():
        files[name] = Path(directory) / f'{name}.yaml'
        files[name].write_text(yaml.safe_dump({name: {'ros__parameters': values}}))
    return registry, files


class Stack:
    def __init__(self, directory):
        self.directory, self.processes = Path(directory), []

    def run(self, package, executable, params):
        log = open(self.directory / f'{executable}.log', 'w+')
        proc = subprocess.Popen(['ros2', 'run', package, executable, '--ros-args', '--params-file', str(params)],
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        self.processes.append((proc, log))
        return proc

    def logs(self):
        out = []
        for proc, log in self.processes:
            log.flush(); log.seek(0)
            out.append(f'--- {proc.args[3]} (rc={proc.poll()}) ---\n{log.read()[-6000:]}')
        return '\n'.join(out)

    def stop(self):
        for proc, _ in self.processes:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGINT)
        for proc, log in self.processes:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL); proc.wait()
            log.close()


class Http:
    def __init__(self, port):
        self.base = f'http://127.0.0.1:{port}'

    def status(self):
        try:
            with urlopen(self.base + '/api/status', timeout=1) as response:
                return json.load(response)
        except (OSError, ValueError):
            return None

    def post(self, action, joint):
        body = json.dumps(dict(action=action, joint_name=joint)).encode()
        request = Request(self.base + '/api/action', data=body, method='POST',
                          headers={'Content-Type': 'application/json'})
        try:
            with urlopen(request, timeout=2) as response:
                return response.status, json.load(response)
        except HTTPError as error:
            return error.code, json.load(error)


def wait(predicate, timeout, what):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.05)
    raise AssertionError(f'Timed out waiting for {what}')


def zero_stage(http):
    data = http.status()
    return ((data or {}).get('control', {}).get('zero') or {}).get('stage_name')


def recovery_stage(http):
    data = http.status()
    return ((data or {}).get('control', {}).get('recovery') or {}).get('stage_name')


def ready(http):
    data = http.status()
    return (data if data and data['control']['connected'] and data['estop'] is False
            and not data['control']['busy'] and all(m['online'] for m in data['motors'])
            and len(data['motors']) == len(JOINTS) else None)


def terminal(http, request_id, timeout=15):
    def done():
        data = http.status()
        result = data and data['control']['result']
        if result and result['request_id'] == request_id and not data['control']['busy']:
            return data
    return wait(done, timeout, f'terminal state of {request_id}')


def act(http, action, joint, expect='completed', attempts=5):
    """POST one action and wait until the bridge reports its outcome.

    Admission can race the brief feedback gaps of an idle (disabled) robot,
    which the core reports as a rejection; only such rejections are retried.
    """
    for attempt in range(attempts):
        if action not in ('cancel', 'reset', 'disable'):
            wait(lambda: ready(http), 15, f'ready for {action}')
        code, body = http.post(action, joint)
        assert code == 202, body
        data = terminal(http, body['request_id'])
        result = data['control']['result']
        if (result['state'] == 'rejected' and expect != 'rejected' and attempt + 1 < attempts
                and any(word in result['message'] for word in ('stale', 'Fresh', 'fresh'))):
            time.sleep(0.2)
            continue
        assert result['state'] == expect, (action, joint, result)
        return data
    raise AssertionError(f'{action} never admitted')


CASES = [pytest.param('python', 'virtual', id='python-virtual'),
         pytest.param('python', 'vcan', id='python-vcan'),
         pytest.param('cpp', 'vcan', id='cpp-vcan')]


@pytest.mark.parametrize('backend,transport', CASES)
def test_web_home_zero_cancel_reset_end_to_end(backend, transport, monkeypatch):
    import rclpy
    from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from std_msgs.msg import Bool, String

    channel = vcan_channel() if transport == 'vcan' else f'e2e-{uuid.uuid4().hex}'
    if transport == 'vcan':
        require_vcan(channel)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    directory = tempfile.mkdtemp(prefix='zero_e2e_', dir='/tmp')
    registry, params = write_configs(directory, channel, port, transport)
    interface = 'virtual' if transport == 'virtual' else 'socketcan'
    motors = FakeRobStrideMotors(channel, [1, 2], interface, positions={1: 0.25, 2: -0.20})
    stack, executor, can_node, spinner = Stack(directory), None, None, None
    rclpy.init(args=['--ros-args', '-p', f'motor_config_file:={registry}'])
    probe = rclpy.create_node(f'zero_e2e_probe_{uuid.uuid4().hex[:6]}')
    timing = []
    probe.create_subscription(String, 'can_timing', lambda m: timing.append(json.loads(m.data)), 10)
    latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL)
    estop = probe.create_publisher(Bool, '/safety/estop', latched)
    health = probe.create_publisher(DiagnosticArray, '/safety/status', 10)

    def supervisor():  # synthetic healthy supervisor + released estop, 10 Hz
        msg = DiagnosticArray(status=[DiagnosticStatus(
            name='humanoid_safety/supervisor', hardware_id='humanoid', level=DiagnosticStatus.OK,
            message='e2e synthetic supervisor')])
        msg.header.stamp = probe.get_clock().now().to_msg()
        health.publish(msg)
        estop.publish(Bool(data=False))
    probe.create_timer(0.05, supervisor)
    http = Http(port)
    try:
        executor = MultiThreadedExecutor(num_threads=3)
        executor.add_node(probe)
        if transport == 'virtual':
            from motor_control_hybrid.can_transport import NonblockingRobstrideBus
            from motor_control_hybrid.python_can_node import PythonCanNode
            monkeypatch.setattr(NonblockingRobstrideBus, 'can_interface_type', 'virtual')
            can_node = PythonCanNode()
            executor.add_node(can_node)
        else:
            name = {'python': 'python_can_node', 'cpp': 'robstride_can_node'}[backend]
            stack.run('motor_control_hybrid', name, params[name])
        spinner = threading.Thread(target=executor.spin, daemon=True)
        spinner.start()
        stack.run('motor_control_hybrid', 'cpp_control_node', params['cpp_control_node'])
        stack.run('humanoid_safety', 'motor_web_node', params['motor_web_node'])
        wait(lambda: ready(http), 40, 'Web UI with live feedback, released estop and control service')

        # Index page exposes the recovery controls; unknown actions never reach ROS.
        with urlopen(http.base + '/', timeout=1) as page:
            html = page.read()
        assert b'zeroCancelButton' in html and b'zeroResetButton' in html
        assert http.post('write_can', JOINTS[0])[0] == 400

        # HOME can be cancelled with its original request ID, then reset while disabled.
        act(http, 'enable', '*')
        wait(lambda: ready(http), 15, 'ready for Home cancellation')
        code, body = http.post('home', JOINTS[0])
        assert code == 202, body
        wait(lambda: recovery_stage(http) in ('resuming', 'settling'), 10, 'Home trajectory')
        data = act(http, 'cancel', JOINTS[0])
        recovery = data['control']['recovery']
        assert recovery['operation'] == 'home' and recovery['stage_name'] == 'cancelled', recovery
        assert recovery['zero_may_have_changed'] is False
        data = act(http, 'reset', JOINTS[0])
        assert data['control']['recovery']['stage_name'] == 'idle'

        # From opposite-sign nonzero positions, all-joint HOME reaches current
        # coordinate zero and completes without changing the calibration epoch.
        act(http, 'enable', '*')
        data = act(http, 'home', '*')
        recovery = data['control']['recovery']
        assert recovery['operation'] == 'home' and recovery['stage_name'] == 'completed', recovery
        assert recovery['zero_may_have_changed'] is False
        for name in JOINTS:
            motor = next(m for m in data['motors'] if m['joint_name'] == name)
            assert abs(motor['position_rad']) <= 0.02, motor

        # Set Zero remains independently tracked after HOME recovery.
        act(http, 'enable', '*')
        data = act(http, 'zero', JOINTS[1])
        zero = data['control']['zero']
        assert zero['stage_name'] == 'completed' and zero['calibration_epoch'] == 1, zero
        assert zero['zero_may_have_changed'] is False
        assert motors.zero_writes == [2] and abs(motors.position[2]) < 1e-9
        hip2 = wait(lambda: next((m for m in (http.status() or {}).get('motors', [])
                                  if m['joint_name'] == JOINTS[1] and m['online']
                                  and abs(m['position_rad']) < 0.01), None), 5, 'zeroed hip2 feedback')
        assert abs(hip2['position_rad']) < 0.01

        # Cancel a running zero (settling), then reset it explicitly.
        act(http, 'enable', '*')
        wait(lambda: ready(http), 15, 'ready for zero')
        code, body = http.post('zero', JOINTS[0])
        assert code == 202, body
        wait(lambda: zero_stage(http) in ('decelerating', 'settling'), 10, 'zero settling')
        data = act(http, 'cancel', JOINTS[0])
        assert data['control']['zero']['stage_name'] == 'cancelled'
        assert data['control']['zero']['zero_may_have_changed'] is False
        data = act(http, 'reset', JOINTS[0])
        assert data['control']['zero']['stage_name'] == 'idle'

        # PP run_mode: the backend rejects before any type-6; the core fails
        # without zero_may_have_changed, so Reset is admitted. run_mode is
        # switched only while settling: enable and MIT frames rewrite it to 0.
        act(http, 'enable', '*')
        wait(lambda: ready(http), 15, 'ready for zero')
        code, body = http.post('zero', JOINTS[0])
        assert code == 202, body
        wait(lambda: zero_stage(http) == 'settling', 10, 'zero settling')
        with motors.lock:
            motors.run_mode[1] = 1
        data = terminal(http, body['request_id'])
        assert data['control']['result']['state'] == 'failed', data['control']['result']
        zero = data['control']['zero']
        assert zero['stage_name'] == 'failed' and 'run_mode 1' in zero['message'], zero
        assert zero['zero_may_have_changed'] is False and zero['calibration_epoch'] == 1
        act(http, 'reset', JOINTS[0])
        act(http, 'disable', '*')

        assert motors.zero_writes == [2], motors.zero_writes  # one type-6, only for hip2
        if can_node is not None:
            assert not can_node.transport_fault.is_set()
        else:
            wait(lambda: timing, 5, 'can_timing')
            assert timing[-1]['transport_fault'] is False, timing[-1]
    except Exception:
        print(stack.logs())
        raise
    finally:
        stack.stop()
        if executor is not None:
            executor.shutdown(timeout_sec=2)
        if can_node is not None:
            can_node.destroy_node()
        probe.destroy_node()
        motors.stop()
        rclpy.shutdown()
