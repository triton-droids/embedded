"""SET_MECHANICAL_ZERO: pure transaction and python_can_node on python-can 'virtual'.

No kernel CAN interface is used: the virtual bus exists only inside this
process. Registries are temporary copies with hardware_verified: true; the
tracked config/motors.yaml is never modified.
"""
import math
import os
import struct
import sys
import time
import uuid
from collections import namedtuple
from pathlib import Path

os.environ.setdefault('ROS_DOMAIN_ID', '183')
os.environ.setdefault('ROS_LOCALHOST_ONLY', '1')

import pytest
import yaml

from motor_control_hybrid.zero_transaction import (
    COMPLETED, FAILED, MECH_POS_INDEX, REJECTED, RUN_MODE_INDEX, ZeroContext, ZeroLimits,
    ZeroTransaction)

sys.path.insert(0, str(Path(__file__).parent))
S = namedtuple('S', 'position velocity mode fault_bits')


def mode_bytes(value):
    return struct.pack('<bBH', value, 0, 0)


def float_bytes(value):
    return struct.pack('<f', value)


class Driver:
    """Feeds one transaction like the TX owner would; records its actions."""

    def __init__(self, limits=ZeroLimits()):
        self.now = 100.0
        self.txn = ZeroTransaction('zero-1', 'knee', self.now, limits)
        self.sample, self.sample_at = None, -math.inf
        self.params, self.actions = {}, []
        self.host_disabled, self.blocked = True, ''

    def feed(self, position=0.5, velocity=0.0, mode=0, faults=0, dt=0.005):
        self.now += dt
        self.sample, self.sample_at = S(position, velocity, mode, faults), self.now

    def reply(self, index, value, dt=0.002):
        self.now += dt
        self.params[index] = (value, self.now)

    def step(self, dt=0.001):
        self.now += dt
        out = self.txn.step(self.now, ZeroContext(self.host_disabled, self.sample, self.sample_at,
                                                  dict(self.params), self.blocked))
        self.actions += out
        return out

    def zeros(self):
        return self.actions.count(('zero',))


def run_to_write(d, run_mode=0):
    d.feed(position=0.5)
    assert d.step() == [('read', RUN_MODE_INDEX)]
    d.reply(RUN_MODE_INDEX, mode_bytes(run_mode))
    return d.step()


def test_happy_path_writes_once_and_verifies_readback():
    d = Driver()
    assert run_to_write(d) == [('zero',)]
    assert d.txn.write_sent and not d.txn.done
    d.feed(position=0.0003)
    assert d.step() == [('read', MECH_POS_INDEX)]
    d.reply(MECH_POS_INDEX, float_bytes(0.0002))
    d.step()
    assert d.txn.result[0] == COMPLETED and 'mechPos' in d.txn.result[1]
    assert d.zeros() == 1


def test_csp_run_mode_is_admitted():
    d = Driver()
    assert run_to_write(d, run_mode=5) == [('zero',)]


@pytest.mark.parametrize('run_mode', [1, 2, 3, 7, -1])
def test_pp_and_unknown_run_modes_reject_without_write(run_mode):
    d = Driver()
    assert run_to_write(d, run_mode) == []
    assert d.txn.result[0] == REJECTED and 'not admitted' in d.txn.result[1]
    assert d.zeros() == 0


def test_run_mode_timeout_rejects_without_write():
    d = Driver()
    d.feed()
    d.step()
    for _ in range(50):
        d.feed(dt=0.01)
        d.step()
    assert d.txn.result[0] == REJECTED and 'timed out' in d.txn.result[1]
    assert d.zeros() == 0 and d.actions.count(('read', RUN_MODE_INDEX)) >= 2  # reads may repeat


def test_stale_reply_from_before_the_request_is_not_evidence():
    d = Driver()
    d.params[RUN_MODE_INDEX] = (mode_bytes(0), d.now - 1)
    d.feed()
    d.step()
    d.step()
    assert d.zeros() == 0 and not d.txn.write_sent


@pytest.mark.parametrize('kwargs,reason', [
    (dict(mode=2), 'status mode 2'), (dict(velocity=0.05), 'velocity'),
    (dict(faults=4), 'fault bits')])
def test_precheck_requires_disabled_stopped_fault_free_feedback(kwargs, reason):
    d = Driver()
    for _ in range(40):
        d.feed(dt=0.01, **kwargs)
        d.step()
    assert d.txn.result[0] == REJECTED and reason in d.txn.result[1]
    assert d.zeros() == 0


def test_precheck_rejects_host_enabled_joint_and_sample_older_than_request():
    d = Driver()
    d.sample, d.sample_at = S(0.1, 0, 0, 0), d.now - 0.001  # before the request
    d.step()
    assert not d.txn.done and ('read', RUN_MODE_INDEX) not in d.actions
    d.host_disabled = False
    d.feed()
    for _ in range(40):
        d.now += 0.01
        d.step()
    assert d.txn.result[0] == REJECTED and 'host-disabled' in d.txn.result[1]
    assert ('disable',) in d.actions[:1]  # status solicitation only while host-disabled


def test_estop_before_write_rejects_and_after_write_fails():
    d = Driver()
    d.blocked = 'Safety estop'
    d.step()
    assert d.txn.result[0] == REJECTED
    d = Driver()
    run_to_write(d)
    d.blocked = 'CAN transport fault'
    d.step()
    assert d.txn.result[0] == FAILED and 'outcome unknown' in d.txn.result[1]


def test_no_post_zero_feedback_fails_and_never_rewrites():
    d = Driver()
    run_to_write(d)
    for _ in range(80):
        d.feed(position=0.5, dt=0.01)  # motor ignored the zero
        d.step()
    assert d.txn.result[0] == FAILED and 'not retried' in d.txn.result[1]
    assert d.zeros() == 1


def test_mech_pos_mismatch_and_timeout_fail():
    d = Driver()
    run_to_write(d)
    d.feed(position=0.0)
    d.step()
    d.reply(MECH_POS_INDEX, float_bytes(0.3))
    d.step()
    assert d.txn.result[0] == FAILED and 'mechPos readback' in d.txn.result[1]
    d = Driver()
    run_to_write(d)
    d.feed(position=0.0)
    d.step()
    for _ in range(40):
        d.feed(position=0.0, dt=0.01)
        d.step()
    assert d.txn.result[0] == FAILED and 'timed out' in d.txn.result[1]
    assert d.zeros() == 1


def test_post_zero_fault_fails():
    d = Driver()
    run_to_write(d)
    d.feed(position=0.0, faults=1)
    d.step()
    assert d.txn.result[0] == FAILED and 'fault' in d.txn.result[1]


def test_reanchor_only_once_only_after_write_only_near_zero():
    d = Driver()
    assert not d.txn.may_reanchor(d.now + 1, 0.0)  # before the write
    run_to_write(d)
    written = d.txn.written_at
    assert not d.txn.may_reanchor(written - 0.001, 0.0)  # received before the write
    assert not d.txn.may_reanchor(written + 0.001, 0.5)  # in-flight pre-zero sample
    assert d.txn.may_reanchor(written + 0.002, 0.004)
    d.txn.anchored = True
    assert not d.txn.may_reanchor(written + 0.003, 0.0)  # single shot
    d.txn.finish(FAILED, 'x')
    d.txn.anchored = False
    assert not d.txn.may_reanchor(written + 0.004, 0.0)  # never after the transaction


def test_abandon_before_write_never_writes():
    d = Driver()
    d.feed()
    d.step()
    d.txn.abandon('deadline')
    d.reply(RUN_MODE_INDEX, mode_bytes(0))
    assert d.step() == [] and d.txn.result[0] == REJECTED and d.zeros() == 0


def test_limits_validation():
    with pytest.raises(ValueError):
        ZeroLimits(position_tolerance=0.5).validate()
    with pytest.raises(ValueError):
        ZeroLimits(settled_velocity=float('nan')).validate()


def test_hardware_verified_false_guard_without_can_io():
    from types import SimpleNamespace
    from unittest.mock import Mock
    import threading
    from motor_control_interfaces.srv import ExecuteMotorOperation
    from motor_control_hybrid.python_can_node import PythonCanNode
    node = PythonCanNode.__new__(PythonCanNode)
    node.motor_identity = {'knee': {}}
    node.bus_by_joint = {'knee': Mock()}
    node.estop_active, node.transport_fault = threading.Event(), threading.Event()
    node.zero_request_ids = set()
    for verified in (False, None):
        node.hardware_verified = verified
        response = node._operation_callback(SimpleNamespace(
            request_id='z', joint_name='knee', operation=ExecuteMotorOperation.Request.SET_MECHANICAL_ZERO),
            ExecuteMotorOperation.Response())
        assert not response.accepted and response.state == response.REJECTED
        assert 'hardware_verified' in response.message
    assert not node.bus_by_joint['knee'].mock_calls


# --------------------------------------------------- python_can_node on 'virtual'

def write_registry(directory, channel, verified=True):
    source = Path(__file__).resolve().parents[1] / 'config' / 'motors.yaml'
    raw = yaml.safe_load(source.read_text())
    params = raw['motor_control_node']['ros__parameters']
    motors = dict(list(params['motors'].items())[:2])  # left_hip1 (id 1), left_hip2 (id 2)
    params['motors'] = motors
    params.pop('model_contract', None)
    if verified:
        params['hardware_verified'] = True  # temporary test copy only
    else:
        params.pop('hardware_verified')
    params['default_can_interface'] = channel
    for cfg in motors.values():
        cfg['can_interface'] = channel
    path = Path(directory) / f'zero_registry_{uuid.uuid4().hex}.yaml'
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return path, list(motors)


@pytest.fixture
def virtual_node(tmp_path, monkeypatch):
    import rclpy
    from motor_control_hybrid.can_transport import NonblockingRobstrideBus
    from fake_robstride_motors import FakeRobStrideMotors
    monkeypatch.setattr(NonblockingRobstrideBus, 'can_interface_type', 'virtual')
    created = []

    def make(verified=True, positions=None, run_modes=None):
        channel = f'zero-{uuid.uuid4().hex}'
        path, joints = write_registry(tmp_path, channel, verified)
        motors = FakeRobStrideMotors(channel, [1, 2], 'virtual', positions=positions, run_modes=run_modes)
        rclpy.init(args=['--ros-args', '-p', f'motor_config_file:={path}'])
        from motor_control_hybrid.python_can_node import PythonCanNode
        node = PythonCanNode()
        created.append((node, motors))
        return node, motors, joints
    yield make
    for node, motors in created:
        node.destroy_node()
        motors.stop()
        rclpy.shutdown()


def zero(node, joint, request_id=None):
    from motor_control_interfaces.srv import ExecuteMotorOperation
    request = ExecuteMotorOperation.Request(
        request_id=request_id or f'zero-{uuid.uuid4().hex[:8]}', joint_name=joint,
        operation=ExecuteMotorOperation.Request.SET_MECHANICAL_ZERO)
    return node._operation_callback(request, ExecuteMotorOperation.Response())


def test_virtual_bus_zero_completes_and_reanchors_large_jump(virtual_node):
    node, motors, joints = virtual_node(positions={1: 6.0, 2: 0.3})
    response = zero(node, joints[0], 'zero-a')
    assert response.accepted and response.state == response.COMPLETED, response.message
    assert motors.zero_writes == [1]                      # exactly one type-6, right device
    kinds = motors.kinds(1)
    assert kinds.index(17) < kinds.index(6)               # run_mode read before the write
    assert 17 in kinds[kinds.index(6):]                   # mechPos read after it
    assert not node.transport_fault.is_set()              # 6 rad jump was the authorized zero
    raw = node.raw_feedback[joints[0]][0]
    assert abs(raw.position) < 0.01 and raw.mode == 0
    assert node.zero_txn is None and abs(motors.position[1]) < 1e-9
    replay = zero(node, joints[0], 'zero-a')
    assert not replay.accepted and 'Duplicate' in replay.message and motors.zero_writes == [1]


def test_virtual_bus_jump_guard_still_trips_on_other_joint(virtual_node):
    from motor_control_interfaces.msg import MotorCommand
    node, motors, joints = virtual_node(positions={1: 0.2, 2: 0.3})
    assert zero(node, joints[0]).state == 2  # COMPLETED
    assert not node.transport_fault.is_set()

    def disable_b():
        msg = MotorCommand(joint_name=[joints[1]], mode=[MotorCommand.MODE_DISABLE])
        msg.header.stamp = node.get_clock().now().to_msg()
        node._cmd_callback(msg)
    disable_b()  # baseline sample for joint b
    deadline = time.monotonic() + 1
    while joints[1] not in node.raw_feedback and time.monotonic() < deadline:
        time.sleep(0.005)
    motors.jump[2] = 5.0  # impossible step, outside any zero transaction
    disable_b()
    deadline = time.monotonic() + 1
    while not node.transport_fault.is_set() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert node.transport_fault.is_set(), 'unauthorized coordinate jump must latch the fault'


def test_virtual_bus_pp_run_mode_rejected_without_write(virtual_node):
    node, motors, joints = virtual_node(run_modes={1: 1})
    response = zero(node, joints[0])
    assert not response.accepted and response.state == response.REJECTED
    assert 'run_mode 1' in response.message and motors.zero_writes == []


def test_virtual_bus_missing_mech_pos_readback_fails_after_single_write(virtual_node):
    node, motors, joints = virtual_node(positions={1: 0.4})
    motors.silent_mech_pos.add(1)
    response = zero(node, joints[0])
    assert response.accepted and response.state == response.FAILED, response.message
    assert 'mechPos' in response.message and motors.zero_writes == [1]


def test_virtual_bus_registry_without_hardware_verified_rejects(virtual_node):
    node, motors, joints = virtual_node(verified=False)
    response = zero(node, joints[0])
    assert not response.accepted and 'hardware_verified' in response.message
    time.sleep(0.1)
    # No CAN frame beyond the backend's disabled-motor feedback polls (type 4, empty).
    assert motors.zero_writes == []
    assert [t for t in motors.trace if (t[1], t[3]) != (4, '0000000000000000')] == []
