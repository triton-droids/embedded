"""The C++ checks against humanoid_safety's Python ones: random inputs, identical results."""
import math
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'humanoid_safety'))
checks = pytest.importorskip('humanoid_safety.checks')
from humanoid_safety.checks.imu import quaternion_to_roll_pitch  # noqa: E402

REPLAY = os.environ.get('CHECKS_REPLAY', '')
NAN = float('nan')


def python_supervisor():
    return checks.SafetySupervisor([
        checks.FallDetectionCheck(),
        checks.ImuFreshnessCheck(timeout_s=0.3, startup_grace_s=3.0, started_at=0.0),
        checks.ImuStuckCheck(stuck_samples=8),
        checks.MotorTemperatureCheck(),
        checks.MotorFaultCheck(),
        checks.MotorTorqueCheck(default_limit_nm=60.0, limits_nm={'b': -20.0}),
        checks.MotorFeedbackCheck(expected_joints=['c', 'a', 'b'], timeout_s=0.25,
                                  startup_grace_s=3.0, started_at=0.0),
        checks.JointPositionLimitCheck(limits_rad={'a': (-1.0, 1.0), 'b': (0.0, 2.0)}),
        checks.JointVelocityLimitCheck(max_velocity_rad_s=8.0),
        checks.CanLinkCheck(timeout_s=3.0, startup_grace_s=3.0, started_at=0.0),
        checks.BatteryVoltageCheck(min_voltage_v=42.0, reset_voltage_v=44.0),
    ])


def named(values):
    return ' '.join([str(len(values))] + [f'{k} {float(v)!r}' for k, v in values.items()])


def scenario(seed, steps=3000):
    """Input lines plus what the Python checks answer. Mostly healthy, with bursts of each fault."""
    rng = random.Random(seed)
    supervisor = python_supervisor()
    lines, expected = [], []
    t, tilt, frozen, burst = 0.0, 0.0, None, {}

    def bad(name, start=0.004, stay=0.8):
        burst[name] = rng.random() < (stay if burst.get(name) else start)
        return burst[name]

    def state():
        return f'latched={int(supervisor.latched)}|{supervisor.reason}' + ''.join(
            f'|{r.name},{int(r.active)}{int(r.healthy)}{int(r.clearable)},{r.reason}'
            for r in supervisor.results)

    for _ in range(steps):
        t += rng.choice((0.002, 0.01, 0.01, 0.02)) + (0.4 if rng.random() < 0.002 else 0.0)
        if not bad('imu lost', stay=0.98):
            tilt = rng.uniform(0.6, 1.2) if bad('tilt', stay=0.9) else rng.gauss(0.0, 0.05)
            axis = rng.uniform(-math.pi, math.pi)
            q = [math.sin(tilt / 2) * math.cos(axis), math.sin(tilt / 2) * math.sin(axis), 0.0,
                 math.cos(tilt / 2)]
            if rng.random() < 0.001:
                q = rng.choice(([0.0] * 4, [NAN, 0.0, 0.0, 1.0]))
            gyro = [rng.gauss(0.0, rng.choice((0.1, 2.0))) for _ in range(3)]
            has_gyro, age = rng.random() > 0.02, rng.choice((0.0, 0.005, 0.1))
            sample = (q, gyro, has_gyro)
            frozen = (frozen or sample) if bad('stuck', stay=0.95) else None
            q, gyro, has_gyro = frozen or sample
            roll, pitch, valid = quaternion_to_roll_pitch(*q)
            supervisor.observe(checks.ImuObservation(
                received_at=t, roll_rad=roll, pitch_rad=pitch, valid=valid, source_age_s=age,
                angular_velocity=tuple(gyro) if has_gyro else None))
            lines.append(' '.join(['imu', repr(t), repr(age), *map(repr, q),
                                   *(['1', *map(repr, gyro)] if has_gyro else ['0'])]))
        if not bad('joints lost'):
            joints = ['a', 'b', 'c'] if rng.random() > 0.01 else ['a', 'c']
            pos = {j: rng.uniform(0.0, 0.9) for j in joints}
            vel = {j: rng.gauss(0.0, 1.0) for j in joints}
            eff = {j: rng.gauss(0.0, 4.0) for j in joints}
            if bad('position'):
                pos['a'] = rng.choice((1.02, 1.2, NAN))
            if bad('speed'):
                vel['c'] = rng.choice((-9.0, NAN, math.inf))
            if bad('torque', stay=0.9):
                eff['b'] = rng.choice((25.0, NAN))
            supervisor.observe(checks.JointObservation(
                received_at=t, positions=pos, velocities=vel, efforts=eff, source_age_s=0.01))
            lines.append(f'joints {t!r} 0.01 {named(pos)} {named(vel)} {named(eff)}')
        if rng.random() < 0.3:
            temps = {j: rng.uniform(30.0, 60.0) for j in 'ab'}
            if bad('hot', start=0.01):
                temps['b'] = rng.choice((75.0, 90.0, NAN))
            faults = {'a': rng.choice((1, 255, 4096))} if bad('fault', start=0.01) else {'a': 0}
            supervisor.observe(checks.MotorObservation(
                received_at=t, temperatures_c=temps, fault_bits=faults))
            lines.append(f'motors {t!r} {named(temps)} {named(faults)}')
        if rng.random() < 0.2:
            fault, errors = bad('can', start=0.01), rng.choice((0, 0, 3))
            supervisor.observe(checks.CanObservation(
                received_at=t, transport_fault=fault, tx_errors=errors))
            lines.append(f'can {t!r} {int(fault)} {errors}')
        if rng.random() < 0.3:
            volts = rng.choice((41.0, 43.0, NAN)) if bad('battery', stay=0.95) else 48.0
            supervisor.observe(checks.PowerObservation(received_at=t, voltage_v=volts))
            lines.append(f'power {t!r} {volts!r}')
        lines.append(f'eval {t!r}')
        expected.append(f'{int(supervisor.evaluate(t))} {state()}')
        if supervisor.latched and rng.random() < 0.1:
            lines.append(f'reset {t!r}')
            ok, message = supervisor.try_reset(t)
            expected.append(f'{int(ok)}{message} {state()}')
    return lines, expected


@pytest.mark.skipif(not REPLAY, reason='CHECKS_REPLAY not set: run through colcon test')
@pytest.mark.parametrize('seed', range(12))
def test_same_results_and_reasons(seed):
    lines, expected = scenario(seed)
    out = subprocess.run([REPLAY], input='\n'.join(lines) + '\n', text=True, check=True,
                         capture_output=True).stdout.splitlines()
    assert len(out) == len(expected)
    for number, (got, want) in enumerate(zip(out, expected)):
        assert got == want, f'evaluation {number}'


def test_scenarios_reach_every_check_and_reset():
    text = '\n'.join(line for seed in range(12) for line in scenario(seed)[1])
    for check in python_supervisor().checks:
        assert f'|{check.name},1' in text, check.name
    assert '\n1safety latch reset' in text and '\n0reset blocked' in text
