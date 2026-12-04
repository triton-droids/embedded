#!/usr/bin/env python3
"""Run real-port-from-sim's fake RobStride firmware on a kernel vcan interface.

  python3 fake_motors_runner.py <realport test dir> <vcan> <registry.yaml>

One emulated motor per registry entry (motor_id). Refuses anything that is
not a vcan link (require_vcan in fake_robstride_motors). The per-frame trace
the unit tests use is bounded so a long run does not grow without limit.
"""
import collections
import os
import signal
import sys
import time

import yaml

test_dir, channel, registry = sys.argv[1:4]
sys.path.insert(0, test_dir)
import fake_robstride_motors  # noqa: E402
from fake_robstride_motors import FakeRobStrideMotors  # noqa: E402

# The emulator moves each motor toward its target at a fixed rate (10 rad/s by
# default). Through the ankle linkage that reads as >8 rad/s joint velocity, which
# trips humanoid_safety's joint_velocity check (on since the hardware merge).
# A position-controlled motor at stand does not move like that; FAKE_SLEW sets it.
fake_robstride_motors.SLEW = float(os.environ.get('FAKE_SLEW', '2.0'))

raw = yaml.safe_load(open(registry))
params = raw['motor_control_node']['ros__parameters']
ids = sorted({int(m['motor_id']) for m in params['motors'].values()})
host = int(params.get('default_master_id', 255))
motors = FakeRobStrideMotors(channel, ids, interface='socketcan', host=host)
motors.trace = collections.deque(maxlen=2000)
print(f'fake RobStride motors {ids} on {channel} (host {host}), slew {fake_robstride_motors.SLEW} rad/s',
      flush=True)

running = True


def stop(*_):
    global running
    running = False


signal.signal(signal.SIGINT, stop)
signal.signal(signal.SIGTERM, stop)
last = time.monotonic()
while running:
    time.sleep(0.5)
    if time.monotonic() - last > 30:
        last = time.monotonic()
        on = sum(motors.enabled.values())
        print(f'enabled {on}/{len(ids)} positions '
              + ' '.join(f'{d}:{motors.position[d]:+.2f}' for d in ids), flush=True)
motors.stop()
