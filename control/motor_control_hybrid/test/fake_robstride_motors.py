"""Fake RobStride firmware for tests: python-can 'virtual' (in-process) or vcan.

Answers like the motor: a type-2 status after every type 1/3/4/6 command,
type-17 reads from a parameter memory written by type 18. Supported:
  1  MIT operation frame: slews toward the target unless kp == kd == 0
  3  enable (status mode 2)      4  disable (status mode 0)
  6  set mechanical zero (data[0] == 1): position becomes 0
  17 read: 0x7005 run_mode (int8), 0x7019 mechPos (float), else written memory
  18 write: stored; 0x7005 also changes run_mode
Never opens physical CAN: SocketCAN channels must be vcan (checked by callers
with vcan_interfaces()).
"""
import json
import math
import struct
import subprocess
import threading
import time

import can

PMAX = 4 * math.pi
SLEW = 10.0  # rad/s


def vcan_interfaces():
    """Kernel interfaces whose link kind is vcan (never can0/can1 hardware)."""
    try:
        info = json.loads(subprocess.check_output(
            ['ip', '-details', '-json', 'link', 'show', 'type', 'vcan'], timeout=5))
    except (OSError, subprocess.SubprocessError, ValueError):
        return []
    return [link['ifname'] for link in info
            if link.get('linkinfo', {}).get('info_kind') == 'vcan']


def require_vcan(channel):
    info = json.loads(subprocess.check_output(['ip', '-details', '-json', 'link', 'show', channel]))
    if info[0].get('linkinfo', {}).get('info_kind') != 'vcan':
        raise RuntimeError(f'Refusing {channel}: not a vcan interface')


def encode(value, limit):
    return max(0, min(65535, int(round((value / limit + 1) / 2 * 65535.0))))


class FakeRobStrideMotors:
    def __init__(self, channel, devices, interface='virtual', host=255, positions=None,
                 run_modes=None):
        if interface == 'socketcan':
            require_vcan(channel)
        elif interface != 'virtual':
            raise ValueError('virtual or socketcan (vcan) only')
        self.bus = can.Bus(interface=interface, channel=channel, receive_own_messages=False)
        self.host = host
        self.devices = set(devices)
        self.enabled = {d: False for d in devices}
        self.position = {d: float((positions or {}).get(d, 0.0)) for d in devices}
        self.run_mode = {d: int((run_modes or {}).get(d, 0)) for d in devices}
        self.params = {d: {} for d in devices}
        self.updated = {d: time.monotonic() for d in devices}
        self.lock = threading.Lock()
        self.trace = []                  # (monotonic, kind, device, data hex)
        self.zero_writes = []            # devices that received a type-6
        self.ignore_zero = set()         # devices that accept type-6 but do not zero
        self.silent_mech_pos = set()     # devices that never answer 0x7019
        self.jump = {}                   # device -> position offset applied once
        self.running = True
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def status(self, device):
        mode = 2 if self.enabled[device] else 0
        data = struct.pack('>HHHH', encode(self.position[device], PMAX), 32767, 32767, 300)
        self.bus.send(can.Message(arbitration_id=(2 << 24) | (((mode << 14) | device) << 8) | self.host,
                                  is_extended_id=True, data=data))

    def loop(self):
        while self.running:
            try:
                msg = self.bus.recv(timeout=0.02)
            except can.CanError:
                continue
            if msg is None or not msg.is_extended_id:
                continue
            kind = (msg.arbitration_id >> 24) & 31
            device = msg.arbitration_id & 0xFF
            if device not in self.devices or kind in (2, 21):
                continue
            with self.lock:
                self.handle(kind, device, msg)

    def handle(self, kind, device, msg):
        data = bytes(msg.data)
        self.trace.append((time.monotonic(), kind, device, data.hex()))
        index = struct.unpack('<H', data[:2])[0]
        if device in self.jump:
            self.position[device] += self.jump.pop(device)
        if kind == 18:
            self.params[device][index] = data[4:8]
            if index == 0x7005:
                self.run_mode[device] = struct.unpack('<b', data[4:5])[0]
        elif kind == 17:
            if index == 0x7019 and device in self.silent_mech_pos:
                return
            if index == 0x7005:
                value = struct.pack('<bBH', self.run_mode[device], 0, 0)
            elif index == 0x7019:
                value = struct.pack('<f', self.position[device])
            else:
                value = self.params[device].get(index, bytes(4))
            self.bus.send(can.Message(arbitration_id=(17 << 24) | (device << 8) | self.host,
                                      is_extended_id=True, data=data[:4] + value))
        elif kind == 3:
            self.enabled[device] = True
            self.status(device)
        elif kind == 4:
            self.enabled[device] = False
            self.status(device)
        elif kind == 6:
            self.zero_writes.append(device)
            if data[0] == 1 and device not in self.ignore_zero:
                self.position[device] = 0.0
            self.status(device)
        elif kind == 1:
            p, _v, kp, kd = struct.unpack('>HHHH', data)
            now = time.monotonic()
            if self.enabled[device] and (kp or kd):
                target = (p / 65535.0 * 2 - 1) * PMAX
                step = SLEW * min(0.05, now - self.updated[device])
                self.position[device] += max(-step, min(step, target - self.position[device]))
            self.updated[device] = now
            self.status(device)

    def kinds(self, device):
        with self.lock:
            return [kind for _, kind, dev, _ in self.trace if dev == device]

    def stop(self):
        self.running = False
        self.thread.join(timeout=2)
        self.bus.shutdown()
