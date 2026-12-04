"""RobStride SET_MECHANICAL_ZERO transaction, as a pure state machine.

No ROS, sockets, sleeps or threads: the CAN TX owner calls step() every pass
with a snapshot of what RX has observed and performs the returned actions
itself, so the transaction never opens a second socket and never waits inside
TX or RX. robstride_zero.hpp is the C++ twin used by robstride_can_node.

Phases:
  precheck   host-disabled joint, fresh raw type-2 status received after the
             request: status mode 0 (reset), |velocity| <= settled, no faults.
  run_mode   type-17 read of run_mode (0x7005); only 0 (motion/MIT) or 5 (CSP).
  verify     type-6 sent exactly once; wait for a fresh post-write type-2 sample
             near zero, status mode 0 and no faults.
  mech_pos   type-17 read of mechPos (0x7019) must also be near zero.
Everything before the type-6 write ends REJECTED (no zero frame sent). Any
failure after it ends FAILED (coordinate state unknown); never retried.
"""
from dataclasses import dataclass
import math
import struct

SET_MECHANICAL_ZERO_TYPE = 6
SET_MECHANICAL_ZERO_PAYLOAD = bytes([1, 0, 0, 0, 0, 0, 0, 0])
RUN_MODE_INDEX = 0x7005
MECH_POS_INDEX = 0x7019
# run_mode values for which the RobStride manual documents type-6 zeroing
# without a position-mode target being re-interpreted: motion (MIT) and CSP.
ADMITTED_RUN_MODES = {0: 'motion/MIT', 5: 'CSP'}
RUN_MODE_NAMES = {0: 'motion/MIT', 1: 'PP position', 2: 'velocity', 3: 'current', 5: 'CSP'}
POLL_INTERVAL_S = 0.05

REJECTED, COMPLETED, FAILED = 'rejected', 'completed', 'failed'


@dataclass(frozen=True)
class ZeroLimits:
    settled_velocity: float = 0.02   # raw motor rad/s
    position_tolerance: float = 0.01  # raw motor rad, type-2 and mechPos
    fresh_s: float = 0.1             # raw sample age bound
    precheck_s: float = 0.3
    parameter_s: float = 0.2
    verify_s: float = 0.5

    def validate(self):
        values = (self.settled_velocity, self.position_tolerance, self.fresh_s,
                  self.precheck_s, self.parameter_s, self.verify_s)
        if not all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0 for v in values):
            raise ValueError('Zero transaction limits must be finite and positive')
        if self.position_tolerance > 0.1 or self.settled_velocity > 0.5:
            raise ValueError('Zero tolerance must stay <= 0.1 rad and settled velocity <= 0.5 rad/s')
        return self


@dataclass
class ZeroContext:
    """RX/TX observations for one TX pass (all times host monotonic seconds).

    sample: latest raw status (position, velocity, mode, fault_bits) or None.
    params: index -> (value bytes 4..7, receipt) of the latest type-17 replies.
    """
    host_disabled: bool
    sample: object = None
    sample_at: float = -math.inf
    params: dict = None
    blocked: str = ''


def decode_run_mode(value):
    return struct.unpack('<b', bytes(value[:1]))[0]


def decode_float(value):
    return struct.unpack('<f', bytes(value[:4]))[0]


class ZeroTransaction:
    def __init__(self, request_id, joint, started_at, limits=ZeroLimits()):
        self.request_id, self.joint = request_id, joint
        self.limits = limits
        self.started_at = started_at
        self.phase = 'precheck'
        self.deadline = started_at + limits.precheck_s
        self.written_at = None    # monotonic time the type-6 frame was submitted
        self.anchored = False     # post-zero feedback baseline re-anchored once
        self.abandoned = False
        self.result = None        # (state, message) once terminal
        self.read_at = None
        self.last_poll = -math.inf
        self.run_mode = None
        self.mech_pos = None

    @property
    def done(self):
        return self.result is not None

    @property
    def write_sent(self):
        return self.written_at is not None

    def finish(self, state, message):
        if self.result is None:
            self.result = (state, message)

    def abandon(self, reason):
        """Caller gave up waiting (service deadline); never sends type-6 afterwards."""
        self.abandoned = True
        self.finish(FAILED if self.write_sent else REJECTED, reason)

    def may_reanchor(self, received_at, position):
        """True once, for the first post-write raw sample that is near zero.

        Only this joint, only while this authorized transaction is verifying.
        Samples received before the write, or still far from zero (in-flight
        pre-zero replies), keep the normal feedback-jump check.
        """
        return (not self.done and self.write_sent and not self.anchored
                and received_at > self.written_at and math.isfinite(position)
                and abs(position) <= self.limits.position_tolerance)

    def _stopped(self, now, ctx, after):
        s = ctx.sample
        if s is None or not ctx.sample_at > after or now - ctx.sample_at > self.limits.fresh_s:
            return 'no fresh raw type-2 feedback received after the request'
        if s.fault_bits:
            return f'raw feedback reports fault bits 0x{s.fault_bits:02x}'
        if s.mode != 0:
            return f'raw status mode {s.mode} is not 0 (reset/disabled)'
        if not math.isfinite(s.velocity) or abs(s.velocity) > self.limits.settled_velocity:
            return f'raw velocity {s.velocity:+.4f} rad/s exceeds {self.limits.settled_velocity}'
        return ''

    def _reply(self, ctx, index):
        reply = (ctx.params or {}).get(index)
        if reply is None or self.read_at is None or reply[1] < self.read_at:
            return None
        return reply[0]

    def _read(self, now, index):
        self.read_at = now
        return [('read', index)]

    def step(self, now, ctx):
        """Advance; returns actions ('disable',), ('read', index) or ('zero',)."""
        if self.done:
            return []
        if self.abandoned:
            self.finish(FAILED if self.write_sent else REJECTED, 'Abandoned by caller')
            return []
        if ctx.blocked:
            if self.write_sent:
                self.finish(FAILED, f'{ctx.blocked} after the type-6 zero write; outcome unknown')
            else:
                self.finish(REJECTED, f'{ctx.blocked}; no zero frame sent')
            return []
        if self.phase == 'precheck':
            reason = 'joint is not host-disabled' if not ctx.host_disabled else self._stopped(
                now, ctx, self.started_at)
            if not reason:
                self.phase, self.deadline = 'run_mode', now + self.limits.parameter_s
                return self._read(now, RUN_MODE_INDEX)
            if now >= self.deadline:
                self.finish(REJECTED, f'Precheck failed: {reason}; no zero frame sent')
                return []
            return self._poll(now, ctx)
        if self.phase == 'run_mode':
            value = self._reply(ctx, RUN_MODE_INDEX)
            if value is None:
                if now >= self.deadline:
                    self.finish(REJECTED, 'run_mode (0x7005) read timed out; no zero frame sent')
                    return []
                retry = self._read(now, RUN_MODE_INDEX) if now - self.read_at >= POLL_INTERVAL_S else []
                return retry + self._poll(now, ctx)
            self.run_mode = decode_run_mode(value)
            if self.run_mode not in ADMITTED_RUN_MODES:
                name = RUN_MODE_NAMES.get(self.run_mode, 'unknown')
                self.finish(REJECTED, f'run_mode {self.run_mode} ({name}) is not admitted; only 0 '
                                      '(motion/MIT) or 5 (CSP); no zero frame sent')
                return []
            reason = ('joint is not host-disabled' if not ctx.host_disabled
                      else self._stopped(now, ctx, self.started_at))
            if reason:
                self.finish(REJECTED, f'State changed before the write: {reason}; no zero frame sent')
                return []
            self.phase, self.written_at = 'verify', now
            self.deadline = now + self.limits.verify_s
            return [('zero',)]
        if self.phase == 'verify':
            s = ctx.sample
            if s is not None and ctx.sample_at > self.written_at:
                if s.fault_bits:
                    self.finish(FAILED, f'Post-zero feedback reports fault bits 0x{s.fault_bits:02x}')
                    return []
                if (not self._stopped(now, ctx, self.written_at) and math.isfinite(s.position)
                        and abs(s.position) <= self.limits.position_tolerance):
                    self.phase, self.deadline = 'mech_pos', now + self.limits.parameter_s
                    return self._read(now, MECH_POS_INDEX)
            if now >= self.deadline:
                last = 'none' if s is None or not ctx.sample_at > self.written_at else (
                    f'position {s.position:+.4f} rad, status mode {s.mode}, velocity {s.velocity:+.4f}')
                self.finish(FAILED, 'No fresh post-zero raw feedback within '
                                    f'{self.limits.position_tolerance} rad of zero (last: {last}); '
                                    'coordinate state unknown, not retried')
                return []
            return self._poll(now, ctx)
        if self.phase == 'mech_pos':
            value = self._reply(ctx, MECH_POS_INDEX)
            if value is None:
                if now >= self.deadline:
                    self.finish(FAILED, 'mechPos (0x7019) readback timed out after the zero write; '
                                        'coordinate state unknown, not retried')
                    return []
                retry = self._read(now, MECH_POS_INDEX) if now - self.read_at >= POLL_INTERVAL_S else []
                return retry + self._poll(now, ctx)
            self.mech_pos = decode_float(value)
            if not math.isfinite(self.mech_pos) or abs(self.mech_pos) > self.limits.position_tolerance:
                self.finish(FAILED, f'mechPos readback {self.mech_pos:+.4f} rad is not within '
                                    f'{self.limits.position_tolerance} rad of zero; not retried')
                return []
            reason = self._stopped(now, ctx, self.written_at)
            s = ctx.sample
            if reason or not math.isfinite(s.position) or abs(s.position) > self.limits.position_tolerance:
                self.finish(FAILED, f'Post-zero raw feedback no longer valid: '
                                    f'{reason or "position left the zero tolerance"}')
                return []
            self.finish(COMPLETED, f'Zero verified: run_mode {self.run_mode}, raw position '
                                   f'{s.position:+.4f} rad, mechPos {self.mech_pos:+.4f} rad')
            return []
        return []

    def _poll(self, now, ctx):
        """Solicit a status reply (RobStride answers commands only) with a plain
        disable of an already host-disabled joint; never clears faults."""
        if ctx.host_disabled and now - self.last_poll >= POLL_INTERVAL_S:
            self.last_poll = now
            return [('disable',)]
        return []
