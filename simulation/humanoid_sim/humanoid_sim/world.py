"""Thread-safe MuJoCo world shared by the simulated peripheral nodes.

One physics thread steps the model. Two clock modes:

* Wall clock (default): steps at real-time pace, sensor stamps are host time and
  no /clock is published. The deployed nodes measure input age, deadlines and
  IMU timeouts against host time, so they run unmodified. If stepping falls
  behind, simulated time slows down rather than skipping physics;
  ``overruns`` counts these events.
* Simulation clock (``sim_clock=True``, launch ``sim_time:=true``): every stamp
  is simulated time (``clock_ns``, starting at the host time of construction
  and advancing exactly one timestep per step, also across resets), published
  on /clock after every step, and the loop is paced at ``real_time_factor``.
  Nodes run with use_sim_time, so a slow host or a deliberately slow factor
  changes nothing they observe; sensor stamps always match the motion.

Every access to ``data`` must hold ``lock``. Callers should copy what they need
and release it quickly; rendering happens outside the lock.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import threading
import sys
import time

import mujoco
import numpy as np

from . import diag
from . import model_builder as mb
from .ankle_linkage import AnkleLinkage
from .motor_model import MotorBank, speed_torque_range


@dataclass
class HeadServoConfig:
    """Hobby-servo model: rate-limited setpoint tracked by a stiff PD loop.

    Defaults match the STS3215 + D435 pan-tilt head in humanoid_full_body_description
    (neck_yaw_joint: ±100 deg = ±1.7453 rad, rated speed 4.7 rad/s).
    """

    kp: float = 20.0
    kd: float = 0.3
    max_speed_rad_s: float = 4.7
    min_angle_rad: float = -1.7453
    max_angle_rad: float = 1.7453


@dataclass
class TargetMotion:
    """Side-to-side sweep of the mocap face target; amplitude 0 keeps it still."""

    amplitude_m: float = 0.4
    period_s: float = 8.0


@dataclass
class JointSnapshot:
    names: list[str]
    position: np.ndarray
    velocity: np.ndarray
    effort: np.ndarray
    stamp_ns: int
    sampled_mono: float


@dataclass
class ImuSnapshot:
    gyro: np.ndarray  # rad/s, sensor frame
    accel: np.ndarray  # m/s^2 specific force, sensor frame (+Z up at rest)
    quat_wxyz: np.ndarray | None  # sensor-to-world, None when unavailable
    stamp_ns: int


class SimWorld:
    """Owns MjModel/MjData, the motor bank and the physics thread."""

    def __init__(self, model: mujoco.MjModel, motors: MotorBank, *,
                 head: HeadServoConfig | None = None,
                 target_motion: TargetMotion | None = None,
                 base_held: bool = True, settle_s: float = 2.0,
                 pause_on_control_fault: bool = False,
                 imu_writer=None, sim_clock: bool = False,
                 real_time_factor: float = 1.0, motor_speed_limits: bool = True) -> None:
        self.model = model
        self.data = mujoco.MjData(model)
        self.motors = motors
        self.lock = threading.RLock()
        self.overruns = 0
        if not real_time_factor > 0.0:
            raise ValueError('real_time_factor must be positive')
        self.sim_clock = bool(sim_clock)
        self.real_time_factor = float(real_time_factor)
        self._step_ns = int(round(model.opt.timestep * 1e9))
        self.clock_ns = time.time_ns()  # Simulated time (sim_clock mode).
        # Called with clock_ns after every paced step, outside the lock (/clock).
        self.clock_callback = None
        self.steps = 0
        self.reset_count = 0  # bumped by reset(); odometry re-anchors on change
        self.settle_s = float(settle_s)
        self.pause_on_control_fault = pause_on_control_fault
        self.control_fault: str | None = None
        # Optional shared-segment writer for the out-of-process IMU publisher.
        self.imu_writer = imu_writer
        # Optional kinematic-state writer for the out-of-process stereo renderer.
        self.state_writer = None

        self.joint_names = list(motors.joint_names)
        self._qpos = np.array([model.joint(n).qposadr[0] for n in self.joint_names])
        self._qvel = np.array([model.joint(n).dofadr[0] for n in self.joint_names])
        self._act = np.array([model.actuator(mb.actuator_name(n)).id for n in self.joint_names])
        # Four-bar ankles: the motor law runs on the motor side of the linkage (ankle_linkage.py).
        self._linkage = [AnkleLinkage(motors.limits[n].ankle_mapping) if motors.limits[n].ankle_mapping else None
                         for n in self.joint_names]
        self._motor_torque = [motors.limits[n].max_torque for n in self.joint_names]
        # Torque-speed limit (motor_model.speed_torque_range), applied at the motor output every physics step.
        self._no_load = [motors.limits[n].no_load_speed if motor_speed_limits else math.inf
                         for n in self.joint_names]
        self._ratio = np.ones(len(self.joint_names))  # d motor / d joint of the last step
        self._weld = model.equality(mb.BASE_WELD).id
        self._base_joint = model.body(mb.BASE_BODY).jntadr[0]
        # /sim/push: a world-frame force on the base until _push_until_ns (simulated clock; 0 = none).
        self._push_body = model.body(mb.BASE_BODY).id
        self._push_force = np.zeros(3)
        self._push_until_ns = 0
        # /sim/assist (TEST ONLY): steadies the base -- horizontal damping and an uprighting torque.
        self._assist = False
        self.assist_lin_kd, self.assist_rot_kp, self.assist_rot_kd = 150.0, 250.0, 25.0

        self.head = head
        self._pitch_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'head_pitch_joint')
        self._pitch_target = 0.0  # Optional camera starts holding its calibrated neutral.
        self._pitch_ref = 0.0
        if self._pitch_joint >= 0:
            self._pitch_qpos = model.jnt_qposadr[self._pitch_joint]
            self._pitch_act = model.actuator('head_pitch_servo').id
        self._head_target: float | None = None
        self._head_ref = 0.0
        if head is not None:
            self._head_act = model.actuator(mb.HEAD_ACTUATOR).id
            self._head_qpos = model.joint(mb.HEAD_JOINT).qposadr[0]
            self._head_qvel = model.joint(mb.HEAD_JOINT).dofadr[0]
        self.target_motion = target_motion
        self._target_mocap = None
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, mb.TARGET_BODY) >= 0:
            self._target_mocap = model.body(mb.TARGET_BODY).mocapid[0]
            self._target_home = model.body(mb.TARGET_BODY).pos.copy()

        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.recorder = None  # Opt-in overnight collection; normal runs unchanged.
        self.reset(base_held=base_held)

    # ------------------------------------------------------------ lifecycle
    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name='mujoco_physics', daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def _run(self) -> None:
        from .thread_setup import configure_thread
        configure_thread('imu_source')
        # Wall period per step (real_time_factor only under the simulation clock).
        dt = self.model.opt.timestep / getattr(self, 'real_time_factor', 1.0)
        next_step = time.monotonic()
        while not self._stop.is_set():
            now = time.monotonic()
            if now < next_step:
                if next_step - now > 1.0:
                    # A deadline this far ahead is never a pacing decision (dt is
                    # milliseconds); a stalled simulation clock here was seen under
                    # WSL2. Log it and re-anchor the pacing to now.
                    self.pacing_resets = getattr(self, 'pacing_resets', 0) + 1
                    print(f'[mujoco_physics] pacing deadline {next_step - now:.3f} s ahead; '
                          f're-anchoring (reset {self.pacing_resets})', file=sys.stderr, flush=True)
                    next_step = now
                    continue
                # Bounded sleeps: a stuck sleep would otherwise stop the simulation silently.
                time.sleep(min(next_step - now, 0.05))
                continue
            diag.record('step_late_ms', (now - next_step) * 1e3)
            self.step(now)
            diag.record('step_ms', (time.monotonic() - now) * 1e3)
            callback = getattr(self, 'clock_callback', None)
            if callback is not None:
                callback(self.clock_ns)
            next_step += dt
            finished = time.monotonic()
            if next_step < finished:
                self.overruns += 1
                # Discard historical deadlines without adding a full period
                # after a slow step, which already consumed its time budget.
                next_step = max(now + dt, finished)
                if next_step <= finished:
                    # Give executor threads an opportunity without replaying
                    # missed steps or imposing another full-period sleep.
                    time.sleep(0)

    # -------------------------------------------------------------- physics
    def step(self, now_mono: float) -> None:
        model, data = self.model, self.data
        dt = model.opt.timestep
        with self.lock:
            self.motors.expire(now_mono)
            if (self.pause_on_control_fault and not self.data.eq_active[self._weld]
                    and not self.motors.motion_ready(now_mono)):
                if self.control_fault is None:
                    self.control_fault = 'Motor control lost: ' + self.motors.readiness_failure(now_mono)
                    # Report here: the backend's report runs on a simulated-time
                    # timer, which never fires again once the clock stops.
                    print(f'[mujoco_physics] Physics paused at sim {self.clock_ns * 1e-9:.3f} s: '
                          f'{self.control_fault}', file=sys.stderr, flush=True)
            if self.control_fault is not None:
                # A simulation diagnostic stop: preserve the exact failure pose.
                # Never continue an expired target or automatically re-arm.
                for joint in self.joint_names:
                    self.motors.disable(joint)
                data.ctrl[:] = 0.0
                model.actuator_biasprm[:, 1:3] = 0.0
                self._write_imu_snapshot()
                return
            if self.recorder is not None:
                self.recorder.before_step()
            for i, joint in enumerate(self.joint_names):
                q = float(data.qpos[self._qpos[i]])
                self.motors.seed_reference(joint, q)
                sp = self.motors.setpoint(joint, q, dt)
                act = self._act[i]
                linkage = self._linkage[i]
                if linkage is None:
                    # force = ctrl + bias1*q + bias2*qdot = kp*(q_ref-q) + kd*(dq_ref-qdot) + tau_ff
                    data.ctrl[act] = sp.kp * sp.q_ref + sp.kd * sp.dq_ref + sp.tau_ff
                    model.actuator_biasprm[act, 1] = -sp.kp
                    model.actuator_biasprm[act, 2] = -sp.kd
                    model.actuator_forcerange[act] = speed_torque_range(
                        self._motor_torque[i], self._no_load[i], float(data.qvel[self._qvel[i]]))
                    continue
                # As motor_control_hybrid: only the position target is converted to the motor angle; kp, kd,
                # velocity and feedforward torque reach the motor unchanged. Motor law, linearised about q:
                #   tau_m = kp*(m_ref - m(q) - J*(q' - q)) + kd*(dq_ref - J*q') + tau_ff,  tau_joint = J*tau_m
                motor, ratio = linkage.motor(q)
                m_ref, _ = linkage.motor(sp.q_ref, motor)
                linkage.motor(q, motor)  # keep the branch at the current pose
                self._ratio[i] = ratio
                data.ctrl[act] = ratio * (sp.kp * (m_ref - motor + ratio * q) + sp.kd * sp.dq_ref + sp.tau_ff)
                model.actuator_biasprm[act, 1] = -ratio * ratio * sp.kp
                model.actuator_biasprm[act, 2] = -ratio * ratio * sp.kd
                # The motor's torque range at its own speed (J * joint rate), seen at the joint (tau = J * tau_m).
                low, high = speed_torque_range(self._motor_torque[i], self._no_load[i],
                                               ratio * float(data.qvel[self._qvel[i]]))
                model.actuator_forcerange[act] = sorted((ratio * low, ratio * high))
            if self.head is not None:
                self._apply_head(dt)
            if self._pitch_joint >= 0:
                self._apply_pitch(dt)
            if self._target_mocap is not None and self.target_motion is not None:
                self._move_target()
            if self._push_until_ns:
                active = self.clock_ns < self._push_until_ns
                data.xfrc_applied[self._push_body, :3] = self._push_force if active else 0.0
                if not active:
                    self._push_until_ns = 0
            assist = self._assist_wrench() if self._assist else None
            if assist is not None:
                data.xfrc_applied[self._push_body] += assist
            mujoco.mj_step(model, data)
            if assist is not None:
                data.xfrc_applied[self._push_body] -= assist
            self.clock_ns += self._step_ns
            self.sample_stamp_ns = self.clock_ns if self.sim_clock else time.time_ns()
            self.sampled_mono = time.monotonic()
            self._write_imu_snapshot()
            if self.state_writer is not None:
                try:
                    self.state_writer.write(self.sample_stamp_ns, data.qpos, data.mocap_pos, data.mocap_quat)
                except (ValueError, BufferError):
                    pass  # Segment closed during shutdown.
            self.steps += 1
            if self.recorder is not None:
                self.recorder.after_step()

    def _write_imu_snapshot(self) -> None:
        """Publish this step's IMU state to the shared segment, if configured."""
        if self.imu_writer is None:
            return
        data = self.data
        head = self.head is not None
        try:
            self.imu_writer.write(
                self.sample_stamp_ns,
                data.sensor(mb.IMU_GYRO).data,
                data.sensor(mb.IMU_ACCEL).data,
                data.sensor(mb.IMU_QUAT).data,
                self.control_fault is not None,
                head_gyro=data.sensor(mb.HEAD_GYRO).data if head else None,
                head_accel=data.sensor(mb.HEAD_ACCEL).data if head else None)
        except (ValueError, BufferError):
            # Segment closed during shutdown; the publisher stops on its own.
            pass

    def _apply_head(self, dt: float) -> None:
        cfg, act = self.head, self._head_act
        if self._head_target is None:
            # Servo released (PWM off): limp, and restart ramps from the measured angle.
            self._head_ref = float(self.data.qpos[self._head_qpos])
            self.data.ctrl[act] = 0.0
            self.model.actuator_biasprm[act, 1:3] = 0.0
            return
        error = self._head_target - self._head_ref
        step = min(abs(error), cfg.max_speed_rad_s * dt)
        self._head_ref += math.copysign(step, error)
        self.data.ctrl[act] = cfg.kp * self._head_ref
        self.model.actuator_biasprm[act, 1] = -cfg.kp
        self.model.actuator_biasprm[act, 2] = -cfg.kd

    def _apply_pitch(self, dt: float) -> None:
        act = self._pitch_act
        if self._pitch_target is None:
            self._pitch_ref = float(self.data.qpos[self._pitch_qpos])
            self.data.ctrl[act] = 0.0
            self.model.actuator_biasprm[act, 1:3] = 0.0
            return
        error = self._pitch_target - self._pitch_ref
        max_speed = self.head.max_speed_rad_s if self.head is not None else 4.7
        self._pitch_ref += math.copysign(min(abs(error), max_speed * dt), error)
        self.data.ctrl[act] = 20.0*self._pitch_ref
        self.model.actuator_biasprm[act, 1:3] = [-20.0,-0.3]

    def set_pitch_target(self, angle: float | None) -> None:
        with self.lock:
            if self._pitch_joint >= 0:
                if angle is None:
                    self._pitch_target = None
                else:
                    lo, hi = self.model.jnt_range[self._pitch_joint]
                    if lo >= hi:
                        lo, hi = -1.0472, 0.7854
                    self._pitch_target = float(np.clip(angle, lo, hi))

    def _move_target(self) -> None:
        motion = self.target_motion
        offset = 0.0
        if motion.amplitude_m and motion.period_s > 0.0:
            offset = motion.amplitude_m * math.sin(2.0 * math.pi * self.data.time / motion.period_s)
        self.data.mocap_pos[self._target_mocap] = self._target_home + np.array([offset, 0.0, 0.0])

    # ------------------------------------------------------------- controls
    def set_assist(self, enabled: bool) -> None:
        """TEST ONLY: steady the base (horizontal damping + uprighting torque) while enabled."""
        with self.lock:
            self._assist = bool(enabled)

    @property
    def assist(self) -> bool:
        return self._assist

    def _assist_wrench(self) -> np.ndarray:
        """World-frame [force, torque] on the base: -kd * horizontal velocity, and a torque rotating the base's up
        axis towards world +z (kp * angle about the axis) damped by -kd * angular velocity."""
        d, j = self.data, self._base_joint
        qv = self.model.jnt_dofadr[j]
        lin = d.qvel[qv:qv + 3]
        omega_body = d.qvel[qv + 3:qv + 6]
        rot = d.xmat[self._push_body].reshape(3, 3)
        up = rot[:, 2]
        axis = np.cross(up, [0.0, 0.0, 1.0])
        s = float(np.linalg.norm(axis))
        angle = math.atan2(s, float(up[2]))
        rot_err = axis / s * angle if s > 1e-9 else np.zeros(3)
        wrench = np.zeros(6)
        wrench[:2] = -self.assist_lin_kd * lin[:2]
        wrench[3:] = self.assist_rot_kp * rot_err - self.assist_rot_kd * (rot @ omega_body)
        return wrench

    def push(self, force_world, duration_s: float) -> None:
        """Apply a world-frame force (N) to the base body for duration_s of simulated time (tests)."""
        with self.lock:
            self._push_force = np.asarray(force_world, dtype=float)[:3].copy()
            self._push_until_ns = self.clock_ns + max(1, int(float(duration_s) * 1e9))

    def reset(self, base_held: bool = True) -> None:
        """Return to the spawn pose with all motors disabled.

        The limp legs swing for about a second after spawning. Physics is
        pre-rolled for ``settle_s`` so the nodes first see a robot at rest,
        which the policy's gyro calibration requires.
        """
        with self.lock:
            self.control_fault = None
            self.reset_count += 1
            self._push_until_ns = 0
            self._assist = False
            self.data.xfrc_applied[:] = 0.0
            mujoco.mj_resetData(self.model, self.data)
            for i, linkage in enumerate(self._linkage):
                if linkage is not None:
                    linkage.reset(float(self.data.qpos[self._qpos[i]]))
            for joint in self.joint_names:
                self.motors.disable(joint)
            self._head_target = None
            self._pitch_target = 0.0
            self._pitch_ref = 0.0
            self.data.eq_active[self._weld] = 1 if base_held else 0
            mujoco.mj_forward(self.model, self.data)
            self.sample_stamp_ns = self.clock_ns if self.sim_clock else time.time_ns()
            self.sampled_mono = time.monotonic()
            start = time.monotonic()
            for _ in range(int(self.settle_s / self.model.opt.timestep)):
                self.step(start)

    def set_base_held(self, held: bool) -> None:
        """Engage or release the virtual gantry.

        Engaging first moves the base back to its spawn pose at rest so the weld
        does not yank the robot across the scene; joint angles are kept.
        """
        with self.lock:
            if held:
                adr = self.model.jnt_qposadr[self._base_joint]
                dof = self.model.jnt_dofadr[self._base_joint]
                self.data.qpos[adr:adr + 7] = self.model.qpos0[adr:adr + 7]
                self.data.qvel[dof:dof + 6] = 0.0
            self.data.eq_active[self._weld] = 1 if held else 0
            mujoco.mj_forward(self.model, self.data)

    def base_held(self) -> bool:
        with self.lock:
            return bool(self.data.eq_active[self._weld])

    def set_head_target(self, angle: float | None) -> None:
        """Command the head servo angle in rad, or None to release it."""
        with self.lock:
            if angle is not None and self.head is not None:
                angle = min(max(angle, self.head.min_angle_rad), self.head.max_angle_rad)
            self._head_target = angle

    # ------------------------------------------------------------ snapshots
    def joint_snapshot(self) -> JointSnapshot:
        with self.lock:
            return JointSnapshot(
                names=list(self.joint_names),
                position=self.data.qpos[self._qpos].copy(),
                velocity=self.data.qvel[self._qvel].copy(),
                # Motor torque, as the CAN backend reports it (also for four-bar ankles).
                effort=self.data.actuator_force[self._act] / np.where(np.abs(self._ratio) > 1e-3,
                                                                       self._ratio, 1.0),
                stamp_ns=self.sample_stamp_ns, sampled_mono=self.sampled_mono,
            )

    def body_imu(self) -> ImuSnapshot:
        with self.lock:
            return ImuSnapshot(gyro=self.data.sensor(mb.IMU_GYRO).data.copy(),
                               accel=self.data.sensor(mb.IMU_ACCEL).data.copy(),
                               quat_wxyz=self.data.sensor(mb.IMU_QUAT).data.copy(),
                               stamp_ns=self.sample_stamp_ns)

    def head_imu(self) -> ImuSnapshot:
        with self.lock:
            return ImuSnapshot(gyro=self.data.sensor(mb.HEAD_GYRO).data.copy(),
                               accel=self.data.sensor(mb.HEAD_ACCEL).data.copy(),
                               quat_wxyz=None, stamp_ns=self.sample_stamp_ns)

    def head_angle(self) -> float:
        with self.lock:
            return float(self.data.qpos[self._head_qpos])

    def foot_contacts(self) -> tuple[np.ndarray, np.ndarray]:
        with self.lock:
            heights = np.array([self.data.site(name).xpos[2] for name in mb.FOOT_SITES])
            forces = np.zeros(2)
            floor = self.model.geom('floor').id
            geoms = [self.model.geom(side + '_foot_collision_box').id for side in ('left', 'right')]
            wrench = np.zeros(6)
            for i in range(self.data.ncon):
                contact = self.data.contact[i]
                pair = {contact.geom1, contact.geom2}
                if floor not in pair:
                    continue
                for side, geom in enumerate(geoms):
                    if geom in pair:
                        mujoco.mj_contactForce(self.model, self.data, i, wrench)
                        forces[side] += max(0., wrench[0])
            return heights, forces

    def teleport_base(self, dx: float, dy: float, dyaw: float = 0.0) -> None:
        """TEST ONLY (/sim/teleport): move the free base by (dx, dy) and turn it by dyaw about z.

        Joint angles are kept; the world-frame linear velocity turns with the base, the
        body-frame angular velocity needs no change.
        """
        with self.lock:
            adr = self.model.jnt_qposadr[self._base_joint]
            dof = self.model.jnt_dofadr[self._base_joint]
            self.data.qpos[adr] += dx
            self.data.qpos[adr + 1] += dy
            if dyaw:
                turn = np.array([math.cos(dyaw / 2), 0.0, 0.0, math.sin(dyaw / 2)])
                quat = np.zeros(4)
                mujoco.mju_mulQuat(quat, turn, self.data.qpos[adr + 3:adr + 7].copy())
                self.data.qpos[adr + 3:adr + 7] = quat
                c, s = math.cos(dyaw), math.sin(dyaw)
                vx, vy = self.data.qvel[dof], self.data.qvel[dof + 1]
                self.data.qvel[dof], self.data.qvel[dof + 1] = c * vx - s * vy, s * vx + c * vy
            mujoco.mj_forward(self.model, self.data)

    def base_state(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Ground-truth base position, orientation (wxyz), linear and angular velocity.

        Velocities are in the world frame (MuJoCo free-joint linear velocity is
        world-frame; angular velocity is body-frame and rotated here).
        """
        with self.lock:
            adr = self.model.jnt_qposadr[self._base_joint]
            dof = self.model.jnt_dofadr[self._base_joint]
            pos = self.data.qpos[adr:adr + 3].copy()
            quat = self.data.qpos[adr + 3:adr + 7].copy()
            lin = self.data.qvel[dof:dof + 3].copy()
            ang_body = self.data.qvel[dof + 3:dof + 6].copy()
        ang = np.zeros(3)
        mujoco.mju_rotVecQuat(ang, ang_body, quat)
        return pos, quat, lin, ang
