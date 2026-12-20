"""Run Booster's pre-trained K1 walking policy in MuJoCo, without booster_deploy.

The policy file (``policies/k1_walk.pt``) is Booster's own. Everything it needs
at run time is reproduced here from booster_deploy (commit 7bb1462):
``tasks/locomotion/locomotion.py`` (K1LocomotionPolicyCfg) and
``tasks/locomotion/robots/k1/__init__.py`` (K1WalkControllerCfg). Run on the
same command sequence, Booster's controller and this one produce the same
actions to within float rounding.

Policy contract
  rate      50 Hz policy, 500 Hz PD (decimation 10)
  input     10 stacked frames of a 69-value observation, oldest first (690):
              base angular velocity, body frame       3
              projected gravity                       3
              command vx, vy, yaw rate                3
              joint position - default (policy order) 20
              joint velocity * 0.1   (policy order)   20
              previous action        (policy order)   20
            The first frame is repeated to fill the history.
  output    20 actions (head joints are not driven by the policy)
  target    default + 0.25 * action, right elbow pitch action offset -0.2,
            then a low-pass filter: target_f += 0.8 * (target - target_f)
  torque    clip(kp * (target_f - q) - kd * qd, effort limit), every 2 ms

Usage
  python booster/k1_walk.py                        # headless, prints speeds
  python booster/k1_walk.py --video runs/k1_walk.mp4
  python booster/k1_walk.py --viewer               # type "vx vy wz" + Enter

Kicking (--kick <checkpoint>): a gated kick policy trained by k1_mjlab
(Booster-K1-Kick) instead of k1_walk.pt. Its walk part is k1_walk.pt
unchanged, so in walk mode this runs k1_walk.pt itself; in kick mode it adds
the kick observations (k1_mjlab/kick.py) and plays the kick clip. A ball is
added to the scene. In the viewer, "k" stops, stands --settle seconds, puts
the ball in front of the striking foot and kicks; at the clip's end the robot
walks again (standing). Needs mjlab (k1_mjlab's clip and math), so run it
with mjlab/.venv and PYTHONPATH=booster; on macOS the viewer needs mjpython:

  DYLD_LIBRARY_PATH=$(mjlab/.venv/bin/python -c "import sysconfig; \
      print(sysconfig.get_config_var('LIBDIR'))") PYTHONPATH=booster \
  mjlab/.venv/bin/mjpython booster/k1_walk.py --viewer \
      --kick runs/antioch/k1_kick/kick_v1/model_4999.pt
  python booster/k1_walk.py --kick <model.pt>      # headless: stand, kick, walk
"""

from __future__ import annotations

import argparse
import select
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import torch
from k1_contract import (  # booster/, this script's folder, is on sys.path
    ACTION_FILTER,
    ACTION_SCALE,
    ARM_FIX_JOINT,
    ARM_FIX_OFFSET,
    CHECKPOINT,
    CLIP,
    DECIMATION,
    DEFAULT_POS,
    DOF_VEL_SCALE,
    EFFORT_LIMIT,
    HISTORY,
    JOINTS,
    KD,
    KICK_POLICY,
    KP,
    MJCF,
    POLICY_DT,
    POLICY_JOINTS,
    POLICY_TO_MJ,
    VX_RANGE,
    VY_MAX,
    VYAW_MAX,
)

INIT_BASE = [0.0, 0.0, 0.6, 1.0, 0.0, 0.0, 0.0]  # pos, quat (w x y z)
NQ = 7 + len(JOINTS)  # the robot's qpos (free joint + joints); a ball follows
NV = 6 + len(JOINTS)


def projected_gravity(quat_wxyz: np.ndarray) -> np.ndarray:
    """World gravity direction (0, 0, -1) expressed in the body frame."""
    w, x, y, z = quat_wxyz
    # Third row of R^T, negated: R^T @ (0, 0, -1).
    return -np.array([
        2 * (x * z - w * y),
        2 * (y * z + w * x),
        1 - 2 * (x * x + y * y),
    ], dtype=np.float32)


class K1WalkPolicy:
    """Observation history, inference and target shaping for k1_walk.pt."""

    def __init__(self, checkpoint: Path = CHECKPOINT) -> None:
        model = torch.jit.load(str(checkpoint), map_location="cpu").eval()
        self.actor = model.actor
        self.reset()

    def reset(self) -> None:
        self.history: np.ndarray | None = None
        self.last_action = np.zeros(len(POLICY_JOINTS), dtype=np.float32)
        self.filtered_target = DEFAULT_POS.copy()

    def observation(self, data: mujoco.MjData, command) -> np.ndarray:
        q = data.qpos[7:NQ].astype(np.float32)
        qd = data.qvel[6:NV].astype(np.float32)
        obs = np.concatenate([
            data.qvel[3:6].astype(np.float32),  # free joint: body-frame ang vel
            projected_gravity(data.qpos[3:7].astype(np.float32)),
            np.asarray(command, dtype=np.float32),
            (q - DEFAULT_POS)[POLICY_TO_MJ],
            qd[POLICY_TO_MJ] * DOF_VEL_SCALE,
            self.last_action,
        ])
        return np.clip(obs, -CLIP, CLIP)

    def step(self, data: mujoco.MjData, command) -> np.ndarray:
        """One 50 Hz policy step. Returns joint position targets (MJCF order)."""
        obs = self.observation(data, command)
        if self.history is None:
            self.history = np.repeat(obs[None], HISTORY, axis=0)
        else:
            self.history = np.roll(self.history, -1, axis=0)
            self.history[-1] = obs
        with torch.inference_mode():
            action = self.infer(data, torch.from_numpy(self.history.reshape(-1))).numpy()
        action = np.clip(action, -CLIP, CLIP).astype(np.float32)
        self.last_action = action.copy()

        action_mj = np.zeros(len(JOINTS), dtype=np.float32)
        action_mj[POLICY_TO_MJ] = action
        action_mj[ARM_FIX_JOINT] -= ARM_FIX_OFFSET
        scale_mj = np.zeros(len(JOINTS), dtype=np.float32)
        scale_mj[POLICY_TO_MJ] = ACTION_SCALE
        target = DEFAULT_POS + action_mj * scale_mj
        self.filtered_target += ACTION_FILTER * (target - self.filtered_target)
        return self.filtered_target.copy()

    def infer(self, data: mujoco.MjData, history: torch.Tensor) -> torch.Tensor:
        return self.actor(history)


def make_sim(ball: bool = False) -> tuple[mujoco.MjModel, mujoco.MjData]:
    if ball:  # the kick ball (k1_mjlab/ball.py), last in the model, parked
        from k1_mjlab.ball import ball_spec

        spec = mujoco.MjSpec.from_file(str(MJCF))
        spec.attach(ball_spec(), frame=spec.worldbody.add_frame())
        model = spec.compile()
    else:
        model = mujoco.MjModel.from_xml_path(str(MJCF))
    model.opt.timestep = POLICY_DT / DECIMATION
    names = [model.joint(i + 1).name for i in range(len(JOINTS))]
    assert names == JOINTS, f"MJCF joint order changed: {names}"
    data = mujoco.MjData(model)
    reset_robot(model, data)
    return model, data


def reset_robot(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Default pose at the origin, at rest; a ball goes back to its parking spot."""
    mujoco.mj_resetData(model, data)
    # float32 like booster_deploy, so both start from bit-identical states.
    data.qpos[:NQ] = np.concatenate([INIT_BASE, DEFAULT_POS]).astype(np.float32)
    mujoco.mj_forward(model, data)


def pd_step(model: mujoco.MjModel, data: mujoco.MjData, target: np.ndarray) -> None:
    """Advance one policy period: DECIMATION physics steps of joint PD."""
    for _ in range(DECIMATION):
        q = data.qpos[7:NQ].astype(np.float32)
        qd = data.qvel[6:NV].astype(np.float32)
        data.ctrl[:] = np.clip(KP * (target - q) - KD * qd, -EFFORT_LIMIT, EFFORT_LIMIT)
        mujoco.mj_step(model, data)


class K1KickPolicy(K1WalkPolicy):
    """A gated kick policy from k1_mjlab (Booster-K1-Kick checkpoint).

    Walk mode runs k1_walk.pt itself (the gated network's walk part is its
    weights, unchanged). Kick mode feeds the network what it was trained on
    (k1_mjlab/kick.py, env_cfg.make_k1_kick_env_cfg): the walk frames with a
    zero command, the 129 kick observations, and the mode one-hot [0, 1]; the
    gated first layer adds the kick weights' part. The clip plays one frame
    per step from frame 0, laid onto the robot where the kick starts.
    """

    def __init__(self, checkpoint: str, walk_checkpoint: Path = CHECKPOINT) -> None:
        from k1_mjlab.kick import FUTURE_FRAMES, policy_clip
        from k1_mjlab.kick_clip import TRACKED_BODIES, KickClip

        super().__init__(walk_checkpoint)
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)["actor_state_dict"]
        self.weights = {k: v.float() for k, v in state.items()}
        self.clip = KickClip(policy_clip(checkpoint), JOINTS, [], TRACKED_BODIES, "cpu")  # the policy's own
        self.future = FUTURE_FRAMES
        self.policy_ids = torch.as_tensor(POLICY_TO_MJ)
        self.default = torch.as_tensor(DEFAULT_POS, dtype=torch.float32)
        self.kicking = False
        self.physical_ball = True  # False: the ball stays parked; the kick sees a virtual one
        self.virtual_ball = None

    def reset(self) -> None:
        super().reset()
        self.kicking = False

    # --- the kick ---------------------------------------------------------

    def start_kick(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """Lay the clip onto the robot and put the ball where the clip's
        strike meets it (kick.py TaskModeCommand._resample_command, with
        frame 0, no aim and no ball noise)."""
        from mjlab.utils.lab_api.math import quat_apply, quat_inv, quat_mul, yaw_quat

        root = torch.as_tensor(data.qpos[:7], dtype=torch.float32)[None]
        clip_yaw = yaw_quat(self.clip.body_quat_w[0, 0][None])
        self.align_quat = quat_mul(yaw_quat(root[:, 3:7]), quat_inv(clip_yaw))
        self.align_pos = root[:, :3] - quat_apply(self.align_quat, self.clip.body_pos_w[0, 0][None])
        self.align_pos[:, 2] = 0.0  # the floor
        ball = quat_apply(self.align_quat, self.clip.ball_pos_w[None]) + self.align_pos
        ball[:, 2] = self.ball_radius
        if self.physical_ball:
            data.qpos[NQ:NQ + 7] = np.concatenate([ball[0].numpy(), [1.0, 0.0, 0.0, 0.0]])
            data.qvel[NV:NV + 6] = 0.0
            mujoco.mj_forward(model, data)
        else:  # where the real one would be (kick.py physical_ball=False)
            self.virtual_ball = ball[0].numpy().copy()
        self.clip_t = 0
        self.kicking = True

    @property
    def ball_radius(self) -> float:
        from k1_mjlab.ball import BALL_RADIUS

        return BALL_RADIUS

    def kick_observation(self, root_pos, root_quat, ball_pos) -> torch.Tensor:
        """The actor's 129 kick numbers, as kick.py's kick_value computes
        them (torch, (1, .) rows)."""
        from k1_contract import DOF_VEL_SCALE
        from mjlab.utils.lab_api.math import (
            matrix_from_quat,
            quat_apply_inverse,
            quat_inv,
            quat_mul,
        )

        clip = self.clip
        frame = lambda k: clip.frame(torch.tensor([self.clip_t + k]))  # noqa: E731
        ids = self.policy_ids
        ref_joint_pos = [clip.joint_pos[frame(k)][:, ids] - self.default[ids] for k in self.future]
        inv = quat_inv(root_quat)
        ref_ori = [
            matrix_from_quat(quat_mul(inv, quat_mul(self.align_quat, clip.body_quat_w[frame(k), 0])))[..., :2]
            .reshape(-1, 6)
            for k in self.future
        ]
        ref_joint_vel = clip.joint_vel[frame(0)][:, ids] * DOF_VEL_SCALE
        ball_pos_b = quat_apply_inverse(root_quat, ball_pos - root_pos)
        aim = torch.zeros(1, 2)  # aim angle 0, reserved 0
        return torch.cat([*ref_joint_pos, *ref_ori, ref_joint_vel, ball_pos_b, aim], dim=1)

    # --- one policy step ------------------------------------------------------

    def step(self, data: mujoco.MjData, command) -> np.ndarray:
        target = super().step(data, (0.0, 0.0, 0.0) if self.kicking else command)
        if self.kicking:  # next frame of the clip; at its end, back to walk
            self.clip_t += 1
            if self.clip_t >= self.clip.num_frames:
                self.kicking = False
        return target

    def infer(self, data: mujoco.MjData, history: torch.Tensor) -> torch.Tensor:
        if not self.kicking:
            return self.actor(history)  # k1_walk.pt itself
        f32 = lambda x: torch.as_tensor(x, dtype=torch.float32)[None]  # noqa: E731
        ball_pos = data.qpos[NQ:NQ + 3] if self.physical_ball else self.virtual_ball
        kick = self.kick_observation(f32(data.qpos[:3]), f32(data.qpos[3:7]), f32(ball_pos))
        return self.gated_forward(history[None], kick)[0]

    def gated_forward(self, walk: torch.Tensor, kick: torch.Tensor) -> torch.Tensor:
        """gated.py's network in kick mode (gate 1): the walk part plus the
        kick part in the first layer, then the shared layers, mean action."""
        w = self.weights
        h = walk @ w["mlp.0.loco.weight"].T + w["mlp.0.loco.bias"]
        h = h + kick @ w["mlp.0.kick.weight"].T + w["mlp.0.kick_bias"]
        for i in (2, 4, 6):
            h = torch.nn.functional.elu(h) @ w[f"mlp.{i}.weight"].T + w[f"mlp.{i}.bias"]
        return h


def stance_error_now(model: mujoco.MjModel, data: mujoco.MjData, policy: "K1KickPolicy") -> float:
    """The feet's front/back offset minus the clip's first frame's (m)."""
    from k1_mjlab import stance_gate as G

    left, right = (model.body(b).id for b in G.FEET)
    return float(G.stance_error(data.xpos[left], data.xpos[right], data.qpos[3:7],
                                G.clip_stance_dx(policy.clip)))


def stance_gate_steps(model: mujoco.MjModel, data: mujoco.MjData, policy: "K1KickPolicy",
                      on_step=None) -> tuple[int, float]:
    """The stance gate before a kick (k1_mjlab/stance_gate.py), from a robot
    already stopped: re-step until the feet stand as in the clip's first
    frame (or MAX_RESTEPS). on_step() runs after every policy step (e.g. to
    film). Returns (re-steps taken, final stance error in m)."""
    from k1_mjlab import stance_gate as G

    def error() -> float:
        return stance_error_now(model, data, policy)

    resteps = 0
    while abs(error()) > G.STANCE_TOL and resteps < G.MAX_RESTEPS:
        resteps += 1
        for i in range(round(G.RESTEP_TOTAL_S / POLICY_DT)):
            pd_step(model, data, policy.step(data, (G.restep_vx(i * POLICY_DT), 0.0, 0.0)))
            if on_step is not None:
                on_step()
            if fallen(data):
                return resteps, error()
    return resteps, error()


def fallen(data: mujoco.MjData) -> bool:
    """Booster's safety stop: body tilted more than 60 degrees."""
    return projected_gravity(data.qpos[3:7].astype(np.float32))[2] > -0.5


# Default headless schedule: (seconds, (vx, vy, wz), label).
SCHEDULE = [
    (2.0, (0.0, 0.0, 0.0), "stand"),
    (5.0, (0.5, 0.0, 0.0), "vx 0.5"),
    (5.0, (1.0, 0.0, 0.0), "vx 1.0"),
    (4.0, (0.0, 0.3, 0.0), "vy 0.3"),
    (4.0, (0.3, 0.0, 1.0), "turn 1.0"),
    (2.0, (0.0, 0.0, 0.0), "stand"),
]


def run_headless(video: str | None, actions_out: str | None) -> int:
    model, data = make_sim()
    policy = K1WalkPolicy()
    renderer = cam = frames = None
    if video:
        renderer = mujoco.Renderer(model, 480, 640)
        cam = mujoco.MjvCamera()
        cam.distance, cam.elevation, cam.azimuth = 2.2, -15, 135
        frames = []
    actions = []
    step = 0
    for seconds, cmd, label in SCHEDULE:
        start_xy = data.qpos[:2].copy()
        yaw_rate, height = [], []
        n = round(seconds / POLICY_DT)
        for _ in range(n):
            if fallen(data):
                print(f"FELL at t={step * POLICY_DT:.2f}s during '{label}'")
                return 1
            target = policy.step(data, cmd)
            actions.append(policy.last_action)
            pd_step(model, data, target)
            step += 1
            yaw_rate.append(data.qvel[5])
            height.append(data.qpos[2])
            if renderer is not None and step % 2 == 0:  # 25 fps
                cam.lookat[:] = data.qpos[:3]
                renderer.update_scene(data, cam)
                frames.append(renderer.render())
        speed = np.linalg.norm(data.qpos[:2] - start_xy) / seconds
        print(f"{label:9s} cmd={cmd}  avg planar speed={speed:.2f} m/s  "
              f"yaw rate={np.mean(yaw_rate[n // 4:]):+.2f} rad/s  "
              f"base z={np.mean(height):.3f} m")
    if actions_out:
        np.save(actions_out, np.array(actions))
    if renderer is not None:
        import imageio.v2 as imageio
        Path(video).parent.mkdir(parents=True, exist_ok=True)
        imageio.mimwrite(video, frames, fps=25)
        print(f"wrote {video}")
    return 0


def run_headless_kick(checkpoint: str, settle: float, video: str | None,
                      walk_vx: float = 0.0, walk_s: float = 2.0, ball: bool = True,
                      gate: bool = False) -> int:
    """(Walk at walk_vx for walk_s,) stand or stop for settle seconds, kick,
    stand, walk: does the kick work outside mjlab? ball=False: no ball to
    touch, the kick sees a virtual one. gate: the stance gate before the kick
    (stance_gate_steps). A fall ends the run; the video keeps 1.5 s more of it."""
    model, data = make_sim(ball=True)
    policy = K1KickPolicy(checkpoint)
    policy.physical_ball = ball
    renderer = cam = frames = None
    if video:
        renderer = mujoco.Renderer(model, 480, 640)
        cam = mujoco.MjvCamera()
        cam.distance, cam.elevation, cam.azimuth = 2.5, -15, 135
        frames = []
    stand = round(settle / POLICY_DT)
    phases = [(round(walk_s / POLICY_DT), (walk_vx, 0.0, 0.0), f"vx {walk_vx}", False)] if walk_vx else []
    phases += [(stand, (0.0, 0.0, 0.0), "stop" if walk_vx else "stand", False),
               (policy.clip.num_frames, None, "kick", True),
              (round(2.0 / POLICY_DT), (0.0, 0.0, 0.0), "stand", False),
              (round(3.0 / POLICY_DT), (0.5, 0.0, 0.0), "vx 0.5", False)]
    step, peak, ball0, fell = 0, 0.0, None, None

    def record():
        if renderer is not None and step % 2 == 0:
            cam.lookat[:] = data.qpos[:3]
            renderer.update_scene(data, cam)
            frames.append(renderer.render())

    def record_step():  # one more policy step taken
        nonlocal step
        step += 1
        record()

    for n, cmd, label, kick in phases:
        if kick and gate:
            resteps, err = stance_gate_steps(model, data, policy, record_step)
            print(f"        stance gate: {resteps} re-step(s), stance error {err:+.3f} m")
        if kick:
            print(f"        speed at kick start {np.linalg.norm(data.qvel[:2]):.2f} m/s")
            policy.start_kick(model, data)
            ball0 = data.qpos[NQ:NQ + 2].copy() if ball else None
        for _ in range(n):
            if fallen(data):
                fell = label
                print(f"FELL at t={step * POLICY_DT:.2f}s during '{label}'")
                for _ in range(round(1.5 / POLICY_DT)):  # the fall, for the video
                    pd_step(model, data, policy.step(data, cmd if cmd is not None else (0.0, 0.0, 0.0)))
                    step += 1
                    record()
                break
            pd_step(model, data, policy.step(data, cmd))
            step += 1
            peak = max(peak, float(np.linalg.norm(data.qvel[NV:NV + 2])))
            record()
        if fell is not None:
            break
        print(f"{label:7s} done at t={step * POLICY_DT:5.2f}s  base z={data.qpos[2]:.3f} m  "
              f"mode={'kick' if policy.kicking else 'walk'}")
        if kick:
            print(f"        ball peak speed so far {peak:.2f} m/s")
    if ball0 is not None and fell is None:
        travel = data.qpos[NQ:NQ + 2] - ball0
        print(f"ball travelled {np.linalg.norm(travel):.2f} m, peak speed {peak:.2f} m/s")
    if renderer is not None:
        import imageio.v2 as imageio
        Path(video).parent.mkdir(parents=True, exist_ok=True)
        imageio.mimwrite(video, frames, fps=25)
        print(f"wrote {video}")
    return 1 if fell is not None else 0


def parse_command(line: str):
    """ "vx [vy [wz]]" -> clipped (vx, vy, wz), or None."""
    try:
        values = [float(w) for w in line.split()][:3]
    except ValueError:
        return None
    if not values:
        return None
    vx, vy, wz = values + [0.0] * (3 - len(values))
    return [float(np.clip(vx, *VX_RANGE)), float(np.clip(vy, -VY_MAX, VY_MAX)),
            float(np.clip(wz, -VYAW_MAX, VYAW_MAX))]


def run_viewer(kick_checkpoint: str | None = None, settle: float = 1.0, gate: bool = False) -> int:
    import mujoco.viewer

    from k1_mjlab import stance_gate as G

    model, data = make_sim(ball=kick_checkpoint is not None)
    policy = K1KickPolicy(kick_checkpoint) if kick_checkpoint else K1WalkPolicy()
    cmd = [0.0, 0.0, 0.0]
    countdown = -1  # policy steps until a requested kick starts (or its stance check)
    restep_t, resteps = -1, 0  # gate: steps into the current re-step (-1: none), re-steps taken
    was_kicking = False
    print('Type "vx vy wz" and Enter to change the command '
          f"(vx {VX_RANGE}, |vy|<={VY_MAX}, |wz|<={VYAW_MAX}); \"s\" stops, \"q\" quits."
          + (' "k" kicks.' if kick_checkpoint else ""))
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.elevation = -20
        while viewer.is_running():
            t0 = time.time()
            kicking = bool(getattr(policy, "kicking", False)) or countdown >= 0 or restep_t >= 0
            if select.select([sys.stdin], [], [], 0)[0]:
                line = sys.stdin.readline().strip().lower()
                if not line:  # an empty line (or end of input)
                    pass
                elif line in ("q", "quit"):
                    break
                elif line in ("k", "kick"):
                    if not kick_checkpoint:
                        print("no kick policy: start with --kick <checkpoint>")
                    elif kicking:
                        print("already kicking")
                    else:
                        cmd = [0.0, 0.0, 0.0]
                        countdown, resteps = round(settle / POLICY_DT), 0
                        print(f"stopping; kick in {settle:.1f} s")
                elif kicking:
                    print("kicking; type the command again after the kick")
                elif line in ("s", "stop"):
                    cmd = [0.0, 0.0, 0.0]
                    print("command", cmd)
                elif (new := parse_command(line)) is not None:
                    cmd = new
                    print("command", cmd)
                else:
                    print('expected numbers, e.g. "0.5 0 0"' + (', or "k"' if kick_checkpoint else ""))
            if countdown == 0:
                err = stance_error_now(model, data, policy)
                if gate and abs(err) > G.STANCE_TOL and resteps < G.MAX_RESTEPS:
                    resteps += 1
                    restep_t = 0
                    print(f"feet {100 * err:+.0f} cm off the clip's stance: re-step {resteps}")
                else:
                    policy.start_kick(model, data)
                    print(f"kick! (feet {100 * err:+.0f} cm off the clip's stance)")
            if countdown >= 0:
                countdown -= 1
            if restep_t >= 0:  # walk the re-step, then check again
                cmd = [G.restep_vx(restep_t * POLICY_DT), 0.0, 0.0]
                restep_t += 1
                if restep_t * POLICY_DT >= G.RESTEP_TOTAL_S:
                    restep_t, countdown, cmd = -1, 0, [0.0, 0.0, 0.0]
            if fallen(data):
                print("fell; resetting")
                reset_robot(model, data)
                policy.reset()
                cmd, countdown, restep_t = [0.0, 0.0, 0.0], -1, -1
            pd_step(model, data, policy.step(data, cmd))
            now_kicking = bool(getattr(policy, "kicking", False))
            if was_kicking and not now_kicking:
                print("kick done; walking (standing). type a command")
            was_kicking = now_kicking
            viewer.cam.lookat[:] = data.qpos[:3]
            viewer.sync()
            time.sleep(max(0.0, POLICY_DT - (time.time() - t0)))
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--viewer", action="store_true", help="interactive MuJoCo viewer")
    p.add_argument("--video", help="write an mp4 of the headless schedule")
    p.add_argument("--save-actions", help="save the policy outputs to .npy")
    p.add_argument("--kick", metavar="CHECKPOINT", nargs="?", const=str(KICK_POLICY),
                   help="a gated kick policy; --kick alone: policies/k1_kick.pt (its clip is read from it)")
    p.add_argument("--settle", type=float, default=1.0, help="seconds to stand before a kick")
    p.add_argument("--walk-vx", type=float, default=0.0,
                   help="headless --kick: first walk at this speed for --walk-s, then stop --settle s")
    p.add_argument("--walk-s", type=float, default=2.0,
                   help="headless --kick: seconds of walking at --walk-vx (sets the gait phase at the stop)")
    p.add_argument("--stance-gate", action="store_true",
                   help="--kick: before each kick, re-step until the feet stand as in the clip "
                        "(k1_mjlab/stance_gate.py)")
    p.add_argument("--no-ball", action="store_true",
                   help="headless --kick: no ball to touch; the kick sees a virtual one where it would be")
    args = p.parse_args()
    if args.viewer:
        return run_viewer(args.kick, args.settle, args.stance_gate)
    if args.kick:
        return run_headless_kick(args.kick, args.settle, args.video, args.walk_vx, args.walk_s,
                                 ball=not args.no_ball, gate=args.stance_gate)
    return run_headless(args.video, args.save_actions)


if __name__ == "__main__":
    sys.exit(main())
