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

HERE = Path(__file__).resolve().parent
MJCF = HERE / "assets" / "K1" / "K1_22dof.xml"
CHECKPOINT = HERE / "policies" / "k1_walk.pt"

POLICY_DT = 0.02
DECIMATION = 10

# MJCF joint order (= Booster's "real" order and the actuator order).
JOINTS = [
    "aahead_yaw_joint", "aahead_pitch_joint",
    "aaleft_shoulder_pitch_joint", "left_shoulder_roll_joint",
    "left_elbow_pitch_joint", "left_elbow_yaw_joint",
    "aaright_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_elbow_pitch_joint", "right_elbow_yaw_joint",
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_pitch_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_pitch_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
]
DEFAULT_POS = np.array([
    0, 0,
    0.2, -1.25, 0, -0.5,
    0.2, 1.25, 0, 0.5,
    -0.15, 0, 0, 0.3, -0.15, 0,
    -0.15, 0, 0, 0.3, -0.15, 0,
], dtype=np.float32)
KP = np.array([
    4, 4,
    20, 20, 20, 20,
    20, 20, 20, 20,
    100, 100, 100, 100, 65, 65,
    100, 100, 100, 100, 65, 65,
], dtype=np.float32)
KD = np.array([
    1, 1,
    2, 2, 2, 2,
    2, 2, 2, 2,
    2, 2, 2, 2, 1, 1,
    2, 2, 2, 2, 1, 1,
], dtype=np.float32)
EFFORT_LIMIT = np.array([
    6, 6,
    14, 14, 14, 14,
    14, 14, 14, 14,
    30, 20, 15, 35, 24, 15,
    30, 20, 15, 35, 24, 15,
], dtype=np.float32)

# Order of the policy's joint inputs and outputs (IsaacLab breadth-first order).
POLICY_JOINTS = [
    "aaleft_shoulder_pitch_joint", "aaright_shoulder_pitch_joint",
    "left_hip_pitch_joint", "right_hip_pitch_joint",
    "left_shoulder_roll_joint", "right_shoulder_roll_joint",
    "left_hip_roll_joint", "right_hip_roll_joint",
    "left_elbow_pitch_joint", "right_elbow_pitch_joint",
    "left_hip_yaw_joint", "right_hip_yaw_joint",
    "left_elbow_yaw_joint", "right_elbow_yaw_joint",
    "left_knee_pitch_joint", "right_knee_pitch_joint",
    "left_ankle_pitch_joint", "right_ankle_pitch_joint",
    "left_ankle_roll_joint", "right_ankle_roll_joint",
]
POLICY_TO_MJ = np.array([JOINTS.index(n) for n in POLICY_JOINTS])

HISTORY = 10
ACTION_SCALE = 0.25
DOF_VEL_SCALE = 0.1
ACTION_FILTER = 0.8
ARM_FIX_JOINT = JOINTS.index("right_elbow_pitch_joint")
ARM_FIX_OFFSET = 0.2
CLIP = 100.0

# Command ranges used by Booster's joystick mapping.
VX_RANGE = (-0.3, 1.6)
VY_MAX = 0.3
VYAW_MAX = 1.8

INIT_BASE = [0.0, 0.0, 0.6, 1.0, 0.0, 0.0, 0.0]  # pos, quat (w x y z)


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
        q = data.qpos[7:].astype(np.float32)
        qd = data.qvel[6:].astype(np.float32)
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
            action = self.actor(torch.from_numpy(self.history.reshape(-1))).numpy()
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


def make_sim() -> tuple[mujoco.MjModel, mujoco.MjData]:
    model = mujoco.MjModel.from_xml_path(str(MJCF))
    model.opt.timestep = POLICY_DT / DECIMATION
    names = [model.joint(i + 1).name for i in range(model.njnt - 1)]
    assert names == JOINTS, f"MJCF joint order changed: {names}"
    data = mujoco.MjData(model)
    # float32 like booster_deploy, so both start from bit-identical states.
    data.qpos[:] = np.concatenate([INIT_BASE, DEFAULT_POS]).astype(np.float32)
    mujoco.mj_forward(model, data)
    return model, data


def pd_step(model: mujoco.MjModel, data: mujoco.MjData, target: np.ndarray) -> None:
    """Advance one policy period: DECIMATION physics steps of joint PD."""
    for _ in range(DECIMATION):
        q = data.qpos[7:].astype(np.float32)
        qd = data.qvel[6:].astype(np.float32)
        data.ctrl[:] = np.clip(KP * (target - q) - KD * qd, -EFFORT_LIMIT, EFFORT_LIMIT)
        mujoco.mj_step(model, data)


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


def run_viewer() -> int:
    import mujoco.viewer

    model, data = make_sim()
    policy = K1WalkPolicy()
    cmd = [0.0, 0.0, 0.0]
    print('Type "vx vy wz" and Enter to change the command '
          f"(vx {VX_RANGE}, |vy|<={VY_MAX}, |wz|<={VYAW_MAX}).")
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.elevation = -20
        while viewer.is_running():
            t0 = time.time()
            if select.select([sys.stdin], [], [], 0)[0]:
                try:
                    vx, vy, wz = map(float, sys.stdin.readline().split())
                    cmd = [float(np.clip(vx, *VX_RANGE)),
                           float(np.clip(vy, -VY_MAX, VY_MAX)),
                           float(np.clip(wz, -VYAW_MAX, VYAW_MAX))]
                    print("command", cmd)
                except ValueError:
                    print('expected three numbers, e.g. "0.5 0 0"')
            if fallen(data):
                print("fell; resetting")
                data.qpos[:] = np.concatenate([INIT_BASE, DEFAULT_POS])
                data.qvel[:] = 0
                mujoco.mj_forward(model, data)
                policy.reset()
            pd_step(model, data, policy.step(data, cmd))
            viewer.cam.lookat[:] = data.qpos[:3]
            viewer.sync()
            time.sleep(max(0.0, POLICY_DT - (time.time() - t0)))
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--viewer", action="store_true", help="interactive MuJoCo viewer")
    p.add_argument("--video", help="write an mp4 of the headless schedule")
    p.add_argument("--save-actions", help="save the policy outputs to .npy")
    args = p.parse_args()
    return run_viewer() if args.viewer else run_headless(args.video, args.save_actions)


if __name__ == "__main__":
    sys.exit(main())
