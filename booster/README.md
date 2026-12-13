# Booster K1

Work on the Booster K1 for RoboCup: start from Booster's own walking policy and
train a kick from it.

## Contents

| Path | What it is | Source |
|---|---|---|
| `assets/K1/K1_22dof.xml` + `meshes/` | K1 MuJoCo model, 22 joints | `booster_assets` (BSD-3), see `UPSTREAM.txt` |
| `policies/k1_walk.pt` | Booster's pre-trained K1 walking policy (TorchScript) | `booster_deploy` (Apache-2.0), see `UPSTREAM.txt` |
| `k1_walk.py` | Runs `k1_walk.pt` in MuJoCo with no dependency on `booster_deploy` | ours |

The files copied from Booster are unchanged. Each folder's `UPSTREAM.txt` names
the upstream commit, so later changes upstream can be compared with `git diff`.

## Run the walking policy

```bash
uv venv booster/.venv --python 3.11
uv pip install --python booster/.venv/bin/python torch mujoco numpy imageio imageio-ffmpeg
```

```bash
booster/.venv/bin/python booster/k1_walk.py                                # headless, prints tracking
booster/.venv/bin/python booster/k1_walk.py --video runs/videos/k1_walk.mp4
booster/.venv/bin/python booster/k1_walk.py --viewer                       # type "vx vy wz" + Enter
```

The headless run walks through standing, 0.5 and 1.0 m/s forward, 0.3 m/s
sideways and a 1.0 rad/s turn. On 2026-12-12 it measured 0.40, 0.93 and 0.27 m/s
and 1.07 rad/s, with no falls.

## Policy contract

These are the inputs and outputs any policy must match to run on the K1 through
`booster_deploy`. A kick policy fine-tuned from `k1_walk.pt` has to keep them.

- 50 Hz policy, joint PD at 500 Hz.
- Input: 10 stacked frames of 69 values, oldest first. Each frame holds:
  - base angular velocity (body frame), 3 values;
  - projected gravity, 3;
  - command vx, vy and yaw rate, 3;
  - joint position minus default, 20;
  - joint velocity × 0.1, 20;
  - previous action, 20.
- Output: 20 actions; the head is not driven.
- Target = default + 0.25 × action, with −0.2 on the right elbow pitch action.
  The target is then low-pass filtered with factor 0.8.
- `k1_walk.py` holds the exact joint order, default pose, gains and effort limits.

`k1_walk.py` was checked against Booster's own controller. Fed the same MuJoCo
state at every step, the two gave actions within 3e-6 of each other over 900
steps.
