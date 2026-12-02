# Full-body humanoid URDF

The full-body humanoid as two URDFs, a light **simplified** model and the original **detailed** CAD meshes.
Both have the same kinematics and mass properties; only the meshes differ. Each folder is a self-contained ROS 2 package,
and the two have different package names, so they can be built side by side. The URDFs also work without ROS.

| Folder | Package | Contents |
|---|---|---|
| [`simplified/`](simplified) | `humanoid_full_body_simplified` | [`urdf/full_body.urdf.xacro`](simplified/urdf/full_body.urdf.xacro), the **editable source** (about 210 lines: one macro call per link and joint); [`urdf/full_body.urdf`](simplified/urdf/full_body.urdf), expanded from the xacro; `meshes/visual/` and `meshes/collision/`, one mesh of each per link |
| [`detailed/`](detailed) | `humanoid_full_body_detailed` | [`urdf/full_body.urdf`](detailed/urdf/full_body.urdf), the CAD export with one visual/collision per part (about 14,500 lines); `meshes/cad/`, 1,086 CAD part meshes |
| [`config/`](config) | – | [`motors_full_body.yaml`](config/motors_full_body.yaml), the motor registry for the full body (simulation): 10 leg motors and 8 arm motors, see "Motors" below |

After editing the xacro, regenerate the expanded file with `cd simplified && xacro urdf/full_body.urdf.xacro -o urdf/full_body.urdf`.
Changes to joints or masses must be made in **both** folders.

The MoveIt 2 / RViz2 / MuJoCo setup, and the script that generates the simplified meshes from the CAD parts, are on the
`sim-experimental-cyclonedds` branch (`humanoid_full_body_moveit_config`, `humanoid_full_body_description/scripts/`).

## Use

```bash
# ROS 2: put one or both folders in a workspace's src/ and build
colcon build --packages-select humanoid_full_body_simplified humanoid_full_body_detailed && source install/setup.bash
ros2 run robot_state_publisher robot_state_publisher --ros-args -p robot_description:="$(cat \
  install/humanoid_full_body_simplified/share/humanoid_full_body_simplified/urdf/full_body.urdf)"
# detailed: install/humanoid_full_body_detailed/share/humanoid_full_body_detailed/urdf/full_body.urdf
```

Without ROS (MuJoCo, PyBullet, Isaac, ...), replace `package://humanoid_full_body_simplified/` (or `..._detailed/`) in the
mesh paths with the folder's absolute path.
MuJoCo rejects STL files over 200,000 faces, and every simplified mesh is under that limit.
MuJoCo also names mesh assets by file name, and every mesh file name is unique.

## Pan-tilt head

An STS3215 + RealSense D435 pan-tilt head sits on the two top 1010 rails (both URDFs, between the `HEAD BEGIN/END`
markers). Its CAD and print files are in `mechanical/sts3215_d435_pantilt_dual_horn` on the `cyclonedds-default` branch;
`export_full_body_head.py` there writes the head meshes and the block into both URDFs and re-expands the xacro. Rerun it
rather than editing the block by hand.

```text
torso_link
└── head_base_link        head_mount_joint (fixed): x 0, y 0.0324, z 0.3914 (adapter plate on the rails, tray front
    │                     flush with the front rail)
    └── neck_yaw_link     neck_yaw_joint, z axis, ±100°, + turns the camera to the robot's left
        └── neck_pitch_link   neck_pitch_joint, x axis, ±75°, + tilts the camera up (axis 50 mm ahead of the yaw axis, 0.141 m above the plate)
            ├── camera_link   D435 depth origin, ROS convention (x forward, y left, z up)
            └── head_imu_link
```

- 0.605 kg in total. Printed parts are PETG at 60 % effective density; servos, camera and bearings use catalogue
  masses. Each head link has one visual mesh per material (off-white print, black servos, orange horns,
  aluminium D435, green board, steel bearings) and one collision mesh with every part.
- `camera_link` is the last camera frame in the URDF; the RealSense driver publishes the optical frames under it.
- MuJoCo: `make_mjcf.py` welds `neck_yaw_joint` and `neck_pitch_joint` (no STS3215 in the motor registry yet), so
  the MJCF keeps 18 motors and 22 hinges. The 10 s standing test still holds (tilt under 4°).

## MuJoCo (simplified, with motors)

```bash
cd simplified
python3 scripts/make_mjcf.py           # urdf/full_body.urdf -> mjcf/full_body.xml (rerun after URDF changes)
python3 scripts/stand.py --headless    # 10 s standing test; without --headless opens the viewer (macOS: mjpython)
```

- [`mjcf/full_body.xml`](simplified/mjcf/full_body.xml) (generated) is the robot on a free joint with one `<motor>` per motor,
  `gear="1"` (ctrl = torque in N·m) and `ctrlrange` = the motor's **peak** torque (not continuous):

  | Actuator | Joint | Motor | ctrlrange (N·m) |
  |---|---|---|---|
  | `*_hip1_motor`, `*_knee_motor` | hip pitch, knee | RS-04 | ±120 |
  | `*_hip2_motor`, `*_thigh_motor` | hip roll, hip yaw | RS-03 | ±60 |
  | `*_ankle_motor` | **`*_ankle_crank_joint`** (motor axis) | RS-02 | ±17 |
  | `*_shoulder_pitch_motor`, `*_shoulder_roll_motor` | arm | RS-03 | ±60 |
  | `*_shoulder_yaw_motor`, `*_elbow_motor` | arm | RS-02 | ±17 |

- **Ankle.** The RS-02 turns the four-bar crank, not the foot. Crank and rod are passive hinges, and an equality `connect`
  pins the rod's lower eye to the heel lever. MuJoCo therefore passes the 17 N·m through the real linkage geometry, so the foot
  torque varies with the ankle angle. Its PD acts on the crank angle (crank ≈ 0.98 × ankle near zero). The loop uses a
  near-hard `solimp` (0.99, 0.999); with the default it stretched about 6 mm under body weight and the robot fell.
- `*_upper_arm_twist_joint` is welded. Each sole is a 15 mm box contact. The robot collides only with the floor, with no
  self-collision.
- [`mjcf/scene.xml`](simplified/mjcf/scene.xml) adds the floor and lights.
- [`scripts/stand.py`](simplified/scripts/stand.py) holds the zero pose with joint PD, using the registry gains for every joint except the ankle.
  Standing still with no balance feedback is an inverted pendulum on the ankles (m·g·h ≈ 200 N·m/rad). The registry's
  ankle kp 20 tips the robot over within 2 s, so `stand.py` uses `--ankle-kp 150 --ankle-kd 3`. It then stands with about
  2° lean, using under 35% of peak torque.

## mjlab coordinate convention

The mjlab adapter in [`humanoid_mjlab/src/humanoid_mjlab/robot/model.py`](humanoid_mjlab/src/humanoid_mjlab/robot/model.py)
rotates the complete `torso_link` subtree by -90 degrees about Z relative to
`floating_base`. This makes the **mjlab floating-root frame +X forward, +Y left,
+Z up**, with identity root orientation at the standing reset. A forward velocity
command therefore uses positive `lin_vel_x` and zero `lin_vel_y`.

The source URDF/MJCF and all CAD link-local frames retain their original conventions
(torso +Y forward). Joint signs, inertias and ankle-linkage anchors are preserved.
Use the floating-root frame for mjlab velocity commands and heading calculations.

Verify the adapted model with `mjlab/.venv/bin/python -m humanoid_mjlab.robot.model`,
then run `mjlab/.venv/bin/python -m humanoid_mjlab.scripts.stand --headless` for the standing check.

## humanoid_mjlab: start here (setup, layout, daily commands)

### What changed for teammates (`sim-locomotion` after `b1400d91`)

The `humanoid_mjlab` package was split into folders, and a get-up task was added.
Walking behaves exactly as before: the full walking and navigation configs are
byte-identical to `b1400d91` (gait clock and support rewards included), and all of
its tests pass. What you need to change is how you call things:

| Before | Now |
|---|---|
| `python -m humanoid_mjlab.train` / `.play` | `python -m humanoid_mjlab.scripts.train` / `.scripts.play` |
| `python -m humanoid_mjlab.stand`, `.check_crouch`, `.fit_crouch` | `python -m humanoid_mjlab.scripts.stand`, `.scripts.check_crouch`, `.scripts.fit_crouch` |
| `python -m humanoid_mjlab.record_diagnostics`, `.evaluate_navigation` | `python -m humanoid_mjlab.scripts.record_diagnostics`, `.scripts.evaluate_navigation` |
| `python -m humanoid_mjlab.robot` | `python -m humanoid_mjlab.robot.model` |
| `python -m humanoid_mjlab.plan_path` | `python -m humanoid_mjlab.navigation.plan_path` |
| `from humanoid_mjlab.robot import ...` | `from humanoid_mjlab.robot.model import ...` |
| `from humanoid_mjlab.crouch import ...` | `from humanoid_mjlab.robot.crouch import ...` |
| `from humanoid_mjlab.env_cfg import make_env_cfg, ACTION_SCALE, ...` (settings) | `from humanoid_mjlab.tasks.walk.env_cfg import ...` |
| `from humanoid_mjlab.env_cfg import support_tracking, FixedVelocityCommand, ...` (functions, classes, `GAIT_*`) | `from humanoid_mjlab.tasks.walk.mdp import ...` |
| `from humanoid_mjlab.rl_cfg import make_rl_cfg` | `from humanoid_mjlab.tasks.walk.rl_cfg import make_rl_cfg` |
| `import humanoid_mjlab.tasks` (registers tasks) | unchanged |

Task names and log folders (`logs/rsl_rl/humanoid_forward`, `humanoid_navigation`)
are unchanged, so existing checkpoints load as before. Get-up logs go to
`logs/rsl_rl/humanoid_getup`.

Update an existing clone (a fast-forward on top of `b1400d91`):

```bash
git switch sim-locomotion
git pull --ff-only
```

Local commits or uncommitted edits on the old flat files (`env_cfg.py`, `crouch.py`,
`robot.py`, ...): commit them, then `git pull --rebase`. Git follows the renames, so
edits to `env_cfg.py` usually land in `tasks/walk/env_cfg.py` by themselves; code that
moved into `tasks/walk/mdp.py` (functions, command classes) needs moving by hand. Run
`humanoid_mjlab/smoke_test.sh` afterwards.

### Setup

mjlab is a separate, unmodified checkout at the repository root (`mjlab/`, ignored by
git) at the revision the Antioch runs used. `humanoid_mjlab` installs nothing of its own:
it runs from source with `PYTHONPATH=humanoid_mjlab/src` and mjlab's environment
(Python 3.13 via [uv](https://docs.astral.sh/uv/)). From the `embedded` root:

```bash
git clone https://github.com/mujocolab/mjlab.git mjlab
git -C mjlab checkout a982b2105607524dd5f3567e12ae6cbc325113de
(cd mjlab && uv sync)                  # mjlab/.venv: torch, mujoco-warp, rsl-rl, ...
export PYTHONPATH=humanoid_mjlab/src   # in every shell, or put it in your shell profile
```

### Check that everything runs

```bash
humanoid_mjlab/smoke_test.sh                  # CPU, about 2 minutes on a laptop
DEVICE=cuda:0 humanoid_mjlab/smoke_test.sh    # on Antioch
```

It runs every entry point once, small: unit tests, the model, crouch and get-up checks,
`fit_crouch`, a 2-iteration training run of each task (16 envs), then the navigation
benchmark, route following, a diagnostics video and `play` with those checkpoints.
Untrained checkpoints: it checks that things run, not that the robot walks. Outputs go
to a temporary folder; the repo is not touched. Run it after pulling and before pushing.
Unit tests alone: `mjlab/.venv/bin/python -m unittest discover -s humanoid_mjlab/tests`.

Training needs an NVIDIA GPU (Antioch). On a Mac the same environment runs on the CPU
with a few envs (pass `--gpu-ids None` to `train`), enough for config changes, checks
and short smoke runs (about 0.5 s per iteration with 16 envs).

### Layout

```text
humanoid_mjlab/
├── smoke_test.sh   run every entry point once
├── tests/          unittest: walking rewards, gait phase, support rewards, navigation,
│                   walk/get-up interface contract
└── src/humanoid_mjlab/
    ├── robot/          the robot as an mjlab entity
    │   ├── model.py    MJCF adaptation: +X-forward root, PD actuators, self-collision option
    │   └── crouch.py   walking reset pose (38 deg knees), leg gains, joint target bounds
    ├── tasks/          one folder per task; importing tasks/ registers them all
    │   ├── common.py   what every task shares (motor joints, timing, actor terms, foot sensor)
    │   ├── walk/       env_cfg.py (settings) · mdp.py (gait clock, commands, rewards) · rl_cfg.py (PPO)
    │   └── getup/      env_cfg.py (settings) · mdp.py (rewards, critic obs) · rl_cfg.py (PPO)
    │                   · start_pool.py (resting start states: generation and reset event)
    ├── navigation/     plan_path.py (RRT*) · path_follower.py
    └── scripts/        entry points: python -m humanoid_mjlab.scripts.<name>
                        train · play · stand · check_crouch · fit_crouch · check_getup
                        make_getup_start_pool
                        record_diagnostics · evaluate_navigation
```

Where to put a change:

- a tuning value (weight, scale, threshold, range): the constants at the top of the
  task's `env_cfg.py`, or `make_env_cfg()` there;
- a new reward, observation or command function: the task's `mdp.py`, then wire it in
  `env_cfg.py`;
- PPO settings: the task's `rl_cfg.py`;
- anything that must stay the same for walking and get-up (motor joints, timing, the
  shared actor terms, the robot and its default pose): `tasks/common.py` or `robot/`.
  `tests/test_task_contract.py` fails if the two tasks drift apart;
- a new task: a new folder `tasks/<name>/` with the same three files, registered in
  `tasks/__init__.py`.

### Daily commands

```bash
# train (Antioch); TensorBoard: tensorboard --logdir logs/rsl_rl
mjlab/.venv/bin/python -m humanoid_mjlab.scripts.train Mjlab-Velocity-Flat-Humanoid \
  --env.scene.num-envs 4096 --agent.logger tensorboard --agent.run-name my_run
# watch a checkpoint (native window with a display, otherwise a viser web viewer)
mjlab/.venv/bin/python -m humanoid_mjlab.scripts.play Mjlab-Velocity-Flat-Humanoid \
  --checkpoint-file logs/rsl_rl/humanoid_forward/<run>/model_<n>.pt
# gait video with plots (EGL on Linux, CGL on macOS; add --device cpu without a GPU)
mjlab/.venv/bin/python -m humanoid_mjlab.scripts.record_diagnostics \
  --checkpoint logs/rsl_rl/humanoid_forward/<run>/model_<n>.pt --output outputs/diag.mp4
```

## Get-up task (first version)

`Mjlab-Getup-Flat-Humanoid`: from a random fallen pose to standing on the feet. It is
built from scratch rather than from mjlab's velocity task, so none of the walking terms
carry over. The structure is complete and the environment trains end to end; reward
weights and action scale are first guesses to tune.

- **Shared with walking** (so the policies can be switched at run time; checked by
  `tests/test_task_contract.py`): the 18 motor joints, the robot entity with its crouch
  default pose and PD gains, 2 ms physics / 50 Hz policy, and the five proprioceptive
  actor terms (body angular velocity, projected gravity, joint positions and velocities
  relative to the crouch, previous action).
- **Get-up only**:
  - actor: 60 inputs, the shared terms only: no velocity command and no root linear
    velocity, which the robot cannot measure; critic: plus root linear velocity, torso
    height and ground contacts (67),
  - action scale up to 1 rad per unit (walking 0.1-0.35),
  - self-collision on (`SELF_COLLISION`; walking keeps it off), with a penalty term,
  - resets: from a start pool of fallen poses already at rest on the floor (below), with
    a random heading and a ±0.2 m floor offset per reset,
  - rewards: torso height, uprightness, standing on the feet only, non-foot ground contact
    once risen, plus action-rate, joint-velocity, torque, joint-limit and self-collision
    penalties,
  - only time-out (10 s) and NaN terminate: the robot starts fallen,
  - PPO as walking, but `init_std` 0.5 and 10,000 iterations.

### Start pool

Dropping the robot at every reset wasted the first ~1 s of each episode on the fall,
and about one drop in eight landed standing. The get-up task therefore resets from a
pool of fallen poses that have already come to rest (`tasks/getup/start_pool.py`):

1. `scripts/make_getup_start_pool.py` (once) drops robots with the "drop" reset: random
   orientation 0.1-0.2 m above the crouch height, motor joints within ±0.6 rad of the
   crouch (ankle joints stay at the four-bar's closed zero pose). The PD controllers
   hold that sampled pose while the robot falls. A state is kept the first time the robot
   has been at rest for 0.2 s (every joint < 0.1 rad/s, root < 0.05 m/s), unless it
   ended up standing (torso ≥ 0.45 m or within ~37° of upright); robots not at rest
   after 3 s are dropped. Defaults: 16,384 states (`START_POOL_*` in
   `tasks/getup/env_cfg.py`).
2. Every reset picks a random pool state, turns it to a random heading and shifts it on
   the floor (a resting pose stays at rest), with zero velocity.

A state is the torso height and orientation plus all 22 joint angles (including the
passive ankle joints, so the four-bar stays closed), and the 18 PD targets it came to
rest under; about 3 MB for 16k states. On CPU, 96% of drops are kept; poses are about
half face down and half face up (the box-shaped torso rarely rests on its side).

The pool is a generated file, not in git: `runs/getup_start_pool.pt` by default, or the
path in `$GETUP_START_POOL`. Generate it on the machine that trains; the get-up task
stops with an error that says how if the file is missing. It also writes
`runs/getup_start_pool.png` with 12 random states to look at.

### Train get-up on Antioch

See "Antioch (cloud GPU)" below for connecting. Inside a session shell:

```bash
export PYTHONPATH=/workspace/project/humanoid_mjlab/src                   # Antioch overrides it
DEVICE=cuda:0 humanoid_mjlab/smoke_test.sh                                # optional, ~2 min
$MJLAB_PYTHON -m humanoid_mjlab.scripts.make_getup_start_pool             # runs/getup_start_pool.pt + .png
$MJLAB_PYTHON -m humanoid_mjlab.scripts.check_getup                       # starts, physics, reward scale
$MJLAB_PYTHON -m humanoid_mjlab.scripts.train Mjlab-Getup-Flat-Humanoid \
  --env.scene.num-envs 4096 --agent.logger tensorboard --agent.run-name getup_pool_v1
```

Get-up logs to TensorBoard by default. Besides the reward terms (`Episode_Reward/`),
watch `Episode_Metrics/`: `standing_at_end` is the success rate (standing on the feet
when the 10 s episode ends), `standing_at_end_face_down` / `_face_up` split it by start
side, `stood_up` counts episodes that stood at any point, and `time_to_stand` is the
seconds until the first stand (10 when it never does). A rising reward with a flat
success rate means the policy found a way to score without standing.

Training follows HoST (Huang et al., RSS 2025): reward groups task / regularization /
post-task with one critic output each (`tasks/getup/multi_critic.py`; advantages
standardized per group, weighted task 3.33, regu 0.1, post 1), and two aids that relax
together whenever the envs being reset ended high (`tasks/getup/assist.py`): an upward
pull of 195 N on an upright torso, removed in five steps, and the action bound beta
(target = current angle + beta x action), from 1.0 down to 0.25. TensorBoard shows both
under `Curriculum/assist/`. On the robot the policy runs with beta 0.25 and no pull.

Watch checkpoints as videos (headless, also on Antioch): an mp4 grid of attempts from
pool starts, half face down and half face up, each labelled with when it first stood,
plus the success rate over 256 attempts. Videos go to `<run>/videos/`.

```bash
$MJLAB_PYTHON -m humanoid_mjlab.scripts.getup_video --checkpoint latest           # newest checkpoint
$MJLAB_PYTHON -m humanoid_mjlab.scripts.getup_video --run latest --every 1000     # progress over a run
$MJLAB_PYTHON -m humanoid_mjlab.scripts.getup_video --checkpoint logs/rsl_rl/humanoid_getup/<run>/model_2000.pt
```

## Antioch (cloud GPU)

Antioch is not a machine to SSH into: you start a *session* for an Antioch *project* and
run commands in its `sim` service. This repository is a project (`antioch.yaml` at the
root): an RTX PRO 6000 session whose image (`antioch/Dockerfile`) is Antioch's base
engine plus mjlab at the pinned revision in `/opt/mjlab` (`$MJLAB_PYTHON`,
`PYTHONPATH` and `MUJOCO_GL=egl` are set). Before every command your local
`humanoid_mjlab/` and `simplified/` are copied to `/workspace/project` and kept in sync
while a command is attached, so edit locally and rerun. Nothing comes back by itself:
copy results out with `antioch service cp` before releasing the session, which deletes
its files.

Everything below runs on your computer, from the `embedded` root, with the `antioch`
CLI signed in (`antioch auth login`; `antioch auth whoami` shows the organization).

Two things the session does that the commands below work around:

- It sets `PYTHONPATH` to `/workspace/project:/workspace/project/src` for every command,
  over the image's and `antioch.yaml`'s value, and that makes the outer
  `humanoid_mjlab/` folder hide the package. Every command exports it first.
- A command started by `antioch service exec` (or a shell) is stopped when that exec
  ends, `nohup`/`setsid` included, and the session has no tmux. So a training run lives
  exactly as long as the `exec` that started it: run that `exec` on your computer in a
  terminal that stays open (a local `tmux`, a terminal tab), and keep the computer
  awake. While an `exec` is attached the session counts as in use; with none attached
  it retires after `--idle-timeout` and deletes its files.

```bash
antioch session new --idle-timeout 2h       # first time or after a Dockerfile change: builds the image (minutes)
antioch session list                        # the session id, if you need --session
antioch service shell                       # interactive shell in the session (export PYTHONPATH first)
```

The start pool is not synced (`runs/` is git-ignored): upload yours, or generate it in
the session (30 s on the GPU):

```bash
antioch service exec -- mkdir -p /workspace/project/runs
antioch service cp runs/getup_start_pool.pt sim:/workspace/project/runs/getup_start_pool.pt
```

Train (terminal 1, stays open for the whole run; 10k iterations take about 2.5 h):

```bash
antioch service exec --no-tty -- bash -c 'cd /workspace/project && export PYTHONPATH=/workspace/project/humanoid_mjlab/src && $MJLAB_PYTHON -u -m humanoid_mjlab.scripts.train Mjlab-Getup-Flat-Humanoid --env.scene.num-envs 4096 --agent.run-name getup_baseline_v1 2>&1 | tee runs/train_getup_baseline_v1.log'
```

If that exec dies with the run unfinished, resume from its last checkpoint (saved every
50 iterations) with `--agent.resume True --agent.load-run <run directory name>`.

TensorBoard (terminals 2 and 3, then open http://127.0.0.1:6006):

```bash
antioch service exec --no-tty -- bash -c 'cd /workspace/project && $MJLAB_PYTHON -m tensorboard.main --logdir logs/rsl_rl --host 0.0.0.0 --port 6006'
```

```bash
antioch service ports --bind sim.tensorboard=127.0.0.1:6006 --serve
```

Videos of the run so far, then copy them to your computer:

```bash
antioch service exec --no-tty -- bash -c 'cd /workspace/project && export PYTHONPATH=/workspace/project/humanoid_mjlab/src && $MJLAB_PYTHON -m humanoid_mjlab.scripts.getup_video --run latest --every 1000'
```

```bash
antioch service cp sim:/workspace/project/logs/rsl_rl/humanoid_getup runs/antioch/humanoid_getup
```

Copy everything back, then release the session (it stops billing and deletes its files):

```bash
antioch service cp sim:/workspace/project/logs/rsl_rl/humanoid_getup runs/antioch/humanoid_getup
antioch service cp sim:/workspace/project/runs/train_getup_baseline_v1.log runs/antioch/
antioch session release
```

The session image is built from `antioch/Dockerfile` on the first `session new` and
reused while it is unchanged; editing synced files never rebuilds it.

## mjlab navigation training and evaluation

The navigation actor uses the same 68 inputs as forward walking: body-frame
linear and angular velocity, projected gravity, offsets and velocities for
18 motor joints, 18 previous actions, the three-value body-frame twist
command, and the two-value gait clock (sin, cos of the gait phase). The actor and critic use hidden layers of 768, 512, and 256 units.
PPO samples forward walking up to 0.5 m/s, turns up to ±0.6 rad/s, pivot turns,
and standing. The navigation rewards increase the weights of planar velocity
and yaw-rate tracking to 3 and use error scales of 0.25 m/s and 0.30 rad/s.
Each tracking term scores 3 at zero error. At an instantaneous error of
0.10 m/s or 0.10 rad/s the scores are 2.56 and 2.68, respectively. mjlab's
training logs divide the episode totals by the configured episode duration,
so short episodes can log low values even when individual steps track well.
The upright and roll/pitch terms remain active.

The Antioch run used mjlab revision `a982b2105607524dd5f3567e12ae6cbc325113de`.
With that checkout and its CUDA environment in `mjlab/`:

```bash
export PYTHONPATH=humanoid_mjlab/src MUJOCO_GL=disable
mjlab/.venv/bin/python -m humanoid_mjlab.scripts.train Mjlab-Velocity-Flat-Humanoid-Navigation \
  --env.scene.num-envs 2048 --agent.logger tensorboard --agent.run-name rrtstar_nav_v1
```

Set `CHECKPOINT` to a trained file under
`logs/rsl_rl/humanoid_navigation/<run>/model_*.pt`. Archived runs put weights in
`runs/<run>/checkpoints/` and recordings in `runs/<run>/videos/`. The benchmark reports
planar velocity and yaw-rate RMSE, mean tracking rewards, drift, and early
terminations for straight, slow, stop, walking turns, and pivot commands. Use `--profile forward` for a
checkpoint from the original forward task.

```bash
mjlab/.venv/bin/python -m humanoid_mjlab.scripts.evaluate_navigation benchmark \
  --checkpoint "$CHECKPOINT" --output /tmp/mjlab-benchmark.json
```

Plan and follow an obstacle detour on a static map. Map coordinates are in meters
and rectangles use `[xmin,ymin,xmax,ymax]`. The robot spawns at map `start`
with its default +X heading. Set `--clearance` to the footprint radius plus
the minimum separation you want during execution. RRT* keeps an additional
`--tracking-buffer` (0.25 m by default) from obstacles and map borders so the
robot has room for tracking error. With `--clearance 0.5`, planned segments
stay at least 0.75 m from those boundaries. A corridor must accommodate that
planning clearance on both sides. The path follower checks the simulated
root motion against the execution clearance on the virtual map. Goal success
means the root entered the goal tolerance. The walk-then-stop benchmark
measures braking.

```bash
cat > /tmp/mjlab-map.json <<'JSON'
{"bounds":[0,0,6,5],"obstacles":[[2.5,0,3.5,3]],"start":[1,1],"goal":[5,1]}
JSON
python -m humanoid_mjlab.navigation.plan_path /tmp/mjlab-map.json --clearance 0.5
mjlab/.venv/bin/python -m humanoid_mjlab.scripts.evaluate_navigation navigate /tmp/mjlab-map.json \
  --clearance 0.5 --checkpoint "$CHECKPOINT" --output /tmp/mjlab-navigation.json
```

Add `--follower pd` to steer toward a visible point ahead on the route and
damp turns using the measured yaw rate. This controller brakes before the
goal and requires a settled stop within the goal tolerance. To compare
stopping behavior across controllers, pass `--goal-hold 1` to both runs and
compare their goal-entry speeds and the distance traveled after entering
the goal tolerance.

## LIPM/DCM prior, MPC reference import & Sim2Real ROS 2 bridge

To connect `humanoid_mjlab` with the `sim-experimental-cyclonedds` LIPM MPC and
ROS 2 deployment stack (`PolicyWalkController` / `motor_control_hybrid`):

- **GPU-vectorized LIPM/DCM prior** (`humanoid_mjlab/lipm_dcm.py`):
  `lipm_dcm_capture` and `lipm_swing_foothold` compute batched Divergent Component
  of Motion (DCM) capture-feasibility and Raibert/LIPM foothold targets purely in
  PyTorch (no `scipy` or Pinocchio QP in the rollout loop, keeping 4096-env GPU
  throughput intact). Both rewards share the existing gait clock: a 1 s cycle,
  0.6 stance fraction, and 0.5 s between alternating steps (`humanoid_mjlab/gait.py`).
  Capture targets blend across planned double support; incorrect measured support
  earns no LIPM reward. Swing-foot XY follows a smooth lift-off-to-landing path,
  with a LIPM landing position latched in world coordinates at lift-off and tracking
  weighted toward touchdown. Existing foot-clearance rewards still handle height;
  this is a horizontal reference, not a full 3D swing planner. Stopping or resetting
  an environment invalidates its swing plan. The gait and contact rewards remain active.
- **Registered opt-in tasks** (`tasks/__init__.py`, `tasks/walk/env_cfg.py`):
  - `Mjlab-Velocity-Flat-Humanoid-LIPM`: adds the LIPM/DCM capture & foothold
    rewards onto the navigation baseline.
  - `Mjlab-Velocity-Flat-Humanoid-Sim2Real`: uses asymmetric Actor-Critic
    (drops privileged `base_lin_vel` from `actor` while retaining it in `critic`),
    enables actor observation noise (`enable_corruption = True`), keeps domain
    randomization events active (`push_robot`, `foot_friction`, `encoder_bias`,
    `base_com`), and includes the LIPM/DCM terms.
- **Offline LIPM-MPC trajectory bridge** (`humanoid_mjlab/mpc_ref.py`,
  `scripts/import_mpc_ref.py`): converts phase-binned `walk_ref.py` NPZ trajectories
  (`+Y` forward, `*_ankle_joint`) into exact MuJoCo closed-chain
  `*_ankle_crank_joint` / `*_ankle_rod_joint` targets on `simplified/mjcf/full_body.xml`,
  and provides `PhaseReferenceTracker` with linear annealing.
- **ROS 2 contract & ONNX exporter** (`humanoid_mjlab/sim2real_bridge.py`,
  `scripts/export_ros2_onnx.py`): exports RSL-RL `model_*.pt` checkpoints (with
  optional `obs_normalizer`) into standalone `.onnx` + `.contract.json` embedding
  the 18 motor joints, crouch offsets, per-joint `ACTION_SCALE`, PD gains,
  `+X_forward_+Y_left_+Z_up` frame convention, and `crank_joint` ankle semantics,
  plus `+Y <-> +X` frame rotation helpers (`ros_vec_to_mjlab`, `ros_quat_to_mjlab`)
  and the `MjlabOnnxPolicy` inference wrapper.

```bash
# Train the deployable asymmetric + DR + LIPM/DCM navigation policy:
mjlab/.venv/bin/python -m humanoid_mjlab.scripts.train Mjlab-Velocity-Flat-Humanoid-Sim2Real \
  --env.scene.num-envs 4096 --agent.logger tensorboard --agent.run-name sim2real_lipm_v1

# Export any RSL-RL checkpoint to ONNX with embedded ROS 2 contract metadata:
PYTHONPATH=humanoid_mjlab/src python3 -m humanoid_mjlab.scripts.export_ros2_onnx \
  --checkpoint logs/rsl_rl/humanoid_sim2real/<run>/model_4999.pt \
  --output outputs/sim2real_policy.onnx

# Optional: convert a ROS 2 walk_ref.py (LIPM MPC) NPZ to closed-chain crank targets:
PYTHONPATH=humanoid_mjlab/src python3 -m humanoid_mjlab.scripts.import_mpc_ref \
  --src mpc_ref.npz --out outputs/mpc_ref_mjlab.npz
```

## Simplified vs detailed

### Identical in both

- 22 links and 20 joints with the same joint origins and axes, so forward kinematics agree to 0.01 µm.
- The joint zero: at `q = 0` the robot stands upright, with legs straight, soles flat and arms hanging down.
- Mass, COM and inertia of every link. The total is 31.9 kg (details below).

### Different

| | **simplified** | **detailed** |
|---|---|---|
| Visual | 22 meshes, one per link, 427k triangles. Each CAD part was decimated on its own and stays within 1 mm of the original (2 mm on the torso, 95th percentile). Simple parts such as the battery packs are unchanged | 1,086 meshes, one per CAD part, 3.06M triangles |
| Collision | 22 meshes built from about 2,500 convex pieces, 140k triangles. Screws and nuts are boxes, ordinary parts their convex hull, and concave parts are split with CoACD | The same 1,086 CAD part meshes |
| Colours | One material per link | The original colour of every part |
| Memory with MoveIt + MuJoCo + RViz | **about 1 GB** | **about 5–8 GB**. Two copies at once froze a 15 GB desktop |
| MuJoCo model build | about 0.7 s | about 10 s |
| Size | 27 MB | 150 MB |

The simplified collision model was compared with the detailed meshes in MoveIt over 900 random poses (300 each with
every joint in ±0.8, ±1.6 and ±π rad). It wrongly reported contact in **0.7% / 0% / 0.3%** of the poses and missed **no**
collision. For comparison, one convex hull per link gave 4.0% / 1.7% / 3.0%. CoACD pieces are approximate: up to 2.6 mm of a
decomposed part's surface can lie outside its pieces, so treat contacts closer than about 3 mm as unresolved.
MuJoCo makes each collision STL convex as a whole, so in MuJoCo every link is a single hull.

**Use simplified** for everyday work: planning, simulation, RL or control, Jetson-class machines, and parallel runs.
**Use detailed** to check the CAD (part placement, colours), for interference questions below about 3 mm, and as the
reference when validating the simplified model. Run only one detailed instance per machine.

## Frames and joints

- Fixed base at `torso_link`. Its origin is the centre of the torso's bottom face, with **+z up and +y forward** (the toes
  point +y). The `left_*` joints are on the **−x side, the robot's left**.
- The CAD export faces −y. `torso_link` is the CAD torso frame turned 180° about z: the torso mesh, its inertial and its
  three child joints (pelvis, both shoulders) carry the turn. All other links keep their CAD frames.
- `pelvis_link` is fixed to the torso. Its top face sits flush on the torso bottom.
- At zero pose the robot stands upright, with legs straight, soles flat and arms hanging down. It is 1.05 m tall from sole to
  torso top (without the head) and 0.68 m wide across the arms.

Every joint sign was checked by forward kinematics (`humanoid_full_body_description/scripts/reorient.py` on
`sim-experimental-cyclonedds`). The meanings are those of the motor registry (`motor_control_hybrid/config/motors.yaml`),
so its direction flags still apply. **Fusion shows the opposite sign for hip pitch and ankle.**

| Joint | Positive direction | Range | Earlier CAD name |
|---|---|---|---|
| `*_hip1_joint` | hip pitch, **flexion** (foot forward) | left −17.5..+120°, right −15..+120° (see below) | `*_pelvis_hip_connector_joint` |
| `*_hip2_joint` | hip roll; left − / right + abducts | left −90..25°, right −25..90° | `*_hip_joint` |
| `*_thigh_joint` | hip yaw, toe outward | ±45° | `*_thigh_joint` |
| `*_knee_joint` | knee; **flexion is negative** (foot back) | −120..0° (mechanically free both ways) | `*_shank_joint` |
| `*_ankle_joint` | ankle pitch, **toe up** | −120 (toe down) .. +96.6° (toe up), measured | `*_foot_joint` |
| `*_shoulder_pitch_joint` | arm forward | none (continuous) | `*_shoulder_abduction` |
| `*_shoulder_roll_joint` | abduction | −15..105° (CAD) | `*_joint_001_10` |
| `*_shoulder_yaw_joint` | – | ±180° (CAD) | `*_joint_002_16` |
| `*_upper_arm_twist_joint` | twist, coaxial with the yaw; **no motor** (see "Motors") | none (continuous) | `*_joint_003_45` |
| `*_elbow_joint` | flexion (assumed forward, unverified) | 0..130° (Fusion) | `*_joint_004_52` |

- **Hip pitch.** Extending the thigh backward, the hip connector bracket grazes a pelvis bracket at 19.5° (left) and
  17.0° (right). The overlap is under 1 mm and clears again from 25°. An exact mesh sweep of the CAD parts found it; the
  design is being changed. A second contact (about 3 × 3 × 5 mm) follows at 61–63.5° of extension. The limits keep 2° clear of
  the first contact. Flexion is free to beyond 120° (Fusion limit 120°).
- **Ankle.** The foot is driven through a heel four-bar (`ankle_mapping` in the motor registry). The motor drives the foot
  with at least 10 Nm between about −65° and +75°. The linkage has dead points near −82° and +87°. Beyond them the foot folds
  passively to the measured −120° / +96.6°. `config/motors_full_body.yaml` limits the ankle to the driven range.
  In the URDF the four-bar has its own links: `*_ankle_crank_link` turns about the motor axis and `*_ankle_rod_link`
  hangs on the crank pin (a `*_ankle_rod_end` frame marks the lower eye). Both joints are `<mimic>` joints of the ankle, a
  linear fit within 0.9° (crank) / 1.6° (rod) over −65..+75°. A URDF tree cannot close the loop; a simulator can, by
  pinning `*_ankle_rod_end` to the heel lever (MuJoCo: equality `connect`). CAD pins: ground 166.24 mm, crank 45.00, rod
  166.29, heel lever 44.40 (the `ankle_mapping` lengths differ, see `humanoid_full_body_description/README.md` on
  sim-experimental-cyclonedds).
- **Earlier versions of this branch were wrong** (until eb00df9c). They kept the CAD frame, matched the legs to the
  tracking policy's +y-forward leg model, and turned both feet 180°. That reversed the robot front to back: the feet, the
  knee direction and the hip range were all mirrored.

## Motors

[`config/motors_full_body.yaml`](config/motors_full_body.yaml) has the same format as `motor_control_hybrid/config/motors.yaml`.
The 10 leg entries are copied from that file. Peak torques are RS-04 120 Nm, RS-03 60 Nm and RS-02 17 Nm.

| Joint | Motor |
|---|---|
| `*_hip1_joint` (hip pitch), `*_knee_joint` | RS-04 |
| `*_hip2_joint` (hip roll), `*_thigh_joint` (hip yaw) | RS-03 |
| `*_ankle_joint` | RS-02 |
| `*_shoulder_pitch_joint` (on the torso), `*_shoulder_roll_joint` | RS-03 |
| `*_shoulder_yaw_joint`, `*_elbow_joint` | RS-02 |

Each arm has 4 motors: shoulder pitch, then shoulder roll, shoulder yaw and elbow towards the wrist.
`*_upper_arm_twist_joint` is a CAD artefact: it is coaxial with the shoulder yaw, the link between them weighs 24 g, and it has no
motor. The URDFs keep it, but the simulation and controllers treat it as fixed at 0. The arm entries' CAN ids, directions,
zero offsets and gains are **placeholders**. Their position ranges are the URDF's, ±180° where the joint is continuous. Only the
motor models are from the hardware.

## Mass properties

Total **32.5 kg**: pan-tilt head 0.6 kg, torso 9.0 kg (with the two battery packs), pelvis 3.5 kg, each arm 3.3 kg, each leg 6.4 kg.
These values come from the CAD export, with two material corrections, and nothing has been weighed:

- **Shoulder mounts** (`base_link_333` / `314`, the three-lobed brackets on the torso sides) changed from 6061 to printed ASA,
  which removes 1.0 kg for the pair. The torso mass, COM and inertia were recomputed from the parts' geometry
  (10.0 → 9.0 kg, COM z 0.192 → 0.181 m).
- **Forearm ball and block** (`link_004_004`, `link_004_003`) changed from steel to PLA at 20% infill (about 0.41–0.44 g/cm³
  effective with a 1.2 mm solid shell). Each forearm went from 3.19 to 0.59 kg.

Every inertia tensor is positive definite and satisfies the triangle inequality.

## Not done yet

- **Arm motors**: the arm motor entries in `config/` need their CAN ids, directions and zero offsets; the elbow flexion direction is assumed.
- **Effort/velocity limits** are 0 in the URDF.
- **Encoder zero** and the model zero have not been reconciled.
- The **masses** have not been weighed, and the motor masses are whatever the CAD assigned.
