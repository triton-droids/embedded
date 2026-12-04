# Humanoid ROS 2 Real-Robot Staging Stack

> [!WARNING]
> **UNTESTED ON THE PHYSICAL ROBOT.** Nothing in this repository has been
> validated on the assembled robot with motors powered. What *has* been run:
> unit and ROS integration tests, virtual-CAN (vcan) tests with emulated
> RobStride motors, synthetic-IMU and camera-replay benches on a Jetson Orin Nano
> ([evaluation/bt_jetson](evaluation/bt_jetson/README.md)). The shipped motor
> registry is deliberately `hardware_verified: false`, so real CAN startup is
> refused until motor IDs, zero, polarity, limits and stop behaviour are
> commissioned on hardware. Treat every launch that can reach motors as a first
> bring-up, with the robot supported and a physical power cut-off within reach.

Real-robot ROS 2 software stack for the Triton Droids humanoid:
C++/Python RobStride CAN backends (`motor_control_hybrid`), the C++ single-writer
command arbiter (`cpp_control_node`), 50 Hz ONNX tracking policy with hot model
switching (`tracking_policy_node`), mode orchestration (`humanoid_mode_manager`),
BehaviorTree.CPP soccer task layer (`humanoid_task_bt`), deterministic safety
supervision and Web monitoring (`humanoid_safety`), and D435 ball perception /
VIO / field-feature MCL localization (`humanoid_ball_chase`, `humanoid_vision`,
`humanoid_localization`).

All MuJoCo / simulation runtime packages (`humanoid_sim`, `walking_controller`,
`wbc_control_node`, `third_party/tsid`) have been stripped from this branch so it
aligns cleanly with the physical robot deployment target. See
[docs/real_port_alignment.md](docs/real_port_alignment.md) for the complete
alignment record and before/after package map.

## Quick start (real-robot staging & offline vcan verification)

ROS 2 Jazzy (target: JetPack 7.2 / Ubuntu 24.04) from the repository root:

```bash
source scripts/setup_rosenv.sh
CMAKE_BUILD_PARALLEL_LEVEL=1 MAKEFLAGS=-j1 colcon build --symlink-install --executor sequential \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DTRACK_ONLY=ON
source install/setup.bash
```

Real-robot bringup entry points (remember `motors.yaml` keeps `hardware_verified: false` until commissioned):

```bash
# Control + CAN + ONNX policy + mode_manager + safety stack
ros2 launch humanoid_bringup robot.launch.py
# Or via root forwarder:
ros2 launch launch/robot.launch.py

# Full soccer perception + BehaviorTree + localization + robot stack
ros2 launch humanoid_ball_chase ball_chase.launch.py use_bt:=true mode_manager:=true

# Operator gantry release (transitions mode_manager GANTRY -> STAND and releases tracking policy)
ros2 service call /mode_manager/release std_srvs/srv/Trigger

# Hardware-free vcan verification on Jetson (with emulated RobStride motors & camera replay)
evaluation/bt_jetson/run_real.sh smoke 60 <camera_bag>
```

Jetson perception container extras: `scripts/build_ball_chase_engines.sh` for the
TensorRT ball detector, `scripts/run_real_perception.sh` for the combined D435 +
cuVSLAM + Isaac YOLO11n NITROS container, and `scripts/run_isaac_yolo.sh` for
standalone Isaac ROS detection.

## Guides

| Topic | README |
|---|---|
| Real-robot de-simulation alignment record | [docs/real_port_alignment.md](docs/real_port_alignment.md) |
| Robot bringup (`robot.launch.py`, RT/pinning/DDS/CAN) | [bringup/humanoid_bringup](bringup/humanoid_bringup/README.md) |
| Ball perception, world model, A*, BT launch | [perception/humanoid_ball_chase](perception/humanoid_ball_chase/README.md) |
| Mode manager (state machine & operator release) | [control/humanoid_mode_manager](control/humanoid_mode_manager/README.md) |
| Localization: body IMU + cuVSLAM D435 VIO + field MCL + leg odometry | [perception/humanoid_localization](perception/humanoid_localization/README.md) |
| Safety, Web monitoring, advisory fall predictor | [safety/humanoid_safety](safety/humanoid_safety/README.md) |
| Detection and head tracking | [perception/humanoid_vision](perception/humanoid_vision/TRACKING.md) |
| C++ command core | [libraries/control_core](libraries/control_core/README.md) |
| Leg URDF and meshes | [humanoid_leg_description](description/humanoid_leg_description/README.md) |
| Full-body URDF, MoveIt 2 + RViz2 inspection | [humanoid_full_body_moveit_config](description/humanoid_full_body_moveit_config/README.md); [MODELS.md](description/humanoid_full_body_description/MODELS.md) |
| Jetson vcan & real-time evaluations | [evaluation/bt_jetson](evaluation/bt_jetson/README.md), [fall predictor](evaluation/fall_predictor/README.md) |
| Documentation index, architecture, build boundaries | [docs](docs/README.md) |
| Legacy / archived references | [hardware](hardware/README.md), [legacy](legacy/README.md) |

## Robot mode state machine

`humanoid_mode_manager` decides the robot mode and which controller owns the motors.
By default it runs in `dry_run:=true` (`robot.launch.py mode_manager:=true`).
Operators release the robot from `gantry` to `stand` via `/mode_manager/release`;
details in [its README](control/humanoid_mode_manager/README.md) and
[docs/states.md](control/humanoid_mode_manager/docs/states.md).

![humanoid_mode_manager state machine](control/humanoid_mode_manager/docs/state_machine.png)

## Repository layout

| Directory | Packages |
|---|---|
| `bringup/` | `humanoid_bringup` (real-robot `robot.launch.py`; forwarded by root `launch/robot.launch.py`) |
| `description/` | `humanoid_leg_description`, `humanoid_full_body_description`, `humanoid_full_body_moveit_config` |
| `control/` | `motor_control_interfaces`, `motor_control_hybrid`, `humanoid_mode_manager`, `humanoid_task_bt` |
| `safety/` | `humanoid_safety` |
| `perception/` | `humanoid_vision`, `humanoid_localization`, `humanoid_ball_chase` |
| `libraries/` | `control_core` (plain CMake, used by `motor_control_hybrid`) |
| `config/dds/` | Canonical CycloneDDS / FastDDS profiles (`cyclonedds_local.xml`, `cyclonedds_lan.xml`) |
| `hardware/`, `legacy/` | Archived/historical sources, excluded with `COLCON_IGNORE` |
