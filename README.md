# Humanoid ROS 2 Real-Robot Staging Stack (`real-port-from-sim`)

> [!WARNING]
> **UNTESTED ON THE ASSEMBLED PHYSICAL ROBOT WITH MOTORS POWERED.** What *has*
> been verified: unit and GTest/pytest suites, virtual-CAN (`vcan`) tests with
> emulated RobStride motors, and full 30 Hz Jetson Orin Nano 8 GB benches with a
> physical RealSense D435 and physical ESP32-S3 + MPU6500 head IMU
> ([evaluation/bt_jetson](evaluation/bt_jetson/README.md)). The tracked motor
> registry intentionally keeps `hardware_verified: false` in
> `control/motor_control_hybrid/config/motors.yaml`, so real CAN startup is
> refused until motor IDs, mechanical zero, polarity, limits, and stop behavior
> are commissioned on hardware. Treat every launch that can reach motors as a
> first bring-up, with the robot supported and a physical power cut-off within
> reach.

Real-robot ROS 2 Jazzy software stack for the Triton Droids humanoid (target:
Jetson Orin Nano 8 GB, JetPack 7.2 / Ubuntu 24.04). All MuJoCo / simulation
runtimes (`humanoid_sim`, `walking_controller`, `wbc_control_node`,
`third_party/tsid`, `/sim/status`, and `disable_timeouts`) have been stripped
from this branch so it aligns strictly with physical hardware deployment. See
[docs/real_port_alignment.md](docs/real_port_alignment.md) for the complete
de-simulation record and before/after package map.

---

## Modules & Responsibilities

### Bringup & Transport

| Package / Path | Lang | Key Nodes / Files | Responsibility |
|---|---|---|---|
| [`humanoid_universal/bringup/humanoid_bringup`](humanoid_universal/bringup/humanoid_bringup/README.md) | Launch / Py | `robot.launch.py` (forwarded by root `launch/robot.launch.py`) | Primary real-robot bringup: CAN backend, C++ arbiter, ONNX policy, mode manager, safety & WebUI, `robot_state_publisher`, head tracking, and optional native/Docker micro-ROS agents for body IMU & head MCU. |
| `config/dds/` & `scripts/` | XML / Bash | `cyclonedds_local.xml`, `fastdds_localhost.xml`, `run_real_perception.sh`, `run_cuvslam.sh` | Canonical CycloneDDS / FastDDS loopback profiles and Jetson Isaac ROS 4.6 perception container launcher (`D435 + YOLO11n TRT + cuVSLAM + Nav2 STVL` in one NITROS container). |

### Control, Modes & Task Execution

| Package / Path | Lang | Key Nodes / Files | Responsibility |
|---|---|---|---|
| `control/motor_control_interfaces` | ROS IDL | `MotorCommand`, `MotorFeedback`, `MotorTelemetry`, `CanTiming`, `SubmitAbstractCommand`, `ExecuteOperation` | Shared ROS 2 message and service contracts between policy, command arbiter, CAN drivers, safety supervisor, and operator WebUI. |
| [`libraries/control_core`](libraries/control_core/README.md) | C++17 | `libcontrol_core` (plain CMake) | Non-ROS real-time command arbitration, source selection, steady-clock expiry checks, damp/HOME/set-zero state machines linked into `cpp_control_node`. |
| `control/motor_control_hybrid` | C++17 / Py | `robstride_can_node` (C++, default), `python_can_node` (fallback), `cpp_control_node`, `tracking_policy_node`, `fake_motor_node` | Real-time motor path on cores 4–5: `tracking_policy_node` runs 50 Hz ONNX tracking inference (`SCHED_FIFO 15`, phase-locked to `/joint_states`, hot `/policy/switch_model`); `cpp_control_node` (`SCHED_RR 18`) is the **sole writer** to `/motor_commands`; `robstride_can_node` (`SCHED_RR 21/20`) handles SocketCAN MIT framing, ankle 4-bar mapping, `hardware_verified` gating, and disabled-motor polling. |
| [`humanoid_universal/control/humanoid_mode_manager`](humanoid_universal/control/humanoid_mode_manager/README.md) | Python | `mode_manager` | Finite state machine (`BOOT → DISABLED → GANTRY → STAND / WALK / KICK / FALLEN`), defaults to `dry_run:=true`. Transitions `GANTRY → STAND` only upon explicit operator release (`/mode_manager/release`), publishing latched `/mode_manager/state`. |
| `humanoid_universal/control/humanoid_task_bt` | C++17 / Py | `task_bt_node` (BehaviorTree.CPP v4), `bt_web_monitor` | 20 Hz soccer task planner (search, approach, align, shoot/kick) + HTTP web workbench. Outputs `/ball_chase/cmd_vel_direct` (when avoidance is active) or `/ball_chase/cmd_vel`, plus head search sweep `/task_bt/head_yaw_rad`. |

### Safety & Operator Interface

| Package / Path | Lang | Key Nodes / Files | Responsibility |
|---|---|---|---|
| [`humanoid_universal/safety/humanoid_safety`](humanoid_universal/safety/humanoid_safety/README.md) | Python | `safety_node`, `safety_diagnostics_node`, `motor_web_node`, `joint_state_monitor_node`, `fall_predictor_node`, `self_collision_monitor_node` | Independent latched `/safety/estop` and 1 Hz `/safety/status` with always-on steady-clock watchdogs (IMU fall/timeout, joint pos/vel, motor fault/temp/torque, CAN link; cleared only via `/safety/reset`). `motor_web_node` (`:8080`) provides live telemetry, ENABLE/HOME/Set-Zero, and the two-step **Release gantry** button. `fall_predictor_node` and `self_collision_monitor_node` are strictly advisory (never command motors or clear estop). |
| [`humanoid_universal/safety/humanoid_safety_cpp`](humanoid_universal/safety/humanoid_safety/README.md#c-supervisor) | C++ | `safety_node` | C++17 backend of the safety supervisor with the same interface; `safety.launch.py safety_backend:=auto` uses it when installed. |
| `scripts/cyber_hud` | Python / HTML | `hud_web_bridge.py`, `run_cyber_hud.sh`, `static/index.html` | Unified 2-tab remote Web console (`:8090`, zero CDN / zero ROS 2 install on viewer): **Tab 1 (`CYBER-HUD`)** streams live 3D Digital Twin, D435 MJPEG + YOLO/Depth PiP, BT.CPP v4, STVL SLAM + A\* detour, Mode FSM & IMU over SSE/MJPEG while keeping DDS local; **Tab 2 (`MOTOR & SAFETY`)** proxies local `motor_web_node` feedback, YAML config, and opt-in same-origin admission controls (including two-step **Release Gantry**). |

### Perception, Localization & Route-B STVL Obstacle Avoidance

| Package / Path | Lang | Key Nodes / Files | Responsibility |
|---|---|---|---|
| [`humanoid_universal/perception/humanoid_ball_chase`](humanoid_universal/perception/humanoid_ball_chase/README.md) | Python / Launch | `ball_chase.launch.py`, `isaac_yolo.launch.py`, `ball_chase_vision`, `ball_chase_astar`, `stvl_local_costmap.yaml` (+ Python fallbacks) | Full soccer perception/BT/robot launch, Isaac ROS 4.6 container launch (`realsense2_camera + YOLO11n TRT + cuVSLAM + Nav2 STVL`), RGB-D ball 3D estimation & Kalman world model (`ball_chase_vision`), and optional global A* planner (`ball_chase_astar`). |
| `humanoid_universal/perception/humanoid_obstacle_cpp` | C++17 | `depth_obstacle_node`, `avoidance_node` (`avoidance_backend:=auto\|cpp\|python`) | Pure C++17 drop-in Route-B STVL obstacle pipeline (zero OpenCV): `depth_obstacle_node` produces TF-reprojected ball-masked `/obstacles/depth_points` for Nav2 STVL (zero-copy depth cache, pre-throttled 10 Hz); `avoidance_node` fuses `/local_costmap/costmap`, YOLO robot boxes, and `/odom` to arbitrate fail-closed `/ball_chase/cmd_vel` and `/obstacles/track_grid`. |
| `humanoid_universal/perception/humanoid_localization_cpp` | C++17 | `vio_localizer`, `leg_odometry` (`localization_backend:=auto\|cpp\|python`) | Pure C++17 drop-in localization (zero Pinocchio): `vio_localizer` fuses `/imu/data_raw` + cuVSLAM + head TF at 50 Hz into `/localization/odom` and loop-free `world → odom` TF; `leg_odometry` computes URDF leg FK + IMU attitude to publish `/odom` and `odom → base_footprint → base_link` TF (providing the ground-height reference for STVL). |
| [`humanoid_universal/perception/humanoid_localization`](humanoid_universal/perception/humanoid_localization/README.md) | Python / Docker | `field_localizer`, `Dockerfile.cuvslam`, `cuvslam_d435.yaml` (+ Python VIO/leg fallbacks) | Landmark Monte Carlo Localization (`field_localizer`, optional `enable_field_loc:=true`, publishes `field → world` TF), plus the Jetson Isaac ROS 4.6 + RealSense + Nav2 STVL container definition. |
| [`humanoid_universal/perception/humanoid_vision`](humanoid_universal/perception/humanoid_vision/TRACKING.md) | C++17 | `track_node` (yaw & pitch), `head_state_node`, `head_tracking.launch.py` | Smooth visual-servo head tracking. The yaw `track_node` is the **sole writer** to `/head/servo_target_rad` (visual target wins; BT `/task_bt/head_yaw_rad` acts as fallback). `head_state_node` publishes `/head/joint_states` (`neck_yaw_joint`, `neck_pitch_joint`). |

### Robot Description & Archived Firmware

| Package / Path | Lang | Key Files | Responsibility |
|---|---|---|---|
| [`description/humanoid_leg_description`](description/humanoid_leg_description/README.md) | URDF / JSON | `human_offset_corrected.urdf`, `human_offset_corrected_with_head.urdf`, `.dynamics.json` | Leg + STS3215 `rev_i` head kinematic URDFs (re-rooted on ROS `base_link`) and dynamics/sole-contact sidecar used by `robot_state_publisher` and `leg_odometry`. |
| `description/humanoid_full_body_description` & `humanoid_full_body_moveit_config` | URDF / MoveIt 2 | Full-body URDF, meshes, RViz2 / MoveIt 2 inspection configs | Offline kinematic and visualization models ([MODELS.md](description/humanoid_full_body_description/MODELS.md)). |
| [`hardware/`](hardware/README.md) & [`legacy/`](legacy/README.md) | Arduino / Archive | `hardware/imu_process/head_mcu/humanoid_vision_microros`, `policy_imu_microros` | Excluded from colcon via `COLCON_IGNORE`. Holds ESP32-S3 micro-ROS firmware (HWCDC-safe USB serial) for the head MPU6500/servo MCU and body BNO085 IMU MCU, plus historical archives. |

---

## Data Flow (Sensors to State)

Editable draw.io source (2 tabs): [docs/architecture/real_robot_dataflow.drawio](docs/architecture/real_robot_dataflow.drawio) ·
[Scalable SVG](docs/architecture/real_robot_dataflow_data.svg)

![Real-robot data flow](docs/architecture/real_robot_dataflow_data.png)

Key sensor-to-state paths:
- **Leg motors ↔ CAN (`can1`)**: `robstride_can_node` (C++, default) exchanges MIT frames over SocketCAN and publishes `/joint_states` (50 Hz), `/motor_telemetry`, and `/can_timing` to `cpp_control_node`, `tracking_policy_node`, `leg_odometry`, `safety_node`, and `mode_manager`.
- **Body IMU (ESP32-S3 + BNO085)**: `micro_ros_agent` publishes `/imu/data_raw` (100 Hz) to `tracking_policy_node`, `safety_node`, `mode_manager`, `leg_odometry`, and `vio_localizer`.
- **D435 + Isaac ROS 4.6 NITROS container** (`scripts/run_real_perception.sh with_stvl:=true`): `realsense2_camera` streams decoupled high-res Color (default `1280×720@30`, configurable `1920×1080@15/30`), native `640×480@30` Depth (`align_depth:=false` by default; downstream nodes project only needed pixels/ROIs via TF/extrinsics), and passive stereo Infra1/2 (`640×480@30`, `emitter_enabled=0`) zero-copy to `YOLO11n TensorRT` (`/isaac_yolo/detections`, with optional dual-pass far-ball ROI `enable_roi_yolo:=true`) and `cuVSLAM` (`/visual_slam/tracking/odometry`, optionally fusing `/head/imu` with `imu_fusion:=true`). `nav2_costmap_2d` (STVL) runs in the same container, consuming `/obstacles/depth_points` and publishing `/local_costmap/costmap` (`odom`, 6×6 m @ 0.05 m).
- **C++17 Localization & Obstacle Processing**:
  - `leg_odometry` (C++17 URDF FK) publishes `/odom` and `odom → base_footprint → base_link` TF (supplying STVL's floor-height reference and visual-dropout fallback).
  - `vio_localizer` (C++17) fuses `/imu/data_raw` + `cuVSLAM` + head TF at 50 Hz into `/localization/odom` and loop-free `world → odom` TF.
  - `depth_obstacle_node` (C++17) masks out the ball in depth and publishes `/obstacles/depth_points` (10 Hz); `avoidance_node` (C++17) fuses `/local_costmap/costmap` + YOLO robot detections + `/odom` to publish `/obstacles/track_grid` and arbitrated `/ball_chase/cmd_vel`.
- **Head MCU (ESP32-S3 + MPU6500) & Unified REP-105 TF**: Yaw `track_node` arbitrates `/ball_chase/head_target` (priority) vs `/task_bt/head_yaw_rad` (fallback) as sole writer on `/head/servo_target_rad`; `head_state_node` publishes `/head/joint_states`; `robot_state_publisher` completes the unbroken REP-105 TF tree:
  `field → world → odom → base_footprint → base_link → torso → head_base_link → neck_yaw_link → neck_pitch_link → camera_link → camera_*_optical_frame`.

---

## Control Flow & Safety Gates (Intent to Motors)

Editable draw.io source (tab 2): [docs/architecture/real_robot_dataflow.drawio](docs/architecture/real_robot_dataflow.drawio) ·
[Scalable SVG](docs/architecture/real_robot_dataflow_control.svg)

![Real-robot control flow](docs/architecture/real_robot_dataflow_control.png)

Deterministic safety & timing invariants:
- **CPU isolation (`cpu_pinning:=true realtime:=true`)**: Real-time control (`tracking_policy_node` `SCHED_FIFO 15`, `cpp_control_node` `SCHED_RR 18`, `robstride_can_node` RX/TX `SCHED_RR 21/20`) is pinned to dedicated cores `4,5`; perception, STVL, localization, BT, safety, and WebUI run on app cores `0-3`.
- **Single motor-command writer**: Only `cpp_control_node` publishes `/motor_commands`, selecting one active source (`policy` / `walk` / `getup` / `none`) and running 11 per-tick safety gates (any failure immediately commands `DISABLE` to all joints). Command source timestamps and `valid_until` deadlines are never renewed downstream.
- **Explicit gantry release**: `mode_manager` starts in `BOOT → DISABLED → GANTRY` and transitions `GANTRY → STAND` only via `/mode_manager/release` (triggered from the `motor_web_node` two-step **Release gantry** button or CLI), releasing `tracking_policy_node` via latched `/mode_manager/state`.
- **Independent latched estop**: `safety_node` monitors IMU, joints, motors, and CAN freshness with always-on steady-clock watchdogs (no `disable_timeouts` flag exists) and latches `/safety/estop` directly into `cpp_control_node`, `robstride_can_node`, `tracking_policy_node`, `mode_manager`, and `task_bt_node`. Clearing requires `/safety/reset` after all checks recover.
- **Fail-closed obstacle avoidance**: When `avoidance:=B` (or `stvl`) is enabled, `task_bt_node` writes `/ball_chase/cmd_vel_direct` and `avoidance_node` is the sole writer to `/ball_chase/cmd_vel`, failing closed to zero velocity whenever `/odom` or `/local_costmap/costmap` is absent or stale.

---

## Quick Start & Real-Robot Launch Guide

ROS 2 Jazzy (target: JetPack 7.2 / Ubuntu 24.04) from the repository root:

### 0. Build & Pre-Flight Hardware Checklist

```bash
git submodule update --init humanoid_universal
source scripts/setup_rosenv.sh
CMAKE_BUILD_PARALLEL_LEVEL=1 MAKEFLAGS=-j1 colcon build --symlink-install --executor sequential \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DTRACK_ONLY=ON
source install/setup.bash
```

Before powering motors on the physical robot:
1. Keep the robot supported on the gantry with a physical power cut-off within reach.
2. Bring up SocketCAN (`can1`, 1 Mbps) and verify all motor IDs, polarity, mechanical zero, and limits (`control/motor_control_hybrid/config/motors.yaml` keeps `hardware_verified: false` until commissioned).
3. Verify USB devices: Intel RealSense D435 on USB 3 (`lsusb`), ESP32-S3 Body IMU & Head MCU serial ports (`/dev/serial/by-id/...`).

### 1. Start Jetson Perception Container (Terminal 1)

Single-container NITROS perception (`D435 + YOLO11n TensorRT + cuVSLAM + Nav2 STVL`):

```bash
scripts/run_real_perception.sh with_stvl:=true \
  realsense_color_profile:=1280x720x30 \
  realsense_depth_profile:=640x480x30 \
  realsense_infra_profile:=640x480x30 \
  align_depth:=false
# Optional far-ball dual-pass ROI YOLO (NITROS GPU CropNode or dynamic 3D-prior):
# scripts/run_real_perception.sh with_stvl:=true enable_roi_yolo:=true roi_mode:=nitros
```

### 2. Start Real-Robot Stack (Terminal 2)

Choose either the **full autonomous soccer stack** or the **control + safety base stack**:

```bash
source scripts/activate_rosenv.sh

# Option A: Full soccer stack (CAN + policy + BT.CPP + C++17 VIO/leg_odometry + Route-B STVL avoidance + mode_manager + safety/motor WebUI)
ros2 launch humanoid_ball_chase ball_chase.launch.py \
  can_backend:=cpp realtime:=true dds_realtime:=true cpu_pinning:=true control_cpus:=4,5 app_cpus:=0-3 \
  use_bt:=true bt_web:=true mode_manager:=true web_port:=8080 \
  enable_vio:=true enable_leg_odometry:=true enable_pitch_tracking:=true \
  vision_detector:=isaac avoidance:=B stvl_backend:=external \
  avoidance_backend:=auto localization_backend:=auto \
  start_camera:=false start_detector:=false

# Option B: Control + CAN + ONNX policy + mode_manager + safety/motor WebUI only
ros2 launch humanoid_bringup robot.launch.py
# Or via root forwarder:
ros2 launch launch/robot.launch.py
```

### 3. Start Unified Live Cyber-HUD & Motor Web Console (Terminal 3)

Run the lightweight HTTP/SSE/MJPEG bridge on the robot's app cores so remote laptops, tablets, or phones can monitor (and optionally operate) the robot over LAN/Tailscale **without sending raw DDS/image traffic over Wi-Fi** and with **zero ROS 2 installation on the viewer**:

```bash
# Safe read-only spectator mode (default: POST /api/motor/action returns HTTP 405)
taskset -c 0-3 ./scripts/cyber_hud/run_cyber_hud.sh 8090 0

# Operator mode (opt-in: forwards same-origin Motor Enable/Disable/Home/Set-Zero & Release Gantry to local motor_web_node)
taskset -c 0-3 ./scripts/cyber_hud/run_cyber_hud.sh 8090 0 --enable-motor-actions
```

Open from any browser on the same LAN or Tailscale network:
- **Unified 2-Tab Console (recommended)**: `http://<robot-ip>:8090/`
  - **Tab 1 (`01 · CYBER-HUD`)**: Live 3D Digital Twin (IMU + joint kinematics + ball + SLAM obstacles), Head D435 MJPEG + YOLO overlay + Depth PiP, BT.CPP v4 tree, STVL SLAM + A\* detour map, Mode Manager FSM & Safety Gates, Body IMU horizon/oscilloscope & joint bars.
  - **Tab 2 (`02 · MOTOR & SAFETY`)**: Auto-probes local `motor_web_node` (`:8081` / `:8091` / `:8080`) for live CAN/ID/position/velocity/torque/temperature telemetry, YAML config tables, selected-joint sparkline, and mandatory review-gated `Enable / Disable / Home / Set Zero / Release Gantry` actions (falls back gracefully to read-only `/joint_states` when `motor_web_node` is offline).
- **Standalone Static HTML (read-only over CORS)**: open `scripts/cyber_hud/static/index.html?host=http://<robot-ip>:8090` directly from any local device (motor actions stay locked to same-origin `http://<robot-ip>:8090/`).
- *(Native individual consoles remain available on `motor_web_node` `:8080` and `bt_web_monitor` `:8082`.)*

> Note: When running `scripts/run_real_perception.sh` inside Docker on the Jetson (`ROS_LOCALHOST_ONLY=0`), pass `ROS_LOCALHOST_ONLY=0` when launching `run_cyber_hud.sh` so the bridge shares the same DDS domain (`0`) as the perception container.

### 4. Operator Gantry Release, E-Stop Reset & Bench Verification

```bash
# Release robot from GANTRY -> STAND once safely grounded (or use Tab 2 "Release Gantry" button)
ros2 service call /mode_manager/release std_srvs/srv/Trigger

# Clear latched /safety/estop after all safety checks recover
ros2 service call /safety/reset std_srvs/srv/Trigger

# Hardware-free vcan verification on Jetson (no physical motors powered)
evaluation/bt_jetson/run_real.sh smoke 60 <camera_bag>
```

Jetson perception container extras: `scripts/build_ball_chase_engines.sh` for
TensorRT engine builds, `scripts/run_real_perception.sh` for the combined D435
+ cuVSLAM + Isaac YOLO11n + Nav2 STVL NITROS container, and
`scripts/run_isaac_yolo.sh` for standalone Isaac ROS detection.

---

## Robot Mode State Machine

`humanoid_mode_manager` decides the robot mode and which controller owns the
motors. By default it runs in `dry_run:=true` (`robot.launch.py mode_manager:=true`).
Operators release the robot from `gantry` to `stand` via `/mode_manager/release`;
details in [its README](humanoid_universal/control/humanoid_mode_manager/README.md) and
[docs/states.md](humanoid_universal/control/humanoid_mode_manager/docs/states.md).

![humanoid_mode_manager state machine](humanoid_universal/control/humanoid_mode_manager/docs/state_machine.png)

---

## Guides

| Topic | Document |
|---|---|
| Real-robot de-simulation alignment record | [docs/real_port_alignment.md](docs/real_port_alignment.md) |
| Data flow & control flow editable diagrams | [docs/architecture/real_robot_dataflow.drawio](docs/architecture/real_robot_dataflow.drawio) |
| Robot bringup (`robot.launch.py`, RT/pinning/DDS/CAN) | [bringup/humanoid_bringup](humanoid_universal/bringup/humanoid_bringup/README.md) |
| Ball perception, world model, STVL avoidance, BT launch | [perception/humanoid_ball_chase](humanoid_universal/perception/humanoid_ball_chase/README.md) |
| Mode manager (state machine & operator release) | [control/humanoid_mode_manager](humanoid_universal/control/humanoid_mode_manager/README.md) |
| Localization: body IMU + cuVSLAM D435 VIO + field MCL + leg odometry | [perception/humanoid_localization](humanoid_universal/perception/humanoid_localization/README.md) |
| Safety, Web monitoring, advisory fall predictor | [safety/humanoid_safety](humanoid_universal/safety/humanoid_safety/README.md) |
| Detection and head tracking | [perception/humanoid_vision](humanoid_universal/perception/humanoid_vision/TRACKING.md) |
| C++ command core | [libraries/control_core](libraries/control_core/README.md) |
| Leg URDF and meshes | [humanoid_leg_description](description/humanoid_leg_description/README.md) |
| Full-body URDF, MoveIt 2 + RViz2 inspection | [humanoid_full_body_moveit_config](description/humanoid_full_body_moveit_config/README.md); [MODELS.md](description/humanoid_full_body_description/MODELS.md) |
| Jetson vcan & real-time evaluations | [evaluation/bt_jetson](evaluation/bt_jetson/README.md), [fall predictor](evaluation/fall_predictor/README.md) |
| Documentation index, architecture, build boundaries | [docs](docs/README.md) |
| Legacy / archived references & MCU firmware | [hardware](hardware/README.md), [legacy](legacy/README.md) |

## Repository Layout

| Directory | Packages |
|---|---|
| `bringup/` | `humanoid_bringup` (real-robot `robot.launch.py`; forwarded by root `launch/robot.launch.py`) |
| `description/` | `humanoid_leg_description`, `humanoid_full_body_description`, `humanoid_full_body_moveit_config` |
| `control/` | `motor_control_interfaces`, `motor_control_hybrid`, `humanoid_mode_manager`, `humanoid_task_bt` |
| `safety/` | `humanoid_safety` |
| `perception/` | `humanoid_vision`, `humanoid_localization`, `humanoid_localization_cpp`, `humanoid_ball_chase`, `humanoid_obstacle_cpp` |
| `libraries/` | `control_core` (plain CMake, used by `motor_control_hybrid`) |
| `config/dds/` | Canonical CycloneDDS / FastDDS profiles (`cyclonedds_local.xml`, `cyclonedds_lan.xml`, `fastdds_localhost.xml`) |
| `scripts/cyber_hud/` | Unified 2-tab live Cyber-HUD + Motor & Safety Web console (`hud_web_bridge.py`, `run_cyber_hud.sh`, `static/index.html`) |
| `docs/architecture/` | Editable draw.io & rendered SVG/PNG data-flow and control-flow diagrams |
| `hardware/`, `legacy/` | ESP32-S3 micro-ROS firmware & archived/historical sources (`COLCON_IGNORE`) |
