# Real-Port Alignment Record (`real-port-from-sim` De-Simulation)

- **Date**: 2026-12-04
- **Baseline**: `origin/real-port-from-sim` (`e0b8eaa1`, PR #70 `robot-merge`)
- **Decision**: `real-port-from-sim` is the final staging branch before physical robot bring-up and must align strictly with the real hardware stack. All MuJoCo / simulation runtimes, simulation-only controllers, `sim_time` bypasses, and safety timeout disable flags have been removed from this branch; simulation development remains on `sim-experimental-cyclonedds`.

## 1. What Was Removed and Why

| Removed component | Reason |
|---|---|
| `simulation/humanoid_sim/` | MuJoCo physics runtime, simulated motor/IMU/camera/stereo nodes, gantry simulator, and `sim.launch.py`. |
| `control/walking_controller/` | Low-RTF Python LIPM MPC + TSID WBC and MuJoCo RL training tools (real robot uses 50 Hz ONNX `tracking_policy_node`). Real-sensor `leg_odometry` and URDF FK `robot_model` were extracted first. |
| `deprecated/wbc_control_node/`, `deprecated/wbc_prototype/`, `third_party/tsid/`, `requirements-wbc.txt` | Deprecated simulation WBC path and patched TSID build. |
| `safety.launch.py` `disable_timeouts` / `NO_TIMEOUT_S` | Removed sim-only escape hatch that silently raised supervisor freshness timeouts to `1e6` s. The real-robot branch never exposes a flag that disables safety timeouts. |
| `/sim/status` (`base_held`, `gantry: sim`, `wait_for_sim_release`) | Replaced by deterministic operator release via `/mode_manager/release` and latched `/mode_manager/state`. |
| `description/` MuJoCo assets (`mjcf/`, `make_sim_mjcf.py`, `mujoco_sim.py`) | Simulator-only model generation and MoveIt MuJoCo helper. |
| Sim-only scripts & evaluation runs (`ball_chase_walk.sh`, `ball_chase_split.sh`, `sim_experimental.sh`, `setup_wbc.sh`, `collect_fall_data.py`, `run_fall_collection.sh`, `evaluation/bt_jetson/run_sim.sh`, `results/sim/`, `evaluation/jp6_vs_jp7/`, `evaluation/vio_isaac_trials/`, sim `cuvslam.launch.py`, `evaluate.py`, `route_driver.py`) | Simulation-only workflows, historical JetPack/Isaac sim trial logs, and ground-truth evaluation drivers. |

## 2. Package & Entry-Point Map (Before -> After)

| Before (`e0b8eaa1`) | After (`real-port-no-sim`) | Notes |
|---|---|---|
| `simulation/humanoid_sim/launch/sim.launch.py role:=robot` | `humanoid_universal/bringup/humanoid_bringup/launch/robot.launch.py` (plus root forwarder `launch/robot.launch.py`) | Dedicated `ament_python` bringup package avoids dependency cycles between `motor_control_hybrid`, `humanoid_safety`, `humanoid_mode_manager`, and `humanoid_vision`. Defaults to `can_backend:=cpp` and routes safety monitoring to `/joint_states` (fixing the old `/sim/monitor/joint_states` mismatch). |
| `simulation/humanoid_ball_chase/` | `humanoid_universal/perception/humanoid_ball_chase/` | Package name `humanoid_ball_chase` preserved. MuJoCo scene builder, `ball_control.py`, STL assets, `scene*.yaml`, and MuJoCo smoke tests removed; `assets_directory()` moved to `assets.py`; MuJoCo `tracker.friction: 0.06` override removed; `planner_node` defaults to `/odom`. |
| `control/walking_controller/walking_controller/{leg_odometry.py,leg_odometry_node.py,robot.py}` | `humanoid_universal/perception/humanoid_localization/humanoid_localization/{leg_odometry.py,leg_odometry_node.py,robot_model.py}` | Sensor-only leg odometry (`/imu/data_raw` + `/joint_states`) and Pinocchio URDF FK preserved (`state_from_sim` renamed to `state_from_pose`). |
| `simulation/humanoid_sim/config/cyclonedds_sim.xml` | `config/dds/cyclonedds_local.xml` | Single canonical DDS profile used by `evaluation/bt_jetson/run_real.sh` and Jetson perception scripts. |

## 3. Gantry-Release Contract (Replacing `/sim/status`)

1. **Single source of truth**: `humanoid_mode_manager` transitions `GANTRY -> STAND` only upon an explicit operator release request (`/mode_manager/release` `std_srvs/Trigger` or `/mode_manager/request` `"release"`). External-enable flows also require an explicit release before leaving `GANTRY`. The safety Web UI (`motor_web_node`) exposes a two-step reviewed **Release gantry** button wired to `/mode_manager/release` (gated on a live, released `/safety/estop`) and displays live `/mode_manager/state`.
2. **Policy release**: `tracking_policy_node` (`wait_for_release`, status key `waiting_for_release`) subscribes to latched `/mode_manager/state` (`RELIABLE`, `TRANSIENT_LOCAL`) and starts its reference clock when `mode == "stand"`. In `robot.launch.py`, `policy_wait_for_release:=auto` resolves to `false` when `mode_manager:=false` so standalone policy tests cannot deadlock waiting for an unlaunched mode manager.
3. **Behavior Tree fail-safe**: `task_bt_node` reads `/mode_manager/state`. When `mode_manager` is absent or stale, `obs.robot_mode` falls back to `"boot"` (`require_mode_manager:=true`) or `"gantry"` (`require_mode_manager:=false`), guaranteeing zero motion intent without fresh mode-manager supervision.

## 4. Preserved Deterministic Safety Invariants

- **Independent estop**: `SafetySupervisor` (`humanoid_universal/safety/humanoid_safety`) remains independent and latched on `/safety/estop`; cleared only via `/safety/reset` once all checks recover.
- **No timeout disable switch**: `disable_timeouts` and `NO_TIMEOUT_S` have been removed from `humanoid_universal/safety/humanoid_safety/launch/safety.launch.py`. Host steady-clock watchdogs (`startup_grace_s`, `imu_timeout_s`, `motor_feedback_timeout_s`, `can_timeout_s`) are always active.
- **Single motor command writer**: `cpp_control_node` remains the sole arbiter forwarding one selected source (`policy` / `walk` / `getup` / `none`) to `/motor_commands`, enforcing 80 ms `MotorCommand.valid_until` expiry, per-joint feedback watchdogs, and bounded steady-clock `DampControl`.
- **Hardware commissioning gate**: Tracked `control/motor_control_hybrid/config/motors.yaml` remains `hardware_verified: false`.
- **Advisory learned safety**: `fall_predictor_node` remains strictly advisory/shadow-only (`/safety/fall_warning`); it never writes motor commands or clears estop.

## 5. Hardware-Free Offline Validation Path (No MuJoCo)

- **Virtual CAN (`vcan`)**: `control/motor_control_hybrid/test/fake_robstride_motors.py` + `vcan` integration, watchdog, and Set-Zero/HOME E2E tests.
- **Isolated BT fault injection**: `humanoid_universal/control/humanoid_task_bt/scripts/bt_input_sim.py` (2D kinematic ROS topic harness with zero MuJoCo dependency).
- **Jetson real-stack bench**: `evaluation/bt_jetson/run_real.sh` exercises the real launch (`humanoid_ball_chase/launch/ball_chase.launch.py` -> `humanoid_bringup/launch/robot.launch.py`) over `vcan`, passing `can_backend:=none` when `CAN_IN_LAUNCH=0` to prevent duplicate CAN writers, and triggering `/mode_manager/release` via `test_operator.py`.

## 6. Remaining Open Items Before Physical Bring-Up

- **Hardware commissioning**: Verify motor IDs, mechanical zero, polarity, joint limits, and stop behavior on the physical robot before setting `hardware_verified: true`.
- **Headless URDF TF (`robot_state_publisher`) & STS3215 `rev_i` head**: `robot.launch.py` enables `start_robot_state_publisher:=true` by default even when `use_rviz:=false`, using `human_offset_corrected_with_head.urdf` (STS3215 `rev_i`, pitch axis 50 mm forward, re-rooted on ROS `base_link`) and `head_state_node` (`/head/joint_states`, switchable to `head_state_source:=mcu`).
- **Body IMU micro-ROS Agent**: `robot.launch.py` (and `ball_chase.launch.py`) supports `start_body_imu_agent:=true` (`body_imu_agent_mode:=native|docker`, `body_imu_serial_port:=/dev/ttyACM0`, `body_imu_baud:=460800`) and rejects colliding serial paths when both body IMU and head MCU agents are enabled simultaneously.
- **WebUI live supervisor liveness**: `motor_web_node` separates `supervisor_timeout_s` (default `2.5` s for 1 Hz `/safety/status`) from motor `state_timeout_s` (`0.5` s), keeps latched `/safety/estop` valid while supervisor heartbeats are live, and fails closed to unknown if diagnostics report `ERROR` or `latched=True` against a stale `estop=False`.
- **Unified REP-105 TF tree & C++17 localization backend**: `vio_localizer` now defaults to real D435 frames (`base_frame:=base_link`, `rig_frame:=camera_link`, `odom_frame:=odom`, `publish_tf:=true`) and broadcasts `world -> odom` when `leg_odometry` is active (else `world -> base_link`), forming one unbroken tree `field -> world -> odom -> base_footprint -> base_link -> torso -> head_base_link -> neck_yaw_link -> neck_pitch_link -> camera_link` (`field_localizer` `base_yaw_offset` set to `0.0`). Both `vio_localizer` and `leg_odometry` provide a drop-in C++17 backend (`humanoid_universal/perception/humanoid_localization_cpp`, URDF kinematics without Pinocchio, selected via `localization_backend:=auto|cpp|python`).
- **Local obstacle mapping & avoidance (Route-B STVL + C++17 backend)**: Real-time depth obstacle mapping and avoidance are integrated from `sim-experimental-cyclonedds` (`afdce28c`) with a drop-in C++17 backend (`humanoid_universal/perception/humanoid_obstacle_cpp`, selected automatically via `avoidance_backend:=auto|cpp|python`): `depth_obstacle_node` / `ball_chase_depth_obstacles` produces TF-reprojected ball-masked `/obstacles/depth_points` (`PointCloud2`), `isaac_yolo.launch.py` (`with_stvl:=true`) or `ball_chase.launch.py` (`avoidance:=B|stvl`, `stvl_backend:=auto|nav2|python|external`) runs Nav2 STVL (`stvl_local_costmap.yaml`, REP-105 `odom`/`base_footprint`, 6x6 m @ 0.05 m) publishing `/local_costmap/costmap`, and `avoidance_node` / `ball_chase_avoidance` performs fail-closed cmd_vel arbitration (legacy default remains `avoidance:=off`, `with_stvl:=false`). Global static-map SLAM for `/ball_chase/map` remains optional (`enable_astar:=false` by default).
- **Battery voltage sensing hardware**: `safety_node` subscribes to `/battery_state` (voltage check disabled by default in `safety.yaml`), which still requires voltage-sensing hardware (resistor divider to MCU ADC, 48 V-capable I2C monitor, or smart BMS).
- **Locomotion producer**: `humanoid_mode_manager` retains the `walk` controller enum and `/walk/*` interfaces for a future real-time walking controller, while defaulting to `controller: policy`, `getup: none` (`kick` and `shoot` default to `false` in `ball_chase.launch.py`).
- **Advisory fall predictor**: Shipped ONNX weights (`dual_v2_trial03.onnx`) were trained on synthetic data and remain advisory/shadow-only until validated on real-robot logs.
- **Legacy dynamics JSON key & ONNX export contract XMLs**: `description/humanoid_leg_description/urdf/human_offset_corrected.dynamics.json` retains the historical `mujoco_base_to_pin_root` frame-offset key read by `humanoid_localization/robot_model.py`, and `control/motor_control_hybrid/models/20260914_170827/chrobot_16kg_{actuated,candidate}.xml` are retained as static XML contract sidecars parsed via Python's `xml.etree.ElementTree` by `tracking_onnx.py` and `scripts/sync_tracking_motor_config.py` to enforce joint limits and PD gains (zero MuJoCo runtime dependency).
