# Ecosystem Comparison and Gap Analysis (Sim-to-Real & RoboCup HSL Readiness)

**Date:** 2026-11-28  
**Scope:** Comparative assessment of the Triton Droids humanoid software stack across:
- `sim-experimental-cyclonedds` (simulation/research baseline at `75dd8fae`, plus working-tree global localization and RL utilities)
- `real-port-from-sim` (hardware-porting baseline at `1021b12f`)

against leading open-source RoboCup Humanoid and ROS 2 humanoid robotics stacks.

> **Evidence boundary:** Repository claims below are grounded in direct inspection of source code, configurations, and technical reports on both branches. External comparisons are based on published open-source repositories, team documentation, and 2026 competition literature (including the RoboCup 2026 Humanoid Soccer League merger). Source internals not directly inspected—such as `bitbots_motion` internals, `ros-sports/game_controller_hl` exact message definitions, Rhoban/Sweaty/Starkit internal codebases, and the full HSL 2026 rulebook text—are treated as unverified rather than inferred.

---

## 1. Executive Summary

Across `sim-experimental-cyclonedds` and `real-port-from-sim`, the stack already demonstrates strong engineering depth in four foundational areas:

1. **Deterministic Safety and Command-Timing Architecture:** `cpp_control_node`, `control_core`, per-joint absolute command deadlines (`MotorCommand.valid_until`), latched estop supervision (`humanoid_safety`), and hardware-facing RobStride CAN safety guards (`real-port-from-sim` `docs/motor_safety_limits.md`) are more rigorous than those found in most academic RoboCup stacks.
2. **Physics and Actuator Fidelity in Simulation:** `humanoid_sim` models closed-form four-bar ankle linkages, motor torque-speed limits, process-isolated IMU/stereo publishers, and configurable visual degradation.
3. **Dual Locomotion & Recovery Tracks:** The simulation branch combines a model-based LIPM MPC + TSID WBC controller (`walking_controller`) with GPU/CPU PPO reinforcement learning (`tools/rl_env.py`, `tools/rl_tasks/`) and MPC-distilled fall recovery.
4. **Stereo-Inertial and Field Localization Prototypes:** `vio_localizer` (body IMU + Isaac ROS cuVSLAM) and the working-tree `field_localizer` (400-particle MCL over L/T/X intersections, penalty marks, and goalposts) achieve ~4 cm median error in KidSize simulation trials (`evaluation/global_localization/README.md`).

However, when compared against match-ready RoboCup stacks, **this codebase is currently a collection of strong single-robot subsystems rather than an integrated, field-deployable match or hardware system**. Five structural gaps block physical deployment and competition readiness:

1. **Ground-truth dependencies in the control loop** (`walking_controller` and `walk_policy` runtime reading `/sim/ground_truth/{odom,feet}`).
2. **Incomplete mode arbitration and fragmented policy runtimes** (`humanoid_mode_manager` remaining in `dry_run` with four missing interfaces, and `.npz` RL policies not unified with `tracking_policy_node` ONNX switching).
3. **Absence of competition infrastructure** (no RoboCup/HSL GameController client, no team communication, no multi-robot role allocation).
4. **Absence of a closed-loop soccer behavior layer** (no ball search, opponent/obstacle avoidance, multi-target world model, or visual goal localization).
5. **Sim-to-real hardware and calibration gaps** (limited RL domain randomization, no camera/head extrinsic calibration pipeline, and several ported features still unverified on physical hardware as tracked in `test.md`).

---

## 2. Current Stack Inventory by Branch

### 2.1 Hardware-Porting Branch (`real-port-from-sim`, HEAD `1021b12f`)

`real-port-from-sim` retains the pre-refactor layout (`humanoid_control/`, `humanoid_vision/`, `imu_process/`, `humanoid_leg_description/`, `humanoid_arm_description/`) and focuses on safe physical bring-up on Jetson Orin Nano (JetPack 7.2.1 / ROS 2 Jazzy / CycloneDDS):

- **Recently Ported & Hardened:**
  - `humanoid_vision`: GPU uint8 preprocessing, class filtering, and single-target lock-on (`test.md` items 2–4).
  - `humanoid_localization`: `vio_localizer` fusing body IMU orientation with cuVSLAM stereo VO (stationary VIO verified; motion and combined load pending).
  - `motor_control_hybrid` / `cpp_control_node`: command-path timing diagnostics and `tracking_policy_node` IMU acceleration-outlier skip mode.
  - RobStride CAN safety limits (`docs/motor_safety_limits.md`): position/velocity/torque/gain clipping, `MAX_POSITION_ERROR_RAD` (2.0 rad) tracking guard, feedback-jump latch, `FIRMWARE_CAN_TIMEOUT_S` (1.0 s) motor watchdog write-and-verify on `ENABLE`, CAD-derived `hard_min_position` / `hard_max_position` (catching missing mechanical knee hyperextension stops), and enabled `safety.yaml` motor/joint/CAN checks.
- **Not Yet Ported from Simulation:** `walking_controller` (MPC/WBC and RL policy wrappers), `humanoid_mode_manager`, `humanoid_full_body_description`, `field_localizer` (MCL), and `humanoid_ball_chase`. Physical ball detection, real IMU attitude/outlier behavior, head IMU fusion, and physical RobStride motor tests remain pending (`test.md`).

### 2.2 Simulation Branch (`sim-experimental-cyclonedds`, HEAD `75dd8fae` + working tree)

`sim-experimental-cyclonedds` uses the role-grouped layout (`control/`, `description/`, `perception/`, `safety/`, `simulation/`, `libraries/`) and provides:

- **Simulation (`simulation/humanoid_sim`):** MuJoCo backend with 4-bar ankle transmission, MIT torque/gain law, motor speed-torque curve limits, virtual gantry, `/sim/push`, `sim_time`, split IMU/stereo processes, and remote 3D viewer. Unmodeled physical effects documented in `simulation/humanoid_sim/README.md`: CAN latency/drops, gear friction, backlash, current limits, reflected rotor inertia, and real thermal dynamics.
- **Full-Body Description (`description/humanoid_full_body_description`):** Simplified and detailed URDF/MJCF models, CoACD per-part collision meshes, reoriented `+Y`-forward joint zeros, and the `STS3215` + D435 pan-tilt head (`neck_yaw_joint` / `neck_pitch_joint` currently welded in MJCF via `make_sim_mjcf.py`; note documentation still contains stale "20 actuated joints" references alongside the active 18-motor launch setup).
- **Control & RL (`control/motor_control_hybrid`, `control/walking_controller`):**
  - `cpp_control_node` + `control_core`: strict per-joint deadline forwarding and `AbstractCommand` (`ENABLE`, `HOME`, `SET_MECHANICAL_ZERO`) state machine.
  - `tracking_policy_node`: 50 Hz ONNX inference with `/policy/switch_model` runtime switching.
  - `walking_controller`: 200 Hz LIPM MPC + TSID WBC (walks, turns, kicks, squats, and runs experimental offline-speed predictive-sampling MPC fall recovery), `leg_odometry`, plus `PolicyWalkController` (`policy_walk.py`) and `GetUpPolicy` (`getup_policy.py`) loading `.npz` policies trained via `tools/rl_train.py` / `tools/getup_bc.py`.
- **Mode Arbitration (`humanoid_universal/control/humanoid_mode_manager`):** Full lifecycle/motion/safety state machine (`boot`, `disabled`, `enabling`, `homing`, `gantry`, `stand`, `walk`, `kick`, `squat`, `falling`, `fallen`, `getup`, `damping`, `fault`, `estop`), currently running in **`dry_run` placeholder mode**.
- **Perception, Ball Chase & Localization (`perception/`, `simulation/humanoid_ball_chase`):**
  - `td-perception.onnx` (7 classes: ball, goalpost, robot, L/T/X intersections, penalty mark) and `nubot-yolo.onnx`, running via TensorRT or Isaac ROS NITROS.
  - Kalman-filter ball world model, 2-axis head tracking (`track_node`), 2D A* path publisher (`ball_chase_astar`), and single-shot goal alignment/kick supervisor (`shoot:=true`).
  - `vio_localizer` and working-tree `field_localizer` (MCL over field landmarks, with `line_points_loglik` implemented in `mcl.py` without a line-segmentation producer yet).

---

## 3. Ecosystem Comparison

> **2026 Competition Context:** Starting in 2026, the RoboCup Humanoid League (HL) and Standard Platform League (SPL) merged into the unified **Humanoid Soccer League (HSL)**, reorganized into **Small**, **Middle**, and **Large** divisions (replacing the legacy KidSize / TeenSize / AdultSize classifications). Existing files in this workspace (`field_kidsize.yaml`, `field_adultsize.yaml`) still use the legacy terminology.

### 3.1 Reference Peer Stacks

- **Hamburg Bit-Bots (`bit-bots/bitbots_main`):** Mature full-stack ROS 2 humanoid soccer architecture managed with `pixi`. Features Dynamic Stack Decider (`DSD`) behavior trees, Humanoid Control Module (`HCM`) reflexive fall/get-up handling, `bitbots_localization` particle filter, YOEO / RF-DETR / YOLO-BF perception (including robot footpoints and field boundaries), field-line-based automatic camera extrinsic calibration, `game_controller_hl` integration, team communication, and active migration toward MuJoCo-trained RL locomotion/kicking/get-up.
- **NUbots (`NUbots/NUbots`):** High-performance C++ architecture built on the custom **NUClear** framework (non-ROS). Features the `Director` priority-based behavior/skill scheduler, Visual Mesh + YOLOv11 perception (field lines, intersections, goals, balls, robots), Mahony + kinematic anchor odometry (with VSLAM integration), field-line/intersection cost localization, spline-based walking with IK (plus MuJoCo RL research), GameController, TeamComm, and the `NUsight` real-time web visualizer.
- **Booster Robotics / Tsinghua Hephaestus / Team Sweaty:** Represent the 2025–2026 competitive shift toward **ROS 2 + IsaacLab/MuJoCo RL + unified sim-to-real deployment**. Booster provides `booster_gym` (comprehensive actuator/environment domain randomization and zero-shot deployment) alongside `robocup_demo` (`vision`, `BehaviorTree.CPP`-based `brain`, and `game_controller`), while competitive teams pair RL or MPC+WBC locomotion/kicking with multi-class depth-fused perception and centralized role selection.

### 3.2 Side-by-Side Capability Matrix

Legend: `Available / Mature` · `Partial / Experimental` · `Missing` · `Unverified (external internals not inspected)`

| Capability Area | **This Repository** | **Hamburg Bit-Bots** | **NUbots** | **Booster / Tsinghua / Sweaty Ecosystem** |
|---|---|---|---|---|
| **Middleware & Packaging** | ROS 2 Humble/Jazzy (`rosenv`) | ROS 2 + `pixi` | Custom C++ NUClear | ROS 2 + Isaac/MuJoCo toolchains |
| **GameController Client** | Missing | Available (`game_controller_hl`) | Available | Available (`robocup_demo/game_controller`) |
| **Whistle Detection (HSL)** | Missing | Experimental (2026 TDP) | Unverified | Unverified |
| **Team Comm & Role Assignment** | Missing | Available | Available | Available (role selection) |
| **Behavior / Decision Engine** | Partial (single ball-chase + one-shot kick; `mode_manager` dry-run) | Available (`DSD` + `HCM`) | Available (`Director`) | Available (`BehaviorTree.CPP` / FSM) |
| **Ball Search & Active Gaze** | Partial (tracks target; no search/scan) | Available | Available | Available |
| **Obstacle Avoidance & Navigation** | Partial (A* publishes path only; no path follower or obstacle grid) | Partial / Available | Available (waypoint avoidance) | Available (collision-aware trajectories) |
| **Multi-Class Perception** | Partial (`td-perception` detects goals/lines/robots; runtime consumes ball + landmarks only) | Available (ball, lines, goals, robots/footpoints) | Available (Visual Mesh + YOLO) | Available (stereo/depth + YOLO) |
| **Opponent / Teammate World Model** | Missing (ball KF only) | Available | Available | Available |
| **Global Field Localization** | Partial (MCL verified in sim; uncommitted; no line-seg input) | Available (particle filter) | Available (lines/intersections + anchor odom) | Available (landmark fusion) |
| **Camera Extrinsic Calibration** | Missing | Available (field-line auto-calibration) | Unverified | Unverified |
| **Closed-Loop State Estimation** | Partial (`leg_odometry` + VIO exist, **not fed to controllers**) | Available | Available (Mahony + kinematics + VSLAM) | Available |
| **Locomotion, Kick & Get-Up** | Partial (MPC+TSID works in sim; RL walk/getup in `.npz`; `walk_policy` cannot kick) | QuinticWalk/Dynup + MuJoCo RL migration | Spline IK walk + keyframe getup + RL R&D | MPC+WBC / RL locomotion, kick, and getup |
| **RL Domain Randomization** | Partial (friction, link mass, fixed 2-step delay) | Unverified | Unverified | Available (`booster_gym` full actuator/env DR) |
| **Unified Deployment Format** | Partial (ONNX in `tracking_policy_node` vs `.npz` in `walking_controller`) | Unverified | Unverified | Available (unified sim/real deploy) |
| **Low-Level Safety & Deadlines** | **Strong** (`cpp_control_node`, `humanoid_safety`, RobStride guards) | Available | Available | Available (SDK/hardware limits) |
| **Monitoring, Logging & CI** | Partial (read-only Web UI; **no CI workflows** in `.github/`) | Available (live monitoring emphasized) | Available (`NUsight2`, NBS logs) | Available |

---

## 4. Prioritized Gap Analysis and Actionable Roadmap

### P0 — Hardware Bring-Up and Match-Participation Blockers

1. **Remove Ground-Truth Dependencies from Control Loops**
   - *Current gap:* In `sim-experimental-cyclonedds`, `walking_controller/walking_controller/node.py` (lines 244–245) subscribes to `/sim/ground_truth/odom` and `/sim/ground_truth/feet`; even `PolicyWalkController` (`node.py` lines 499–503) receives its IMU-like orientation and angular velocity from ground-truth `odom` rather than `/imu/data_raw`.
   - *Required action:*
     - **Immediate:** Add an explicit sensor-source switch in `walking_controller` so `PolicyWalkController` and `GetUpPolicy` consume `/imu/data_raw` directly, and regress in MuJoCo with simulated IMU noise and gyro bias enabled.
     - **Controller-grade:** Extend `leg_odometry` with an IMU + leg kinematics + contact-detection state estimator (e.g., Contact-Aided Invariant EKF) and torque/kinematic foot-contact estimation so MPC/TSID can operate without `/sim/ground_truth/*`.

2. **Promote `humanoid_mode_manager` Out of `dry_run` and Unify Policy Runtimes**
   - *Current gap:* `humanoid_universal/control/humanoid_mode_manager/README.md` documents four missing interfaces: `SelectSource` (multi-source mux in `cpp_control_node`), `Damp` (`kp = 0` damping-only stop path), `ResetController` (`/walk/reset`), and `ResetLocalization` (`/localization/reset`). Meanwhile, `tracking_policy_node` runs ONNX with `/policy/switch_model`, whereas `walking_controller` runs `.npz` MLPs (`PolicyWalkController` / `GetUpPolicy`) and returns `"unsupported with walk_policy"` on kick requests (`policy_walk.py` lines 54–55).
   - *Required action:* Implement the four mode-manager interfaces; standardize RL walk, balance, get-up, and kick policies onto a single ONNX inference/switching contract; and define either an RL kick/dribble policy or a deterministic transition between RL walking and kicking.

3. **Add a RoboCup / HSL GameController Client**
   - *Current gap:* No package parses official referee UDP packets. `own_goal_side` in `field_localizer` is a static parameter, and no node handles `INITIAL`, `READY`, `SET`, `PLAYING`, `FINISHED`, penalties, or kickoff rights.
   - *Required action:* Verify the 2026 HSL GameController packet specification (post HL+SPL merger) and create a `humanoid_game_controller` node (either wrapping `ros-sports/game_controller_hl` if compatible or implementing the updated UDP parser) publishing `/game/state` into `humanoid_mode_manager` and `field_localizer`.

4. **Build a Repeatable Behavior Layer**
   - *Current gap:* `humanoid_ball_chase` performs single-target tracking and a one-shot kick sequence that requires restarting the vision node afterward; there is no ball-search behavior when the ball is lost (`docs/vision_control_plan.md` specifies `SEARCH`, which is unimplemented).
   - *Required action:* Add a structured behavior layer (`BehaviorTree.CPP`, `py_trees`, or DSD-style tree) above `humanoid_mode_manager` executing a continuous match loop: *Search (head scan + body turn) → Approach → Align → Kick → Fall/GetUp recovery → Resume*, without requiring node restarts between shots.

5. **Harden RL Domain Randomization and Complete Hardware Bring-Up Verification**
   - *Current gap:* `tools/rl_env.py` randomizes only friction, link masses, and a fixed 2-step command delay. On `real-port-from-sim`, real-ball detection, real-IMU attitude/outlier handling, moving VIO, head IMU fusion, and physical RobStride closed-loop checks in `test.md` remain untested.
   - *Required action:* Expand `rl_env.py` (and GPU RL tasks) to randomize `kp`/`kd`, motor torque scale, variable delay/jitter, IMU noise/bias, joint zero offsets, backlash/joint friction, and payload/CoM offsets; execute the staged hardware bench checklist in `real-port-from-sim/test.md` before untethered deployment.

---

### P1 — Match Competitiveness and Field Reliability

1. **Visual Goal Localization (Eliminate Hardcoded Goal Coordinates):** Replace static `shoot_goal_x_m` / `shoot_goal_y_m` parameters with opponent goal coordinates derived from `/localization/global_pose` + `field_model.py`, cross-checked against live `td-perception` goalpost detections.
2. **Multi-Robot Detection, World Modeling, and Closed-Loop Avoidance:** `td-perception` already classifies `robot` (class 2). Add multi-object tracking for teammates/opponents, project obstacles into `/ball_chase/map` (`nav_msgs/OccupancyGrid`), and close the loop from `ball_chase_astar` `/ball_chase/global_path` into `/cmd_vel`.
3. **Team Communication and Role Assignment:** Implement standard team UDP messaging and cost-based dynamic role assignment (`Striker`, `Supporter`, `Goalie`) to avoid teammate collisions and coordinate kickoffs/defense.
4. **Active Gaze Scheduling (Ball Tracking vs. Localization Glances):** Use `/localization/global_status` (`last_feature_age_s` and uncertainty) to schedule brief upward/lateral localization glances during dribbling or long blind stretches, as identified in `evaluation/global_localization/README.md`.
5. **Field-Line Segmentation & Kidnap/Pickup Recovery:** Add white field-line pixel segmentation feeding the already-implemented `line_points_loglik` in `humanoid_universal/perception/humanoid_localization/humanoid_localization/mcl.py` (essential for Large/AdultSize fields and close-range dribbling). Add pickup detection (IMU + foot unloading), automatic post-pickup `reentry` localization reset, and faster mismatch detection (currently ~3–4 s lag after a 2 m kidnap).
6. **Camera & Head Extrinsic Calibration and Sensor Time Sync:** Offline localization benchmarks show that just a 2° head-pitch bias causes ~13 cm median localization error (`evaluation/global_localization/README.md`). Add a reproducible intrinsic/extrinsic calibration workflow (e.g., field-line optimization as used by Bit-Bots) and validate D435 + head IMU + joint-encoder timestamp synchronization on hardware (respecting cuVSLAM's 10 ms `imu_jitter_threshold_ms`).

---

### P2 — Engineering Infrastructure and Long-Term Maintainability

1. **Automated CI Pipeline:** `.github/` currently contains only `ISSUE_TEMPLATE/`. Add GitHub Actions workflows to build non-GPU packages and run the existing `pytest` / `ctest` suites on pull requests, and resolve pre-existing lint failures in `motor_control_hybrid` (`test.md`).
2. **Match Telemetry & Bag Replay:** Standardize `rosbag2` (MCAP) recording presets and offline replay/visualization tooling (e.g., Foxglove layouts) for post-match debugging of falls, command expiries, and localization jumps.
3. **Motor Calibration Execution Workflow:** `control_core` and `cpp_control_node` already support `HOME` and `SET_MECHANICAL_ZERO` via `AbstractCommand`, while `humanoid_safety` Web UI remains read-only preview. Provide a dedicated, operator-gated CLI or confirmed service workflow for physical motor zeroing and homing.
4. **Preserve `cpp_control_node` Over Generic `ros2_control` Replacement:** Do not replace `cpp_control_node` with a generic `ros2_control` `controller_manager`, as the current per-joint absolute deadline and watchdog semantics are stricter and hardware-aligned. If ecosystem compatibility is desired later, expose an optional `ros2_control` `SystemInterface` wrapper rather than weakening the core scheduler.
5. **Simulation Fidelity & Documentation Hygiene:** Add battery voltage-sag and thermal models plus multi-robot match fixtures to `humanoid_sim`; un-weld the `STS3215` head joints in the full-body MJCF when actuator parameters are measured; update `KidSize`/`AdultSize` naming and stale joint-count notes (`18` vs `20` joints) to align with 2026 HSL terminology; and review/commit the staged `field_localizer` and `rl_mirror` work cleanly.
