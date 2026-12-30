# Platform Layer Architecture & Repository Inventory

本文档定义 `triton-droids/embedded` 仓库的多平台分层约定、硬依赖边界，以及当前仓库所有包、节点与固件的现状盘点。

目标是让同一套**感知与决策代码**能够以最小适配成本运行在多种人形机器人平台上：

- **Triton**（自研机器人：RobStride CAN 腿/臂电机 + STS3215/Pico 头部 + BNO085/MPU9250/LSM6DSO IMU + RealSense D435）
- **Booster K1 / T1**（官方 `booster_robotics_sdk`：`B1LocoClient` 的 `Move` / `RotateHead` / `GetUp` / `VisualKick` / `ChangeMode`，原生话题 `rt/imu/data`、`rt/odom`、`rt/joint_states`、`rt/tf`）
- **未来平台**（例如 Unitree G1 / `unitree_sdk2`）

---

## 1. 三层架构约定

```text
+-----------------------------------------------------------------------+
|  Generic Layer (通用层 — 跨平台共用，严禁依赖任何平台 SDK/驱动)        |
|  - 感知: ball_chase_vision, YOLO/Isaac YOLO, world_model,             |
|          field_localizer, vio_localizer, avoidance_node,              |
|          depth_obstacle_node                                          |
|  - 决策: humanoid_task_bt, humanoid_mode_manager/core/                |
|  - 安全通用核心: SafetySupervisor 锁存, /safety/estop, IMU/跌倒看门狗   |
|  - 工具: Cyber-HUD, bt_web_monitor, evaluation/bt_jetson              |
+-----------------------------------+-----------------------------------+
                                    |
                                    v
+-----------------------------------------------------------------------+
|  Platform Interface (平台接口 — docs/platform_interface.md)           |
|  - 标准 ROS 2 话题、消息 (humanoid_universal/control/platform_interfaces)、REP-105 TF     |
|  - 平台能力描述: platforms/<platform>/platform_caps*.yaml             |
|  - 通用层只允许通过该接口与下层交互                                    |
+-----------------------------------+-----------------------------------+
                                    |
                                    v
+-----------------------------------------------------------------------+
|  Platform Adapter Layer (平台适配层 — 每平台独立目录 platforms/<p>/)   |
|  - platforms/triton/  (登记并包装原地保留的 RobStride/STS3215/URDF 包) |
|  - Booster K1/T1: robocup-simulations booster/ros/ (B1LocoClient + rt/*)|
|  - 将 HighLevelAction 翻译为 SDK/驱动调用，将传感器转为统一格式        |
+-----------------------------------------------------------------------+
```

### 1.1 硬规则（CI / 自动测试强制检查）

1. **禁止跨层依赖**：通用层代码**绝对不允许** `#include` 或 `import` 任何平台 SDK、驱动或硬件专用包，包括但不限于：
   - RobStride / Triton 底层控制：`robstride`、`motor_control_hybrid`、`control_core`
   - 头部舵机与串口桥：`sts3215`、`pico_head_bridge`、`pico_head_stream_mpy`
   - Booster SDK：`booster_robotics_sdk`、`booster_interface`、`booster_platform_adapter`
   - Unitree SDK：`unitree_sdk2`、`unitree_go`、`unitree_hg`
   - 自动检查脚本：`scripts/check_platform_deps.py`（同时由 pytest 套件执行）。
2. **既有单写者与安全不变量保持不变**：
   - 只有 `cpp_control_node` 写 `/motor_commands`（Triton 平台）。
   - 迁移完成前，`track_node` 仍是 `/head/servo_target_rad`（及 `pitch_tracker` 对 `/head/tilt_target_rad`）的唯一发布者。
   - `avoidance_node` 仍是 `/ball_chase/cmd_vel` 的唯一发布者（避障开启时）。
   - `/safety/estop` 保持 `RELIABLE + TRANSIENT_LOCAL` 锁存语义，任何学习模型或平台适配器不得绕过急停。
3. **默认行为零回归**：默认启动参数为 `platform:=triton`，现有 `robot:=legs|full_body_arms` 作为 Triton 内部选项保留，默认启动方式与运行行为与整理前完全一致。

### 1.2 `universal` + 按平台独立构建（无需拆分长期分支）

全仓 ROS 2 / CMake 包按归属登记在以下声明式清单中（覆盖全部 17 个工作空间包，由 `platforms/triton/test/test_triton_platform.py` 强制校验无遗漏、无重复）：

- `humanoid_universal/platforms/universal_packages.txt`：跨平台通用包（`platform_interfaces`、`humanoid_task_bt`、`humanoid_obstacle_cpp`、`humanoid_vision`、`humanoid_localization[_cpp]`、`humanoid_ball_chase`、`humanoid_mode_manager`、`humanoid_safety[_cpp]`、`humanoid_bringup`、`humanoid_robocup_game`）
- `platforms/triton/packages.txt`：Triton 专用包（`control_core`、`motor_control_interfaces`、`motor_control_hybrid`、`humanoid_leg_description`、`humanoid_full_body_description`）
- Booster K1/T1 专用包（`booster_sdk_client`、`booster_platform_adapter`）不在本仓库：它们位于 [triton-droids/robocup-simulations](https://github.com/triton-droids/robocup-simulations) 的 `booster/ros/`，与其余 K1 代码放在一起。`build_platform.sh booster` 需设置 `BOOSTER_ROS_DIR=<robocup-simulations>/booster/ros`，colcon 会同时搜索该目录。

通过 `scripts/build_platform.sh` 可在不拆分 git 分支的情况下按平台选择性编译：

```bash
scripts/build_platform.sh universal   # 仅编通用层
BOOSTER_ROS_DIR=<robocup-simulations>/booster/ros \
  scripts/build_platform.sh booster   # 仅编通用层 + Booster（完全跳过 Triton CAN/URDF）
scripts/build_platform.sh triton      # 仅编通用层 + Triton（跳过 Booster）
scripts/build_platform.sh all         # 全量构建
```

---

## 2. 仓库现状盘点表

下表按包与可执行节点盘点归属层、话题/服务接口及平台耦合点。

> **层级图例**：
> - **Generic**：跨平台通用层
> - **Platform (Triton)**：Triton 专用平台层（原地保留，不搬移代码目录，已在 `platforms/triton/README.md` 登记）
> - **Platform (Booster)**：Booster K1/T1 适配层（空壳）
> - **Interface**：平台接口契约包
> - **Transitional / Mixed**：核心算法通用，但当前包含需按阶段剥离的平台耦合点

| 包 / 目录 | 节点 / 模块 | 归属层 | 订阅 / 调用的输入 | 发布 / 提供的输出 | 平台相关依赖与备注 |
|---|---|---|---|---|---|
| `humanoid_universal/control/platform_interfaces` | `HighLevelAction.msg`, `PlatformStatus.msg`, `GazeTarget.msg` | **Interface** | — | 统一平台 ROS 2 消息定义 | 纯 `std_msgs`/`builtin_interfaces`/`geometry_msgs`，兼容 Humble & Jazzy |
| `humanoid_universal/control/humanoid_task_bt` | `task_bt_node` | **Generic** | `/safety/estop`, `/mode_manager/state`, `/walk/status`, `/ball_chase/status`, `/ball_chase/goal`, `/task_bt/test_override`, TF | `/task_bt/cmd_vel` (可配置，常重映射为 `/ball_chase/cmd_vel_direct`), `/task_bt/head_yaw_rad`, `/walk/kick`, `/mode_manager/request`, `/task_bt/state`, `/task_bt/tree_snapshot`, `/task_bt/reload_tree` | 话题名已完全参数化；唯一轻微 Triton 痕迹是无 `mode_manager` 时默认 `robot_mode` 回退字符串 `"gantry"`（后续可改为 `"stand"` 或读取 `PlatformStatus`） |
| `humanoid_universal/control/humanoid_task_bt` | `bt_web_monitor` | **Generic** | `/task_bt/tree_snapshot`, `/task_bt/state` | 只读 HTTP/Web UI (`:8082`) | 无平台依赖 |
| `humanoid_universal/control/humanoid_mode_manager` | `core/` (`machine.py`, `states.py`, `observation.py`, `actions.py`) | **Generic (含 Triton 生命周期态)** | 纯 Python `Observation`（无 ROS 依赖） | 纯 Python `Action` 列表 | 见第 3.4 节：`STAND/WALK/KICK/FALLING/FALLEN/GETUP/ESTOP` 通用；`ENABLING/HOMING/GANTRY` 与 `SubmitCommand/SelectSource/Damp/SwitchModel` 对应 Triton `control_core` |
| `humanoid_universal/control/humanoid_mode_manager` | `ros/node.py` (`mode_manager`) | **Transitional (Triton ROS 适配)** | `/safety/estop`, `/safety/status`, `/joint_states`, `/imu/data_raw`, `/policy/status` 或 `/walk/status`, `/safety/fall_warning`, `/ball_chase/cmd_vel`, `/control_core/abstract_command_status`, `/localization/status`, `/mode_manager/request` | `/mode_manager/state`, `/walk/kick`, `/mode_manager/cmd_vel` (可选), `/mode_manager/{enable,disable,reset,release}`, 客户端调用 `/control_core/*`, `/policy/switch_model`, `/safety/reset`, `/walk/reset`, `/localization/reset` | 直接 `import motor_control_interfaces` 调用 Triton `control_core` 服务；`controller: platform`（Booster）只读 `/platform/status` 与安全话题，经 `/platform/mode_request` → `action_mux_node` 请求模式 |
| `humanoid_universal/perception/humanoid_ball_chase` | `ball_chase_vision` | **Generic** | 彩色/深度图像与 `CameraInfo`, `/isaac_yolo/detections`, `/camera/camera/extrinsics/depth_to_color` (可选), `/ball_chase/debug/blind`, TF | `/vision/target_center`, `/vision/ball_3d_position`, `/vision/ball_roi_hint`, `/ball_chase/head_target`, `/ball_chase/status`, (可选 legacy `/ball_chase/cmd_vel`, `/walk/kick`) | 默认话题前缀为 `/camera/camera/...`（D435 命名空间）；可选导入 `realsense2_camera_msgs.msg.Extrinsics`（已有 graceful fallback，缺失时走 TF） |
| `humanoid_universal/perception/humanoid_ball_chase` | `ball_chase_astar` | **Generic** | `/ball_chase/map`, `/odom` 或 `/localization/odom`, `/ball_chase/goal` | `/ball_chase/global_path`, `/ball_chase/planner_status` | 无平台依赖 |
| `humanoid_universal/perception/humanoid_ball_chase` | `ball_chase_avoidance`, `ball_chase_depth_obstacles` | **Generic** | 同 `humanoid_obstacle_cpp`（Python fallback） | `/ball_chase/cmd_vel`, `/obstacles/track_grid`, `/obstacles/depth_points`, `/local_costmap/costmap` | 无平台依赖；`avoidance` 保留 `floating_base` +90° 兼容开关 |
| `humanoid_universal/perception/humanoid_ball_chase` | `isaac_roi_crop`, `isaac_roi_merger` | **Generic** | 彩色图像、`CameraInfo`、`/vision/ball_roi_hint`、`/isaac_yolo/{global,roi}/detections` | `/isaac_yolo/roi/image_raw`, `/isaac_yolo/detections` | 无平台依赖（GPU/Isaac 容器辅助节点） |
| `humanoid_universal/perception/humanoid_ball_chase` | `launch/isaac_yolo.launch.py`, `launch/ball_chase.launch.py` | **Mixed (启动编排)** | Launch 参数 | 编排感知、BT、避障、可选 D435 及 `robot.launch.py` | `isaac_yolo.launch.py` 含 `realsense2_camera` 组合节点参数；`ball_chase.launch.py` 已增加 `platform:=triton\|booster_k1\|booster_t1` |
| `humanoid_universal/perception/humanoid_obstacle_cpp` | `avoidance_node` | **Generic** | `/ball_chase/cmd_vel_direct`, `/odom`, `/vision/ball_3d_position`, `/ball_chase/map`, `/local_costmap/costmap`, `/isaac_yolo/detections`, 深度图与 `CameraInfo`, TF | `/ball_chase/cmd_vel` (**唯一发布者**), `/obstacles/track_grid` | 无平台 SDK 依赖；含 `auto_floating_base_yaw` 兼容参数 |
| `humanoid_universal/perception/humanoid_obstacle_cpp` | `depth_obstacle_node` | **Generic** | 深度图与 `CameraInfo`, `/isaac_yolo/detections`, `/vision/ball_3d_position`, TF | `/obstacles/depth_points`, `/obstacles/ground_plane`, `/local_costmap/costmap` | 无平台 SDK 依赖；默认深度话题可参数化 |
| `humanoid_universal/perception/humanoid_vision` | `ball_detection_node`, `image_viewer_node`, `algorithm/` | **Generic** | 彩色/深度图与 `CameraInfo`, `/vision/ball_roi_hint` | `/vision/target_center`, `/vision/ball_3d_position`, `/vision/ball_track`, `/vision/ball_velocity`, `/vision/scene_objects`, `/vision/ball_detections` | 无平台 SDK 依赖 |
| `humanoid_universal/perception/humanoid_vision` | `gaze_tracker_node` | **Generic** | `/ball_chase/head_target` 或 `/vision/target_center`, `CameraInfo`, `/imu/data`, `/task_bt/head_yaw_rad` | `/platform/gaze_target` (`GazeTarget`, 带 `valid_until`) | **P0 已落地**：纯 REP-103 2 轴视线跟踪 + VOR，零舵机/平台依赖；非 Triton 平台默认启用 |
| `humanoid_universal/perception/humanoid_vision` | `track_node` | **Transitional (平台耦合)** | `/vision/target_center` 或 `/ball_chase/head_target`, `CameraInfo`, `/imu/data_raw` 或 `/head/imu`, `fallback_topic` (`/task_bt/head_yaw_rad`), `yaw_angle_topic` | `/head/servo_target_rad` (yaw **唯一发布者**) / `/head/tilt_target_rad` (pitch) | Triton 默认保留零回归；新平台已改用 `gaze_tracker_node`（Triton 可选切到 `gaze_tracker_node + triton_head_adapter`） |
| `humanoid_universal/perception/humanoid_vision` | `head_state_node` | **Platform (Triton)** | `/head/servo_target_rad`, `/head/tilt_target_rad` | `/head/joint_states` (`neck_yaw_joint`, `neck_pitch_joint`) | Triton 无编码器开环头部的临时 TF 回退节点 |
| `humanoid_universal/perception/humanoid_localization` | `field_localizer` (`field_node.py`, `field_model.py`, `mcl.py`) | **Generic** | `/isaac_yolo/detections`, `/odom` 或 `/localization/odom`, 深度/CameraInfo, `/initialpose`, TF | `/field/pose`, `map -> odom` TF | 仅 `base_height_m` (Triton 0.63 m) 为平台参数 |
| `humanoid_universal/perception/humanoid_localization` & `_cpp` | `vio_localizer` (`node.py` / `vio_localizer_node.cpp`), `vio_stream` | **Generic** | `/visual_slam/tracking/odometry`, `/imu/data_raw` 或 `/head/imu`, `/joint_states`, TF | `/localization/odom`, `/localization/status`, `odom -> base_link` TF, `/localization/reset` | 无平台 SDK 依赖 |
| `humanoid_universal/perception/humanoid_localization` & `_cpp` | `leg_odometry` (`leg_odometry_node.{py,cpp}`, `robot_model.py`) | **Platform (Triton)** | `/imu/data_raw`, `/joint_states` | `/odom`, `/leg_odometry/status`, TF | 强绑定 `humanoid_leg_description` URDF 运动学与 `base_forward_axis: positive_y` |
| `humanoid_universal/perception/humanoid_localization` | `pico_head_bridge` (`head_bridge.py`, `pico_head_stream_mpy.py`) | **Platform (Triton)** | 串口 `/dev/ttyACM*`, `/head/servo_target_rad`, `/head/tilt_target_rad` | `/head/imu`, `/imu/data_raw` (可选 MPU9250), `/head/joint_states`, `/head/bridge_status`, TF | RP2040 串口 + STS3215 + LSM6DSO 硬件桥接 |
| `humanoid_universal/safety/humanoid_safety` | `safety_node` (核心框架 + `checks/{base,supervisor,imu,power}.py`), `diagnostics_node`, `fall_predictor` | **Generic** | `/imu/data_raw`, `/battery_state` | `/safety/estop` (**锁存**), `/safety/status`, `/safety/reset`, `/safety/fall_warning` (advisory) | 通用急停锁存、看门狗框架、IMU 跌倒/超时/卡死检查、电池检查 |
| `humanoid_universal/safety/humanoid_safety` | `checks/{motors,comms,joints}.py`, `motor_web_node`, `self_collision`, `joint_state_monitor_node` | **Platform (Triton)** | `/motor_telemetry`, `/can_timing`, `/joint_states`, `motors.yaml`, `humanoid_leg_description` | `/safety/status` 硬件条目, Motor Web UI (`:8080`), 调用 `motor_control_interfaces` 服务 | 依赖 RobStride 温度/力矩/CAN 监控与 Triton URDF 自碰撞检查 |
| `control/motor_control_interfaces` | `MotorCommand`, `MotorFeedback`, `AbstractCommand`, 服务 | **Platform (Triton)** | — | Triton 底层电机与 `control_core` 接口 | 仅供 Triton 底层控制/安全/模式管理 ROS 封装使用 |
| `control/motor_control_hybrid` | `cpp_control_node`, `robstride_can_node`, `encos_can_node`, `python_can_node`, `tracking_policy_node`, `fake_motor_node` | **Platform (Triton)** | `/policy/desired_motor_subset`, `/safety/estop`, `/imu/data_raw`, `/joint_states`, SocketCAN `can1` | `/motor_commands` (**仅 `cpp_control_node` 写**), `/joint_states`, `/motor_telemetry`, `/can_timing`, `/control_core/*` | Triton 完整 RobStride/Encos SocketCAN 驱动与 10-DoF/全身 RL 跟踪策略 |
| `libraries/control_core` | C++ `control_core` 状态机库 | **Platform (Triton)** | — | 被 `cpp_control_node` 链接 | Triton 电机 ENABLE/DISABLE/HOME/ZERO 与阻尼控制状态机 |
| `description/humanoid_leg_description`, `description/humanoid_full_body_description` | URDF / meshes / `motors_full_body.yaml` | **Platform (Triton)** | — | `robot_state_publisher` 模型与动力学配置 | 对应 Triton `robot:=legs` 与 `robot:=full_body_arms` |
| `humanoid_universal/bringup/humanoid_bringup` | `launch/robot.launch.py`, `launch_profiles.py` | **Mixed (顶层编排)** | `platform:=triton\|booster_k1\|booster_t1`, `robot:=legs\|full_body_arms` | 根据 `platform` 分派 Triton 栈或 Booster 适配节点 | 默认 `platform:=triton` 与整理前完全一致 |
| `humanoid_universal/bringup/humanoid_bringup` | `action_mux_node` | **Generic** | `/ball_chase/cmd_vel`, `/platform/gaze_target`, `/task_bt/head_yaw_rad`, `/walk/kick`, `/mode_manager/request`, `/safety/estop` | `/platform/high_level_action` (`HighLevelAction`) | **P1 已落地**：聚合通用层输出、单调收紧 `valid_until`、急停 fail-closed；非 Triton 平台默认启用 |
| `humanoid_universal/bringup/humanoid_bringup` | `triton_head_adapter.py` | **Platform (Triton)** | `/platform/gaze_target` | `/head/servo_target_rad`, `/head/tilt_target_rad` | 将 REP-103 `GazeTarget` 转为 Triton STS3215 角度并执行 `±1.7453 rad` 限位与过期停发 |
| `humanoid_universal/bringup/humanoid_bringup` | `pico_head_bridge.py`, `launch/head_vio_track.launch.py` | **Platform (Triton)** | `/dev/ttyACM0`, `/head/servo_target_rad`, `/head/tilt_target_rad` | `/head/imu`, `/head/joint_states` | Triton Pico + STS3215 头部桥接 |
| `hardware/` (`COLCON_IGNORE`) | `policy_imu_microros`, `humanoid_vision_microros`, `pico_head_firmware`, `attitude_sensing_pkg`, `humanoid_arm_description`, `robstride_gain_tuner` | **Platform (Triton)** | MCU I2C/UART/CAN | micro-ROS `/imu/data_raw`, 头部串口协议 | ESP32-S3 / RP2040 固件与 Triton 硬件调试工具 |
| `scripts/cyber_hud` | `hud_web_bridge.py` + `static/` | **Generic** | 话题只读订阅（图像、定位、BT、安全、可选电机遥测） | HTTP/SSE/MJPEG Web HUD | 严格只读，零发布者 |
| `evaluation/bt_jetson` | `run_real.sh`, `tools/*`（除 `fake_motors_runner.py`） | **Generic** | 离线/实机回放与性能剖析 | 评测报告与延迟统计 | 评测工具通用；`tools/fake_motors_runner.py` 为 Triton vcan `fake_robstride_motors` 台架辅助脚本 |
| robocup-simulations `booster/ros/booster_platform_adapter`（外部仓库） | `booster_adapter_node` | **Platform (Booster)** | `/platform/high_level_action`, `rt/imu/data`, `rt/odom`, `rt/joint_states`, `rt/tf` | `/platform/status`, `/imu/data`, `/odom`, `/joint_states`, `/tf`, SDK 占位调用日志 | 零 `booster_robotics_sdk` 编译依赖，用于打样验证 |

---

## 3. 重点核查结论

### 3.1 `humanoid_task_bt`
- 输出 `/task_bt/cmd_vel`、`/task_bt/head_yaw_rad`、`/walk/kick`、`/mode_manager/request` 均已通过 ROS 参数可配，不直接写任何平台驱动话题。
- 代码内未包含任何平台 SDK 头文件。唯一需要留意的轻量耦合点：当 `require_mode_manager:=false` 且未收到 `/mode_manager/state` 时，`task_bt_node.cpp` 回退 `obs.robot_mode = "gantry"`；后续切到 `PlatformStatus` 后可改为读取 `ready_for_commands` 与 `state`。

### 3.2 `humanoid_universal/perception/humanoid_vision` 的 `track_node`
- 当前 `track_node` 是 `/head/servo_target_rad`（以及 `pitch_tracker` 对 `/head/tilt_target_rad`）的**唯一发布者**。
- 它直接把像素误差积分成绝对舵机弧度，并硬编码了 STS3215 机械限位（`kMaxMechAngleRad = 1.7454` rad）、舵机方向符号 `direction` 以及“断流触发 MCU 看门狗释放舵机”的硬件约定。
- **结论**：这是通用感知层切向多平台时的**第一优先级（P0）迁移点**。未来应拆为通用视线跟踪器（发布 `platform_interfaces/GazeTarget`）+ 各平台头部适配（Triton 映射到 STS3215 舵机角度，Booster 映射到 `B1LocoClient::RotateHead`）。本次整理保持 `track_node` 逻辑与单写者约定不变。

### 3.3 `humanoid_universal/perception/humanoid_obstacle_cpp` 的 `avoidance_node`
- 当前是 `/ball_chase/cmd_vel` 的**唯一发布者**（`avoidance!=off` 时），纯标准 ROS 2 依赖，零平台 SDK 引用。
- 唯一平台历史兼容项是 `auto_floating_base_yaw`（针对 `child_frame_id == "floating_base"` 加 $+\pi/2$ 偏置），可通过参数关闭或保持 REP-105 `base_footprint`/`base_link` 标准自动跳过。

### 3.4 `humanoid_mode_manager`（`core/` vs `ros/` 核对）
- `core/` 已经是零 ROS、零 SDK 依赖的纯 Python 状态机，但状态与动作语义中混合了两类概念：
  - **跨平台通用状态**：`BOOT`、`DISABLED`、`STAND`、`WALK`、`KICK`、`SQUAT`、`FALLING`、`FALLEN`、`GETUP`、`ESTOP`、`FAULT`，以及导航子状态 `NavMode`（`NAVIGATE`/`LOCAL_ONLY`/`HOLD`/`UNKNOWN`）。
  - **Triton 专用生命周期状态与动作**：
    - `ENABLING`（向 `control_core` 提交 `AbstractCommand.ENABLE` 并等待 `COMPLETED`）
    - `HOMING`（向 `control_core` 提交 `AbstractCommand.HOME` 回零）
    - `GANTRY`（龙门架/吊架保护等待操作员 `release` 后才允许落地站立；由 Triton 实机调试流程引入）
    - `DAMPING` 及其动作 `Damp(duration)`、`SelectSource`（切换 `cpp_control_node` 输入源）、`SwitchModel`（切换 Triton ONNX 策略）
- `ros/node.py` 直接 `import motor_control_interfaces` 并调用 `/control_core/*` 服务，属于 Triton ROS 适配层。Booster 使用 `controller: platform`：复用同一状态机，跳过 `HOMING/GANTRY/DAMPING`，模式切换由适配器映射到 `B1LocoClient::ChangeMode`；`GetUp()` 尚未接入。

### 3.5 `humanoid_safety` 通用与 Triton 专用拆分
- **通用部分**：
  - `SafetySupervisor` 与 `SafetyCheck` 基类（`checks/base.py`、`checks/supervisor.py`）：确定性 fail-closed 锁存器、启动宽限期、人工 `/safety/reset` 解除机制。
  - `/safety/estop`（`RELIABLE + TRANSIENT_LOCAL`）与 `/safety/status`（`DiagnosticArray`）及 `diagnostics_node.py` 进程隔离。
  - `checks/imu.py`（`FallDetectionCheck`、`ImuFreshnessCheck`、`ImuStuckCheck`）与 `checks/power.py`（`BatteryVoltageCheck`）。
  - `fall_predictor`（shadow/advisory-only 跌倒预警，永不解除急停、永不写电机）。
- **Triton 专用部分**：
  - `checks/motors.py`（电机温度、故障位、力矩、反馈超时 — 依赖 `/motor_telemetry` 与 `motors.yaml`）。
  - `checks/comms.py`（`CanLinkCheck` — 依赖 `/can_timing`）。
  - `checks/joints.py`（依赖 Triton `motors.yaml` 关节限位）。
  - `motor_web_node.py`（依赖 `motor_control_interfaces` 提供 RobStride 置零/阻尼/使能网页操作）。
  - `self_collision/`（依赖 Triton `humanoid_leg_description` URDF 与 Pinocchio）。

### 3.6 Triton 专用底层包（原地保留）
以下包与目录全部归属 Triton 平台层，**保持原路径不动**，避免破坏 colcon 依赖图与 git 历史，已在 `platforms/triton/README.md` 登记：
- `control/motor_control_hybrid`
- `control/motor_control_interfaces`
- `libraries/control_core`
- `humanoid_universal/perception/humanoid_localization[_cpp]` 中的 `leg_odometry` 与 `pico_head_bridge`
- `humanoid_universal/bringup/humanoid_bringup/humanoid_bringup/pico_head_bridge.py` 与 `scripts/sts3215_*`
- `description/humanoid_leg_description`、`description/humanoid_full_body_description`
- `hardware/`（ESP32-S3 BNO085、ESP32 头部 micro-ROS、RP2040 Pico 头部固件等）

### 3.7 RealSense D435 相机参数分散现状
当前 D435 参数分散在以下 6 处：
1. `humanoid_universal/perception/humanoid_ball_chase/launch/isaac_yolo.launch.py`：`realsense_color_profile=1280x720x30`、`realsense_depth_profile=640x480x30`、`realsense_infra_profile=640x480x30`、`realsense_emitter_enabled=0`、`align_depth=false`、`enable_sync=true`、`publish_tf=true`
2. `humanoid_universal/perception/humanoid_vision/launch/head_tracking.launch.py`：`color_profile=1280,720,30`、`depth_profile=640,480,30`、`depth_module.emitter_enabled=0`
3. `humanoid_universal/perception/humanoid_localization/launch/vio_d435.launch.py`：`color_profile=1280,720,30`、`infra_profile=640,480,30`、`camera_upside_down`、`emitter_enabled=0`
4. `scripts/run_real_perception.sh`：调用 `isaac_yolo.launch.py enable_realsense:=true with_cuvslam:=true`
5. `scripts/run_head_vio_ball.sh`：环境变量 `COLOR_PROFILE=1280,720,30`、`INFRA_PROFILE=640,480,30`、`CAMERA_UPSIDE_DOWN=true`、`CAMERA_YAW=-1.570796`
6. `config/launch_profiles.json`：`head_tracking` profile 中的 `color_profile` / `depth_profile`

本次整理已在 `platforms/triton/config/camera_d435_triton.yaml` 汇总统一样本配置（作为 Triton 平台覆盖参考），同时不改变上述现有脚本的默认参数值。
