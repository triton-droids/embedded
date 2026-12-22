# Booster Platform Adapter (K1 / T1)

本目录为 **Booster K1 / T1** 共用的平台适配层目录，支持三种运行后端：

- **`stub`（默认，`dry_run:=true`）**：零 `booster_robotics_sdk` 依赖，打印精确的 `B1LocoClient` 占位调用，适合离线开发、CI 和接口验证。
- **`python_sdk`（`dry_run:=false sdk_backend:=python_sdk`）**：延迟导入官方 `booster_robotics_sdk_python`，直接调用 FastDDS `ChannelFactory.Instance().Init(...)` 与 `B1LocoClient`。
- **`ros2_rpc`（`dry_run:=false sdk_backend:=ros2_rpc`）**：延迟导入 `BoosterRobotics/robocup_demo` 的 `booster_msgs/msg/RpcReqMsg`，向 `LocoApiTopicReq` 发送精确 JSON RPC 请求（与 `robocup_demo/src/brain/src/robot_client.cpp` 线格式一致）。

---

## 1. 目录内容

| 路径 | 用途 |
|---|---|
| `packages.txt` | Booster 平台包清单（供 `scripts/build_platform.sh booster` 按平台独立编译） |
| `platform_caps_k1.yaml` | Booster K1 能力清单（关节与速度验证自 `booster_assets` `K1_22dof.xml` 与 `k1_walk`） |
| `platform_caps_t1.yaml` | Booster T1 能力清单（未实测项标 `TODO`） |
| `booster_platform_adapter/` | ROS 2 `ament_python` 适配包（`sdk_protocol.py`、`sdk_real.py`、`sdk_stub.py`、`adapter_node.py`） |

---

## 2. 已核对的上游 Booster SDK / `robocup_demo` 接口映射

所有常量、API ID、枚举与 JSON 字段均核对自官方上游 `BoosterRobotics/booster_robotics_sdk`（`b1_loco_client.hpp` / `b1_loco_api.hpp` / `b1_api_const.hpp` / `robot_shared.hpp`）与 `BoosterRobotics/robocup_demo`（`robot_client.cpp` / `Kick.msg` / `FallDownState.msg` / `RpcReqMsg.msg`）：

| 通用接口 | Booster `B1LocoClient` / ROS 2 线格式 | API ID / 话题 | 备注 |
|---|---|---|---|
| `HighLevelAction` (`vx`, `vy`, `wz`) | `MoveCommand(vx, vy, vyaw)` / `Move(...)` | `kMove = 2001` (`{"vx","vy","vyaw"}`) | 经 `platform_caps` 限幅 + `valid_until` 与看门狗归零 |
| `HighLevelAction.gaze` / `GazeTarget` | `RotateHead(pitch, yaw)` | `kRotateHead = 2004` (`{"pitch","yaw"}`) | 支持 `MODE_ANGLES` 与基于 TF2 的 `MODE_POINT_3D` 自动投影 |
| `HighLevelAction` (`kick_type`) | `VisualKick(start=True/False, version)` + `rt/kick_ball` (`brain/msg/Kick`) | `kVisualKick = 2038` (`{"start","version"}`) + `rt/kick_ball` | 触发后按 `kick_duration_s` 自动调用 `VisualKick(False)` 并退出 `STATE_KICK` |
| `HighLevelAction` (`MODE_GETUP`) | `GetUp(version)` | `kGetUp = 2008` (`{"version"}`) | `kV1=0` 支持 K1/T1/T2；`kV2=1` 仅限 K1（T1 自动回退 `kV1`）；同帧抑制 `Move()` |
| `HighLevelAction` (`MODE_*`) / `/safety/estop` | `ChangeMode(RobotMode)`（边沿触发） | `kChangeMode = 2000` (`{"mode"}`) | 异步非阻塞工作线程派发；直连 `/safety/estop` fail-closed 并同时门控 `/platform/gaze_target` |
| `rt/imu/data`, `rt/odom`, `rt/joint_states`, `rt/tf` | 转发至 `/imu/data`（+`/imu/data_raw`）、`/odom`、`/joint_states`、`/tf` | ROS 桥接话题 | `rt/tf` 自动将 `trunk` 规范化为 REP-105 `base_link`，并带自环保护 |
| `rt/fall_down` (`booster_interface/msg/FallDownState`) | 映射到 `PlatformStatus.fallen` 与 `state` | `IS_READY=0`, `IS_FALLING=1`, `HAS_FALLEN=2`, `IS_GETTING_UP=3` | 安装 `booster_interface` 时自动订阅 |
| `rt/battery_state` (`booster_interface/msg/BatteryState`) | 映射到 `PlatformStatus.battery_percentage` (`soc`) 与 `battery_voltage_v` (`voltage`) | `rt/battery_state` | 安装 `booster_interface` 时自动订阅 |

---

## 3. 独立编译与独立启动

Booster 与 Triton 默认编译到各自隔离的 `build/booster` + `install/booster` 目录，不依赖任何 Triton CAN/URDF 包：

```bash
# 1. 独立编译 Booster 工作区（Jetson 7GB 可附加 --sequential）
scripts/build_platform.sh booster
source install/booster/setup.bash

# 2. 独立启动 Booster 底座（适配器 + 通用 IMU 安全监控，零 Triton 依赖）
ros2 launch booster_platform_adapter booster_robot.launch.py platform_model:=booster_k1 dry_run:=true
ros2 launch launch/run.launch.py profile:=booster_k1_base

# 3. 仅启动适配器干跑 / 真机
ros2 launch booster_platform_adapter booster_adapter.launch.py platform_model:=booster_k1 dry_run:=true
ros2 launch booster_platform_adapter booster_robot.launch.py \
  platform_model:=booster_k1 dry_run:=false sdk_backend:=auto network_interface:=eth0

# 4. 完整通用感知/BT + Booster（干跑 / 真机）
ros2 launch launch/run.launch.py profile:=booster_k1_dry_run
ros2 launch launch/run.launch.py profile:=booster_k1_real

# 5. 强制走 robocup_demo ROS 2 RPC 桥（booster_msgs/RpcReqMsg -> LocoApiTopicReq）
ros2 launch booster_platform_adapter booster_robot.launch.py \
  platform_model:=booster_k1 dry_run:=false sdk_backend:=ros2_rpc use_soccer_mode:=true
```
