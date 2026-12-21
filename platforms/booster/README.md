# Booster Platform Adapter (K1 / T1)

本目录为 **Booster K1 / T1** 共用的平台适配层目录（当前为空壳骨架，**不引入 `booster_robotics_sdk` 编译依赖**），用于验证统一平台接口（`docs/platform_interface.md`）接入新机器人平台的顺畅度。

---

## 1. 目录内容

| 路径 | 用途 |
|---|---|
| `platform_caps_k1.yaml` | Booster K1 能力清单（部分值取自 `booster_assets` `K1_22dof.xml` 与 `k1_walk` 实测，未确认项标 `TODO`） |
| `platform_caps_t1.yaml` | Booster T1 能力清单（未确认项标 `TODO`） |
| `booster_platform_adapter/` | ROS 2 `ament_python` 适配节点包（`booster_adapter_node`），订阅 `/platform/high_level_action`、转发 `rt/*` 话题并发布 `/platform/status` |

---

## 2. 适配映射关系（SDK 占位）

| 通用接口输入 / 输出 | Booster 原生接口 | 当前骨架状态 |
|---|---|---|
| `/platform/high_level_action` (`velocity_valid`, `vx`, `vy`, `wz`) | `B1LocoClient::Move(vx, vy, vyaw)` | 限幅 + `valid_until` 校验 + 占位日志 (`sdk_stub.py`) |
| `/platform/high_level_action.gaze` / `/platform/gaze_target` | `B1LocoClient::RotateHead(pitch, yaw)`（3D 注视点需经 TF 投影） | 限幅 + 占位日志 |
| `/platform/high_level_action` (`kick_type`, `kick_foot`, `kick_direction_rad`, `kick_ball_speed_m_s`) | `B1LocoClient::VisualKick(...)` + `rt/kick_ball` | 占位日志 |
| `/platform/high_level_action` (`mode_request == MODE_GETUP`) | `B1LocoClient::GetUp()` | 占位日志 |
| `/platform/high_level_action` (`mode_request` 其他模式) | `B1LocoClient::ChangeMode(RobotMode::kDamping / kPrepare / kWalking)` | 占位日志 |
| `rt/imu/data` | `/imu/data`（及可选 `/imu/data_raw` 兼容镜像） | 已实现 ROS 2 转发 |
| `rt/odom` | `/odom` | 已实现 ROS 2 转发 |
| `rt/joint_states` | `/joint_states` | 已实现 ROS 2 转发 |
| `rt/tf` | `/tf`（实机接入时需补充 `trunk -> base_link` REP-105 规范化） | 已实现 ROS 2 转发 |

---

## 3. 后续实机实现参考

正式接入 Booster K1 / T1 实机时，请参考官方 RoboCup 示例仓库 **`BoosterRobotics/robocup_demo`**：

- **`vision/`**：Booster 相机内参/外参发布、图像话题命名及与头部关节 TF 同步方式。
- **`brain/`**：基于 `B1LocoClient` 的运动控制封装（`Move`、`RotateHead`、`VisualKick`、`GetUp`、`ChangeMode`）、状态机与防摔/起身切换时序。
- **`game_controller/`**：RoboCup 裁判盒协议接入（可作为通用层或决策层外部输入，不耦合到低层电机接口）。

实机接入步骤：
1. 在 Booster 主机/容器中安装 `booster_robotics_sdk` 与 `booster_interface`（仅放在本平台目录依赖中，**绝不可引入通用层**）。
2. 在 `booster_platform_adapter/` 中新增 `sdk_real.py`（或 C++ 节点）实现与 `sdk_stub.py` 相同的客户端协议，完成所有 `TODO(booster_robotics_sdk)` 调用。
3. 核对并补全 `platform_caps_k1.yaml` / `platform_caps_t1.yaml` 中标记为 `TODO` 的速度、头部角速度、相机视场与踢球参数。
4. 核对 `rt/tf` 与 `rt/odom` 的坐标系命名（如 `trunk` → `base_link` / `base_footprint`），保证满足 `docs/platform_interface.md` 第 1 节 REP-105 规范。

---

## 4. Dry-Run 启动方式

```bash
# 仅启动 Booster 适配器骨架（用于冒烟测试）
ros2 launch booster_platform_adapter booster_adapter.launch.py platform_model:=booster_k1

# 通过统一 profile 启动通用层 + Booster K1 空壳
ros2 launch launch/run.launch.py profile:=booster_k1_dry_run
```
