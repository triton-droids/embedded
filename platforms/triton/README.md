# Triton Platform Layer

本目录汇总 **Triton 自研人形机器人**（RobStride CAN 腿/臂电机 + STS3215/Pico 2-DoF 头部 + BNO085/MPU9250/LSM6DSO IMU + RealSense D435）的平台能力清单、平台覆盖配置以及原地保留包的归属登记。

> **设计原则**：现有 Triton 底层驱动、控制与固件包均**原地不动**，不进行大规模目录搬移，以避免破坏既有 `colcon` 构建依赖图与 `git` 历史记录。

---

## 1. 平台能力与覆盖配置

| 文件 | 用途 |
|---|---|
| `platform_caps.yaml` | Triton 平台能力清单（速度、头部范围、D435 参数、踢球范围、组别），由 `scripts/validate_platform_caps.py` 校验 |
| `config/soccer_bt_triton.yaml` | 从 `humanoid_universal/control/humanoid_task_bt/config/soccer_bt.yaml` 拆出的 Triton 运动速度与踢球/带球距离覆盖参数 |
| `config/camera_d435_triton.yaml` | 汇总原分散在 `isaac_yolo.launch.py`、`head_tracking.launch.py`、`vio_d435.launch.py`、`run_real_perception.sh`、`run_head_vio_ball.sh` 中的 RealSense D435 相机参数 |
| `config/cuvslam_d435_triton.yaml` | Triton 倒装 D435 + Pico LSM6DSO (208 Hz `head_imu_link`) 的 cuVSLAM VIO 参数参考（镜像 `humanoid_universal/perception/humanoid_localization/config/cuvslam_d435.yaml`） |
| `config/motors_triton.yaml` | Triton RobStride CAN 电机总线、安全看门狗与脚踝四连杆参数覆盖说明（指向权威文件 `motor_control_hybrid/config/motors.yaml` 与 `humanoid_full_body_description/config/motors_full_body.yaml`） |
| `config/safety_triton.yaml` | 从 `humanoid_universal/safety/humanoid_safety/config/safety.yaml` 拆出的 Triton 专用硬件安全检查参数（电机温度/力矩/反馈、CAN 链路、关节限位） |

---

## 2. 原地保留的 Triton 专用包与目录登记

| 现有路径 | 职责 | 备注 |
|---|---|---|
| `control/motor_control_hybrid` | `cpp_control_node`（`/motor_commands` 唯一写者）、`robstride_can_node`、`encos_can_node`、`python_can_node`、`tracking_policy_node`、`fake_motor_node` | 包含 `config/motors.yaml` 与 ONNX 跟踪策略模型 |
| `control/motor_control_interfaces` | `MotorCommand`、`MotorFeedback`、`AbstractCommand` 及 `control_core` 服务 | Triton 底层电机控制与生命周期接口 |
| `libraries/control_core` | C++ `control_core` 电机生命周期状态机（`ENABLE`/`DISABLE`/`HOME`/`ZERO`/阻尼/源仲裁） | 被 `cpp_control_node` 链接 |
| `description/humanoid_leg_description` | 下肢 + 头部 URDF (`robot:=legs`) 与 meshes | 含 `human_offset_corrected_with_head.urdf` |
| `description/humanoid_full_body_description` | 全身含手臂 URDF (`robot:=full_body_arms`) 与 `motors_full_body.yaml` | `robot:=full_body_arms` 为 Triton 平台内部选项 |
| `humanoid_universal/perception/humanoid_localization[_cpp]` (`leg_odometry`, `pico_head_bridge`) | 基于 Triton 腿部 URDF 运动学的腿部里程计与 Pico STS3215/LSM6DSO 头部桥接 | 同包内 `field_localizer` 与 `vio_localizer` 属通用层 |
| `humanoid_universal/perception/humanoid_vision` (`head_state_node`; `track_node` 过渡期) | 开环头部关节状态发布；`track_node` 当前直接输出 STS3215 舵机角（P0 迁移目标） | 保持 `/head/servo_target_rad` 单写者约定不变 |
| `humanoid_universal/bringup/humanoid_bringup/humanoid_bringup/pico_head_bridge.py` & `launch/head_vio_track.launch.py` | RP2040 Pico + STS3215 + LSM6DSO 头部桥接与台架启动（对应 `config/launch_profiles.json` 中的 `head_vio_track`） | 仅 Triton 头部硬件使用 |
| `humanoid_universal/safety/humanoid_safety` (`checks/{motors,comms,joints}.py`, `motor_web_node.py`, `self_collision/`) | RobStride 温度/力矩/CAN 检查、电机 Web UI、Pinocchio URDF 自碰撞监控 | 同包内 `SafetySupervisor` 锁存与 IMU/跌倒检查属通用层 |
| `hardware/` (`COLCON_IGNORE`) | ESP32-S3 BNO085 (`policy_imu_microros`)、ESP32 头部 (`humanoid_vision_microros`)、RP2040 (`pico_head_firmware/pico_head_main.py`)、`attitude_sensing_pkg`、`humanoid_arm_description`、`robstride_gain_tuner` | MCU 固件与台架调试脚本 |
| `scripts/sts3215_uart.py`, `scripts/sts3215_bench/`, `scripts/verify_head_vio.sh`, `scripts/robstride_watchdog_commission.py` | STS3215 串口、头部 VIO 台架验证与 RobStride 看门狗标定脚本 | 仅 Triton 硬件使用 |

---

## 3. 启动方式（默认不变）

`platform` 参数默认值为 `triton`，既有 `robot:=legs|full_body_arms` 作为 Triton 内部选项保留：

```bash
# 等价于整理前默认启动
ros2 launch humanoid_bringup robot.launch.py
ros2 launch humanoid_bringup robot.launch.py platform:=triton robot:=full_body_arms
ros2 launch humanoid_ball_chase ball_chase.launch.py platform:=triton
ros2 launch launch/run.launch.py profile:=soccer_dry_run
```
