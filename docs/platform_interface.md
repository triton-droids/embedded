# Unified Platform Interface Specification

本文档定义**通用层（感知 / 决策 / 工具）**与**平台适配层（Triton / Booster K1 & T1 / 未来 Unitree G1）**之间的固定 ROS 2 接口契约，包括话题、消息类型、TF 坐标系、单位、超时语义、平台能力描述文件（`platform_caps.yaml`）以及现有代码的渐进迁移路线。

> **本次范围说明**：本阶段已完成新接口包 `humanoid_universal/control/platform_interfaces` 的消息定义与编译验证，**暂不修改现有节点去切换新消息**，确保默认启动与行为零回归。各节点的迁移步骤见第 6 节。

---

## 1. 坐标系与单位约定（REP-103 & REP-105）

所有跨平台接口严格遵守 ROS REP-103 与 REP-105：

- **单位**：长度 `m`、速度 `m/s`、角度 `rad`、角速度 `rad/s`、角加速度 `rad/s^2`、电压 `V`、时间 `builtin_interfaces/Time`（与节点 ROS 时钟同源）。
- **右手本体坐标系（`base_link` / `base_footprint`）**：
  - `+X` 向前（forward）
  - `+Y` 向左（left）
  - `+Z` 向上（up）
  - `yaw` 绕 `+Z` 逆时针（向左转）为正；`pitch` 绕 `+Y` 右手法则（向下低头为正、向上抬头为负）。
- **REP-105 TF 树**：
  ```text
  map                        (由 field_localizer 发布 map -> odom，可选)
   └── odom                  (由平台里程计或 vio_localizer 发布 odom -> base_footprint)
        └── base_footprint   (地面投影，z=0，无 roll/pitch)
             └── base_link   (躯干/骨盆基准，带高度与姿态)
                  ├── imu_link              (机身 IMU)
                  └── ... (neck_yaw / neck_pitch 关节链)
                       └── camera_link
                            ├── camera_color_optical_frame  (+Z 前, +X 右, +Y 下)
                            └── camera_depth_optical_frame  (+Z 前, +X 右, +Y 下)
  ```
- 平台适配器**必须**保证对外发布的 `/odom`、`/tf` 与相机 `CameraInfo.header.frame_id` 符合上述 REP-105 链条（例如 Booster 适配器在接入实机时需把 Booster 原生 `trunk` 映射/桥接到 `base_link` 与 `base_footprint`）。

---

## 2. 输入接口（Platform Adapter → Generic Layer）

| 逻辑通道 | 标准 ROS 2 话题 | 消息类型 | 建议 QoS | 说明 |
|---|---|---|---|---|
| 彩色图像 | `/camera/color/image_raw` *(Triton 现用 `/camera/camera/color/image_raw`)* | `sensor_msgs/Image` | `SensorDataQoS` | 图像采集时间戳必填，与 `CameraInfo` 同源 |
| 彩色内参 | `/camera/color/camera_info` *(Triton 现用 `/camera/camera/color/camera_info`)* | `sensor_msgs/CameraInfo` | `SensorDataQoS` | `header.frame_id` 须为 `*_optical_frame` |
| 深度图像 | `/camera/depth/image_rect_raw` *(或对齐深度)* | `sensor_msgs/Image` | `SensorDataQoS` | `16UC1` (mm) 或 `32FC1` (m) |
| 深度内参 | `/camera/depth/camera_info` | `sensor_msgs/CameraInfo` | `SensorDataQoS` | 非对齐原生深度投影必填 |
| 机身 IMU | `/imu/data` *(兼容镜像 `/imu/data_raw`)* | `sensor_msgs/Imu` | `SensorDataQoS` | REP-103 机体系姿态四元数、角速度、线加速度 |
| 关节状态 | `/joint_states` | `sensor_msgs/JointState` | `SensorDataQoS` / `KeepLast(10)` | 全身及头部关节位置/速度（供 TF 与状态检查） |
| 里程计 | `/odom` | `nav_msgs/Odometry` | `KeepLast(2..10)` | `header.frame_id = "odom"`, `child_frame_id = "base_footprint"` 或 `"base_link"` |
| 坐标变换 | `/tf`, `/tf_static` | `tf2_msgs/TFMessage` | 标准 TF QoS | 遵循第 1 节 REP-105 链条 |
| 平台状态 | `/platform/status` | `platform_interfaces/PlatformStatus` | `KeepLast(2)`, `RELIABLE` | 摔倒标志、电量、是否允许接收运动指令、当前模式与故障原因 |

> **Booster 传感器转发映射**：
> - `rt/imu/data` → `/imu/data`（及可选 `/imu/data_raw` 兼容镜像）
> - `rt/odom` → `/odom`
> - `rt/joint_states` → `/joint_states`
> - `rt/tf` → `/tf`（经帧名规范化后转发）

---

## 3. 输出接口（Generic Layer → Platform Adapter）

| 逻辑通道 | 标准 ROS 2 话题 | 消息类型 | 建议 QoS | 说明 |
|---|---|---|---|---|
| 统一高层指令 | `/platform/high_level_action` | `platform_interfaces/HighLevelAction` | `KeepLast(2)`, `RELIABLE`, `VOLATILE` | 聚合速度、视线目标、踢球请求、模式请求及 `valid_until` 过期时间 |
| 独立视线目标（可选过渡） | `/platform/gaze_target` | `platform_interfaces/GazeTarget` | `KeepLast(2)`, `RELIABLE`, `VOLATILE` | 允许高频视觉跟踪器（50 Hz）独立于低频 BT（20 Hz）更新视线 |

### 3.1 时间戳与 `valid_until` 过期契约

沿用 `control/motor_control_interfaces/msg/MotorCommand.msg` 与 `cpp_control_node` 的确定性过期机制：

1. 每条 `HighLevelAction` 和 `GazeTarget` 均携带 `header.stamp`（源观测/生成时刻）与 `valid_until`（绝对 ROS 截止时刻）。
2. **单调收紧**：链路中任何中间节点（如避障仲裁器、模式门控）只能**缩短** `valid_until`，绝不允许续期或延长。
3. **过期即 fail-closed**：平台适配器在收到或执行指令时，若 `valid_until` 非零且 `now > valid_until`，**必须丢弃该指令**并将底层速度命令安全归零（或停发以触发底层看门狗）。
4. **零值回退**：当 `valid_until` 全为 0 时，回退到适配器的保守接收超时（默认 `0.30 s`）。
5. **急停与失能例外**：`MODE_DAMPING` 与 `MODE_DISABLE` 即使超时也始终允许执行（与 `MotorCommand.MODE_DISABLE` 语义一致）。

---

## 4. 新增消息定义（`humanoid_universal/control/platform_interfaces`）

### 4.1 `GazeTarget.msg`

```text
std_msgs/Header header
builtin_interfaces/Time valid_until

uint8 MODE_NONE=0
uint8 MODE_ANGLES=1      # 相对躯干 (base_link) 的目标视线角
uint8 MODE_POINT_3D=2    # 目标 3D 注视点 (通常在 odom 坐标系)
uint8 mode

# mode == MODE_ANGLES (rad, REP-103: +yaw 向左, +pitch 向下)
float32 gaze_yaw_rad
float32 gaze_pitch_rad

# 可选角速度上限 (0.0 表示采用 platform_caps.yaml 默认值)
float32 max_yaw_speed_rad_s
float32 max_pitch_speed_rad_s

# mode == MODE_POINT_3D (m, 坐标系见 target_point.header.frame_id, 默认 "odom")
geometry_msgs/PointStamped target_point
```

### 4.2 `HighLevelAction.msg`

```text
std_msgs/Header header
builtin_interfaces/Time valid_until

# 1. 行走速度指令 (本体坐标系: +X 前, +Y 左, +Z 逆时针; m/s, rad/s)
bool velocity_valid
float32 vx
float32 vy
float32 wz

# 2. 视线目标
bool gaze_valid
platform_interfaces/GazeTarget gaze

# 3. 踢球请求
uint8 KICK_NONE=0
uint8 KICK_KICK=1
uint8 KICK_PASS=2
uint8 kick_type

uint8 FOOT_AUTO=0
uint8 FOOT_LEFT=1
uint8 FOOT_RIGHT=2
uint8 kick_foot

float32 kick_direction_rad     # 相对本体 +X 的期望踢球方向 (rad, +CCW)
float32 kick_ball_speed_m_s    # 期望出球速度 (m/s, 0.0 表示由平台默认力度决定)

# 4. 模式请求 (对应 mode_manager / 平台 SDK ChangeMode / GetUp)
uint8 MODE_NONE=0
uint8 MODE_DAMPING=1
uint8 MODE_PREPARE=2
uint8 MODE_STAND=3
uint8 MODE_WALK=4
uint8 MODE_GETUP=5
uint8 MODE_DISABLE=6
uint8 mode_request
```

### 4.3 `PlatformStatus.msg`

```text
std_msgs/Header header
string platform_name

uint8 STATE_UNKNOWN=0
uint8 STATE_DAMPING=1
uint8 STATE_PREPARE=2
uint8 STATE_STAND=3
uint8 STATE_WALK=4
uint8 STATE_KICK=5
uint8 STATE_FALLING=6
uint8 STATE_FALLEN=7
uint8 STATE_GETUP=8
uint8 STATE_FAULT=9
uint8 STATE_ESTOP=10
uint8 state

bool fallen
bool ready_for_commands
bool estop_active

float32 battery_percentage   # [0.0, 100.0], -1.0 表示未知/未接入
float32 battery_voltage_v    # 电池电压 (V), 0.0 表示未知/未接入
string fault_reason
```

---

## 5. 平台能力描述格式（`platform_caps.yaml`）

每个平台在 `platforms/<platform>/platform_caps*.yaml` 中提供一份能力清单，由 `scripts/validate_platform_caps.py` 校验。未知项可填 `null` 并加 `# TODO` 注释。

```yaml
schema_version: 1
platform_id: triton          # triton | booster_k1 | booster_t1 | unitree_g1
display_name: "Triton Humanoid"
size_class: mid              # mid | large (RoboCup KidSize/mid vs AdultSize/large)
has_arms: false              # 是否有可用机械臂
dof:
  total: 12                  # 总自由度 (null 表示待确认)
  legs: 10
  arms: 0
  head: 2
locomotion:
  max_vx_m_s: 0.22           # 最大前进速度 (m/s)
  max_vy_m_s: 0.0            # 最大侧移速度 (m/s, 0.0 表示不支持侧移)
  max_wz_rad_s: 0.50         # 最大转向角速度 (rad/s)
head:
  dof: 2                     # 0, 1 或 2
  yaw_min_rad: -1.65         # rad (REP-103 +Z 左)
  yaw_max_rad: 1.65
  pitch_min_rad: -1.00       # rad (注意各平台方向说明)
  pitch_max_rad: 0.75
  max_yaw_speed_rad_s: 1.2   # 可为 null (TODO)
  max_pitch_speed_rad_s: 0.6 # 可为 null (TODO)
camera:
  model: "Intel RealSense D435"
  color_width: 1280
  color_height: 720
  color_fps: 30
  depth_width: 640
  depth_height: 480
  depth_fps: 30
  hfov_deg: 69.0             # RGB 水平视场角 (deg), 可为 null (TODO)
  vfov_deg: 42.0             # RGB 垂直视场角 (deg), 可为 null (TODO)
kick:
  supported: true
  max_distance_m: 2.0        # 最远踢球距离 (m), 可为 null (TODO)
  max_ball_speed_m_s: null   # 最大出球速度 (m/s), 可为 null (TODO)
```

---

## 6. 现有话题向新接口的迁移路线

默认 `platform:=triton` 启动**保持原有节点与话题行为不变**；P0 与 P1 的统一接口节点已实现，并在非 Triton 平台（如 `booster_k1`/`booster_t1`）上自动启用（Triton 上可通过参数显式 opt-in）。迁移状态与剩余优先级如下：

| 优先级 | 状态 | 现有节点 / 话题 | 目标统一接口 | 迁移要点 |
|---|---|---|---|---|
| **P0** | **已实现**（Booster 默认启用 / Triton opt-in） | `humanoid_vision/track_node` → `/head/servo_target_rad`, `/head/tilt_target_rad` | `humanoid_vision/gaze_tracker_node` → `/platform/gaze_target` (`GazeTarget`) + `humanoid_bringup/triton_head_adapter` | 已将视觉误差 + 2 轴 VOR 解耦为 REP-103 `GazeTarget`（无 STS3215 限位/符号耦合）；Triton 端提供 `triton_head_adapter` 承接 STS3215 限位与看门狗语义，默认仍保留 `track_node` 零回归 |
| **P1** | **已实现**（Booster 默认启用 / Triton opt-in） | `humanoid_task_bt` + `avoidance_node` (`/ball_chase/cmd_vel`, `/walk/kick`, `/mode_manager/request`, `/task_bt/head_yaw_rad`) | `humanoid_bringup/action_mux_node` → `/platform/high_level_action` (`HighLevelAction`) | 聚合速度、视线目标、一次性踢球/模式请求与 `/safety/estop`（fail-closed 归零+阻尼；`booster_estop_mode:=kPrepare` 时保持站姿，仅在摔倒或操作员请求时阻尼），严格单调收紧 `valid_until`；由 `ball_chase.launch.py` 的 `enable_platform_mux:=auto` 自动接线 |
| **P2** | **部分实现**（Booster：`controller: platform`；Triton 仍直连 `/control_core/*`，起身未接入） | `humanoid_mode_manager/ros/node.py` 直接调用 `/control_core/*` | `mode_manager` 仅消费 `/platform/status` 并通过 `HighLevelAction.mode_request` 请求模式切换 | 将 `ENABLING/HOMING/GANTRY` 等 Triton 电机生命周期下沉到 Triton 平台适配器，通用层只关心 `STAND/WALK/KICK/FALLING/FALLEN/GETUP/ESTOP` |
| **P3** | 待办 | `humanoid_safety` 混合通用检查与 RobStride CAN 检查 | 拆分通用 `safety_node`（IMU/跌倒/急停）与平台健康插件（Triton CAN/温度/力矩 → `PlatformStatus`） | 保持 `/safety/estop` 锁存与单写者安全语义不变 |
| **P4** | 待办 | 相机与 IMU 话题命名（`/camera/camera/...`, `/imu/data_raw`） | 统一通过 Launch 参数或平台适配器重映射到 `/camera/color/*`、`/imu/data` | 消除 `vision_node`、`track_node`、`avoidance_node` 中默认 D435 双层 `/camera/camera/` 命名空间假设 |
