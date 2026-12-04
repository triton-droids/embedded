# 行为树系统 Jetson 测试报告（2026-12-02）

被测对象：`sim-experimental-cyclonedds` 分支 `08a62e57` 上的 `humanoid_task_bt`（BehaviorTree.CPP v4 足球行为树），以及它所在的整套系统。
测试机：Jetson Orin Nano Super 开发套件（`rcli@192.168.1.44`），JetPack 7（L4T R39.2.1），ROS 2 Jazzy，CycloneDDS，功耗模式 MAXN_SUPER，6 核 / 7.3 GB。

报告分五轮：第一轮是原始代码的测试（"结论"到"发现的问题"）；第二轮修了行为树并复测，同时排查实时栈的故障（见[第二轮：修复与复测](#第二轮修复与复测)）；第三轮在装好 `xacro` 和 `python3-can` 后用正式构建复测，并修了策略指令的有效期（见[第三轮：正式构建、指令有效期修复与复测](#第三轮正式构建指令有效期修复与复测)）；第四轮给 real-port 的 CAN 后端加了空闲反馈探测（见[第四轮](#第四轮can-后端空闲反馈探测)）；第五轮加了策略锁相，并查清了启动锁死的根因（见[第五轮](#第五轮锁相实时调度与启动锁死的根因)）。第六轮让 CAN 后端在电机关闭时也轮询反馈；第七到九轮做 CPU 剖析并修了热点（EventsExecutor、CUDA graph、`OPENBLAS_NUM_THREADS=1`）；第十轮测绑核和实时调度的组合（见[第十轮](#第十轮绑核与实时调度)）。最后是[总结：模块、运行方式、占用、和真机的差距](#总结模块运行方式占用和真机的差距)。改动都在本地分支上（本仓库 `bt-jetson-verify`，real-port `robstride-idle-poll`），没有推送。

## 结论

| 项目 | 结果 |
|---|---|
| 单元测试 | **通过**：`colcon test` 61 项（行为树 C++ gtest 13、网页工作台 pytest 18、mode_manager 28 等），0 失败 |
| 测试 1：MuJoCo 全系统，仿真时间 ×3 | **系统运行正常**：每组墙钟 10 分钟，约 180 s 仿真时间；无节点异常退出、无摔倒、安全状态全程 OK、实时率稳定在 0.30 |
| 测试 2：真机栈 + vcan + 模拟相机，实时 ×3 | 7 + 7 + 15 分钟三组运行正常。但第二轮专门做的启动试验显示，**按原配置，约 40% 的启动会在 1 分钟内锁死**（CAN 指令超时 → 电机全部关闭 → 策略节点 fault）。第三轮把策略指令有效期改为"发出时刻 + 0.15 s"后，**10 次启动 0 次锁死**（详见问题 3 和第三轮） |
| 行为树本身的负载 | 很小：`task_bt_node` 占单核 3–5%、内存 23 MB；每次 tick 中位 0.2 ms，p99 ≤ 3.1 ms，最大 10.6 ms，20 Hz 下预算是 50 ms |
| 整板负载 | 仿真：CPU 平均 51–55%。实时：CPU 平均 67–73%，**最忙的核 p95 达 100%**，GPU 平均 30%，内存比空闲时多约 1.2 GB |
| 功能 | 第一轮 **6 组测试里行为树一次踢球请求都没发出**，搜索最后会一直原地等待。第二轮修复后，Jetson 上 clean 场景 180 s 仿真时间里踢了 3 次，本机 200 s 里踢了 4 次，都没有摔倒。有球门时仍然不踢（需要定位，见问题 1）；真机栈上行为树的速度指令没有执行者（问题 4） |

"运行正常"指这些全部成立：所有节点从启动到结束都在；话题频率稳定；安全状态没有出现非 OK；没有急停；mode_manager 正常走完 boot → disabled → gantry → stand → walk。

## 怎么模拟各个输入

| 真机上的来源 | 测试 1（MuJoCo） | 测试 2（无 MuJoCo，实时） |
|---|---|---|
| 电机（RobStride，CAN） | MuJoCo 自带的电机后端 | `real-port-from-sim` 的 C++ CAN 后端 `robstride_can_node`，跑在 `vcandiff`（内核 vcan）上；10 个电机由同一分支的 `fake_robstride_motors` 在 vcan 上模拟应答（[fake_motors_runner.py](tools/fake_motors_runner.py)）。电机注册表是临时副本（`hardware_verified: true`，接口改为 vcan），仓库里的原文件没改 |
| D435 相机（RGB + 对齐深度 + CameraInfo） | MuJoCo 渲染，424×240，仿真时间 6 Hz | [camera_replay.py](tools/camera_replay.py)：回放从测试 1 录下的 555 帧（球从远到近、一直被带着走），30 Hz、三个 header 时间戳一致；每帧重复 5 次以保持球的真实速度；每 60 s 断流 6 s，模拟 USB 卡顿 |
| 身体 / 头部 IMU | MuJoCo | [fake_imu.py](tools/fake_imu.py)：200 Hz、静止、重力 + 噪声 + 陀螺零偏 |
| 操作员：使能电机、放下吊架 | `sim_autostart` | [test_operator.py](tools/test_operator.py)：调用 `/control_core/submit_abstract_command` ENABLE（就是网页控制台调用的那个服务），3 s 后发布吊架已放下（`/sim/status base_held=false`） |
| 行为树的全部上游（只测行为树本身时） | — | [bt_input_sim.py](../../control/humanoid_task_bt/scripts/bt_input_sim.py)：二维运动学闭环，发布急停、模式、行走状态、球、球门和 TF；按时间表注入急停、damp 模式、定位丢失、mode_manager 失联、视觉断流、球被挪走；接收行为树的速度、头部和踢球输出。本机验证过：急停和 damp 模式下行为树约 0.05 s 进入 safety |

测试 2 用的是 `ball_chase.launch.py role:=robot`：控制、策略、模式管理、安全、视觉、世界模型、行为树都是正式节点，只是没有 MuJoCo。控制器用 `controller:=policy`（tracking policy），因为行走控制器要用仿真真值，没有仿真就跑不起来（见问题 4）。

## 测试 1：MuJoCo 全系统（仿真时间）

命令：`run_sim.sh <组名> 600 kick:=true [shoot:=true] scene:=<场景>`。启动参数为 `controller:=model_walk use_bt:=true bt_web:=true mode_manager:=true sim_time:=true auto_start:=true`，实时率 0.3。

| 组 | 场景 | 仿真时间 | 实时率 中位 / 最低 | 物理步超时 | 倾角最大 | 行为树状态占比 | 踢球请求 |
|---|---|---|---|---|---|---|---|
| sim1_shoot | shoot（有球门） | 179.8 s | 0.30 / 0.26 | 6 | 0.10 rad | dribble 95%、chase 4% | 0 |
| sim2_clean | clean | 179.6 s | 0.30 / 0.25 | 9 | 0.18 rad | search 47%、kick 39%、chase 10% | 0 |
| sim3_hard | hard（杂物 + 画面退化） | 179.8 s | 0.30 / 0.26 | 9 | 0.19 rad | search 51%、kick 21%、chase 19% | 0 |

三组共同的结果：
- 没有节点在运行中退出；安全状态全程 OK，没有急停；没有摔倒（质心高度最低 0.33 m）。
- 仿真时间下的话题频率：`/task_bt/state` 和 `/ball_chase/status` 都是 20.0 Hz。
- 中段 20 s 窗口里按墙钟测得的频率：`/motor_commands` 200 Hz、`/joint_states` 60 Hz，最大间隔 ≤ 36 ms。

## 测试 2：真机栈 + vcan + 模拟相机（实时）

命令：`run_real.sh <组名> <秒数> <相机录制> kick:=true [shoot:=true]`。

| 组 | 时长 | 结果 | 行为树状态占比 | 话题（中段窗口） |
|---|---|---|---|---|
| real1_kick | 7 min | 正常 | kick 50%、dribble 30%、chase 12%、search 7% | motor_commands 199.7 Hz / joint_states 50.0 Hz / IMU 199.7 Hz / 相机 30.0 Hz，最大间隔 ≤ 46 ms |
| real2_shoot | 7 min | 正常 | dribble 80%、chase 12%、search 7% | 同上 |
| real3_endurance | 15 min | 正常；各进程内存前后 2 分钟对比变化 < 1 MB，没有泄漏迹象 | kick 51%、dribble 31%、chase 11%、search 7% | 同上 |
| real3 第一次（`real3_endurance_try1_fault`） | 15 min | **启动约 8 s 时出故障，之后一直处于 fault** | safety 99% | `/motor_commands` 降到 18 Hz |

三组正常运行的共同结果：
- 10 个模拟电机全部使能，位置跟随策略输出变化。
- 行为树稳定在 20.0 Hz，最大间隔 ≤ 0.18 s。
- 每次相机断流都能看到 `stale_image_stamp` → 搜索 → 恢复追球。

## 负载

整板数据来自 tegrastats，按 1 s 采样；单个进程数据来自 pidstat，按 2 s 采样。"单核%"中 100% 表示一个核满载，板子一共 6 核。

| 组 | CPU 平均 / p95 | 最忙核 p95 | 内存最大（空闲时） | GPU 平均 / p95 | 最高温度 | 功耗 |
|---|---|---|---|---|---|---|
| sim1_shoot | 54.5% / 59.3% | 64% | 4616 MB（3508） | 4.6% / 34% | 52.0 °C | 6.9 W |
| sim2_clean | 50.6% / 55.2% | 60% | 4585 MB（3465） | 4.1% / 32% | 51.9 °C | 6.8 W |
| sim3_hard | 51.5% / 56.5% | 61% | 4587 MB（3477） | 5.1% / 42% | 52.4 °C | 6.8 W |
| real1_kick | 67.1% / 77.3% | **100%** | 4493 MB（3326） | 30.6% / 71% | 54.5 °C | 8.3 W |
| real2_shoot | 73.0% / 82.5% | **100%** | 4502 MB（3321） | 29.3% / 85% | 54.7 °C | 8.4 W |
| real3_endurance | 68.0% / 74.2% | **100%** | 4514 MB（3328） | 31.4% / 71% | 54.6 °C | 8.3 W |

主要进程（单核%，均值；括号里是常驻内存）：

| 进程 | 测试 1（仿真） | 测试 2（实时） |
|---|---|---|
| ball_chase_vision（YOLO TensorRT + 世界模型） | 26–50%（930–975 MB） | **142–171%**（840–900 MB） |
| mujoco_sim | 81–85%（760 MB） | — |
| walking_controller | 50–53%（230 MB） | — |
| tracking_policy_node | — | 46%（105 MB） |
| mode_manager（Python，50 Hz） | 28–29% | **48–50%** |
| safety_node | 18% | 30% |
| robstride_can_node（C++） | — | 17–19%（19 MB） |
| motor_web_node | 10% | 10–11% |
| bt_web_monitor | 11% | 5.5–5.9%（65 MB） |
| cpp_control_node | 7% | 7%（19 MB） |
| **task_bt_node** | **3.4%（23 MB）** | **4.9–5.1%（23 MB）** |

测试工具本身也有负载。在测试 2 里，模拟 IMU、模拟电机、相机回放、操作员和监控合计约占单核 60%，相当于整板约 10%，所以上表测试 2 的整板 CPU 比真机会高一些。不过真机的 RealSense 驱动和 IMU 的 micro-ROS agent 也要占 CPU。监控节点只在中段 20 s 里订阅高频话题，平时约占单核 12–15%。

## 发现的问题（按严重程度排序）

### 1. 行为树在 6 组测试中一次也没发出踢球请求（没有球门时第二轮已修复；有球门的情况待你决定）
`/walk/kick` 的消息数和行走控制器的踢球计数都是 0。原因分两种：

- **有球门时（sim1、real2），nav 状态是 `unknown`**：mode_manager 在没有收到任何定位状态时 nav 就是 `unknown`。而 `CanAttemptKick` 只要有球门就要求 `nav_mode == "navigate"`，所以踢球分支一直进不去，行为树 80–95% 的时间都在 dribble。当时的条件其实都满足：球距机器人 0.40–0.57 m，距球门 1.0–1.65 m（射门距离上限 2 m），球速约 0，定位标准差 0.03–0.06 m。这条路径失败时 `reject_reason` 是空的，从网页工作台看不出原因。
  - 修复方向需要你定，二选一：带球门测试时打开定位（`enable_field_loc` / `enable_vio`）；或者让行为树把 `unknown` 当作"无定位"单独处理。
- **没有球门时（sim2、sim3、real1、real3）**：踢球分支有 21–51% 的时间处于激活状态，但一直在 `TurnToLineUpFoot`、`SlowLineUpApproach`、`HoldZeroForSettle` 和 dribble 之间来回切换，从来没到达 `SendKickRequest`。
  - 在测试 2 中这是必然结果：发出踢球前要求机器人站稳 0.3 s（`StandingSettled`），而 `standing` 只来自 `/walk/status`，用 tracking policy 当控制器时没有节点发布这个话题，所以 standing 永远是 false。
  - 在 sim3 中，`standing=true` 的采样占 44%，却仍然没有踢球，说明还有别的条件没满足（对位窗口或 settle 的时序）。要定位得给这几个条件节点加上 `reject_reason`。

### 2. 搜索结束后会一直原地不动（第二轮已修复）
搜索流程是 `SweepHeadLastKnown`（头部扫 2.5 s）→ `TurnInPlaceSearch`（原地转 5 s）→ `SearchIdleHold`。最后这个节点永远返回 RUNNING，球不重新进入视野就再也不会转身。

- sim2 和 sim3 中，机器人在离球约 0.18 m 处把球跟丢了（球进了脚下的视野盲区）。之后约 300 s 墙钟时间（≈ 90 s 仿真时间）一直站着，search 状态占了总时间的 47–51%。

### 3. 实时栈的指令超时锁死（第一轮看到 1 次，第二轮复现为约 40%，第三轮修复后 0/10）
时间线：
1. 使能后约 8 s，`robstride_can_node` 在 0.5 s 内没有收到任何 `/motor_commands`，按设计报 `Command timeout ... explicit enable required` 并关掉 10 个电机。0.5 s 也是 real-port 的默认值。
2. 0.16 s 后 `tracking_policy_node` 报 `JointState timeout` 并锁死，需要重启节点才能恢复。
3. mode_manager 进入 walk → damping → fault，行为树后面 99% 的时间都在 safety。

- 第一轮推测是视觉预热抢 CPU 导致停顿超过 0.5 s。第二轮查明这个推测不对：真正起作用的不是 0.5 s，而是策略节点给每条指令设的 0.1 s 有效期。

### 4. 真机栈上，行为树的速度指令没有执行者
- 行走控制器订阅 `/sim/ground_truth/odom` 和 `/sim/ground_truth/feet`，没有仿真器就没有输入，所以测试 2 只能用 tracking policy。而 tracking policy 不接收 `cmd_vel`。结果是 mode_manager 显示 walk，但机器人实际不会走，行为树的 `/ball_chase/cmd_vel` 也没人消费。
- 在 `role:=robot` 下，几处仍然只适配仿真：
  - 网页控制台读的是 `/sim/monitor/joint_states`，所以没法从网页使能电机（会提示 "Fresh feedback ... required"）；
  - `sim.launch.py` 把 mode_manager 写死成 `gantry:=sim`；
  - `ExecuteMotorOperation.srv` 在两个分支里的定义不同，跨分支无法执行归零。

### 5. 实时运行时 CPU 余量很小
- **现象**：最忙的核 p95 是 100%。
- **原因**：视觉占 1.4–1.7 个核；它只处理最新一帧，30 Hz 输入意味着大量帧解码后被丢掉。Python 写的 mode_manager（50 Hz）占半个核，比策略节点还多。
- **可以考虑的措施**：降低视觉的输入帧率或改成在 GPU 上预处理；降低 mode_manager 的频率或改用 C++。

### 6. 小问题
- **关闭时报错**：Ctrl-C 后 `safety_node`、`motor_web_node` 等以退出码 1 结束，`ball_chase_vision` 报 `publisher's context is invalid`。只影响日志，不影响运行。
- **TensorRT 警告**：每次启动都提示 "Using an engine plan file across different models of devices"。引擎记录的是本机 TensorRT 10.16，这条警告可能是 JetPack 7 上的误报，但最好在本机重新生成一次引擎确认。
- **Jetson 环境缺依赖**：
  - BehaviorTree.CPP 已经由你用 apt 装好；
  - 前两轮没装 `xacro`，用本机生成的 URDF 绕过了；
  - `python-can` 只在 `Humanoid_ros2_hw` 的虚拟环境里有，模拟电机借用了那里的 Python；
  - 第三轮前你装好了 `ros-jazzy-xacro` 和 `python3-can`，第三轮全部用正式构建和系统 `python3-can`。

## 第二轮：修复与复测

### 行为树的修改（`control/humanoid_task_bt`，未提交）

| 修改 | 原因 |
|---|---|
| `kick_target_x` 默认值从 0.19 改为 0.23 | 按 MuJoCo 模型实测，脚尖在 base_footprint 前方 0.108 m，球半径 0.10 m，所以球正对脚时球心最近只能到 0.208 m。0.19 ± 0.04 的窗口里能到达的只有约 2 cm，机器人一靠近就把球顶走。0.23 是能射门成功的旧 `shoot.py` 用的值。0.19 大概是 11-22 换模型（脚转 180°）之前定的 |
| 对位用的球位置做低通滤波（`kick_filter_s`，默认 0.6 s） | 原地踏步时机身左右晃约 ±5 cm，球在机器人坐标系里的 y 坐标跟着晃，比 ±3.5 cm 的窗口还大，机器人进不了稳定的 settle 状态，也就一直等不到"站定" |
| 进入踢球区后放宽球速和定位误差阈值（`kick_keep_ball_speed` 0.30 m/s、`kick_keep_pos_std` 0.25 m） | 和旧 `kick.py` 的 keep 阈值一致。球靠近脚时检测噪声变大，或被碰一下，原来立刻退出踢球分支、交给 dribble，而 dribble 会把球推开 |
| 越过球（球心在踢球点后方 9 cm 以上）时退出踢球分支 | 步态不能后退；`kick.py` 也是这样处理的 |
| `SearchIdleHold` 等 `search_idle_s`（默认 2 s）后结束，搜索流程从头再来 | 原来永远返回 RUNNING，机器人转一次之后就一直站着 |
| 新增 `kick_block`，表示本 tick 踢球被哪个检查拦下 | 写进 `/task_bt/state` 和树快照。原来拒绝时没有原因，第一轮就是靠它定位到上面这些问题的 |
| 新参数 `kick_target_x`、`kick_window_x/y`、`kick_filter_s`、`kick_keep_*`、`search_idle_s` | 可以在 launch 里调 |

单元测试：新增 3 个 gtest（搜索循环、`kick_block` 的各个原因、踏步晃动下仍能 settle），`humanoid_task_bt` 共 36 项，本机和 Jetson 都通过。`KickFootBearingHysteresisPreventsChattering` 这个测试测的是瞬时位置的方位滞回，我在里面关掉了滤波（`kick_filter_s = 0`）。

### 修复后的仿真结果（clean 场景）

| 运行 | 仿真时间 | 踢球请求 / 行走控制器执行 | 摔倒 | 行为树状态占比 |
|---|---|---|---|---|
| 修复前 sim2_clean（Jetson） | 180 s | 0 / 0 | 否 | search 47%、kick 39% |
| 修复后 `fix_clean`（Jetson） | 180 s | **3 / 3** | 否（倾角最大 0.19 rad） | chase 69%、kick 22%（踢出去再追） |
| 修复后（本机，实时率 0.5） | 200 s | **4 / 4** | 否 | kick 48%、chase 38% |

- hard 场景（本机）还是没踢到：这个场景的视觉误检太多（估计位置跳到 (-3, -9.6) m，球速 4–7 m/s），球一到脚边就丢。这是感知的问题，行为树改不了。
- 有球门时还是不踢，现在 `kick_block` 会明确显示 `goal_needs_nav_navigate_got_unknown`。要不要在没有定位时也允许朝球门踢，需要你来定。

### 实时栈锁死的原因和对照实验

每组是 75 s 的完整启动（真机栈 + vcan + 模拟相机），`HUMANOID_CPP_DIAG=1` 记录 `cpp_control_node` 每秒的指令时延。

| 配置 | 锁死次数 |
|---|---|
| 原配置 | **5 / 12** |
| 不开相机（视觉空闲） | 2 / 10 |
| 控制链绑到 4、5 号核，其余进程绑 0–3 | 4 / 10 |
| CAN 后端 `publish_rate_hz` 100 | 8 / 10 |
| CAN 后端 `publish_rate_hz` 200 | 10 / 10 |
| **实时调度**（模拟电机 / 策略 / cpp_control 用 SCHED_FIFO 35/30/25，CAN 后端 `can_rt_enabled:=true`） | **1 / 10** |

故障发生的时间点不固定，在使能后 1.5–46 s 之间，所以不只是启动阶段的问题。机制如下：

1. 策略节点给每条指令设的有效期是 `输入时间戳 + input_timeout_s (0.1 s)`。输入时间戳取 IMU 和 `joint_states` 中较旧的那个；而 `joint_states` 的时间戳是 10 个电机里最旧的那次反馈。
2. `cpp_control_node` 原样转发这个有效期，CAN 后端把它作为每个电机的截止时间。过了截止时间就关电机，而且必须重新使能才能恢复。
3. 正常运行时，指令到达 `cpp_control_node` 时已经过去约 22–30 ms，转发出去时约 50–85 ms，开了实时调度也有约 79 ms。剩下的余量只有 15–50 ms。
4. 所以 50 Hz 的 Python 策略只要晚一两个周期（tick 间隔最大 43–80 ms），或者某个电机的回复晚了，CAN 后端就会关电机，或者策略节点自己判定 JointState 超时，整个系统锁死。
5. 提高 CAN 后端频率反而更糟：策略进程要处理更多的 `joint_states` 回调，GIL 争抢更厉害。

需要说明的是，模拟电机是 Python 写的，负载高时回复会变慢，真实的 RobStride 固件是微秒级回复。所以测试里的故障率可能偏高，但余量只有几十毫秒这一点和模拟电机无关。

可选的修复方向，都涉及安全语义，需要你定：
- 真机部署时打开实时调度。实验证明效果最明显，而且 real-port 的 launch 本来就有 `can_rt_enabled` 和 `control_rt_enabled` 选项，只是默认关闭；策略节点目前没有这个选项。
- 指令有效期从指令发出时开始算，而不是从传感器时间开始算；或者把 `input_timeout_s` 放宽到 0.15–0.2 s。CAN 后端自身的 `command_timeout_s` 是 0.5 s。
- 把策略推理挪到 C++，或者和传感器回调分到不同的进程，以减少 GIL 争抢。

## 第三轮：正式构建、指令有效期修复与复测

### 环境
- Jetson 装好了 `ros-jazzy-xacro` 和 `python3-can`。仿真工作区清空后重新构建，URDF 由 `xacro` 生成（只保留了 `-DINSTALL_DETAILED_MODEL=OFF`，这是项目为小设备提供的选项）；模拟电机改用系统 `python3-can`。
- 批量脚本：[run_round3.sh](run_round3.sh)。

### 改动（本地分支，未推送）
| 文件 | 改动 |
|---|---|
| `control/motor_control_hybrid/.../tracking_policy_node.py` | 新参数 `output_lifetime_s`（默认 **0.15 s**）：指令有效期 = 通过新鲜度检查、即将发出的时刻 + `output_lifetime_s`，和 `walking_controller` 的 `output_lifetime_s` 一致。header 时间戳仍是传感器时间，所以 cpp_control 和 CAN 后端的数据年龄检查（0.5 s）不变。<br>新参数 `rt_priority`（默认 0 = 关）：大于 0 时执行器线程和推理线程用 SCHED_FIFO |
| `simulation/humanoid_sim/launch/sim.launch.py` | 新启动参数 `policy_output_lifetime_s`（0.15）、`realtime`（false）、`policy_rt_priority`（15）、`control_rt_priority`（10）。`realtime:=true` 同时打开策略节点的 SCHED_FIFO 和 cpp_control 已有的 `control_rt_enabled`（SCHED_RR） |
| `control/motor_control_hybrid/test/test_inference_deadlines.py` | 有效期断言改为从发出时刻算；新增"输入接近超时但仍新鲜时，指令仍有完整有效期"的用例。34 项通过 |
| `evaluation/bt_jetson/run_real.sh` | `RT=1` 改为用启动参数 `realtime:=true` + CAN 后端 `can_rt_enabled:=true`（模拟电机仍设 SCHED_FIFO 35，代表不占主机 CPU 的电机固件）；原来从外部 chrt 的做法保留为 `RT_CHRT=1` |

### 启动试验（每次 75 s，和第二轮相同的方法）
| 配置 | 锁死 | 其中启动阶段 | 其中运行阶段 |
|---|---|---|---|
| 第二轮原配置（传感器时间 + 0.1 s） | 5 / 12 | 3 | 2 |
| 发出时刻 + 0.1 s | 3 / 10 | 3 | 0 |
| 发出时刻 + 0.1 s，`realtime:=true` | 3 / 10 | 1 | 2 |
| **发出时刻 + 0.15 s（现在的默认值）** | **0 / 10** | 0 | 0 |

"启动阶段"指使能后 1.4–8 s 内、策略只发出几条到几百条指令就锁死；"运行阶段"指正常运行 20 s 以上之后锁死。

**为什么 0.1 s 不够**：剩下的运行阶段锁死（r3_rt_04、r3_rt_10）里，策略的 tick 间隔都是 20 ms 的整数倍（40/60/80/100 ms）。这不是 CPU 卡顿，而是策略节点在 `waiting_for_aligned_inputs`（IMU 和 `joint_states` 时间差超过 `max_input_skew_s` 20 ms）时整拍跳过。连续跳过 4–5 拍就是 100 ms，正好用完 0.1 s 的有效期。0.15 s 组里 r3_lt15_08 出现了 100.5 ms 的间隔，系统照常运行。

**启动阶段锁死的机制**（0.15 s 下这 10 次没有出现，但根因还在，见下面待决定事项）：RobStride 固件只在收到指令帧时才回复状态，而 `robstride_can_node` 在电机已使能、但还没有运动指令时不发任何帧（它声明了 `feedback_poll_when_idle` / `feedback_poll_hz` 参数，但代码里没有用到）。所以使能后的头几秒，`joint_states` 只靠零星几条指令带出来的反馈；策略节点要求 IMU 和 `joint_states`（取 10 个电机里最旧的反馈）时间差 ≤ 20 ms，经常不满足，于是不发指令，没有指令就没有反馈，形成死循环。一旦指令流起来，每条新指令会立即唤醒 CAN 发送线程，反馈保持新鲜，系统就能自己维持。

`realtime:=true` 在这一轮没有显出优势（3/10，第二轮外部 chrt 的版本是 1/10），每组只有 10 次，差别在统计误差内。0.15 s 有效期是起决定作用的改动。

### 三组仿真 + 三组真机栈（正式构建）
| 组 | 时长 | 结果 |
|---|---|---|
| r3_sim1_shoot | 600 s 墙钟 / 180 s 仿真 | 正常，0 次踢球：95% 时间在带球，被 `goal_needs_nav_navigate_got_unknown` 拦下（问题 1，待你决定） |
| r3_sim2_clean | 600 s / 180 s | 正常，**踢球请求 3 次、行走控制器执行 3 次**，无故障、无摔倒，和第二轮一致 |
| r3_sim3_hard | 600 s / 181 s | 正常，0 次踢球：40% 时间在搜索，拦截原因是 `ball_not_tracked` / `ball_uncertain`（感知问题） |
| r3_real1_kick | 420 s | 正常：策略 20 289 次迭代（约 50 Hz），无锁死 |
| r3_real2_shoot | 420 s | 启动阶段锁死（使能后 1.5 s）。这一组跑的是 0.1 s 有效期（默认值改为 0.15 之前） |
| r3_real2_shoot_try2 | 420 s | 运行阶段锁死（使能后 269 s），同样是 0.1 s 有效期 |
| **r3_real2_shoot_v15** | 420 s | **正常**：0.15 s 有效期，18 837 次迭代，最大 tick 间隔 99 ms（0.1 s 下会锁死），无锁死 |
| r3_real3_endurance | 900 s | 正常：44 761 次迭代，最大 tick 间隔 40 ms，无锁死 |
| **r3_real3_endurance_v15** | 900 s | **正常**：0.15 s 有效期，44 691 次迭代，最大 tick 间隔 61 ms，无锁死 |

三组仿真里，进程异常退出只出现在 Ctrl-C 之后（和前两轮一样）。负载和第二轮基本相同：仿真 CPU 平均 51–54%；真机栈 CPU 平均 66–67%，最忙的核 p95 仍是 100%，GPU 约 30%；`task_bt_node` 占单核 3.4–5%、24 MB，tick 中位 0.2 ms，最大 7.98 ms。

注意：表中没标 v15 的真机栈运行和前两组启动试验用的是 0.1 s（当时的默认值）；lt15 组和两组 v15 用的是现在的默认值 0.15 s。0.15 s 下一共 10 次启动 + 420 s + 900 s，没有一次锁死。

### 还需要你决定的
1. **启动阶段的反馈空窗**：你选择了加空闲探测，结果见[第四轮](#第四轮can-后端空闲反馈探测)。
2. **有球门时没有定位就不踢**（问题 1）：仍待决定。

## 第四轮：CAN 后端空闲反馈探测

### 改动（real-port 本地分支 `robstride-idle-poll`，未推送）
`robstride_can_node`（C++）和 `python_can_node`（Python）都改了，两者行为一致：
- 电机已确认使能、但还没有运动指令时，按 `feedback_poll_hz`（默认 50 Hz）发零增益、零力矩的 MIT 帧，让电机回状态。电机此时没有运动目标，输出不变。
- 探测**不延长**指令截止时间：没有真正的指令到达，电机照样超时并关闭。
- 有运动指令后立即停止；使能确认中、固件参数回读中、待关闭、速度模式、归零事务期间都不探测。
- `/can_timing` 里新增 `idle_feedback_polls` 计数；`feedback_poll_when_idle:=false` 可以关掉。
- 这两个参数以前就声明了但没用到，文档里写的是"仅为兼容"。`docs/control_watchdogs.md`、`launch/README.md` 和 launch 参数说明都已更新。

验证：
- `can_backend_diff.py`（Python 和 C++ 两个后端在 vcan 上逐帧对比）：**PASS**，10 个电机的生命周期帧和运动帧完全一致，两边都发了探测帧。
- `test_control_watchdogs.py` 新增 3 个用例，43 项全过。
- 整个包的功能测试和改动前一致：唯一失败的 `test_sync_restores_model_pd_and_preserves_polarity` 在原代码上同样失败；lint 类检查（copyright、cpplint、flake8 等）原本就大量不过，和这次改动无关。

### 启动试验（75 s，全栈，用探测版 CAN 后端）
| 配置 | 锁死 | 启动阶段 | 运行阶段 |
|---|---|---|---|
| 0.1 s 有效期，无探测（第三轮） | 3 / 10 | 3 | 0 |
| 0.1 s，探测 50 Hz | 2 / 10 | 1 | 1 |
| 0.1 s，探测 200 Hz | 2 / 10 | 1 | 1 |
| 0.15 s，无探测（第三轮） | 0 / 10 | 0 | 0 |
| 0.15 s，探测 50 Hz | 1 / 10 | 1 | 0 |

合计启动阶段锁死：无探测 3/20，有探测 3/30。**探测没有明显减少启动锁死**，差别在统计误差内。

### 为什么探测不够：两个不同步的 50 Hz 时钟
- 策略节点的推理线程按自己的 `monotonic` 时钟 50 Hz 运行；`robstride_can_node` 按另一个 50 Hz 墙钟定时器发布 `joint_states`，时间戳取 10 个电机里最旧的反馈。
- 策略要求 IMU（200 Hz，最多约 5 ms 旧）和 `joint_states` 的时间戳相差不超过 `max_input_skew_s` = 20 ms，正好是一个周期。两个时钟的相位差加上反馈年龄一旦超过 20 ms，接下来每一拍都会被跳过；两个时钟相对漂移很慢，所以会连续跳很多拍。这也解释了第三轮看到的 tick 间隔总是 20 ms 的整数倍。
- 探测只解决"完全没有反馈"，解决不了"反馈有了但和 IMU 对不齐"。r4_probe200_lt10_05 是典型例子：使能确认后探测已经在跑，但策略整个使能窗口（约 0.3 s）里一拍都没对齐，ENABLE 的截止时间到了，电机被关闭。
- 稳态下 cpp_control 以 200 Hz 转发指令，反馈约每 5 ms 刷新一次，所以大多数时候能对齐；启动阶段没有这个条件。

### 建议（需要你决定）
在策略节点里保存最近约 100 ms 的 IMU 样本，每拍选时间戳最接近 `joint_states` 的那个，而不是总用最新的那个。这样两个输入天然对齐（误差 ≤ 2.5 ms），不再依赖两个时钟的相位。代价是 IMU 观测最多旧 20 ms，但这正是对齐检查本来想要的效果，而新鲜度检查不变。这会改变策略的观测时序，所以我没有动。
探测本身是正确的修复（参数原本就是为此声明的），可以保留；单靠它解决不了锁死。

## 第五轮：锁相、实时调度与启动锁死的根因

### 改动
| 文件 | 改动 |
|---|---|
| `control/motor_control_hybrid/.../tracking_policy_node.py` | 新参数 `joint_phase_lock`（节点默认关）、`joint_phase_offset_s`（2 ms）、`joint_phase_max_step_s`（2 ms）：把策略的 50 Hz 节拍锁到 `/joint_states` 的到达相位上，每拍最多挪 2 ms，节拍仍是 50 Hz。`/policy/status` 新增 `skew_skips` 和 `joint_phase_error_ms` |
| `simulation/humanoid_sim/launch/sim.launch.py` | `policy_joint_phase_lock`（auto：实时打开，仿真时间关闭；仿真里 `joint_states` 是 200 Hz，没有可锁的相位） |
| `evaluation/bt_jetson/tools/test_operator.py` | 改成真实操作员的流程：等策略标定完成（系统起来了）再使能；跟踪 `/control_core/abstract_command_status`，使能确认后再等 3 s 放吊架；使能失败就重试。`wait_for_ready:=false verify_enable:=false` 恢复前几轮的行为 |
| `evaluation/bt_jetson/tools/startup_trace.py`、`run_real.sh` | `TRACE=1` 记录启动后 25 s 内每条 `joint_states`、IMU、电机指令（含 `valid_until` 剩余时间）、策略指令、策略状态和 cpp_control 使能阶段的时序；`FAKE_RT=1` 只给模拟电机实时优先级 |

### 锁相的效果
60 s 对比：不锁相跳过 586 拍、最大间隔 120 ms；锁相后 66 拍、最大间隔 63 ms。

| 配置（每组 10 次，75 s） | 锁死 | 启动阶段 | 运行阶段 |
|---|---|---|---|
| 0.1 s 有效期，锁相 | 1 | 1 | 0 |
| 0.1 s，锁相 + 200 Hz 空闲探测 | 1 | 1 | 0 |
| 0.15 s，锁相（新默认） | 1 | 1 | 0 |
| 0.15 s，锁相，模拟电机实时优先级 | 1 | 1 | 0 |
| **0.15 s，锁相，`realtime:=true`** | **0** | 0 | 0 |
| **0.15 s，锁相，改进后的操作员流程** | **0 / 20** | 0 | 0 |

- 锁相之后，进入运行阶段的试验没有再出现运行中锁死（之前 0.1 s 下常见），最大 tick 间隔从 100–120 ms 降到约 60 ms。
- 默认调度下仍有极少数运行阶段的单次推理卡顿（r6_trace_14：一次 ONNX 推理 58 ms，正常 0.6 ms），这是 CPU 抢占；`realtime:=true` 下单次推理最长 2–3.4 ms（默认调度 4.6–9.4 ms），10 次 0 锁死。

### 启动锁死的根因（用 startup_trace 抓到）
48 次锁死按特征分类：CAN 指令超时 30 次（主要是修复前的运行阶段锁死）、模拟电机触发跳变保护 11 次（10 次在第二轮 CAN 后端 100/200 Hz 组）、只有策略 JointState 超时 7 次。抓到的启动失败有三种机制：

1. **使能和 cpp_control 的状态超时撞上（主因）。** 使能前电机处于关闭状态，没有任何东西轮询它们；只有 cpp_control 发现反馈超过 `state_timeout_s`（0.2 s）时会广播关闭指令，电机回一帧状态，反馈变新鲜，然后又慢慢变旧。所以使能前反馈年龄一直在 0.2 s 附近来回（trace 里是 180–210 ms）。cpp_control 只在反馈新鲜时接受使能；接受后几毫秒内年龄一过 0.2 s，`publish_disable_all()` 就中断使能（"Lifecycle operation interrupted: outputs disabled"），这是正确的安全行为。r9_op_11、r9_op_12 都是使能后 30 ms 被中断。
2. **使能正好碰上启动时的整机停顿。** r8_info_10：使能时视觉节点正在加载 TensorRT 引擎，6 个核全满，所有话题停了约 1.5 s，`joint_states` 年龄到 1637 ms，cpp_control 中断使能。
3. **模拟电机的应答扎堆。** r6_trace_09：模拟电机是 Python 进程，卡顿后把积压的帧一次回完，CAN 后端看到"1.3 ms 内位置跳了 0.09 rad"，触发编码器跳变保护并急停。真实电机不会这样，是测试工具的问题。

前两种之后，原来的测试操作员不检查使能是否成功，3 s 后照样放吊架，策略发现反馈过旧就锁存 JointState 超时，看起来像系统锁死。改进后的操作员（等系统起来、确认使能、失败重试）跑了 20 次全部正常，其中 2 次第一次使能被中断、重试后成功。

### 建议（需要你决定）
- **真机部署打开 `realtime:=true`**：实验里唯一做到 10/10 的配置；需要 rtprio 权限（这台 Jetson 用户上限是 90）。
- **关闭状态下也保持反馈新鲜**：让 CAN 后端给已关闭的电机按 `feedback_poll_hz` 重发关闭帧（电机本来就是关闭的，状态不变，只是回一帧状态），ENCOS 后端的 `feedback_poll_when_idle` 就是这么做的。这样使能前反馈年龄不再贴着 0.2 s 的阈值，使能就不会被偶然中断。（第六轮已实现并验证。）
- 操作员（网页控制台、mode_manager）应当确认使能成功后再放吊架；当前网页控制台是否这样做需要另外核实。
- 第四轮的 CAN 后端空闲探测可以不合并：完整系统里 cpp_control 使能后本来就以 200 Hz 发零增益指令，作用重复。

## 第六轮：CAN 后端在电机关闭时也轮询反馈

### 改动（real-port 本地分支 `robstride-idle-poll`，提交 48f81c47，未推送）
- `robstride_can_node.cpp` 和 `python_can_node.py`：`feedback_poll_when_idle`（默认开）现在也覆盖关闭状态的电机。对没有在途指令的已关闭电机按 `feedback_poll_hz`（50 Hz）重发关闭帧；电机保持关闭（关闭帧不带清故障标志），只是回一帧状态。等待中的使能/关闭、固件读回、零位事务、急停和传输故障时不发。计数在 `/can_timing` 的 `disabled_feedback_polls`。
- 单元测试新增 2 个；`test_zero_transaction` 里"拒绝零位时总线上没有任何帧"的检查改为允许这些轮询帧；`can_backend_diff.py`：PASS；gtest 全过。`test_sync_restores_model_pd_and_preserves_polarity` 和改动前一样失败。
- 这个提交建立在第四轮空闲探测的提交之上（同一个函数）。如果只想要关闭时轮询，可以合并两个提交，或者用 `feedback_poll_when_idle` 统一开关。

### 启动试验（75 s，0.15 s 有效期 + 锁相，默认调度，`TRACE=1`）
| 配置 | 次数 | 使能被中断 | 锁死 |
|---|---|---|---|
| 改进后的操作员（第五轮 r9，无关闭时轮询） | 20 | 2（重试后成功） | 0 |
| **改进后的操作员 + 关闭时轮询（r10_dpoll_op）** | 20 | **0**（20 次都是第一次使能就确认成功） | 0 |
| 原操作员（第五轮 r5_lock_lt15，无关闭时轮询） | 10 | — | 1（启动阶段） |
| **原操作员 + 关闭时轮询（r10_dpoll_old）** | 10 | 0 | 1（运行阶段，模拟电机跳变保护） |

- 原操作员在 t≈3 s、系统还在加载（策略未标定、TensorRT 正在加载）时就使能，10 次没有一次被中断，也没有 CAN 指令超时。
- r10_dpoll_old_01 的锁死发生在走了 13 s 之后：CAN 后端报"0.79 ms 内位置跳了 0.078 rad"，是第三种机制（Python 模拟电机应答扎堆），与使能和本改动无关。
- 结论：第一种机制（使能撞上 0.2 s 状态超时）在 30 次试验里没有再出现。

## 第七轮：CPU 剖析

### 工具
- `tools/pyprof/sitecustomize.py`（`run_real.sh PROFILE=1`）：进程内采样器，不需要 ptrace 权限（这台 Jetson `ptrace_scope=1`，py-spy 无法附加）。只统计采样时正在 CPU 上运行（`/proc` 状态 R）的 Python 线程，并按 OS 线程列出各线程的 CPU。局限：采样线程本身要拿 GIL，持有 GIL 的纯 Python 运算会被低估（自测：一个占 23% 的忙循环只采到 0.7%）；采样线程本身占 5–9% 单核。
- `tools/executor_overhead.py`（`run_real.sh OVERHEAD=1`）：在全栈运行时，起一个和 mode_manager 订阅、QoS、定时器完全相同但回调为空的节点，测 rclpy 执行器本身的开销。
- 汇总：`tools/pyprof_report.py <run>/profile`。

### 结果（r11_prof_03，220 s，默认调度）
**rclpy 执行器本身的开销**（回调什么都不做）：

| 变体 | 每秒回调 | CPU（单核%） | 每个回调 |
|---|---|---|---|
| mode_manager 的全部订阅，SingleThreadedExecutor（`rclpy.spin` 默认） | 309 | **38.7%** | 1.25 ms |
| 同上，`rclpy.experimental.EventsExecutor` | 309 | **10.3%** | 0.33 ms |
| 只订阅 200 Hz IMU，SingleThreaded | 200 | 20.5% | 1.02 ms |
| 只订阅 200 Hz IMU，EventsExecutor | 200 | 8.5% | 0.42 ms |
| 不订阅 IMU，SingleThreaded | 109 | 15.8% | 1.45 ms |

- mode_manager 实际占约 50% 单核，其中约 39% 是空回调也要付的执行器开销；回调本身几乎不花时间。safety_node（约 29%）和策略节点的主线程（约 41%）情况相同。
- 换成 EventsExecutor，同样的订阅开销降到约 1/4。三个节点合计大约能省 0.7–0.8 个核。EventsExecutor 在 Jazzy 里还标为 experimental，需要逐个节点验证（定时器、服务、多回调组）。
- 策略节点里执行器的主线程和推理线程抢同一把 GIL，这也是第二轮只绑核（不开实时调度）几乎没效果（4/10 vs 5/12）的原因：绑核不减少进程内部的 GIL 争抢。

**视觉节点**（约 150% 单核）：
- 推理线程约 54%：其中 `cudaStreamSynchronize` 约 10%。CUDA 默认的调度方式在只有一个上下文、6 个核时会忙等，推理线程在 GPU 计算期间一直占着一个核轮询。在建上下文前调用 `cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync)` 可以改成阻塞等待。
- 预处理约 10–15%：640×640 图像经过 uint8 → 转置 → float32 → 除以 255 → 拷进页锁定内存，每帧生成多个 4.9 MB 的临时数组。可以一次写进页锁定内存，或者上传 uint8 后在 GPU 上归一化。
- 主线程（执行器，接收 30 Hz 彩色 + 深度图）约 14–17%。

## 第八轮：修热点

### 改动
| 文件 | 改动 |
|---|---|
| `control/humanoid_mode_manager/.../ros/node.py`、`safety/humanoid_safety/.../safety_node.py`、`control/motor_control_hybrid/.../tracking_policy_node.py` | 主循环改用 `rclpy.experimental.EventsExecutor`（`make_executor()`）；`HUMANOID_ROS_EXECUTOR=single` 换回 SingleThreadedExecutor，导入失败时自动换回。策略节点的 SCHED_FIFO 不受影响：EventsExecutor 在调用 `spin()` 的线程里执行回调 |
| `simulation/humanoid_ball_chase/.../football_detector.py` | CUDA 改为阻塞等待（`cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync)`，在 TensorRT 建上下文之前设置；`HUMANOID_CUDA_BLOCKING_SYNC=0` 关闭）；GPU 路径的预处理一次写进页锁定内存（`run_image`），数值和原来完全相同（新测试 `test_gpu_image_path_matches_tensor_path`） |

注意：`motor_control_hybrid` 的策略节点是 `install(PROGRAMS)` 复制安装的，改了源码必须重新 `colcon build`（symlink-install 也不例外）。

### 结果（180 s，默认调度，同一套配置）
| | 改动前（r12_base_01：`HUMANOID_ROS_EXECUTOR=single HUMANOID_CUDA_BLOCKING_SYNC=0`） | 改动后（r13_hot_02） |
|---|---|---|
| 整板 CPU 平均 | 69.5% | **56.4%** |
| 最忙核 p95 | 100% | 100%（视觉节点） |
| mode_manager | 50.3% | **11.9%** |
| safety_node | 29.0% | **11.5%** |
| tracking_policy_node | 46.3% | **23.9%** |
| ball_chase_vision | 140.9% | 142.5% |
| 策略单次推理 p99 / 最大 | 2.72 / 7.2 ms | **0.76 / 2.47 ms** |
| 策略节拍间隔 p99 / 最大 | 40.1 / 63.4 ms | **21.8 / 59.1 ms** |
| 跳过的节拍（180 s） | 255 | **70** |

- 策略推理变快不是推理本身变了，而是执行器主线程占 GIL 的时间少了，推理线程等 GIL 的时间随之减少。
- 10 次启动试验（r13_ev，确认使能的操作员）：10/10 第一次使能就确认成功，无 CAN 指令超时、无 JointState 超时。关机时 safety_node 和策略节点不再以 exit code 1 退出（之前会）；`safety_diagnostics_node` 和 `motor_web_node` 关机时仍以 exit code 1 退出，和改动前一样。
- 视觉节点几乎没变。单独测（`/tmp/trt_bench.py` 同样的方法，300 次）：阻塞等待让每次推理的 CPU 从 6.59 ms 降到 5.95 ms，预处理从 2.56 ms 降到 1.98 ms，合计约 1.2 ms/帧，30 Hz 下约 4% 单核。剩下约 4 ms 是 TensorRT 的 Python 入队和拷贝。整个推理每帧约 6 ms，只占约 18% 单核，而视觉节点总共约 140%，大头在别处，需要单独剖析（深度图解码、世界模型、4 线程执行器收图像）。

## 第九轮：视觉节点剖析

### 工具（`tools/pyprof`，都在 `run_real.sh PROFILE=1` 下）
- 每 10 s 把各 OS 线程的 CPU 累计值（能对上的用 Python 线程名）追加到 `<进程>.threads.jsonl`；`tools/thread_report.py` 取一段稳定窗口算每个线程的 CPU 占用。这部分来自 `/proc`，不受 GIL 采样偏差影响。`BT_PROFILE_SAMPLE=0` 关掉栈采样，只保留这部分。
- `BT_TIME_FUNCS=module:qualname,...`：模块导入时包装指定函数，每次调用记录本线程 CPU（`time.thread_time`）和墙钟时间（含被调用函数）。Python 3.12 的 cProfile 通过 `sys.monitoring` 作用于整个解释器，不能只剖析一个线程，所以没用它。

### 结果（r14_vis_01，40–140 s 窗口）
| 线程 | CPU（单核%） |
|---|---|
| **一个没有 Python 名字的原生线程** | **87.7%** |
| 推理线程（`_inference_loop`） | 33.1%：每帧 12.6 ms CPU，其中 TensorRT 推理（含预处理）6.7 ms，检测后处理约 3.4 ms，世界模型 0.7 ms，TF 0.4 ms，解码 0.5 ms |
| 主线程（执行器） | 14.0% |
| 4 个执行器工作线程（收图像、`message_filters`、TF、20 Hz 控制定时器） | 合计约 8% |

这个原生线程是 numpy 的 OpenBLAS 线程池：`import numpy` 会建 5 个工作线程（6 核减 1），BLAS 调用之后工作线程会忙等一段时间。视觉节点里某个够大的矩阵运算每帧唤醒它，于是它几乎一直占着一个核。`sim.launch.py` 早就给 `wbc_control_node` 和 `walking_controller` 设了 `OPENBLAS_NUM_THREADS=1`，其他节点没有。

### 修复
`sim.launch.py` 和 `ball_chase.launch.py` 新增 `blas_threads` 参数，给所有节点设 `OPENBLAS_NUM_THREADS`；默认 1，调用方环境里已经设了 `OPENBLAS_NUM_THREADS` 时用调用方的值。

| | 第八轮之后（r13_hot_02） | 加 `OPENBLAS_NUM_THREADS=1`（r15_blas_launch，经 launch 设置） |
|---|---|---|
| ball_chase_vision | 142.5% | **67.9%** |
| 整板 CPU 平均 / p95 | 56.4% / 65.3% | **50.6% / 53.0%** |
| **最忙核 p95** | **100%** | **59%** |
| 策略节拍间隔最大 | 59 ms | **41 ms** |
| 功耗 | 7.5 W | **6.8 W** |
| 每秒处理帧数 | 27 | 27 |

- 推理线程每帧 CPU 从 12.6 ms 升到 14.3 ms（原来 BLAS 线程分担了一点），每帧墙钟时间基本不变，检测帧率不变。
- 策略、mode_manager、safety_node 的占比各高了 2–4 个百分点；整板负载降低后 CPU 降频（功耗 7.5 → 6.8 W），同样的工作量折算成的百分比会变高，应该是这个原因，而不是代码变慢。

## 第十轮：绑核与实时调度

### 改动
- `sim.launch.py` / `ball_chase.launch.py` 新增 `cpu_pinning`（默认 false）、`control_cpus`（默认 `4,5`）、`app_cpus`（默认 `0-3`）。打开后控制链（`cpp_control_node`、`tracking_policy_node`、`safety_node`）用 `taskset -c 4,5` 启动，其余节点经全局 `launch-prefix` 用 `taskset -c 0-3`。`run_real.sh CPU_PIN=1` 同时把单独启动的 `robstride_can_node` 绑到 4,5，30 s 后把每个进程的亲和性写到 `affinity.txt`。
- 第一版把整个 safety launch 都放到了控制核（`motor_web_node`、`safety_diagnostics` 也在 4,5 上）。改为 `safety.launch.py` 新增 `supervisor_prefix`，只作用于 `safety_node`；诊断和网页留在应用核。
- `cpu_pinning:=true` 但没开 `realtime:=true` 时，launch 打印警告（原因见下；r20 验证：警告只出现在只绑核的运行里，绑核 + 实时时控制核上正好是 CAN 后端、cpp_control、策略和 safety_node）。
- `run_round3.sh matrix`：每种配置一个 300 s 长跑 + N 次 75 s 启动试验（`MATRIX_CFGS`、`MATRIX_PREFIX`、`MATRIX_TRIALS`）；`tools/matrix_report.py` 汇总成表。模拟电机全程 SCHED_FIFO 35（真电机有自己的 MCU，不该和被测栈抢 CPU）。

### 结果

r17：第一版绑核，每种配置 300 s 长跑 + 10 次启动试验。r18 / r19：只绑 `safety_node` 之后，各 300 s 长跑（r18 另有 3 次启动试验）。CPU 为单核百分比。

| 运行 | 配置 | 整板 CPU 平均 | 策略节拍间隔 p99 / 最大 (ms) | 跳过节拍 /s | cpp 下发指令年龄最大 (ms) | cpp 循环间隔最大 (ms) | 结果 |
|---|---|---|---|---|---|---|---|
| r17 | 默认 | 50.4% | 23.6 / 41.2 | 0.38 | 49.8 | 9.4 | 正常 |
| r17 | 绑核（第一版） | 41.8% | 22.0 / 40.4 | 0.19 | 64.2 | 9.3 | 正常 |
| r18 | 绑核 | 44.6% | 21.9 / 40.3 | 0.06 | **158.5** | 10.1 | **163 s 处锁死** |
| r19 | 绑核 | 40.2% | 22.5 / **61.3** | 0.38 | 69.2 | 12.0 | 正常 |
| r17 | 实时 | 47.6% | 21.3 / 21.9 | 0.04 | 49.5 | 7.7 | 正常 |
| r18 | 实时 | 46.5% | 21.8 / 40.4 | 0.19 | 50.9 | 6.5 | 正常 |
| r19 | 实时 | 46.0% | 21.7 / 39.9 | 0.13 | 49.4 | 6.5 | 正常 |
| r17 | 绑核（第一版）+ 实时 | 45.0% | 21.6 / 40.8 | 0.32 | 64.2 | 8.1 | 正常 |
| r18 | 绑核 + 实时 | 46.1% | 21.4 / 40.1 | 0.06 | 46.8 | 9.7 | 正常 |
| r19 | 绑核 + 实时 | 44.0% | 21.5 / 39.1 | 0.05 | 49.5 | 10.2 | 正常 |

启动试验：r17 四种配置各 10 次、r18 三种各 3 次，**共 49 次全部一次使能成功**，没有中断的使能、CAN 指令超时或 JointState 超时。

- **只绑核、不开实时，不能用。** r18 长跑在 163 s 时 `/joint_states` 断了 150 ms 以上（策略和 mode_manager 同时报 stale），策略 fault，0.1 s 后 CAN 后端指令超时、电机全部关闭。r19 没锁死，但节拍间隔最大 61 ms、指令年龄最大 69 ms，都是全矩阵最差。
- **原因之一是降频。** Orin Nano 的 6 个核分两组调频（`policy0` = 0–3，`policy1` = 4–5），调速器是 `schedutil`。绑核后控制组只有约 40% 负载，频率平均只有约 800 MHz（最低 729 MHz）；应用组平均 1150–1250 MHz。不绑核时 4–5 平均 950–1030 MHz。同样的控制工作在慢核上更容易被一次长调度延迟拖过超时。
- **实时调度才是关键。** 只开实时的三次长跑，指令年龄最大都在 50 ms 左右，循环间隔最大 6.5–7.7 ms，没有一次异常。绑核 + 实时（第二版）跳过节拍最少（0.05–0.06 /s），指令年龄同样约 50 ms，但循环间隔最大 10 ms，比只开实时差，应该也是控制组降频造成的。
- 第一版把 Python 写的 `motor_web_node` 和 `safety_diagnostics` 也放在控制核上，r17 绑核 + 实时跳过节拍 0.32 /s；挪走之后降到 0.05–0.06 /s。

### 控制优先级高于策略（r21 / r22）

原来的默认值是策略 SCHED_FIFO 15、`cpp_control_node` SCHED_RR 10，控制反而比策略低。cpp_control 是 200 Hz、每次很短的 C++ 循环，所有电机指令都经过它，按常规（频率高、执行短、离硬件近的优先级高）应该比策略高。`control_rt_priority` 默认改为 18：CAN 收 21 > CAN 发 20 > cpp_control 18 > 策略 15。`sched.txt` 确认生效。各跑两次 300 s：

| 配置 | 优先级 | 运行 | 节拍间隔最大 (ms) | 跳过节拍 /s | cpp 下发指令年龄最大 (ms) | cpp 循环间隔最大 (ms) |
|---|---|---|---|---|---|---|
| 实时 | 控制 10 | r17 / r18 / r19 | 21.9 / 40.4 / 39.9 | 0.04 / 0.19 / 0.13 | 49.5 / 50.9 / 49.4 | 7.7 / 6.5 / 6.5 |
| 实时 | **控制 18** | r21 / r22 | 22.6 / 40.6 | 0.04 / 0.16 | 44.6 / 49.4 | 7.2 / **5.3** |
| 绑核 + 实时 | 控制 10 | r18 / r19 | 40.1 / 39.1 | 0.06 / 0.05 | 46.8 / 49.5 | 9.7 / 10.2 |
| 绑核 + 实时 | **控制 18** | r21 / r22 | **82.3** / 40.4 | **0.47 / 0.29** | **89.5 / 69.5** | **7.2 / 7.0** |

四次都正常运行，没有超时。

- 不绑核（推荐配置）：基本持平，循环间隔略好（5.3–7.2 ms 对 6.5–7.7 ms），在噪声范围内。
- 绑核 + 实时：是取舍。cpp_control 循环间隔从约 10 ms 降到约 7 ms，但只有两个慢核时策略被抢占得更多，跳过节拍多了 5–8 倍，指令年龄最大到 70–90 ms（仍在 150 ms 有效期内）。
- 保留 18：顺序正确，在推荐的不绑核配置下没有代价。绑核要等锁频之后再评估。
- 另外看到：各进程的 CycloneDDS 接收线程（`recv`、`dq.*`）都是普通调度，所以策略发给 cpp_control 的指令仍要先经过一个普通优先级的线程。下一节处理。

### CycloneDDS 线程也上实时（r23–r25）

- `sim.launch.py` 新增 `dds_realtime`（默认 true，只在 `realtime:=true` 时起作用）：给 `cpp_control_node` 和 `tracking_policy_node` 的环境变量 `CYCLONEDDS_URI` 追加一段配置，把 `recv`（接收）、`dq.user`（用户数据投递队列）、`tev`（心跳、确认、重传）三个线程设为 SCHED_FIFO，优先级等于节点自己的（18、15）。`run_real.sh RT=1` 对单独启动的 CAN 后端做同样的事，优先级 20（`DDS_RT=0` 关掉）。
- CycloneDDS 0.10.5 不能单独配置单播接收线程 `recvUC`，写进配置会导致建域失败、节点直接退出；所以同时设 `MultipleReceiveThreads=false`，让一个 `recv` 线程处理全部 socket。
- 没有足够的 `RLIMIT_RTPRIO` 时 CycloneDDS 同样会建域失败，所以 launch 先检查 rtprio，不够就跳过并打警告，不会让节点崩掉。
- `r23_ddsrt_smoke` 的 `sched.txt` 确认：CAN 后端 `recv`/`dq.user`/`tev` 为 FIFO 20，cpp_control 18，策略 15；正常使能，无超时。

各跑两次 300 s（控制优先级都是 18）：

| 配置 | DDS 线程 | 运行 | 跳过节拍 /s | cpp 收到指令年龄最大 (ms) | cpp 下发指令年龄最大 (ms) | cpp 循环间隔最大 (ms) |
|---|---|---|---|---|---|---|
| 实时 | 普通 | r21 / r22 | 0.04 / 0.16 | 14.8 / 32.0 | 44.6 / 49.4 | 7.2 / 5.3 |
| 实时 | **实时** | r24 / r25 | 0.22 / 0.13 | **12.8 / 14.2** | 64.3 / 44.6 | **5.4 / 5.2** |
| 绑核 + 实时 | 普通 | r21 / r22 | 0.47 / 0.29 | 35.3 / 26.7 | 89.5 / 69.5 | 7.2 / 7.0 |
| 绑核 + 实时 | **实时** | r24 / r25 | **0.05 / 0.18** | **15.5 / 27.5** | **44.6 / 64.2** | **5.2 / 5.3** |

四次都正常，没有超时。

- cpp_control 循环间隔最大稳定在 5.2–5.4 ms（200 Hz 的周期是 5 ms），之前是 5.3–10 ms。这是最一致的改善。
- cpp 收到策略指令时的年龄最大值普遍降低（不绑核 13–14 ms，之前 15–32 ms）。
- 绑核 + 实时下，上一节控制优先级调高带来的跳拍增多基本消失（0.05–0.18 /s，之前 0.29–0.47 /s），下发指令年龄最大回到 45–64 ms。
- 不绑核时跳拍和下发年龄在噪声范围内持平。策略节拍最大间隔在所有配置下都是约 40 ms（偶尔跳一拍），这一项不是 DDS 决定的。
- 结论：保留 `dds_realtime`。
- 真机部署用 real-port 仓库的 `hybrid_control.launch.py`（`launch/system.launch.py` 默认 `enable_rt:=true`），已同步加上（本地分支 `robstride-idle-poll`，提交见下）：`dds_realtime` 默认 true，CAN 节点（C++ 或 Python 后端）的 DDS 线程用 CAN 发送优先级 20，cpp_control 用 18；`control_rt_priority` 默认也改为 18。本仓库的 `hardware/` 是归档目录（`COLCON_IGNORE`，不构建），没改。
- Jetson 上用 vcan 验证：`robstride_can_node` 的 `recv`/`dq.user`/`tev` 为 FIFO 20，cpp_control RR 18、DDS 线程 FIFO 18；`dds_realtime:=false` 和 `ulimit -r 0` 时这些线程回到普通调度，后者打印警告，两个节点都正常运行。Python 后端在 Jetson 上缺 `robstride_dynamics` 模块，无论开不开这个选项都起不来，所以只验证了 C++ 后端。
- 其余优化也已移植到 real-port（提交 `3f777cfd`）：策略节点的指令有效期（0.15 s）、SCHED_FIFO、`/joint_states` 锁相和 EventsExecutor；safety_node、motor_web_node 的 EventsExecutor；launch 层的 `OPENBLAS_NUM_THREADS=1`、`cpu_pinning`（CAN 后端、cpp_control、safety_node、策略在控制核）以及策略的 `realtime` / `dds_realtime`。Jetson 上用 vcan 跑 real-port 的整条控制链 + 策略（实时 + 绑核）：四个进程都在 4,5 核，优先级与本仓库一致；策略 `running`，28 s 内 1395 拍，锁相误差 -0.04 ms，节拍间隔 p99 20.5 ms。real-port 测试：策略 27 项、humanoid_safety 96 项（加 `RUN_ROS_INTEGRATION=1` 再 16 项）全部通过。
- real-port 里策略的输出仍是监视话题 `/policy/desired_motor_subset`，没有接到 cpp_control；视觉追球、行为树、mode_manager 只在本仓库，所以 CUDA graph 等视觉优化不涉及 real-port。


### 建议
- 部署时一定开 `realtime:=true`（以及 CAN 后端的 `can_rt_enabled` 和它的 DDS 线程优先级）。最终顺序：CAN 收 21 > CAN 发 20 = CAN 后端 DDS 20 > cpp_control 及其 DDS 18 > 策略及其 DDS 15。
- 先跑 `sudo jetson_clocks`（或至少把控制组 4–5 的最低频率提上去）再开 `cpu_pinning:=true`；锁频之后绑核才有隔离的好处而没有降频的代价。本机测试不能 sudo，没有验证锁频后的效果。
- 不要只绑核不开实时。

## 合并 real-port（`robot-merge` 分支）

本地分支 `robot-merge` 把 real-port 的 `robstride-idle-poll`（真机 CAN 后端、电机保护、HOME 调整、VO 姿态融合等）合并进本分支（行为树、mode manager、TensorRT 追球、仿真、第十轮的实时优化）。合并后 CAN 代码在 `control/motor_control_hybrid`，`sim.launch.py` 的 `role:=robot` 可以直接用 `can_backend:=cpp|python` 启动 CAN 后端（实时优先级和 DDS 线程优先级同第十轮）。Jetson 工作区 `~/bt-verify/merge`，构建全部通过（ENCOS 后端默认关闭：需要 libcap）。

合并过程中修了两处：

- **急停时停发反馈探测会锁死复位**：real-port 打开了 `motor_feedback` 检查，但两个 CAN 后端在急停（或断开使能）时不再轮询，反馈很快过期，`/safety/reset` 一直被 `motor_feedback: no feedback` 挡住（`m3_reset_before/reset.log`：IMU 掉线触发急停后 10 次复位全部失败）。现在急停时、除传输故障和正在下发失能外，照常发空闲探测（C++ 与 Python 后端相同，加了单元测试）；`m4_reset_after` 第一次复位就成功。
- **模拟电机转速**：踝关节速度由连杆角度差分得到，模拟器 10 rad/s 的斜率会让踝速度读到 10.5 rad/s，触发 `joint_velocity`（`m1`）。`fake_motors_runner.py` 的 `FAKE_SLEW` 默认降到 2.0；这是模拟器的伪影，不改保护阈值。

### 机器人栈（m5，CAN 由 launch 启动，保护全开）

| 配置 | 300 s 长跑：推理 p99 / max (ms) | 节拍 p99 / max (ms) | 跳拍 /s | cpp 环最大间隔 (ms) | 5 次启动：首次 ENABLE 成功 | CAN / JointState 超时 | 结束时策略在跑 |
|---|---|---|---|---|---|---|---|
| `realtime` | 1.58 / 1.94 | 21.63 / 40.31 | 0.12 | 5.2 | 5 / 5 | 0 / 0 | 5 / 5 |
| `cpu_pinning + realtime` | 0.87 / 1.48 | 21.29 / 40.4 | 0.08 | 5.2 | 5 / 5 | 0 / 0 | 5 / 5 |

和合并前的 r24 / r25 在同一范围，合并没有带来退化；全程 `safety OK`，模式 disabled → gantry → stand → walk。

### Python CAN 后端（m7，`CAN_BACKEND=python`）

`python_can_node` 需要 `robstride-dynamics`（已装进 Jetson 的 rosenv，连同 python-can 4.6.1）。装好后 Jetson 上 `motor_control_hybrid` 的测试 192 通过、10 跳过。端到端（其他同 m5）：

| 组 | 首次 ENABLE 成功 | CAN / JointState 超时 | 安全 | 策略跳拍 /s | 节拍 p99 / max (ms) | CAN 后端 CPU |
|---|---|---|---|---|---|---|
| `m7_rt_long`（实时，300 s） | 是 | 0 / 0 | 全程 OK | 2.54 | 40.9 / 82.3 | 97% |
| `m7_rt_1..3`（实时，75 s） | 3 / 3 | 0 / 0 | OK | 约 4 | 约 42 / 84 | — |
| `m7_nort_1`（不开实时，75 s） | 是 | 0 / 0 | OK | 4.5 | 60 / 118 | 63% |
| 对照 `m5_rt_1`（C++ 后端） | 是 | 0 / 0 | OK | 0.19 | 21.2 / 40.5 | 17% |

cpp_control 收到指令的最大时龄：`m7_rt_long` 130 ms，`m5_rt_long` 49 ms。`m7_reset`：IMU 掉线 5 s 触发急停，恢复后第一次 `/safety/reset` 就成功，Python 后端的急停轮询修复也生效。

结论：Python 后端功能上完整（使能、模式切换、急停与复位都正常，没有超时），但一个后端就占约一个核，策略节拍明显变差（每秒跳 2.5–4.5 拍，C++ 约 0.2），开不开实时都一样。部署用 C++ 后端（`can_backend:=cpp`）；Python 后端适合调试和标定。

### MuJoCo 仿真

合并后 `safety.yaml` 打开的关节位置检查会让仿真急停：`m5_sim_clean` 开始行走约 18 s（仿真时间，还没踢球）左踝到 +0.651 rad，超出训练范围 ±0.6 加 0.05 裕量，安全节点锁定急停，仿真暂停物理时钟。这说明当前行走策略正常走路时踝关节就会超出训练范围约 0.05 rad，上真机同样会急停；踝关节在 CAD 上没有硬限位。策略侧由 sim-locomotion 的 RL 工作处理，这里不改限位。

另外 `system_monitor.py` 的结束定时器原来走仿真时钟，仿真暂停后监控永远不结束（那次卡了 1 小时 40 分钟才手动停掉）；现在用稳定时钟（steady clock），按墙钟时间结束。

仿真回归暂时只关掉关节位置检查，其余电机、关节速度、CAN 链路检查照常打开（`safety_config_file:=` 指向一份只把 `joint_position_enabled` 改成 `false` 的副本）：

| 组 | 墙钟 / 仿真时间 | RTF 中位 | 安全 | 模式 | 行为树（chase / kick / dribble / search） | 踢球请求 |
|---|---|---|---|---|---|---|
| `m6_sim_clean`（`kick:=true scene:=clean`） | 600 s / 178.5 s | 0.30 | 全程 OK，无急停 | walk 为主（843 次采样） | 47% / 43% / 7% / 2% | 3 |

退出时 `ball_chase_vision`、`safety_diagnostics_node` 在收到 SIGINT 后以退出码 1 结束，合并前就有，与合并无关。

## 总结：模块、运行方式、占用、和真机的差距

数据来自第十轮 `r17_rt_long`（`realtime:=true`，不绑核，300 s，模拟电机 FIFO 35），这是矩阵里抖动最小的一组。CPU 是单核百分比（100% = 一个核），整板 6 核共 600%。

### 机器人上跑的模块

| 模块 | 语言 / 运行方式 | 频率 | CPU | 内存（RSS 最大） |
|---|---|---|---|---|
| `ball_chase_vision`（球检测 + 世界模型 + 追球控制） | Python；TensorRT FP16 YOLO（nubot-yolo）在 **GPU** 上，CUDA graph、阻塞式同步；MultiThreadedExecutor(4) + 单独推理线程；卡尔曼世界模型；20 Hz 控制定时器 | 相机 30 Hz，检测约 27 帧/s | 57.6% | 868 MB |
| `tracking_policy_node`（行走策略，占位） | Python + ONNX Runtime（CPU）；EventsExecutor + 推理线程；与 `/joint_states` 锁相；`realtime:=true` 时 SCHED_FIFO 15 | 50 Hz | 26.8% | 105 MB |
| `robstride_can_node`（CAN 后端，real-port 仓库） | C++；SocketCAN，收发各一线程（`can_rt_enabled` 时 SCHED_RR 21/20）；空闲、关闭时也轮询反馈（real-port 本地分支 `robstride-idle-poll`） | 50 Hz（10 个电机） | 18.8% | 19 MB |
| `mode_manager` | Python，EventsExecutor | 50 Hz 定时器 + 200 Hz IMU 订阅 | 14.3% | 64 MB |
| `safety_node`（安全监督） | Python，EventsExecutor；诊断渲染在单独进程 `safety_diagnostics` | IMU 200 Hz、反馈 50 Hz | 13.6% | 62 MB |
| `cpp_control_node`（控制核心：指令转发、看门狗、使能状态机） | C++；`realtime:=true` 时执行器 SCHED_RR 18（第十轮从 10 调高到策略之上） | 200 Hz | 7.6% | 19 MB |
| `task_bt_node`（足球行为树） | C++，BehaviorTree.CPP v4 | 20 Hz | 6.6% | 24 MB |
| `motor_web_node`（电机网页） | Python，EventsExecutor | — | 4.3% | 64 MB |
| `bt_web_monitor`（行为树网页） | Python，EventsExecutor | — | 2.8% | 65 MB |
| `track_node` ×2（头部偏航 / 俯仰跟踪） | C++（humanoid_vision） | — | 各约 2% | 各 18 MB |
| `safety_diagnostics` | Python | 1 Hz | 0.7% | 59 MB |
| **合计（机器人栈）** | | | **约 157%** | **约 1.4 GB** |

整板（含测试工具）：CPU 平均 47.6%（≈286% 单核），p95 50.2%，最忙核 p95 55%；GPU 平均 29%、p95 80%；内存 4.66 GB / 7.3 GB（空闲时 3.3 GB、CPU 3.4%、3.6 W，见 `real2_shoot` 的基线）；功耗 6.6 W；最高温度 52 °C。

**余量**：机器人栈本身约 1.6 个核，加上真机要换进来的 IMU agent 和 RealSense 驱动（估计各 10–30%，未测），6 核还剩 3 个核以上；GPU 只有视觉在用，平均 29%。瓶颈不在总量，而在控制链的调度抖动：策略节拍预算 20 ms，实测 p99 约 21–22 ms、偶尔跳一拍（最大约 40 ms），策略指令有效期 150 ms。

测试工具本身占约 79%：`fake_imu` 30%、`fake_motors` 21%、`system_monitor` 17%、`camera_replay` 10%（内存 403 MB）。真机上没有这些，但会换成 IMU 的 micro-ROS agent 和 RealSense 驱动（见下）。

### 和真机的差距

| 方面 | 本测试 | 真机 | 影响 |
|---|---|---|---|
| 电机 | `vcan` + Python 模拟的 10 个 RobStride（固定时延、不会丢帧、没有总线负载和仲裁） | 真实 CAN 总线 + 电机固件 | CAN 时序、丢帧、总线占用率、电机故障码都没测到；模拟器自身的伪影（如第二轮的反馈不同步）可能在真机上不存在，也可能有别的问题 |
| IMU | `fake_imu.py` 200 Hz 静止 | micro-ROS agent（Docker，串口） | agent 的 CPU 和时延未知；真机 IMU 有运动、有掉线 |
| 相机 | 回放 555 帧录制（424×240，30 Hz，深度已对齐） | `realsense2_camera` 驱动，硬件深度对齐 | 驱动 CPU 和 USB 带宽未计入；画面是仿真渲染，真实光照下检测率未知 |
| 物理闭环 | 无：机器人"站着不动"，`/walk/status` 没有，策略输出不会改变状态 | 有 | 行走、踢球、摔倒保护都没在实时栈里真正执行（踢球只在 MuJoCo 仿真里测过） |
| 策略 | 占位 ONNX 策略，CPU 推理 | 最终策略可能更大 | 推理 p99 现在 1.5 ms（预算 20 ms），余量大 |
| CAN 启动方式 | 本仓库 `run_real.sh` 单独启动 real-port 的 `robstride_can_node` 并用 `taskset` 绑核 | real-port 仓库自己的 launch | 那边的 launch 需要加同样的绑核 / 实时参数 |
| 时钟 | 默认 DVFS（`schedutil`） | 建议 `sudo jetson_clocks` | 负载变化时降频会让同样的工作占更多 CPU；本测试没跑 `jetson_clocks`（不能 sudo） |
| 头部舵机 | 只有 `track_node` 发指令，没有舵机 | 头部舵机 | 未测 |
| `leg_odometry` | 用 `prefix='python3'` 启动，绑核不生效 | 同 | 很轻，影响小 |

## 复现

Jetson 上的工作区是 `~/bt-verify/sim`（本分支源码）和 `~/bt-verify/realport`（`real-port-from-sim` 的 `motor_control_hybrid`，关闭了 ENCOS 后端），相机录制在 `~/bt-verify/camera_bag`。

```bash
cd ~/bt-verify/sim
ROS_DOMAIN_ID=187 evaluation/bt_jetson/run_sim.sh sim2_clean 600 kick:=true scene:=clean
ROS_DOMAIN_ID=188 evaluation/bt_jetson/run_real.sh real1_kick 420 ~/bt-verify/camera_bag kick:=true
python3 evaluation/bt_jetson/tools/analyze.py evaluation/bt_jetson/results/real/real1_kick
```

实时栈对照实验（第二轮）用到的环境变量：`BASELINE_S=0`（不测空闲负载）、`CPP_DIAG=1`、`NO_CAMERA=1`、`PIN=1`、`RT=1`、`ROBSTRIDE_ARGS='-p can_rt_enabled:=true'`，例如：

```bash
# 第二轮的写法（外部 chrt），现在对应 RT_CHRT=1
ROS_DOMAIN_ID=188 BASELINE_S=0 CPP_DIAG=1 RT_CHRT=1 ROBSTRIDE_ARGS='-p can_rt_enabled:=true' \
  evaluation/bt_jetson/run_real.sh rt_01 75 ~/bt-verify/camera_bag kick:=true
# 第三轮：RT=1 = realtime:=true + can_rt_enabled:=true；有效期可用 policy_output_lifetime_s:=... 覆盖
evaluation/bt_jetson/run_round3.sh trials lt15
# 第四轮：探测版 CAN 后端（real-port 分支 robstride-idle-poll 构建在 ~/bt-verify/realport_poll）
REALPORT_WS=~/bt-verify/realport_poll evaluation/bt_jetson/run_round3.sh probe probe200
# 第五轮：锁相试验；启动时序记录
evaluation/bt_jetson/run_round3.sh lock
REALPORT_WS=~/bt-verify/realport_poll evaluation/bt_jetson/run_round3.sh dpoll   # 第六轮
ROS_DOMAIN_ID=188 BASELINE_S=0 TRACE=1 evaluation/bt_jetson/run_real.sh r9_op_01 75 ~/bt-verify/camera_bag kick:=true
# 第十轮：绑核 / 实时矩阵，然后汇总
MATRIX_PREFIX=r19 MATRIX_CFGS="pin pinrt rt" MATRIX_TRIALS=0 evaluation/bt_jetson/run_round3.sh matrix
python3 evaluation/bt_jetson/tools/matrix_report.py evaluation/bt_jetson/results/real --prefix r19
```

只测行为树（不需要其他节点）：

```bash
ros2 run humanoid_task_bt task_bt_node --ros-args -p publish_walk_kick:=true
python3 control/humanoid_task_bt/scripts/bt_input_sim.py --ros-args -p scenario:=match -p duration_s:=120.0
```

每组结果在 `results/{sim,real}/<组名>/` 下：

| 文件 | 内容 |
|---|---|
| `summary.json` | 话题频率、行为树状态与转换、快照采样、安全、模式 |
| `load.json` | 由 analyze.py 生成的整板负载与各进程负载 |
| `launch.log` 等 | 各节点日志 |
| `pidstat.log` / `tegrastats.log` / `baseline_tegrastats.log` | 原始负载数据 |
| `meta.txt` | 运行参数 |

`results/sim/capture` 是录制相机画面的那次仿真运行（300 s 墙钟），不计入三组测试。
