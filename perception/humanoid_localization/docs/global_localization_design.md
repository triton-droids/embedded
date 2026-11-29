# 场上全局定位设计（第一阶段）

状态：设计稿，待确认后进入实现。日期 2026-11-27。

目标：在现有 VIO 航位推算（`vio_localizer` → `/localization/odom`）之上，用场地特征做绝对校正，
得到场地坐标系下有上界误差的位姿，并能自己找初始位姿、被抱起或被移位后能恢复。

## 0. 调研中发现的前提问题（先读）

1. **仿真里没有完整的球场。** `scene:=hard`（`simulation/humanoid_ball_chase/humanoid_ball_chase/scene.py`
   `build_scene_hard`）的场线是为难倒检测器摆的拼贴：一条 6 m 的线在 y=2.0，两段禁区边线，
   一段不完整的中圈弧（圆心 (-1.6, 0.9)），球门在 y=4.2、宽 2.6 m，挡板围成约 6 m × 5.4 m。
   它和任何规则球场都对不上，不存在「9 m × 6 m」的场地。场地模型和仿真必须一致才能验证，
   所以第二阶段要先加一个按规则画全的场景 `scene:=field`（KidSize 9 × 6，可选 AdultSize 14 × 9），
   `scene:=hard` 保留给检测器压力测试。
2. **td-perception 在 MuJoCo 渲染图上认交点的效果没测过。** 现有评估只测了球（`results/y4_isaac_vs_python.json`），
   交点、球门柱只记录了「出现过」。检测器在 Jetson 的 Isaac 容器里跑，本机无 GPU 驱动。
   所以「按位置统计每秒能看到几个特征」这一步，本文先用几何模型估算（§1.3），真实检测器的统计放到
   `scene:=field` 建好后在 Jetson 上录（第三阶段第一项）。
3. **头部俯仰范围**：最新的头部描述（提交 75dd8fae）是 neck_yaw ±100°、neck_pitch ±75°，
   MJCF 里目前把颈部关节焊死。仿真彩色相机 640 × 480、竖直视场 42.5°（水平约 55.6°），
   相机高约 1.165 m。
4. **对 `/localization/odom` 的下游**：`planner_node`（A* 追球）用它做局部规划，要的是连续、不跳；
   它并不需要场地坐标。这决定了 §4 的融合方式。

## 1. 观测选什么

### 1.1 候选特征

| 特征 | 来源 | 在机身系下怎么得到 | 误差主要来源 | 能消除对称吗 |
|---|---|---|---|---|
| L/T/X 交点 | td-perception 类 3/4/5 | 框中心像素 → 射线；与地面求交（或用深度） | 俯仰误差、框中心偏差 | 否 |
| 点球点 | 类 6 | 同上 | 同上，小目标远处易漏 | 否 |
| 球门柱 | 类 1 | 框底边中点 → 地面求交；深度作校验 | 框底被遮挡、柱子在边线外时投影偏 | 否（两个球门一样） |
| 场线像素 | 白线分割（新增） | 每个线像素与地面求交 → 点云 | 俯仰误差、阴影/白鞋误检 | 否 |
| 中圈 | 场线拟合 | 场线点拟合圆 | 只在中场附近 | 否 |

结论：**第一步只用交点、点球点、球门柱**（检测器现成）。场线点放到第二步，原因见 §1.3：
AdultSize 场地和带球时，单靠离散特征太稀。所有特征都无法区分两个半场，对称性只能靠 §3 处理。

### 1.2 从像素到机身坐标

对每个检测框，取参考像素：交点/点球点取框中心，球门柱取框底边中点。用相机内参得到光学系射线，
经 TF `floating_base → camera_link`（头部运动学，含云台偏航俯仰）变换到机身系，再用 IMU 的横滚、俯仰
（重力参考，可信）把射线放到「水平机身系」，与地面 z = 0 求交，得到 (距离 d, 方位 b)。

两种测距方式并用：

- **地面求交**：不依赖深度，远处也有值。距离误差 δd ≈ d² / h · δθ。h = 1.165 m 时，俯仰误差 1°
  在 3 m 处造成约 0.13 m，在 5 m 处约 0.37 m。
- **D435 深度**：被动双目时距离误差约 ∝ d²（真机约 2 % @ 2 m）；深度空洞或在交点处取到草地纹理时不可用。

测量用极坐标 (d, b)，方位误差小（1–2°），距离误差按 d² 增长。深度有效且与地面求交一致（差 < 20 %）时取
两者加权平均，否则用地面求交。超出 `max_range_m`（默认 5 m）的观测丢弃。
时间戳用图像的 stamp，TF 和 IMU 都按这个 stamp 取。

### 1.3 能看到多少特征（几何估算）

方法：在场内均匀撒 3000 个随机位姿（位置、朝向），按上面的相机参数判断每个特征是否落在视场内且距离
≤ 检测距离 R；球门柱只要 0–1.1 m 高度任一处入画就算。场地尺寸见 §6.1。脚本在本次会话的临时目录，未入库；
第二阶段把它放进 `tools/` 并改用场地配置文件。

每帧平均可见特征数（括号内为至少看到 1 个的帧比例）：

| 场景 | KidSize, R = 3 m | KidSize, R = 5 m | AdultSize, R = 3 m | AdultSize, R = 5 m |
|---|---|---|---|---|
| 平视，俯仰 30° | 1.03 (67 %) | 2.42 (84 %) | 0.56 (43 %) | 1.34 (73 %) |
| 带球，俯仰 75° | 0.12 (11 %) | 0.12 (11 %) | 0.06 (6 %) | 0.06 (6 %) |
| 扫视：俯仰 30°，偏航 ±90° 共 13 个方向 | 一次扫视累计 13 次观测，99 % 的位姿 ≥ 2 次 | 32 次 | 7 次，88 % ≥ 2 次 | 17 次 |

俯仰 75° 时相机只看到脚前 0–0.85 m 的地面（30° 时 0.94–7.6 m，45° 时 0.51–2.65 m）。

读法：

- KidSize 平视时每帧约 1–2.4 个特征，15 Hz 相机下每秒十几到三十多个观测，粒子滤波足够收敛。
- AdultSize 稀很多，R = 3 m 时一半以上的帧什么都看不到。**AdultSize 必须尽早加场线点**，
  或者靠主动扫视。
- **带球时几乎为零**（只有正好踩过交点才有），必须靠 VIO 推算，见 §4.3。不过俯仰 75° 时脚下的场线经常在画面里，
  场线点能在带球时提供横向约束，这是加场线分割的第二个理由。
- 检测距离 R 的影响很大（KidSize 从 1.03 到 2.42），真实检测器的有效距离要在第三阶段实测。

建议在行为层加一个「看一眼」动作：不带球时每隔几秒把头扫向特征多的方向（选方向可以用当前粒子云预测的可见特征数）。
这是行为侧的改动，本任务只提供接口（`/localization/global_status` 里给出 `last_feature_age_s` 和
建议看的方位），不改行为。

## 2. 滤波器选型

| 方案 | 多峰/对称 | 绑架恢复 | 数据关联 | Orin 算力 | 精度 |
|---|---|---|---|---|---|
| EKF/UKF 单假设 | 不行 | 差，需外部重置 | 必须先关联（最近邻），关联错就发散 | 极低 | 收敛后好 |
| 多假设 UKF（样本集，每个样本一个 UKF） | 可以 | 靠新增假设 | 每个假设各自关联 | 低 | 好 |
| 粒子滤波 MCL（augmented MCL + 传感器重置） | 天然 | 好（随机注入、按观测反推位姿注入） | 不需要显式关联：每个粒子按「同类最近特征」算似然 | 低：500 粒子 × 10 个观测 × 30 个同类特征，numpy 向量化 < 1 ms | 中，可在收敛后用加权均值或局部细化补 |
| 因子图（GTSAM 等） | 需要额外做多假设 | 需要额外机制 | 必须先关联 | 中，依赖要装 | 最好 |

公开资料里的做法（只列能查到的）：

- B-Human（SPL）的 SelfLocator 用 UKF，观测需先关联到场地元素，测量包括场线、交点、点球点、中圈
  （[B-Human 文档](https://docs.b-human.de/master/modeling/self-localization/)）；其历年 team report 里有
  基于样本的重采样，即多个 UKF 假设的组合。
- NimbRo（Bonn）在粒子滤波里用场线和角点，并指出人形机器人视场小，场线可以部分弥补
  （[Schulz & Behnke 2012](https://www.ais.uni-bonn.de/papers/advrob2012_schulz_behnke.pdf)）。
- Bit-Bots（Hamburg）有开源 ROS 2 包 `bitbots_localization`，粒子滤波，测量用场线、球门、场地边界
  （本次未逐行核对其代码，实现时再参考）。
- 近期也有专门处理对称的几何方法，如 CLAP（[arXiv 2509.08495](https://arxiv.org/abs/2509.08495)）。

**选择：粒子滤波 MCL**，具体为：

- 粒子数 `num_particles` 默认 400（KidSize）；收敛后可以 KLD 自适应降到 100–200。
- 运动模型：VIO 的相对位移和偏航增量，加按距离和转角成比例的噪声（`alpha` 参数，类似 AMCL 的 odom alpha）。
- 测量模型：每个观测 (d, b, 类型) 对每个粒子找同类、预测方位最近的场地特征，似然为极坐标高斯，
  再和一个均匀分布混合（`p_outlier`，吸收误检，如白鞋被认成交点）。球门柱可以和 T 交点互为容错（类型混淆概率参数化）。
- 重采样：有效粒子数 < N/2 时低方差重采样。
- 绑架恢复：augmented MCL 的 w_slow / w_fast 决定随机注入比例；另外做传感器重置——同一帧看到两根球门柱
  （或交点对）时，直接反解出两个对称候选位姿注入一部分粒子。
- 输出：加权均值和协方差；粒子云明显双峰时（聚类后第二簇权重 > 0.2）状态标为 `ambiguous`，不输出确定位姿。

因子图精度更好，但多假设和绑架都要额外做，依赖也重；收敛后的精度问题可以在 MCL 后面加一步
「对当前最优簇做一次局部最小二乘」解决，这一步留作后续。

## 3. 球场对称

单看场地，(x, y, θ) 和 (−x, −y, θ + π) 无法区分。按可靠程度排列，消除歧义的信息有：

1. **偏航连续性（最强）。** BNO085 的 game rotation vector 偏航漂移慢（实测要在第三阶段量，量级应为每分钟 1° 左右）。
   只要知道开机时朝哪边，对称的那个解要求 180° 的偏航误差，正常运行中不可能出现。所以运动模型里偏航噪声要小，
   测量更新不允许把偏航拉过 ±90°。
2. **开机站位先验。** 开机时机器人站在本方半场边线或开球位置，候选位姿集（§5）只放在本方半场，朝向指向场内。
3. **本方是哪一边。** GameController 的 `firstHalf` / 队伍 `side` 字段，或赛前参数 `own_goal_side`（`-x` 或 `+x`）。
   上下半场换边时据此翻转先验。本任务先用参数，GameController 接入留接口。
4. **被罚下或抱起后重新上场。** 规则规定在本方半场边线附近重新放回，所以重新初始化时也只在本方半场撒粒子。

只有在 1 失效（抱起后被转了身）又没有 2–4 的时候才会真的对称两难，此时输出 `ambiguous`，
由行为层决定是否主动去看球门背后的非对称信息（如场边挡板、观众）；那属于扩展，本任务不做。

## 4. 跟 VIO 的关系和融合方式

### 4.1 数据流

```
vio_localizer ── /localization/odom (world, 连续) ──┬── planner_node 等（不变）
                                                   │
td-perception ── /isaac_yolo/detections ─┐          ▼
D435 深度 + TF ─────────────────────────┴─► field_localizer (新)
                                               ├── /localization/global_pose  PoseWithCovarianceStamped, frame field
                                               ├── /localization/global_status String JSON
                                               └── TF field → world（REP-105 的 map → odom）
```

`world` 继续表示「VIO 的连续坐标系」，`field` 是新的场地坐标系（原点在中点，+x 指向对方球门）。
两者之间的变换 `field → world` 由 `field_localizer` 发布，缓慢变化，被抱起重定位时可以跳变。
这就是 ROS 里 map → odom → base 的标准做法。

### 4.2 二选一：选「不改 `/localization/odom`，新节点发布全局位姿和 `field → world`」

理由：

- `/localization/odom` 的下游（A* 追球、录制和评估脚本）要连续；把全局校正反馈进去会让它跳，正好违反限制。
- 需要场地坐标的下游（以后的导航到球门、站位）读 `/localization/global_pose` 或查 TF `field → floating_base`。
- `vio_localizer` 只加一个可选功能：读 `/localization/global_status` 里的偏航校正，修正 `yaw_offset`，默认关。
  这样可以在单向偏航漂移的测试里比较「只在全局层校正」和「同时修 VIO 偏航」两种方式，再决定是否默认打开。

仿真里 `world` 原点就是出生点。在 `scene:=field` 里把出生点放在场地坐标的某个已知位置，`localization_eval`
增加一个 `field` 模式，用真实值换算到场地系后对比 `/localization/global_pose`。

### 4.3 时间戳、延迟、VIO 中断

- 检测相对图像 stamp 晚约 110 ms（实测中位数）。节点保留 2 s 的 VIO 位姿历史，测量更新按图像 stamp 做：
  先把粒子按「当前 → stamp」的 VIO 增量回推，更新后再推回当前。等价写法是把观测用增量变换到当前时刻。
- 预测步在每条 `/localization/odom` 上做（50 Hz），测量步按检测到达（≤ 15 Hz）。
- VIO 中断：`vio_localizer` 在中断时不移动估计、在重启后继续累加，`/localization/odom` 不跳但中断期间的位移丢失。
  `field_localizer` 从 `/localization/status` 读到中断（`vo_age_s` 大或 `restarts` 增加）时，把运动噪声按中断时长放大
  （假设最大步行速度 × 时长），让测量把位置拉回来。
- VIO 单步被拒：同上，按被拒时长放大噪声。
- 带球（§1.3 几乎没观测）：只做预测，协方差自然变大；状态里给出 `last_feature_age_s`，供行为层决定什么时候抬头看一眼。

## 5. 初始化和恢复

- **开机**：候选位姿集来自配置——开球站位、本方半场边线上的重新上场点，每个候选附带位置和朝向的高斯。
  也可以用参数给一个已知位姿（现在 `initial_x/y/yaw` 的用法）。80 % 粒子撒在候选上，20 % 撒在本方半场均匀分布。
- **被抱起**：判据为 IMU 加速度模长偏离 g 持续一段时间、或者双脚都无接触超过 `pickup_min_s`（默认 0.5 s）。
  真机用足底力传感器，仿真用 `/sim/ground_truth/feet` 只能作评估参考（机器人栈不能读真值），
  因此仿真里也要先做一个基于关节力矩或 IMU 的判据，足底接触的话题第二阶段再确认。放下后（重新稳定站立）
  按「重新上场」候选重新初始化，并清空偏航连续性约束（因为可能被转了身）。
- **从局部跟踪退回全局搜索**：最近 `relocalize_window_s`（默认 3 s）内观测的平均似然低于阈值（w_fast / w_slow 很小）
  时，加大随机注入（在本方半场均匀撒）；连续 `lost_s` 没有合理观测时状态标为 `lost`。
- **摔倒**：摔倒后 VIO 通常会中断或乱跳，按「VIO 中断」放大噪声；不强制重新初始化，因为摔倒一般不改变大致位置。

## 6. 接口

### 6.1 场地配置文件

`perception/humanoid_localization/config/field_kidsize.yaml`、`field_adultsize.yaml`，参数 `field_config` 选择，默认 KidSize。
内容：场地长宽、球门宽、球门区和禁区的深和宽、点球点距离、中圈半径、线宽、场外边界宽度。由此生成线段、
交点（带 L/T/X 类型）、球门柱、点球点，以及似然场（距离变换，5 cm 栅格，启动时预计算）。

起始数值（按 RoboCup Humanoid 规则，**实现前对照当年 Laws of the Game 的 Law 1 表格核对**）：

| 项 | KidSize | AdultSize |
|---|---|---|
| 场地长 × 宽 | 9 × 6 m | 14 × 9 m |
| 球门宽（柱内） | 2.6 m | 2.6 m |
| 球门区 深 × 宽 | 1 × 3 m | 1 × 4 m |
| 禁区 深 × 宽 | 2 × 5 m | 3 × 6 m |
| 点球点到球门线 | 1.5 m | 2.1 m |
| 中圈半径 | 0.75 m | 1.5 m |
| 场外边界 | 1 m | 1 m |

由此得到的特征：KidSize 和 AdultSize 结构相同，各有 L 交点 12 个、T 交点 10 个、X 交点 2 个（中线与中圈），
点球点 2 个、球门柱 4 根。中心点是否算 X 交点、球门柱和球门线交点是否被检测器标成 T，要对照 td-perception 的标注规范确认。

### 6.2 话题

| 话题 | 类型 | 方向 | 说明 |
|---|---|---|---|
| `/localization/odom` | `nav_msgs/Odometry` | 订阅 | 运动模型输入，语义不变 |
| `/localization/status` | `std_msgs/String` | 订阅 | VIO 中断、被拒 |
| `/isaac_yolo/detections` | `vision_msgs/Detection2DArray` | 订阅 | 类 1、3、4、5、6 |
| 深度图和 `camera_info` | `sensor_msgs/Image`、`CameraInfo` | 订阅 | 与检测按 stamp 配对（沿用 `isaac_detections.py` 的做法） |
| `/imu/data_raw` | `sensor_msgs/Imu` | 订阅 | 横滚俯仰、抱起判据 |
| `/localization/global_pose` | `geometry_msgs/PoseWithCovarianceStamped` | 发布 | frame `field`，child 为机身 |
| `/localization/global_status` | `std_msgs/String` JSON | 发布 | 状态 `initializing/tracking/ambiguous/lost`、有效粒子数、簇数、`last_feature_age_s`、每类观测计数、建议看的方位 |
| `/localization/field_features` | `geometry_msgs/PoseArray` 或 `visualization_msgs/MarkerArray` | 发布 | 投影后的观测，调试用 |
| `/localization/particles` | `geometry_msgs/PoseArray` | 发布 | 降采样的粒子云，调试用，默认关 |
| TF `field → world` | | 发布 | 默认开 |

### 6.3 主要参数

`field_config`、`own_goal_side`、`num_particles`、`odom_alpha`（4 个）、`range_sigma_rel`、`bearing_sigma_deg`、
`p_outlier`、`max_range_m`、`alpha_slow`、`alpha_fast`、`sensor_reset_ratio`、`initial_poses`（候选列表）、
`pickup_min_s`、`relocalize_window_s`、`lost_s`、`publish_tf`、`use_depth`。

### 6.4 代码结构

- `humanoid_localization/field_model.py`：配置 → 线段、特征、似然场。不依赖 ROS。
- `humanoid_localization/feature_projection.py`：像素 + 内参 + TF + IMU → 机身系 (d, b)，地面求交和深度融合。不依赖 ROS。
- `humanoid_localization/mcl.py`：粒子滤波核心，numpy 向量化。不依赖 ROS。
- `humanoid_localization/field_node.py`：ROS 外壳，入口 `field_localizer`。
- `test/test_field_model.py`、`test_feature_projection.py`、`test_mcl.py`：场地模型、投影、对称歧义、绑架恢复。

## 7. 仿真验证需要补的东西（第三阶段前置）

| 项 | 为什么 |
|---|---|
| `scene:=field`：按 §6.1 画全场线、两个球门、挡板在场外边界外 | 现有场景不是规则球场（§0.1） |
| 出生点可配置（场地坐标），`localization_eval` 增加 `field` 模式 | 对比 `/localization/global_pose` |
| IMU 单向偏航漂移参数（如 `imu_yaw_drift_deg_per_min`），现在只有正弦误差 | 测试项「单向偏航漂移」 |
| 瞬移或抱起：评估工具调用仿真重置/设置位姿（先确认 `/sim/assist` 或现有服务能否做），属于评估侧，机器人栈不读 | 测试项「绑架」 |
| 检测器真实统计：在 Jetson 上跑 `scene:=field` + Isaac YOLO，按位置统计各类检测率、误检、距离误差 | 替换 §1.3 的几何估算 |
| 可选：评估用的「真值特征模拟器」（真值位姿 + 视场 + 噪声 → 检测消息），只用于在本机无 GPU 时调滤波器 | 本机不能跑 Isaac；最终数字仍以真实检测器为准 |

## 8. 风险和待确认

1. **比赛场地是 KidSize 还是 AdultSize**：机器人约 1.2 m，AdultSize 场地上离散特征太稀（§1.3），
   可能要把场线分割提前到第一版。
2. **检测器在仿真渲染图上对交点的召回率**未知；如果很低，第一版在仿真里只能靠真值特征模拟器验证滤波器本身。
3. **头部俯仰误差**直接变成远处距离误差（1° → 3 m 处 13 cm）。真机需要标定头部零位和相机外参。
4. **带球时只能推算**：60 m 长路线若大段带球，终点误差仍主要由 VIO 决定，需行为层配合「看一眼」。
5. **抱起判据**在仿真里没有可用的足底接触话题（只有真值），需要另找信号。
6. **融合方式**（§4.2）：建议不改 `/localization/odom`，用 `field → world` 加 `/localization/global_pose`；
   `vio_localizer` 的偏航回灌做成可选。请确认。

## 9. 实现说明：与上面设计的出入（第二、三阶段后补）

实现在 `field_model.py`、`feature_projection.py`、`mcl.py`（不依赖 ROS）和 `field_node.py`（入口 `field_localizer`）。
仿真结果见 `evaluation/global_localization/README.md`。和前面各节相比有这些变化：

1. **随机注入的触发条件**（§5）。只用 w_fast / w_slow 时，跟踪良好的情况下也会因为零星误检触发注入，
   离线基准里出现过几米的跳变。现在注入需要同时满足：
   - 最近的观测（按 3 s 半衰期衰减计数）里，最优粒子能解释的比例 `match_rate` < 0.5；
   - 衰减后的观测数 ≥ 5（太少不判断）。
   w_fast / w_slow 只用来放大注入比例。
2. **注入时朝向怎么取**。传感器重置默认沿用当前估计的朝向（IMU 连续性）。仿真里 `own_half` 初始化时
   假设朝向错了 90°，重置一直沿用错误朝向，真实位姿始终没被撒到。改为：还没收敛过、或者连续
   `free_yaw_after_s`（4 s）解释不了观测时，一半重置在全部朝向里搜索。另外 `match_rate` 低时状态
   不再报 `tracking`。
3. **输出滞回**。报告的位姿随里程计移动，只要当前簇的质量不低于最大簇的 0.5 倍就继续报告它，
   避免两个相近假设之间来回跳。
4. **`own_half` 初始化**（§5）。一半粒子围绕开球站位（本方半场中心，面向对方球门，朝向 ±20°），
   一半在本方边线的重新上场点，再加 20 % 本方半场均匀分布。`reentry` 只用边线点。
5. **`base_height_m` 参数**。投影需要 `base_link` 离地高度。默认 0.72 m；仿真的老模型实测站立 0.632 m，
   launch 里设为 0.63（之前用默认值带来约 7 cm 的系统偏差）。
6. **没有实现的部分**：
   - 抱起检测和放下后自动 `reentry`（§5）：目前只能由外部发 `/localization/global_reset`；
   - 场线点观测：`line_points_loglik` 已在滤波器里实现，节点还没有场线分割的输入；
   - `vio_localizer` 的偏航回灌（§4.2，可选，默认关）没有做，`/localization/odom` 未改；
   - 状态 `lost` 没有单独实现，用 `uncertain` 加 `last_feature_age_s` 表示。
7. **测试用接口**（只在仿真和评估里用）：
   - `/localization/global_reset` 的 `{"dx":..,"dy":..}`：整体平移粒子，相当于机器人被搬走而滤波器不知道；
   - 仿真 `/sim/teleport`：真的移动机器人。但行走控制器在世界坐标里规划落脚点，瞬移后基本当场摔倒，
     所以绑架测试改用前者。
   - 仿真 IMU 参数 `imu_yaw_drift_deg_min`：单向偏航漂移。
8. **仿真里做不到的场景**：老模型头部俯仰只有 ±0.6 rad，低头 75° 带球无法在仿真里复现，
   只在离线基准里用「带球时段几乎看不到特征」模拟。
