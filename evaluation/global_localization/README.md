# 场上全局定位：仿真评估

`field_localizer`（`humanoid_universal/perception/humanoid_localization`）用 YOLO 检测到的场地特征（L/T/X 交点、罚球点、
门柱）给 VIO 加绝对修正。设计见
[`docs/global_localization_design.md`](../../humanoid_universal/perception/humanoid_localization/docs/global_localization_design.md)。
`/localization/odom` 没有改；新节点发布 `/localization/global_pose`（场地坐标）和 TF `field → world`。

## 结论

- **VIO 单独跑**：80 m 路线终点误差 0.38–0.48 m。IMU 有单向偏航漂移时，朝向误差随时间线性增长
  （3°/min → 结束时 12.8°）。
- **加上场地特征后**：同样路线中位误差约 4 cm，p95 < 10 cm，最大 0.18–0.26 m，终点 2–6 cm。
  朝向误差最大不到 2°，与 IMU 漂移无关。
- **两个问题已在仿真里发现并修好**：
  - 只知道「在本方半场」的初始化，原来会锁在错误朝向上（第一次运行误差 2–4 m）；
  - 用仿真瞬移做绑架测试时，机器人会摔倒。
  修好后的结果见下表。
- **还缺的**：真机标定（头部俯仰零位、相机外参、离地高度）、检测器在真实场地上的召回率、
  AdultSize 需要的场线分割、抱起检测、带球低头 75°（仿真头部做不到）。详见文末。

## 方法

- **仿真**：`scene:=field`（KidSize 9 × 6 m，完整场线、中圈、罚球点、两个球门、场外挡板）。
  `ball_chase_walk.sh` 开 `enable_vio`（Isaac cuVSLAM）和 `enable_field_loc`。检测器为 Isaac YOLO11n，
  与真机相同的 td-perception 模型；`vision_target_class:=0` 时机器人只看球，场地特征是顺带检测到的。
- **路线**：`route_driver` 在场内走随机折线，`LEGS` 段，每段 1 m 提前量、最多转 40°。
- **评估**：两个 `localization_eval` 同时运行，都用仿真时钟：
  - VIO 在仿真世界坐标里评估；
  - 场地定位在场地坐标里评估，真值按场地摆放换算（中心点在世界 (0, 2)，场地 +x 沿世界 +y）。
- **运行环境**：Jetson Orin Nano 8 GB（JetPack 7 / Jazzy），`real_time_factor:=0.2`。0.3 时负载下机器人会摔。
- **脚本**：`scripts/field_trial.sh` 跑一次试验，`scripts/render_topdown.py` 生成俯视视频和误差图，
  `scripts/offline_benchmark.py` 是不跑仿真的离线基准。

## 仿真结果（Jetson，真实检测器）

位置误差单位 m，朝向误差单位度，时间为仿真时间。

| 试验 | 路程 | 时长 | 方法 | 中位 | p95 | 最大 | 终点 | 朝向中位 / 最大 |
|---|---|---|---|---|---|---|---|---|
| `smoke2` 14 m | 14.5 m | 58 s | VIO | 0.021 | 0.068 | 0.081 | 0.066 | 0.02 / 0.54 |
| | | | 场地定位 | 0.066 | 0.098 | 0.13 | 0.077 | 0.43 / 1.58 |
| `long60d` 80 m | 79.8 m | 253 s | VIO | 0.185 | 0.479 | 0.51 | 0.48 | 0.09 / 0.39 |
| | | | 场地定位 | **0.040** | 0.086 | 0.264 | **0.024** | 0.27 / 1.87 |
| `drift1` 80 m，偏航漂移 1°/min | 80.6 m | 253 s | VIO | 0.208 | 0.429 | 0.476 | 0.399 | 2.16 / 4.38 |
| | | | 场地定位 | **0.041** | 0.092 | 0.182 | **0.061** | 0.28 / 1.80 |
| `drift3` 80 m，偏航漂移 3°/min | 80.3 m | 254 s | VIO | 0.167 | 0.455 | 0.558 | 0.378 | 6.35 / 12.78 |
| | | | 场地定位 | **0.041** | 0.084 | 0.180 | **0.062** | 0.32 / 1.88 |
| `ownhalf` 34 m，只知道本方半场 | 34.7 m | 113 s | VIO（已知起点） | 0.078 | 0.152 | 0.200 | 0.167 | 0.09 / 0.42 |
| | | | 场地定位 | **0.040** | 0.087 | 3.50\* | **0.055** | 0.31 / 90.5\* |
| `kidnap` 54 m，t = 77 s 估计被平移 2 m | 54.7 m | 173 s | VIO | 0.135 | 0.237 | 0.286 | 0.215 | 0.08 / 0.55 |
| | | | 场地定位 | **0.039** | 0.085 | 2.08\* | **0.044** | 0.28 / 2.49 |

\* 最大值是初始化或绑架那一刻的误差，不是跟踪误差。`ownhalf` 里 VIO 是从已知起点出发的，
只作参照，不是同条件对比。

说明：

- **`smoke2`** 用的还是错误的离地高度（0.72 m，实测 0.632 m），因此有约 7 cm 的系统偏差。
  之后的试验都用 0.63 m。14 m 内 VIO 本身还没明显漂移，场地定位在短路线上不占优势。
- **`long60d`**：t ≈ 215 s 时 VIO 跳了约 0.22 m，场地定位约 5 s 内拉回。
- **四次长路线**全程状态都是 `tracking`，随机注入次数为 0。所以之后对注入逻辑的修改（见下）不影响这些结果。
- **观测量**：`long60d` 共用了 5270 个特征（L 2012、T 1480、X 937、罚球点 627、门柱 214），
  另有 1127 个因投影失败（超出 5 m 或在地平线以上）被丢弃。
- **算力**：Jetson 上每帧更新中位 5–8 ms（400 粒子）。试验期间可用内存最低约 2.2 GB。

**本方半场初始化（`ownhalf`）**：开始时粒子分布在开球站位、边线重新上场点和本方半场均匀分布上，
最初的估计在 (−3.5, −3.2) 朝 +90°，离真值 3.5 m。看到第一批特征后 0.65 s（仿真时间）误差降到 0.3 m 以下，
之后全程不超过 0.5 m，没有落到镜像位姿。最初约 9 s 状态为 `uncertain`：机器人刚站起来，相机还没看到特征。

**绑架（`kidnap`）**：t = 76.8 s 时把滤波器的估计整体平移 2 m（机器人没动，相当于被搬走而里程计不知道）。
`match_rate` 按 3 s 半衰期平滑，约 3 s 后降到 0.5 以下，触发一次重置（注入 400 个粒子），
**4.0 s 后**误差回到 0.3 m 以下，之后最大 0.12 m。

**缺点**（历史闭环测试记录）：这 4 s 里当时状态一直报 `tracking`（每秒一条的状态日志里没有一条 `uncertain`），而估计其实错了 2 m。
下游在这段时间会拿到自信但错误的位姿。改进办法：
- 用更短窗口的匹配率单独判断状态；
- 或者估计在一次更新里跳动超过 1 m 时，先标记 `uncertain` 几秒。
- （已在 `FieldMcl` 中按上述两条实现：`status_half_life_s = 0.75` 短窗口 `fast_match_rate` 与 `jump_uncertain_m = 1.0` 跳变锁存 `jump_uncertain_s = 2.0`，见 `results/kidnap_fast/` 闭环复测与单元测试 `test_kidnap_flags_uncertain_quickly`：绑架期间 `global_status.log` 连续 5 条报 `uncertain`，收敛后恢复 `tracking`，`median = 0.039 m`、`p95 = 0.078 m`、`final = 0.012 m`、`truth_path_m = 49.049 m`，仅首次注入瞬态 0.1 s 出现 7.191 m 峰值；上方原表及文字保留修复前的 `kidnap` 历史基线记录。）

## 离线基准（真值特征模拟，无渲染）

`scripts/offline_benchmark.py` 用 `field_sim.py` 生成检测，设置如下：

- 相机高 1.165 m，水平视场 55.6°，探测距离 4 m；
- 漏检 20 %，误检 5 %；
- 头部左右扫视；
- 里程计 3 % 噪声。

这个基准用来覆盖仿真里做不到的场景（带球低头、俯仰偏差、AdultSize）。在开发机上运行。

| 场景 | 场地定位：中位 / p95 / 最大 / 终点 (m) | 只用 VIO：最大 / 终点 (m) | 其他 |
|---|---|---|---|
| 14 m | 0.018 / 0.042 / 0.057 / 0.023 | 0.154 / 0.151 | |
| 60 m | 0.019 / 0.041 / 0.063 / 0.021 | 0.175 / 0.144 | |
| 60 m，漂移 1°/min | 0.018 / 0.041 / 0.069 / 0.023 | 0.278 / 0.277 | |
| 60 m，漂移 3°/min | 0.019 / 0.041 / 0.067 / 0.021 | 0.842 / 0.842 | VIO 终点朝向误差 12.8° |
| 本方半场初始化 | 0.021 / 0.051 / 4.21\* / 0.020 | | 0.3 s 收敛，从未落到镜像位姿 |
| 绑架 2 m | 0.019 / 0.049 / 2.04\* / 0.007 | 2.18 / 2.05 | 2.8 s 恢复 |
| 带球 3 × 15 s（看不到特征） | 0.022 / 0.078 / 0.254 / 0.008 | 0.40 / 0.40 | 带球期间最大 0.254 |
| 探测距离只有 3 m | 0.018 / 0.044 / 0.082 / 0.014 | 0.237 / 0.045 | |
| 头部俯仰偏差 2° | 0.126 / 0.199 / 0.257 / 0.098 | 0.175 / 0.144 | 偏差直接变成距离误差，需要标定 |
| AdultSize 60 m | 0.024 / 0.057 / 0.087 / 0.023 | 0.242 / 0.148 | 相机较高，交点仍够用 |

\* 最大值出现在初始化或绑架的那一刻，不是跟踪误差。开发机上每次更新约 1.2 ms。

## 发现并修复的问题

1. **本方半场初始化锁在错误朝向上**。第一次仿真运行（`ownhalf_v1`）误差中位 2.35 m，朝向中位误差 83°。
   - **原因**：初始假设只有边线上的重新上场点（朝向 ±90°），而机器人其实站在开球位置朝 +x。
     传感器重置又总沿用当前估计的朝向，正确的位姿从没被撒到。
   - **修复**：初始化加入开球站位假设。没收敛过、或者连续 4 s 解释不了观测时，一半重置在全部朝向里搜索。
     `match_rate` 低时状态不报 `tracking`。
   - 离线基准里这个问题没暴露：离线的头部扫视看到的特征更多，均匀分布那部分粒子碰巧就够了。
2. **绑架测试摔倒**。第一次（`kidnap_v1`）用 `/sim/teleport` 把机器人平移 2 m，0.07 s 后躯干倾斜 0.51 rad，
   仿真暂停。原因是行走控制器在世界坐标里规划落脚点，瞬移后脚的目标在 2 m 外。
   绑架测试因此改为把滤波器的估计整体平移 2 m（`/localization/global_reset` `{"dx": 2.0}`）。
   对滤波器来说，这和机器人被搬走而里程计不知道是同一回事。`/sim/teleport` 保留，但会摔倒。
3. **仿真跑得太快会摔，Jetson 曾重启**。`real_time_factor` 0.3 时，机器人在负载下 10 s 内摔倒，改用 0.2。
   早期有一次 .44 在试验后无响应并重启，原因不明：日志在那之前中断，更早有 nvgpu 报错。
   之后 `field_trial.sh` 加了几项保护：
   - 评估器设墙钟超时；
   - 检测到摔倒后 5 s 停止评估；
   - 可用内存低于 1.5 GB 并持续 20 s 时中止（TensorRT 加载时会短暂掉到 1.4 GB）；
   - 默认不录包。

## 视频和数据

- `results/<试验>/`：每次试验的数据和图，可提交：
  - `field_errors.csv`、`vio_errors.csv`：时间、估计、真值、误差；
  - `field_eval.json`、`vio_eval.json`；
  - `errors.png`；
  - `global_status.log`：节点状态 JSON，每秒一条。
- `videos/<试验>.mp4`：俯视视频（白：真值；橙：只用 VIO；蓝：场地定位），8 倍速。
  `videos/` 不提交（见 `.gitignore`），可用下面的命令重新生成：

```bash
PYTHONPATH=humanoid_universal/perception/humanoid_localization python3 evaluation/global_localization/scripts/render_topdown.py evaluation/global_localization/results/drift3 --speed 8 --title "drift 3 deg/min"
```

## 复现

在装好仿真和 Isaac 感知容器的 Jetson 上，从仓库根目录运行：

```bash
LEGS=60 evaluation/global_localization/scripts/field_trial.sh drift3 260 real_time_factor:=0.2 imu_yaw_drift_deg_min:=3.0
```

```bash
LEGS=25 evaluation/global_localization/scripts/field_trial.sh ownhalf 120 real_time_factor:=0.2 field_loc_init:=own_half
```

```bash
LEGS=40 KIDNAP="420 2.0 0.0" evaluation/global_localization/scripts/field_trial.sh kidnap 180 real_time_factor:=0.2
```

第二个参数是评估的仿真时长（秒），结果写到 `~/field_runs/<名字>`。离线基准：

```bash
PYTHONPATH=humanoid_universal/perception/humanoid_localization python3 evaluation/global_localization/scripts/offline_benchmark.py
```

## 没做到和下一步

- **仿真的局限**：
  - 头部俯仰只有 ±0.6 rad，低头 75° 带球只能用离线基准近似；
  - 角落、只看到边线等少特征位置没有单独设计路线，只是随机路线经过时覆盖到；
  - 仿真相机离地约 0.78 m，比真机矮（老模型），远处特征更容易超出投影范围。
- **真机前必须做**：
  - 标定头部俯仰零位和相机外参（2° 偏差 → 中位误差 13 cm）；
  - 测量 `base_height_m`；
  - 在真实场地上统计检测器对交点和罚球点的召回率和距离误差。
- **功能缺口**：
  - 抱起检测和放下后自动 `reentry`；
  - 场线分割输入：`line_points_loglik` 已实现，AdultSize 场地需要它；
  - 本方半场方向应从 GameController 取得（`own_goal_side`），现在是参数；
  - `vio_localizer` 偏航回灌（可选）；
  - 绑架后状态滞后约 3 s 才变化（见上），需要更快的失配判据。
- **下一步**：
  1. 真机录一段带检测的 rosbag，离线跑 `field_localizer` 看匹配率；
  2. 行为层在带球间隙抬头「看一眼」，并读取 `/localization/global_status` 决定何时需要看；
  3. 下游需要场地坐标的节点改用 `/localization/global_pose` 或 TF `field`。
