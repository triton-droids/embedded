# humanoid_robocup_game

Cross-platform **universal layer** package implementing RoboCup Humanoid Soccer
League (HSL) match compliance:

- **GameController v7 client** (`gc_data.py`, `game_state.py`, `udp.py`):
  - Decodes struct version 20 UDP broadcast (`RGme`, port 3838, rejects `RGTD` monitor frames).
  - Encodes return version 4 UDP unicast (`RGrt`, port 3939, 0.5–2 Hz).
  - Tracks game states, phases, `stopped`, set plays, kickoff possession, GC timeout, and all
    4 penalty-recovery paths (`unpenalized_in_place`, `reentry`, `replaced`, `sent_off`).
- **Referee compliance arbiter** (`referee_gate.py`):
  - Pure-Python fail-closed gating into `motion_allowed`, `head_allowed`, `kick_allowed`,
    `getup_allowed`, `allow_team_tx`, `ball_standoff_radius_m`, `center_circle_forbidden`,
    and `loc_reset_event`.
- **Team communication & 12,000-message budget guard** (`team_msg.py`, `team_comm.py`):
  - Compact UDP broadcast (`10000 + team_number`, payload <= 512 B).
  - `BudgetPacer` paced against GameController's authoritative `TeamInfo.messageBudget`
    with a hard safety reserve.
- **Universal ROS 2 bridge** (`robocup_game_node.py`):
  - Publishes `/game/compliance` (`platform_interfaces/msg/GameCompliance`, `TRANSIENT_LOCAL`)
    consumed optionally by `humanoid_bringup/action_mux_node`.

Zero platform SDK dependencies — shared identically by Triton, Booster K1, Booster T1,
and simulation backends.

## Run tests (no robot or field required)

```bash
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --build-base build/universal --install-base install/universal --packages-up-to platform_interfaces humanoid_robocup_game humanoid_bringup
source install/universal/setup.bash
python3 -m pytest -q control/humanoid_robocup_game/test
```

## 来源与运行约定

协议、状态跟踪、队内通信、UDP 及对应回归测试改编自
`triton-droids/robocup-simulations`（`localization` 分支 `localization/td_game/`，LOC-08、LOC-21）。
HSL v7 的 158 B 控制包和 32 B 回包布局见 `gc_data.py`，队内包固定 22 B。
纯 Python 模块可在无 ROS 环境直接导入。

```bash
source install/universal/setup.bash
ros2 launch humanoid_robocup_game robocup_game.launch.py team_number:=7 player_number:=2 enable_udp:=false
```

示例关闭网络。上场前按实际分配配置队号和球员号，启用 UDP（默认开启）。
控制包监听 `gc_bind_ip` 的 `gc_port`（3838），回包单播到发送端 `gc_return_port`（3939）。
默认 10 Hz 发布，回包默认 1 Hz，限制在 0.5–2 Hz。超时使用稳态秒，消息截止时间使用 ROS 时间。
首次进入 INITIAL、重新放置和罚后回场仅在下一次发布时发送重定位事件。

`/odom` 应为场地坐标，+x 指向进攻球门，单位 m、rad。
`/vision/ball_3d_position` 应为机器人相对坐标，x 向前、y 向左，单位 m。
节点不做 TF 变换。输入坐标不符时将 `odom_topic` 或 `ball_topic` 设为空字符串。
无观测时回报零位姿、球龄 -1 s。队内广播不从里程计推断半场置信度。

`enable_team_comm` 默认关闭。回环多进程测试将 `team_broadcast_ip` 和
`team_bind_host` 设为 127.0.0.1，两端互换 `team_port` 和 `team_send_port`。
`allow_team_tx` 表示裁判状态许可，每次发送仍须通过 BudgetPacer。
每场创建一个实例，取 GC 余额和本地余额的较小值，初始最多 12000 条，保留 200 条。
同场重连不重置，跨机器人共享余额依赖 GC 持续反馈。

ActionMux 默认关闭比赛门控。对现有 mux 设置 `enable_game_compliance:=true` 后，
急停优先，缺失或失效的许可会阻断走、踢、起身和注视。安全姿态请求仍可通过。
禁入中圈与离球距离由上游路径规划器执行，mux 本身没有场地定位输入。
