# Simulation launch entry points

Run from the repository root after building and sourcing `install/setup.bash`.

| Task | Command |
|---|---|
| MuJoCo simulation | `ros2 launch humanoid_sim sim.launch.py` |
| Optional vision within simulation | `ros2 launch humanoid_sim sim.launch.py enable_vision:=true` |
| Leg display from measured feedback | `ros2 launch launch/display.launch.py use_joint_state_gui:=false` |
| Detector/tracker using existing simulated camera topics | `ros2 launch launch/head_tracking.launch.py start_camera:=false start_agent:=false` |
| Tracker-only launch | `ros2 launch launch/head_tracking.launch.py start_camera:=false start_agent:=false start_detector:=false` |

The default simulation retains ONNX, C++ forwarding, Web monitoring and safety.
It starts on a virtual gantry with motors disabled. See the
[simulation guide](../simulation/humanoid_sim/README.md) for autostart, reset,
viewer controls, isolated DDS defaults and current policy limitations.

Launch source and defaults are preserved from the original workspace. The
shared vision launch still defaults to physical camera/Agent startup when used
directly: disable both explicitly as above. The MuJoCo launch already supplies
those overrides and provides camera topics and the head-servo backend.
Vision requires a full `humanoid_vision` build for detection; `TRACK_ONLY=ON`
permits the tracker without the detector SDKs. Full detection still requires
OpenCV 4.5.x as documented by the package.

The package entry point also remains available:

```bash
ros2 launch humanoid_vision head_tracking.launch.py
```

See `humanoid_vision/TRACKING.md` for camera, micro-ROS Agent, detector and tracker
requirements. The full vision build requires OpenCV 4.5.x and the ROS dependencies
listed in its package manifest. Importing the package does not install these SDKs.

For tracker-only development without the detector SDKs:

```bash
colcon build --symlink-install --packages-select humanoid_vision --cmake-args -DTRACK_ONLY=ON
source install/setup.bash
ros2 launch launch/head_tracking.launch.py start_detector:=false
```

The tracker-only launch still starts the camera and Agent by default. Disable
`start_camera` and/or `start_agent` when those components run elsewhere.

## Leg display

```bash
colcon build --symlink-install --packages-select humanoid_leg_description humanoid_arm_description
source install/setup.bash
ros2 launch launch/display.launch.py
```

Display defaults to `humanoid_leg_description/urdf/human_offset_corrected.urdf`.
The existing `ros2 launch humanoid_arm_description display.launch.py` entry also
forwards to this leg display. MoveIt demo continues to use the arm model.
For live joint states, pass `use_joint_state_gui:=false`.

## Unified system (without MoveIt)

```bash
colcon build --symlink-install
source install/setup.bash
ros2 launch launch/system.launch.py
```

Starts real CAN, C++ control, safety supervisor, camera, detector, head tracker,
micro-ROS Agent, leg robot state publisher and RViz. SDK/HTTP gateways, pendulum WebSocket UI, policy
bridge, legacy IMU and MoveIt remain disabled. Joint GUI defaults off to avoid
publishing manual states alongside hardware states. Leg rendering requires
matching leg joint names on `/joint_states`; the launch does not translate arm
or fake test joints into leg joints.

The unified launch requests SCHED_RR 20 for CAN TX, SCHED_RR 21 for each CAN RX, and SCHED_RR 10 for
the C++ executor (timer and subscriptions together). Other nodes keep normal
scheduling. These are initial experiment values, not measured deadlines.
Set `enable_rt:=false` to disable both requests. The launching user's
`ulimit -r` must be at least 21; permission failures warn and continue. Scheduling
requests do not guarantee startup ordering or hardware readiness.

Use `enable_vision:=false` or `enable_display:=false` to omit subsystems. Use `--show-args` for options.
For tracker-only builds, pass `start_detector:=false`; camera and Agent still
require their own installed packages. No hardware process is started by building.

### Independent CAN transport

The control package, interfaces, control core and safety supervisor are aligned
with the `Humanoid_ros2` transport implementation. RX continuously waits for
frames on one thread per interface. TX sends without waiting for feedback;
new commands wake it immediately, while hold-last repetition uses a deadline
wait. `control_rate_hz` remains 50 Hz by default for control, publication and TX
repetition; it does not throttle incoming feedback. `feedback_poll_hz` in the child
launch only sets the feedback probe rate for enabled joints that have no
motion command yet and for disabled joints (docs/control_watchdogs.md); it is
not a system option.

Use `can_tx_rt_priority:=20 can_rx_rt_priority:=21 control_rt_priority:=18`
(the defaults) to tune the independent scheduling requests. The control core sits
above the tracking policy (SCHED_FIFO 15 when it runs real-time) and below the
CAN threads. With `enable_rt`, `dds_realtime:=true` (default) also runs the CAN
and C++ nodes' CycloneDDS receive, delivery and timed-event threads at SCHED_FIFO
at the CAN TX and control priorities, through a fragment appended to
`CYCLONEDDS_URI` (single receive thread; CycloneDDS 0.10 cannot configure
`recvUC`). Without an rtprio limit that allows it, the launch logs a warning and
leaves them on normal scheduling, since CycloneDDS would otherwise fail to create
the domain.

`cpu_pinning:=true` (with `control_cpus`, default `4,5`, and `app_cpus`, default
`0-3`) starts the CAN backend, `cpp_control_node` and `safety_node` with
`taskset -c <control_cpus>` and every other node on the app CPUs; the tracking
policy launch takes the same arguments and puts the policy on the control CPUs.
Use it only with real-time scheduling and fixed clocks (`sudo jetson_clocks`):
on a Jetson Orin Nano the lightly loaded control cluster otherwise clocks down
to ~800 MHz, and pinning without real-time scheduling lost `/joint_states` for
>150 ms in one 300 s run (the launch warns). All launches set
`OPENBLAS_NUM_THREADS=1` unless the caller set it; numpy's OpenBLAS pool
otherwise busy-waits and kept a core near 100%.

`tracking_policy.launch.py`: `realtime:=true` runs the policy's executor and
inference threads at SCHED_FIFO `policy_rt_priority` (15) and, with
`dds_realtime`, its CycloneDDS threads too; `output_lifetime_s` (0.15) counts the
command lifetime from publication; `joint_phase_lock:=auto` locks the 50 Hz clock
to `/joint_states` arrivals when `joint_feedback_mode:=joint_states`. The Python
nodes (policy, safety_node, motor_web_node) spin an `rclpy.experimental.EventsExecutor`
(`HUMANOID_ROS_EXECUTOR=single` restores the SingleThreadedExecutor), which cost
about a quarter of the CPU per callback on the Jetson. Rebuild all affected packages and
source the new setup after this update; the motor command interface has changed.
