# Head tracking in simulation

The active tracker consumes simulated camera intrinsics and detected target
pixels, then publishes a yaw/pitch command to the simulated head servo.

```bash
ros2 launch humanoid_sim sim.launch.py enable_vision:=true
```

The simulator renders the camera and supplies the head backend. For testing
only the tracker, publish target/camera-info fixtures and run:

```bash
ros2 launch humanoid_vision head_tracking.launch.py start_camera:=false start_agent:=false start_detector:=false
```

The existing launch source and defaults are unchanged. Its standalone defaults
request a physical camera and Agent; disable both with the flags above for
simulated inputs. The MuJoCo launch already passes these two overrides, so its
vision composition does not start physical devices. Request aligned depth from the simulator
with `enable_depth:=true` on `humanoid_sim`, not on the tracking launch.

| Interface | Purpose |
|---|---|
| `/camera/camera/color/image_raw` | Simulated color image for detection. |
| `/camera/camera/color/camera_info` | Camera intrinsics. |
| `/vision/target_center` | Target pixel center (smoothed while `track_target:=true`). |
| `/vision/target_track` | Tracked box: center, width/height, track id (`vision_msgs/Detection2D`). |
| `/vision/target_velocity` | Target center velocity, px/s in the image plane. |
| `/head/servo_target_rad` | Rate-limited head target consumed by `head_mcu`. |

Use `--show-args` to inspect gains, direction, angle/rate limits, target timeout,
model path and topic overrides. `use_cuda:=false` selects CPU detection.
The detector locks on to one target across frames by default: a new target is
published after two consecutive detections, other balls are ignored while it is
tracked, and gaps up to 0.1 s are bridged by prediction. `track_target:=false`
restores per-frame highest-confidence selection; `target_class_id:=0` keeps only
the ball class of the td-perception model. See the
[vision guide](../../docs/humanoid_vision_instructions.md) for tracker parameters.
A full detector build needs the configured OpenCV 4.5.x or 4.6.x SDK; `TRACK_ONLY=ON`
builds just the tracker and requires `start_detector:=false` at launch.

The ROS fixture exercise is `algorithm/test/test_track_node.py`; it needs a
sourced tracker install and DDS. Model conversion and algorithm details remain
in [the vision implementation guide](../../docs/humanoid_vision_instructions.md).
The original physical-device instructions are retained in
[hardware/docs](../../hardware/docs/head_tracking_original.md).

## Head interface on the robot (pan-tilt)

| Topic | Type | Publisher → subscriber |
|---|---|---|
| `/head/servo_target_rad` | `std_msgs/Float32`, absolute rad | yaw `track_node` → head MCU (only publisher) |
| `/head/tilt_target_rad` | `std_msgs/Float32`, absolute rad | `pitch_tracker` → head MCU (pitch axis, planned) |
| `/task_bt/head_yaw_rad` | `std_msgs/Float32`, absolute rad | `task_bt_node` search sweep → yaw `track_node` fallback |
| `/head/joint_states` | `sensor_msgs/JointState` (`neck_yaw_joint`, `neck_pitch_joint`) | `head_state_node` (now) or head MCU (planned) → TF display |

**Yaw priority.** The yaw tracker is the only publisher on `/head/servo_target_rad`.
A fresh visual target always wins. While it has no fresh target, it follows
`fallback_topic` (`/task_bt/head_yaw_rad` when `use_bt:=true bt_head_search:=true`)
with the same speed and acceleration limits, so switching between tracking and the
search sweep never jumps. With neither input fresh (`fallback_timeout_s`, 0.3 s),
it stops publishing and the MCU watchdog releases the servo, as before.

**Head joint states.** The current head servo (PWM, no position feedback) cannot
report its angles, so `head_state_node` publishes `/head/joint_states` from the
latest yaw/pitch commands (open-loop; velocity and effort left empty). The planned
STS3215 head can read its servo positions: its firmware should publish
`/head/joint_states` with the same joint names and subscribe to both command
topics; then start the robot with `head_state_source:=mcu` so `head_state_node`
does not run. `yaw_sign` / `pitch_sign` / offsets map command space to the URDF
joints and must be checked on hardware. The current firmware drives yaw only;
`/head/tilt_target_rad` has no subscriber on the MCU until the pitch servo is wired.
