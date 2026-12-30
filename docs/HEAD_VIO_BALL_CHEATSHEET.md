# STS3215 + D435 + VIO + 3D Causal Ball Tracking Cheatsheet

Quick-reference startup, calibration, visualization, and troubleshooting commands for the **2-DOF STS3215 + Intel RealSense D435 + LSM6DSO IMU + cuVSLAM VIO + 3D EKF & Causal Ball Tracking** stack on branch `real-port-from-sim`.

> Replace `<JETSON_USER>@<JETSON_HOST>` with your Jetson SSH target (for example `td@<jetson-ip>`).

---

## 1. Hardware Wiring Reference (RP2040 Pico)

- **USB-CDC**: `/dev/ttyACM0` (115200 bps, owned exclusively by `pico_head_bridge` or calibration scripts)
- **STS3215 Servo Bus (`UART1 @ 1 Mbps`)**: `TX = GP20`, `RX = GP21` (half-duplex bus, `ID 1 = yaw`, `ID 2 = pitch`)
- **LSM6DSO Head IMU (`I2C0 @ 400 kHz`)**: `SDA = GP4`, `SCL = GP5`, address `0x6B` (`WHO_AM_I = 0x6C`, `+Z` up) → `/head/imu` (fed to cuVSLAM)
- **Optional MPU9250 Body/Ground IMU (daisy-chained on `I2C0`)**: address `0x68`/`0x69` (magnetometer OFF), auto-detected by Pico firmware → 1 s stationary ground calibration + 100 Hz 6-DOF gravity attitude on `/imu/data_raw` (used when `ATTITUDE_SOURCE=imu`)
- **D435 Camera**: USB 3.2, mounted upside-down (`180°` roll around optical X → `camera_upside_down:=true`)
- **Servo Power**: nominal `7.4 V` (or `12 V`, ≥ `3 A`). Avoid running below `6.5 V` to prevent stall brownouts.

---

## 2. Build & Unit Tests (on Jetson)

```bash
cd ~/Github/Humanoid_ros2/embedded
source /opt/ros/jazzy/setup.bash

# Build localization (pico_head_bridge, ball_ekf, causal_tracker, vio_stream) & vision (ball_detection_node)
colcon build --symlink-install --executor sequential \
  --packages-select humanoid_localization humanoid_vision

# Run all localization + 3D EKF + causal tracker unit tests
source install/setup.bash
pytest -q humanoid_universal/perception/humanoid_localization/test

# Run standalone Web UI backend unit tests (optional)
python3 -m unittest discover -s scripts/sts3215_bench/sts3215_web -p 'test_*.py' -v
```

---

## 3. STS3215 Zero-Point & EEPROM Limit Calibration (SO-101 Workflow)

> Stop `pico_head_bridge` before calibrating so `/dev/ttyACM0` is free.

### Via RP2040 MicroPython RAM Paste-Mode (recommended)
```bash
# Scan bus & verify IDs + voltage
python3 scripts/sts3215_bench/run_mpy_on_board.py --scan

# Interactive 2-step calibration: (1) center & press ENTER -> writes Homing Offset, (2) sweep min..max & press ENTER -> writes EEPROM limits
python3 scripts/sts3215_bench/run_mpy_on_board.py --motors yaw:1,pitch:2 --margin 20

# Read-only verification after power cycle
python3 scripts/sts3215_bench/run_mpy_on_board.py --check --motors yaw:1,pitch:2
```

### Direct USB-TTL / Feetech Adapter (no RP2040)
```bash
python3 scripts/sts3215_bench/calibrate_sts3215.py --port /dev/ttyUSB0 --scan
python3 scripts/sts3215_bench/calibrate_sts3215.py --port /dev/ttyUSB0 --motors yaw:1,pitch:2 --margin 20
python3 scripts/sts3215_bench/calibrate_sts3215.py --port /dev/ttyUSB0 --check --motors yaw:1,pitch:2
```

---

## 4. Full Stack One-Command Launch (Recommended)

### Step A — Start Everything on Jetson (Decoupled 1280×720@30 RGB + 640×480@30 Native Depth/IR/VIO + YOLO + 3D EKF + Causal DBN + Web UI)
```bash
# On Jetson (or over SSH):
./scripts/run_head_vio_ball.sh
```

Useful environment overrides:
```bash
# Use body/ground IMU (daisy-chained MPU9250 or torso BNO085 on /imu/data_raw) to lock Roll/Pitch and eliminate Z drift
ATTITUDE_SOURCE=imu ./scripts/run_head_vio_ball.sh

# Ultra-high-res far-field RGB (1080p15) or legacy 640x480 + align_depth fallback
COLOR_PROFILE=1920,1080,15 ./scripts/run_head_vio_ball.sh
COLOR_PROFILE=640,480,30 ALIGN_DEPTH=true ./scripts/run_head_vio_ball.sh

# Disable YOLO or Depth (pure VIO + Web Slider bench test)
ENABLE_YOLO=false ENABLE_DEPTH=false ./scripts/run_head_vio_ball.sh

# Custom ROS domain, port, confidence threshold, or TensorRT engine path
ROS_DOMAIN_ID=20 PICO_PORT=/dev/ttyACM0 CONFIDENCE_THRESHOLD=0.45 \
  MODEL_PATH="$PWD/.deps/tensorrt/td-perception-vio-u8-rot180-fp16.engine" \
  ./scripts/run_head_vio_ball.sh
```

### Step B — Open SSH Tunnel + Web Console + Native Live Monitor on Laptop
```bash
# 1. Forward Web Slider/Tracking UI (:8765) and Live Video/VIO Streamer (:8766)
ssh -N -L 8765:127.0.0.1:8765 -L 8766:127.0.0.1:8766 <JETSON_USER>@<JETSON_HOST>

# 2. Open Web Console in browser:
#    http://127.0.0.1:8765/
#    (Starts strictly Torque OFF + Auto-Track OFF. Click「全部使能」->「自动追球」; Space = E-STOP.)

# 3. Launch native desktop RGB + IR PIP + YOLO + 3D Ball/Foot + Top-Down VIO window:
python3 scripts/vio_monitor_window.py --url http://127.0.0.1:8766 --rotate 180
```

**Monitor Window Hotkeys:**
- `V` — Cycle view (`RGB + IR PIP` → `RGB only` → `IR only`)
- `F` — Toggle 180° flip (`0°` ↔ `180°`)
- `C` — Clear VIO trajectory trails
- `R` / `+` / `-` — Auto-zoom reset / manual zoom in & out
- `Q` / `ESC` — Quit monitor window

---

## 5. Modular / Individual Launch Commands (Debugging)

### Launch D435 + `pico_head_bridge` + `vio_localizer` Only
```bash
source /opt/ros/jazzy/setup.bash && source install/setup.bash && source scripts/dds_env.sh
export ROS_DOMAIN_ID=20

ros2 launch humanoid_localization vio_d435.launch.py \
  head_source:=pico camera_upside_down:=true \
  camera_yaw:=-1.570796 head_imu_yaw:=1.570796 \
  enable_color:=true enable_depth:=true align_depth:=false \
  color_profile:=1280,720,30 infra_profile:=640,480,30 \
  enable_web_ui:=true web_host:=127.0.0.1 web_port:=8765
```

### Launch Docker cuVSLAM (Stereo-Inertial VIO)
```bash
ROS_DOMAIN_ID=20 ./scripts/run_cuvslam.sh imu_fusion:=true
```

### Launch `ball_detection_node` (TensorRT FP16 + GPU 180° Flip + ROI Crop-Zoom + Scene Objects)
```bash
ros2 run humanoid_vision ball_detection_node --ros-args \
  -p model_path:="$PWD/.deps/tensorrt/td-perception-vio-u8-rot180-fp16.engine" \
  -p target_class_id:=0 \
  -p confidence_threshold:=0.45 \
  -p track_target:=true \
  -p rotate_180:=true \
  -p engine_rotates_180:=true \
  -p roi_zoom_enable:=true \
  -p tracker.max_coast_s:=0.30 \
  -p show_image:=false
```

### Rebuild Native Jetson TensorRT FP16 Engine (Zero-Copy GPU 180° Flip + Zero Cross-Device Warning)
```bash
# Optional: fuse 180-deg flip into ONNX GPU preprocessing (zero CPU cv::rotate!)
python3 scripts/make_u8_input_onnx.py \
  humanoid_universal/perception/humanoid_ball_chase/assets/td-perception-vio.onnx \
  .deps/tensorrt/td-perception-vio-u8-rot180.onnx --rotate-180

cd .deps/tensorrt
trtexec --onnx=td-perception-vio-u8-rot180.onnx \
  --saveEngine=td-perception-vio-u8-rot180-fp16.engine \
  --fp16 --memPoolSize=workspace:512 --builderOptimizationLevel=3 \
  --timingCacheFile=timing.cache
```

### Launch `vio_stream` (HTTP `:8766`)
```bash
ros2 run humanoid_localization vio_stream --ros-args -p port:=8766
```

### Standalone Local Bench Web Slider (No ROS 2 Required)
```bash
# Connected directly to RP2040 Pico on laptop/bench
python3 scripts/sts3215_bench/sts3215_web/server.py --port /dev/ttyACM0 --host 127.0.0.1 --http-port 8765

# Mock mode (UI testing without hardware)
python3 scripts/sts3215_bench/sts3215_web/server.py --mock --http-port 8765
```

---

## 6. Key ROS 2 Topics & Tuning Parameters

| Topic | Rate | Meaning |
|---|---:|---|
| `/head/imu` | 100 Hz | LSM6DSO head raw gyro & accel (`head_imu_link`, monotonic clock-synced) |
| `/imu/data_raw` | 100 Hz | Optional daisy-chained MPU9250 calibrated 6-DOF body/ground attitude (`imu_link`) |
| `/joint_states` | 50 Hz | `neck_yaw_joint`, `neck_pitch_joint` (rad) |
| `/tf` (`base_link -> camera_link`) | 50 Hz | Dynamic head forward kinematics from STS3215 encoders |
| `/visual_slam/tracking/odometry` | 30 Hz | cuVSLAM camera pose (`camera_link`) |
| `/localization/odom` | 30 Hz | Robot base pose in `world` (`vio_localizer`) |
| `/camera/camera/color/image_raw` | 30 Hz | D435 high-res RGB (default `1280x720x30`, configurable `1920x1080x15/30`) |
| `/camera/camera/depth/image_rect_raw` | 30 Hz | Passive stereo native `640x480` depth (`emitter_enabled=0`, `align_depth:=false` default; projected locally to color via TF/extrinsics) |
| `/camera/camera/aligned_depth_to_color/image_raw` | 30 Hz | Legacy aligned depth fallback (only active when `align_depth:=true`) |
| `/vision/ball_detections` | ~58 Hz | Raw post-NMS multi-candidate ball bboxes (pre-2D-tracker, fed directly to 3D EKF) |
| `/vision/ball_roi_hint` | 20 Hz | 3D-EKF-projected pixel prior `(u, v)` guiding secondary ROI crop-and-zoom on misses |
| `/vision/target_track` | ~58 Hz | Legacy 2D-tracked ball bbox (`score=0` = coasting prediction; automatic fallback) |
| `/vision/ball_3d_position` | ~58 Hz | Ball 3D optical-frame point from adaptive foreground 30th-percentile aligned depth |
| `/vision/scene_objects` | ~58 Hz | `goalpost` (class 1) & `robot` (class 2) detections for pass/shoot priors |
| `/head/bridge_status` | 1 Hz | JSON health, 3D EKF ball pose/vel, depth source, causal regime posterior |

**Key `pico_head_bridge` Tuning Parameters:**
- `track_yaw_min_margin_ticks` (default `350` ≈ 31°): protective cushion on the smaller-tick (left/cable) side
- `track_yaw_max_margin_ticks` (default `120` ≈ 10.5°): cushion on the larger-tick (right) side
- `track_pitch_margin_ticks` (default `30` ≈ 2.6°): cushion inside calibrated pitch soft limits
- `track_stall_load_thresh` (default `420` = 42% load): backs off 25 ticks & skips blocked scan leg
- `track_scan_max_rounds` (default `10`), `track_scan_cooldown_s` (default `3.0` s): periodic 2-row zig-zag search
- `track_lead_s` (default `0.09` s), `track_max_speed` (default `520` tick/s), `track_deadband_deg` (default `2.0°`)

---

## 7. Quick Diagnostics & Clean Teardown

```bash
# Live telemetry & causal status check (over SSH tunnel)
curl -fsS http://127.0.0.1:8765/api/state | python3 -m json.tool
curl -fsS http://127.0.0.1:8766/api/telemetry | python3 -c "import sys,json; d=json.load(sys.stdin); print({k:d.get(k) for k in ('img_hz','ir_hz','vo_hz','ball_hz','ball')}); print(d.get('bridge_status'))"

# Emergency clean teardown on Jetson (stops Docker cuVSLAM & all nodes)
docker rm -f humanoid_cuvslam_live 2>/dev/null || true
pkill -INT -f "[r]ealsense2_camera_node|[p]ico_head_bridge|[v]io_localizer|[v]io_stream|[b]all_detection_node" 2>/dev/null || true
```

### Safety Checklist
- `pico_head_bridge` always starts **Torque OFF + Auto-Track OFF**; Pico firmware applies voltage-aware SRAM torque/speed/acc derating (`260..480` limit) and auto-disarms tracking on consecutive move failures or rail brownouts while `vio_localizer` guards `/joint_states` gaps to prevent VIO jumps.
- Pressing **`Space`** in the Web UI (or clicking **急停卸力**) latches E-STOP, broadcasts `0xFE` torque-off, and disarms tracking immediately.
- Dragging any manual slider, clicking step buttons, or clicking **一键回中位** immediately disarms auto-track and hands control back to the operator.
- Never run `realsense2_camera` with `depth_module.emitter_enabled:=1` alongside cuVSLAM — projected IR dots corrupt stereo VIO.
