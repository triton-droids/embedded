# Humanoid Vision: Current Instructions

This document retains algorithm/build details from the original robot stack.
Physical RealSense/MCU startup sections are historical; this checkout uses
[simulated camera tracking](../humanoid_universal/perception/humanoid_vision/TRACKING.md), with physical
launch recipes archived in `hardware/`.

Before using these commands, open a terminal inside your checkout and set its
location dynamically (repeat in each terminal):

```bash
export EMBEDDED_WORKSPACE="$(git rev-parse --show-toplevel)"
```

## Scope

This document describes the vision code that currently exists in this
repository. It covers the C++ ROS 2 package, the temporary face model, aligned
depth sampling, the published 3D target point, and the environment needed to
build and inspect the package.

The current node is a pipeline test. It detects a face as a temporary target so
that image input, YOLO post-processing, depth lookup, and 3D publication can be
tested before a RoboCup ball model is installed.

## Current Package Layout

```text
humanoid_universal/perception/humanoid_vision/
├── algorithm/
│   ├── include/humanoid_vision/
│   │   ├── types.hpp
│   │   ├── detection_postprocess.hpp
│   │   ├── target_3d_estimator.hpp
│   │   ├── target_filter.hpp
│   │   └── target_tracker.hpp
│   ├── src/
│   │   ├── detection_postprocess.cpp
│   │   ├── target_3d_estimator.cpp
│   │   ├── target_filter.cpp
│   │   └── target_tracker.cpp
│   └── test/
├── models/
│   ├── yolov8n-face-lindevs.onnx
│   └── yolov8n-face-lindevs-opencv45.onnx
├── src/
│   ├── ball_detection_node.cpp
│   └── image_viewer_node.cpp
├── CMakeLists.txt
└── package.xml
```

`target_tracker` (single-target association) and `target_filter`
(alpha-beta smoothing) implement the detector's frame-to-frame lock-on. The implemented detection and 3D-estimation code is in
`detection_postprocess` and `target_3d_estimator`.

## Environment

Use the repository environment script from the repository root:

```bash
cd "$EMBEDDED_WORKSPACE"
ROS_DISTRO=humble source scripts/setup_rosenv.sh
```

Use `ROS_DISTRO=humble` on an Ubuntu 22.04/Humble machine. The script sources
ROS, creates or activates `rosenv`, and installs the Python dependencies used by
the motor-control stack.

The vision runtime is C++. Its OpenCV, Eigen, `cv_bridge`, and ROS message
dependencies come from the system/ROS installation, not from `rosenv`. Installing
`opencv-python` inside `rosenv` does not change the OpenCV version linked into
`ball_detection_node`.

Build only the vision package with:

```bash
colcon build --packages-select humanoid_vision --symlink-install
source install/setup.bash
```

## Humble compatibility and headless camera check

The package supports both the Humble `cv_bridge.h` and Jazzy
`cv_bridge.hpp` headers through `perception/humanoid_vision/cv_bridge_compat.hpp`.
The bundled face model remains the pipeline test model.

Run the CPU face regression test after building:

```bash
colcon build --packages-select humanoid_vision --symlink-install --cmake-args -DBUILD_TESTING=ON
ctest --test-dir build/humanoid_vision --output-on-failure
```

Start a D435 with decoupled high-res color and native depth (`align_depth.enable:=false` avoids upsampling 640×480 depth to 1280×720/1920×1080 on CPU; pass `align_depth.enable:=true` only for legacy fallback):

```bash
source /opt/ros/jazzy/setup.bash
source install/setup.bash
ros2 launch realsense2_camera rs_launch.py \
  enable_color:=true enable_depth:=true align_depth.enable:=false \
  publish_tf:=true depth_module.emitter_enabled:=0 \
  rgb_camera.color_profile:=1280x720x30 \
  depth_module.depth_profile:=640x480x30
```

In a second sourced terminal, run detection without a display:

```bash
ros2 run humanoid_vision ball_detection_node --ros-args \
  -p show_image:=false -p use_cuda:=false
```

USB device access and ROS networking must be available to the process.
A restricted sandbox can fail to initialize the udev monitor even when the
camera is connected and usable from a host terminal.

The package requires OpenCV 4.5.x to match Humble's `cv_bridge`. On this
Jetson, Ubuntu 4.5.4 development/runtime packages are extracted under
`.deps/opencv45` (ignored by Git), while the system Jetson SDK stays installed.
CMake automatically selects this local SDK before loading `cv_bridge`.
To recreate it and rebuild:

```bash
bash scripts/setup_opencv45.sh
colcon build --packages-select humanoid_vision --symlink-install \
  --cmake-clean-cache --cmake-args -DBUILD_TESTING=ON
ctest --test-dir build/humanoid_vision --output-on-failure
```

## Required Camera Topics

By default (`align_depth:=false`), `ball_detection_node` reads native depth and
projects only the detection ROI into the color optical frame using depth/color
`CameraInfo` and the static TF `camera_color_optical_frame <- camera_depth_optical_frame`:

```text
/camera/camera/color/image_raw
/camera/camera/color/camera_info
/camera/camera/depth/image_rect_raw
/camera/camera/depth/camera_info
```

When `align_depth:=true` (legacy fallback), it subscribes to
`/camera/camera/aligned_depth_to_color/image_raw` and requires matching color/depth
pixel grids.

Check the streams before starting detection:

```bash
ros2 topic hz /camera/camera/color/image_raw
ros2 topic hz /camera/camera/depth/image_rect_raw

ros2 topic echo \
  /camera/camera/depth/image_rect_raw \
  --once --field header.frame_id
```

For a common D400-series configuration, 640 x 480 at 30 Hz is a useful target.
An observed detection rate near 13 Hz can be acceptable for an initial chase
test, but the raw camera rate and the detection-output rate must be measured
separately.

## Run the Current Test Node

```bash
ros2 run humanoid_vision ball_detection_node --ros-args \
  -p show_image:=true \
  -p use_cuda:=false
```

With `show_image:=true`, the window displays received frames even when no
face is detected. The terminal reports detection status every five seconds;
if no recent color frame arrives, it warns to check the camera driver.
Window display requires a graphical session; use `show_image:=false` over a
headless connection.

The node parameters are:

| Parameter | Default | Purpose |
| --- | --- | --- |
| `color_topic` | `/camera/camera/color/image_raw` | Color input |
| `align_depth` | `false` | `false`: native depth + TF extrinsic projection; `true`: legacy aligned depth |
| `depth_topic` | auto (`/camera/camera/depth/image_rect_raw` or aligned) | Depth input topic override |
| `camera_info_topic` | `/camera/camera/color/camera_info` | Color intrinsics |
| `depth_camera_info_topic` | `/camera/camera/depth/camera_info` | Native depth intrinsics |
| `roi_zoom_enable` / `roi_always_run` | `true` / `true` | Dual-pass 3D-prior / horizon ROI crop-and-zoom with class-aware NMS merge |
| `model_path` | Installed OpenCV 4.5 face ONNX model | Temporary detector |
| `input_width` | `640` | YOLO input width |
| `input_height` | `640` | YOLO input height |
| `confidence_threshold` | `0.25` | Detection threshold |
| `nms_threshold` | `0.45` | NMS overlap threshold |
| `use_cuda` | `true` on CUDA builds | TensorRT FP16 engine; false selects OpenCV CPU |
| `show_image` | `false` | Display the annotated frame |
| `target_class_id` | `-1` | Keep only this class; `-1` any (face model), `0` ball (td-perception) |
| `track_target` | `true` | Frame-to-frame lock-on; `false` selects each frame's best box unfiltered |
| `tracker.alpha` / `tracker.beta` | `0.5` / `0.1` | Alpha-beta position/velocity gains |
| `tracker.size_alpha` | `0.3` | Box-size smoothing gain |
| `tracker.gate_min_px` / `tracker.gate_size_factor` | `40` / `1.5` | Association radius `max(min, factor * box size)` around the prediction |
| `tracker.confirm_frames` | `2` | Consecutive matches before a new target is published |
| `tracker.max_coast_s` | `0.1` | Longest detection gap bridged by prediction |

With `track_target:=true` the node keeps one target: a new target starts from
the highest-confidence detection; afterwards only detections near the predicted
center update it, so a second ball or a one-frame false positive elsewhere is
ignored. The node publishes, stamped with the color image:

| Topic | Type | Content |
| --- | --- | --- |
| `/vision/target_center` | `geometry_msgs/msg/PointStamped` | Smoothed target center, pixels |
| `/vision/target_track` | `vision_msgs/msg/Detection2D` | Center and `size_x`/`size_y` px; `id` = track id; score 0 means predicted (not detected this frame) |
| `/vision/target_velocity` | `geometry_msgs/msg/Vector3Stamped` | Center velocity px/s in the image plane (includes head rotation) |
| `/vision/ball_3d_position` | `geometry_msgs/msg/PointStamped` | 3D point from aligned depth, only for measured frames |

`algorithm/test/test_target_tracker.cpp` (ctest `target_tracker`) checks the
association, smoothing, coasting, and hand-over rules without ROS or a camera.

The topic name describes the future ball interface even though the current
model detects faces.

Inspect the result with:

```bash
ros2 topic hz /vision/ball_3d_position
ros2 topic echo /vision/ball_3d_position
```

## Depth Estimation

Both the native RealSense overload and the ROS image overload use the median of
valid depth samples in a 7 x 7 window around the detection center. Invalid,
non-finite, and non-positive samples are excluded before `std::nth_element`
selects the median.

The ROS overload supports:

```text
16UC1: depth in millimetres, converted to metres
32FC1: depth already in metres
```

The deprojected point has camera optical-frame coordinates:

```text
X: right
Y: down
Z: forward
```

The published header is copied from the aligned depth image. A controller must
transform this `PointStamped` into `base_link` before using it for robot motion.

## Coordinate-Frame Check

ROS robot frames and camera optical frames use different axis conventions:

```text
camera optical: X right, Y down, Z forward
base_link:      X forward, Y left, Z up
```

A future moving head requires this connected TF tree:

```text
base_link
└── neck_yaw_link
    └── neck_pitch_link
        └── camera_link
            └── camera_color_optical_frame
```

For a fixed camera, a calibrated static transform is sufficient. For a moving
head, real yaw and pitch encoder feedback must drive the dynamic transforms.

## CUDA / TensorRT on Jetson

CUDA inference uses TensorRT 10 FP16 while ROS image conversion and
post-processing continue to use OpenCV 4.5. No CUDA OpenCV build is required.
A CUDA-enabled build defaults to `use_cuda:=true`. CPU-only builds default to
false. CUDA initialization or inference failures are reported; there is no
silent CPU fallback.

Build a device-specific engine and install it with:

```bash
bash scripts/build_vision_cuda.sh
```

The script uses the original ONNX model, TensorRT optimization level 0 for
a quick first build, and the installed `trtexec`. Set `TRT_OPTIMIZATION_LEVEL`
to request another builder level. It writes
`.deps/tensorrt/yolov8n-face-fp16.engine`, and installs it into the package's
model directory. Rebuild the engine after changing GPU, TensorRT version, or
model. CUDA runtime and TensorRT development packages must already be installed.
The backend accepts a fixed FP32 input `[1,3,640,640]` and FP32 YOLO output;
TensorRT uses FP16 internally.

It also accepts a uint8 input `[1,640,640,3]`: the letterboxed BGR image is
uploaded as is and normalized on the GPU, skipping `blobFromImage` on the CPU.
Prepend that preprocessing to a static-shape ONNX and build its engine with:

```bash
python3 scripts/make_u8_input_onnx.py model.onnx model-u8.onnx
trtexec --onnx=model-u8.onnx --fp16 --builderOptimizationLevel=3 \
  --saveEngine=.deps/tensorrt/model-u8-fp16.engine
```

On the Orin Nano Super (JP7, TensorRT 10.16) with the td-perception ball model
this gave the same detection as the FP32-input engine (class 0, confidence
0.828937, same box) and reduced detection time from 10.3 to 7.3 ms per frame.
TensorRT 10.16 failed an internal assertion at optimization level 0 for this
model; level 3 worked.

With the camera driver running, start the detector:

```bash
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 run humanoid_vision ball_detection_node --ros-args \
  -p use_cuda:=true -p show_image:=false
```

Use `show_image:=true` from a graphical desktop to display the preview.
Startup must report `backend: TensorRT CUDA FP16`. Every five seconds the
node reports processed FPS and detection time (including image preparation
and post-processing). Input subscriptions keep only the latest frame to
avoid accumulating old camera images.

For CPU fallback explicitly set `use_cuda:=false`; the default model path
then selects the OpenCV-compatible ONNX model. An explicit `model_path`
must point to an engine for CUDA or ONNX for CPU.

Run reference-image checks and a warm benchmark on the host:

```bash
build/humanoid_vision/test_yolo_face \
  .deps/tensorrt/yolov8n-face-fp16.engine \
  humanoid_universal/perception/humanoid_vision/algorithm/test/data/lena.jpg /tmp/face-cuda.jpg \
  --cuda --reference-face --benchmark
```

Validated on the Orin Nano Super with TensorRT 10.3 / CUDA 12.6:

- Reference face: CUDA confidence 0.833496, box `(212,186,144,203)`;
  CPU confidence 0.833417 with the same box.
- Warm reference-image CUDA detection: about 32 ms per frame, including
  preprocessing and post-processing (30 measured iterations).
- Live CUDA node: 14.6–14.9 FPS with approximately 30 ms detection time,
  using the existing 15 FPS camera input. Preview was disabled for this test.
- The formal workspace is `${EMBEDDED_WORKSPACE}`; source
  `/opt/ros/humble/setup.bash` and its `install/setup.bash` before launching.

Camera FPS caps live processing FPS regardless of GPU speed. The tested
USB 2 connection uses 640 x 480 at 15 FPS. Check the actual color topic rate;
use a USB 3 connection for reliable higher-resolution/higher-rate RGB-D.

## Model compatibility and verification

The default model is `yolov8n-face-lindevs-opencv45.onnx`. It retains the
original face weights and `[1, 5, 8400]` output, with fixed 640 x 640 input.
The original model is retained as the conversion source. To regenerate:

```bash
python3 -m pip install --target .deps/model-tools 'onnx==1.16.2' 'numpy<2'
PYTHONPATH=.deps/model-tools python3 scripts/convert_face_opencv45.py
```

The conversion changes Split inputs to opset-12 attributes, removes default
Reshape attributes, provides explicit Resize ROI tensors, expands stride
constants, and replaces constant-first subtraction with Neg plus Add.
These rewrites accommodate OpenCV 4.5's importer and broadcasting behavior.
The regression checks both confidence and box coordinates on the bundled
reference image, rather than merely checking that a face was found.

RGB/depth time synchronization and TF conversion are not implemented yet. The current model detects faces for pipeline testing;
the 3D output retains the future ball interface name.
