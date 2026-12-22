# YOLO11n Dual-Head Multi-Task Perception Design (Detection + Field/Line Semantic Segmentation)

Date: 2026-12-21  
Status: Approved (Claude Opus review incorporated; ready for implementation)  
Target Platform: NVIDIA Jetson Orin Nano Super 8 GB (JetPack 7 / CUDA 13 / TensorRT 10 / ROS 2 Jazzy), CUDA GPU training host (e.g. RTX 4060 8 GB), and CPU CI/dev hosts (OpenCV 4.6)

---

## 1. Intent & Why

Our RoboCup Humanoid perception stack runs a single-output `YOLO11n` detection engine (`td-perception-vio-u8-rot180-fp16.engine`, `[1, 11, 8400]`, 7 classes: `ball`, `goalpost`, `robot`, `L/T/X-inter`, `penalty`) alongside stereo-inertial `cuVSLAM` on Jetson Orin Nano Super.

Two concrete field gaps exist today:
1. **No field-line segmentation producer for global localization**: `perception/humanoid_localization/humanoid_localization/mcl.py` has `FieldMcl.line_points_loglik()`, but `field_node.py` only consumes discrete intersection/goalpost boxes. When no L/T/X corner is visible (mid-field, touchline dribbling), MCL receives zero global updates.
2. **No field-boundary filtering for off-field clutter/balls**: Off-field balls/false positives (sidelines, spectators, elevated benches) should be suppressed via the segmented field boundary rather than relying solely on detector background bias.

Running a separate segmentation network contends with `cuVSLAM` and dual-pass ROI YOLO on Jetson's 8 GB shared GPU/RAM. Attaching a lightweight semantic segmentation head onto the **same shared YOLO11n backbone** targets `<= +4 ms` end-to-end p99 per frame (measured with Pass-1 + Pass-2 + cuVSLAM running concurrently) while preserving `td-perception-vio` 7-class detection quality.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals (v1 Scope)
- **Single-backbone dual-head architecture with true stride-4 P2 skip**:
  - `output0` (`FP32 [1, 11, 8400]`): identical 7-class `Detect` output contract as existing `td-perception*.onnx` engines.
  - `output1` (`FP32 [1, 3, 160, 160]`): 3-class post-Softmax semantic segmentation probabilities at true stride-4 (`160×160` for `640×640` input) combining frozen backbone **layer-2 P2 (`C3k2`, stride 4, 64 ch)** with neck P3/P4/P5:
    - `0`: `background` (off-field / robot / obstacle / sky / walls)
    - `1`: `field` (green soccer turf)
    - `2`: `line` (white field lines & center circle on turf, effective localization range `line_max_range_m = 3.5 m`)
- **Weight restoration from local `td-perception-vio.onnx` (no `.pt` needed)**:
  - Vendor the proven `restore()` mechanism from `triton-droids/td_perception/scripts/finetune_small_ball.py` into `tools/dual_head_seg/restore_onnx.py` and pin `ultralytics==8.4.192`.
  - Crucially, `td-perception-vio.onnx` retains COCO's 80-channel intermediate `cv3` width and replaces only each `cv3` branch's final `1×1` conv (`80 → 7`). Therefore restoration creates `DetectionModel('yolo11n.yaml')`, replaces `head.cv3[*][-1]` to `7` channels, fuses BN, loads all ONNX initializers (`strict=True`), and runs a **mandatory** ONNX Runtime FP32 parity check on real imagery (`box: rtol=1e-4, atol=1e-2`; `cls: atol=1e-4`).
  - **v1 Stage-1 training**: Freeze the entire restored backbone + neck + Detect head (Stage-1 training forward pass does **not** invoke Detect); train only the lightweight P2+FPN seg head with weighted CE + Soft Dice loss computed at 640 resolution (or 4×4 line max-pool labels) with letterbox pad masked via `ignore_index=255`.
  - **Detection regression gate**: ONNX FP32 `output0` parity within `rtol=1e-4` (box) / `atol=1e-4` (cls) is **mandatory**, plus on-Jetson TRT FP16 engine-level detection replay comparison (box IoU, far-ball recall, score distribution) against `td-perception-vio-u8-rot180-fp16.engine`.
- **Zero regression on existing Detect-only engines**: `TensorRtInference`, `YoloDetector`, and `ball_detection_node` auto-detect 1-output (`Detect`) vs 2-output (`Detect + Seg`) engines/ONNX models at load time.
- **Pass-2 ROI efficiency & field-filter integrity**:
  - Apply `field_filter` **after** `merge_detections_nms` on the final Pass-1 + Pass-2 detections (before updating `last_ball_raw_center_`), so Pass-2 ROI cannot bypass field filtering or self-lock onto off-field balls.
  - Support optional `roi_model_path` parameter (default empty = reuse primary engine): in Stage-1 (where Detect weights are identical), Pass-2 can load the existing pure-Detect `td-perception-vio-u8-rot180-fp16.engine` so seg head compute is paid only once per frame (note: in v2 Stage-2 unfrozen backbone, `roi_model_path` must be left empty).
- **Single-engine landmarks + seg wiring into `field_localizer`**:
  - `ball_detection_node` publishes `/vision/field_landmarks` (`Detection2DArray`, classes `1, 3, 4, 5, 6` in raw optical pixels) **before** `filter_target()` strips non-ball classes, and `/vision/field_seg_mask` (`sensor_msgs/Image`, `mono8`, rotated back to **raw optical coordinates** when `rotate_180==true`, throttled to `seg_publish_hz`).
  - `field_localizer` (`field_node.py`) changes detections subscription QoS to **`BEST_EFFORT`** (fixing the existing RELIABLE/BEST_EFFORT incompatibility with `ball_detection_node`, while staying compatible with RELIABLE Isaac publishers), adds `detections_in_network_coords`, and runs **independent, timestamp-compensated sequential updates** for landmarks and seg masks (never mixing stale mask timestamps with landmark TF).
  - Fix `mcl.py` line-point likelihood math, tempering, `last_observations` preservation, and evidence/injection isolation.

### Non-Goals (Deferred to v2 / Out of Scope)
- **Stage-2 joint fine-tuning** (2A alternating Det+Seg multi-task batches or 2B frozen-teacher KD) and **Stage-3 venue hard-example mining**: deferred to v2 after evaluating Stage-1 field mIoU.
- Instance segmentation (`YOLO11n-seg`).
- Extending the separate Isaac ROS container (`isaac_yolo.launch.py`) `TensorRTNode` in v1.
- Adding C++ `onnxruntime` to `humanoid_vision`.
- Modifying safety watchdogs, motor controllers, or `cuVSLAM`.

### Anti-Goals (Failure Modes to Prevent)
- Breaking existing 1-output `td-perception*.engine` or `yolov8n-face` CPU tests.
- End-to-end Pass-1 + Pass-2 p99 latency regression `> +4 ms/frame` on Jetson Orin Nano Super with `cuVSLAM` active.
- Coordinate mismatch when `rotate_180:=true` (ceiling-projected rays or inverted overlays).
- White walls / baseboards / whiteboards entering `mcl.line_points_loglik()` (prevented by two-sided green-turf sandwich check + below-boundary gating).
- Line-only MCL updates wiping `last_observations` (causing uniform-field injection) or locking onto parallel lines and falsely reporting `'tracking'`.

---

## 3. Constraints

- **Hardware & Runtime**: Jetson Orin Nano Super 8 GB (TensorRT 10.x, CUDA 13.x, OpenCV 4.6, ROS 2 Jazzy). CPU-only builds (`HUMANOID_VISION_HAS_TENSORRT` off) compile and pass all `ctest` suites via OpenCV 4.6 DNN.
- **OpenCV 4.6 DNN constraint**: OpenCV 4.6 cannot parse YOLO11n's attention `Split` op; CPU `ctest` verifies dual-output decoding using a Conv-only `--smoke-dummy-cpu` ONNX, while real YOLO11n dual-head models run on TensorRT 10 (Jetson) and ONNX Runtime (Python).
- **Upside-down D435 orientation contract**:
  - `extract_field_boundary()` and `filter_detections_by_field()` operate in **upright inference space** (`y=0` horizon, `y=H-1` ground).
  - Before publishing `/vision/field_seg_mask` under `camera_color_optical_frame`, `ball_detection_node` rotates `seg_mask` 180° back into **raw optical coordinates** whenever `rotate_180 == true`, matching `to_raw_coords()`, `CameraInfo.k`, TF `level_from_cam`, and `vio_stream`.
  - Shared `LetterboxResult` carries `pad_left`, `pad_right`, `pad_top`, `pad_bottom` (fixing `detection_postprocess.cpp`'s odd-padding offset under `gpu_rot` as well). `pad_right`/`pad_bottom` swap applies **only** when `rotate_180 && engine_rotates_180`.
- **No custom ROS 2 messages**: Standard `sensor_msgs/msg/Image` (`mono8`) and `vision_msgs/msg/Detection2DArray`.
- **Portable across repos**: No `platform_interfaces` dependencies inside `humanoid_vision_algorithm` or `humanoid_localization`.

---

## 4. Approaches Considered

1. **Approach A — Shared-Backbone YOLO11n Dual-Head (`Detect` + Lightweight P2-Skip FPN Semantic Seg, restored from `td-perception-vio.onnx`) [Selected]**
   - True stride-4 P2 skip + P3/P4/P5 FPN (~0.08M–0.12M extra params, ~0.35–0.40 GMAC, ~+1.2–2.6 ms FP16 for two passes or ~+0.6–1.3 ms with `roi_model_path`). Preserves `td-perception-vio` Detect head in Stage 1; requires ~15–30 min GPU training on a CUDA workstation with field/line masks.
2. **Approach B — Port Pre-trained Bit-Bots YOEO (YOLOv4-tiny Backbone)**
   - Immediate pre-trained seg, but older backbone, mismatched classes, and loses `td-perception-vio` recall on our ball/D435 domain.
3. **Approach C — Separate Segmentation Model or HSV-only Field Mask**
   - Separate GPU model contends with `cuVSLAM` + dual-pass ROI; HSV-only is brittle under mixed/backlit lighting.

User selected **Approach A**.

---

## 5. Architecture & Component Design

### 5.1 Dual-Head Model & ONNX Contract

```
Input: images_bgr_u8 [1, 640, 640, 3] (uint8, via make_u8_input_onnx.py [--rotate-180])
       or images [1, 3, 640, 640] (FP32 NCHW, raw export)
           │
           ▼
   YOLO11n Backbone + Neck (restored from td-perception-vio.onnx; frozen in v1 Stage-1)
      ├── P3 (80×80), P4 (40×40), P5 (20×20) ──► YOLO11n Detect Head ──► output0: FP32 [1, 11, 8400]
      └── P2 (backbone layer 2, 160×160, 64ch) + P3/P4/P5 ──► P2-FPN Seg Head:
            - P3/P4/P5 1×1 lateral (→ 64 ch) + Bilinear(align_corners=False) upsample to 80×80 + sum
            - 3×3 Conv-BN-SiLU (64 → 32 ch) @ 80×80 + Bilinear(align_corners=False) ×2 to 160×160
            - P2 1×1 lateral (64 → 32 ch) @ 160×160 + sum with upsampled FPN
            - Depthwise-separable 3×3 Conv-BN-SiLU (32 ch) @ 160×160
            - 1×1 Conv (32 → 3) @ 160×160 + Softmax(dim=1)
            ──► output1: FP32 [1, 3, 160, 160]
```

- **Shape-based TensorRT output identification**:
  - 3D FP32 `[1, C, A]` (`C >= 5`, `C < A`) → Detection output (`output0`).
  - 4D FP32 `[1, S, H_s, W_s]` (`S >= 2`, `H_s >= 32`, `W_s >= 32`) → Optional Segmentation output (`output1`).
  - 2 IO tensors → Detect-only; 3 IO tensors → Dual-head (`has_segmentation() == true`).

### 5.2 C++ Inference & Post-Processing (`perception/humanoid_vision`)

1. **`TensorRtInference`** (`tensorrt_inference.hpp` / `tensorrt_inference.cpp`):
   - Support 2 or 3 IO tensors; allocate reusable `DeviceBuffer seg_output` and pinned host output (`cudaHostAlloc`) when a 4D seg tensor exists (and for det output).
   - Keep `cv::Mat forward(const cv::Mat &input)` backward-compatible.
   - Add `bool has_segmentation() const;` and `ForwardOutputs forward_all(const cv::Mat &input, bool copy_segmentation = true);`.

2. **`FieldSegmentation`** (`algorithm/include/humanoid_vision/field_segmentation.hpp` & `algorithm/src/field_segmentation.cpp`, pure OpenCV/C++):
   - **`decode_seg_mask(const cv::Mat &seg_probs, const LetterboxResult &lb, const SegDecodeConfig &cfg, int orig_w, int orig_h, bool gpu_rotated_180)`**:
     - Derives stride dynamically from `lb.input_h / H_s` (validating integer divisibility).
     - Uses `lb.pad_right`/`lb.pad_bottom` when `gpu_rotated_180 == true`, else `lb.pad_left`/`lb.pad_top`.
     - If pads are exact multiples of stride (e.g., `1280×720` → `pad_y=140 = 35×4`), slices directly; for non-aligned pads (e.g., `848×480` or odd dimensions), uses exact affine sampling `s = (raw * scale + pad) / stride - 0.5` into fixed output grid `ceil(orig_w * scale / stride) × ceil(orig_h * scale / stride)`.
     - Class assignment per pixel:
       - `2` (`line`) if `p_line >= cfg.line_threshold && p_line >= p_bg`
       - else `1` (`field`) if `(p_field + p_line) >= p_bg && p_field >= cfg.field_threshold` (or union rule `(p_field + p_line) >= std::max(p_bg, cfg.field_threshold)` so soft far-field grass+line mix never collapses to `bg`!)
       - else `0` (`bg`).
   - **`extract_field_boundary(const cv::Mat &upright_seg_mask, float min_area_ratio = 0.02F)`**:
     - Binary mask `field_or_line = (mask > 0)`; morphological closing then opening to bridge robot legs / thin gaps and drop noise specks.
     - Keeps **all** connected components that touch the bottom band (bottom 15% rows) with area `>= min_comp_pixels`, so a robot/referee leg splitting the turf vertically does not drop half the field.
     - Computes per-column upper envelope `top_y[col]` (`-1` if no valid field pixel in that column → **per-column fail-open**) smoothed with a 1D median filter (resists single green-chair attachments far better than a global convex hull).
     - Sets `valid = false` if total kept field area `< min_area_ratio * mask.total()`.
   - **`filter_detections_by_field(const std::vector<Detection2D> &upright_dets, const FieldBoundary &boundary, int orig_w, int orig_h, float base_margin_px, bool is_roi_source = false)`**:
     - Dynamic vertical margin in raw pixels: `margin = std::max(base_margin_px, box.height * (is_roi_source ? 1.5F : 1.0F)) + mask_row_raw_px` (where `mask_row_raw_px = orig_h / static_cast<float>(mask_h)`).
     - Filters ground-bound classes (`0=ball, 3/4/5=L/T/X, 6=penalty`) whose bottom-center `(cx, y2)` is above `boundary_y_raw[col] - margin`, failing open on columns with `top_y[col] < 0`. Leaves `goalpost` (1) and `robot` (2) unfiltered.

3. **`YoloDetector`** (`detection_postprocess.hpp` / `detection_postprocess.cpp`):
   - Extend `LetterboxResult` with `pad_right`, `pad_bottom`, `input_w`, `input_h`. Fix `detect()` box unpadding to use `pad_right`/`pad_bottom` when `gpu_rotated_180` is true (backward-compatible default `false`).
   - Add `bool has_segmentation() const;` and `DetectAndSegResult detect_with_seg(const cv::Mat &bgr_image, const SegDecodeConfig &seg_cfg, bool gpu_rotated_180 = false, bool decode_seg = true);`.
   - CPU OpenCV DNN selects 3D vs 4D outputs by `dims` from `net_.forward(outputs, out_names)`.

4. **`BallDetectionNode`** (`src/ball_detection_node.cpp`):
   - New ROS parameters:
     - `roi_model_path` (string, default `""` = reuse primary detector; when non-empty, loads a second Detect-only `YoloDetector` for Pass-2 ROI so seg head compute runs only once per frame).
     - `seg_mask_topic` (default `"/vision/field_seg_mask"`), `landmarks_topic` (default `"/vision/field_landmarks"`), `seg_publish_hz` (default `15.0`).
     - `seg_field_threshold` (default `0.45`), `seg_line_threshold` (default `0.40`).
     - `field_filter_enable` (default `false`), `field_filter_margin_px` (default `24.0`), `field_filter_min_area_ratio` (default `0.02`).
   - **Exact Pass-1 + Pass-2 execution order**:
     1. Pass 1: `detect_with_seg(infer_img, seg_cfg, gpu_rotated_180=gpu_rot, decode_seg=detector_->has_segmentation())` → upright `pass1_dets` + upright `seg_mask`.
     2. Extract `FieldBoundary` from upright `seg_mask` (if non-empty).
     3. Filter upright `pass1_dets` for landmarks (`1, 3, 4, 5, 6`) if `field_filter_enable`, convert to raw coords, and publish `/vision/field_landmarks` (`SensorDataQoS`, **before** `filter_target()` strips non-ball classes!) and `/vision/scene_objects`.
     4. Publish `/vision/field_seg_mask` (throttled to `seg_publish_hz`): rotate upright `seg_mask` by 180° when `rotate_180_` is true so published `mono8` mask is in **raw optical coordinates** matching `message->header.frame_id`.
     5. Run `filter_target()` on Pass-1 detections (`target_class_id_`).
     6. Pass 2 (ROI zoom): run via `roi_detector_ ? roi_detector_ : detector_` (`decode_seg = false`), map ROI detections to raw, merge via `merge_detections_nms`.
     7. **Post-merge field filter**: If `field_filter_enable` and `boundary.valid`, convert merged raw ball detections to upright (180° involution if `rotate_180_`), filter via `filter_detections_by_field` (with relaxed ROI margin for Pass-2 detections), and convert survivors back to raw **before** updating `last_ball_raw_center_` and publishing `/vision/ball_detections` & `/vision/target_track`.

### 5.3 Global Localization Wiring & MCL Fixes (`perception/humanoid_localization`)

1. **`mcl.py` fixes**:
   - **Distance-dependent $\sigma$ and explicit tempering $\beta$**:
     - `line_points_loglik(points_level, sigmas=None)` accepts per-point $\sigma_i = \max(\sigma_{\text{base}}, \frac{d_i^2 + H^2}{H} \sigma_{\text{ang}})$ (falling back to `cfg.line_point_sigma` if omitted).
     - Applies explicit tempering weight $\beta = \min(\text{len}(pts), \text{eff\_obs}) / \text{len}(pts)$ with `line_eff_obs = 3.0` (so correlated pixels on one line count as ~3 effective observations, not 10 independent ones).
     - Returns both per-particle log-likelihood and line-explained fraction `line_explained_frac` (fraction of points within `2 * sigma_i` of the best particle's field lines).
   - **Preserve `last_observations` & isolate `w_slow/w_fast`/injection**:
     - When `observations` is empty (line-only update): do **NOT** overwrite `self.last_observations`! Keep the most recent landmark observations (and their timestamp) for `sensor_reset_poses()`.
     - Update `w_slow` / `w_fast` **only** on landmark updates (never mixing line-only likelihood scales into `w_fast / w_slow`).
     - Line-only updates contribute to status/diagnostics (`line_match_rate`) without triggering uniform `injection_fraction()` or inflating `ev_total` against landmark mismatch kidnap detection.
     - Require recent landmark evidence (`ev_total >= min_evidence` and recent landmark age within `landmark_tracking_timeout_s`) for `estimate().status == 'tracking'` so pure line updates cannot falsely report `'tracking'` after snapping onto a parallel line.

2. **`feature_projection.py`**:
   - Add `extract_line_points_from_seg_mask(mask, k, level_from_cam, ground_z, orig_w, orig_h, max_points=48, line_max_range_m=3.5, sandwich_radius=2, config=None) -> tuple[np.ndarray, np.ndarray]`:
     - **Two-sided green-turf sandwich filter**: Keep `mask == 2` (`line`) pixels only if along at least one of the 4 axes (horizontal, vertical, or ±45° diagonal) *both* `+r` and `-r` (for some `r in 1..sandwich_radius`) are labeled `1` (`field`) — rejecting white walls, baseboards, and boards that have turf on only one side!
     - Filter out any pixels above the extracted field boundary (when upright orientation is known or via the sandwich check).
     - Map raw mask pixel `(mx, my)` to raw optical `(u, v) = ((mx + 0.5) * orig_w / mask_w, (my + 0.5) * orig_h / mask_h)` and intersect with ground plane `ground_z` via `level_from_cam`, discarding points outside `[min_range_m, line_max_range_m]` (default `3.5 m`).
     - **Ground-space grid subsampling** (e.g., `0.15 m` voxel grid, capped at `max_points=48`) so samples distribute evenly across distance rather than clumping near the robot's feet.
     - Computes per-point range uncertainty `sigma_i = max(0.08, (d^2 + H^2) / H * sigma_ang)` and returns `(points_xy [K, 2], sigmas [K])`.

3. **`field_node.py` (`FieldLocalizer`)**:
   - **QoS fix**: Subscribe to `detections_topic` with `QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)` (compatible with both `BEST_EFFORT` `ball_detection_node` and `RELIABLE` Isaac ROS publishers).
   - New parameters: `detections_in_network_coords` (bool, default `true`), `seg_mask_topic` (default `"/vision/field_seg_mask"`), `use_line_seg` (default `true`), `max_line_points` (default `48`), `line_max_range_m` (default `3.5`).
   - **Independent sequential timestamp-compensated updates** (no stale combined update):
     - `_on_detections`: uses detection `header.stamp` → TF + interpolated odom → `mcl.update(observations, dt=dt)`.
     - `_on_seg_mask`: uses mask `header.stamp` → TF + interpolated odom → `extract_line_points_from_seg_mask(...)` → latency-compensates `then → now` → `mcl.update([], line_points=pts, line_sigmas=sigmas, dt=dt)`.
   - Add linear yaw/position interpolation in `_odom_at(stamp_s)` to reduce heading lag on line projection during fast head/body turns.
   - Report `line_updates`, `last_line_points`, and `line_match_rate` in `/localization/global_status`.

### 5.4 PyTorch Training & ONNX Export Tooling (`tools/dual_head_seg/`)

- `tools/dual_head_seg/requirements.txt`: pins `ultralytics==8.4.192`, `onnx`, `onnxruntime`, `torch`, `numpy`, `opencv-python-headless`.
- `tools/dual_head_seg/restore_onnx.py`:
  - Vendored `restore_yolo11n_from_onnx(onnx_path, verify_image=None)` creating `DetectionModel('yolo11n.yaml')`, replacing `head.cv3[*][-1]` (`80 → 7`), calling `fuse()`, loading ONNX initializers (`strict=True`), and enforcing **mandatory** ONNX Runtime FP32 parity check (`box: rtol=1e-4, atol=1e-2`, `cls: atol=1e-4`) on real image input (never random noise alone).
- `tools/dual_head_seg/model.py`:
  - `P2FPNSegHead(c2=64, c3=64, c4=128, c5=256, fpn_dim=64, out_dim=32, num_classes=3)`: true stride-4 P2 skip + depthwise-separable 3×3 + `1×1 → 3` logits (`align_corners=False` everywhere).
  - `YOLO11nDualHead`: hooks backbone layer 2 (`P2`) and neck `(P3, P4, P5)`.
    - `forward_seg_only(x)`: Stage-1 training path — runs frozen backbone/neck under `torch.no_grad()` (never invokes `Detect` head!), returns raw `seg_logits [B, 3, 160, 160]`.
    - `forward(x)`: eval/export path (`Detect.export = True`) — returns `(det_out [B, 11, 8400], Softmax(seg_logits) [B, 3, 160, 160])`.
- `tools/dual_head_seg/dataset.py` & `tools/dual_head_seg/convert_masks.py`:
  - Canonical format: paired `images/*.{jpg,png}` + single-channel `uint8` `masks/*.png` (`0=bg, 1=field, 2=line, 255=ignore`).
  - Letterbox transform matches deployment (`114` RGB pad, `255` mask `ignore_index`).
  - `convert_masks.py` converts TORSO-21 COCO/JSON polygons and RGB color-coded PNG masks (Bit-Bots YOEO palette or custom JSON map) to canonical `0/1/2` PNGs.
- `tools/dual_head_seg/train.py` (v1 Stage-1):
  - Freezes restored backbone + neck + Detect (`eval()` + `requires_grad_(False)`), trains `P2FPNSegHead` with Weighted CE (`[0.5, 1.0, 5.0]`, `ignore_index=255`) + Soft Dice loss computed at **640×640** (`F.interpolate(logits, size=(640, 640), mode='bilinear', align_corners=False)` so 1–2 px thin lines are never lost to nearest downsampling!).
- `tools/dual_head_seg/export_onnx.py`:
  - Production export: static `opset=17` ONNX, mandatory `output0` parity check vs `td-perception-vio.onnx`, optional wrap via `scripts/make_u8_input_onnx.py [--rotate-180]`.
  - `--smoke-dummy-cpu`: tiny Conv-only dual-output ONNX (`[1, 11, 8400]` + `[1, 3, 160, 160]`) parseable by OpenCV 4.6 DNN for `ctest`.
  - `--smoke-dummy-trt`: real `YOLO11nDualHead` (restored `td-perception-vio.onnx` + untrained `P2FPNSegHead`, wrapped `--rotate-180`) for Jetson `trtexec --fp16` benchmark & replay parity test.

---

## 6. Verification Plan

1. **C++ Unit Tests (`ctest` in `humanoid_vision`)**:
   - `test_field_segmentation.cpp`:
     - `decode_seg_mask` unpadding for 16:9 (`1280×720`), 4:3 (`640×480`), and non-aligned/odd dimensions (`848×480`), both `gpu_rotated_180=false` and `true`.
     - `extract_field_boundary` with split turf (robot leg bisecting bottom), elevated green chair clutter, roll ±15° tilted horizon, and fail-open below `min_area_ratio`.
     - `filter_detections_by_field` dynamic margin keeping touchline balls and rejecting off-field clutter (including Pass-2 ROI source).
     - End-to-end `YoloDetector::detect_with_seg()` via OpenCV 4.6 DNN on `--smoke-dummy-cpu` ONNX.
   - Existing `yolo_face_cpu`, `target_tracker`, `depth_and_roi` tests continue to pass.
2. **Python Unit Tests (`pytest` in `humanoid_localization` + `tools/dual_head_seg/tests/`)**:
   - `test_mcl.py` + `test_line_segmentation_mcl.py`:
     - Distance-dependent $\sigma_i$, tempered `line_points_loglik`, `w_slow/w_fast` immunity across mixed landmark+line updates, `last_observations` preserved across line-only updates, `'tracking'` requires recent landmark evidence.
     - `extract_line_points_from_seg_mask` two-sided sandwich test (rejects wall baseboards, keeps turf-bordered lines), ground-space uniform subsampling, raw 180°-rotated TF projection, and `_odom_at` yaw interpolation.
   - `tools/dual_head_seg/tests/`: `convert_masks.py`, `P2FPNSegHead` shape & `ignore_index=255` loss, `make_u8_input_onnx.py --rotate-180` dual-output preservation, and `restore_yolo11n_from_onnx` parity test (when torch/ultralytics available).
3. **Jetson TensorRT FP16 Hardware Verification (when Jetson is online)**:
   - Stop live stack before running `trtexec --fp16` on `--smoke-dummy-trt` (single-task build).
   - Measure **Pass-1 + Pass-2 end-to-end `detection ms/frame` p50 & p99** with `cuVSLAM` running concurrently + `tegrastats` GPU utilization (compare single engine vs `roi_model_path` if p99 delta `> +4 ms`).
   - Run real-frame detection replay comparison (old vs dual-head FP16 engine) and ORT FP32 vs TRT FP16 `output1` max-abs diff check.

---

## 7. Decisions Left to the Builder

- Exact internal helper decomposition inside `field_segmentation.cpp` and `restore_onnx.py`.
- Morphological kernel sizes (e.g., 3×3 vs 5×5) provided clutter/split-turf tests pass.
- Optional `vio_stream` / `vio_monitor_window.py` mask overlay (zero cost when `/vision/field_seg_mask` has no publisher).
- AdamW LR / cosine scheduler defaults in `tools/dual_head_seg/train.py` (with CLI overrides exposed).
