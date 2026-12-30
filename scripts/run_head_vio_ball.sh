#!/usr/bin/env bash
# Unified Jetson launcher for the 2-DOF STS3215 + D435 + LSM6DSO active-vision VIO stack:
#   - realsense2_camera_node (split-rate RGB 60Hz + passive IR/Aligned Depth 30Hz, emitter=0)
#   - pico_head_bridge (STS3215 50Hz FK + LSM6DSO 100Hz IMU + 3D EKF + Causal DBN + Web UI :8765)
#   - vio_localizer + Docker cuVSLAM Stereo-Inertial VIO (imu_fusion:=true)
#   - ball_detection_node (TensorRT CUDA FP16, rotate_180:=true, /vision/scene_objects)
#   - vio_stream (HTTP MJPEG + telemetry streamer :8766 for scripts/vio_monitor_window.py)
#
# All knobs can be overridden via environment variables; see docs/HEAD_VIO_BALL_CHEATSHEET.md.
set -eo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

source /opt/ros/jazzy/setup.bash
source "$REPO_ROOT/install/setup.bash"
if [[ -f "$REPO_ROOT/scripts/dds_env.sh" ]]; then
  source "$REPO_ROOT/scripts/dds_env.sh"
fi

export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-20}"
export ISAAC_CONTAINER_NAME="${ISAAC_CONTAINER_NAME:-humanoid_cuvslam_live}"

PICO_PORT="${PICO_PORT:-/dev/ttyACM0}"
CAMERA_UPSIDE_DOWN="${CAMERA_UPSIDE_DOWN:-true}"
CAMERA_YAW="${CAMERA_YAW:--1.570796}"
HEAD_IMU_YAW="${HEAD_IMU_YAW:-1.570796}"
COLOR_PROFILE="${COLOR_PROFILE:-1280,720,30}"
INFRA_PROFILE="${INFRA_PROFILE:-640,480,30}"
ENABLE_DEPTH="${ENABLE_DEPTH:-true}"
ALIGN_DEPTH="${ALIGN_DEPTH:-false}"
IMU_FUSION="${IMU_FUSION:-true}"
ATTITUDE_SOURCE="${ATTITUDE_SOURCE:-vo}"
ENABLE_WEB_UI="${ENABLE_WEB_UI:-true}"
WEB_HOST="${WEB_HOST:-127.0.0.1}"
WEB_PORT="${WEB_PORT:-8765}"
ENABLE_STREAM="${ENABLE_STREAM:-true}"
STREAM_PORT="${STREAM_PORT:-8766}"
ENABLE_YOLO="${ENABLE_YOLO:-true}"
if [[ -z "${MODEL_PATH:-}" ]]; then
  if [[ "$CAMERA_UPSIDE_DOWN" == "true" ]]; then
    if [[ -f "$REPO_ROOT/.deps/tensorrt/td-perception-vio-u8-rot180-fp16.engine" ]]; then
      MODEL_PATH="$REPO_ROOT/.deps/tensorrt/td-perception-vio-u8-rot180-fp16.engine"
    elif [[ -f "$REPO_ROOT/.deps/tensorrt/td-perception-u8-rot180-fp16.engine" ]]; then
      MODEL_PATH="$REPO_ROOT/.deps/tensorrt/td-perception-u8-rot180-fp16.engine"
    else
      MODEL_PATH="$REPO_ROOT/.deps/tensorrt/td-perception-u8-fp16.engine"
    fi
  elif [[ -f "$REPO_ROOT/.deps/tensorrt/td-perception-vio-u8-fp16.engine" ]]; then
    MODEL_PATH="$REPO_ROOT/.deps/tensorrt/td-perception-vio-u8-fp16.engine"
  else
    MODEL_PATH="$REPO_ROOT/.deps/tensorrt/td-perception-u8-fp16.engine"
  fi
fi
CONFIDENCE_THRESHOLD="${CONFIDENCE_THRESHOLD:-0.45}"
if [[ -z "${ENGINE_ROTATES_180:-}" ]]; then
  if [[ "$MODEL_PATH" == *"rot180"* ]]; then
    ENGINE_ROTATES_180="true"
  else
    ENGINE_ROTATES_180="false"
  fi
fi
ROI_ZOOM_ENABLE="${ROI_ZOOM_ENABLE:-true}"
ROI_CROP_WIDTH="${ROI_CROP_WIDTH:-480}"
ROI_CROP_HEIGHT="${ROI_CROP_HEIGHT:-360}"
ROI_HORIZON_V_RATIO="${ROI_HORIZON_V_RATIO:-0.60}"
MAX_COAST_S="${MAX_COAST_S:-0.30}"
LOG_DIR="${LOG_DIR:-/tmp}"

cleanup() {
  docker rm -f "$ISAAC_CONTAINER_NAME" >/dev/null 2>&1 || true
  kill -INT ${P1:-} ${P2:-} ${P3:-} ${P4:-} 2>/dev/null || true
  sleep 1
  for pat in "[r]ealsense2_camera_node" "[p]ico_head_bridge" "[v]io_localizer" "[v]io_stream" "[b]all_detection_node"; do
    pkill -9 -f "$pat" 2>/dev/null || true
  done
}
trap cleanup EXIT INT TERM

echo "[run_head_vio_ball] Starting D435 + pico_head_bridge + vio_localizer (ROS_DOMAIN_ID=$ROS_DOMAIN_ID, attitude_source=$ATTITUDE_SOURCE)"
ros2 launch humanoid_localization vio_d435.launch.py   head_source:=pico pico_port:="$PICO_PORT"   attitude_source:="$ATTITUDE_SOURCE"   camera_upside_down:="$CAMERA_UPSIDE_DOWN"   camera_yaw:="$CAMERA_YAW" head_imu_yaw:="$HEAD_IMU_YAW"   enable_color:=true enable_depth:="$ENABLE_DEPTH" align_depth:="$ALIGN_DEPTH"   color_profile:="$COLOR_PROFILE" infra_profile:="$INFRA_PROFILE"   enable_web_ui:="$ENABLE_WEB_UI" web_host:="$WEB_HOST" web_port:="$WEB_PORT"   > "$LOG_DIR/vio_live_host.log" 2>&1 &
P1=$!

sleep 4

echo "[run_head_vio_ball] Starting Docker cuVSLAM (imu_fusion:=$IMU_FUSION, container=$ISAAC_CONTAINER_NAME)"
"$REPO_ROOT/scripts/run_cuvslam.sh" imu_fusion:="$IMU_FUSION"   > "$LOG_DIR/vio_live_slam.log" 2>&1 &
P2=$!

if [[ "$ENABLE_YOLO" == "true" ]]; then
  echo "[run_head_vio_ball] Starting ball_detection_node (model=$MODEL_PATH, conf=$CONFIDENCE_THRESHOLD, rotate_180=$CAMERA_UPSIDE_DOWN, gpu_rot180=$ENGINE_ROTATES_180, roi_zoom=$ROI_ZOOM_ENABLE)"
  ros2 run humanoid_vision ball_detection_node --ros-args \
    -p model_path:="$MODEL_PATH" \
    -p target_class_id:=0 \
    -p confidence_threshold:="$CONFIDENCE_THRESHOLD" \
    -p track_target:=true \
    -p rotate_180:="$CAMERA_UPSIDE_DOWN" \
    -p engine_rotates_180:="$ENGINE_ROTATES_180" \
    -p roi_zoom_enable:="$ROI_ZOOM_ENABLE" \
    -p roi_crop_width:="$ROI_CROP_WIDTH" \
    -p roi_crop_height:="$ROI_CROP_HEIGHT" \
    -p roi_horizon_v_ratio:="$ROI_HORIZON_V_RATIO" \
    -p align_depth:="$ALIGN_DEPTH" \
    -p tracker.max_coast_s:="$MAX_COAST_S" \
    -p show_image:=false \
    > "$LOG_DIR/vio_live_ball.log" 2>&1 &
  P3=$!
fi

if [[ "$ENABLE_STREAM" == "true" ]]; then
  echo "[run_head_vio_ball] Starting vio_stream on :$STREAM_PORT"
  ros2 run humanoid_localization vio_stream --ros-args -p port:="$STREAM_PORT"     > "$LOG_DIR/vio_live_stream.log" 2>&1 &
  P4=$!
fi

echo "[run_head_vio_ball] Ready! Web UI: http://${WEB_HOST}:${WEB_PORT}/ | Stream: http://127.0.0.1:${STREAM_PORT}/"
echo "[run_head_vio_ball] Logs: $LOG_DIR/vio_live_{host,slam,ball,stream}.log (Ctrl-C to stop cleanly)"
wait
