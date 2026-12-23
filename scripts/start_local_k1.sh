#!/usr/bin/env bash
# Local workstation compute + Cyber-HUD launcher for physical Booster K1 (ROSNet offload).
#
# Architecture:
#   K1 (10.42.0.137) runs ONLY lightweight C++ k1_rosnet_relay -> DOMAIN 42 (Wi-Fi).
#   Local workstation runs:
#     1) ONE single-peer bridge (k1_local_bridge.py): DOMAIN 42 (Wi-Fi) -> DOMAIN 0 (LOCALHOST),
#        decompressing JPEG->RGB8 and aligning all timestamps to local clock.
#        Zero local topics leak back over Wi-Fi!
#     2) All heavy compute (YOLO ball detection, MCL, BehaviorTree, Safety, Cyber-HUD)
#        strictly on LOCALHOST (DOMAIN 0), with ZERO motor commands (dry_run=true).
#
# Usage:
#   ./scripts/start_local_k1.sh dry [--no-video]     # Full dry-run compute stack + Cyber-HUD
#   ./scripts/start_local_k1.sh vision [--no-video]  # Ball YOLO perception + Cyber-HUD
#   ./scripts/start_local_k1.sh hud [--no-video]     # Read-only Cyber-HUD only
#   ./scripts/start_local_k1.sh stop                 # Stop all local K1 compute/HUD processes
#   ./scripts/start_local_k1.sh status               # Check local processes & HUD API

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
LOG_DIR="/tmp/triton_local_k1_logs"
mkdir -p "$LOG_DIR"

MODE="${1:-dry}"
shift || true

NO_VIDEO_FLAG=""
FOREGROUND=0
K1_IP="${K1_IP:-10.42.0.137}"
K1_DOMAIN="${K1_ROS_DOMAIN:-42}"
LOCAL_DOMAIN="${LOCAL_ROS_DOMAIN:-0}"
HUD_PORT="${HUD_PORT:-8090}"

for arg in "$@"; do
  case "$arg" in
    --no-video) NO_VIDEO_FLAG="--no-video" ;;
    --video) NO_VIDEO_FLAG="" ;;
    --foreground) FOREGROUND=1 ;;
  esac
done

stop_all() {
  pkill -f "k1_local_bridge.py" 2>/dev/null || true
  pkill -f "k1_local_decompress.py" 2>/dev/null || true
  pkill -f "hud_web_bridge.py" 2>/dev/null || true
  pkill -f "profile:=booster_k1_dry_run" 2>/dev/null || true
  pkill -f "ball_chase_vision" 2>/dev/null || true
  pkill -f "booster_adapter_node" 2>/dev/null || true
  pkill -f "field_localizer" 2>/dev/null || true
  pkill -f "task_bt_node" 2>/dev/null || true
  pkill -f "safety_node" 2>/dev/null || true
  pkill -f "safety_diagnostics_node" 2>/dev/null || true
  pkill -f "gaze_tracker_node" 2>/dev/null || true
  pkill -f "action_mux_node" 2>/dev/null || true
  pkill -f "bt_web_monitor" 2>/dev/null || true
  sleep 1
  echo "[start_local_k1] Stopped local K1 compute & HUD processes."
}

setup_base_env() {
  set +u
  source /opt/ros/jazzy/setup.bash
  source "$REPO_DIR/install/booster/setup.bash"
  set -u
  export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
  export OMP_NUM_THREADS=2
  if ! python3 -c "import onnxruntime" 2>/dev/null; then
    local extra_sp="/home/rcli/Github/Humanoid_ros2_simulation/rosenv/lib/python3.12/site-packages"
    if [ -d "$extra_sp" ]; then
      export PYTHONPATH="$extra_sp:${PYTHONPATH:-}"
    fi
  fi
}

case "$MODE" in
  stop)
    stop_all
    exit 0
    ;;
  status)
    echo "=== Local K1 Compute Processes ==="
    ps -eo pid,pcpu,pmem,comm,args | grep -E "[k]1_local_bridge|[h]ud_web_bridge|[b]all_chase_vision|[b]ooster_adapter|[f]ield_localizer|[t]ask_bt_node|[s]afety_node" || echo "(none)"
    echo "=== Local HUD API ==="
    curl -s --max-time 3 "http://127.0.0.1:${HUD_PORT}/api/state" | python3 -c "
import sys, json
d = json.load(sys.stdin)
bs = d.get('ball_status') or {}
wm = bs.get('world_model') or {}
print('topic_hz   :', d.get('topic_hz'))
print('rgb_jpeg_kb:', round(len(d.get('rgb_b64') or '') * 3 / 4 / 1024, 1))
print('estop      :', d.get('estop'), 'safety:', (d.get('safety') or {}).get('message'))
print('mcl_pose   :', d.get('gt_odom'))
print('bt         :', {k: (d.get('bt') or {}).get(k) for k in ('active_node','high_level_state','ball_state','robot_mode','tick_us')})
print('perception :', bs.get('perception'), bs.get('perception_detail'))
print('world_model:', wm.get('status'), 'chase:', wm.get('chase'), 'pos:', wm.get('position'), 'conf:', wm.get('confidence'))
print('ball_3d    :', d.get('ball_3d'), 'target_center:', d.get('target_center'))
" 2>/dev/null || echo "(HUD not responding)"
    exit 0
    ;;
  hud|vision|dry)
    ;;
  *)
    echo "Usage: $0 {dry|vision|hud|stop|status} [--no-video] [--foreground]"
    exit 1
    ;;
esac

stop_all
setup_base_env

# 1. Single-peer Wi-Fi bridge: K1 DOMAIN 42 -> Local DOMAIN 0 (ONLY process talking to K1!)
BRIDGE_EXTRA_ARGS=""
if [ "$MODE" != "dry" ]; then
  BRIDGE_EXTRA_ARGS="--publish-odom-tf"
fi
echo "[start_local_k1] Starting single-peer K1 bridge (K1=${K1_IP} DOMAIN=${K1_DOMAIN} -> local DOMAIN=${LOCAL_DOMAIN})..."
ROS_DOMAIN_ID="$K1_DOMAIN" \
ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET \
ROS_STATIC_PEERS="$K1_IP" \
nohup python3 "$REPO_DIR/scripts/k1_local_bridge.py" \
  --in-domain "$K1_DOMAIN" --out-domain "$LOCAL_DOMAIN" $BRIDGE_EXTRA_ARGS \
  > "$LOG_DIR/bridge.log" 2>&1 < /dev/null &

# 2. All local compute + Cyber-HUD strictly on LOCALHOST (DOMAIN 0) — zero Wi-Fi traffic!
export ROS_DOMAIN_ID="$LOCAL_DOMAIN"
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
unset ROS_STATIC_PEERS || true

sleep 1

if [ "$MODE" = "dry" ]; then
  echo "[start_local_k1] Launching full Booster K1 dry-run stack on LOCALHOST (ZERO motor commands)..."
  nohup ros2 launch "$REPO_DIR/launch/run.launch.py" \
    profile:=booster_k1_dry_run \
    localhost_only:=1 \
    avoidance:=off \
    enable_field_loc:=true \
    bt_web:=true \
    vision_device:=cpu \
    vision_restamp_image:=false \
    > "$LOG_DIR/stack.log" 2>&1 < /dev/null &
elif [ "$MODE" = "vision" ]; then
  echo "[start_local_k1] Launching local ball_chase_vision (YOLO11 CPU) on LOCALHOST..."
  nohup ros2 run humanoid_ball_chase ball_chase_vision --ros-args \
    -p detector:=football_yolo \
    -p device:=cpu \
    -p require_depth:=false \
    -p restamp_image_to_local_clock:=false \
    -p rgb_topic:=/boostercamera/head/raw/rgb \
    -p camera_info_topic:=/boostercamera/head/raw/rgb/camera_info \
    -p depth_topic:=/boostercamera/head/depth \
    -p depth_camera_info_topic:=/boostercamera/head/depth/camera_info \
    -p target_timeout_s:=2.0 \
    -p ball_diameter_m:=0.19 \
    -p ball_radius:=0.095 \
    > "$LOG_DIR/vision.log" 2>&1 < /dev/null &
fi

echo "[start_local_k1] Starting local Cyber-HUD on http://127.0.0.1:${HUD_PORT}/ ${NO_VIDEO_FLAG}..."
nohup python3 "$REPO_DIR/scripts/cyber_hud/hud_web_bridge.py" \
  --bind 127.0.0.1 --port "$HUD_PORT" --hz 15 --jpeg-quality 95 --rgb-max-width 0 $NO_VIDEO_FLAG \
  > "$LOG_DIR/hud.log" 2>&1 < /dev/null &

sleep 2
echo "[start_local_k1] Started mode=${MODE}."
echo "  Cyber-HUD : http://127.0.0.1:${HUD_PORT}/"
if [ "$MODE" = "dry" ]; then
  echo "  BT Monitor: http://127.0.0.1:8082/"
fi
echo "  Logs      : ${LOG_DIR}/"

if [ "$FOREGROUND" -eq 1 ]; then
  trap 'stop_all; exit 0' INT TERM
  wait
fi
