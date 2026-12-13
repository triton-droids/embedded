#!/usr/bin/env bash
# Real-robot Isaac ROS perception container (Jetson + physical RealSense D435):
#   realsense2_camera (D435, passive stereo infra1/2 + RGB + aligned depth, emitter off)
#   + cuVSLAM (stereo VO) + YOLO11n TensorRT (/isaac_yolo/detections)
#   + optional Nav2 STVL local costmap (with_stvl:=true)
# all inside one component_container_mt for NITROS zero-copy.
# Usage:
#   scripts/run_real_perception.sh check
#   scripts/run_real_perception.sh
#   scripts/run_real_perception.sh with_stvl:=true
#   scripts/run_real_perception.sh realsense_color_profile:=640x480x30 realsense_infra_profile:=640x480x30
set -euo pipefail
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
case "${1:-}" in
  check|build|-h|--help)
    exec "$repo_dir/scripts/run_cuvslam.sh" "$@"
    ;;
esac
# Reserve the last CPU core for the 50 Hz RL policy & cpp_control_node by default
# (e.g. 0-4 on 6-core Jetson Orin Nano, keeping core 5 free for `taskset -c 5`).
# Override with ISAAC_CPUSET=<list> or disable with ISAAC_CPUSET=all.
if [[ -z "${ISAAC_CPUSET+x}" ]]; then
  ncpus="$(nproc 2>/dev/null || echo 1)"
  if (( ncpus >= 2 )); then
    ISAAC_CPUSET="0-$((ncpus - 2))"
  else
    ISAAC_CPUSET=""
  fi
elif [[ "$ISAAC_CPUSET" == "all" || "$ISAAC_CPUSET" == "none" ]]; then
  ISAAC_CPUSET=""
fi
ISAAC_USB=1 \
ISAAC_CPUSET="$ISAAC_CPUSET" \
ISAAC_CONTAINER_NAME="${ISAAC_CONTAINER_NAME:-humanoid_real_perception}" \
ISAAC_LAUNCH=/workspaces/humanoid/perception/humanoid_ball_chase/launch/isaac_yolo.launch.py \
  exec "$repo_dir/scripts/run_cuvslam.sh" \
    enable_realsense:=true with_cuvslam:=true "$@"
