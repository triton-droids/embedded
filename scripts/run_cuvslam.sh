#!/usr/bin/env bash
# Isaac ROS 4.6 / JetPack 7.2.x stereo VO. See humanoid_localization/README.md.
set -euo pipefail
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
image=humanoid_cuvslam:4.6-jp7
mode=run
case "${1:-}" in
  check|build|run) mode="$1"; shift ;;
  -h|--help) echo "Usage: $0 [check|build|run] [ROS launch arguments...]"; exit 0 ;;
  *:=*|'') ;;
  *) echo "Usage: $0 [check|build|run] [ROS launch arguments...]" >&2; exit 2 ;;
esac
if [[ "$mode" != run && $# -gt 0 ]]; then
  echo "Launch arguments are only accepted in run mode." >&2
  exit 2
fi
# A new container cannot replace the host BSP, driver or firmware.
if [[ "$(uname -m)" != aarch64 ]] ||
   ! grep -Eq '^# R39 \(release\), REVISION: 2\.' /etc/nv_tegra_release 2>/dev/null; then
  echo "Requires Jetson with JetPack 7.2.x (L4T R39.2.x); host upgrade is required first." >&2
  exit 1
fi
if ! grep -qx 'VERSION_ID="24.04"' /etc/os-release; then
  echo "Requires the JetPack 7 Ubuntu 24.04 userspace." >&2
  exit 1
fi
if [[ "$mode" == check ]]; then
  echo "Host BSP and Ubuntu match the JetPack 7.2.x deployment target."
  exit 0
fi
command -v docker >/dev/null || { echo "Docker is required." >&2; exit 1; }
if [[ "$mode" == build ]]; then
  : "${ISAAC_ROS_BASE_IMAGE:?Set ISAAC_ROS_BASE_IMAGE to an Isaac ROS 4.6 JetPack 7.2 Jazzy development image; see README.md}"
  exec docker build --build-arg "BASE_IMAGE=$ISAAC_ROS_BASE_IMAGE" \
    -t "$image" -f "$repo_dir/humanoid_universal/perception/humanoid_localization/docker/Dockerfile.cuvslam" \
    "$repo_dir/humanoid_universal/perception/humanoid_localization/docker"
fi
docker image inspect "$image" >/dev/null 2>&1 || { echo "Run '$0 build' first" >&2; exit 1; }
# The launch files in the container expect the universal layer at /workspaces/humanoid.
[[ -d "$repo_dir/humanoid_universal/perception" ]] || {
  echo "Run 'git submodule update --init humanoid_universal' first" >&2; exit 1; }
localhost_only="${ROS_LOCALHOST_ONLY:-1}"
name="${ISAAC_CONTAINER_NAME:-humanoid_cuvslam}"
launch="${ISAAC_LAUNCH:-/workspaces/humanoid/perception/humanoid_ball_chase/launch/isaac_yolo.launch.py}"
cpuset=()
[[ -n "${ISAAC_CPUSET:-}" ]] && cpuset=(--cpuset-cpus "$ISAAC_CPUSET")
usb_args=()
if [[ "${ISAAC_USB:-0}" == 1 ]]; then
  # Mount /dev so V4L2 /dev/video* nodes stay visible even after a D435 USB reset,
  # while cgroup rules still restrict device access to USB (189) and V4L2 (81).
  usb_args=(-v /dev:/dev --device-cgroup-rule='c 189:* rmw' --device-cgroup-rule='c 81:* rmw')
  [[ -d /run/udev ]] && usb_args+=(-v /run/udev:/run/udev:ro)
fi
exec docker run --rm --name "$name" --runtime nvidia "${cpuset[@]}" "${usb_args[@]}" \
  --network host --ipc host --pid host \
  -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=all \
  -v "$repo_dir/humanoid_universal":/workspaces/humanoid:ro \
  -v "$repo_dir/config":/workspaces/humanoid/config:ro \
  -e ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}" -e ROS_LOCALHOST_ONLY="$localhost_only" \
  -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
  -e CYCLONEDDS_URI="file:///workspaces/humanoid/config/dds/cyclonedds_local.xml" \
  --entrypoint /bin/bash "$image" -c \
  'source /opt/ros/jazzy/setup.bash && exec ros2 launch "$@"' bash "$launch" "$@"
