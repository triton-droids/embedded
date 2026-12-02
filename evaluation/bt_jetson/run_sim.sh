#!/usr/bin/env bash
# Test 1: full MuJoCo ball-chase stack with the behavior tree, in simulated time.
#   evaluation/bt_jetson/run_sim.sh <run_name> <wall_seconds> [ball_chase.launch.py args...]
# Writes results/sim/<run_name>/: summary.json (monitor), launch.log, pidstat.log,
# tegrastats.log, baseline_tegrastats.log, meta.txt.
set -o pipefail   # no -u: ROS setup scripts read unset variables
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
name="$1"; wall="$2"; shift 2
out="$repo/evaluation/bt_jetson/results/sim/$name"
rm -rf "$out"; mkdir -p "$out"
cd "$repo"
source scripts/activate_rosenv.sh || exit 1
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-187}" ROS_LOCALHOST_ONLY=1 MUJOCO_GL=egl
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="file://$(ros2 pkg prefix humanoid_sim)/share/humanoid_sim/config/cyclonedds_sim.xml"
pidstat_bin="$(command -v pidstat || echo "$HOME/bin/pidstat")"

{ echo "run=$name wall_s=$wall start=$(date -Is) host=$(hostname)"
  echo "args: $*"; echo "domain=$ROS_DOMAIN_ID rmw=$RMW_IMPLEMENTATION"
  uptime; free -m | head -2; } > "$out/meta.txt"

# 20 s idle baseline (what else is running on the Jetson).
timeout 20 tegrastats --interval 1000 --logfile "$out/baseline_tegrastats.log" >/dev/null 2>&1

setsid ros2 launch humanoid_ball_chase ball_chase.launch.py controller:=model_walk auto_start:=true \
  use_viewer:=false ros_domain_id:="$ROS_DOMAIN_ID" sim_time:=true use_bt:=true bt_web:=true \
  mode_manager:=true "$@" > "$out/launch.log" 2>&1 &
launch_pid=$!
tegrastats --interval 1000 --logfile "$out/tegrastats.log" >/dev/null 2>&1 &
teg_pid=$!
"$pidstat_bin" -u -r -h -l 2 > "$out/pidstat.log" 2>&1 &
pid_pid=$!
rec_pid=
if [[ -n "${RECORD_BAG:-}" ]]; then   # camera recording for the real-stack test (not a measured run)
  rm -rf "$RECORD_BAG"
  setsid ros2 bag record -o "$RECORD_BAG" --use-sim-time /camera/camera/color/image_raw \
    /camera/camera/aligned_depth_to_color/image_raw /camera/camera/color/camera_info \
    /tf /tf_static > "$out/record.log" 2>&1 &
  rec_pid=$!
fi

python3 "$repo/evaluation/bt_jetson/tools/system_monitor.py" --ros-args \
  -p duration_s:="$wall" -p use_sim_time:=true -p out:="$out/summary.json" > "$out/monitor.log" 2>&1

if [[ -n "$rec_pid" ]]; then   # let the recorder close the bag, then make sure it is gone
  kill -INT -- -"$rec_pid" 2>/dev/null
  for _ in $(seq 10); do kill -0 "$rec_pid" 2>/dev/null || break; sleep 1; done
  kill -TERM -- -"$rec_pid" 2>/dev/null; sleep 2; kill -KILL -- -"$rec_pid" 2>/dev/null
fi
echo "shutdown=$(date -Is)" >> "$out/meta.txt"
kill -INT -- -"$launch_pid" 2>/dev/null
for _ in $(seq 30); do kill -0 "$launch_pid" 2>/dev/null || break; sleep 1; done
kill -KILL -- -"$launch_pid" 2>/dev/null
kill "$teg_pid" "$pid_pid" 2>/dev/null
tegrastats --stop >/dev/null 2>&1
wait 2>/dev/null
echo "end=$(date -Is)" >> "$out/meta.txt"
grep -cE "process has died" "$out/launch.log" | sed 's/^/process_died_lines=/' >> "$out/meta.txt"
echo "done $out"
