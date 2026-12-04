#!/usr/bin/env bash
# Test 2: the robot-side stack without MuJoCo, on real time, motors on vcan.
#   evaluation/bt_jetson/run_real.sh <run_name> <wall_seconds> <camera_bag> [ball_chase args...]
#
#   ball_chase.launch.py role:=robot   control, tracking policy, mode manager, safety + web,
#                                      ball-chase vision/world model, behavior tree, head tracker
#   robstride_can_node (real-port-from-sim, C++ CAN backend) on the vcan link
#   fake_robstride_motors (real-port-from-sim) answering as the 10 leg motors on that link
#   fake_imu        body/head IMU at rest + operator gantry release
#   camera_replay   D435 color/depth/CameraInfo replayed from a recording at 30 Hz
# test_operator.py enables the motors (the control service the Web console calls) and releases the gantry.
set -o pipefail   # no -u: ROS setup scripts read unset variables
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
name="$1"; wall="$2"; bag="$3"; shift 3
realport="${REALPORT_WS:-$HOME/bt-verify/realport}"
# The CAN package: control/ in this repository's layout, humanoid_control/ on the old hardware branch.
mch="$realport/control/motor_control_hybrid"; [[ -d "$mch" ]] || mch="$realport/humanoid_control/motor_control_hybrid"
vcan="${VCAN:-vcandiff}"
web_port="${WEB_PORT:-8091}"
out="$repo/evaluation/bt_jetson/results/real/$name"
tools="$repo/evaluation/bt_jetson/tools"
rm -rf "$out"; mkdir -p "$out"
cd "$repo"

[[ "$(ip -details -json link show "$vcan" | python3 -c 'import json,sys; print(json.load(sys.stdin)[0].get("linkinfo",{}).get("info_kind",""))')" == vcan ]] \
  || { echo "$vcan is not a vcan link; refusing" >&2; exit 2; }

source scripts/activate_rosenv.sh || exit 1
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-188}" ROS_LOCALHOST_ONLY=1
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="file://$(ros2 pkg prefix humanoid_sim)/share/humanoid_sim/config/cyclonedds_sim.xml"
pidstat_bin="$(command -v pidstat || echo "$HOME/bin/pidstat")"

# Temporary registry for the CAN backend: the tracked file stays hardware_verified: false.
python3 - "$mch/config/motors.yaml" "$out/motors_vcan.yaml" "$vcan" <<'EOF'
import sys, yaml
src, dst, link = sys.argv[1:4]
raw = yaml.safe_load(open(src))
p = raw['motor_control_node']['ros__parameters']
p['hardware_verified'] = True          # vcan copy only
p['default_can_interface'] = link
for m in p['motors'].values():
    m['can_interface'] = link
yaml.safe_dump(raw, open(dst, 'w'), sort_keys=False)   # motor order is the tracking contract
EOF

{ echo "run=$name wall_s=$wall start=$(date -Is) host=$(hostname) bag=$bag vcan=$vcan"
  echo "args: $*"; echo "domain=$ROS_DOMAIN_ID rmw=$RMW_IMPLEMENTATION"
  uptime; free -m | head -2; } > "$out/meta.txt"
[[ "${BASELINE_S:-20}" -gt 0 ]] && timeout "${BASELINE_S:-20}" tegrastats --interval 1000 --logfile "$out/baseline_tegrastats.log" >/dev/null 2>&1
# CPP_DIAG=1: cpp_control_node prints per-second command-age / control-loop-gap maxima (CPPDIAG lines).
[[ "${CPP_DIAG:-0}" == 1 ]] && export HUMANOID_CPP_DIAG=1

# PROFILE=1: CPU-weighted Python stack sampling (tools/pyprof) in the nodes named by
# PROFILE_MATCH; output in $out/profile, summary: tools/pyprof_report.py $out/profile.
if [[ "${PROFILE:-0}" == 1 ]]; then
  export PYTHONPATH="$tools/pyprof${PYTHONPATH:+:$PYTHONPATH}" BT_PROFILE_DIR="$out/profile"
  export BT_PROFILE_MATCH="${PROFILE_MATCH:-ball_chase_vision,mode_manager,safety_node,tracking_policy_node,task_bt_web_monitor}"
fi

pids=()
start() {  # start <log name> <command...>  (own process group)
  local log="$1"; shift
  setsid "$@" > "$out/$log.log" 2>&1 &
  pids+=($!)
}
# CPU_PIN=1: the launch's cpu_pinning:=true (control chain on 4,5, every other node on 0-3);
# the CAN backend started here joins the control chain, the test tools stay on 0-3.
tool_pin=(); ctl_pin=(); pin_args=()
if [[ "${CPU_PIN:-0}" == 1 ]]; then
  tool_pin=(taskset -c 0-3); ctl_pin=(taskset -c 4,5); pin_args=(cpu_pinning:=true)
fi
# System python3-can (apt); the simulation rosenv does not see system site-packages.
can_python="${CAN_PYTHON:-/usr/bin/python3}"
start fake_motors "${tool_pin[@]}" "$can_python" "$tools/fake_motors_runner.py" \
  "$mch/test" "$vcan" "$out/motors_vcan.yaml"
# RT=1: its CycloneDDS data threads at SCHED_FIFO 20 (its CAN TX priority), as
# sim.launch.py's dds_realtime does for cpp_control_node and the policy.
can_dds_uri="$CYCLONEDDS_URI"
if [[ "${RT:-0}" == 1 && "${DDS_RT:-1}" == 1 ]]; then
  dds_threads=""
  for t in recv dq.user tev; do
    dds_threads+="<Thread Name=\"$t\"><Scheduling><Class>realtime</Class><Priority>20</Priority></Scheduling></Thread>"
  done
  can_dds_uri+=",<CycloneDDS><Domain Id=\"any\"><Internal><MultipleReceiveThreads>false</MultipleReceiveThreads></Internal><Threads>$dds_threads</Threads></Domain></CycloneDDS>"
fi
# CAN_IN_LAUNCH=1: the launch starts the CAN backend itself (sim.launch.py
# role:=robot, from this workspace) with the same registry; CAN_BACKEND=python
# picks python_can_node (needs robstride-dynamics) instead of robstride_can_node.
can_args=()
if [[ "${CAN_IN_LAUNCH:-0}" == 1 ]]; then
  can_args=(can_backend:="${CAN_BACKEND:-cpp}" motor_config_file:="$out/motors_vcan.yaml" can_feedback_timeout_s:=0.3)
else
start robstride_can_node "${ctl_pin[@]}" env -i HOME="$HOME" PATH=/usr/bin:/bin ROS_DOMAIN_ID="$ROS_DOMAIN_ID" \
  ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION="$RMW_IMPLEMENTATION" CYCLONEDDS_URI="$can_dds_uri" \
  bash -c "source /opt/ros/jazzy/setup.bash && source '$realport/install/setup.bash' && \
    exec ros2 run motor_control_hybrid robstride_can_node --ros-args \
      -p motor_config_file:='$out/motors_vcan.yaml' -p command_timeout_s:=0.5 -p feedback_timeout_s:=0.3 \
      $([[ "${RT:-0}" == 1 ]] && echo '-p can_rt_enabled:=true') ${ROBSTRIDE_ARGS:-}"
fi
start fake_imu "${tool_pin[@]}" python3 "$tools/fake_imu.py"
imu_pid=$!
# ROBSTRIDE_ARGS='-p publish_rate_hz:=100.0': extra robstride_can_node parameters.
# NO_CAMERA=1: no camera input (vision idle), to separate its CPU load from the control chain.
[[ "${NO_CAMERA:-0}" == 1 ]] || start camera_replay "${tool_pin[@]}" python3 "$tools/camera_replay.py" --ros-args -p bag:="$bag" -p rate_hz:=30.0
sleep 3
# RT=1: the stack's own real-time options (policy SCHED_FIFO 15, cpp_control SCHED_RR 18,
# CAN backend RT threads); the emulated motors get SCHED_FIFO 35 below, standing in for
# motor firmware that does not share the host CPU.
# DDS_RT=0: keep the CycloneDDS threads on normal scheduling (dds_realtime:=false).
rt_args=()
[[ "${RT:-0}" == 1 ]] && rt_args=(realtime:=true)
[[ "${RT:-0}" == 1 && "${DDS_RT:-1}" == 0 ]] && rt_args+=(dds_realtime:=false)
start launch ros2 launch humanoid_ball_chase ball_chase.launch.py role:=robot sim_time:=false \
  controller:=policy auto_start:=false use_viewer:=false "${rt_args[@]}" \
  use_bt:=true bt_web:=true mode_manager:=true ros_domain_id:="$ROS_DOMAIN_ID" \
  web_port:="$web_port" bt_web_port:=8092 "${pin_args[@]}" "${can_args[@]}" "$@"

# PIN=1: control chain (policy, C++ scheduler, CAN backend, emulated motors) on cores 4-5,
# every other process of this run on cores 0-3 (all threads, applied as the PIDs appear).
if [[ "${PIN:-0}" == 1 ]]; then
  (
    for _ in $(seq 40); do
      for p in $(pgrep -f "bt-verify|ros2 launch|fake_motors_runner|camera_replay|fake_imu|test_operator"); do
        cmd=$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null)
        case "$cmd" in
          *tracking_policy_node*|*cpp_control_node*|*robstride_can_node*|*python_can_node*|*fake_motors_runner*) cores=4,5 ;;
          *) cores=0-3 ;;
        esac
        taskset -a -cp "$cores" "$p" >/dev/null 2>&1
      done
      sleep 0.5
    done
    for p in $(pgrep -f "tracking_policy_node|cpp_control_node|robstride_can_node|python_can_node|ball_chase_vision"); do
      echo "$(tr '\0' ' ' < /proc/$p/cmdline | cut -c1-90) -> $(taskset -cp $p 2>/dev/null)"
    done > "$out/affinity.txt"
  ) &
fi
# RT_CHRT=1 (first experiment): SCHED_FIFO applied from outside to every thread:
# policy 30, C++ scheduler 25. RT=1 and RT_CHRT=1 both give the emulated motors 35.
# FAKE_RT=1: only the emulated motors at 35 (motor firmware does not share the host
# CPU), the stack itself keeps its default scheduling.
if [[ "${RT:-0}" == 1 || "${RT_CHRT:-0}" == 1 || "${FAKE_RT:-0}" == 1 ]]; then
  (
    for _ in $(seq 40); do
      for p in $(pgrep -f "tracking_policy_node|cpp_control_node|fake_motors_runner"); do
        cmd=$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null)
        case "$cmd" in
          *fake_motors_runner*) prio=35 ;;
          *tracking_policy_node*) [[ "${RT_CHRT:-0}" == 1 ]] && prio=30 || continue ;;
          *cpp_control_node*) [[ "${RT_CHRT:-0}" == 1 ]] && prio=25 || continue ;;
          *) continue ;;
        esac
        for tid in $(ls /proc/$p/task 2>/dev/null); do chrt -f -p "$prio" "$tid" >/dev/null 2>&1; done
      done
      sleep 0.5
    done
    for p in $(pgrep -f "tracking_policy_node|cpp_control_node|fake_motors_runner|robstride_can_node|python_can_node"); do
      echo "== $(tr '\0' ' ' < /proc/$p/cmdline | cut -c1-90)"
      for tid in $(ls /proc/$p/task 2>/dev/null); do
        echo "  $(cat /proc/$p/task/$tid/comm 2>/dev/null): $(chrt -p $tid 2>/dev/null | tr '\n' ' ')"
      done
    done > "$out/sched.txt"
  ) &
fi
tegrastats --interval 1000 --logfile "$out/tegrastats.log" >/dev/null 2>&1 &
teg_pid=$!
"$pidstat_bin" -u -r -h -l 2 > "$out/pidstat.log" 2>&1 &
pid_pid=$!

# TRACE=1: per-message timing of joint_states / IMU / motor commands for the first 25 s.
[[ "${TRACE:-0}" == 1 ]] && start trace "${tool_pin[@]}" python3 "$tools/startup_trace.py" --ros-args \
  -p duration_s:=25.0 -p out:="$out/startup_trace.csv"
# OVERHEAD=1: from 25 s on, measure rclpy executor cost with empty callbacks (tools/executor_overhead.py).
[[ "${OVERHEAD:-0}" == 1 ]] && start overhead bash -c \
  "sleep 25; exec python3 '$tools/executor_overhead.py' --seconds 30 --out '$out/executor_overhead.json'"
# Operator: ENABLE all motors through the control service, then release the gantry.
# OPERATOR_ARGS: e.g. "-p wait_for_ready:=false -p verify_enable:=false" (the first rounds' operator).
# shellcheck disable=SC2086
start operator "${tool_pin[@]}" python3 "$tools/test_operator.py" ${OPERATOR_ARGS:+--ros-args $OPERATOR_ARGS}   # not operator.py: it would shadow the stdlib module

if [[ "${CPU_PIN:-0}" == 1 ]]; then  # record where every process of the run may run, once it is up
  ( sleep 30
    for p in $(pgrep -u "$USER" -f "ros2|python3|robstride|cpp_control|ball_chase|task_bt|track_node|safety|mode_manager|motor_web"); do
      echo "$(taskset -cp "$p" 2>/dev/null | sed 's/.*: //') $(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | cut -c1-110)"
    done | sort > "$out/affinity.txt" ) &
fi
# IMU_DROP_AT=<s> [IMU_DROP_S=<s>]: estop recovery check. At IMU_DROP_AT s the fake
# IMU stops (the supervisor trips on the IMU timeout), restarts IMU_DROP_S s later,
# and /safety/reset is called every 2 s until it succeeds or 20 s pass; each answer
# goes to reset.log. A reset blocked by a check that cannot recover while the
# motors are disabled (e.g. motor_feedback) shows up there.
if [[ -n "${IMU_DROP_AT:-}" ]]; then
  ( sleep "$IMU_DROP_AT"
    kill -INT -- -"$imu_pid" 2>/dev/null
    echo "imu stopped $(date +%s.%N)" > "$out/reset.log"
    sleep "${IMU_DROP_S:-5}"
    setsid "${tool_pin[@]}" python3 "$tools/fake_imu.py" > "$out/fake_imu2.log" 2>&1 &
    echo $! > "$out/fake_imu2.pid"
    echo "imu restarted $(date +%s.%N)" >> "$out/reset.log"
    sleep 3
    for _ in $(seq 10); do
      answer=$(timeout 10 ros2 service call /safety/reset std_srvs/srv/Trigger 2>&1 \
        | grep -o "success=[A-Za-z]*, message='[^']*'" | tail -1)
      echo "$(date +%s.%N) $answer" >> "$out/reset.log"
      [[ "$answer" == *"success=True"* ]] && break
      sleep 2
    done ) &
fi
"${tool_pin[@]}" python3 "$tools/system_monitor.py" --ros-args -p duration_s:="$wall" -p out:="$out/summary.json" \
  > "$out/monitor.log" 2>&1
curl -s "http://127.0.0.1:$web_port/api/status" > "$out/web_status_end.json" 2>/dev/null

[[ -f "$out/fake_imu2.pid" ]] && pids+=("$(cat "$out/fake_imu2.pid")")
for p in "${pids[@]}"; do kill -INT -- -"$p" 2>/dev/null; done
for _ in $(seq 30); do
  alive=0; for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null && alive=1; done
  [[ $alive == 0 ]] && break; sleep 1
done
for p in "${pids[@]}"; do kill -KILL -- -"$p" 2>/dev/null; done
kill "$teg_pid" "$pid_pid" 2>/dev/null
wait 2>/dev/null
echo "end=$(date -Is)" >> "$out/meta.txt"
echo "done $out"
