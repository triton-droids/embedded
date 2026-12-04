#!/usr/bin/env bash
# One field-localization trial: Isaac perception (cuVSLAM + td-perception YOLO in one container),
# then the football sim on scene:=field with vio_localizer and field_localizer, the ball led
# around a route, and two evaluators (VIO in world, field_localizer in the field frame).
# Usage: [LEGS=40] [RECORD_S=0] field_trial.sh NAME EVAL_S [launch args]
# Env: REPO (checkout, default: this script's repository), RUNS (output root, default ~/field_runs),
#      ROS_DOMAIN_ID (default 61), LEAD_M / TURN_DEG (route shape),
#      WALL_S: wall-clock limit for the evaluators (default 4 x EVAL_S + 120: the sim runs at
#      ~0.3x real time and pauses after a fall); they are stopped with SIGINT and still write.
#      MIN_AVAIL_MB (default 1500): stop the trial when MemAvailable drops below it.
#      KIDNAP="WALL_S DX DY [DYAW]": after WALL_S wall seconds from the route start, make the
#      field estimate wrong by (DX, DY) in the field frame (/localization/global_reset {"dx":..}),
#      which is what a referee carrying the robot does to the filter. KIDNAP_MODE=teleport moves
#      the robot in the sim world instead (/sim/teleport); the walking controller plans in the
#      world frame and usually falls right after it.
set -u
name=$1; eval_s=$(printf "%.1f" "$2"); shift 2
R=${REPO:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)}
out=${RUNS:-~/field_runs}/$name; mkdir -p $out
if pgrep -f "[r]os2 launch humanoid_ball_chase" >/dev/null; then echo "Another ball-chase launch is running; stop it first" >&2; exit 1; fi
cd $R; export ROS_DISTRO=${ROS_DISTRO:-jazzy} ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-61}
docker rm -f humanoid_isaac_perception >/dev/null 2>&1
setsid scripts/run_isaac_perception.sh > $out/isaac.log 2>&1 < /dev/null &
for i in $(seq 120); do grep -q "Loaded node '/visual_slam_node'" $out/isaac.log && grep -q "Loaded node '/yolov8_decoder'" $out/isaac.log && break; sleep 2; done
set +u; source scripts/activate_rosenv.sh >/dev/null 2>&1; source install/setup.bash; set -u
export ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI=file://$R/install/humanoid_sim/share/humanoid_sim/config/cyclonedds_sim.xml
setsid nice -n 5 scripts/ball_chase_walk.sh scene:=field enable_vio:=true enable_field_loc:=true \
  vision_detector:=isaac vision_target_class:=0 "$@" > $out/sim.log 2>&1 < /dev/null &
sim=$!
for i in $(seq 150); do pgrep -f "[f]ield_localizer" >/dev/null && pgrep -f "[v]io_localizer" >/dev/null && break; sleep 1; done
# Field frame of scene:=field in the sim world: centre mark at (0, 2), field +x along world +y;
# base_link heading = floating_base heading + 90 deg.
wall=${WALL_S:-$(python3 -c "print(int(4 * $eval_s + 120))")}
timeout -s INT $wall ros2 run humanoid_localization localization_eval --ros-args -p use_sim_time:=true -p duration_s:=$eval_s -p csv:=$out/vio_errors.csv \
  > $out/vio_eval.json 2> $out/vio_eval.err &
ev1=$!
timeout -s INT $wall ros2 run humanoid_localization localization_eval --ros-args -p use_sim_time:=true -p duration_s:=$eval_s -p csv:=$out/field_errors.csv \
  -p estimate_type:=pose -p estimate_topic:=/localization/global_pose \
  -p truth_frame_y:=2.0 -p truth_frame_yaw:=1.5707963 -p truth_heading_offset:=1.5707963 \
  > $out/field_eval.json 2> $out/field_eval.err &
ev2=$!
ros2 topic echo /localization/global_status std_msgs/msg/String --field data > $out/global_status.log 2>/dev/null &
ros2 topic echo /localization/status std_msgs/msg/String --field data > $out/vio_status.log 2>/dev/null &
ros2 run humanoid_localization route_driver --ros-args -p use_sim_time:=true -p legs:=${LEGS:-40} \
  -p lead_m:=${LEAD_M:-1.0} -p turn_deg:=${TURN_DEG:-40.0} -p park_x:=0.0 -p park_y:=-3.2 > $out/route.log 2>&1 &
if [ -n "${KIDNAP:-}" ]; then
  read -r k_s k_dx k_dy k_dyaw <<< "$KIDNAP"
  if [ "${KIDNAP_MODE:-belief}" = teleport ]; then
    kcmd=(ros2 topic pub --once /sim/teleport std_msgs/msg/Float64MultiArray "{data: [$k_dx, $k_dy, ${k_dyaw:-0.0}]}")
  else
    kcmd=(ros2 topic pub --once /localization/global_reset std_msgs/msg/String \
          "{data: '{\"dx\": $k_dx, \"dy\": $k_dy, \"dyaw\": ${k_dyaw:-0.0}}'}")
  fi
  ( sleep $k_s; "${kcmd[@]}" > $out/kidnap.log 2>&1; date +%s.%N >> $out/kidnap.log ) &
fi
[ "${RECORD_S:-0}" != 0 ] && { python3 $R/evaluation/vio_isaac_trials/scripts/record_route.py $RECORD_S $out/record.npz > $out/record.log 2>&1 & }
( sleep 3; for p in $(pgrep -f "[r]oute_driver|[l]ocalization_eval|[r]ecord_route|[m]otor_web_node|[t]opic echo /localization"); do renice -n 19 -p $p >/dev/null; done ) &
( sleep 40; top -b -n 2 -d 5 -o %CPU | head -40 > $out/top.txt; free -m > $out/free.txt ) &
( while kill -0 $ev1 2>/dev/null || kill -0 $ev2 2>/dev/null; do
    avail=$(awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo)
    echo "$(date +%s) $avail" >> $out/mem.log
    if [ "$avail" -lt "${MIN_AVAIL_MB:-1500}" ]; then
      low=$(( ${low:-0} + 2 ))
      if [ $low -ge 20 ]; then   # sustained for 20 s (start-up dips while TensorRT loads are brief)
        echo "MemAvailable $avail MB for 20 s: stopping" >> $out/memguard.log
        pkill -INT -f "[l]ocalization_eval"; break
      fi
    else
      low=0
    fi
    sleep 2
  done ) &
( until grep -q "Physics paused" $out/sim.log 2>/dev/null; do kill -0 $ev1 2>/dev/null || exit 0; sleep 3; done
  sleep 5; pkill -INT -f "[l]ocalization_eval" ) &   # a fall pauses the sim clock: end the evaluation there
wait $ev1 $ev2
grep -E "Controller fault|Physics paused" $out/sim.log > $out/faults.log 2>/dev/null
pkill -f "[r]oute_driver|[t]opic echo /localization" 2>/dev/null
docker stop humanoid_isaac_perception > /dev/null 2>&1
kill -INT -$sim; sleep 15; kill -9 -$sim 2>/dev/null
echo done
