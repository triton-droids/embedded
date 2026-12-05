#!/usr/bin/env bash
# Run Stage 1 obstacle benchmark matrix on Jetson Orin Nano 8 GB (inside humanoid_obstacle_bench:4.6-jp7).
# Captures tegrastats (RAM/CPU/GPU/VDD_IN) on the Jetson host around each clean container run.
set -euo pipefail

BENCH_ROOT="${BENCH_ROOT:-$HOME/obstacle_bench}"
IMAGE="${IMAGE:-humanoid_obstacle_bench:4.6-jp7}"
DOMAIN_ID="${ROS_DOMAIN_ID:-78}"
OUT_ROOT="${OUT_ROOT:-$BENCH_ROOT/out/stage1}"
mkdir -p "$OUT_ROOT" "$BENCH_ROOT/nv_cache"

# 10 s idle baseline on Jetson host before running any containers.
if [[ ! -f "$OUT_ROOT/idle_tegrastats.log" ]]; then
  echo "=== Recording 10s Jetson idle baseline ==="
  timeout 10 tegrastats --interval 200 > "$OUT_ROOT/idle_tegrastats.log" 2>&1 || true
fi

run_one() {
  local tag="$1" cfg="$2" bag="$3" depth="$4" pose="$5" bmask="$6"
  local rdir="$OUT_ROOT/$tag"
  mkdir -p "$rdir"
  cat > "$rdir/meta.json" <<EOF
{"tag":"$tag","config":"$cfg","scenario":"${bag%%_*}","depth":"$depth","pose":"$pose","ball_mask":"$bmask"}
EOF
  echo "=== [$tag] cfg=$cfg bag=$bag pose=$pose ball_mask=$bmask ==="
  docker rm -f bench_stage1_run >/dev/null 2>&1 || true

  tegrastats --interval 200 > "$rdir/tegrastats.log" 2>&1 &
  local tpid=$!

  docker run --rm --name bench_stage1_run --runtime nvidia \
    --network host --ipc host \
    -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=all \
    -e ROS_DOMAIN_ID="$DOMAIN_ID" -e ROS_LOCALHOST_ONLY=1 \
    -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
    -v "$BENCH_ROOT/scripts":/opt/bench:ro \
    -v "$BENCH_ROOT/bags":/bags:ro \
    -v "$BENCH_ROOT/assets":/bench_assets:rw \
    -v "$BENCH_ROOT/nv_cache":/root/.nv/ComputeCache:rw \
    -v "$rdir":/out:rw \
    --entrypoint /bin/bash "$IMAGE" -c "
      source /opt/ros/jazzy/setup.bash
      ros2 launch /opt/bench/bench_stage1.launch.py \
        config:=$cfg pose:=$pose ball_mask:=$bmask out_trace:=/out/trace.jsonl \
        engine_file_path:=/bench_assets/td-perception-fp16.engine \
        model_file_path:=/bench_assets/td-perception.onnx \
        > /out/stack.log 2>&1 &
      LPID=\$!
      # Wait for TensorRT/cuVSLAM/(nvblox CUDA JIT) warm-up before bag playback
      for i in \$(seq 120); do
        if grep -q 'Loaded node.*/yolov8_decoder' /out/stack.log && grep -q 'Loaded node.*/visual_slam_node' /out/stack.log; then
          if [[ '$cfg' == 'C2' || '$cfg' == 'C3' ]]; then
            grep -q 'Loaded node.*/nvblox_node' /out/stack.log && break
          else
            break
          fi
        fi
        sleep 2
      done
      sleep 5
      ros2 bag play /bags/$bag --clock --rate 1.0 --remap /tf_static:=/bag_tf_static_unused > /out/bag.log 2>&1
      sleep 2
      kill -TERM \$LPID 2>/dev/null || true
      for i in \$(seq 10); do
        kill -0 \$LPID 2>/dev/null || break
        sleep 0.5
      done
      kill -KILL \$LPID 2>/dev/null || true
      wait \$LPID 2>/dev/null || true
    "

  kill "$tpid" 2>/dev/null || true
  wait "$tpid" 2>/dev/null || true
  sleep 2
}

MODE="${1:-core}"
if [[ "$MODE" == "smoke" ]]; then
  run_one "smoke_C1" C1 B1_d435_passive d435_passive cuvslam true
  run_one "smoke_C3" C3 B1_d435_passive d435_passive cuvslam true
elif [[ "$MODE" == "ballmask_verify" ]]; then
  run_one "B1_pass_C1_vo_mask_v2" C1 B1_d435_passive d435_passive cuvslam true
  run_one "B2_pass_C1_vo_mask_v2" C1 B2_d435_passive d435_passive cuvslam true
elif [[ "$MODE" == "core" ]]; then
  # Primary matrix: B1 (dynamic/ghost/fallen+ball) & B2 (walking sway) on passive D435 + key ablations.
  # 1) B1 passive + cuVSLAM + ballmask: C0 vs C1(STVL) vs C2(nvblox static) vs C3(nvblox dynamic)
  run_one "B1_pass_C0_vo"        C0 B1_d435_passive d435_passive cuvslam true
  run_one "B1_pass_C1_vo_mask"   C1 B1_d435_passive d435_passive cuvslam true
  run_one "B1_pass_C2_vo_mask"   C2 B1_d435_passive d435_passive cuvslam true
  run_one "B1_pass_C3_vo_mask"   C3 B1_d435_passive d435_passive cuvslam true

  # 2) Ball-mask ablation (raw vs ballmask) on B1 passive
  run_one "B1_pass_C1_vo_raw"    C1 B1_d435_passive d435_passive cuvslam false
  run_one "B1_pass_C3_vo_raw"    C3 B1_d435_passive d435_passive cuvslam false

  # 3) Ideal depth & GT-pose ablation on B1 (separating depth holes & VO drift from mapper)
  run_one "B1_ideal_C1_gt_mask"  C1 B1_ideal        ideal        gt      true
  run_one "B1_ideal_C3_gt_mask"  C3 B1_ideal        ideal        gt      true
  run_one "B1_pass_C1_gt_mask"   C1 B1_d435_passive d435_passive gt      true
  run_one "B1_pass_C3_gt_mask"   C3 B1_d435_passive d435_passive gt      true

  # 4) B2 walking (gait sway + moving/standing/fallen) on passive D435 + cuVSLAM
  run_one "B2_pass_C0_vo"        C0 B2_d435_passive d435_passive cuvslam true
  run_one "B2_pass_C1_vo_mask"   C1 B2_d435_passive d435_passive cuvslam true
  run_one "B2_pass_C2_vo_mask"   C2 B2_d435_passive d435_passive cuvslam true
  run_one "B2_pass_C3_vo_mask"   C3 B2_d435_passive d435_passive cuvslam true
fi

python3 "$BENCH_ROOT/scripts/score.py" "$OUT_ROOT" --csv "$OUT_ROOT/summary.csv" | tee "$OUT_ROOT/summary.md"
