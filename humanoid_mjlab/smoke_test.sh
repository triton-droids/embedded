#!/usr/bin/env bash
# Run every humanoid_mjlab entry point once, small and fast, to check the setup.
#
#   humanoid_mjlab/smoke_test.sh            # from the embedded repo root
#   DEVICE=cuda:0 humanoid_mjlab/smoke_test.sh
#
# Needs mjlab/.venv (see README "Setup"). Works on CPU (a Mac takes a few
# minutes, mostly kernel compilation on the first run). Trains each task for 2
# iterations with 16 envs and feeds those checkpoints to play, the navigation
# benchmark, the route follower and the diagnostics video, so the policies are
# untrained: this checks that everything runs, not that the robot walks.
# Outputs go to a temporary folder printed at the start; nothing in the repo changes.
set -euo pipefail

cd "$(dirname "$0")/.."
# mjlab's Python: $MJLAB_PYTHON in an Antioch session (set by antioch/Dockerfile),
# otherwise the checkout at the repository root.
PY=${MJLAB_PYTHON:-mjlab/.venv/bin/python}
[[ -x $PY ]] || { echo "No $PY: set up mjlab first (README, 'Setup')." >&2; exit 1; }
export PYTHONPATH=humanoid_mjlab/src
DEVICE=${DEVICE:-cpu}
OUT=$(mktemp -d "${TMPDIR:-/tmp}/humanoid_mjlab_smoke.XXXXXX")
LOG=$OUT/log.txt
echo "device $DEVICE, outputs in $OUT"

produces() {  # produces <file> <command...>: success = the file was written, whatever the exit code
    local file=$1; shift
    "$@" || true
    [[ -s $file ]]
}

serves() {  # serves <pattern> <seconds> <command...>: success = the pattern appears in the
    # output before the deadline (an interactive viewer that never exits); then stop it
    local pattern=$1 limit=$2; shift 2
    local out=$OUT/serve.log
    : >"$out"
    "$@" >"$out" 2>&1 &
    local pid=$! ok=1 i
    for ((i = 0; i < limit; i++)); do
        if grep -qE "$pattern" "$out"; then ok=0; break; fi
        kill -0 "$pid" 2>/dev/null || break
        sleep 1
    done
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    cat "$out"
    return $ok
}

step() {  # step <label> <command...>: run quietly, show the log tail on failure
    local label=$1; shift
    printf '%-44s' "$label"
    local start=$SECONDS
    if "$@" >>"$LOG" 2>&1; then
        echo "ok ($((SECONDS - start)) s)"
    else
        echo "FAILED"; tail -30 "$LOG"; exit 1
    fi
}

gpu_args=(--gpu-ids None)
[[ $DEVICE == cuda* ]] && gpu_args=()
train() {  # train <task>: 2 iterations, prints nothing; checkpoint under $OUT/logs
    MUJOCO_GL=disable $PY -m humanoid_mjlab.scripts.train "$1" --env.scene.num-envs 16 \
        --agent.max-iterations 2 --agent.save-interval 1 --agent.logger tensorboard \
        --log-root "$OUT/logs" "${gpu_args[@]}"
}
latest() { ls -t "$OUT"/logs/"$1"/*/model_*.pt | head -1; }

echo "-- unit tests and model checks"
step "unit tests"                       env MUJOCO_GL=disable $PY -m unittest discover -s humanoid_mjlab/tests
step "robot.model checkpoint"           env MUJOCO_GL=disable $PY -m humanoid_mjlab.robot.model
step "scripts.check_crouch"             env MUJOCO_GL=disable $PY -m humanoid_mjlab.scripts.check_crouch
step "scripts.stand --headless"         env MUJOCO_GL=disable $PY -m humanoid_mjlab.scripts.stand --headless
step "scripts.fit_crouch --knee-deg 38" env MUJOCO_GL=disable $PY -m humanoid_mjlab.scripts.fit_crouch --knee-deg 38
# A small get-up start pool in the temporary folder; every get-up step below uses it.
export GETUP_START_POOL=$OUT/getup_start_pool.pt
step "make_getup_start_pool (64 states)" $PY -m humanoid_mjlab.scripts.make_getup_start_pool \
    --size 64 --num-envs 32 --device "$DEVICE" --preview 4
step "scripts.check_getup"              env MUJOCO_GL=disable $PY -m humanoid_mjlab.scripts.check_getup --num-envs 8 --seconds 2 --device "$DEVICE"

echo "-- training (2 iterations each)"
step "train walk forward"               train Mjlab-Velocity-Flat-Humanoid
step "train navigation"                 train Mjlab-Velocity-Flat-Humanoid-Navigation
step "train get-up"                     train Mjlab-Getup-Flat-Humanoid
forward=$(latest humanoid_forward); nav=$(latest humanoid_navigation); getup=$(latest humanoid_getup)
for f in "$forward" "$nav" "$getup"; do
    [[ -f ${f%/*}/$(basename "${f%/*}").onnx ]] || { echo "missing ONNX export next to $f" >&2; exit 1; }
done

echo "-- evaluation with the checkpoints"
cat >"$OUT/map.json" <<'JSON'
{"bounds":[0,0,6,5],"obstacles":[[2.5,0,3.5,3]],"start":[1,1],"goal":[5,1]}
JSON
step "navigation.plan_path"             env MUJOCO_GL=disable $PY -m humanoid_mjlab.navigation.plan_path "$OUT/map.json" --clearance 0.5
step "evaluate_navigation benchmark"    env MUJOCO_GL=disable $PY -m humanoid_mjlab.scripts.evaluate_navigation benchmark \
    --checkpoint "$nav" --device "$DEVICE" --duration 2 --output "$OUT/benchmark.json"
# An untrained policy never reaches the goal, and navigate then exits non-zero by
# design; the check is that it runs and writes its result.
step "evaluate_navigation navigate (pd)" produces "$OUT/navigate.json" env MUJOCO_GL=disable $PY -m humanoid_mjlab.scripts.evaluate_navigation navigate "$OUT/map.json" \
    --clearance 0.5 --checkpoint "$nav" --device "$DEVICE" --duration 3 --follower pd --output "$OUT/navigate.json"
step "record_diagnostics (2 s video)"   $PY -m humanoid_mjlab.scripts.record_diagnostics \
    --checkpoint "$forward" --device "$DEVICE" --seconds 2 --settle 0.5 --output "$OUT/diag.mp4"
# play always ends in an interactive viewer. viser is a web viewer (no window needed):
# the check is that it loads the checkpoint and starts serving.
step "play get-up (viser viewer starts)"  serves "localhost:[0-9]+" 180 \
    $PY -m humanoid_mjlab.scripts.play Mjlab-Getup-Flat-Humanoid \
    --checkpoint-file "$getup" --device "$DEVICE" --num-envs 1 --viewer viser
echo "all steps passed; outputs in $OUT"
