#!/usr/bin/env bash
# Watch a kick policy in a MuJoCo window (plain MuJoCo, booster/k1_walk.py --viewer).
# Type "vx vy wz" + Enter to walk (e.g. "1 0 0"), "k" to stop and kick (with the
# stance gate), "s" to stop, "q" to quit.
#
#   booster/view_kick.sh                      # policies/k1_kick.pt
#   booster/view_kick.sh <checkpoint.pt>      # another kick policy
#
# The policy's clip is read from the file (a training model_*.pt has none:
# set K1_KICK_CLIP then).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=mjlab/.venv/bin/python
if [[ "$(uname)" == "Darwin" ]]; then  # MuJoCo's window needs mjpython on macOS
    export DYLD_LIBRARY_PATH="$($PY -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))")"
    PY=mjlab/.venv/bin/mjpython
fi
PYTHONPATH=booster exec "$PY" booster/k1_walk.py --viewer --stance-gate --kick "${1:-booster/policies/k1_kick.pt}"
