#!/usr/bin/env bash
# Launch the read-only real-time Cyber-HUD Web Bridge (keeps ROS_LOCALHOST_ONLY=1 intact).
# Usage:
#   ./scripts/cyber_hud/run_cyber_hud.sh [PORT] [ROS_DOMAIN_ID] [extra args...]
# Examples:
#   ./scripts/cyber_hud/run_cyber_hud.sh 8090 77 --sim-time
#   ./scripts/cyber_hud/run_cyber_hud.sh 8090 0
#   ./scripts/cyber_hud/run_cyber_hud.sh 8090 0 --replay /path/to/capture_dir
set -euo pipefail

PORT="${1:-8090}"
DOMAIN="${2:-0}"
shift $(( $# >= 2 ? 2 : $# )) || true

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"

cd "$REPO_ROOT"
set +u
source scripts/activate_rosenv.sh
set -u

export ROS_DOMAIN_ID="$DOMAIN"
export ROS_LOCALHOST_ONLY="${ROS_LOCALHOST_ONLY:-1}"
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_cyclonedds_cpp}"
export PYTHONUNBUFFERED=1

exec python3 "$SCRIPT_DIR/hud_web_bridge.py" --bind 0.0.0.0 --port "$PORT" "$@"
