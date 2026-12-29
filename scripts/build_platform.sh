#!/usr/bin/env bash
# Build only the universal layer and the selected robot platform's packages.
#
# Each platform target builds into its own isolated build/<target> and
# install/<target> directories by default so Triton and Booster artifacts never
# contaminate one another (use --shared to build into top-level build/install).
#
# Usage:
#   BOOSTER_ROS_DIR=<robocup-simulations>/booster/ros \
#   scripts/build_platform.sh booster             # Isolated build/booster + install/booster
#   scripts/build_platform.sh triton              # Isolated build/triton  + install/triton
#   scripts/build_platform.sh universal           # Isolated build/universal + install/universal
#   scripts/build_platform.sh all                 # Shared build/ + install/ (all packages)
#   scripts/build_platform.sh booster --sequential # Low-RAM Jetson (-j1 sequential executor)
#   scripts/build_platform.sh booster --shared    # Build into top-level build/ + install/
#   scripts/build_platform.sh booster --dry-run   # Print colcon command without executing
#   scripts/build_platform.sh booster -- --cmake-args -DCMAKE_BUILD_TYPE=Release
#
# Booster packages are discovered in ../robocup-simulations/booster/ros.
# Set BOOSTER_ROS_DIR to override this location.
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

usage() {
  cat <<'EOF'
Usage: scripts/build_platform.sh <universal|triton|booster|booster_k1|booster_t1|all> [options] [--] [colcon args...]

Targets:
  universal            Build only cross-platform universal packages (build/universal, install/universal)
  triton               Build universal + Triton platform packages (build/triton, install/triton)
  booster|booster_k1|booster_t1
                       Build universal + Booster platform packages (build/booster, install/booster);
                       auto-detects the sibling checkout unless BOOSTER_ROS_DIR is set
  all                  Build universal + all platforms (top-level build/, install/)

Options:
  --isolated           Use per-platform build/<target> and install/<target> (default for non-all targets)
  --shared             Build into shared top-level build/ and install/ directories
  --sequential         Use colcon --executor sequential --parallel-workers 1 (recommended for 7 GB Jetson)
  --dry-run            Print the exact colcon command without executing
EOF
}

if [[ $# -lt 1 || "$1" == "-h" || "$1" == "--help" ]]; then
  usage
  exit 0
fi

TARGET="$1"
shift

DRY_RUN=false
SHARED_MODE=false
SEQUENTIAL=false
EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=true
      shift
      ;;
    --isolated)
      SHARED_MODE=false
      shift
      ;;
    --shared)
      SHARED_MODE=true
      shift
      ;;
    --sequential)
      SEQUENTIAL=true
      shift
      ;;
    --)
      shift
      EXTRA_ARGS+=("$@")
      break
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

read_pkg_list() {
  local file="$1"
  if [[ ! -f "$file" ]]; then
    echo "ERROR: missing package manifest: $file" >&2
    exit 1
  fi
  grep -vE '^\s*(#|$)' "$file"
}

PKGS=()
UNIVERSAL_DIR="$REPO_ROOT/humanoid_universal"
if [[ ! -f "$UNIVERSAL_DIR/platforms/universal_packages.txt" ]]; then
  echo "ERROR: humanoid_universal submodule not initialized." >&2
  echo "       Run: git submodule update --init humanoid_universal" >&2
  exit 2
fi
BASE_PATHS=("$UNIVERSAL_DIR")
add_pkgs() {
  while IFS= read -r pkg; do
    [[ -n "$pkg" ]] && PKGS+=("$pkg")
  done < <(read_pkg_list "$1")
}

add_booster_pkgs() {
  local ros_dir="${BOOSTER_ROS_DIR:-$REPO_ROOT/../robocup-simulations/booster/ros}"
  if [[ ! -d "$ros_dir/booster_platform_adapter" ]]; then
    return 1
  fi
  if [[ -z "${BOOSTER_ROS_DIR:-}" ]]; then
    ros_dir="$(cd -- "$ros_dir" && pwd)"
  fi
  BASE_PATHS+=("$ros_dir")
  PKGS+=(booster_sdk_client booster_platform_adapter)
  if [[ "$TARGET" != booster_t1 && -d "$ros_dir/booster_k1_vision" ]]; then
    PKGS+=(booster_k1_vision)
  fi
}

ISOLATED_NAME=""
case "$TARGET" in
  universal)
    ISOLATED_NAME="universal"
    add_pkgs "$UNIVERSAL_DIR/platforms/universal_packages.txt"
    ;;
  triton)
    ISOLATED_NAME="triton"
    add_pkgs "$UNIVERSAL_DIR/platforms/universal_packages.txt"
    add_pkgs "$REPO_ROOT/platforms/triton/packages.txt"
    ;;
  booster|booster_k1|booster_t1)
    ISOLATED_NAME="booster"
    add_pkgs "$UNIVERSAL_DIR/platforms/universal_packages.txt"
    if ! add_booster_pkgs; then
      echo "ERROR: booster_platform_adapter not found in the sibling robocup-simulations checkout." >&2
      echo "       Check BOOSTER_ROS_DIR=<robocup-simulations>/booster/ros and rerun." >&2
      exit 2
    fi
    ;;
  all)
    SHARED_MODE=true
    add_pkgs "$UNIVERSAL_DIR/platforms/universal_packages.txt"
    for manifest in "$REPO_ROOT"/platforms/*/packages.txt; do
      [[ -f "$manifest" ]] && add_pkgs "$manifest"
    done
    add_booster_pkgs || true
    ;;
  *)
    echo "ERROR: unknown target '$TARGET'" >&2
    usage >&2
    exit 2
    ;;
esac

CMD=(colcon build --symlink-install)
if [[ ${#BASE_PATHS[@]} -gt 0 ]]; then
  CMD+=(--base-paths "$REPO_ROOT" "${BASE_PATHS[@]}")
fi
INSTALL_BASE="install"
if [[ "$SHARED_MODE" == "false" && -n "$ISOLATED_NAME" ]]; then
  INSTALL_BASE="install/${ISOLATED_NAME}"
  CMD+=(--build-base "build/${ISOLATED_NAME}" --install-base "$INSTALL_BASE")
fi
if [[ "$SEQUENTIAL" == "true" ]]; then
  CMD+=(--executor sequential --parallel-workers 1)
fi
CMD+=(--packages-select "${PKGS[@]}")
if [[ "$SEQUENTIAL" == "true" ]]; then
  # Cap per-package C++ compile jobs and default to Release for 7 GB Jetson boards.
  HAS_BUILD_TYPE=false
  for arg in "${EXTRA_ARGS[@]}"; do
    [[ "$arg" == *"CMAKE_BUILD_TYPE"* ]] && HAS_BUILD_TYPE=true
  done
  if [[ "$HAS_BUILD_TYPE" == "false" ]]; then
    CMD+=(--cmake-args -DCMAKE_BUILD_TYPE=Release)
  fi
fi
CMD+=("${EXTRA_ARGS[@]}")

if [[ "$DRY_RUN" == "true" ]]; then
  if [[ "$SEQUENTIAL" == "true" ]]; then
    printf 'MAKEFLAGS=-j1 CMAKE_BUILD_PARALLEL_LEVEL=1 %s\n' "${CMD[*]}"
  else
    printf '%s\n' "${CMD[*]}"
  fi
  exit 0
fi

cd "$REPO_ROOT"
if [[ "$SEQUENTIAL" == "true" ]]; then
  MAKEFLAGS=-j1 CMAKE_BUILD_PARALLEL_LEVEL=1 "${CMD[@]}"
else
  "${CMD[@]}"
fi
echo ""
echo "Build complete (${TARGET}). Source this isolated environment with:"
echo "  source ${REPO_ROOT}/${INSTALL_BASE}/setup.bash"
