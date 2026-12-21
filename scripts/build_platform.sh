#!/usr/bin/env bash
# Build only the universal layer and the selected robot platform's packages.
#
# Usage:
#   scripts/build_platform.sh universal          # Universal packages only
#   scripts/build_platform.sh booster            # Universal + Booster K1/T1 (skips Triton CAN/URDF)
#   scripts/build_platform.sh triton             # Universal + Triton (skips Booster)
#   scripts/build_platform.sh all                # All workspace packages
#   scripts/build_platform.sh booster --dry-run  # Print colcon command without executing
#   scripts/build_platform.sh booster -- --build-base /tmp/b --install-base /tmp/i
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

usage() {
  cat <<'EOF'
Usage: scripts/build_platform.sh <universal|triton|booster|booster_k1|booster_t1|all> [--dry-run] [--] [colcon args...]

Targets:
  universal            Build only cross-platform universal packages
  triton               Build universal + Triton platform packages
  booster|booster_k1|booster_t1
                       Build universal + Booster platform packages (no Triton CAN/URDF)
  all                  Build universal + all platforms
EOF
}

if [[ $# -lt 1 || "$1" == "-h" || "$1" == "--help" ]]; then
  usage
  exit 0
fi

TARGET="$1"
shift

DRY_RUN=false
EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=true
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
add_pkgs() {
  while IFS= read -r pkg; do
    [[ -n "$pkg" ]] && PKGS+=("$pkg")
  done < <(read_pkg_list "$1")
}

case "$TARGET" in
  universal)
    add_pkgs "$REPO_ROOT/platforms/universal_packages.txt"
    ;;
  triton)
    add_pkgs "$REPO_ROOT/platforms/universal_packages.txt"
    add_pkgs "$REPO_ROOT/platforms/triton/packages.txt"
    ;;
  booster|booster_k1|booster_t1)
    add_pkgs "$REPO_ROOT/platforms/universal_packages.txt"
    add_pkgs "$REPO_ROOT/platforms/booster/packages.txt"
    ;;
  all)
    add_pkgs "$REPO_ROOT/platforms/universal_packages.txt"
    for manifest in "$REPO_ROOT"/platforms/*/packages.txt; do
      [[ -f "$manifest" ]] && add_pkgs "$manifest"
    done
    ;;
  *)
    echo "ERROR: unknown target '$TARGET'" >&2
    usage >&2
    exit 2
    ;;
esac

CMD=(colcon build --symlink-install --packages-select "${PKGS[@]}" "${EXTRA_ARGS[@]}")
if [[ "$DRY_RUN" == "true" ]]; then
  printf '%s\n' "${CMD[*]}"
  exit 0
fi

cd "$REPO_ROOT"
exec "${CMD[@]}"
