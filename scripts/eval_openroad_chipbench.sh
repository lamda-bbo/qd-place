#!/usr/bin/env bash
# Evaluate QD-Place exported macro DEF file(s) with the ChiPBench OpenROAD full flow.
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  bash scripts/eval_openroad_chipbench.sh \
    --chipbench-root /path/to/ChiPBench \
    --design-config flow/designs/nangate45/ariane133/config.mk \
    --def-dir outputs/ariane133_qd \
    --tag qd_ariane133 \
    [--image tuzj/chipbench:v1.0] [--threads 8] [--seed 1] [--dry-run]

Pass --def <file.def> instead of --def-dir <dir> to evaluate a single DEF file.
EOF
}

CHIPBENCH_ROOT=""
DESIGN_CONFIG=""
DEF_FILE=""
DEF_DIR=""
TAG="qd_place"
IMAGE="tuzj/chipbench:v1.0"
THREADS=8
OR_SEED=1
DRY_RUN=0

require_val() {
  if [[ $# -lt 2 ]]; then
    echo "Error: $1 requires a value." >&2
    usage >&2
    exit 2
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --chipbench-root) require_val "$@"; CHIPBENCH_ROOT="$2"; shift 2 ;;
    --design-config) require_val "$@"; DESIGN_CONFIG="$2"; shift 2 ;;
    --def) require_val "$@"; DEF_FILE="$2"; shift 2 ;;
    --def-dir) require_val "$@"; DEF_DIR="$2"; shift 2 ;;
    --tag) require_val "$@"; TAG="$2"; shift 2 ;;
    --image) require_val "$@"; IMAGE="$2"; shift 2 ;;
    --threads) require_val "$@"; THREADS="$2"; shift 2 ;;
    --seed) require_val "$@"; OR_SEED="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "$CHIPBENCH_ROOT" || -z "$DESIGN_CONFIG" ]]; then
  echo "Error: --chipbench-root and --design-config are required." >&2
  usage >&2
  exit 2
fi
if [[ -n "$DEF_FILE" && -n "$DEF_DIR" ]] || [[ -z "$DEF_FILE" && -z "$DEF_DIR" ]]; then
  echo "Error: specify exactly one of --def or --def-dir." >&2
  usage >&2
  exit 2
fi
[[ "$THREADS" =~ ^[1-9][0-9]*$ ]] || { echo "Error: --threads must be a positive integer." >&2; exit 2; }
[[ "$OR_SEED" =~ ^[1-9][0-9]*$ ]] || { echo "Error: --seed must be a positive integer." >&2; exit 2; }
[[ "$TAG" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "Error: --tag must match [A-Za-z0-9._-]+." >&2; exit 2; }

DEF_FILES=()
if [[ -n "$DEF_FILE" ]]; then
  [[ -f "$DEF_FILE" ]] || { echo "Error: DEF file not found: $DEF_FILE" >&2; exit 2; }
  DEF_FILES+=("$(cd "$(dirname "$DEF_FILE")" && pwd)/$(basename "$DEF_FILE")")
else
  [[ -d "$DEF_DIR" ]] || { echo "Error: DEF directory not found: $DEF_DIR" >&2; exit 2; }
  DEF_DIR_ABS="$(cd "$DEF_DIR" && pwd)"
  shopt -s nullglob
  for f in "$DEF_DIR_ABS"/candidate_*.def; do
    DEF_FILES+=("$f")
  done
  shopt -u nullglob
  if [[ ${#DEF_FILES[@]} -eq 0 ]]; then
    echo "Error: no candidate_*.def files found in $DEF_DIR_ABS" >&2
    exit 2
  fi
fi

if [[ -d "$CHIPBENCH_ROOT" ]]; then
  CHIPBENCH_ROOT="$(cd "$CHIPBENCH_ROOT" && pwd)"
elif [[ "$DRY_RUN" == "0" ]]; then
  echo "Error: ChiPBench directory not found: $CHIPBENCH_ROOT" >&2
  exit 2
fi
if [[ "$DRY_RUN" == "0" ]]; then
  command -v docker >/dev/null 2>&1 || { echo "Error: docker is required." >&2; exit 2; }
fi

for def_path in "${DEF_FILES[@]}"; do
  base="$(basename "$def_path" .def)"
  eval_name="${TAG}_${base}"
  cmd=(
    docker run --rm
    --volume "${CHIPBENCH_ROOT}:/ChiPBench"
    --mount "type=bind,src=${def_path},dst=/qd_input/${base}.def,readonly"
    --workdir /ChiPBench
    --env "NUM_CORES=${THREADS}"
    --env "OR_SEED=${OR_SEED}"
    --env "PYTHONHASHSEED=0"
    --env "QD_DEF_BASENAME=${base}.def"
    --env "QD_DESIGN_CONFIG=${DESIGN_CONFIG}"
    --env "QD_EVALUATE_NAME=${eval_name}"
    "$IMAGE"
    bash -lc
    'set -euo pipefail && cp "/qd_input/$QD_DEF_BASENAME" "/tmp/$QD_DEF_BASENAME" && set +u && source env.sh && set -u && python3 benchmarking/benchmarking.py --mode=macro --config_setting="$QD_DESIGN_CONFIG" --def_path="/tmp/$QD_DEF_BASENAME" --evaluate_name="$QD_EVALUATE_NAME"'
  )
  echo "=== OpenROAD full flow: ${eval_name} (${def_path}) ==="
  if [[ "$DRY_RUN" == "1" ]]; then
    printf '%q ' "${cmd[@]}"
    printf '\n'
  else
    "${cmd[@]}"
    echo "Metrics written to: ${CHIPBENCH_ROOT}/benchmarking_result/${eval_name}/metrics.json"
  fi
done
