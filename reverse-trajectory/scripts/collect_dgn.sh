#!/usr/bin/env bash
# Resumable single-GPU DexGraspNet collector launcher.
# Spawns one fresh scripts/collect.py worker per <= SCENES_PER_WORKER * NUM_ENVS grasps
# so the OS fully reclaims SAPIEN/PhysX GPU caches between workers.
#
# Usage:
#   bash scripts/collect_dgn.sh <START_OBJ> <END_OBJ> <GPU_ID> [split]
#
# Examples:
#   DATA=/path/to/dexgraspnet_shadow.pt OBJS=/path/to/meshdata \
#       bash scripts/collect_dgn.sh 0 1000 0 split
set -euo pipefail

if (( $# < 3 || $# > 4 )); then
    echo "Usage: bash scripts/collect_dgn.sh <START_OBJ> <END_OBJ> <GPU_ID> [split]" >&2
    exit 1
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

START="$1"
END="$2"
GPU_ID="$3"
MODE="${4:-}"
SPLIT_ARGS=()
if [[ -n "$MODE" ]]; then
    case "$MODE" in
        split|--split) SPLIT_ARGS=(--split) ;;
        *)
            echo "Unknown mode '$MODE'. Usage: bash scripts/collect_dgn.sh <START_OBJ> <END_OBJ> <GPU_ID> [split]" >&2
            exit 1
            ;;
    esac
fi

PYTHON="${PYTHON:-.venv/bin/python}"
[[ -x "$PYTHON" ]] || PYTHON="python"
CKPT="${CKPT:-checkpoints/mlp_reverse_grasp/ckpt.pt}"
DATA="${DATA:-demo/dexgraspnet_shadow_demo.pt}"
OBJS="${OBJS:-demo/meshdata}"
OUT_ROOT="${OUT_ROOT:-datasets}"
ROLLOUTS="${ROLLOUTS:-4}"
NUM_ENVS="${NUM_ENVS:-4096}"
SCENES_PER_WORKER="${SCENES_PER_WORKER:-2}"
SPLIT_SIZE="${SPLIT_SIZE:-100}"

if [[ ! -f "$CKPT" ]]; then
    echo "Error: checkpoint not found: $CKPT (set CKPT=/path/to/ckpt.pt)" >&2
    exit 1
fi

PLAN=$("$PYTHON" scripts/collect.py plan \
    --data-path "$DATA" --out-root "$OUT_ROOT" \
    --start "$START" --end "$END" \
    --num-envs "$NUM_ENVS" \
    --scenes-per-worker "$SCENES_PER_WORKER" \
    --split-size "$SPLIT_SIZE" "${SPLIT_ARGS[@]}")

out_dir=""
while IFS=$'\t' read -r -u 3 kind a b c d e f g h; do
    case "$kind" in
        EMPTY)
            echo "Nothing to collect: range [$b, $c) is empty (total=$a)."
            exit 0
            ;;
        CHUNK)
            chunk_idx="$a"; n_chunks="$b"; c_start="$c"; c_end="$d"
            total="$e"; out_dir="$f"; n_rem="$g"; n_workers="$h"
            prefix=""
            (( n_chunks > 1 )) && prefix="[chunk $chunk_idx/$n_chunks] "
            echo "=== [GPU $GPU_ID] ${prefix}objects $c_start..$((c_end - 1)) / $total -> $out_dir (rollouts=$ROLLOUTS, num_envs=$NUM_ENVS, workers=$n_workers) ==="
            if (( n_rem == 0 )); then
                echo "All objects in [$c_start, $c_end) are already complete in $out_dir."
            else
                mkdir -p "$out_dir"
            fi
            ;;
        WORKER)
            w_idx="$a"; w_total="$b"; n_objs="$c"; n_grasps="$d"; obj_list="$e"
            echo "--- [GPU $GPU_ID] worker $w_idx/$w_total: $n_objs objs ($n_grasps grasps) ---"
            "$PYTHON" scripts/collect.py \
                --checkpoint "$CKPT" --data-path "$DATA" --obj-dir "$OBJS" \
                --objects "$obj_list" --rollouts "$ROLLOUTS" --num-envs "$NUM_ENVS" \
                --device-id "$GPU_ID" --output-dir "$out_dir" < /dev/null
            if (( w_idx == w_total )); then
                echo "Done [GPU $GPU_ID]: $out_dir"
            fi
            ;;
    esac
done 3<<< "$PLAN"
