#!/usr/bin/env bash
set -euo pipefail

# Cloud runner for Tier-2 C6 representation control (3 seeds x 20M steps).
# Usage:
#   bash research/cloud_run_c6.sh
#   GPUS=0,1,2 SLOTS_PER_GPU=1 bash research/cloud_run_c6.sh

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON="${PYTHON:-}"
if [[ -z "$PYTHON" ]]; then
  if [[ -x "$ROOT_DIR/.venv/bin/python" ]]; then
    PYTHON="$ROOT_DIR/.venv/bin/python"
  else
    PYTHON="python3"
  fi
fi

if [[ -z "${GPUS:-}" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    GPU_COUNT="$(nvidia-smi --list-gpus | wc -l | tr -d ' ')"
    if [[ "$GPU_COUNT" -ge 1 ]]; then
      GPUS="$(seq -s, 0 $((GPU_COUNT - 1)))"
    else
      GPUS="0"
    fi
  else
    GPUS="0"
  fi
fi

ARMS="${ARMS:-C6_raw_hand_move_res}"
SEEDS="${SEEDS:-1,2,3}"
STEPS="${STEPS:-20000000}"
SLOTS_PER_GPU="${SLOTS_PER_GPU:-3}"
RUN_DIR="${RUN_DIR:-runs/paper_e2}"
OUT_DIR="${OUT_DIR:-artifacts/paper/tier2}"

echo "=== Tier-2 C6 Cloud Training ==="
echo "PYTHON  : $PYTHON"
echo "GPUS    : $GPUS"
echo "SLOTS   : $SLOTS_PER_GPU"
echo "ARMS    : $ARMS"
echo "SEEDS   : $SEEDS"
echo "STEPS   : $STEPS"
echo "RUN_DIR : $RUN_DIR"
echo "OUT_DIR : $OUT_DIR"

export PYTHONPATH="$ROOT_DIR/src:$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

"$PYTHON" -u research/run_paper_tier2.py \
  --stage train \
  --arms "$ARMS" \
  --seeds "$SEEDS" \
  --total-timesteps "$STEPS" \
  --run-dir "$RUN_DIR" \
  --out-dir "$OUT_DIR" \
  --gpus "$GPUS" \
  --slots-per-gpu "$SLOTS_PER_GPU"

echo ""
echo "=== C6 training complete ==="
echo "Copy $RUN_DIR/C6_raw_hand_move_res_20m__* back locally, then run:"
echo "  CUDA_VISIBLE_DEVICES=\"\" OMP_NUM_THREADS=1 .venv/bin/python research/run_paper_tier2.py --stage eval --eval-workers 4"
