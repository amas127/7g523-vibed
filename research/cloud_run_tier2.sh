#!/usr/bin/env bash
set -euo pipefail

# Cloud runner for Tier-2 orthogonal control ablations (12 runs: 4 arms x 3 seeds at 20M steps).
# Usage:
#   bash research/cloud_run_tier2.sh                # auto-detect GPUs via nvidia-smi
#   GPUS=0,1,2,3 bash research/cloud_run_tier2.sh   # explicit GPU list
#   SEEDS=1,2,3 ARMS=tier2 STEPS=20000000 bash research/cloud_run_tier2.sh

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

ARMS="${ARMS:-tier2}"
SEEDS="${SEEDS:-1,2,3}"
STEPS="${STEPS:-20000000}"
SLOTS_PER_GPU="${SLOTS_PER_GPU:-2}"
RUN_DIR="${RUN_DIR:-runs/paper_e2}"
OUT_DIR="${OUT_DIR:-artifacts/paper/tier2}"

echo "=== Tier-2 Cloud Training ==="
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
echo "=== Tier-2 training complete ==="
echo "Copy $RUN_DIR/C*_20m__* back to your local workspace, then run locally:"
echo "  CUDA_VISIBLE_DEVICES=\"\" OMP_NUM_THREADS=1 .venv/bin/python research/run_paper_tier2.py --stage eval --eval-workers 4"
