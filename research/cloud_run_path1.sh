#!/usr/bin/env bash
set -euo pipefail

# Optional cloud script for Path 1 k=5 seed expansion on 7g523 + C7_canonical_quotient.
# Usage:
#   bash research/cloud_run_path1.sh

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

SLOTS_PER_GPU="${SLOTS_PER_GPU:-3}"
STEPS="${STEPS:-20000000}"
RUN_DIR="${RUN_DIR:-runs/paper_e2}"
OUT_DIR="${OUT_DIR:-artifacts/paper/tier2}"

export PYTHONPATH="$ROOT_DIR/src:$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

echo "=== Path 1 Cloud Run: C7_canonical_quotient (seeds 1..5) ==="
"$PYTHON" -u research/run_paper_tier2.py \
  --stage train \
  --arms C7_canonical_quotient \
  --seeds 1,2,3,4,5 \
  --total-timesteps "$STEPS" \
  --run-dir "$RUN_DIR" \
  --out-dir "$OUT_DIR" \
  --gpus "$GPUS" \
  --slots-per-gpu "$SLOTS_PER_GPU"

echo "=== Path 1 Cloud Run: Expand primary ratio-masking arms to seeds 4,5 ==="
"$PYTHON" -u research/run_paper_tier2.py \
  --stage train \
  --arms F1_full,A3_no_suitmask,C2_ratio_mask_only \
  --seeds 4,5 \
  --total-timesteps "$STEPS" \
  --run-dir "$RUN_DIR" \
  --out-dir "$OUT_DIR" \
  --gpus "$GPUS" \
  --slots-per-gpu "$SLOTS_PER_GPU"

echo "=== Done. Copy $RUN_DIR/*_20m__* back locally for paired H2H eval. ==="
