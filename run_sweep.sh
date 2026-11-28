#!/usr/bin/env bash
# LR sweep at 4 epochs, 2 seeds per LR. Validation-only (no test evaluation).
set -euo pipefail
cd "$(dirname "$0")"
export HF_HOME=$PWD/.hf_cache PYTHONUNBUFFERED=1
PY=".venv/bin/python -I"
for lr in 3e-6 5e-6 8e-6 1e-5 3e-5 5e-5; do
  for s in 42 43; do
    d=runs/sweep/lr${lr}_s${s}
    [ -f $d/train_log.json ] || $PY src/train.py --seed $s --lr $lr --epochs 4 --out $d > runs/sweep/lr${lr}_s${s}.log 2>&1
  done
done
