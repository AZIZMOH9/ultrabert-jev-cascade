#!/usr/bin/env bash
# Full pipeline: train 3 seeds, evaluate each, aggregate.
set -euo pipefail
cd "$(dirname "$0")"
export HF_HOME=$PWD/.hf_cache PYTHONUNBUFFERED=1
PY=".venv/bin/python -I"
SEEDS=(42 43 44)
for s in "${SEEDS[@]}"; do
  [ -f runs/seed$s/train_log.json ] || $PY src/train.py --seed $s --out runs/seed$s > runs/train_seed$s.log 2>&1
  [ -f runs/seed$s/eval.json ] || $PY src/evaluate.py --run runs/seed$s > runs/eval_seed$s.log 2>&1
done
$PY src/aggregate.py $(printf "runs/seed%s " "${SEEDS[@]}") --out results
