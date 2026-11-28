#!/usr/bin/env bash
# Final stage: pick the LR from the validation-only sweep, train the third seed,
# evaluate all 3 seeds once on the test benchmarks, build the ensemble, aggregate.
set -euo pipefail
cd "$(dirname "$0")"
export HF_HOME=$PWD/.hf_cache PYTHONUNBUFFERED=1
PY=".venv/bin/python -I"
$PY src/select_lr.py runs/sweep | tee results/sweep.md
LR=$(grep SELECTED_LR results/sweep.md | cut -d= -f2)
for s in 42 43 44; do
  d=runs/sweep/lr${LR}_s${s}
  [ -f $d/train_log.json ] || $PY src/train.py --seed $s --lr $LR --epochs 4 --out $d > runs/sweep/lr${LR}_s${s}.log 2>&1
  [ -f $d/eval.json ] || $PY src/evaluate.py --run $d > $d/eval.log 2>&1
done
RUNS="runs/sweep/lr${LR}_s42 runs/sweep/lr${LR}_s43 runs/sweep/lr${LR}_s44"
$PY src/aggregate.py $RUNS --out results/final_lr${LR}_ep4
$PY src/ensemble.py $RUNS --out runs/ensemble_lr${LR}_ep4
$PY src/aggregate.py runs/ensemble_lr${LR}_ep4 --out results/ensemble_lr${LR}_ep4
echo FINAL_DONE
