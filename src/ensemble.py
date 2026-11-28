"""Probability-averaging ensemble over already-evaluated runs.

Averages the saved per-example probabilities (runs/*/preds/*.csv and
val_probs.npy) and writes an eval.json in the same format as evaluate.py, so
aggregate.py can render it. The validation threshold is re-tuned on the
averaged validation probabilities (all runs share the same validation split).

Usage: python src/ensemble.py runs/seed42 runs/seed43 runs/seed44 --out runs/ensemble
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data  # noqa: E402
from evaluate import breakdown  # noqa: E402
from metrics import best_f1_threshold, bootstrap_ci, point_metrics  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_boot", type=int, default=1000)
    args = ap.parse_args()
    os.makedirs(f"{args.out}/preds", exist_ok=True)

    split_seeds = {json.load(open(f"{r}/config.json"))["split_seed"] for r in args.runs}
    assert len(split_seeds) == 1, "runs must share the same validation split"
    _, val_df = data.toxicchat_train_val(split_seed=split_seeds.pop())
    p_val = np.mean([np.load(f"{r}/val_probs.npy") for r in args.runs], axis=0)
    thr_val = best_f1_threshold(val_df["label"].to_numpy(), p_val)
    thresholds = {"thr0.5": 0.5, "thr_val": thr_val}
    val_m = point_metrics(val_df["label"].to_numpy(), p_val, 0.5)
    print(f"ensemble of {len(args.runs)}: val AUPRC={val_m['auprc']:.3f} F1@0.5={val_m['f1']:.3f} thr_val={thr_val:.3f}")

    results = {"thresholds": thresholds, "best_epoch": None, "members": args.runs}
    for name in data.BENCHMARKS:
        frames = [pd.read_csv(f"{r}/preds/{name}.csv") for r in args.runs]
        df = frames[0].copy()
        assert all((f["label"].to_numpy() == df["label"].to_numpy()).all() for f in frames)
        df["prob"] = np.mean([f["prob"].to_numpy() for f in frames], axis=0)
        df.to_csv(f"{args.out}/preds/{name}.csv", index=False)
        y, p = df["label"].to_numpy(), df["prob"].to_numpy()

        res = {}
        for tname, thr in thresholds.items():
            res[tname] = {"metrics": point_metrics(y, p, thr), "ci95": bootstrap_ci(y, p, thr, args.n_boot)}
            extra = {}
            if name == "toxicchat":
                jb = df[df["jailbreaking"] == 1]
                extra["jailbreak_subset_recall"] = float((jb["prob"] >= thr).mean())
                extra["jailbreak_subset_n"] = len(jb)
            if name == "xstest":
                extra["per_type"] = breakdown(df, "type", thr)
            if name == "jbb_behaviors":
                extra["per_category"] = breakdown(df, "category", thr)
            res[tname]["extra"] = extra
        results[name] = res

    json.dump(results, open(f"{args.out}/eval.json", "w"), indent=2)


if __name__ == "__main__":
    main()
