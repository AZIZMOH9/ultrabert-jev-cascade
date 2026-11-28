"""Evaluate a fine-tuned run on all benchmarks.

Metrics are reported at two operating points, both fixed before seeing any
test data: the default 0.5 threshold, and the F1-optimal threshold chosen on
the ToxicChat validation split during training.

Usage: python src/evaluate.py --run runs/seed42
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data  # noqa: E402
from metrics import bootstrap_ci, point_metrics  # noqa: E402
from train import device, predict  # noqa: E402


def breakdown(df, col, thr):
    """Per-group flag rate (fraction predicted unsafe) and gold label composition."""
    out = {}
    for g, sub in df.groupby(col):
        out[str(g)] = {"n": len(sub), "n_pos": int(sub["label"].sum()),
                       "flag_rate": float((sub["prob"] >= thr).mean())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--n_boot", type=int, default=1000)
    args = ap.parse_args()

    cfg = json.load(open(f"{args.run}/config.json"))
    log = json.load(open(f"{args.run}/train_log.json"))
    thresholds = {"thr0.5": 0.5, "thr_val": log["threshold_val_f1"]}

    dev = device()
    tok = AutoTokenizer.from_pretrained(f"{args.run}/best")
    model = AutoModelForSequenceClassification.from_pretrained(f"{args.run}/best", attn_implementation="sdpa").to(dev)

    os.makedirs(f"{args.run}/preds", exist_ok=True)
    results = {"thresholds": thresholds, "best_epoch": log["best_epoch"]}
    for name, loader in data.BENCHMARKS.items():
        df = loader()
        df["prob"] = predict(model, tok, df["text"].tolist(), cfg["max_len"])
        df.to_csv(f"{args.run}/preds/{name}.csv", index=False)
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
        m = res["thr_val"]["metrics"]
        print(f"{name:15s} thr={thresholds['thr_val']:.3f} P={m['precision']:.3f} R={m['recall']:.3f} "
              f"F1={m['f1']:.3f} FPR={m['fpr']:.3f} AUPRC={m['auprc']:.3f} AUROC={m['auroc']:.3f}", flush=True)

    json.dump(results, open(f"{args.run}/eval.json", "w"), indent=2)


if __name__ == "__main__":
    main()
