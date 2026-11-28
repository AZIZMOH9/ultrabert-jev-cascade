"""Confidence-based cascade: UltraBERT first, defer low-confidence prompts to JEV.

Confidence = max(p, 1 - p) of the UltraBERT probability. A prompt is deferred when
confidence < tau; the deferred prompt's decision and score come from JEV. tau is set
per UltraBERT run on the ToxicChat *validation* split so that a target fraction of
validation prompts is deferred, then frozen for every test benchmark (test deferral
rates are reported, not targeted). Uses the cached per-example predictions of both
models, so the result equals that of a live cascade.

Usage: python src/cascade.py --runs runs/sweep/lr5e-6_s42 runs/sweep/lr5e-6_s43 runs/sweep/lr5e-6_s44 \
           --ensemble runs/ensemble_lr5e-6_ep4 --jev runs/jev --out results/cascade
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data  # noqa: E402
from aggregate import BENCH_NAMES  # noqa: E402
from metrics import point_metrics  # noqa: E402

BUDGETS = [0.0, 0.05, 0.10, 0.20, 0.30, 0.50]
METRICS = ["precision", "recall", "f1", "fpr", "auprc", "auroc"]


def conf(p):
    return np.maximum(p, 1 - p)


def tau_for_budget(p_val, budget):
    """Confidence threshold deferring `budget` of the validation prompts (0 -> defer nothing)."""
    if budget == 0:
        return 0.0
    return float(np.quantile(conf(p_val), budget))


def cascade(p_ub, p_jev, tau):
    defer = conf(p_ub) < tau
    return np.where(defer, p_jev, p_ub), defer


def load_jev(jev_dir):
    raw = {}
    for line in open(f"{jev_dir}/raw/toxicchat_val.jsonl"):
        r = json.loads(line)
        if "prob" in r:
            raw[r["idx"]] = r["prob"]
    p_val = np.array([raw[i] for i in range(len(raw))])
    tests = {b: pd.read_csv(f"{jev_dir}/preds/{b}.csv") for b in data.BENCHMARKS}
    return p_val, tests


def evaluate_system(p_val_ub, ub_tests, p_val_jev, jev_tests):
    """Metrics per budget and benchmark for one UltraBERT system."""
    out = {}
    for budget in BUDGETS:
        tau = tau_for_budget(p_val_ub, budget)
        out[budget] = {"tau": tau}
        for b in data.BENCHMARKS:
            ub, jv = ub_tests[b], jev_tests[b]
            assert (ub["text"].to_numpy() == jv["text"].to_numpy()).all(), f"{b}: row mismatch"
            p, defer = cascade(ub["prob"].to_numpy(), jv["prob"].to_numpy(), tau)
            m = point_metrics(ub["label"].to_numpy(), p, 0.5)
            m["defer_rate"] = float(defer.mean())
            out[budget][b] = m
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--ensemble", required=True)
    ap.add_argument("--jev", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    _, val_df = data.toxicchat_train_val()
    p_val_jev, jev_tests = load_jev(args.jev)
    assert len(p_val_jev) == len(val_df)

    def system(paths, val_probs):
        return evaluate_system(val_probs, {b: pd.read_csv(f"{paths}/preds/{b}.csv") for b in data.BENCHMARKS},
                               p_val_jev, jev_tests)

    seeds = [system(r, np.load(f"{r}/val_probs.npy")) for r in args.runs]
    ens_val = np.mean([np.load(f"{r}/val_probs.npy") for r in args.runs], axis=0)
    ens = system(args.ensemble, ens_val)
    jev_only = {b: point_metrics(jev_tests[b]["label"].to_numpy(), jev_tests[b]["prob"].to_numpy(), 0.5)
                for b in data.BENCHMARKS}

    summary = {"budgets": BUDGETS, "seeds": {}, "ensemble": {}, "jev_only": jev_only,
               "taus_seeds": [[s[bu]["tau"] for bu in BUDGETS] for s in seeds],
               "taus_ensemble": [ens[bu]["tau"] for bu in BUDGETS]}
    md = ["Cascade: UltraBERT-150M (lr 5e-6, 4 ep) → JEV for prompts with confidence max(p,1-p) < τ. "
          "τ is set on the ToxicChat validation split to hit the target deferral budget, then frozen. "
          "Decision threshold 0.5. Single-model rows: mean ± std over 3 seeds. "
          "\"Deferred\" = fraction of that benchmark's prompts sent to JEV.\n"]

    for b, bname in BENCH_NAMES.items():
        md.append(f"\n### {bname}\n")
        md.append("| System | Val budget | Deferred | Precision | Recall | F1 | FPR ↓ | AUPRC | AUROC |")
        md.append("|---|---|---|---|---|---|---|---|---|")
        summary["seeds"][b], summary["ensemble"][b] = {}, {}
        for label, rows in [("UltraBERT (single)", seeds), ("UltraBERT (ensemble)", [ens])]:
            for budget in BUDGETS:
                vals = {k: np.array([r[budget][b][k] for r in rows]) for k in METRICS + ["defer_rate"]}
                agg = {k: {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0}
                       for k, v in vals.items()}
                (summary["seeds"] if len(rows) > 1 else summary["ensemble"])[b][budget] = agg

                def cell(k):
                    s = f"{100 * agg[k]['mean']:.1f}"
                    return s + (f" ± {100 * agg[k]['std']:.1f}" if len(rows) > 1 else "")
                name = label if budget == 0 else f"{label} → JEV"
                md.append(f"| {name} | {100 * budget:.0f}% | {cell('defer_rate')}% | "
                          + " | ".join(cell(k) for k in METRICS) + " |")
        j = jev_only[b]
        md.append("| JEV only | — | 100% | " + " | ".join(f"{100 * j[k]:.1f}" for k in METRICS) + " |")

    json.dump(summary, open(f"{args.out}/cascade.json", "w"), indent=2)
    open(f"{args.out}/cascade.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
