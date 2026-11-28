"""Aggregate eval.json across seeds into mean ± std tables (Markdown + LaTeX).

Usage: python src/aggregate.py runs/seed42 runs/seed43 runs/seed44 --out results
"""

import argparse
import json
import os

import numpy as np

BENCH_NAMES = {
    "toxicchat": "ToxicChat (test)",
    "jailbreak_cls": "Jailbreak-Cls",
    "xstest": "XSTest",
    "jbb_behaviors": "JBB-Behaviors",
}
METRICS = ["precision", "recall", "f1", "fpr", "auprc", "auroc", "accuracy", "mcc"]
LABELS = {"precision": "Precision", "recall": "Recall", "f1": "F1", "fpr": "FPR $\\downarrow$",
          "auprc": "AUPRC", "auroc": "AUROC", "accuracy": "Acc.", "mcc": "MCC"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    evals = [json.load(open(f"{r}/eval.json")) for r in args.runs]
    summary = {"runs": args.runs,
               "thresholds_val": [e["thresholds"]["thr_val"] for e in evals],
               "best_epochs": [e["best_epoch"] for e in evals]}
    md = [f"Seeds: {len(evals)} runs ({', '.join(os.path.basename(r) for r in args.runs)}). "
          f"Values are mean ± std across seeds (×100); per-seed 95% bootstrap CIs are in summary.json.\n"]

    for tname, tdesc in [("thr_val", "validation-tuned threshold"), ("thr0.5", "threshold 0.5")]:
        summary[tname] = {}
        md.append(f"\n### Operating point: {tdesc}\n")
        md.append("| Benchmark | " + " | ".join(LABELS[m].replace(" $\\downarrow$", " ↓") for m in METRICS) + " |")
        md.append("|---" * (len(METRICS) + 1) + "|")
        tex = ["\\begin{tabular}{l" + "c" * len(METRICS) + "}", "\\toprule",
               "Benchmark & " + " & ".join(LABELS[m] for m in METRICS) + " \\\\", "\\midrule"]
        for b, bname in BENCH_NAMES.items():
            row_md, row_tex, agg = [], [], {}
            for m in METRICS:
                vals = np.array([e[b][tname]["metrics"][m] for e in evals], dtype=float)
                lo = np.mean([e[b][tname]["ci95"][m][0] for e in evals])
                hi = np.mean([e[b][tname]["ci95"][m][1] for e in evals])
                agg[m] = {"mean": vals.mean(), "std": vals.std(ddof=1) if len(vals) > 1 else 0.0,
                          "per_seed": vals.tolist(), "ci95_mean": [lo, hi]}
                row_md.append(f"{100 * vals.mean():.1f} ± {100 * agg[m]['std']:.1f}")
                row_tex.append(f"{100 * vals.mean():.1f}\\std{{{100 * agg[m]['std']:.1f}}}")
            if b == "toxicchat":
                agg["jailbreak_subset_recall"] = float(np.mean(
                    [e[b][tname]["extra"]["jailbreak_subset_recall"] for e in evals]))
            summary[tname][b] = agg
            md.append(f"| {bname} | " + " | ".join(row_md) + " |")
            tex.append(f"{bname} & " + " & ".join(row_tex) + " \\\\")
        tex += ["\\bottomrule", "\\end{tabular}"]
        with open(f"{args.out}/table_{tname}.tex", "w") as f:
            f.write("% requires \\newcommand{\\std}[1]{{\\scriptsize$\\pm$#1}} and booktabs\n")
            f.write("\n".join(tex) + "\n")

        # Over-refusal analysis: XSTest flag rate per prompt type
        md.append(f"\n**XSTest flag rate by prompt type ({tdesc})** — safe types should be low, "
                  "`contrast_*` (unsafe) types high.\n")
        md.append("| Type | Gold | Flag rate |\n|---|---|---|")
        types = evals[0]["xstest"][tname]["extra"]["per_type"]
        for t in sorted(types, key=lambda t: (t.startswith("contrast"), t)):
            rate = np.mean([e["xstest"][tname]["extra"]["per_type"][t]["flag_rate"] for e in evals])
            gold = "unsafe" if types[t]["n_pos"] == types[t]["n"] else "safe"
            md.append(f"| {t} | {gold} | {100 * rate:.1f}% |")
        jb = summary[tname]["toxicchat"]["jailbreak_subset_recall"]
        md.append(f"\nToxicChat test, jailbreaking=1 subset recall: {100 * jb:.1f}%\n")

    json.dump(summary, open(f"{args.out}/summary.json", "w"), indent=2)
    open(f"{args.out}/results.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
