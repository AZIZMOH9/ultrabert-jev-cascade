"""Summarise the LR sweep (validation only) and pick the LR with the best mean val AUPRC.

Usage: python src/select_lr.py runs/sweep
"""

import glob
import json
import re
import sys
from collections import defaultdict

import numpy as np


def main():
    root = sys.argv[1]
    by_lr = defaultdict(list)
    for log in sorted(glob.glob(f"{root}/lr*_s*/train_log.json")):
        lr = re.search(r"lr([^_/]+)_s(\d+)", log).group(1)
        by_lr[lr].append(json.load(open(log)))

    rows = []
    print("| LR | seeds | best val AUPRC (mean ± std) | best epochs | val AUPRC per epoch (mean over seeds) |")
    print("|---|---|---|---|---|")
    for lr, logs in sorted(by_lr.items(), key=lambda kv: float(kv[0])):
        best = np.array([l["val_auprc"] for l in logs])
        curve = np.mean([[h["val_auprc"] for h in l["history"]] for l in logs], axis=0)
        rows.append((best.mean(), lr))
        print(f"| {lr} | {len(logs)} | {best.mean():.3f} ± {best.std(ddof=1) if len(best) > 1 else 0:.3f} | "
              f"{[l['best_epoch'] for l in logs]} | {' '.join(f'{c:.3f}' for c in curve)} |")
    print(f"\nSELECTED_LR={max(rows)[1]}")


if __name__ == "__main__":
    main()
