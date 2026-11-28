"""Binary classification metrics with percentile-bootstrap confidence intervals."""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    roc_auc_score,
)


def point_metrics(y, p, thr):
    """All metrics for labels ``y`` and positive-class probabilities ``p`` at threshold ``thr``."""
    y = np.asarray(y)
    p = np.asarray(p)
    pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    both_classes = 0 < y.sum() < len(y)
    return {
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": f1_score(y, pred, zero_division=0),
        "fpr": fp / (fp + tn) if fp + tn else 0.0,
        "fnr": fn / (fn + tp) if fn + tp else 0.0,
        "accuracy": (tp + tn) / len(y),
        "mcc": matthews_corrcoef(y, pred) if both_classes else 0.0,
        "auprc": average_precision_score(y, p) if both_classes else float("nan"),
        "auroc": roc_auc_score(y, p) if both_classes else float("nan"),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "n": len(y), "n_pos": int(y.sum()),
    }


def bootstrap_ci(y, p, thr, n_boot=1000, seed=0, alpha=0.05):
    """Stratified percentile bootstrap (resamples positives and negatives separately)."""
    y = np.asarray(y)
    p = np.asarray(p)
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    keys = ["precision", "recall", "f1", "fpr", "accuracy", "mcc", "auprc", "auroc"]
    samples = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        m = point_metrics(y[idx], p[idx], thr)
        for k in keys:
            samples[k].append(m[k])
    return {k: (float(np.nanpercentile(v, 100 * alpha / 2)), float(np.nanpercentile(v, 100 * (1 - alpha / 2))))
            for k, v in samples.items()}


def best_f1_threshold(y, p):
    """Threshold maximising F1 on (validation) data."""
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    return float(thr[np.argmax(f1[:-1])])
