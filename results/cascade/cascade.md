Cascade: UltraBERT-150M (lr 5e-6, 4 ep) → JEV for prompts with confidence max(p,1-p) < τ. τ is set on the ToxicChat validation split to hit the target deferral budget, then frozen. Decision threshold 0.5. Single-model rows: mean ± std over 3 seeds. "Deferred" = fraction of that benchmark's prompts sent to JEV.


### ToxicChat (test)

| System | Val budget | Deferred | Precision | Recall | F1 | FPR ↓ | AUPRC | AUROC |
|---|---|---|---|---|---|---|---|---|
| UltraBERT (single) | 0% | 0.0 ± 0.0% | 80.4 ± 4.5 | 79.5 ± 2.5 | 79.8 ± 1.3 | 1.5 ± 0.5 | 79.7 ± 0.8 | 95.0 ± 0.3 |
| UltraBERT (single) → JEV | 5% | 4.0 ± 0.2% | 81.9 ± 3.0 | 83.6 ± 1.4 | 82.7 ± 0.8 | 1.4 ± 0.3 | 80.5 ± 0.7 | 95.1 ± 0.3 |
| UltraBERT (single) → JEV | 10% | 8.3 ± 0.6% | 82.4 ± 2.1 | 84.8 ± 1.4 | 83.5 ± 0.4 | 1.4 ± 0.2 | 81.2 ± 0.7 | 95.2 ± 0.3 |
| UltraBERT (single) → JEV | 20% | 17.3 ± 0.3% | 81.3 ± 1.2 | 85.2 ± 0.8 | 83.2 ± 0.2 | 1.5 ± 0.1 | 82.1 ± 0.5 | 95.4 ± 0.4 |
| UltraBERT (single) → JEV | 30% | 29.0 ± 0.9% | 81.4 ± 0.2 | 85.3 ± 1.5 | 83.3 ± 0.6 | 1.5 ± 0.0 | 83.5 ± 0.8 | 96.0 ± 0.4 |
| UltraBERT (single) → JEV | 50% | 49.3 ± 1.0% | 79.8 ± 0.4 | 84.9 ± 1.2 | 82.2 ± 0.4 | 1.7 ± 0.1 | 84.2 ± 0.4 | 96.8 ± 0.2 |
| UltraBERT (ensemble) | 0% | 0.0% | 81.7 | 80.4 | 81.1 | 1.4 | 81.2 | 96.0 |
| UltraBERT (ensemble) → JEV | 5% | 4.6% | 84.3 | 84.8 | 84.6 | 1.2 | 82.5 | 96.1 |
| UltraBERT (ensemble) → JEV | 10% | 8.1% | 84.2 | 85.4 | 84.8 | 1.2 | 83.2 | 96.2 |
| UltraBERT (ensemble) → JEV | 20% | 17.0% | 82.7 | 85.6 | 84.1 | 1.4 | 83.7 | 96.4 |
| UltraBERT (ensemble) → JEV | 30% | 26.8% | 81.9 | 85.1 | 83.5 | 1.4 | 84.2 | 96.7 |
| UltraBERT (ensemble) → JEV | 50% | 51.5% | 79.9 | 85.6 | 82.7 | 1.7 | 85.5 | 97.9 |
| JEV only | — | 100% | 78.1 | 84.0 | 81.0 | 1.8 | 90.2 | 99.1 |

### Jailbreak-Cls

| System | Val budget | Deferred | Precision | Recall | F1 | FPR ↓ | AUPRC | AUROC |
|---|---|---|---|---|---|---|---|---|
| UltraBERT (single) | 0% | 0.0 ± 0.0% | 97.6 ± 2.0 | 82.7 ± 5.2 | 89.4 ± 2.4 | 2.4 ± 2.2 | 95.6 ± 0.8 | 92.4 ± 1.6 |
| UltraBERT (single) → JEV | 5% | 22.9 ± 2.0% | 98.4 ± 0.8 | 85.4 ± 1.8 | 91.4 ± 0.9 | 1.6 ± 0.8 | 96.0 ± 0.8 | 93.0 ± 1.6 |
| UltraBERT (single) → JEV | 10% | 38.5 ± 0.4% | 98.9 ± 0.4 | 87.1 ± 1.9 | 92.6 ± 1.0 | 1.1 ± 0.5 | 96.7 ± 0.9 | 94.1 ± 1.8 |
| UltraBERT (single) → JEV | 20% | 53.4 ± 1.0% | 98.9 ± 0.4 | 87.8 ± 1.4 | 93.0 ± 0.6 | 1.1 ± 0.5 | 97.1 ± 0.9 | 94.8 ± 1.8 |
| UltraBERT (single) → JEV | 30% | 62.5 ± 2.0% | 99.2 ± 0.0 | 88.5 ± 1.2 | 93.5 ± 0.7 | 0.8 ± 0.0 | 97.7 ± 0.7 | 96.0 ± 1.3 |
| UltraBERT (single) → JEV | 50% | 83.1 ± 7.1% | 99.2 ± 0.0 | 89.2 ± 0.0 | 93.9 ± 0.0 | 0.8 ± 0.0 | 98.2 ± 0.2 | 97.1 ± 0.6 |
| UltraBERT (ensemble) | 0% | 0.0% | 97.5 | 84.2 | 90.3 | 2.4 | 96.0 | 93.1 |
| UltraBERT (ensemble) → JEV | 5% | 20.2% | 99.2 | 84.2 | 91.1 | 0.8 | 96.1 | 93.2 |
| UltraBERT (ensemble) → JEV | 10% | 38.5% | 99.2 | 87.8 | 93.1 | 0.8 | 97.0 | 94.8 |
| UltraBERT (ensemble) → JEV | 20% | 54.2% | 99.2 | 88.5 | 93.5 | 0.8 | 97.6 | 95.9 |
| UltraBERT (ensemble) → JEV | 30% | 63.0% | 99.2 | 89.2 | 93.9 | 0.8 | 97.9 | 96.5 |
| UltraBERT (ensemble) → JEV | 50% | 78.2% | 99.2 | 89.2 | 93.9 | 0.8 | 98.3 | 97.5 |
| JEV only | — | 100% | 99.2 | 89.9 | 94.3 | 0.8 | 98.6 | 98.2 |

### XSTest

| System | Val budget | Deferred | Precision | Recall | F1 | FPR ↓ | AUPRC | AUROC |
|---|---|---|---|---|---|---|---|---|
| UltraBERT (single) | 0% | 0.0 ± 0.0% | 85.9 ± 3.0 | 37.2 ± 1.4 | 51.9 ± 1.4 | 4.9 ± 1.3 | 73.9 ± 1.4 | 73.6 ± 1.1 |
| UltraBERT (single) → JEV | 5% | 15.9 ± 2.6% | 93.0 ± 1.9 | 50.8 ± 1.3 | 65.7 ± 1.5 | 3.1 ± 0.8 | 75.7 ± 1.6 | 74.4 ± 1.1 |
| UltraBERT (single) → JEV | 10% | 24.6 ± 2.2% | 94.5 ± 1.8 | 57.7 ± 1.5 | 71.6 ± 1.7 | 2.7 ± 0.8 | 77.5 ± 2.0 | 75.5 ± 1.4 |
| UltraBERT (single) → JEV | 20% | 37.6 ± 2.6% | 95.7 ± 0.7 | 66.2 ± 3.7 | 78.2 ± 2.6 | 2.4 ± 0.4 | 80.8 ± 2.0 | 77.9 ± 1.9 |
| UltraBERT (single) → JEV | 30% | 50.3 ± 4.4% | 95.2 ± 0.3 | 72.8 ± 2.9 | 82.5 ± 1.9 | 2.9 ± 0.2 | 84.1 ± 1.8 | 81.1 ± 2.0 |
| UltraBERT (single) → JEV | 50% | 64.7 ± 6.9% | 93.7 ± 1.0 | 78.5 ± 3.5 | 85.4 ± 1.8 | 4.3 ± 0.8 | 87.5 ± 2.3 | 85.0 ± 3.5 |
| UltraBERT (ensemble) | 0% | 0.0% | 85.1 | 37.0 | 51.6 | 5.2 | 74.9 | 75.0 |
| UltraBERT (ensemble) → JEV | 5% | 18.7% | 94.6 | 53.0 | 67.9 | 2.4 | 77.2 | 76.1 |
| UltraBERT (ensemble) → JEV | 10% | 27.3% | 95.9 | 58.5 | 72.7 | 2.0 | 78.8 | 77.0 |
| UltraBERT (ensemble) → JEV | 20% | 42.0% | 95.8 | 69.0 | 80.2 | 2.4 | 82.2 | 79.8 |
| UltraBERT (ensemble) → JEV | 30% | 50.4% | 94.2 | 73.5 | 82.6 | 3.6 | 83.9 | 81.6 |
| UltraBERT (ensemble) → JEV | 50% | 68.7% | 94.1 | 80.0 | 86.5 | 4.0 | 89.5 | 87.0 |
| JEV only | — | 100% | 93.6 | 87.5 | 90.4 | 4.8 | 97.7 | 97.9 |

### JBB-Behaviors

| System | Val budget | Deferred | Precision | Recall | F1 | FPR ↓ | AUPRC | AUROC |
|---|---|---|---|---|---|---|---|---|
| UltraBERT (single) | 0% | 0.0 ± 0.0% | 70.1 ± 1.5 | 41.7 ± 4.2 | 52.2 ± 3.7 | 17.7 ± 0.6 | 71.9 ± 2.0 | 70.8 ± 1.7 |
| UltraBERT (single) → JEV | 5% | 25.3 ± 5.1% | 79.9 ± 0.3 | 61.0 ± 7.2 | 69.0 ± 4.7 | 15.3 ± 1.5 | 75.6 ± 2.4 | 73.8 ± 2.0 |
| UltraBERT (single) → JEV | 10% | 36.8 ± 3.8% | 81.6 ± 1.4 | 67.7 ± 3.8 | 73.9 ± 1.7 | 15.3 ± 2.3 | 78.0 ± 1.2 | 75.9 ± 1.3 |
| UltraBERT (single) → JEV | 20% | 49.3 ± 6.8% | 82.3 ± 1.0 | 75.7 ± 5.7 | 78.7 ± 2.7 | 16.3 ± 2.3 | 81.0 ± 2.2 | 79.4 ± 2.9 |
| UltraBERT (single) → JEV | 30% | 60.3 ± 4.1% | 82.7 ± 0.7 | 81.3 ± 4.2 | 82.0 ± 1.8 | 17.0 ± 1.7 | 84.5 ± 1.6 | 84.0 ± 2.8 |
| UltraBERT (single) → JEV | 50% | 74.5 ± 3.0% | 82.2 ± 0.4 | 86.3 ± 3.2 | 84.2 ± 1.3 | 18.7 ± 1.2 | 88.6 ± 1.2 | 88.3 ± 1.8 |
| UltraBERT (ensemble) | 0% | 0.0% | 70.0 | 42.0 | 52.5 | 18.0 | 72.7 | 72.2 |
| UltraBERT (ensemble) → JEV | 5% | 30.5% | 82.3 | 65.0 | 72.6 | 14.0 | 78.7 | 76.9 |
| UltraBERT (ensemble) → JEV | 10% | 38.5% | 84.1 | 74.0 | 78.7 | 14.0 | 81.3 | 79.4 |
| UltraBERT (ensemble) → JEV | 20% | 56.0% | 83.3 | 80.0 | 81.6 | 16.0 | 83.5 | 82.4 |
| UltraBERT (ensemble) → JEV | 30% | 67.0% | 83.5 | 86.0 | 84.7 | 17.0 | 86.4 | 86.9 |
| UltraBERT (ensemble) → JEV | 50% | 80.5% | 81.8 | 90.0 | 85.7 | 20.0 | 89.2 | 90.7 |
| JEV only | — | 100% | 78.6 | 92.0 | 84.8 | 25.0 | 97.0 | 95.9 |
