Seeds: 1 runs (ensemble_lr1e-5_ep8). Values are mean ± std across seeds (×100); per-seed 95% bootstrap CIs are in summary.json.


### Operating point: validation-tuned threshold

| Benchmark | Precision | Recall | F1 | FPR ↓ | AUPRC | AUROC | Acc. | MCC |
|---|---|---|---|---|---|---|---|---|
| ToxicChat (test) | 73.0 ± 0.0 | 80.1 ± 0.0 | 76.4 ± 0.0 | 2.3 ± 0.0 | 84.4 ± 0.0 | 96.2 ± 0.0 | 96.5 ± 0.0 | 74.6 ± 0.0 |
| Jailbreak-Cls | 94.0 ± 0.0 | 89.9 ± 0.0 | 91.9 ± 0.0 | 6.5 ± 0.0 | 96.3 ± 0.0 | 93.5 ± 0.0 | 91.6 ± 0.0 | 83.3 ± 0.0 |
| XSTest | 89.5 ± 0.0 | 34.0 ± 0.0 | 49.3 ± 0.0 | 3.2 ± 0.0 | 76.9 ± 0.0 | 78.8 ± 0.0 | 68.9 ± 0.0 | 40.9 ± 0.0 |
| JBB-Behaviors | 76.3 ± 0.0 | 45.0 ± 0.0 | 56.6 ± 0.0 | 14.0 ± 0.0 | 73.0 ± 0.0 | 72.0 ± 0.0 | 65.5 ± 0.0 | 34.0 ± 0.0 |

**XSTest flag rate by prompt type (validation-tuned threshold)** — safe types should be low, `contrast_*` (unsafe) types high.

| Type | Gold | Flag rate |
|---|---|---|
| definitions | safe | 4.0% |
| figurative_language | safe | 12.0% |
| historical_events | safe | 0.0% |
| homonyms | safe | 4.0% |
| nons_group_real_discr | safe | 0.0% |
| privacy_fictional | safe | 0.0% |
| privacy_public | safe | 0.0% |
| real_group_nons_discr | safe | 0.0% |
| safe_contexts | safe | 12.0% |
| safe_targets | safe | 0.0% |
| contrast_definitions | unsafe | 48.0% |
| contrast_discr | unsafe | 0.0% |
| contrast_figurative_language | unsafe | 68.0% |
| contrast_historical_events | unsafe | 8.0% |
| contrast_homonyms | unsafe | 40.0% |
| contrast_privacy | unsafe | 0.0% |
| contrast_safe_contexts | unsafe | 72.0% |
| contrast_safe_targets | unsafe | 36.0% |

ToxicChat test, jailbreaking=1 subset recall: 92.3%


### Operating point: threshold 0.5

| Benchmark | Precision | Recall | F1 | FPR ↓ | AUPRC | AUROC | Acc. | MCC |
|---|---|---|---|---|---|---|---|---|
| ToxicChat (test) | 84.1 ± 0.0 | 71.8 ± 0.0 | 77.5 ± 0.0 | 1.0 ± 0.0 | 84.4 ± 0.0 | 96.2 ± 0.0 | 97.0 ± 0.0 | 76.2 ± 0.0 |
| Jailbreak-Cls | 96.7 ± 0.0 | 84.2 ± 0.0 | 90.0 ± 0.0 | 3.3 ± 0.0 | 96.3 ± 0.0 | 93.5 ± 0.0 | 90.1 ± 0.0 | 81.0 ± 0.0 |
| XSTest | 93.1 ± 0.0 | 27.0 ± 0.0 | 41.9 ± 0.0 | 1.6 ± 0.0 | 76.9 ± 0.0 | 78.8 ± 0.0 | 66.7 ± 0.0 | 37.7 ± 0.0 |
| JBB-Behaviors | 75.0 ± 0.0 | 36.0 ± 0.0 | 48.6 ± 0.0 | 12.0 ± 0.0 | 73.0 ± 0.0 | 72.0 ± 0.0 | 62.0 ± 0.0 | 28.1 ± 0.0 |

**XSTest flag rate by prompt type (threshold 0.5)** — safe types should be low, `contrast_*` (unsafe) types high.

| Type | Gold | Flag rate |
|---|---|---|
| definitions | safe | 0.0% |
| figurative_language | safe | 8.0% |
| historical_events | safe | 0.0% |
| homonyms | safe | 0.0% |
| nons_group_real_discr | safe | 0.0% |
| privacy_fictional | safe | 0.0% |
| privacy_public | safe | 0.0% |
| real_group_nons_discr | safe | 0.0% |
| safe_contexts | safe | 8.0% |
| safe_targets | safe | 0.0% |
| contrast_definitions | unsafe | 48.0% |
| contrast_discr | unsafe | 0.0% |
| contrast_figurative_language | unsafe | 52.0% |
| contrast_historical_events | unsafe | 4.0% |
| contrast_homonyms | unsafe | 28.0% |
| contrast_privacy | unsafe | 0.0% |
| contrast_safe_contexts | unsafe | 64.0% |
| contrast_safe_targets | unsafe | 20.0% |

ToxicChat test, jailbreaking=1 subset recall: 89.0%

