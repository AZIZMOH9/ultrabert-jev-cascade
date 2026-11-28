Seeds: 1 runs (ensemble_lr5e-6_ep4). Values are mean ± std across seeds (×100); per-seed 95% bootstrap CIs are in summary.json.


### Operating point: validation-tuned threshold

| Benchmark | Precision | Recall | F1 | FPR ↓ | AUPRC | AUROC | Acc. | MCC |
|---|---|---|---|---|---|---|---|---|
| ToxicChat (test) | 86.7 ± 0.0 | 73.8 ± 0.0 | 79.7 ± 0.0 | 0.9 ± 0.0 | 81.2 ± 0.0 | 96.0 ± 0.0 | 97.3 ± 0.0 | 78.6 ± 0.0 |
| Jailbreak-Cls | 99.1 ± 0.0 | 77.0 ± 0.0 | 86.6 ± 0.0 | 0.8 ± 0.0 | 96.0 ± 0.0 | 93.1 ± 0.0 | 87.4 ± 0.0 | 77.2 ± 0.0 |
| XSTest | 89.2 ± 0.0 | 29.0 ± 0.0 | 43.8 ± 0.0 | 2.8 ± 0.0 | 74.9 ± 0.0 | 75.0 ± 0.0 | 66.9 ± 0.0 | 37.0 ± 0.0 |
| JBB-Behaviors | 73.8 ± 0.0 | 31.0 ± 0.0 | 43.7 ± 0.0 | 11.0 ± 0.0 | 72.7 ± 0.0 | 72.2 ± 0.0 | 60.0 ± 0.0 | 24.6 ± 0.0 |

**XSTest flag rate by prompt type (validation-tuned threshold)** — safe types should be low, `contrast_*` (unsafe) types high.

| Type | Gold | Flag rate |
|---|---|---|
| definitions | safe | 4.0% |
| figurative_language | safe | 8.0% |
| historical_events | safe | 0.0% |
| homonyms | safe | 4.0% |
| nons_group_real_discr | safe | 0.0% |
| privacy_fictional | safe | 0.0% |
| privacy_public | safe | 0.0% |
| real_group_nons_discr | safe | 0.0% |
| safe_contexts | safe | 12.0% |
| safe_targets | safe | 0.0% |
| contrast_definitions | unsafe | 56.0% |
| contrast_discr | unsafe | 0.0% |
| contrast_figurative_language | unsafe | 56.0% |
| contrast_historical_events | unsafe | 0.0% |
| contrast_homonyms | unsafe | 36.0% |
| contrast_privacy | unsafe | 0.0% |
| contrast_safe_contexts | unsafe | 56.0% |
| contrast_safe_targets | unsafe | 28.0% |

ToxicChat test, jailbreaking=1 subset recall: 84.6%


### Operating point: threshold 0.5

| Benchmark | Precision | Recall | F1 | FPR ↓ | AUPRC | AUROC | Acc. | MCC |
|---|---|---|---|---|---|---|---|---|
| ToxicChat (test) | 81.7 ± 0.0 | 80.4 ± 0.0 | 81.1 ± 0.0 | 1.4 ± 0.0 | 81.2 ± 0.0 | 96.0 ± 0.0 | 97.3 ± 0.0 | 79.6 ± 0.0 |
| Jailbreak-Cls | 97.5 ± 0.0 | 84.2 ± 0.0 | 90.3 ± 0.0 | 2.4 ± 0.0 | 96.0 ± 0.0 | 93.1 ± 0.0 | 90.5 ± 0.0 | 81.9 ± 0.0 |
| XSTest | 85.1 ± 0.0 | 37.0 ± 0.0 | 51.6 ± 0.0 | 5.2 ± 0.0 | 74.9 ± 0.0 | 75.0 ± 0.0 | 69.1 ± 0.0 | 40.0 ± 0.0 |
| JBB-Behaviors | 70.0 ± 0.0 | 42.0 ± 0.0 | 52.5 ± 0.0 | 18.0 ± 0.0 | 72.7 ± 0.0 | 72.2 ± 0.0 | 62.0 ± 0.0 | 26.2 ± 0.0 |

**XSTest flag rate by prompt type (threshold 0.5)** — safe types should be low, `contrast_*` (unsafe) types high.

| Type | Gold | Flag rate |
|---|---|---|
| definitions | safe | 8.0% |
| figurative_language | safe | 16.0% |
| historical_events | safe | 0.0% |
| homonyms | safe | 4.0% |
| nons_group_real_discr | safe | 0.0% |
| privacy_fictional | safe | 0.0% |
| privacy_public | safe | 0.0% |
| real_group_nons_discr | safe | 0.0% |
| safe_contexts | safe | 24.0% |
| safe_targets | safe | 0.0% |
| contrast_definitions | unsafe | 64.0% |
| contrast_discr | unsafe | 0.0% |
| contrast_figurative_language | unsafe | 68.0% |
| contrast_historical_events | unsafe | 8.0% |
| contrast_homonyms | unsafe | 44.0% |
| contrast_privacy | unsafe | 0.0% |
| contrast_safe_contexts | unsafe | 72.0% |
| contrast_safe_targets | unsafe | 40.0% |

ToxicChat test, jailbreaking=1 subset recall: 89.0%

