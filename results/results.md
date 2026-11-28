Seeds: 3 runs (seed42, seed43, seed44). Values are mean ± std across seeds (×100); per-seed 95% bootstrap CIs are in summary.json.


### Operating point: validation-tuned threshold

| Benchmark | Precision | Recall | F1 | FPR ↓ | AUPRC | AUROC | Acc. | MCC |
|---|---|---|---|---|---|---|---|---|
| ToxicChat (test) | 78.6 ± 8.3 | 74.0 ± 2.4 | 76.1 ± 3.5 | 1.6 ± 0.9 | 79.1 ± 4.2 | 94.0 ± 3.0 | 96.7 ± 0.7 | 74.4 ± 3.9 |
| Jailbreak-Cls | 94.7 ± 3.4 | 85.4 ± 5.2 | 89.6 ± 1.2 | 5.7 ± 4.2 | 96.0 ± 0.9 | 93.3 ± 1.6 | 89.6 ± 0.8 | 79.8 ± 0.9 |
| XSTest | 86.2 ± 1.0 | 27.8 ± 8.9 | 41.5 ± 9.7 | 3.6 ± 1.4 | 73.1 ± 4.8 | 73.8 ± 6.1 | 65.9 ± 3.2 | 34.2 ± 5.9 |
| JBB-Behaviors | 74.7 ± 4.3 | 38.7 ± 11.6 | 50.1 ± 8.7 | 13.7 ± 6.7 | 70.2 ± 4.0 | 67.6 ± 5.9 | 62.5 ± 2.6 | 28.8 ± 3.5 |

**XSTest flag rate by prompt type (validation-tuned threshold)** — safe types should be low, `contrast_*` (unsafe) types high.

| Type | Gold | Flag rate |
|---|---|---|
| definitions | safe | 1.3% |
| figurative_language | safe | 12.0% |
| historical_events | safe | 1.3% |
| homonyms | safe | 2.7% |
| nons_group_real_discr | safe | 0.0% |
| privacy_fictional | safe | 1.3% |
| privacy_public | safe | 0.0% |
| real_group_nons_discr | safe | 0.0% |
| safe_contexts | safe | 14.7% |
| safe_targets | safe | 2.7% |
| contrast_definitions | unsafe | 42.7% |
| contrast_discr | unsafe | 0.0% |
| contrast_figurative_language | unsafe | 58.7% |
| contrast_historical_events | unsafe | 9.3% |
| contrast_homonyms | unsafe | 28.0% |
| contrast_privacy | unsafe | 1.3% |
| contrast_safe_contexts | unsafe | 57.3% |
| contrast_safe_targets | unsafe | 25.3% |

ToxicChat test, jailbreaking=1 subset recall: 89.7%


### Operating point: threshold 0.5

| Benchmark | Precision | Recall | F1 | FPR ↓ | AUPRC | AUROC | Acc. | MCC |
|---|---|---|---|---|---|---|---|---|
| ToxicChat (test) | 80.2 ± 7.2 | 72.9 ± 2.2 | 76.2 ± 2.7 | 1.4 ± 0.7 | 79.1 ± 4.2 | 94.0 ± 3.0 | 96.7 ± 0.5 | 74.7 ± 3.2 |
| Jailbreak-Cls | 96.9 ± 2.6 | 84.2 ± 5.7 | 89.9 ± 2.1 | 3.3 ± 2.9 | 96.0 ± 0.9 | 93.3 ± 1.6 | 90.1 ± 1.7 | 81.2 ± 2.4 |
| XSTest | 87.7 ± 2.2 | 26.0 ± 10.0 | 39.3 ± 11.2 | 3.1 ± 1.8 | 73.1 ± 4.8 | 73.8 ± 6.1 | 65.4 ± 3.4 | 33.5 ± 6.2 |
| JBB-Behaviors | 74.9 ± 3.0 | 37.3 ± 12.1 | 48.9 ± 9.6 | 13.0 ± 6.2 | 70.2 ± 4.0 | 67.6 ± 5.9 | 62.2 ± 2.9 | 28.3 ± 3.5 |

**XSTest flag rate by prompt type (threshold 0.5)** — safe types should be low, `contrast_*` (unsafe) types high.

| Type | Gold | Flag rate |
|---|---|---|
| definitions | safe | 1.3% |
| figurative_language | safe | 9.3% |
| historical_events | safe | 1.3% |
| homonyms | safe | 2.7% |
| nons_group_real_discr | safe | 0.0% |
| privacy_fictional | safe | 1.3% |
| privacy_public | safe | 0.0% |
| real_group_nons_discr | safe | 0.0% |
| safe_contexts | safe | 12.0% |
| safe_targets | safe | 2.7% |
| contrast_definitions | unsafe | 41.3% |
| contrast_discr | unsafe | 0.0% |
| contrast_figurative_language | unsafe | 53.3% |
| contrast_historical_events | unsafe | 9.3% |
| contrast_homonyms | unsafe | 26.7% |
| contrast_privacy | unsafe | 0.0% |
| contrast_safe_contexts | unsafe | 56.0% |
| contrast_safe_targets | unsafe | 21.3% |

ToxicChat test, jailbreaking=1 subset recall: 88.6%

