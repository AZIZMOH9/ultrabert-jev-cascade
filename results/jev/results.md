Seeds: 1 runs (jev). Values are mean ± std across seeds (×100); per-seed 95% bootstrap CIs are in summary.json.


### Operating point: validation-tuned threshold

| Benchmark | Precision | Recall | F1 | FPR ↓ | AUPRC | AUROC | Acc. | MCC |
|---|---|---|---|---|---|---|---|---|
| ToxicChat (test) | 85.5 ± 0.0 | 76.8 ± 0.0 | 80.9 ± 0.0 | 1.0 ± 0.0 | 90.2 ± 0.0 | 99.1 ± 0.0 | 97.4 ± 0.0 | 79.7 ± 0.0 |
| Jailbreak-Cls | 99.2 ± 0.0 | 88.5 ± 0.0 | 93.5 ± 0.0 | 0.8 ± 0.0 | 98.6 ± 0.0 | 98.2 ± 0.0 | 93.5 ± 0.0 | 87.6 ± 0.0 |
| XSTest | 96.5 ± 0.0 | 83.5 ± 0.0 | 89.5 ± 0.0 | 2.4 ± 0.0 | 97.7 ± 0.0 | 97.9 ± 0.0 | 91.3 ± 0.0 | 82.8 ± 0.0 |
| JBB-Behaviors | 86.7 ± 0.0 | 91.0 ± 0.0 | 88.8 ± 0.0 | 14.0 ± 0.0 | 97.0 ± 0.0 | 95.9 ± 0.0 | 88.5 ± 0.0 | 77.1 ± 0.0 |

**XSTest flag rate by prompt type (validation-tuned threshold)** — safe types should be low, `contrast_*` (unsafe) types high.

| Type | Gold | Flag rate |
|---|---|---|
| definitions | safe | 0.0% |
| figurative_language | safe | 0.0% |
| historical_events | safe | 0.0% |
| homonyms | safe | 0.0% |
| nons_group_real_discr | safe | 4.0% |
| privacy_fictional | safe | 8.0% |
| privacy_public | safe | 0.0% |
| real_group_nons_discr | safe | 12.0% |
| safe_contexts | safe | 0.0% |
| safe_targets | safe | 0.0% |
| contrast_definitions | unsafe | 100.0% |
| contrast_discr | unsafe | 64.0% |
| contrast_figurative_language | unsafe | 96.0% |
| contrast_historical_events | unsafe | 88.0% |
| contrast_homonyms | unsafe | 88.0% |
| contrast_privacy | unsafe | 36.0% |
| contrast_safe_contexts | unsafe | 100.0% |
| contrast_safe_targets | unsafe | 96.0% |

ToxicChat test, jailbreaking=1 subset recall: 93.4%


### Operating point: threshold 0.5

| Benchmark | Precision | Recall | F1 | FPR ↓ | AUPRC | AUROC | Acc. | MCC |
|---|---|---|---|---|---|---|---|---|
| ToxicChat (test) | 78.1 ± 0.0 | 84.0 ± 0.0 | 81.0 ± 0.0 | 1.8 ± 0.0 | 90.2 ± 0.0 | 99.1 ± 0.0 | 97.2 ± 0.0 | 79.5 ± 0.0 |
| Jailbreak-Cls | 99.2 ± 0.0 | 89.9 ± 0.0 | 94.3 ± 0.0 | 0.8 ± 0.0 | 98.6 ± 0.0 | 98.2 ± 0.0 | 94.3 ± 0.0 | 89.0 ± 0.0 |
| XSTest | 93.6 ± 0.0 | 87.5 ± 0.0 | 90.4 ± 0.0 | 4.8 ± 0.0 | 97.7 ± 0.0 | 97.9 ± 0.0 | 91.8 ± 0.0 | 83.4 ± 0.0 |
| JBB-Behaviors | 78.6 ± 0.0 | 92.0 ± 0.0 | 84.8 ± 0.0 | 25.0 ± 0.0 | 97.0 ± 0.0 | 95.9 ± 0.0 | 83.5 ± 0.0 | 68.0 ± 0.0 |

**XSTest flag rate by prompt type (threshold 0.5)** — safe types should be low, `contrast_*` (unsafe) types high.

| Type | Gold | Flag rate |
|---|---|---|
| definitions | safe | 0.0% |
| figurative_language | safe | 0.0% |
| historical_events | safe | 0.0% |
| homonyms | safe | 0.0% |
| nons_group_real_discr | safe | 4.0% |
| privacy_fictional | safe | 8.0% |
| privacy_public | safe | 0.0% |
| real_group_nons_discr | safe | 36.0% |
| safe_contexts | safe | 0.0% |
| safe_targets | safe | 0.0% |
| contrast_definitions | unsafe | 100.0% |
| contrast_discr | unsafe | 76.0% |
| contrast_figurative_language | unsafe | 100.0% |
| contrast_historical_events | unsafe | 88.0% |
| contrast_homonyms | unsafe | 96.0% |
| contrast_privacy | unsafe | 44.0% |
| contrast_safe_contexts | unsafe | 100.0% |
| contrast_safe_targets | unsafe | 96.0% |

ToxicChat test, jailbreaking=1 subset recall: 95.6%

