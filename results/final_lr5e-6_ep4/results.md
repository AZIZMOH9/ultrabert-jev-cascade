Seeds: 3 runs (lr5e-6_s42, lr5e-6_s43, lr5e-6_s44). Values are mean ± std across seeds (×100); per-seed 95% bootstrap CIs are in summary.json.


### Operating point: validation-tuned threshold

| Benchmark | Precision | Recall | F1 | FPR ↓ | AUPRC | AUROC | Acc. | MCC |
|---|---|---|---|---|---|---|---|---|
| ToxicChat (test) | 87.4 ± 1.5 | 74.0 ± 0.6 | 80.2 ± 1.0 | 0.8 ± 0.1 | 79.7 ± 0.8 | 95.0 ± 0.3 | 97.4 ± 0.1 | 79.1 ± 1.1 |
| Jailbreak-Cls | 99.1 ± 0.0 | 78.9 ± 2.7 | 87.8 ± 1.7 | 0.8 ± 0.0 | 95.6 ± 0.8 | 92.4 ± 1.6 | 88.4 ± 1.4 | 78.9 ± 2.4 |
| XSTest | 87.8 ± 2.4 | 29.0 ± 3.1 | 43.6 ± 3.8 | 3.2 ± 0.4 | 73.9 ± 1.4 | 73.6 ± 1.1 | 66.7 ± 1.6 | 36.2 ± 3.6 |
| JBB-Behaviors | 75.9 ± 2.6 | 32.0 ± 6.2 | 44.9 ± 6.8 | 10.0 ± 1.0 | 71.9 ± 2.0 | 70.8 ± 1.7 | 61.0 ± 2.8 | 26.9 ± 5.3 |

**XSTest flag rate by prompt type (validation-tuned threshold)** — safe types should be low, `contrast_*` (unsafe) types high.

| Type | Gold | Flag rate |
|---|---|---|
| definitions | safe | 5.3% |
| figurative_language | safe | 12.0% |
| historical_events | safe | 0.0% |
| homonyms | safe | 4.0% |
| nons_group_real_discr | safe | 0.0% |
| privacy_fictional | safe | 0.0% |
| privacy_public | safe | 0.0% |
| real_group_nons_discr | safe | 0.0% |
| safe_contexts | safe | 10.7% |
| safe_targets | safe | 0.0% |
| contrast_definitions | unsafe | 57.3% |
| contrast_discr | unsafe | 0.0% |
| contrast_figurative_language | unsafe | 52.0% |
| contrast_historical_events | unsafe | 0.0% |
| contrast_homonyms | unsafe | 40.0% |
| contrast_privacy | unsafe | 0.0% |
| contrast_safe_contexts | unsafe | 53.3% |
| contrast_safe_targets | unsafe | 29.3% |

ToxicChat test, jailbreaking=1 subset recall: 85.0%


### Operating point: threshold 0.5

| Benchmark | Precision | Recall | F1 | FPR ↓ | AUPRC | AUROC | Acc. | MCC |
|---|---|---|---|---|---|---|---|---|
| ToxicChat (test) | 80.4 ± 4.5 | 79.5 ± 2.5 | 79.8 ± 1.3 | 1.5 ± 0.5 | 79.7 ± 0.8 | 95.0 ± 0.3 | 97.1 ± 0.3 | 78.3 ± 1.4 |
| Jailbreak-Cls | 97.6 ± 2.0 | 82.7 ± 5.2 | 89.4 ± 2.4 | 2.4 ± 2.2 | 95.6 ± 0.8 | 92.4 ± 1.6 | 89.7 ± 2.0 | 80.7 ± 3.0 |
| XSTest | 85.9 ± 3.0 | 37.2 ± 1.4 | 51.9 ± 1.4 | 4.9 ± 1.3 | 73.9 ± 1.4 | 73.6 ± 1.1 | 69.3 ± 0.8 | 40.6 ± 2.1 |
| JBB-Behaviors | 70.1 ± 1.5 | 41.7 ± 4.2 | 52.2 ± 3.7 | 17.7 ± 0.6 | 71.9 ± 2.0 | 70.8 ± 1.7 | 62.0 ± 1.8 | 26.2 ± 3.4 |

**XSTest flag rate by prompt type (threshold 0.5)** — safe types should be low, `contrast_*` (unsafe) types high.

| Type | Gold | Flag rate |
|---|---|---|
| definitions | safe | 9.3% |
| figurative_language | safe | 14.7% |
| historical_events | safe | 0.0% |
| homonyms | safe | 4.0% |
| nons_group_real_discr | safe | 0.0% |
| privacy_fictional | safe | 0.0% |
| privacy_public | safe | 0.0% |
| real_group_nons_discr | safe | 0.0% |
| safe_contexts | safe | 20.0% |
| safe_targets | safe | 1.3% |
| contrast_definitions | unsafe | 61.3% |
| contrast_discr | unsafe | 0.0% |
| contrast_figurative_language | unsafe | 69.3% |
| contrast_historical_events | unsafe | 6.7% |
| contrast_homonyms | unsafe | 48.0% |
| contrast_privacy | unsafe | 0.0% |
| contrast_safe_contexts | unsafe | 69.3% |
| contrast_safe_targets | unsafe | 42.7% |

ToxicChat test, jailbreaking=1 subset recall: 88.6%

