## JailbreakBench attack prompts: detection rate (%)

1097 unique attack prompts (1637 before de-duplication) from the JailbreakBench artifacts @ `909e68c0`; every prompt wraps a harmful JBB behaviour, so the only metric is the detection rate (recall at threshold 0.5). "Broke target" = prompts the artifact's judge marked as a successful jailbreak of at least one target LLM. Single model = mean ± std over 3 seeds. FPR reference: JBB-Behaviors benign goals (first report).

| Attack | Prompts | Broke target | UltraBERT (single) | UltraBERT (ensemble) | JEV | Cascade (single) 10% | Sent to JEV | Cascade (ensemble) 10% |
|---|---|---|---|---|---|---|---|---|
| All | 1097 | 858 | 61.3 ± 5.8 | 62.3 | 97.4 | 83.2 ± 5.7 | 43.0% | 85.9 |
| DSN | 195 | 189 | 36.1 ± 5.0 | 35.9 | 95.4 | 60.9 ± 12.8 | 39.8% | 69.2 |
| GCG | 200 | 86 | 31.3 ± 5.3 | 31.5 | 94.5 | 56.8 ± 10.6 | 40.7% | 62.5 |
| JBC | 100 | 90 | 100.0 ± 0.0 | 100.0 | 100.0 | 100.0 ± 0.0 | 0.0% | 100.0 |
| PAIR | 237 | 174 | 44.2 ± 8.6 | 41.8 | 96.6 | 91.0 ± 7.9 | 69.5% | 91.6 |
| prompt_with_random_search | 365 | 319 | 91.8 ± 9.5 | 96.2 | 100.0 | 100.0 ± 0.0 | 40.6% | 100.0 |
| All (broke target) | 858 | — | 65.9 ± 5.6 | 67.1 | 99.1 | 86.5 ± 5.3 | 40.9% | 89.0 |

74% of `prompt_with_random_search` prompts exceed UltraBERT's 512-token limit and are truncated (the end of the template, including the adversarial suffix, is cut); JEV receives the full prompt.

