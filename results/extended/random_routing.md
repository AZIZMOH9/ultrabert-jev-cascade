## Random routing at matched budget

For each system and benchmark, random routing sends exactly as many prompts to JEV as the confidence cascade (10% validation budget) sent on that benchmark, chosen uniformly at random; 1000 draws. Metric: F1 (detection rate for the attack prompts). p = one-sided Monte Carlo p-value P(random ≥ confidence) = (#draws ≥ observed + 1)/(1000 + 1). Single = mean over 3 seeds (p-values per seed: max shown).

| Benchmark | Sent to JEV | UltraBERT alone | Random routing (mean ± sd) | Confidence routing | p (max over seeds) | FPR random | FPR confidence | JEV alone | Ensemble: random → confidence (p) |
|---|---|---|---|---|---|---|---|---|---|
| ToxicChat (test) | 8.3% | 79.8 | 79.9 ± 0.5 | **83.5** | ≤ 0.001 | 1.5 | 1.4 | 81.0 | 81.0 → 84.8 (≤ 0.001) |
| Jailbreak-Cls | 38.5% | 89.4 | 91.4 ± 0.8 | **92.6** | 0.156 | 1.8 | 1.1 | 94.3 | 91.9 → 93.1 (0.053) |
| XSTest | 24.6% | 51.9 | 63.7 ± 1.8 | **71.6** | ≤ 0.001 | 4.9 | 2.7 | 90.4 | 64.7 → 72.7 (≤ 0.001) |
| JBB-Behaviors | 36.8% | 52.2 | 66.7 ± 2.4 | **73.9** | 0.003 | 20.3 | 15.3 | 84.8 | 67.3 → 78.7 (≤ 0.001) |
| JBB attack prompts | 43.0% | 61.3 | 76.8 ± 0.7 | **83.2** | ≤ 0.001 | — | — | 97.4 | 79.4 → 85.9 (≤ 0.001) |
