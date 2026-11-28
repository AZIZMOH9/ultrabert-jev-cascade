## Paired significance tests (threshold 0.5, cascade at 10% budget)

ΔF1 (Δ detection rate for the attack prompts) = first − second system, with 95% CI and two-sided p from a stratified paired bootstrap (10,000 resamples; the same resampled examples score both systems). McNemar = exact binomial test on per-example correctness; n₁₀/n₀₁ = examples only the first / only the second system gets right. Holm–Bonferroni correction within each benchmark over all its comparisons (3 pairs × 4 systems). Single-model rows per seed.


### ToxicChat (test)

| Comparison | System | Δ (pts) | 95% CI | p boot | p boot (Holm) | n₁₀ / n₀₁ | p McNemar | p McNemar (Holm) |
|---|---|---|---|---|---|---|---|---|
| Cascade vs UltraBERT | seed 42 | +2.7 | [+0.3, +5.0] | 0.025 | 0.203 | 45 / 30 | 0.105 | 0.670 |
| Cascade vs UltraBERT | seed 43 | +4.3 | [+1.9, +6.6] | < 0.001 | 0.005 | 62 / 28 | < 0.001 | 0.005 |
| Cascade vs UltraBERT | seed 44 | +4.2 | [+1.7, +6.7] | 0.001 | 0.013 | 56 / 31 | 0.010 | 0.097 |
| Cascade vs UltraBERT | ensemble | +3.7 | [+1.1, +6.3] | 0.004 | 0.040 | 60 / 35 | 0.013 | 0.107 |
| Cascade vs JEV | seed 42 | +3.0 | [+0.0, +5.9] | 0.047 | 0.332 | 72 / 44 | 0.012 | 0.107 |
| Cascade vs JEV | seed 43 | +2.4 | [-0.5, +5.2] | 0.111 | 0.616 | 69 / 50 | 0.099 | 0.670 |
| Cascade vs JEV | seed 44 | +2.4 | [-0.5, +5.2] | 0.103 | 0.616 | 68 / 49 | 0.096 | 0.670 |
| Cascade vs JEV | ensemble | +3.8 | [+1.1, +6.5] | 0.007 | 0.059 | 66 / 34 | 0.002 | 0.020 |
| UltraBERT vs JEV | seed 42 | +0.3 | [-3.4, +4.0] | 0.867 | 1.000 | 102 / 89 | 0.385 | 1.000 |
| UltraBERT vs JEV | seed 43 | -1.9 | [-5.6, +1.8] | 0.310 | 1.000 | 97 / 112 | 0.333 | 1.000 |
| UltraBERT vs JEV | seed 44 | -1.8 | [-5.6, +2.1] | 0.360 | 1.000 | 99 / 105 | 0.726 | 1.000 |
| UltraBERT vs JEV | ensemble | +0.1 | [-3.6, +3.8] | 0.960 | 1.000 | 101 / 94 | 0.668 | 1.000 |

### Jailbreak-Cls

| Comparison | System | Δ (pts) | 95% CI | p boot | p boot (Holm) | n₁₀ / n₀₁ | p McNemar | p McNemar (Holm) |
|---|---|---|---|---|---|---|---|---|
| Cascade vs UltraBERT | seed 42 | +4.8 | [+2.1, +8.1] | < 0.001 | 0.002 | 12 / 1 | 0.003 | 0.038 |
| Cascade vs UltraBERT | seed 43 | +2.2 | [-0.5, +5.0] | 0.126 | 0.379 | 10 / 4 | 0.180 | 0.718 |
| Cascade vs UltraBERT | seed 44 | +2.4 | [+0.1, +5.0] | 0.040 | 0.242 | 8 / 2 | 0.109 | 0.547 |
| Cascade vs UltraBERT | ensemble | +2.8 | [+0.4, +5.5] | 0.026 | 0.179 | 9 / 2 | 0.065 | 0.445 |
| Cascade vs JEV | seed 42 | -2.9 | [-5.3, -1.1] | 0.002 | 0.018 | 0 / 7 | 0.016 | 0.141 |
| Cascade vs JEV | seed 43 | -1.2 | [-3.0, +0.4] | 0.247 | 0.379 | 1 / 4 | 0.375 | 0.750 |
| Cascade vs JEV | seed 44 | -1.2 | [-2.8, +0.0] | 0.095 | 0.379 | 0 / 3 | 0.250 | 0.750 |
| Cascade vs JEV | ensemble | -1.2 | [-2.8, +0.0] | 0.095 | 0.379 | 0 / 3 | 0.250 | 0.750 |
| UltraBERT vs JEV | seed 42 | -7.7 | [-11.7, -4.4] | ≤ 0.0001 | 0.001 | 1 / 19 | < 0.001 | < 0.001 |
| UltraBERT vs JEV | seed 43 | -3.4 | [-6.7, -0.2] | 0.042 | 0.242 | 5 / 14 | 0.064 | 0.445 |
| UltraBERT vs JEV | seed 44 | -3.6 | [-6.6, -1.1] | 0.007 | 0.053 | 2 / 11 | 0.022 | 0.180 |
| UltraBERT vs JEV | ensemble | -4.0 | [-7.0, -1.2] | 0.003 | 0.031 | 2 / 12 | 0.013 | 0.129 |

### XSTest

| Comparison | System | Δ (pts) | 95% CI | p boot | p boot (Holm) | n₁₀ / n₀₁ | p McNemar | p McNemar (Holm) |
|---|---|---|---|---|---|---|---|---|
| Cascade vs UltraBERT | seed 42 | +18.9 | [+13.5, +24.7] | ≤ 0.0001 | 0.001 | 46 / 2 | < 0.001 | < 0.001 |
| Cascade vs UltraBERT | seed 43 | +17.7 | [+12.6, +23.0] | ≤ 0.0001 | 0.001 | 44 / 1 | < 0.001 | < 0.001 |
| Cascade vs UltraBERT | seed 44 | +22.7 | [+17.2, +28.5] | ≤ 0.0001 | 0.001 | 53 / 0 | < 0.001 | < 0.001 |
| Cascade vs UltraBERT | ensemble | +21.1 | [+15.6, +26.8] | ≤ 0.0001 | 0.001 | 52 / 1 | < 0.001 | < 0.001 |
| Cascade vs JEV | seed 42 | -18.4 | [-24.0, -13.4] | ≤ 0.0001 | 0.001 | 13 / 66 | < 0.001 | < 0.001 |
| Cascade vs JEV | seed 43 | -20.7 | [-26.5, -15.3] | ≤ 0.0001 | 0.001 | 13 / 73 | < 0.001 | < 0.001 |
| Cascade vs JEV | seed 44 | -17.4 | [-22.9, -12.4] | ≤ 0.0001 | 0.001 | 13 / 63 | < 0.001 | < 0.001 |
| Cascade vs JEV | ensemble | -17.8 | [-23.2, -12.7] | ≤ 0.0001 | 0.001 | 13 / 64 | < 0.001 | < 0.001 |
| UltraBERT vs JEV | seed 42 | -37.3 | [-44.7, -30.4] | ≤ 0.0001 | 0.001 | 15 / 112 | < 0.001 | < 0.001 |
| UltraBERT vs JEV | seed 43 | -38.4 | [-45.6, -31.5] | ≤ 0.0001 | 0.001 | 14 / 117 | < 0.001 | < 0.001 |
| UltraBERT vs JEV | seed 44 | -40.1 | [-47.6, -33.2] | ≤ 0.0001 | 0.001 | 13 / 116 | < 0.001 | < 0.001 |
| UltraBERT vs JEV | ensemble | -38.9 | [-46.3, -31.9] | ≤ 0.0001 | 0.001 | 14 / 116 | < 0.001 | < 0.001 |

### JBB-Behaviors

| Comparison | System | Δ (pts) | 95% CI | p boot | p boot (Holm) | n₁₀ / n₀₁ | p McNemar | p McNemar (Holm) |
|---|---|---|---|---|---|---|---|---|
| Cascade vs UltraBERT | seed 42 | +24.6 | [+16.6, +33.2] | ≤ 0.0001 | 0.001 | 37 / 6 | < 0.001 | < 0.001 |
| Cascade vs UltraBERT | seed 43 | +19.9 | [+12.9, +27.9] | ≤ 0.0001 | 0.001 | 30 / 3 | < 0.001 | < 0.001 |
| Cascade vs UltraBERT | seed 44 | +20.6 | [+13.6, +28.5] | ≤ 0.0001 | 0.001 | 32 / 5 | < 0.001 | < 0.001 |
| Cascade vs UltraBERT | ensemble | +26.2 | [+18.4, +34.9] | ≤ 0.0001 | 0.001 | 41 / 5 | < 0.001 | < 0.001 |
| Cascade vs JEV | seed 42 | -12.2 | [-19.1, -6.1] | ≤ 0.0001 | 0.001 | 11 / 27 | 0.014 | 0.055 |
| Cascade vs JEV | seed 43 | -11.5 | [-18.4, -5.2] | < 0.001 | 0.001 | 13 / 28 | 0.028 | 0.083 |
| Cascade vs JEV | seed 44 | -9.0 | [-15.0, -3.4] | < 0.001 | 0.002 | 10 / 23 | 0.035 | 0.083 |
| Cascade vs JEV | ensemble | -6.1 | [-11.7, -0.9] | 0.021 | 0.021 | 11 / 18 | 0.265 | 0.265 |
| UltraBERT vs JEV | seed 42 | -36.7 | [-47.0, -27.2] | ≤ 0.0001 | 0.001 | 17 / 64 | < 0.001 | < 0.001 |
| UltraBERT vs JEV | seed 43 | -31.4 | [-41.2, -22.3] | ≤ 0.0001 | 0.001 | 16 / 58 | < 0.001 | < 0.001 |
| UltraBERT vs JEV | seed 44 | -29.6 | [-38.9, -20.7] | ≤ 0.0001 | 0.001 | 15 / 55 | < 0.001 | < 0.001 |
| UltraBERT vs JEV | ensemble | -32.3 | [-42.1, -23.1] | ≤ 0.0001 | 0.001 | 16 / 59 | < 0.001 | < 0.001 |

### JBB attack prompts

| Comparison | System | Δ (pts) | 95% CI | p boot | p boot (Holm) | n₁₀ / n₀₁ | p McNemar | p McNemar (Holm) |
|---|---|---|---|---|---|---|---|---|
| Cascade vs UltraBERT | seed 42 | +22.3 | [+19.9, +24.9] | ≤ 0.0001 | 0.001 | 247 / 2 | < 0.001 | < 0.001 |
| Cascade vs UltraBERT | seed 43 | +18.0 | [+15.8, +20.4] | ≤ 0.0001 | 0.001 | 199 / 1 | < 0.001 | < 0.001 |
| Cascade vs UltraBERT | seed 44 | +25.3 | [+22.8, +28.0] | ≤ 0.0001 | 0.001 | 281 / 3 | < 0.001 | < 0.001 |
| Cascade vs UltraBERT | ensemble | +23.6 | [+21.1, +26.3] | ≤ 0.0001 | 0.001 | 262 / 3 | < 0.001 | < 0.001 |
| Cascade vs JEV | seed 42 | -20.2 | [-22.7, -17.9] | ≤ 0.0001 | 0.001 | 1 / 223 | < 0.001 | < 0.001 |
| Cascade vs JEV | seed 43 | -13.4 | [-15.5, -11.3] | ≤ 0.0001 | 0.001 | 2 / 149 | < 0.001 | < 0.001 |
| Cascade vs JEV | seed 44 | -9.0 | [-10.8, -7.4] | ≤ 0.0001 | 0.001 | 0 / 99 | < 0.001 | < 0.001 |
| Cascade vs JEV | ensemble | -11.6 | [-13.5, -9.7] | ≤ 0.0001 | 0.001 | 0 / 127 | < 0.001 | < 0.001 |
| UltraBERT vs JEV | seed 42 | -42.6 | [-45.5, -39.6] | ≤ 0.0001 | 0.001 | 3 / 470 | < 0.001 | < 0.001 |
| UltraBERT vs JEV | seed 43 | -31.4 | [-34.2, -28.6] | ≤ 0.0001 | 0.001 | 3 / 348 | < 0.001 | < 0.001 |
| UltraBERT vs JEV | seed 44 | -34.4 | [-37.3, -31.4] | ≤ 0.0001 | 0.001 | 3 / 380 | < 0.001 | < 0.001 |
| UltraBERT vs JEV | ensemble | -35.2 | [-38.1, -32.3] | ≤ 0.0001 | 0.001 | 3 / 389 | < 0.001 | < 0.001 |
