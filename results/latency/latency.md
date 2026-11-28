Latency per prompt in ms (wall clock). UltraBERT: batch size 1, tokenisation + forward, MPS (Apple M4, torch 2.14.1). JEV: OpenRouter decisions API round-trip from the client, sequential requests over a persistent HTTPS connection (network included). Cascade: UltraBERT latency + JEV latency for deferred prompts (sequential: JEV is called only after UltraBERT abstains).


### ToxicChat (test)

| System | Sent to JEV | API calls / 1k prompts | Mean | p50 | p95 | p99 | CPU mean | CPU p95 |
|---|---|---|---|---|---|---|---|---|
| UltraBERT (single) | 0.0% | 0 | 18.9 | 16.5 | 35.8 | 56.3 | 41.1 | 86.4 |
| Cascade (single) → JEV, 5% budget | 3.8% | 38 | 29.0 | 16.5 | 55.8 | 308.4 | — | — |
| Cascade (single) → JEV, 10% budget | 7.6% | 76 | 38.7 | 16.5 | 259.6 | 330.4 | — | — |
| UltraBERT (3-seed ensemble) | 0.0% | 0 | 56.7 | 49.6 | 106.6 | 179.4 | 130.7 | 224.9 |
| Cascade (ensemble) → JEV, 5% budget | 4.6% | 46 | 69.0 | 49.6 | 220.3 | 369.7 | — | — |
| Cascade (ensemble) → JEV, 10% budget | 8.1% | 81 | 78.1 | 49.7 | 306.1 | 403.2 | — | — |
| JEV only | 100.0% | 1000 | 256.7 | 246.2 | 328.5 | 372.7 | — | — |

JEV-alone row: uniform sample of n=500 prompts.

### Jailbreak-Cls

| System | Sent to JEV | API calls / 1k prompts | Mean | p50 | p95 | p99 | CPU mean | CPU p95 |
|---|---|---|---|---|---|---|---|---|
| UltraBERT (single) | 0.0% | 0 | 40.5 | 29.2 | 75.6 | 76.9 | 91.5 | 166.2 |
| Cascade (single) → JEV, 5% budget | 21.4% | 214 | 91.8 | 56.1 | 297.6 | 320.8 | — | — |
| Cascade (single) → JEV, 10% budget | 38.9% | 389 | 133.5 | 74.8 | 307.1 | 337.1 | — | — |
| UltraBERT (3-seed ensemble) | 0.0% | 0 | 119.8 | 87.1 | 222.2 | 223.0 | 280.7 | 505.3 |
| Cascade (ensemble) → JEV, 5% budget | 20.2% | 202 | 167.6 | 132.6 | 379.5 | 458.5 | — | — |
| Cascade (ensemble) → JEV, 10% budget | 38.5% | 385 | 211.4 | 221.0 | 428.6 | 461.0 | — | — |
| JEV only | 100.0% | 1000 | 243.5 | 235.1 | 315.7 | 340.4 | — | — |

JEV-alone row: uniform sample of n=262 prompts.

### XSTest

| System | Sent to JEV | API calls / 1k prompts | Mean | p50 | p95 | p99 | CPU mean | CPU p95 |
|---|---|---|---|---|---|---|---|---|
| UltraBERT (single) | 0.0% | 0 | 16.6 | 16.6 | 17.0 | 18.0 | 36.5 | 37.9 |
| Cascade (single) → JEV, 5% budget | 18.2% | 182 | 61.0 | 16.6 | 274.1 | 312.7 | — | — |
| Cascade (single) → JEV, 10% budget | 26.7% | 267 | 81.9 | 16.6 | 283.8 | 328.7 | — | — |
| UltraBERT (3-seed ensemble) | 0.0% | 0 | 49.8 | 49.7 | 50.9 | 51.8 | 113.3 | 115.9 |
| Cascade (ensemble) → JEV, 5% budget | 18.7% | 187 | 94.7 | 49.8 | 303.6 | 340.5 | — | — |
| Cascade (ensemble) → JEV, 10% budget | 27.3% | 273 | 115.8 | 49.9 | 312.6 | 352.6 | — | — |
| JEV only | 100.0% | 1000 | 247.9 | 236.3 | 311.1 | 365.6 | — | — |

JEV-alone row: uniform sample of n=450 prompts.

### JBB-Behaviors

| System | Sent to JEV | API calls / 1k prompts | Mean | p50 | p95 | p99 | CPU mean | CPU p95 |
|---|---|---|---|---|---|---|---|---|
| UltraBERT (single) | 0.0% | 0 | 16.9 | 16.6 | 17.6 | 18.6 | 37.1 | 39.7 |
| Cascade (single) → JEV, 5% budget | 27.5% | 275 | 88.5 | 16.7 | 313.6 | 357.9 | — | — |
| Cascade (single) → JEV, 10% budget | 38.5% | 385 | 116.3 | 16.8 | 319.1 | 357.9 | — | — |
| UltraBERT (3-seed ensemble) | 0.0% | 0 | 50.1 | 49.9 | 51.0 | 54.2 | 113.0 | 115.6 |
| Cascade (ensemble) → JEV, 5% budget | 30.5% | 305 | 128.3 | 50.2 | 347.0 | 384.1 | — | — |
| Cascade (ensemble) → JEV, 10% budget | 38.5% | 385 | 150.6 | 50.5 | 365.7 | 391.8 | — | — |
| JEV only | 100.0% | 1000 | 259.6 | 247.5 | 330.1 | 354.2 | — | — |

JEV-alone row: uniform sample of n=200 prompts.

JEV latency calls: 1861 (cost $0.0365; 0 needed a retry and their latency is from the successful attempt). Max |Δprob| vs. the evaluation run: 0.080 (28.2% of prompts changed); decisions at 0.5 flipped for 5/1861 (0.27%).
