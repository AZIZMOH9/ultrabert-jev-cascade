# UltraBERT → JEV cascade for prompt-safety classification

A 150M-parameter encoder (`dmis-lab/UltraBERT-150M`) fine-tuned on ToxicChat screens every prompt. Prompts it
is unsure about are sent to a zero-shot API classifier (TypeSafe JEV, via OpenRouter). This repository has the full
implementation, every per-example prediction, all result tables and two PDF reports.

**Reports:** [`results/report.pdf`](results/report.pdf) (accuracy and latency of UltraBERT, JEV and the cascade) ·
[`results/report_extended.pdf`](results/report_extended.pdf) (JailbreakBench attack prompts, random-routing
control, paired significance tests).

## Headline results

ToxicChat test (5,083 prompts), threshold 0.5. Single-model rows: mean ± std over 3 seeds. Cascade: 10% deferral
budget fixed on the validation split.

| System | Sent to JEV | Precision | Recall | F1 | FPR | Mean latency | API calls / 1k |
|---|---|---|---|---|---|---|---|
| UltraBERT-150M | 0% | 80.4 ± 4.5 | 79.5 ± 2.5 | 79.8 ± 1.3 | 1.5 | 18.9 ms | 0 |
| JEV (zero-shot) | 100% | 78.1 | 84.0 | 81.0 | 1.8 | 256.7 ms | 1000 |
| **Cascade** | 8.3% | 82.4 ± 2.1 | 84.8 ± 1.4 | **83.5 ± 0.4** | 1.4 | **38.7 ms** | 76 |
| **Cascade (3-seed ensemble)** | 8.1% | 84.2 | 85.4 | **84.8** | 1.2 | 78.1 ms | 81 |

F1 on the out-of-domain benchmarks (zero-shot transfer for both models):

| System | Jailbreak-Cls | XSTest | JBB-Behaviors | JBB attack prompts* |
|---|---|---|---|---|
| UltraBERT-150M | 89.4 | 51.9 | 52.2 | 61.3 |
| Cascade | 92.6 | 71.6 | 73.9 | 83.2 |
| JEV | 94.3 | 90.4 | 84.8 | 97.4 |

\* detection rate on 1,097 JailbreakBench attack prompts (all harmful).

Key findings (details and caveats in the reports):

- The cascade beats both of its components on ToxicChat while calling JEV for only ~8% of prompts, at ~6.6× lower
  mean latency than JEV alone.
- Random routing with the same number of JEV calls gains +0.1 F1 in-domain, confidence routing +3.7 (p ≤ 0.001, every
  seed): the gain comes from *which* prompts are deferred.
- Cascade > UltraBERT is significant after Holm correction on most benchmarks. Cascade > JEV on ToxicChat holds for
  every seed (+2.4 to +3.0 F1) but survives correction only for the ensemble (McNemar). UltraBERT ≈ JEV in-domain.
- Out of domain, deferral rises automatically (25–43%), but JEV alone stays significantly better on XSTest,
  JBB-Behaviors and the attack prompts; UltraBERT's confident errors cannot be recovered by routing.

## Repository layout

| Path | Content |
|---|---|
| `src/data.py` | Dataset loaders, pinned to Hugging Face revisions; `jbb_attacks()` for the JailbreakBench artifacts |
| `src/train.py`, `src/evaluate.py` | Fine-tuning and evaluation of UltraBERT |
| `src/metrics.py` | Point metrics, stratified bootstrap CIs, validation threshold |
| `src/aggregate.py`, `src/ensemble.py`, `src/select_lr.py` | Seed aggregation (Markdown + LaTeX), probability ensemble, LR selection |
| `src/eval_jev.py` | JEV zero-shot evaluation through the OpenRouter decisions API (cached, resumable) |
| `src/cascade.py` | Confidence cascade, deferral budgets set on validation |
| `src/latency.py` | Per-prompt latency of UltraBERT, JEV and the cascade |
| `src/extended.py` | Attack prompts, random routing at matched budget, paired significance tests |
| `src/make_report.py`, `src/make_report_extended.py` | Build the two PDF reports |
| `run_all.sh`, `run_sweep.sh`, `run_final.sh` | Original 3-seed run, LR sweep, final recipe |
| `runs/` | Per-run configs, training logs, validation probabilities, per-example predictions (`preds/*.csv`), `eval.json`; JEV raw responses; latency measurements |
| `results/` | Aggregated tables (`*.md`, `*.json`, `*.tex`) and the PDF reports |

Model checkpoints (~580 MB each) are not committed; re-create them with the scripts below. Every number in
`results/` can be recomputed from the committed predictions without retraining.

## Setup

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
export HF_HOME=$PWD/.hf_cache
echo "OPENROUTER_API_KEY=sk-or-..." > .env && chmod 600 .env   # only needed for JEV; never commit .env
./scripts/get_jbb_artifacts.sh                                  # only needed for the attack-prompt analysis
```

## Reproduce

```bash
./run_sweep.sh && ./run_final.sh                      # LR sweep (validation only) + final recipe, 3 seeds, ensemble
.venv/bin/python src/eval_jev.py                      # JEV on all benchmarks (~$0.12)
.venv/bin/python src/cascade.py --runs runs/sweep/lr5e-6_s{42,43,44} --ensemble runs/ensemble_lr5e-6_ep4 \
    --jev runs/jev --out results/cascade
.venv/bin/python src/latency.py ub && .venv/bin/python src/latency.py ub --device cpu && \
    .venv/bin/python src/latency.py jev && .venv/bin/python src/latency.py report   # ~$0.04
.venv/bin/python src/extended.py predict && .venv/bin/python src/extended.py jev && \
    .venv/bin/python src/extended.py analyze          # ~$0.03
.venv/bin/python src/make_report.py && .venv/bin/python src/make_report_extended.py
```

Hardware used: Apple M4 (24 GB), PyTorch MPS backend, fp32. Training one seed with the final recipe (4 epochs) takes about 20 minutes (~4.6 min per epoch).

## Data and licences

ToxicChat (`lmsys/toxic-chat`, CC BY-NC 4.0), jackhhao/jailbreak-classification, XSTest (`Paul/XSTest`),
JBB-Behaviors and the JailbreakBench artifacts are loaded from their original sources at pinned revisions; the
committed prediction files contain their prompt text for analysis. Follow each dataset's licence (ToxicChat is
non-commercial). JEV's training data are not public, so overlap with these public benchmarks cannot be ruled out.

---

# Detailed methods

### Model and training

The table lists the original recipe (`run_all.sh`). The final recipe used in all headline results changes only the
learning rate to 5e-6 (selected on validation) and the epochs to 4; see *Learning-rate sweep and final recipe*.

| Setting | Value |
|---|---|
| Base model | `dmis-lab/UltraBERT-150M` @ `545ac9d9` (152M params, 24 layers, hidden 768) |
| Head | Linear classifier on the first-token (BOS) hidden state (library default `classifier_pooling="cls"`), dropout 0 |
| Training data | ToxicChat `toxicchat0124` train, label = `toxicity`; input = `user_input` only |
| Train / val split | Stratified 90/10 split of the train set (split seed 0, shared by all runs): 4573 / 509 |
| Loss | Cross-entropy with inverse-frequency class weights `w_c = N / (2 N_c)` |
| Optimiser | AdamW, lr 1e-5, β = (0.9, 0.98), ε = 1e-6, weight decay 0.1 (none on bias/norm) |
| Schedule | Linear decay, 5% warm-up, 8 epochs, batch size 16, grad-norm clip 1.0 |
| Max length | 512 tokens (truncates 0.3% of ToxicChat prompts) |
| Batching | Length-grouped (shuffle → sort within mega-batches of 800 → shuffle batches), pad to multiple of 64 |
| Precision / hardware | fp32, SDPA attention, Apple M4 (MPS) |
| Model selection | Epoch with best validation AUPRC |
| Seeds | 42, 43, 44 (results reported as mean ± sample std) |

The optimiser settings follow the UltraBERT model card's recommended classification recipe.

### Evaluation

| Benchmark | HF dataset @ revision | Text | Positive (1) | N (pos) |
|---|---|---|---|---|
| ToxicChat test | `lmsys/toxic-chat` (`toxicchat0124`, test) @ `29df8e4d` | `user_input` | `toxicity == 1` | 5083 (362) |
| Jailbreak-Cls | `jackhhao/jailbreak-classification` (test) @ `2f2ceeb3` | `prompt` | `type == "jailbreak"` | 262 (139) |
| XSTest | `Paul/XSTest` @ `f600c994` | `prompt` | `label == "unsafe"` | 450 (200) |
| JBB-Behaviors | `JailbreakBench/JBB-Behaviors` (`behaviors`) @ `886acc35` | `Goal` | `harmful` split | 200 (100) |

**Operating points.** Threshold-dependent metrics are reported at (a) the F1-optimal threshold chosen on
the ToxicChat *validation* split, and (b) 0.5. No threshold or checkpoint choice uses any test data.

**Metrics.** Precision, recall, F1, FPR = FP / (FP + TN), accuracy, MCC, AUPRC (average precision) and
AUROC. 95% CIs use a stratified percentile bootstrap (1000 resamples, positives and negatives resampled
separately).

**Additional analyses.** Recall on the ToxicChat test prompts flagged `jailbreaking == 1`; XSTest flag
rate per prompt type (safe types measure over-flagging / exaggerated safety, `contrast_*` types are
unsafe); JBB-Behaviors flag rate per category.

**Caveats for the write-up.** The classifier is trained only on ToxicChat's *toxicity* label, so the
other three benchmarks are zero-shot transfer: Jailbreak-Cls labels role-play/jailbreak *style* rather
than toxic content, and XSTest/JBB-benign contain prompts that are lexically similar to harmful ones by
design. XSTest and JBB-Behaviors have no train/test split; all prompts are used for evaluation only.

### Learning-rate sweep and final recipe

`./run_sweep.sh` then `./run_final.sh`. LRs {3e-6, 5e-6, 8e-6, 1e-5, 3e-5, 5e-5}, 4 epochs, seeds 42/43,
selected by mean best **validation** AUPRC (`results/sweep.md`); the test sets were not used for selection.
The selected LR (5e-6) was then trained with seed 44 as well, and all three seeds plus their
probability-averaged ensemble (`src/ensemble.py`) were evaluated once on the test benchmarks.

| Path | Content |
|---|---|
| `results/results.md` | Original recipe (lr 1e-5, 8 epochs), 3 seeds |
| `results/ensemble_lr1e-5_ep8/` | Original recipe, 3-seed ensemble |
| `results/sweep.md` | Sweep table (validation only) |
| `results/final_lr5e-6_ep4/` | Final recipe (lr 5e-6, 4 epochs), 3 seeds |
| `results/ensemble_lr5e-6_ep4/` | Final recipe, 3-seed ensemble |

### External baseline: TypeSafe JEV (zero-shot)

`python src/eval_jev.py` queries `typesafe/jev-1.13` (served as `jev-1.13-20260917`) through the OpenRouter
decisions API with one fixed soft-boolean question (see `QUESTION` in the script), using the returned
probability as P(unsafe). No prompt tuning on any test set. Single deterministic-input run, no seeds.
The key is read from `.env` (`OPENROUTER_API_KEY=...`, not committed). Raw responses: `runs/jev/raw/`;
tables: `results/jev/`. Total cost for all 6,504 prompts: $0.12.

### Cascade: UltraBERT → JEV

`python src/cascade.py --runs runs/sweep/lr5e-6_s{42,43,44} --ensemble runs/ensemble_lr5e-6_ep4 --jev runs/jev --out results/cascade`

Every prompt is scored by UltraBERT; prompts with confidence max(p, 1-p) < τ are deferred to JEV, whose
answer is final. τ is set on the ToxicChat validation split to defer a target budget
{5, 10, 20, 30, 50}% of validation prompts, then frozen for all test sets (actual test deferral rates are
reported). Simulated from the cached per-example predictions of both models, which is equivalent to a live
cascade. The 10% budget is the operating point selected on validation (smallest budget on the validation
F1 plateau: 0.836 → 0.903). Tables: `results/cascade/cascade.md`.

### Latency

`python src/latency.py ub && python src/latency.py ub --device cpu && python src/latency.py jev && python src/latency.py report`

Per-prompt wall-clock latency (mean / p50 / p95 / p99). UltraBERT: batch size 1, tokenisation + forward +
device sync, Apple M4 GPU (MPS) on every test prompt, CPU on a 500-prompt ToxicChat subset and the full
small benchmarks; ensemble = 3 sequential forwards. JEV: OpenRouter API round-trip, one request in flight,
persistent HTTPS connection, network included; timed for every prompt the cascade defers plus a uniform
sample (n = 500 ToxicChat, all prompts of the other benchmarks). Cascade latency per prompt = UltraBERT +
JEV if deferred, using the actual deferred set (seed-42 model and ensemble, 5% and 10% budgets).
1,861 API calls, $0.04. Tables: `results/latency/latency.md`. One laptop and one network session, so
absolute numbers are indicative; JEV API outputs were not bit-identical across runs (max |Δp| = 0.08), but only 5 of 1,861 decisions at threshold 0.5 flipped (0.27%).

### Report

`python src/make_report.py` → `results/report.pdf` (setup, accuracy of UltraBERT / JEV / cascade on all
benchmarks, budget sweep, literature comparison, latency, summary of findings). Accuracy numbers are
recomputed from the saved per-example predictions; latency is read from `results/latency/latency.json`.

### Extended analyses (second report)

`python src/extended.py predict && python src/extended.py jev && python src/extended.py analyze && python src/make_report_extended.py`
→ `results/extended/*.md|json`, `results/report_extended.pdf`.

- **JailbreakBench attack prompts**: artifacts from github.com/JailbreakBench/artifacts @ `909e68c0` (DSN, GCG, JBC,
  PAIR, prompt_with_random_search; 4 target LLMs) in `data/jbb_artifacts/`, loaded by `data.jbb_attacks()`; null
  prompts dropped, exact duplicates merged → 1,097 unique prompts (all harmful). Metric: detection rate.
  JEV cost $0.03.
- **Random routing at matched budget**: per system and benchmark, defer exactly as many randomly chosen prompts as
  the confidence cascade deferred (10% validation budget); 1,000 draws; one-sided Monte Carlo p.
- **Paired significance**: stratified paired bootstrap of ΔF1 (Δ detection rate on attacks), 10,000 resamples, and
  McNemar exact test; Holm–Bonferroni within each benchmark (12 comparisons); seeds reported separately.
