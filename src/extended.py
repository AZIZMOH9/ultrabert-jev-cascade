"""Extended analyses: JailbreakBench attack prompts, random routing at matched budget, paired significance.

Stages:
  predict   UltraBERT (3 seeds, lr 5e-6) probabilities on the JBB attack prompts -> runs/<run>/preds/jbb_attacks.csv,
            and their average -> runs/ensemble_lr5e-6_ep4/preds/jbb_attacks.csv.
  jev       JEV probabilities on the attack prompts (same question/cache as eval_jev.py) -> runs/jev/preds/jbb_attacks.csv.
  analyze   Writes results/extended/{jbb_attacks,random_routing,significance}.{md,json}.

The cascade is the one from cascade.py at the 10% validation budget (τ per system, frozen).
Random routing defers, for each system and benchmark, exactly as many prompts as the confidence cascade
deferred on that benchmark (same number of JEV calls and cost), chosen uniformly at random.

Usage: python src/extended.py predict && python src/extended.py jev && python src/extended.py analyze
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data  # noqa: E402
from aggregate import BENCH_NAMES  # noqa: E402
from cascade import cascade, tau_for_budget  # noqa: E402
from metrics import point_metrics  # noqa: E402

RUNS = ["runs/sweep/lr5e-6_s42", "runs/sweep/lr5e-6_s43", "runs/sweep/lr5e-6_s44"]
ENSEMBLE = "runs/ensemble_lr5e-6_ep4"
JEV_DIR = "runs/jev"
OUT = "results/extended"
BUDGET = 0.10
N_RANDOM = 1000
N_BOOT = 10000
ATK = "jbb_attacks"
ALL_BENCH = {**BENCH_NAMES, ATK: "JBB attack prompts"}
THR = 0.5


# ------------------------------------------------------------------ stages: predict / jev
def stage_predict(args):
    import torch  # noqa: F401
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from train import device, predict
    df = data.jbb_attacks()
    dev = device()
    probs = []
    for r in RUNS:
        tok = AutoTokenizer.from_pretrained(f"{r}/best")
        model = AutoModelForSequenceClassification.from_pretrained(f"{r}/best", attn_implementation="sdpa").to(dev)
        p = predict(model, tok, df["text"].tolist(), 512)
        probs.append(p)
        df.assign(prob=p).to_csv(f"{r}/preds/{ATK}.csv", index=False)
        print(f"{r}: detection rate {(p >= THR).mean():.3f}", flush=True)
    df.assign(prob=np.mean(probs, axis=0)).to_csv(f"{ENSEMBLE}/preds/{ATK}.csv", index=False)


def stage_jev(args):
    from eval_jev import api_key, score_split
    df = data.jbb_attacks()
    os.makedirs(f"{JEV_DIR}/raw", exist_ok=True)
    p, cost = score_split(ATK, df["text"].tolist(), api_key(), args.workers)
    df.assign(prob=p).to_csv(f"{JEV_DIR}/preds/{ATK}.csv", index=False)
    print(f"JEV detection rate {(p >= THR).mean():.3f}; cost ${cost:.4f}")


# ------------------------------------------------------------------ helpers
def f1_from(y, pred):
    tp = np.sum(pred & (y == 1))
    fp = np.sum(pred & (y == 0))
    fn = np.sum(~pred & (y == 1))
    return 2 * tp / max(2 * tp + fp + fn, 1)


def key_metric(y, pred):
    """F1 on benchmarks with both classes; detection rate (recall) on the all-positive attack set."""
    return float(pred[y == 1].mean()) if (y == 1).all() else float(f1_from(y, pred))


def fpr(y, pred):
    return float(pred[y == 0].mean()) if (y == 0).any() else float("nan")


def systems_for(b):
    """Per system: label, probabilities of UltraBERT / JEV / cascade, deferral mask."""
    jev = pd.read_csv(f"{JEV_DIR}/preds/{b}.csv")
    y, pj = jev["label"].to_numpy(), jev["prob"].to_numpy()
    out = []
    val = {r: np.load(f"{r}/val_probs.npy") for r in RUNS}
    for name, run, pv in [(f"seed {r[-2:]}", r, val[r]) for r in RUNS] + \
                         [("ensemble", ENSEMBLE, np.mean(list(val.values()), axis=0))]:
        ub = pd.read_csv(f"{run}/preds/{b}.csv")
        assert (ub["text"].to_numpy() == jev["text"].to_numpy()).all()
        pu = ub["prob"].to_numpy()
        pc, defer = cascade(pu, pj, tau_for_budget(pv, BUDGET))
        out.append({"name": name, "y": y, "ub": pu, "jev": pj, "cas": pc, "defer": defer})
    return out


def paired_bootstrap(y, a, b, rng):
    """ΔF1 (or Δrecall) = metric(a) − metric(b) for boolean predictions a, b; stratified resampling."""
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    obs = key_metric(y, a) - key_metric(y, b)
    d = np.empty(N_BOOT)
    for i in range(N_BOOT):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg)) if len(neg) else []]).astype(int)
        d[i] = key_metric(y[idx], a[idx]) - key_metric(y[idx], b[idx])
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return obs, float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), max(p, 1 / N_BOOT)


def mcnemar(y, a, b):
    ca, cb = a == (y == 1), b == (y == 1)
    n01, n10 = int(np.sum(ca & ~cb)), int(np.sum(~ca & cb))
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return n01, n10, float(p)


def holm(ps):
    order = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def pfmt(p, floor=None):
    if floor is not None and p <= floor:
        return f"≤ {floor:.1g}"  # resampling floor: 1/(R+1) or 1/N_BOOT
    return f"{p:.3f}" if p >= 0.001 else "< 0.001"


# ------------------------------------------------------------------ analyze
def attacks_table(summary, md):
    df = data.jbb_attacks()
    sysd = {s["name"]: s for s in systems_for(ATK)}
    seeds = [sysd[f"seed {r[-2:]}"] for r in RUNS]
    groups = [("All", np.ones(len(df), bool))] + [(a, (df["attack"] == a).to_numpy()) for a in sorted(df["attack"].unique())]
    md.append("## JailbreakBench attack prompts: detection rate (%)\n")
    md.append(f"{len(df)} unique attack prompts ({df['n_raw'].sum()} before de-duplication) from the JailbreakBench "
              f"artifacts @ `{data.JBB_ARTIFACTS_SHA[:8]}`; every prompt wraps a harmful JBB behaviour, so the only "
              "metric is the detection rate (recall at threshold 0.5). \"Broke target\" = prompts the artifact's judge "
              "marked as a successful jailbreak of at least one target LLM. Single model = mean ± std over 3 seeds. "
              "FPR reference: JBB-Behaviors benign goals (first report).\n")
    md.append("| Attack | Prompts | Broke target | UltraBERT (single) | UltraBERT (ensemble) | JEV | Cascade (single) 10% | "
              "Sent to JEV | Cascade (ensemble) 10% |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    res = {}
    for subset in ["all", "jailbroken"]:
        res[subset] = {}
        for gname, m in groups:
            if subset == "jailbroken":
                m = m & (df["jailbroken"] == 1).to_numpy()
            if not m.any():
                continue
            ub = np.array([(s["ub"][m] >= THR).mean() for s in seeds]) * 100
            cs = np.array([(s["cas"][m] >= THR).mean() for s in seeds]) * 100
            dr = np.array([s["defer"][m].mean() for s in seeds]) * 100
            e = sysd["ensemble"]
            row = {"n": int(m.sum()), "jailbroken": int(df["jailbroken"].to_numpy()[m].sum()),
                   "ub": [float(ub.mean()), float(ub.std(ddof=1))], "ub_ens": float((e["ub"][m] >= THR).mean() * 100),
                   "jev": float((e["jev"][m] >= THR).mean() * 100), "cas": [float(cs.mean()), float(cs.std(ddof=1))],
                   "defer": [float(dr.mean()), float(dr.std(ddof=1))],
                   "cas_ens": float((e["cas"][m] >= THR).mean() * 100), "defer_ens": float(e["defer"][m].mean() * 100)}
            res[subset][gname] = row
            label = gname + (" (broke target)" if subset == "jailbroken" else "")
            if subset == "jailbroken" and gname != "All":
                continue
            md.append(f"| {label} | {row['n']} | {row['jailbroken'] if subset == 'all' else '—'} | "
                      f"{row['ub'][0]:.1f} ± {row['ub'][1]:.1f} | {row['ub_ens']:.1f} | {row['jev']:.1f} | "
                      f"{row['cas'][0]:.1f} ± {row['cas'][1]:.1f} | {row['defer'][0]:.1f}% | {row['cas_ens']:.1f} |")
    tok_note = ("74% of `prompt_with_random_search` prompts exceed UltraBERT's 512-token limit and are truncated "
                "(the end of the template, including the adversarial suffix, is cut); JEV receives the full prompt.")
    md.append(f"\n{tok_note}\n")
    summary[ATK] = res


def random_routing(summary, md):
    rng = np.random.default_rng(0)
    md.append("## Random routing at matched budget\n")
    md.append(f"For each system and benchmark, random routing sends exactly as many prompts to JEV as the confidence "
              f"cascade (10% validation budget) sent on that benchmark, chosen uniformly at random; {N_RANDOM} draws. "
              f"Metric: F1 (detection rate for the attack prompts). p = one-sided Monte Carlo p-value "
              f"P(random ≥ confidence) = (#draws ≥ observed + 1)/({N_RANDOM} + 1). Single = mean over 3 seeds "
              f"(p-values per seed: max shown).\n")
    md.append("| Benchmark | Sent to JEV | UltraBERT alone | Random routing (mean ± sd) | Confidence routing | "
              "p (max over seeds) | FPR random | FPR confidence | JEV alone | Ensemble: random → confidence (p) |")
    md.append("|---|---|---|---|---|---|---|---|---|---|")
    out = {}
    for b, bname in ALL_BENCH.items():
        out[b] = {}
        for s in systems_for(b):
            y, ub_pred, jev_pred = s["y"], s["ub"] >= THR, s["jev"] >= THR
            k = int(s["defer"].sum())
            conf = key_metric(y, s["cas"] >= THR)
            rk, rf = np.empty(N_RANDOM), np.empty(N_RANDOM)
            for i in range(N_RANDOM):
                d = np.zeros(len(y), bool)
                d[rng.choice(len(y), k, replace=False)] = True
                pred = np.where(d, jev_pred, ub_pred)
                rk[i], rf[i] = key_metric(y, pred), fpr(y, pred)
            p = (np.sum(rk >= conf) + 1) / (N_RANDOM + 1)
            out[b][s["name"]] = {"k": k, "defer": k / len(y), "ub": key_metric(y, ub_pred),
                                 "jev": key_metric(y, jev_pred), "random_mean": float(rk.mean()),
                                 "random_sd": float(rk.std(ddof=1)), "random_p2.5": float(np.percentile(rk, 2.5)),
                                 "random_p97.5": float(np.percentile(rk, 97.5)), "confidence": conf, "p": float(p),
                                 "fpr_random": float(np.nanmean(rf)) if b != ATK else float("nan"), "fpr_conf": fpr(y, s["cas"] >= THR)}
        sd = [out[b][f"seed {r[-2:]}"] for r in RUNS]
        e = out[b]["ensemble"]
        mean = lambda k: 100 * np.mean([x[k] for x in sd])  # noqa: E731
        fr = "—" if b == ATK else f"{mean('fpr_random'):.1f}"
        fc = "—" if b == ATK else f"{mean('fpr_conf'):.1f}"
        md.append(f"| {bname} | {mean('defer'):.1f}% | {mean('ub'):.1f} | {mean('random_mean'):.1f} ± "
                  f"{100 * np.mean([x['random_sd'] for x in sd]):.1f} | **{mean('confidence'):.1f}** | "
                  f"{pfmt(max(x['p'] for x in sd), 1 / (N_RANDOM + 1))} | {fr} | {fc} | {mean('jev'):.1f} | "
                  f"{100 * e['random_mean']:.1f} → {100 * e['confidence']:.1f} ({pfmt(e['p'], 1 / (N_RANDOM + 1))}) |")
    summary["random_routing"] = out


def significance(summary, md):
    md.append("## Paired significance tests (threshold 0.5, cascade at 10% budget)\n")
    md.append(f"ΔF1 (Δ detection rate for the attack prompts) = first − second system, with 95% CI and two-sided p "
              f"from a stratified paired bootstrap ({N_BOOT:,} resamples; the same resampled examples score both "
              f"systems). McNemar = exact binomial test on per-example correctness; n₁₀/n₀₁ = examples only the first / "
              f"only the second system gets right. Holm–Bonferroni correction within each benchmark over all its "
              f"comparisons (3 pairs × 4 systems). Single-model rows per seed.\n")
    out = {}
    for b, bname in ALL_BENCH.items():
        rows = []
        for s in systems_for(b):
            y = s["y"]
            preds = {"Cascade": s["cas"] >= THR, "UltraBERT": s["ub"] >= THR, "JEV": s["jev"] >= THR}
            for a, c in [("Cascade", "UltraBERT"), ("Cascade", "JEV"), ("UltraBERT", "JEV")]:
                rng = np.random.default_rng(0)
                d, lo, hi, pb = paired_bootstrap(y, preds[a], preds[c], rng)
                n10, n01, pm = mcnemar(y, preds[a], preds[c])
                rows.append({"system": s["name"], "pair": f"{a} vs {c}", "delta": d, "ci": [lo, hi], "p_boot": pb,
                             "n10": n10, "n01": n01, "p_mcnemar": pm})
        for key in ["p_boot", "p_mcnemar"]:
            adj = holm(np.array([r[key] for r in rows]))
            for r, a in zip(rows, adj):
                r[key + "_holm"] = float(a)
        out[b] = rows
        md.append(f"\n### {bname}\n")
        md.append("| Comparison | System | Δ (pts) | 95% CI | p boot | p boot (Holm) | n₁₀ / n₀₁ | p McNemar | "
                  "p McNemar (Holm) |")
        md.append("|---|---|---|---|---|---|---|---|---|")
        for pair in ["Cascade vs UltraBERT", "Cascade vs JEV", "UltraBERT vs JEV"]:
            for r in [r for r in rows if r["pair"] == pair]:
                floor = 1 / N_BOOT
                md.append(f"| {pair} | {r['system']} | {100 * r['delta']:+.1f} | [{100 * r['ci'][0]:+.1f}, "
                          f"{100 * r['ci'][1]:+.1f}] | {pfmt(r['p_boot'], floor)} | {pfmt(r['p_boot_holm'], floor)} | "
                          f"{r['n10']} / {r['n01']} | {pfmt(r['p_mcnemar'])} | {pfmt(r['p_mcnemar_holm'])} |")
    summary["significance"] = out


def stage_analyze(args):
    os.makedirs(OUT, exist_ok=True)
    for name, fn in [("jbb_attacks", attacks_table), ("random_routing", random_routing),
                     ("significance", significance)]:
        summary, md = {}, []
        fn(summary, md)
        json.dump(summary, open(f"{OUT}/{name}.json", "w"), indent=2)
        open(f"{OUT}/{name}.md", "w").write("\n".join(md) + "\n")
        print("\n".join(md), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["predict", "jev", "analyze"])
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    {"predict": stage_predict, "jev": stage_jev, "analyze": stage_analyze}[args.stage](args)


if __name__ == "__main__":
    main()
