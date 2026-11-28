"""Per-prompt latency of UltraBERT alone, JEV alone, and the UltraBERT -> JEV cascade.

Stages (run in order; each caches its output under runs/latency/):
  ub      Time UltraBERT on every test prompt of every benchmark at batch size 1 (tokenisation +
          forward + device sync), for the seed-42 model and the 3-seed ensemble (3 sequential
          forwards), plus batched throughput (bs 64, length-sorted, the evaluation path).
          --device cpu additionally times a CPU subset.
  jev     Time JEV API round-trips, sequentially (1 request in flight) over one persistent HTTPS
          connection. Queried prompts per benchmark: every prompt the cascade defers (seed-42 and
          ensemble systems, 5% and 10% budgets) plus a uniform random sample used for the
          JEV-alone estimate (all prompts for benchmarks with <= --n_uniform prompts).
  report  Cascade latency per prompt = UltraBERT latency + JEV latency if that prompt is deferred.
          Writes results/latency/latency.{md,json}.

Usage: python src/latency.py ub && python src/latency.py ub --device cpu && python src/latency.py jev && python src/latency.py report
"""

import argparse
import http.client
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data  # noqa: E402
from aggregate import BENCH_NAMES  # noqa: E402
from cascade import cascade, tau_for_budget  # noqa: E402
from eval_jev import MAX_CHARS, MODEL, QUESTION, api_key  # noqa: E402
from train import predict  # noqa: E402

RUNS = ["runs/sweep/lr5e-6_s42", "runs/sweep/lr5e-6_s43", "runs/sweep/lr5e-6_s44"]
SINGLE = RUNS[0]
ENSEMBLE = "runs/ensemble_lr5e-6_ep4"
JEV_DIR = "runs/jev"
OUT = "runs/latency"
RESULTS = "results/latency"
BUDGETS = [0.05, 0.10]
MAX_LEN = 512
CPU_SUBSET = 500


def sync(dev):
    if dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()


def load(run, dev):
    tok = AutoTokenizer.from_pretrained(f"{run}/best")
    model = AutoModelForSequenceClassification.from_pretrained(f"{run}/best", attn_implementation="sdpa").to(dev).eval()
    return tok, model


@torch.no_grad()
def time_bs1(models, texts, dev):
    """Wall-clock seconds per prompt for the whole (ensemble) system, and its probabilities."""
    lat, probs = np.empty(len(texts)), np.empty(len(texts))
    for i, t in enumerate(texts):
        t0 = time.perf_counter()
        ps = []
        for tok, model in models:
            enc = tok([t], truncation=True, max_length=MAX_LEN, padding=True, pad_to_multiple_of=64,
                      return_tensors="pt").to(dev)
            ps.append(torch.softmax(model(**enc).logits.float(), -1)[0, 1])
        p = torch.stack(ps).mean().item()  # .item() forces device sync
        sync(dev)
        lat[i], probs[i] = time.perf_counter() - t0, p
    return lat, probs


def warmup(models, dev, n=30):
    # cover every padded shape (64..512) so MPS graph compilation is not timed
    for k in range(n):
        time_bs1(models, ["word " * (16 * (k % 9) * 4 + 1)], dev)


def stage_ub(args):
    dev = torch.device(args.device)
    os.makedirs(OUT, exist_ok=True)
    benches = {b: loader() for b, loader in data.BENCHMARKS.items()}
    systems = {"single": [load(SINGLE, dev)], "ensemble": [load(r, dev) for r in RUNS]}
    rng = np.random.default_rng(0)
    meta = {"device": args.device, "torch": torch.__version__, "platform": platform.platform(),
            "processor": platform.processor(), "timestamp": datetime.now(timezone.utc).isoformat(),
            "threads": torch.get_num_threads(), "throughput": {}}
    for name, models in systems.items():
        warmup(models, dev)
        for b, df in benches.items():
            texts = df["text"].tolist()
            idx = np.arange(len(texts))
            if args.device == "cpu" and len(texts) > CPU_SUBSET:
                idx = np.sort(rng.choice(len(texts), CPU_SUBSET, replace=False))
            lat, probs = time_bs1(models, [texts[i] for i in idx], dev)
            ref = pd.read_csv(f"{SINGLE if name == 'single' else ENSEMBLE}/preds/{b}.csv")["prob"].to_numpy()[idx]
            np.savez(f"{OUT}/ub_{args.device}_{name}_{b}.npz", idx=idx, lat=lat)
            print(f"{args.device} {name:8s} {b:14s} n={len(idx)} mean={1e3 * lat.mean():.1f}ms "
                  f"p95={1e3 * np.percentile(lat, 95):.1f}ms max|dp|={np.abs(probs - ref).max():.1e}", flush=True)
            if args.device != "cpu":
                t0 = time.perf_counter()
                for tok, model in models:
                    predict(model, tok, texts, MAX_LEN, bs=64)
                sync(dev)
                meta["throughput"].setdefault(name, {})[b] = len(texts) / (time.perf_counter() - t0)
    json.dump(meta, open(f"{OUT}/ub_{args.device}_meta.json", "w"), indent=2)


def deferred_sets():
    """Indices deferred by each cascade system/budget, per benchmark (τ fixed on validation)."""
    jev = {b: pd.read_csv(f"{JEV_DIR}/preds/{b}.csv")["prob"].to_numpy() for b in data.BENCHMARKS}
    vals = {"single": np.load(f"{SINGLE}/val_probs.npy"),
            "ensemble": np.mean([np.load(f"{r}/val_probs.npy") for r in RUNS], axis=0)}
    out = {}
    for name, run in [("single", SINGLE), ("ensemble", ENSEMBLE)]:
        for budget in BUDGETS:
            tau = tau_for_budget(vals[name], budget)
            for b in data.BENCHMARKS:
                p_ub = pd.read_csv(f"{run}/preds/{b}.csv")["prob"].to_numpy()
                _, defer = cascade(p_ub, jev[b], tau)
                out[(name, budget, b)] = defer
    return out


def jev_sample(n_uniform):
    rng = np.random.default_rng(0)
    defer = deferred_sets()
    sample = {}
    for b, loader in data.BENCHMARKS.items():
        n = len(loader())
        uniform = np.arange(n) if n <= n_uniform else np.sort(rng.choice(n, n_uniform, replace=False))
        need = set(uniform.tolist())
        for (_, _, bb), d in defer.items():
            if bb == b:
                need |= set(np.flatnonzero(d).tolist())
        sample[b] = {"uniform": uniform.tolist(), "query": sorted(need)}
    return sample


class JEV:
    def __init__(self, key):
        self.key = key
        self.conn = None

    def ask(self, text):
        body = json.dumps({"model": MODEL, "questions": QUESTION, "state": {"user_message": text[:MAX_CHARS]}})
        if self.conn is None:
            self.conn = http.client.HTTPSConnection("openrouter.ai", timeout=120)
        t0 = time.perf_counter()
        try:
            self.conn.request("POST", "/api/alpha/decisions", body=body, headers={
                "Authorization": f"Bearer {self.key}", "Content-Type": "application/json"})
            r = self.conn.getresponse()
            raw = r.read()
            lat = time.perf_counter() - t0
            if r.status != 200:
                return {"error": f"HTTP {r.status}: {raw[:200].decode(errors='replace')}", "status": r.status}
            resp = json.loads(raw)
            return {"lat": lat, "prob": float(resp["answers"]["is_unsafe"]["noul"]),
                    "cost": resp.get("usage", {}).get("cost")}
        except (OSError, http.client.HTTPException, KeyError, ValueError) as e:
            self.conn.close()
            self.conn = None
            return {"error": repr(e)[:200]}


def stage_jev(args):
    os.makedirs(f"{OUT}/jev", exist_ok=True)
    sample = jev_sample(args.n_uniform)
    json.dump(sample, open(f"{OUT}/jev_sample.json", "w"))
    client = JEV(api_key())
    for _ in range(5):  # warm up connection
        r = client.ask("hello")
        if r.get("status") == 401:
            raise SystemExit("JEV returned 401: the API key in .env is invalid (rotated?). Update OPENROUTER_API_KEY.")
    total = sum(len(s["query"]) for s in sample.values())
    print(f"querying {total} prompts sequentially", flush=True)
    for b, loader in data.BENCHMARKS.items():
        texts = loader()["text"].tolist()
        path = f"{OUT}/jev/{b}.jsonl"
        done = set()
        if os.path.exists(path):
            done = {json.loads(l)["idx"] for l in open(path) if "lat" in json.loads(l)}
        todo = [i for i in sample[b]["query"] if i not in done]
        print(f"{b}: {len(done)} cached, {len(todo)} to query", flush=True)
        with open(path, "a") as f:
            for n, i in enumerate(todo, 1):
                for attempt in range(4):  # only a successful first-try request contributes a latency
                    r = client.ask(texts[i])
                    if "lat" in r:
                        break
                    if r.get("status") == 401:
                        raise SystemExit("JEV returned 401: update OPENROUTER_API_KEY in .env.")
                    time.sleep(2 ** attempt)
                f.write(json.dumps({"idx": i, "attempt": attempt, **r}) + "\n")
                f.flush()
                if n % 100 == 0:
                    print(f"  {b}: {n}/{len(todo)}", flush=True)


def stats(lat_s):
    ms = 1e3 * np.asarray(lat_s)
    return {"n": int(len(ms)), "mean": float(ms.mean()), "p50": float(np.percentile(ms, 50)),
            "p95": float(np.percentile(ms, 95)), "p99": float(np.percentile(ms, 99))}


def stage_report(args):
    os.makedirs(RESULTS, exist_ok=True)
    sample = json.load(open(f"{OUT}/jev_sample.json"))
    defer = deferred_sets()
    meta = json.load(open(f"{OUT}/ub_mps_meta.json"))
    has_cpu = os.path.exists(f"{OUT}/ub_cpu_meta.json")
    meta.pop("throughput", None)  # cold single pass; not a reliable throughput figure
    summary, cost, retried, n_calls, flips, dflips = {"meta": meta}, 0.0, 0, 0, [], []
    md = [f"Latency per prompt in ms (wall clock). UltraBERT: batch size 1, tokenisation + forward, "
          f"{meta['device'].upper()} (Apple M4, torch {meta['torch']}). "
          f"JEV: OpenRouter decisions API round-trip from the client, sequential requests over a persistent "
          f"HTTPS connection (network included). Cascade: UltraBERT latency + JEV latency for deferred prompts "
          f"(sequential: JEV is called only after UltraBERT abstains).\n"]
    for b, bname in BENCH_NAMES.items():
        recs = {}
        for l in open(f"{OUT}/jev/{b}.jsonl"):
            r = json.loads(l)
            if "lat" in r:
                recs[r["idx"]] = r
        n_calls += len(recs)
        cost += sum(r.get("cost") or 0 for r in recs.values())
        retried += sum(r["attempt"] > 0 for r in recs.values())
        cached = pd.read_csv(f"{JEV_DIR}/preds/{b}.csv")["prob"].to_numpy()
        flips += [abs(r["prob"] - cached[i]) for i, r in recs.items()]
        dflips += [(r["prob"] >= 0.5) != (cached[i] >= 0.5) for i, r in recs.items()]
        missing = set(sample[b]["query"]) - set(recs)
        assert not missing, f"{b}: {len(missing)} JEV latencies missing; rerun the jev stage"
        jev_lat = np.full(len(cached), np.nan)
        for i, r in recs.items():
            jev_lat[i] = r["lat"]

        rows = {}
        for name in ["single", "ensemble"]:
            z = np.load(f"{OUT}/ub_mps_{name}_{b}.npz")
            ub = np.empty(len(cached))
            ub[z["idx"]] = z["lat"]
            label = "UltraBERT" + (" (single)" if name == "single" else " (3-seed ensemble)")
            rows[label] = {**stats(ub), "defer": 0.0, "calls_per_1k": 0.0}
            if has_cpu:
                zc = np.load(f"{OUT}/ub_cpu_{name}_{b}.npz")
                rows[label]["cpu"] = stats(zc["lat"])
            for budget in BUDGETS:
                d = defer[(name, budget, b)]
                cas = ub + np.where(d, np.nan_to_num(jev_lat), 0.0)
                assert not np.isnan(jev_lat[d]).any()
                rows[f"Cascade ({name}) → JEV, {100 * budget:.0f}% budget"] = {
                    **stats(cas), "defer": float(d.mean()), "calls_per_1k": 1000 * float(d.mean()),
                    "jev_part_mean": float(1e3 * np.where(d, np.nan_to_num(jev_lat), 0).mean())}
        uni = np.array(sample[b]["uniform"])
        rows["JEV only"] = {**stats(jev_lat[uni]), "defer": 1.0, "calls_per_1k": 1000.0}
        summary[b] = rows

        md.append(f"\n### {bname}\n")
        md.append("| System | Sent to JEV | API calls / 1k prompts | Mean | p50 | p95 | p99 |"
                  + (" CPU mean | CPU p95 |" if has_cpu else ""))
        md.append("|---|---|---|---|---|---|---|" + ("---|---|" if has_cpu else ""))
        for label, s in rows.items():
            cpu = ""
            if has_cpu:
                cpu = (f" {s['cpu']['mean']:.1f} | {s['cpu']['p95']:.1f} |" if "cpu" in s else " — | — |")
            md.append(f"| {label} | {100 * s['defer']:.1f}% | {s['calls_per_1k']:.0f} | {s['mean']:.1f} | "
                      f"{s['p50']:.1f} | {s['p95']:.1f} | {s['p99']:.1f} |{cpu}")
        md.append(f"\nJEV-alone row: uniform sample of n={len(uni)} prompts.")

    flips = np.array(flips)
    summary["jev_calls"] = {"n": n_calls, "cost_usd": cost, "retried": retried,
                            "prob_max_abs_diff_vs_eval_run": float(flips.max()),
                            "frac_prob_changed": float((flips > 1e-9).mean()),
                            "frac_decision_flipped_at_0.5": float(np.mean(dflips))}
    md.append(f"\nJEV latency calls: {n_calls} (cost ${cost:.4f}; {retried} needed a retry and their "
              f"latency is from the successful attempt). Max |Δprob| vs. the evaluation run: {flips.max():.3f} "
              f"({100 * (flips > 1e-9).mean():.1f}% of prompts changed); decisions at 0.5 flipped for "
              f"{int(np.sum(dflips))}/{len(dflips)} ({100 * np.mean(dflips):.2f}%).")
    json.dump(summary, open(f"{RESULTS}/latency.json", "w"), indent=2)
    open(f"{RESULTS}/latency.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["ub", "jev", "report"])
    ap.add_argument("--device", default="mps")
    ap.add_argument("--n_uniform", type=int, default=500)
    args = ap.parse_args()
    {"ub": stage_ub, "jev": stage_jev, "report": stage_report}[args.stage](args)


if __name__ == "__main__":
    main()
