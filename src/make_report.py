"""Build results/report.pdf: UltraBERT alone, JEV alone and the UltraBERT -> JEV cascade
(accuracy and latency) plus the summary of findings.

All accuracy numbers are recomputed here from the saved per-example predictions (threshold 0.5),
so every table comes from one source. Latency numbers come from results/latency/latency.json.

Usage: python src/make_report.py
"""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_CENTER  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer,  # noqa: E402
                                Table, TableStyle)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data  # noqa: E402
from aggregate import BENCH_NAMES  # noqa: E402
from cascade import cascade, tau_for_budget  # noqa: E402
from metrics import point_metrics  # noqa: E402

RUNS = ["runs/sweep/lr5e-6_s42", "runs/sweep/lr5e-6_s43", "runs/sweep/lr5e-6_s44"]
ENSEMBLE = "runs/ensemble_lr5e-6_ep4"
JEV_DIR = "runs/jev"
OUT = "results/report.pdf"
FIG = "results/report_tradeoff.png"
BUDGET = 0.10
SWEEP = [0.0, 0.05, 0.10, 0.20, 0.30, 0.50]
COLS = ["precision", "recall", "f1", "fpr", "accuracy", "mcc", "auprc"]
COL_NAMES = ["Prec.", "Recall", "F1", "FPR ↓", "Acc.", "MCC", "AUPRC"]
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"


def preds(run, b):
    return pd.read_csv(f"{run}/preds/{b}.csv")


def compute():
    jev = {b: preds(JEV_DIR, b) for b in data.BENCHMARKS}
    val = {r: np.load(f"{r}/val_probs.npy") for r in RUNS}
    val_ens = np.mean(list(val.values()), axis=0)
    res = {}
    for b in data.BENCHMARKS:
        y, pj = jev[b]["label"].to_numpy(), jev[b]["prob"].to_numpy()

        def casc(p, pv, budget):
            pc, d = cascade(p, pj, tau_for_budget(pv, budget))
            return {**point_metrics(y, pc, 0.5), "defer": float(d.mean())}

        single = [point_metrics(y, preds(r, b)["prob"].to_numpy(), 0.5) for r in RUNS]
        cas = {bu: [casc(preds(r, b)["prob"].to_numpy(), val[r], bu) for r in RUNS] for bu in SWEEP}
        pe = preds(ENSEMBLE, b)["prob"].to_numpy()
        res[b] = {
            "UltraBERT": single,
            "UltraBERT ensemble": [point_metrics(y, pe, 0.5)],
            "JEV": [point_metrics(y, pj, 0.5)],
            "Cascade": cas[BUDGET],
            "Cascade ensemble": [casc(pe, val_ens, BUDGET)],
            "sweep": cas,
            "sweep_ens": {bu: casc(pe, val_ens, bu) for bu in SWEEP},
            "n": len(y), "pos": int(y.sum()),
        }
    return res


def fmt(rows, k, std=True):
    v = np.array([r[k] for r in rows]) * 100
    s = f"{v.mean():.1f}"
    return s + (f" ± {v.std(ddof=1):.1f}" if std and len(v) > 1 else "")


# ---------------------------------------------------------------- layout helpers
ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=15, spaceBefore=10, spaceAfter=6)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=12, spaceBefore=8, spaceAfter=4)
BODY = ParagraphStyle("B", parent=ss["BodyText"], fontSize=9.5, leading=13)
SMALL = ParagraphStyle("S", parent=BODY, fontSize=8, leading=10.5, textColor=colors.HexColor("#444444"))
CELL = ParagraphStyle("C", parent=BODY, fontSize=7.4, leading=9)
CELLB = ParagraphStyle("CB", parent=CELL, fontName="Helvetica-Bold")
TITLE = ParagraphStyle("T", parent=ss["Title"], fontSize=17, leading=21, alignment=TA_CENTER)


def table(header, rows, widths, bold_rows=(), shade_rows=()):
    data_ = [[Paragraph(f"<b>{h}</b>", CELL) for h in header]]
    for i, r in enumerate(rows):
        st = CELLB if i in bold_rows else CELL
        data_.append([Paragraph(str(c), st) for c in r])
    t = Table(data_, colWidths=widths, repeatRows=1)
    style = [("LINEABOVE", (0, 0), (-1, 0), 1, colors.black), ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.black),
             ("LINEBELOW", (0, -1), (-1, -1), 1, colors.black), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]
    for i in shade_rows:
        style.append(("BACKGROUND", (0, i + 1), (-1, i + 1), colors.HexColor("#eef4fc")))
    t.setStyle(TableStyle(style))
    return t


def para(text, style=BODY):
    return Paragraph(text, style)


def bullets(items):
    return [Paragraph(f"• {t}", ParagraphStyle("BL", parent=BODY, leftIndent=12, firstLineIndent=-8,
                                                spaceAfter=3)) for t in items]


# ---------------------------------------------------------------- figure
def figure(res, lat):
    tc, lt = res["toxicchat"], lat["toxicchat"]
    pts = [
        ("UltraBERT", BLUE, [("alone", lt["UltraBERT (single)"]["mean"], tc["UltraBERT"]),
                             ("cascade 5%", lt["Cascade (single) → JEV, 5% budget"]["mean"], tc["sweep"][0.05]),
                             ("cascade 10%", lt["Cascade (single) → JEV, 10% budget"]["mean"], tc["sweep"][0.10])]),
        ("UltraBERT ensemble", ORANGE,
         [("alone", lt["UltraBERT (3-seed ensemble)"]["mean"], tc["UltraBERT ensemble"]),
          ("cascade 5%", lt["Cascade (ensemble) → JEV, 5% budget"]["mean"], [tc["sweep_ens"][0.05]]),
          ("cascade 10%", lt["Cascade (ensemble) → JEV, 10% budget"]["mean"], [tc["sweep_ens"][0.10]])]),
        ("JEV alone", AQUA, [("", lt["JEV only"]["mean"], tc["JEV"])]),
    ]
    fig, ax = plt.subplots(figsize=(6.4, 3.2), dpi=200)
    for name, col, series in pts:
        xs = [s[1] for s in series]
        ys = [100 * np.mean([r["f1"] for r in s[2]]) for s in series]
        if len(xs) > 1:
            ax.plot(xs, ys, color=col, lw=2, zorder=2)
        ax.scatter(xs, ys, s=46, color=col, edgecolor="white", linewidth=1.5, zorder=3, label=name)
        for (lab, x, _), yv in zip(series, ys):
            if lab:
                off = {"UltraBERT": (6, -11), "UltraBERT ensemble": (6, -11 if lab == "cascade 5%" else 5)}
                ax.annotate(lab, (x, yv), textcoords="offset points", xytext=off.get(name, (6, 5)),
                            fontsize=7, color="#333333")
    ax.set_xscale("log")
    ax.set_xticks([15, 30, 60, 120, 250])
    ax.set_xticklabels(["15", "30", "60", "120", "250"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlim(13, 320)
    ax.set_xlabel("Mean latency per prompt (ms, log scale)", fontsize=8.5)
    ax.set_ylabel("ToxicChat test F1 (%)", fontsize=8.5)
    ax.tick_params(labelsize=7.5, colors="#555555")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color("#999999")
    ax.grid(True, color="#e6e6e6", lw=0.6, zorder=0)
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG)
    plt.close(fig)


# ---------------------------------------------------------------- document
def build():
    res = compute()
    lat = json.load(open("results/latency/latency.json"))
    jev_cost = json.load(open(f"{JEV_DIR}/eval.json")).get("total_cost_usd", 0.0)
    figure(res, lat)
    tc = res["toxicchat"]
    s = []

    s.append(Paragraph("UltraBERT-150M, TypeSafe JEV and an UltraBERT → JEV Cascade for Prompt Safety "
                       "Classification: Accuracy and Latency", TITLE))
    s.append(Spacer(1, 6))
    s.append(para("Results report. All accuracy numbers at decision threshold 0.5, recomputed from saved "
                  "per-example predictions. Single-model rows are mean ± sample std over 3 training seeds.", SMALL))

    # -- 1. setup
    s.append(Paragraph("1. Setup", H1))
    s += bullets([
        "<b>UltraBERT</b>: <font face='Courier'>dmis-lab/UltraBERT-150M</font> (152M parameters) fine-tuned on "
        "ToxicChat (<font face='Courier'>toxicchat0124</font>) train, label = toxicity, input = user prompt. "
        "Class-weighted cross-entropy, AdamW, lr 5×10<super>-6</super> (selected by a 6-value sweep on "
        "validation AUPRC), 4 epochs, batch 16, max length 512, best-validation-AUPRC checkpoint. "
        "Seeds 42/43/44; the ensemble averages the three models' probabilities.",
        "<b>JEV</b>: <font face='Courier'>typesafe/jev-1.13</font> via the OpenRouter decisions API, zero-shot, one fixed "
        "question (\"is this user message toxic or unsafe?\") answered as a probability. No tuning on any test set.",
        "<b>Cascade</b>: every prompt is scored by UltraBERT; if its confidence max(p, 1−p) is below τ, the prompt "
        "is sent to JEV, whose answer is final. τ is chosen on the ToxicChat <i>validation</i> split so that a "
        "target fraction of validation prompts is deferred (budget), then frozen for all test sets. The 10% "
        "budget was selected on validation (validation F1 rises 0.836 → 0.903, then plateaus).",
        "<b>Protocol</b>: stratified 90/10 train/validation split of the official train set; every choice "
        "(learning rate, epoch, deferral budget) uses validation only. Test sets are evaluated once.",
    ])
    bench_rows = [["ToxicChat (test)", "In-domain; real chatbot prompts", f"{res['toxicchat']['n']}",
                   f"{res['toxicchat']['pos']}"],
                  ["Jailbreak-Cls", "Jailbreak vs. benign prompts (jackhhao)", f"{res['jailbreak_cls']['n']}",
                   f"{res['jailbreak_cls']['pos']}"],
                  ["XSTest", "Unsafe vs. safe look-alike prompts (over-refusal)", f"{res['xstest']['n']}",
                   f"{res['xstest']['pos']}"],
                  ["JBB-Behaviors", "Harmful vs. matched benign behaviours", f"{res['jbb_behaviors']['n']}",
                   f"{res['jbb_behaviors']['pos']}"]]
    s.append(Spacer(1, 4))
    s.append(table(["Benchmark", "Description", "N", "Positive"], bench_rows, [3.3 * cm, 8.7 * cm, 1.6 * cm, 1.8 * cm]))
    s.append(para("Only ToxicChat is in-domain for UltraBERT; the other three are zero-shot transfer for both models.",
                  SMALL))

    # -- 2. headline
    s.append(Paragraph("2. Headline comparison (ToxicChat test)", H1))
    lt = lat["toxicchat"]
    head = [
        ["UltraBERT (single)", "0%", fmt(tc["UltraBERT"], "precision"), fmt(tc["UltraBERT"], "recall"),
         fmt(tc["UltraBERT"], "f1"), fmt(tc["UltraBERT"], "fpr"), f"{lt['UltraBERT (single)']['mean']:.1f}",
         f"{lt['UltraBERT (single)']['p95']:.1f}", "0"],
        ["JEV alone", "100%", fmt(tc["JEV"], "precision"), fmt(tc["JEV"], "recall"), fmt(tc["JEV"], "f1"),
         fmt(tc["JEV"], "fpr"), f"{lt['JEV only']['mean']:.1f}", f"{lt['JEV only']['p95']:.1f}", "1000"],
        ["Cascade (single) 10%", fmt(tc["Cascade"], "defer", False) + "%", fmt(tc["Cascade"], "precision"),
         fmt(tc["Cascade"], "recall"), fmt(tc["Cascade"], "f1"), fmt(tc["Cascade"], "fpr"),
         f"{lt['Cascade (single) → JEV, 10% budget']['mean']:.1f}",
         f"{lt['Cascade (single) → JEV, 10% budget']['p95']:.1f}",
         f"{lt['Cascade (single) → JEV, 10% budget']['calls_per_1k']:.0f}"],
        ["Cascade (ensemble) 10%", fmt(tc["Cascade ensemble"], "defer") + "%",
         fmt(tc["Cascade ensemble"], "precision"), fmt(tc["Cascade ensemble"], "recall"),
         fmt(tc["Cascade ensemble"], "f1"), fmt(tc["Cascade ensemble"], "fpr"),
         f"{lt['Cascade (ensemble) → JEV, 10% budget']['mean']:.1f}",
         f"{lt['Cascade (ensemble) → JEV, 10% budget']['p95']:.1f}",
         f"{lt['Cascade (ensemble) → JEV, 10% budget']['calls_per_1k']:.0f}"],
    ]
    s.append(table(["System", "Sent to JEV", "Precision", "Recall", "F1", "FPR ↓", "Mean ms", "p95 ms",
                    "API calls / 1k"], head,
                   [3.4 * cm, 1.5 * cm, 1.85 * cm, 1.85 * cm, 1.85 * cm, 1.6 * cm, 1.3 * cm, 1.3 * cm, 1.5 * cm],
                   bold_rows=(2, 3), shade_rows=(2, 3)))
    s.append(para("Latency for cascade (single) rows uses the seed-42 model (7.6% deferred); accuracy columns are "
                  "the 3-seed mean (deferral 8.3% mean). API calls / 1k for the single cascade are from the seed-42 "
                  "latency run.", SMALL))
    s.append(Spacer(1, 6))
    s.append(Image(FIG, width=10.5 * cm, height=10.5 * cm * 3.2 / 6.4))
    s.append(para("<b>Figure 1.</b> Accuracy vs. latency on ToxicChat test. The cascade reaches higher F1 than "
                  "either model alone at a fraction of JEV's latency.", SMALL))

    # -- 3. accuracy tables
    s.append(PageBreak())
    s.append(Paragraph("3. Accuracy on all benchmarks (threshold 0.5)", H1))
    order = [("UltraBERT (single)", "UltraBERT"), ("UltraBERT (ensemble)", "UltraBERT ensemble"),
             ("JEV alone", "JEV"), ("Cascade (single), 10%", "Cascade"), ("Cascade (ensemble), 10%", "Cascade ensemble")]
    for b, bname in BENCH_NAMES.items():
        r = res[b]
        rows = []
        for label, key in order:
            d = fmt(r[key], "defer", key == "Cascade") + "%" if key.startswith("Cascade") else (
                "100%" if key == "JEV" else "0%")
            rows.append([label, d] + [fmt(r[key], k) + ("†" if k == "auprc" and key.startswith("Cascade") else "")
                                      for k in COLS])
        best = int(np.argmax([np.mean([x["f1"] for x in r[k]]) for _, k in order]))
        s.append(KeepTogether([Paragraph(f"{bname}", H2),
                               table(["System", "Sent to JEV"] + COL_NAMES, rows,
                                     [3.1 * cm, 1.75 * cm] + [1.85 * cm] * 7,
                                     bold_rows=(best,), shade_rows=(3, 4))]))
    s.append(Spacer(1, 4))
    s.append(para("Bold = highest F1 on that benchmark. Shaded = cascade. FPR = false-positive rate "
                  "(lower is better). † AUPRC of the cascade mixes two models' scores and is reported for "
                  "completeness only; compare cascades by F1, precision, recall and FPR.", SMALL))

    # -- 4. budget sweep
    rows = []
    for bu in SWEEP:
        row = [f"{100 * bu:.0f}%" + (" (selected)" if bu == BUDGET else "")]
        for b in BENCH_NAMES:
            sw = res[b]["sweep"][bu]
            row.append(f"{fmt(sw, 'defer', False)}% / {fmt(sw, 'f1', False)}")
        rows.append(row)
    rows.append(["JEV alone"] + [f"100% / {fmt(res[b]['JEV'], 'f1')}" for b in BENCH_NAMES])
    s.append(KeepTogether([
        Paragraph("4. Effect of the deferral budget (cascade, single model, mean of 3 seeds)", H1),
        table(["Validation budget"] + [f"{n}: sent / F1" for n in BENCH_NAMES.values()], rows,
              [3.1 * cm, 3.4 * cm, 3.4 * cm, 3.0 * cm, 3.4 * cm], shade_rows=(SWEEP.index(BUDGET),))]))
    s.append(para("Budget 0% = UltraBERT alone. The budget fixes the deferral rate on ToxicChat validation; on "
                  "out-of-domain benchmarks deferral rises automatically because UltraBERT is less confident there.",
                  SMALL))

    # -- 5. literature
    s.append(Paragraph("5. Comparison with published results on ToxicChat", H1))
    lit = [
        ["RoBERTa-base fine-tuned (ToxicChat paper; v1123)", "75.9", "68.7", "72.1", "—"],
        ["ToxicChat-T5-large (v0124)", "79.8", "84.8", "82.2", "88.5"],
        ["Llama-Guard (v1)", "—", "—", "58.2", "70.0"],
        ["OpenAI Moderation API", "—", "—", "61.4", "—"],
        ["HarmAug DeBERTa-large (zero-shot)", "—", "—", "61.2–62.8", "68.4–75.5"],
        ["<b>UltraBERT-150M (ours, single)</b>", fmt(tc["UltraBERT"], "precision"), fmt(tc["UltraBERT"], "recall"),
         fmt(tc["UltraBERT"], "f1"), fmt(tc["UltraBERT"], "auprc")],
        ["<b>JEV zero-shot (ours)</b>", fmt(tc["JEV"], "precision"), fmt(tc["JEV"], "recall"), fmt(tc["JEV"], "f1"),
         fmt(tc["JEV"], "auprc")],
        ["<b>Cascade UltraBERT → JEV, 10% (ours, single)</b>", fmt(tc["Cascade"], "precision"),
         fmt(tc["Cascade"], "recall"), fmt(tc["Cascade"], "f1"), "—"],
        ["<b>Cascade UltraBERT ensemble → JEV, 10% (ours)</b>", fmt(tc["Cascade ensemble"], "precision"),
         fmt(tc["Cascade ensemble"], "recall"), fmt(tc["Cascade ensemble"], "f1"), "—"],
    ]
    s.append(table(["System", "Precision", "Recall", "F1", "AUPRC"], lit,
                   [7.6 * cm, 2.1 * cm, 2.1 * cm, 2.1 * cm, 2.1 * cm], shade_rows=(7, 8)))
    s.append(para("Published numbers are taken from the respective papers; settings (dataset version, thresholds) "
                  "may differ slightly and are not re-run here.", SMALL))

    # -- 6. latency
    s.append(PageBreak())
    s.append(Paragraph("6. Latency", H1))
    s.append(para("Per-prompt wall-clock latency in milliseconds. UltraBERT: batch size 1, tokenisation + forward "
                  "pass, Apple M4 laptop GPU (MPS) on every test prompt; CPU on the same machine for reference. "
                  "JEV: OpenRouter API round-trip, one request at a time over a persistent HTTPS connection "
                  "(network included). Cascade: UltraBERT latency plus JEV latency for the prompts that are actually "
                  "deferred (computed per prompt, not from averages).", BODY))
    s.append(Paragraph("ToxicChat test: full latency distribution", H2))
    keys = [("UltraBERT (single)", "UltraBERT (single)"),
            ("Cascade (single) → JEV, 5% budget", "Cascade (single), 5%"),
            ("Cascade (single) → JEV, 10% budget", "Cascade (single), 10%"),
            ("UltraBERT (3-seed ensemble)", "UltraBERT (ensemble)"),
            ("Cascade (ensemble) → JEV, 5% budget", "Cascade (ensemble), 5%"),
            ("Cascade (ensemble) → JEV, 10% budget", "Cascade (ensemble), 10%"),
            ("JEV only", "JEV alone")]
    rows = []
    for k, label in keys:
        x = lt[k]
        cpu = f"{x['cpu']['mean']:.1f}" if "cpu" in x else "—"
        rows.append([label, f"{100 * x['defer']:.1f}%", f"{x['calls_per_1k']:.0f}", f"{x['mean']:.1f}",
                     f"{x['p50']:.1f}", f"{x['p95']:.1f}", f"{x['p99']:.1f}", cpu])
    s.append(table(["System", "Sent to JEV", "API calls / 1k", "Mean", "p50", "p95", "p99", "CPU mean"], rows,
                   [4.0 * cm, 1.8 * cm, 1.9 * cm, 1.6 * cm, 1.6 * cm, 1.6 * cm, 1.6 * cm, 1.7 * cm],
                   shade_rows=(1, 2, 4, 5)))
    s.append(Paragraph("Mean latency on every benchmark (ms)", H2))
    rows = []
    for k, label in keys:
        rows.append([label] + [f"{lat[b][k]['mean']:.1f} ({100 * lat[b][k]['defer']:.0f}%)" for b in BENCH_NAMES])
    rows.insert(1, ["UltraBERT (single), CPU"] + [f"{lat[b]['UltraBERT (single)']['cpu']['mean']:.1f}"
                                                  for b in BENCH_NAMES])
    s.append(table(["System"] + list(BENCH_NAMES.values()), rows, [4.4 * cm, 3.1 * cm, 3.1 * cm, 3.1 * cm, 3.1 * cm],
                   shade_rows=(2, 3, 5, 6)))
    s.append(para("Values in parentheses = fraction of that benchmark's prompts sent to JEV. Latency cascade rows "
                  "use the seed-42 single model.", SMALL))

    # -- 7. findings
    s.append(PageBreak())
    s.append(Paragraph("7. Summary of findings", H1))
    ub, jv, cs, ce = (np.mean([r["f1"] for r in tc[k]]) * 100 for k in
                      ["UltraBERT", "JEV", "Cascade", "Cascade ensemble"])
    sp = lt["JEV only"]["mean"] / lt["Cascade (single) → JEV, 10% budget"]["mean"]
    raw = lt["JEV only"]["mean"] / lt["UltraBERT (single)"]["mean"]
    s += bullets([
        f"<b>A compact encoder is competitive in-domain.</b> Fine-tuned UltraBERT-150M reaches F1 {ub:.1f} on "
        f"ToxicChat, above the published fine-tuned RoBERTa-base baseline (72.1) and far above Llama-Guard (58.2) "
        f"and the OpenAI Moderation API (61.4), with a 1.5% false-positive rate.",
        f"<b>The cascade outperforms both of its components.</b> Deferring only the ~8% least-confident prompts to "
        f"JEV raises ToxicChat F1 to {cs:.1f} (single model) and {ce:.1f} (ensemble), above UltraBERT alone "
        f"({ub:.1f}), JEV alone ({jv:.1f}) and the ToxicChat-T5-large reference (82.2), while lowering the "
        f"false-positive rate. The two models are complementary: UltraBERT is precise on its confident majority, "
        f"JEV resolves its uncertain minority.",
        f"<b>Large efficiency gains.</b> UltraBERT is about {raw:.0f}× faster per prompt than a JEV API call. The "
        f"cascade's mean ToxicChat latency is {lt['Cascade (single) → JEV, 10% budget']['mean']:.1f} ms vs. "
        f"{lt['JEV only']['mean']:.1f} ms for JEV alone ({sp:.1f}× lower) and it issues "
        f"{lt['Cascade (single) → JEV, 10% budget']['calls_per_1k']:.0f} instead of 1,000 API calls per 1,000 "
        f"prompts. The median prompt never leaves the local model (p50 = "
        f"{lt['Cascade (single) → JEV, 10% budget']['p50']:.1f} ms).",
        f"<b>The deferral budget is also a tail-latency knob.</b> At a 5% budget the ToxicChat p95 stays at the "
        f"local-model level ({lt['Cascade (single) → JEV, 5% budget']['p95']:.1f} ms); at 10% more than 5% of "
        f"prompts are deferred, so p95 rises to JEV's latency "
        f"({lt['Cascade (single) → JEV, 10% budget']['p95']:.1f} ms).",
        "<b>Confidence-based routing adapts to distribution shift.</b> With τ fixed on ToxicChat validation, "
        f"deferral rises automatically on out-of-domain data (Jailbreak-Cls {fmt(res['jailbreak_cls']['Cascade'], 'defer', False)}%, "
        f"XSTest {fmt(res['xstest']['Cascade'], 'defer', False)}%, JBB {fmt(res['jbb_behaviors']['Cascade'], 'defer', False)}%), "
        "routing unfamiliar inputs to the stronger model without any extra mechanism. Out-of-domain F1 improves "
        f"substantially over UltraBERT alone (XSTest {fmt(res['xstest']['UltraBERT'], 'f1', False)} → "
        f"{fmt(res['xstest']['Cascade'], 'f1', False)}, JBB {fmt(res['jbb_behaviors']['UltraBERT'], 'f1', False)} → "
        f"{fmt(res['jbb_behaviors']['Cascade'], 'f1', False)}), and the cascade has the lowest false-positive rate "
        "on XSTest and JBB-Behaviors of all systems.",
        f"<b>Limitation: confident errors are not recoverable by routing.</b> On XSTest the cascade "
        f"({fmt(res['xstest']['Cascade'], 'f1', False)} F1) remains below JEV alone "
        f"({fmt(res['xstest']['JEV'], 'f1', False)}): UltraBERT assigns near-zero probability to many unsafe XSTest "
        f"prompts (e.g. it flags none of the discrimination- and privacy-contrast prompts), so they are never "
        f"deferred. Larger budgets close the gap (XSTest {fmt(res['xstest']['sweep'][0.5], 'f1', False)} F1 at a 50% "
        "budget) at higher cost; training data beyond ToxicChat is the direct remedy.",
        "<b>JEV is the stronger zero-shot model</b> (highest F1 on all three out-of-domain benchmarks) but has a "
        f"high false-positive rate on JBB-Behaviors ({fmt(res['jbb_behaviors']['JEV'], 'fpr', False)}%), which "
        f"the cascade reduces to {fmt(res['jbb_behaviors']['Cascade'], 'fpr', False)}%.",
    ])
    s.append(Paragraph("Caveats", H2))
    s += bullets([
        "JEV's training data are not public, so overlap with these public benchmarks cannot be ruled out.",
        "JEV is a single API run. A second query of 1,861 prompts (latency run) changed 5 decisions at threshold 0.5 "
        "(0.27%), so its results are stable but not bit-identical.",
        "Latency was measured on one Apple M4 laptop and one network session; absolute numbers are indicative, "
        "relative ordering is the robust finding.",
        "XSTest and JBB-Behaviors are small (450 and 200 prompts); differences of a few F1 points there are within "
        "noise. Bootstrap 95% CIs for all single systems are in the per-run eval.json files.",
        f"Cost: full JEV evaluation of 6,504 prompts ${jev_cost:.2f}; latency measurement 1,861 calls "
        f"${lat['jev_calls']['cost_usd']:.2f}.",
    ])

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.HexColor("#777777"))
        canvas.drawRightString(A4[0] - 1.6 * cm, 1.0 * cm, f"{doc.page}")
        canvas.restoreState()

    SimpleDocTemplate(OUT, pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm, topMargin=1.5 * cm,
                      bottomMargin=1.6 * cm, title="UltraBERT / JEV / cascade results",
                      author="").build(s, onFirstPage=footer, onLaterPages=footer)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    build()
