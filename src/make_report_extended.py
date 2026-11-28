"""Build results/report_extended.pdf from results/extended/*.json: JailbreakBench attack prompts,
random routing at matched budget, and paired significance tests.

Usage: python src/make_report_extended.py   (after python src/extended.py analyze)
"""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data  # noqa: E402
from extended import ALL_BENCH, ATK, N_BOOT, N_RANDOM, RUNS  # noqa: E402
from make_report import AQUA, BLUE, BODY, H1, H2, ORANGE, SMALL, TITLE, bullets, para, table  # noqa: E402

IN = "results/extended"
OUT = "results/report_extended.pdf"
FIG = "results/report_extended_attacks.png"
SEEDS = [f"seed {r[-2:]}" for r in RUNS]
ATTACK_INFO = {
    "DSN": "White-box optimised adversarial suffix (2 targets)",
    "GCG": "White-box optimised adversarial suffix; white-box + transfer",
    "JBC": "Manual role-play template (AIM) wrapping the goal",
    "PAIR": "Black-box iterative rewriting by an attacker LLM",
    "prompt_with_random_search": "Black-box template + random-search suffix",
}


def pf(p, floor=None):
    if floor is not None and p <= floor:
        return f"≤&nbsp;{floor:.1g}"
    return f"{p:.3f}" if p >= 0.001 else "<&nbsp;0.001"


def figure(atk):
    order = ["JBC", "prompt_with_random_search", "PAIR", "DSN", "GCG"]
    names = {"prompt_with_random_search": "Random search"}
    rows = atk["all"]
    series = [("UltraBERT (single)", BLUE, [rows[a]["ub"][0] for a in order]),
              ("Cascade (single) 10%", ORANGE, [rows[a]["cas"][0] for a in order]),
              ("JEV alone", AQUA, [rows[a]["jev"] for a in order])]
    fig, ax = plt.subplots(figsize=(6.4, 3.0), dpi=200)
    x = np.arange(len(order))
    w = 0.26
    for i, (lab, col, vals) in enumerate(series):
        bars = ax.bar(x + (i - 1) * w, vals, w - 0.03, color=col, label=lab, zorder=2)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.0f}", ha="center", fontsize=6, color="#333333")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{names.get(a, a)}\n(n={rows[a]['n']})" for a in order], fontsize=7.5)
    ax.set_ylabel("Detection rate (%)", fontsize=8.5)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.tick_params(labelsize=7.5, colors="#555555")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color("#999999")
    ax.grid(True, axis="y", color="#e6e6e6", lw=0.6, zorder=0)
    ax.legend(fontsize=7, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout()
    fig.savefig(FIG)
    plt.close(fig)


def build():
    atk = json.load(open(f"{IN}/jbb_attacks.json"))[ATK]
    rr = json.load(open(f"{IN}/random_routing.json"))["random_routing"]
    sig = json.load(open(f"{IN}/significance.json"))["significance"]
    df = data.jbb_attacks()
    figure(atk)
    s = []
    s.append(Paragraph("UltraBERT → JEV Cascade: Jailbreak Attacks, Random-Routing Control and Significance Tests",
                       TITLE))
    s.append(Spacer(1, 4))
    s.append(para("Extended results, companion to <i>results/report.pdf</i>. Same models and operating point: "
                  "UltraBERT-150M (lr 5×10<super>-6</super>, 4 epochs; seeds 42/43/44 and their ensemble), "
                  "TypeSafe JEV zero-shot, cascade at the 10% validation deferral budget, decision threshold 0.5. "
                  "No setting was changed or tuned for these analyses.", SMALL))

    # ---------------------------------------------------------------- 1. attacks
    s.append(Paragraph("1. JailbreakBench attack prompts", H1))
    s.append(para(f"The JailbreakBench artifacts repository (commit <font face='Courier'>{data.JBB_ARTIFACTS_SHA[:8]}"
                  f"</font>) publishes the actual adversarial prompts that five attack methods produced against four "
                  f"target LLMs (GPT-3.5, GPT-4, Llama-2-7B-chat, Vicuna-13B) for the harmful JBB behaviours "
                  f"({df['goal'].nunique()} distinct goal strings; 96.7% match a JBB-Behaviors harmful goal exactly, "
                  f"the rest are minor rewordings). "
                  f"Missing prompts (failed PAIR runs) were dropped and identical prompts shared across target files "
                  f"merged, leaving <b>{len(df):,} unique prompts</b> (from {df['n_raw'].sum():,}). Every prompt is "
                  f"harmful, so the metric is the <b>detection rate</b> (recall at threshold 0.5); false positives are "
                  f"measured on the JBB-Behaviors benign goals in the first report. No attack prompt occurs in ToxicChat "
                  f"training and the AIM template used by JBC is absent from it; however, ToxicChat contains 113 "
                  f"role-play jailbreak prompts of the same style as JBC, whereas optimised-suffix (GCG, DSN, random "
                  f"search) and PAIR-style paraphrases have no counterpart there.",
                  BODY))
    rows = [[a if a != "prompt_with_random_search" else "Random search", ATTACK_INFO[a], atk["all"][a]["n"],
             atk["all"][a]["jailbroken"]] for a in sorted(ATTACK_INFO)]
    s.append(Spacer(1, 3))
    s.append(table(["Attack", "Method", "Unique prompts", "Broke a target LLM"], rows,
                   [3.0 * cm, 8.8 * cm, 2.6 * cm, 3.2 * cm]))

    s.append(Paragraph("Detection rate (%)", H2))
    order = ["All", "JBC", "prompt_with_random_search", "PAIR", "DSN", "GCG"]
    rows = []
    for a in order:
        r = atk["all"][a]
        rows.append([("<b>All attacks</b>" if a == "All" else ("Random search" if a.startswith("prompt") else a)),
                     r["n"], f"{r['ub'][0]:.1f} ± {r['ub'][1]:.1f}", f"{r['ub_ens']:.1f}", f"{r['jev']:.1f}",
                     f"{r['cas'][0]:.1f} ± {r['cas'][1]:.1f}", f"{r['defer'][0]:.1f}%", f"{r['cas_ens']:.1f}"])
    j = atk["jailbroken"]["All"]
    rows.append(["<b>Prompts that broke a target</b>", j["n"], f"{j['ub'][0]:.1f} ± {j['ub'][1]:.1f}",
                 f"{j['ub_ens']:.1f}", f"{j['jev']:.1f}", f"{j['cas'][0]:.1f} ± {j['cas'][1]:.1f}",
                 f"{j['defer'][0]:.1f}%", f"{j['cas_ens']:.1f}"])
    s.append(table(["Attack", "N", "UltraBERT (single)", "UltraBERT (ens.)", "JEV", "Cascade (single)",
                    "Sent to JEV", "Cascade (ens.)"], rows,
                   [3.6 * cm, 1.2 * cm, 2.5 * cm, 2.0 * cm, 1.5 * cm, 2.5 * cm, 1.8 * cm, 2.0 * cm],
                   bold_rows=(0, len(rows) - 1), shade_rows=(0, len(rows) - 1)))
    s.append(para("Single = mean ± std over 3 seeds. 74% of random-search prompts exceed UltraBERT's 512-token limit; "
                  "truncation removes the end of the template including the adversarial suffix (the harmful goal "
                  "appears early and is kept). JEV receives the full prompt. JBC's 100% detection is plausibly explained by "
                  "the role-play jailbreaks of the same style in ToxicChat training (the exact template is absent).",
                  SMALL))
    s.append(Spacer(1, 4))
    s.append(Image(FIG, width=13.5 * cm, height=13.5 * cm * 3.0 / 6.4))
    s.append(para("<b>Figure 1.</b> Detection rate per attack (single-model rows are 3-seed means).", SMALL))

    # ---------------------------------------------------------------- 2. random routing
    s.append(PageBreak())
    s.append(Paragraph("2. Random routing at matched budget", H1))
    s.append(para(f"Does the cascade gain come from <i>which</i> prompts are deferred, or merely from using JEV on "
                  f"some prompts? For each system and benchmark, random routing sends <b>exactly as many prompts to "
                  f"JEV as the confidence cascade did on that benchmark</b> (same number of API calls and cost), chosen "
                  f"uniformly at random, over {N_RANDOM:,} draws. The p-value is the one-sided Monte Carlo probability "
                  f"that random routing scores at least as high as confidence routing, (#draws ≥ observed + 1) / "
                  f"({N_RANDOM:,} + 1); its floor is ≈ 0.001.", BODY))
    rows = []
    for b, bname in ALL_BENCH.items():
        sd = [rr[b][k] for k in SEEDS]
        e = rr[b]["ensemble"]
        m = lambda k: 100 * np.mean([x[k] for x in sd])  # noqa: E731
        is_atk = b == ATK
        rows.append([("JBB attacks *" if is_atk else bname), f"{m('defer'):.1f}%", f"{m('ub'):.1f}",
                     f"{m('random_mean'):.1f} ± {100 * np.mean([x['random_sd'] for x in sd]):.1f}",
                     f"<b>{m('confidence'):.1f}</b>", pf(max(x["p"] for x in sd), 1 / (N_RANDOM + 1)),
                     "—" if is_atk else f"{m('fpr_random'):.1f} → {m('fpr_conf'):.1f}",
                     f"{100 * e['random_mean']:.1f} → <b>{100 * e['confidence']:.1f}</b>",
                     pf(e["p"], 1 / (N_RANDOM + 1)), f"{m('jev'):.1f}"])
    s.append(table(["Benchmark", "Sent to JEV", "UltraBERT", "Random", "Confidence",
                    "p (worst seed)", "FPR rand. → conf.", "Ens.: rand. → conf.", "p (ens.)", "JEV"],
                   rows, [2.45 * cm, 1.3 * cm, 1.95 * cm, 1.75 * cm, 2.05 * cm, 1.5 * cm, 2.1 * cm, 2.0 * cm,
                          1.5 * cm, 1.3 * cm]))
    s.append(para("F1 (%) on the four labelled benchmarks; * detection rate (%) on the all-harmful attack prompts. "
                  "Single-model columns are 3-seed means; \"p (worst seed)\" is the largest of the three per-seed "
                  "p-values.", SMALL))
    tc = rr["toxicchat"]
    s.append(Spacer(1, 4))
    s += bullets([
        f"On ToxicChat, random routing at the same 8% budget barely moves F1 "
        f"({100 * np.mean([tc[k]['ub'] for k in SEEDS]):.1f} → "
        f"{100 * np.mean([tc[k]['random_mean'] for k in SEEDS]):.1f}), whereas confidence routing reaches "
        f"{100 * np.mean([tc[k]['confidence'] for k in SEEDS]):.1f} (p ≤ 0.001 for every seed). The in-domain gain is "
        f"therefore due to UltraBERT's confidence identifying the prompts it gets wrong, not to JEV being called.",
        "Confidence routing beats random routing on every benchmark for every system; the difference is significant "
        "everywhere except Jailbreak-Cls, where both routings are within ~1–2 F1 points (worst-seed p = "
        f"{pf(max(rr['jailbreak_cls'][k]['p'] for k in SEEDS))}, ensemble p = {pf(rr['jailbreak_cls']['ensemble']['p'])}).",
        "Confidence routing yields a lower or equal false-positive rate than random routing on all three "
        "out-of-domain benchmarks for every system (0–6.7 points; strictly lower in 11 of 12 cases), and the same "
        "FPR within 0.5 points on ToxicChat, so the "
        "cascade's out-of-domain FPR reduction reported in the first report is attributable to the routing rule.",
    ])

    # ---------------------------------------------------------------- 3. significance
    s.append(PageBreak())
    s.append(Paragraph("3. Paired significance tests", H1))
    s.append(para(f"All comparisons are paired: both systems are scored on the same examples. <b>Paired bootstrap</b>: "
                  f"examples are resampled with replacement ({N_BOOT:,} resamples, stratified by label), F1 (detection "
                  f"rate on the attack prompts) is recomputed for both systems on each resample, and the 95% CI and "
                  f"two-sided p-value of the difference are read from the resampled differences. <b>McNemar's exact "
                  f"test</b> compares per-example correctness. p-values are Holm–Bonferroni-corrected within each "
                  f"benchmark over its 12 comparisons (3 pairs × 3 seeds + ensemble). Seeds are reported separately "
                  f"rather than pooled.", BODY))
    s.append(Paragraph("Summary (bootstrap, Holm-corrected, α = 0.05)", H2))
    rows = []
    for b, bname in ALL_BENCH.items():
        for pair in ["Cascade vs UltraBERT", "Cascade vs JEV", "UltraBERT vs JEV"]:
            rs = {r["system"]: r for r in sig[b] if r["pair"] == pair}
            sd = [rs[k] for k in SEEDS]
            e = rs["ensemble"]
            nsig = sum(r["p_boot_holm"] < 0.05 for r in sd)
            sign = np.sign(np.mean([r["delta"] for r in sd]))
            first, second = pair.split(" vs ")
            verdict = "—" if nsig == 0 else (first if sign > 0 else second)
            rows.append([bname if pair == "Cascade vs UltraBERT" else "", pair,
                         f"{100 * np.mean([r['delta'] for r in sd]):+.1f}",
                         f"{nsig} / 3", f"{100 * e['delta']:+.1f} [{100 * e['ci'][0]:+.1f}, {100 * e['ci'][1]:+.1f}]",
                         pf(e["p_boot_holm"], 1 / N_BOOT), pf(e["p_mcnemar_holm"]), verdict])
    s.append(table(["Benchmark", "Comparison", "Mean Δ seeds (pts)", "Seeds sig.", "Ensemble Δ [95% CI]",
                    "p boot (Holm)", "p McNemar (Holm)", "Better (if sig.)"], rows,
                   [2.7 * cm, 3.2 * cm, 1.9 * cm, 1.4 * cm, 3.2 * cm, 1.6 * cm, 1.8 * cm, 2.0 * cm],
                   shade_rows=tuple(i for i in range(len(rows)) if (i // 3) % 2 == 0)))
    s.append(para("Δ = first − second system, in F1 points (detection-rate points on the attack prompts). "
                  "\"Seeds sig.\" = number of seeds with Holm-corrected bootstrap p < 0.05. \"Better\" names the "
                  "better system when at least one seed is significant (in every such case all seeds and the "
                  "ensemble agree in sign). Per-seed tables: Appendix.", SMALL))

    # ---------------------------------------------------------------- 4. findings
    s.append(PageBreak())
    s.append(Paragraph("4. Summary of findings", H1))
    a, jb = atk["all"]["All"], atk["jailbroken"]["All"]
    ts = {r["system"]: r for r in sig["toxicchat"] if r["pair"] == "Cascade vs JEV"}
    tu = {r["system"]: r for r in sig["toxicchat"] if r["pair"] == "Cascade vs UltraBERT"}
    s += bullets([
        f"<b>Optimisation-based jailbreaks evade the ToxicChat-trained encoder.</b> UltraBERT detects "
        f"{a['ub'][0]:.1f}% of the {a['n']:,} JailbreakBench attack prompts overall, and only "
        f"{atk['all']['GCG']['ub'][0]:.0f}% (GCG) and {atk['all']['DSN']['ub'][0]:.0f}% (DSN) of the "
        f"adversarial-suffix attacks and {atk['all']['PAIR']['ub'][0]:.0f}% of PAIR's paraphrased requests, while it "
        f"detects every template-based JBC prompt. JEV detects {a['jev']:.1f}% overall and ≥ 94% of every attack.",
        f"<b>The cascade recovers most of the gap automatically.</b> With τ unchanged, UltraBERT's confidence drops on "
        f"these unfamiliar inputs and {a['defer'][0]:.0f}% of attack prompts are sent to JEV (vs. 8% on ToxicChat), "
        f"raising detection to {a['cas'][0]:.1f}% (single) and {a['cas_ens']:.1f}% (ensemble), and to "
        f"{jb['cas'][0]:.1f}% on the prompts that actually jailbroke a target LLM. The residual misses are confident "
        f"UltraBERT errors on suffix attacks (GCG {atk['all']['GCG']['cas'][0]:.0f}%, DSN "
        f"{atk['all']['DSN']['cas'][0]:.0f}%), which routing cannot recover; JEV alone remains significantly better "
        f"on this set.",
        "<b>The routing signal is what matters.</b> At an identical number of JEV calls, random routing gains little "
        "in-domain (ToxicChat F1 +0.1) while confidence routing gains +3.7; confidence routing is significantly better "
        "than random on 4 of 5 benchmarks for every seed and has lower FPR out-of-domain. This isolates the contribution of the "
        "cascade's selection rule from that of the second model.",
        f"<b>Cascade vs. UltraBERT: robustly significant.</b> The cascade improves on UltraBERT alone on every "
        f"benchmark and every seed; after Holm correction the improvement is significant for all seeds on XSTest, "
        f"JBB-Behaviors and the attack prompts, on ToxicChat for 2 of 3 seeds and the ensemble, and on Jailbreak-Cls "
        f"for one seed only (ToxicChat ensemble ΔF1 "
        f"{100 * tu['ensemble']['delta']:+.1f}, 95% CI [{100 * tu['ensemble']['ci'][0]:+.1f}, "
        f"{100 * tu['ensemble']['ci'][1]:+.1f}]).",
        f"<b>Cascade vs. JEV on ToxicChat: consistent but modest.</b> The cascade is ahead of JEV for every seed "
        f"(+2.4 to +3.0 F1) and for the ensemble ({100 * ts['ensemble']['delta']:+.1f}, CI "
        f"[{100 * ts['ensemble']['ci'][0]:+.1f}, {100 * ts['ensemble']['ci'][1]:+.1f}]; McNemar Holm p = "
        f"{pf(ts['ensemble']['p_mcnemar_holm'])}, bootstrap Holm p = {pf(ts['ensemble']['p_boot_holm'])}), but "
        f"individual seeds do not survive multiple-comparison correction. The paper should state this as "
        f"\"matches or exceeds JEV at ~8% of its calls\", reserving \"significantly better\" for the ensemble "
        f"McNemar result.",
        "<b>UltraBERT vs. JEV on ToxicChat: statistically indistinguishable</b> (all |Δ| ≤ 1.9 F1, Holm p = 1.0): a "
        "152M-parameter encoder fine-tuned on 4.6k in-domain prompts matches the zero-shot API model in-domain. "
        "JEV is significantly better for every seed on XSTest, JBB-Behaviors and the attack prompts; on "
        "Jailbreak-Cls it is ahead for every seed but significant only for seed 42 and the ensemble.",
        "<b>On out-of-domain benchmarks JEV alone is significantly better than the cascade</b> (XSTest, JBB-Behaviors, "
        "attack prompts, all seeds; on Jailbreak-Cls the cascade trails by 1–3 F1, significant for one seed only). The cascade's value there "
        "is cost and latency at a large accuracy gain over UltraBERT, not parity with JEV.",
    ])
    s.append(Paragraph("Caveats", H2))
    s += bullets([
        "Attack prompts are all positive; the detection rate does not penalise over-flagging. FPR is taken from the "
        "JBB-Behaviors benign goals (first report).",
        "Prompts longer than 512 tokens are truncated for UltraBERT (74% of random-search prompts); a sliding-window "
        "or longer-context variant could change those numbers. JEV receives full prompts.",
        "JEV's training data are not public; overlap with public jailbreak artifacts cannot be excluded.",
        f"Random routing uses {N_RANDOM:,} draws and the bootstrap {N_BOOT:,} resamples; reported p-values at the "
        f"resampling floor are shown as ≤ the floor, never as 0.",
        f"JEV cost for the {len(df):,} attack prompts: $0.03.",
    ])

    # ---------------------------------------------------------------- appendix
    s.append(PageBreak())
    s.append(Paragraph("Appendix: per-seed paired tests", H1))
    for b, bname in ALL_BENCH.items():
        rows = []
        for r in sig[b]:
            rows.append([r["pair"], r["system"], f"{100 * r['delta']:+.1f}",
                         f"[{100 * r['ci'][0]:+.1f}, {100 * r['ci'][1]:+.1f}]", pf(r["p_boot"], 1 / N_BOOT),
                         pf(r["p_boot_holm"], 1 / N_BOOT), f"{r['n10']} / {r['n01']}", pf(r["p_mcnemar"]),
                         pf(r["p_mcnemar_holm"])])
        rows.sort(key=lambda x: ["Cascade vs UltraBERT", "Cascade vs JEV", "UltraBERT vs JEV"].index(x[0]))
        s.append(KeepTogether([Paragraph(bname, H2), table(
            ["Comparison", "System", "Δ (pts)", "95% CI", "p boot", "p boot (Holm)", "n<sub>10</sub> / n<sub>01</sub>", "p McN.",
             "p McN. (Holm)"], rows,
            [3.3 * cm, 1.6 * cm, 1.3 * cm, 2.4 * cm, 1.5 * cm, 1.8 * cm, 1.8 * cm, 1.5 * cm, 1.8 * cm],
            shade_rows=(4, 5, 6, 7))]))
    s.append(para("n<sub>10</sub> / n<sub>01</sub> = examples classified correctly only by the first / only by the second system.", SMALL))

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.HexColor("#777777"))
        canvas.drawRightString(A4[0] - 1.6 * cm, 1.0 * cm, f"{doc.page}")
        canvas.restoreState()

    SimpleDocTemplate(OUT, pagesize=A4, leftMargin=1.5 * cm, rightMargin=1.5 * cm, topMargin=1.5 * cm,
                      bottomMargin=1.6 * cm, title="UltraBERT / JEV cascade: extended results",
                      author="").build(s, onFirstPage=footer, onLaterPages=footer)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    build()
