"""G5 figure: GSM8K accuracy against median reasoning tokens per size; G4 verified arms (3 seeds) with G5 shorthand arms, G3 own arms,
G2 gold arms and G1 prompted CoT / concise / eqs."""
import glob, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
def load(d, skip=()):
    M = {}
    for f in glob.glob(os.path.join(d, "*", "metrics.json")):
        if not any(s in f for s in skip): M.update(json.load(open(f)))
    return M
G5 = load("results/g5_budget_shorthand", ["1616553", "1616697"])
G4 = load("results/g4_verified_steps", ["1607102"])
G3 = load("results/g3_selfdistill_notation", ["1595585"])
G2 = load("results/g2_notation_sft", ["1584340"])
G1 = load("results/g1_prompted_notations", ["1572595"])
sizes = ["1.5B", "3B", "7B"]
fig, ax = plt.subplots(1, 3, figsize=(14, 4.6), sharey=True)
for a, s in zip(ax, sizes):
    for M, arm, mk, c, lab in [(G5, "s_nl", "o", "#9467bd", "verified own, words (G5)"),
                               (G5, "sh40", "P", "#9467bd", "model shorthand, 40 % budget (G5)"),
                               (G5, "sh20", "X", "#9467bd", "model shorthand, 20 % budget (G5)"),
                               (G4, "v_nl", "o", "#d62728", "verified own, words (G4)"),
                               (G4, "v_lines", "s", "#d62728", "verified own, equation sentences (G4)"),
                               (G4, "v_eqs", "D", "#d62728", "verified own, equations (G4)"),
                               (G3, "own_nl", "o", "#2ca02c", "own, words (G3)"),
                               (G3, "own_eqs", "D", "#2ca02c", "own, equations (G3)"),
                               (G2, "eqs", "D", "#1f77b4", "gold, equations (G2)")]:
        v = [M[k] for k in M if k.startswith(f"Qwen2.5-{s}-Instruct|{arm}|")]
        if not v: continue
        acc = [100 * x["acc"] for x in v]
        a.errorbar(np.median([x["rtok_median"] for x in v]), np.mean(acc), yerr=np.std(acc), marker=mk, color=c,
                   ms=8, ls="", label=lab, alpha=.85)
    for arm, mk in [("cot", "o"), ("concise", "^"), ("eqs", "D")]:
        v = G1.get(f"Qwen2.5-{s}-Instruct|gsm8k|{arm}|greedy")
        if v:
            a.scatter(v["rtok_median"], 100 * v["acc"], marker=mk, facecolors="none", edgecolors="k", s=70,
                      label=f"prompted {arm} (G1)")
    a.set_xscale("log"); a.set_title(f"Qwen2.5-{s}-Instruct"); a.set_xlabel("median reasoning tokens"); a.grid(alpha=.3)
ax[0].set_ylabel("GSM8K test accuracy (%)")
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=8)
fig.tight_layout(rect=(0, .12, 1, 1))
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig1_frontier.png")
fig.savefig(out, dpi=130); print(out)
