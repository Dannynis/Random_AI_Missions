"""G3 figure: GSM8K accuracy against median reasoning tokens per size; G3 self-distilled arms (3 seeds) next to G2
gold-data SFT arms and G1 prompted CoT."""
import glob, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
def load(d, skip=()):
    M = {}
    for f in glob.glob(os.path.join(d, "*", "metrics.json")):
        if not any(s in f for s in skip): M.update(json.load(open(f)))
    return M
G3 = load("results/g3_selfdistill_notation", ["1595585"])
G2 = load("results/g2_notation_sft", ["1584340"])
G1 = load("results/g1_prompted_notations", ["1572595"])
sizes = ["1.5B", "3B", "7B"]
fig, ax = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True)
for a, s in zip(ax, sizes):
    for M, arm, mk, c, lab in [(G3, "own_nl", "o", "#2ca02c", "own CoT, words (G3)"),
                               (G3, "own_eqs", "D", "#2ca02c", "own CoT, equations (G3)"),
                               (G2, "nl", "o", "#1f77b4", "gold, words (G2)"),
                               (G2, "eqs", "D", "#1f77b4", "gold, equations (G2)")]:
        v = [M[k] for k in M if k.startswith(f"Qwen2.5-{s}-Instruct|{arm}|")]
        acc = [100 * x["acc"] for x in v]
        a.errorbar(np.median([x["rtok_median"] for x in v]), np.mean(acc), yerr=np.std(acc), marker=mk, color=c,
                   ms=8, ls="", label=lab)
    for arm, mk in [("cot", "o"), ("eqs", "D")]:
        v = G1.get(f"Qwen2.5-{s}-Instruct|gsm8k|{arm}|greedy")
        if v:
            a.scatter(v["rtok_median"], 100 * v["acc"], marker=mk, facecolors="none", edgecolors="k", s=70,
                      label=f"prompted {arm} (G1)")
    a.set_xscale("log"); a.set_title(f"Qwen2.5-{s}-Instruct"); a.set_xlabel("median reasoning tokens"); a.grid(alpha=.3)
ax[0].set_ylabel("GSM8K test accuracy (%)")
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=6, frameon=False)
fig.tight_layout(rect=(0, .08, 1, 1))
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig1_own_vs_gold.png")
fig.savefig(out, dpi=130); print(out)
