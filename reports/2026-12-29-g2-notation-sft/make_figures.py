"""G2 figure: GSM8K accuracy against median reasoning tokens and bits; SFT arms (3 seeds) next to G1's prompted arms."""
import glob, json, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
g2 = sys.argv[1] if len(sys.argv) > 1 else "results/g2_notation_sft"
g1 = sys.argv[2] if len(sys.argv) > 2 else "results/g1_prompted_notations"
S, P = {}, {}
for f in glob.glob(os.path.join(g2, "*", "metrics.json")):
    if "1584340" in f: continue  # tiny test
    S.update(json.load(open(f)))
for f in glob.glob(os.path.join(g1, "*", "metrics.json")):
    if "1572595" in f: continue
    P.update(json.load(open(f)))
sizes = ["1.5B", "3B", "7B", "14B"]
col = {"1.5B": "#9ecae1", "3B": "#6baed6", "7B": "#3182bd", "14B": "#08306b"}
fig, ax = plt.subplots(1, 3, figsize=(15, 4.8))
for s in sizes:
    for arm, mk in [("nl", "o"), ("eqs", "D"), ("direct", "x")]:
        v = [S[k] for k in S if k.startswith(f"Qwen2.5-{s}-Instruct|{arm}|")]
        if len(v) < 3: continue
        acc = [100 * x["acc"] for x in v]
        for a, key in [(ax[0], "rtok_median"), (ax[1], "bits_mean")]:
            a.errorbar(np.mean([x[key] for x in v]), np.mean(acc), yerr=np.std(acc), marker=mk, color=col[s], ms=8,
                       ls="", mfc=col[s])
    for arm, mk in [("cot", "o"), ("concise", "s"), ("eqs", "D"), ("domain", "P")]:
        v = P.get(f"Qwen2.5-{s}-Instruct|gsm8k|{arm}|greedy")
        if not v: continue
        for a, key in [(ax[0], "rtok_median"), (ax[1], "bits_mean")]:
            a.scatter(v[key], 100 * v["acc"], marker=mk, facecolors="none", edgecolors=col[s], s=60)
for a, lab in [(ax[0], "median reasoning tokens"), (ax[1], "mean reasoning bits")]:
    a.set_xscale("symlog", linthresh=10); a.set_xlabel(lab); a.set_ylabel("GSM8K accuracy (%)"); a.grid(alpha=.3)
ax[0].set_title("filled: LoRA SFT (3 seeds), hollow: prompted (G1)")
# training loss curves at 7B
for arm, ls in [("nl", "-"), ("eqs", "--"), ("direct", ":")]:
    for k in S:
        if k.startswith(f"Qwen2.5-7B-Instruct|{arm}|"):
            ax[2].plot(S[k]["train_loss"], ls=ls, color="#3182bd", alpha=.7)
ax[2].set_xlabel("x100 steps"); ax[2].set_ylabel("train loss (assistant tokens)"); ax[2].set_title("7B: nl solid, eqs dashed, direct dotted")
ax[2].grid(alpha=.3)
from matplotlib.lines import Line2D
h = [Line2D([], [], marker=m, ls="", color="gray", label=l) for m, l in
     [("o", "nl SFT / CoT"), ("D", "eqs"), ("x", "direct SFT"), ("s", "concise"), ("P", "domain")]] + \
    [Line2D([], [], marker="o", ls="", color=col[s], label=s) for s in sizes]
fig.legend(handles=h, loc="lower center", ncol=len(h), frameon=False)
fig.tight_layout(rect=(0, .07, 1, 1))
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig1_sft_vs_prompted.png")
fig.savefig(out, dpi=130); print(out)
