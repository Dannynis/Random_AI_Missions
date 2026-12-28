"""G1 figure: GSM8K / ProntoQA / StrategyQA accuracy against median reasoning tokens and bits, per model size."""
import json, glob, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
root = sys.argv[1] if len(sys.argv) > 1 else "results/g1_prompted_notations"
M = {}
for f in sorted(glob.glob(os.path.join(root, "*", "metrics.json"))):
    if "1572595" in f: continue  # tiny test
    M.update(json.load(open(f)))
sizes = [s for s in ["1.5B", "3B", "7B", "14B"] if any(k.startswith(f"Qwen2.5-{s}-") for k in M)]
arms = ["direct", "cot", "concise", "cod", "eqs", "domain", "budget"]
mk = dict(direct="x", cot="o", concise="s", cod="^", eqs="D", domain="P", budget="v")
col = {"1.5B": "#9ecae1", "3B": "#6baed6", "7B": "#3182bd", "14B": "#08306b"}
fig, ax = plt.subplots(2, 3, figsize=(14, 8))
for j, task in enumerate(["gsm8k", "prontoqa", "strategyqa"]):
    for i, (key, lab) in enumerate([("rtok_median", "median reasoning tokens"), ("bits_mean", "mean reasoning bits")]):
        a = ax[i, j]
        for s in sizes:
            xs, ys = [], []
            for arm in arms:
                v = M.get(f"Qwen2.5-{s}-Instruct|{task}|{arm}|greedy")
                if not v: continue
                a.scatter(v[key], 100 * v["acc"], marker=mk[arm], color=col[s], s=40)
            # frontier through cot / concise / direct for reference
        a.set_xscale("symlog", linthresh=10); a.set_xlabel(lab); a.set_ylabel("accuracy (%)"); a.set_title(task)
        a.grid(alpha=.3)
from matplotlib.lines import Line2D
h = [Line2D([], [], marker=mk[a], ls="", color="gray", label=a) for a in arms] + \
    [Line2D([], [], marker="o", ls="", color=col[s], label=s) for s in sizes]
fig.legend(handles=h, loc="lower center", ncol=len(h), frameon=False)
fig.tight_layout(rect=(0, .05, 1, 1))
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig1_rate_accuracy.png")
fig.savefig(out, dpi=130); print(out)
