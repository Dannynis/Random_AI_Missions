"""H2 figure: answer total variation (TV) against token savings per method and size, with the resampling floor;
and greedy-answer agreement against savings."""
import glob, json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = {}
for f in sorted(glob.glob("results/h2_answer_divergence/*/metrics.json")):
    if any(s in f for s in ["1595654", "1595724"]): continue
    R.update(json.load(open(f))["rows"])
models = sorted({r["model"] for r in R.values()}, key=lambda m: float(m.split("-")[1][:-1]))
style = {"extract": ("#d62728", "o", "query-aware sentence extraction"), "lingua2": ("#1f77b4", "s", "LLMLingua-2"),
         "randsent": ("#7f7f7f", "^", "random sentences"), "randdel": ("#bcbd22", "v", "random token deletion"),
         "support": ("k", "*", "gold paragraphs (oracle)")}
fig, ax = plt.subplots(2, len(models), figsize=(4.6 * len(models), 7.6), squeeze=False)
for j, m in enumerate(models):
    rows = [r for r in R.values() if r["model"] == m]
    floor = next(r["tv"] for r in rows if r["method"] == "orig")
    for meth, (c, mk, lab) in style.items():
        rr = sorted([r for r in rows if r["method"] == meth], key=lambda r: r["savings"])
        x = [100 * r["savings"] for r in rr]
        ax[0, j].errorbar(x, [r["tv"] for r in rr], yerr=[[r["tv"] - r["tv_ci"][0] for r in rr],
                          [r["tv_ci"][1] - r["tv"] for r in rr]], color=c, marker=mk, label=lab, capsize=2)
        ax[1, j].plot(x, [100 * r["same"] for r in rr], color=c, marker=mk, label=lab)
    ax[0, j].axhline(floor, ls="--", c="gray", lw=1, label="resampling floor")
    ax[0, j].set_title(m); ax[0, j].set_ylim(0, 0.8); ax[1, j].set_ylim(0, 100)
    ax[1, j].set_xlabel("token savings (%)")
    for a in ax[:, j]: a.grid(alpha=.3)
ax[0, 0].set_ylabel("answer TV to original (8 samples)"); ax[1, 0].set_ylabel("same greedy answer (%)")
h, l = ax[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=8)
fig.tight_layout(rect=(0, .08, 1, 1))
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig1_tv_vs_savings.png")
fig.savefig(out, dpi=130); print(out)
