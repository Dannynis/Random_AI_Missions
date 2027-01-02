"""H3 figure: answer TV against token savings per compressor at 7B and 14B, with paragraph shuffle (nothing removed)
as a zero-savings point and the resampling floor."""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = json.load(open("results/h3_presentation_vs_content/1625007/metrics.json"))
R = R.get("rows", R)
R = {k: v for k, v in R.items() if isinstance(v, dict) and "method" in v}
models = ["Qwen2.5-7B-Instruct", "Qwen2.5-14B-Instruct"]
style = {"extract": ("#d62728", "o", "lexical sentence extraction (H2)"), "lingua2": ("#1f77b4", "s", "LLMLingua-2 (H2)"),
         "rerank": ("#2ca02c", "D", "reranker sentence extraction"), "rerankpara": ("#17becf", "P", "reranker paragraph extraction"),
         "longlingua": ("#9467bd", "X", "LongLLMLingua"), "randsent": ("#7f7f7f", "^", "random sentences"),
         "support": ("k", "*", "gold paragraphs (oracle)")}
fig, ax = plt.subplots(1, 2, figsize=(10, 4.6), squeeze=False)
for j, m in enumerate(models):
    rows = [r for r in R.values() if r["model"] == m]
    floor = next(r["tv"] for r in rows if r["method"] == "orig")
    for meth, (c, mk, lab) in style.items():
        rr = sorted([r for r in rows if r["method"] == meth], key=lambda r: r["savings"])
        ax[0, j].errorbar([100 * r["savings"] for r in rr], [r["tv"] for r in rr],
                          yerr=[[r["tv"] - r["tv_ci"][0] for r in rr], [r["tv_ci"][1] - r["tv"] for r in rr]],
                          color=c, marker=mk, label=lab, capsize=2)
    sh = next(r for r in rows if r["method"] == "shuffle")
    ax[0, j].errorbar([0], [sh["tv"]], yerr=[[sh["tv"] - sh["tv_ci"][0]], [sh["tv_ci"][1] - sh["tv"]]], color="orange",
                      marker="o", ms=10, ls="none", capsize=3, label="paragraph shuffle, nothing removed")
    ax[0, j].axhline(floor, ls="--", c="gray", lw=1, label="resampling floor")
    ax[0, j].set_title(m); ax[0, j].set_ylim(0, 0.8); ax[0, j].set_xlabel("token savings (%)"); ax[0, j].grid(alpha=.3)
ax[0, 0].set_ylabel("answer TV to original (8 samples)")
h, l = ax[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=8)
fig.tight_layout(rect=(0, .16, 1, 1))
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig1_tv_vs_savings.png")
fig.savefig(out, dpi=130); print(out)
