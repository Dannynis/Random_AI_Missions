"""Figures for the B8 report. usage: python make_figures.py <summary.json>"""
import json, sys, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
s = json.load(open(sys.argv[1]))["summary"]
here = os.path.dirname(os.path.abspath(__file__))
arms = [("random", "#9aa0a6"), ("herding", "#e8a33d"), ("kcenter", "#2f6fdb"), ("kmeans_proto", "#2a9d6f")]
B = [1, 2, 5, 10, 20, 40]
fig, axs = plt.subplots(2, 3, figsize=(13, 7.5), sharex=True)
for r, ds in enumerate(["cifar100", "cifar10"]):
    for c, enc in enumerate(["dinov2-small", "dinov2-base", "dinov2-large"]):
        ax = axs[r, c]; g = s[f"{ds}|{enc}"]["arms"]
        for a, col in arms:
            m = [g[f"{a}|{b}"]["final_mean"] for b in B]; e = [g[f"{a}|{b}"]["final_std"] for b in B]
            ax.errorbar(B, m, yerr=e, label=a, color=col, marker="o", ms=4, capsize=2)
        ax.axhline(g["ncm|0"]["final_mean"], color="k", ls="--", lw=1.2, label="NCM (1 mean/class)")
        ax.axhline(g["all|0"]["final_mean"], color="k", ls=":", lw=1.2, label="all training images")
        ax.set_xscale("log"); ax.set_xticks(B); ax.set_xticklabels(B)
        ax.set_title(f"{ds.upper()}, {enc.replace('dinov2-', 'DINOv2 ')}"); ax.grid(alpha=0.3)
        if c == 0: ax.set_ylabel("final accuracy (10 seeds)")
        if r == 1: ax.set_xlabel("stored items per class")
axs[0, 0].legend(fontsize=8, loc="lower right")
fig.tight_layout(); fig.savefig(os.path.join(here, "fig1_budget_curves.png"), dpi=130)

fig, ax = plt.subplots(figsize=(6.5, 4))
encs = ["dinov2-small", "dinov2-base", "dinov2-large"]; x = range(3)
for ds, mk in [("cifar100", "o"), ("cifar10", "s")]:
    h1 = [s[f"{ds}|{e}"]["tests"]["H1_kcenter_vs_random_20"]["gain"] for e in encs]
    h2 = [s[f"{ds}|{e}"]["tests"]["H2_best_exemplar20_vs_ncm"]["gain"] for e in encs]
    kp = [s[f"{ds}|{e}"]["arms"]["kmeans_proto|20"]["final_mean"] - s[f"{ds}|{e}"]["arms"]["ncm|0"]["final_mean"] for e in encs]
    ax.plot(x, h1, marker=mk, color="#2f6fdb", label=f"k-center − random ({ds})")
    ax.plot(x, h2, marker=mk, color="#c0392b", label=f"k-center − NCM ({ds})")
    ax.plot(x, kp, marker=mk, color="#2a9d6f", label=f"k-means centroids − NCM ({ds})")
ax.axhline(0, color="k", lw=0.8); ax.set_xticks(list(x)); ax.set_xticklabels(["ViT-S/14", "ViT-B/14", "ViT-L/14"])
ax.set_ylabel("final-accuracy gain at 20 per class"); ax.grid(alpha=0.3); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(here, "fig2_gains_vs_encoder.png"), dpi=130)
print("ok")
