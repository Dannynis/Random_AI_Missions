"""Figures for B7 step 2 from the synced summaries (policy run + no-regime ablation run)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("../../results/b7_hard_al")
agg = {}
for j in ("1315087", "1315090"):
    agg.update(json.loads((root / j / "summary.json").read_text())["agg"])
tasks = [("c100_longtail", "CIFAR-100 long tail"), ("c10_sym40", "CIFAR-10, 40% symmetric noise"),
         ("c10_asym40", "CIFAR-10, 40% asymmetric noise")]
methods = ["typiclust", "coreset", "margin", "badge", "direct", "policy_b7", "policy_b7_noregime"]
names = ["TypiClust", "Coreset", "Margin", "BADGE", "DIRECT-style", "learned policy", "policy, no regime feats"]
colors = ["#b0413e", "#5a8dc8", "#5a8dc8", "#5a8dc8", "#7a7a7a", "#2f9e6f", "#9fd3b8"]
for readout, fname in (("linear", "fig1_auc_linear.png"), ("lp", "fig2_auc_lp.png")):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, (t, title) in zip(axes, tasks):
        m = [agg[f"dinov2-base|{t}|{k}|{readout}"]["mean"] for k in methods]
        s = [agg[f"dinov2-base|{t}|{k}|{readout}"]["std"] / np.sqrt(10) for k in methods]
        ax.bar(range(len(methods)), m, yerr=s, color=colors, capsize=2)
        ax.set_xticks(range(len(methods)), names, rotation=45, ha="right", fontsize=8)
        ax.set_ylim(min(a - b for a, b in zip(m, s)) - 0.01, max(a + b for a, b in zip(m, s)) + 0.01)
        ax.set_title(title, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(f"label-efficiency AUC ({readout} readout)")
    fig.suptitle(f"B7 step 2, DINOv2 ViT-B/14, 10 seeds (bars: mean ± s.e.)", fontsize=11)
    fig.tight_layout()
    fig.savefig(fname, dpi=130)
print("ok")
