"""Figure for B7 step 3 (regime detector + fixed rule) from the synced summaries (ViT-B and ViT-L runs)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("../../results/b7_hard_al")
runs = [("1325485", "ViT-B/14"), ("1325486", "ViT-L/14")]
tasks = [("c100_longtail", "CIFAR-100 long tail"), ("c10_sym40", "40% sym noise"), ("c10_asym40", "40% asym noise")]
methods = ["typiclust", "coreset", "margin", "badge", "switch", "switch_oracle"]
names = ["TypiClust", "Coreset", "Margin", "BADGE", "switch", "switch, oracle regime"]
colors = ["#b0413e", "#5a8dc8", "#5a8dc8", "#5a8dc8", "#2f9e6f", "#9fd3b8"]
fig, axes = plt.subplots(2, 3, figsize=(13, 7))
for r, (j, bb) in enumerate(runs):
    agg = json.loads((root / j / "summary_switch.json").read_text())["agg"]
    for c, (t, title) in enumerate(tasks):
        ax = axes[r, c]
        m = [agg[f"{t}|{k}|linear"]["mean"] for k in methods]
        s = [agg[f"{t}|{k}|linear"]["std"] / np.sqrt(10) for k in methods]
        ax.bar(range(len(methods)), m, yerr=s, color=colors, capsize=2)
        ax.set_xticks(range(len(methods)), names, rotation=40, ha="right", fontsize=8)
        ax.set_ylim(min(a - b for a, b in zip(m, s)) - 0.01, max(a + b for a, b in zip(m, s)) + 0.01)
        ax.set_title(f"{bb}: {title}", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[r, 0].set_ylabel("label-efficiency AUC (linear)")
fig.suptitle("B7 step 3: regime detector + fixed rule, 10 seeds (mean ± s.e.)", fontsize=11)
fig.tight_layout()
fig.savefig("fig3_switch.png", dpi=130)
print("ok")
