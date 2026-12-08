"""Figure for the E3 report. usage: python make_figures.py <dir with summary_<mode>_s<off>.json, including the E2
ft and frozen summaries copied in as summary_ft_s0.json and summary_frozen_s0.json>"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
S = {f.stem[8:]: json.loads(f.read_text()) for f in Path(sys.argv[1]).glob("summary_*.json")}


def per_seed(key, arm, m="iou"):
    return np.array([S[key]["per_seed"][f"{arm}|{s}"][m] for s in range(5)])


arms = [("gwrp995_gate", "weak head (gwrp995_gate)", "#4269d0"),
        ("energy@gwrp995_gate", "class-blind energy control", "#999999"),
        ("strong", "strong labels", "#3ca951")]
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
depth = [(0, "frozen_s0"), (2, "top2_s0"), (4, "top4_s0"), (12, "ft_s0")]
for a, lab, col in arms:
    m = [per_seed(k, a).mean() for _, k in depth]
    sd = [per_seed(k, a).std() for _, k in depth]
    ax[0].errorbar([d for d, _ in depth], m, sd, marker="o", color=col, label=lab, capsize=3)
    ax[0].scatter([12.6], [per_seed("lr5e6_s0", a).mean()], marker="D", color=col, s=30)
ax[0].text(12.6, 0.205, "all blocks,\nlr/10", fontsize=7, ha="center")
ax[0].set_xticks([0, 2, 4, 12])
ax[0].set_xlabel("fine-tuned encoder blocks (of 12)")
ax[0].set_ylabel("test T-F IoU (E2 scenes, mean ± sd, 5 seeds)")
ax[0].set_title("Training even the last 2 blocks removes most of the gain")
ax[0].legend(fontsize=7, frameon=False)

for j, (k, lab) in enumerate([("frozen_s100", "frozen"), ("ft_s100", "fine-tuned")]):
    for i, (a, _, col) in enumerate(arms):
        v = per_seed(k, a)
        x = j + (i - 1) * 0.26
        ax[1].bar(x, v.mean(), 0.24, color=col)
        ax[1].scatter(np.full(5, x), v, s=8, color="k", zorder=3)
ax[1].set_xticks([0, 1], ["frozen", "fine-tuned"])
ax[1].set_ylabel("test T-F IoU")
ax[1].set_title("Fresh scene set (P1, P2)")

for k, lab, mk in [("frozen_s0", "frozen", "o"), ("top2_s0", "top2", "s"), ("top4_s0", "top4", "^"),
                   ("ft_s0", "ft", "v"), ("lr5e6_s0", "lr/10", "D"), ("frozen_s100", "frozen (fresh)", "o"),
                   ("ft_s100", "ft (fresh)", "v")]:
    ax[2].scatter(per_seed(k, "gwrp995_gate", "clip_map"), per_seed(k, "gwrp995_gate", "mass_in_gt")
                  if "mass_in_gt" in S[k]["per_seed"]["gwrp995_gate|0"] else
                  np.full(5, S[k]["table"]["gwrp995_gate|test"]["mass_in_gt"][0]), marker=mk, label=lab, s=22)
ax[2].set_xlabel("clip mAP (weak head)")
ax[2].set_ylabel("mask mass inside ground truth")
ax[2].set_title("Fine-tuning lowers both tagging and locality")
ax[2].legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(HERE / "fig1_depth.png", dpi=130)
