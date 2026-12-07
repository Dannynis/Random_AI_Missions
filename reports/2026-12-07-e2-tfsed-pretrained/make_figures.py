"""Figures for the E2 report. usage: python make_figures.py <ft summary.json> <frozen summary.json> <scratch summary.json>"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
modes = ["frozen", "ft", "scratch"]
S = dict(zip(["ft", "frozen", "scratch"], [json.loads(Path(p).read_text()) for p in sys.argv[1:4]]))
arms = [("gwrp995_gate", "weak head (gwrp995_gate)", "#4269d0"),
        ("energy@gwrp995_gate", "class-blind energy control", "#999999"),
        ("strong", "strong labels", "#3ca951")]

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
w = 0.26
for i, (a, lab, col) in enumerate(arms):
    for j, m in enumerate(modes):
        v = [S[m]["per_seed"][f"{a}|{s}"]["iou"] for s in range(5)]
        x = j + (i - 1) * w
        ax[0].bar(x, np.mean(v), w * 0.9, color=col, label=lab if j == 0 else None)
        ax[0].scatter(np.full(5, x), v, s=8, color="k", zorder=3)
ax[0].set_xticks(range(3), ["frozen\n(pretrained)", "fine-tuned\n(pretrained)", "random init"])
ax[0].set_ylabel("test T-F IoU")
ax[0].axhline(0.157, ls=":", c="#999999", lw=1)
ax[0].text(2.45, 0.16, "E1 energy", fontsize=7, ha="right", color="#666666")
ax[0].legend(fontsize=8, frameon=False)
ax[0].set_title("Weak head vs energy control, by backbone mode")

for j, m in enumerate(modes):
    d = [S[m]["per_seed"][f"gwrp995_gate|{s}"]["iou"] - S[m]["per_seed"][f"energy@gwrp995_gate|{s}"]["iou"]
         for s in range(5)]
    mp = [S[m]["per_seed"][f"gwrp995_gate|{s}"]["clip_map"] for s in range(5)]
    ax[1].scatter(mp, d, label=m, s=25)
ax[1].axhline(0.03, ls="--", c="k", lw=0.8)
ax[1].axhline(0, c="k", lw=0.5)
ax[1].text(0.37, 0.033, "Q1 bar (+0.03)", fontsize=7)
ax[1].set_xlabel("clip mAP of the weak head")
ax[1].set_ylabel("weak head − energy control, IoU")
ax[1].set_title("Only the frozen backbone beats the energy control")
ax[1].legend(fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(HERE / "fig1_modes.png", dpi=130)
