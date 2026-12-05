"""Figures for E1 from the two synced summaries (U-Net width 32 and width 64)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("../../results/e1_tfsed_real")
runs = {32: "1355003", 64: "1355004"}
S = {w: json.loads((root / j / "summary.json").read_text()) for w, j in runs.items()}
arms = ["gmp", "gwrp90", "lsp", "v2", "gwrp99", "gwrp995", "gwrp99_gate", "gwrp995_gate", "energy", "strong"]
names = ["GMP", "GWRP 0.9", "lin. softmax", "v2", "GWRP 0.99", "GWRP 0.995", "GWRP 0.99\n+ gate",
         "GWRP 0.995\n+ gate", "energy\n(class-blind)", "strong\nlabels"]
cols = ["#9aa7b5"] * 6 + ["#2f6db3"] * 2 + ["#e08a2c", "#4a4a4a"]

fig, axes = plt.subplots(1, 2, figsize=(13, 3.8), sharey=True)
for ax, w in zip(axes, (32, 64)):
    t = S[w]["table"]
    m = [t[f"{a}|test"]["iou"][0] for a in arms]
    sd = [t[f"{a}|test"]["iou"][1] for a in arms]
    ax.bar(range(len(arms)), m, yerr=sd, color=cols, capsize=2)
    for i, v in enumerate(m):
        ax.text(i, v + 0.008, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(arms)))
    ax.set_xticklabels(names, fontsize=7.5)
    ax.set_title(f"U-Net width {w}: test T-F IoU (5 seeds)")
    ax.grid(axis="y", alpha=0.3)
axes[0].set_ylabel("IoU")
fig.tight_layout()
fig.savefig("fig1_iou_by_arm.png", dpi=140)

# Fig 2: per-class IoU, gated weak head vs the energy control vs strong labels (width 64).
pc = S[64]["per_class_iou"]
cls = sorted(pc["strong"], key=lambda c: pc["energy"][c] - pc["gwrp99_gate"][c])
x = np.arange(len(cls))
fig, ax = plt.subplots(figsize=(13, 3.8))
for off, a, col, lab in ((-0.27, "gwrp99_gate", "#2f6db3", "GWRP 0.99 + gate"),
                         (0.0, "energy", "#e08a2c", "energy control (class-blind)"),
                         (0.27, "strong", "#4a4a4a", "strong labels")):
    ax.bar(x + off, [pc[a][c] for c in cls], 0.27, color=col, label=lab)
ax.set_xticks(x)
ax.set_xticklabels([c.replace("_", " ") for c in cls], rotation=40, ha="right", fontsize=8)
ax.set_ylabel("test IoU (width 64)")
ax.set_title("Per-class IoU, sorted by (energy control - gated weak head)")
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig("fig2_per_class.png", dpi=140)

for w in (32, 64):
    c = S[w]["criteria"]
    print(w, {k: (round(v["iou"]["mean"], 4), v["iou"]["wins"], v["pass_"]) for k, v in c.items() if k.startswith("R")},
          "disc", round(c["R1_gate"]["disc_auc"]["mean"], 4), "gap", round(c["D_strong_gap"]["mean"], 3),
          "d995", round(c["D_decay995"]["mean"], 4))
    print("  gain", {a: round(v["mean"], 4) for a, v in c["D_gain_shift"].items()})
pc = S[64]["per_class_iou"]
print({c: (round(pc["gwrp99_gate"][c], 3), round(pc["energy"][c], 3), round(pc["strong"][c], 3)) for c in cls})
print("weak>energy classes:", [c for c in cls if pc["gwrp99_gate"][c] > pc["energy"][c]])
