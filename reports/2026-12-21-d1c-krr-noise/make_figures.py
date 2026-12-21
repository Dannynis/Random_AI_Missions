"""Figures for the D1c report. usage: python make_figures.py <summary.json> [<summary.json> ...]"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
ARMS = ["fresh1", "fresh2", "fresh8", "fresh8r2", "fresh8r1"]
LAB = ["1 net", "2 nets\n(D1)", "8 nets", "8 nets\nridge 10x", "8 nets\nridge 100x"]
COL = {"convnet": "#1f77b4", "vit": "#2ca02c", "mlp": "#9467bd"}

cells, check = {}, {}
for p in sys.argv[1:]:
    s = json.loads(Path(p).read_text())
    cells.update(s["cells"]); check.update(s["check"])
dsets = sorted({k.split("|")[0] for k in cells})

fig, axes = plt.subplots(1, len(dsets) + 1, figsize=(5.4 * (len(dsets) + 1), 4.2), squeeze=False)
for ax, ds in zip(axes[0], dsets):
    for arch, c in COL.items():
        cell = cells[f"{ds}|{arch}"]
        ref = cell["fresh2"]["mean"]
        ax.plot(range(len(ARMS)), [100 * (cell[a]["mean"] - ref) for a in ARMS], "o-", color=c, label=arch)
    ax.axhline(0, color="k", lw=0.6)
    ax.axvline(2.5, color="grey", lw=0.6, ls=":")
    ax.set_xticks(range(len(ARMS))); ax.set_xticklabels(LAB, fontsize=8)
    ax.set_ylabel("test accuracy minus 2 nets per step (pt)")
    ax.set_title(f"{ds}, IPC 10: nets per kernel and ridge")
    ax.legend(fontsize=8)
ax = axes[0][-1]
for ds in dsets:
    n2 = check[f"{ds}|fresh2"]["norm"]
    ax.plot(range(len(ARMS)), [check[f"{ds}|{a}"]["norm"] / n2 for a in ARMS], "s-", label=ds)
ax.axhline(1, color="k", lw=0.6)
ax.set_xticks(range(len(ARMS))); ax.set_xticklabels(LAB, fontsize=8)
ax.set_ylabel("mean label row norm, relative to 2 nets per step")
ax.set_title("label size")
ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(HERE / "fig1_noise_and_ridge.png", dpi=130)
