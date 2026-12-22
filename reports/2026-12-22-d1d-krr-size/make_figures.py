"""Figure for the D1d report. usage: python make_figures.py <summary.json> [<summary.json> ...]"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
ARMS = ["fresh2", "fresh8", "fresh8s", "fresh8n", "fresh8c"]
LAB = ["2 nets\n(D1)", "8 nets", "8 nets\nrescaled after", "8 nets\nmean size capped", "8 nets\nrows clipped"]
COL = {"convnet": "#1f77b4", "vit": "#2ca02c", "mlp": "#9467bd"}

cells = {}
for p in sys.argv[1:]:
    cells.update(json.loads(Path(p).read_text())["cells"])
dsets = sorted({k.split("|")[0] for k in cells})

fig, axes = plt.subplots(1, len(dsets), figsize=(6.2 * len(dsets), 4.2), squeeze=False)
w = 0.26
for ax, ds in zip(axes[0], dsets):
    for i, (arch, c) in enumerate(COL.items()):
        cell = cells[f"{ds}|{arch}"]
        ref = cell["fresh2"]["mean"]
        ax.bar([x + (i - 1) * w for x in range(len(ARMS))],
               [100 * (cell[a]["mean"] - ref) for a in ARMS], w, color=c, label=arch)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(range(len(ARMS))); ax.set_xticklabels(LAB, fontsize=8)
    ax.set_ylabel("test accuracy minus 2 nets per step (pt)")
    ax.set_title(f"{ds}, IPC 10: 8-net labels held at the 2-net size")
    ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(HERE / "fig1_size_control.png", dpi=130)
