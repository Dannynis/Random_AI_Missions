"""Figures for the D1b report. usage: python make_figures.py <summary.json> [<summary.json> ...]"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
ARMS = ["fixed1", "pool4", "pool32", "fresh2", "fresh8"]
LAB = ["1 fixed pair", "4 fixed pairs", "32 fixed pairs", "fresh pair\nper step", "fresh 8 nets\nper step"]
COL = {"convnet": "#1f77b4", "resnet18": "#d62728", "vit": "#2ca02c", "mlp": "#9467bd"}

cells, check = {}, {}
for p in sys.argv[1:]:
    s = json.loads(Path(p).read_text())
    cells.update(s["cells"]); check.update(s["check"])
dsets = sorted({k.split("|")[0] for k in cells})

fig, axes = plt.subplots(1, len(dsets), figsize=(6.2 * len(dsets), 4.2), squeeze=False)
for ax, ds in zip(axes[0], dsets):
    for arch, c in COL.items():
        cell = cells.get(f"{ds}|{arch}")
        if not cell or any(a not in cell for a in ARMS):
            continue
        ref = cell["fresh2"]["mean"]
        ax.plot(range(len(ARMS)), [100 * (cell[a]["mean"] - ref) for a in ARMS], "o-", color=c, label=arch)
    ax.axhline(0, color="k", lw=0.6)
    ax.axvline(3.5, color="grey", lw=0.6, ls=":")
    ax.set_xticks(range(len(ARMS))); ax.set_xticklabels(LAB, fontsize=8)
    ax.set_ylabel("test accuracy minus fresh pair per step (pt)")
    ax.set_title(f"{ds}, IPC 10: kernel sampling while labels are learned")
    ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(HERE / "fig1_students_vs_kernel_sampling.png", dpi=130)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for ds in dsets:
    ck = [check.get(f"{ds}|{a}") for a in ARMS]
    if not all(ck):
        continue
    axes[0].plot(range(len(ARMS)), [100 * (c["own"] - c["fresh"]) for c in ck], "s-", label=ds)
    axes[1].plot(range(len(ARMS)), [c["norm"] for c in ck], "s-", label=ds)
axes[0].set_ylabel("KRR val. accuracy: own kernels minus new kernels (pt)")
axes[1].set_ylabel("mean label row norm")
for ax in axes:
    ax.set_xticks(range(len(ARMS))); ax.set_xticklabels(LAB, fontsize=7); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(HERE / "fig2_kernel_overfit_and_label_norm.png", dpi=130)
