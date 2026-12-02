"""Figures for D1 from the synced summaries (CIFAR-10 run and CIFAR-100 run)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("../../results/d1_dd_labels")
cells = {}
for j in ("1325514", "1325515"):
    cells.update(json.loads((root / j / "summary.json").read_text())["cells"])
students = ["convnet", "resnet18", "vit", "mlp"]
snames = ["ConvNet", "ResNet-18", "ViT", "MLP"]

# Fig 1: paired difference vs the best early-stopped teacher, krr and mix, per cell.
fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), sharey=False)
for ax, (ds, ipc) in zip(axes, [("cifar10", 10), ("cifar100", 10), ("cifar10", 50), ("cifar100", 50)]):
    x = np.arange(len(students))
    for off, key, col, lab in ((-0.18, "krr_vs_tbest", "#2f6db3", "KRR labels"),
                               (0.18, "mix_vs_tbest", "#e08a2c", "1/2 KRR + 1/2 teacher")):
        d = [cells[f"{ds}|ipc{ipc}|{s}"][key] for s in students]
        m = np.array([v["mean"] for v in d]) * 100
        lo = m - np.array([v["lo"] for v in d]) * 100
        hi = np.array([v["hi"] for v in d]) * 100 - m
        ax.bar(x + off, m, 0.36, yerr=[lo, hi], color=col, capsize=2, label=lab)
    ax.axhline(0, color="k", lw=0.8)
    ax.axhline(1, color="k", lw=0.6, ls=":")
    ax.set_xticks(x, snames, fontsize=8)
    ax.set_title(f"{'CIFAR-10' if ds == 'cifar10' else 'CIFAR-100'}, IPC {ipc}", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("test acc − best early-stopped teacher (pt)")
axes[0].legend(fontsize=8, frameon=False)
fig.suptitle("D1: label arms vs the validation-tuned early-stopped teacher (10 paired runs, 95% CI; dotted = +1 pt bar)",
             fontsize=10)
fig.tight_layout()
fig.savefig("fig1_vs_teacher.png", dpi=130)

# Fig 2: absolute accuracy of every arm.
arms = ["hard", "tconvnet", "tresnet18", "krr", "mix"]
anames = ["hard", "ConvNet teacher", "ResNet-18 teacher", "KRR", "mix"]
cols = ["#9a9a9a", "#b0413e", "#d98b88", "#2f6db3", "#e08a2c"]
fig, axes = plt.subplots(2, 2, figsize=(12, 6.5))
for ax, (ds, ipc) in zip(axes.flat, [("cifar10", 10), ("cifar10", 50), ("cifar100", 10), ("cifar100", 50)]):
    x = np.arange(len(students))
    for i, (a, n, c) in enumerate(zip(arms, anames, cols)):
        m = [cells[f"{ds}|ipc{ipc}|{s}"]["mean"][a] * 100 for s in students]
        e = [cells[f"{ds}|ipc{ipc}|{s}"]["std"][a] * 100 / np.sqrt(10) for s in students]
        ax.bar(x + (i - 2) * 0.16, m, 0.16, yerr=e, color=c, capsize=1.5, label=n)
    ax.set_xticks(x, snames, fontsize=8)
    ax.set_title(f"{'CIFAR-10' if ds == 'cifar10' else 'CIFAR-100'}, IPC {ipc}", fontsize=10)
    ax.set_ylabel("test accuracy (%)")
    ax.spines[["top", "right"]].set_visible(False)
axes[0, 0].legend(fontsize=7, frameon=False, ncol=2)
fig.tight_layout()
fig.savefig("fig2_all_arms.png", dpi=130)
print("ok")
