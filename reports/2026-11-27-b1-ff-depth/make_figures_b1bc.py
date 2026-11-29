"""Figures for the B1b / B1c follow-ups. Reads the summary.json files of the main sweep, B1b and B1c."""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "../../results/b1_ff_depth")
def agg(run):
    return json.load(open(os.path.join(R, run, "summary.json")))["agg"]
A = {}
for run in ["1303586", "1309619", "1309620", "1309642", "1309643"]:
    A.update(agg(run))
DS = [("cifar10", "CIFAR-10"), ("cifar100", "CIFAR-100")]

# fig3: depth-12 block curves for every local objective vs bp
RULES = [("bp", "backprop", "#1f4e79"), ("local_aux", "local, conv aux head", "#b03a2e"),
         ("local_rec_clip", "local CE + reconstruction (clipped)", "#7d3c98"),
         ("local_ce", "local CE, linear head", "#d9822b")]
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
for ax, (ds, dname) in zip(axs, DS):
    for r, lab, col in RULES:
        y = A[f"{r}|{ds}|d12"]["block_acc_mean"]
        ax.plot(range(1, 13), y, marker=".", color=col, label=lab)
    ax.set_title(f"{dname}, depth 12"); ax.set_xlabel("block"); ax.set_ylabel("linear-probe test accuracy"); ax.grid(alpha=.3)
axs[0].legend(fontsize=8)
fig.suptitle("B1b: stronger local objectives, 3 seeds (mean)")
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig3_b1b_objectives.png"), dpi=130)

# fig4: accuracy vs width multiplier at depth 8
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
for ax, (ds, dname) in zip(axs, DS):
    for r, lab, col in RULES[:2]:
        keys = [f"{r}|{ds}|d8", f"{r}|{ds}|d8|w2", f"{r}|{ds}|d8|w4"]
        m = [A[k]["head_acc_mean"] for k in keys]; s = [A[k]["head_acc_std"] for k in keys]
        ax.errorbar([1, 2, 4], m, yerr=s, marker="o", color=col, label=lab, capsize=3)
    ax.set_xscale("log", base=2); ax.set_xticks([1, 2, 4]); ax.set_xticklabels(["x1", "x2", "x4"])
    ax.set_title(f"{dname}, depth 8"); ax.set_xlabel("channel width multiplier"); ax.set_ylabel("test accuracy"); ax.grid(alpha=.3)
axs[0].legend(fontsize=8)
fig.suptitle("B1c: width does not close the gap (3 seeds)")
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig4_b1c_width.png"), dpi=130)

for ds, _ in DS:
    for w in ["", "|w2", "|w4"]:
        b = A[f"bp|{ds}|d8{w}"]["head_acc_mean"]; l = A[f"local_aux|{ds}|d8{w}"]["head_acc_mean"]
        print(ds, w or "|w1", f"bp {b:.4f} local_aux {l:.4f} gap {100*(b-l):.1f} pp")
    y = A[f"local_rec_clip|{ds}|d12"]["block_acc_mean"]
    print(ds, "local_rec_clip d12 b6", round(y[5], 4), "b12", round(y[11], 4), "diff pp", round(100 * (y[11] - y[5]), 2))
