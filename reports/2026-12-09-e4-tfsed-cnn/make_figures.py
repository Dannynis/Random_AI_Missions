"""Figure for E4: CNN14 vs AST, frozen / top2 / fine-tuned, weak head vs energy control and mask mass in GT.

usage: python make_figures.py   (run from the repo root)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARM = "gwrp995_gate"
R = Path("results")
# E2 scene set (offset 0): the only set with all three AST modes.
CNN = {m: R / f"e4_tfsed_cnn/{j}/summary_{m}_s0.json" for m, j in
       [("frozen", 1398150), ("top2", 1398149), ("ft", 1398148)]}
AST = {"frozen": R / "e2_tfsed_pretrained/1365850/summary.json",
       "top2": R / "e3_tfsed_locality/1389402/summary_top2_s0.json",
       "ft": R / "e2_tfsed_pretrained/1365945/summary.json"}


def seeds(s, arm=ARM):
    return {int(k.split("|")[1]): v["iou"] for k, v in s["per_seed"].items() if k.split("|")[0] == arm}


def energy_seeds(s):
    me = seeds(s)
    c = s["criteria"]["Q1_beats_energy"]["iou"]["per_seed"]
    return {k: me[k] - d for k, d in zip(sorted(me), c)}


def stats(paths):
    out = {}
    for m in ("frozen", "top2", "ft"):
        s = json.loads(paths[m].read_text())
        w, e = seeds(s), energy_seeds(s)
        t = s["table"][f"{ARM}|test"]
        out[m] = dict(w=np.array([w[k] for k in sorted(w)]), e=np.array([e[k] for k in sorted(e)]),
                      mass=t["mass_in_gt"][0], map=t["clip_map"][0])
    return out


def main():
    modes = ["frozen", "top2", "ft"]
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    for i, (name, base) in enumerate([("AST", AST), ("CNN14", CNN)]):
        st = stats(base)
        x = np.arange(len(modes)) + (i - 0.5) * 0.35
        col = ["tab:blue", "tab:orange"][i]
        ms = [m for m in modes if m in st]
        xs = [x[modes.index(m)] for m in ms]
        ax[0].bar(xs, [st[m]["w"].mean() for m in ms], 0.33, color=col, label=f"{name} weak head")
        ax[0].scatter(xs, [st[m]["e"].mean() for m in ms], marker="_", s=400, color="k", zorder=3,
                      label="energy control" if i == 0 else None)
        for xx, m in zip(xs, ms):
            ax[0].scatter(np.full(5, xx), st[m]["w"], s=8, color="k", alpha=0.5, zorder=4)
            d = st[m]["w"] - st[m]["e"]
            ax[1].scatter(np.full(len(d), xx), d, s=14, color=col, label=name if m == ms[0] else None)
        ax[2].plot([st[m]["mass"] for m in ms], [st[m]["w"].mean() for m in ms], "o-", color=col, label=name)
        for m in ms:
            ax[2].annotate(m, (st[m]["mass"], st[m]["w"].mean()), textcoords="offset points", xytext=(4, 4), fontsize=8)
    for a in ax[:2]:
        a.set_xticks(range(len(modes)), modes)
    ax[0].set_ylabel("T-F IoU (E2 scenes)")
    ax[0].set_ylim(0.1, 0.26)
    ax[0].legend(fontsize=8)
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].axhline(0.03, color="grey", lw=0.8, ls="--")
    ax[1].set_ylabel("weak head - energy control (per seed)")
    ax[1].legend(fontsize=8)
    ax[2].set_xlabel("share of mask mass inside ground truth")
    ax[2].set_ylabel("weak head IoU")
    ax[2].legend(fontsize=8)
    fig.suptitle("Backbone training mode, AST vs CNN14 (E2 scene set, 5 seeds)")
    fig.tight_layout()
    fig.savefig(Path(__file__).with_name("fig1_cnn_vs_ast.png"), dpi=130)


if __name__ == "__main__":
    main()
