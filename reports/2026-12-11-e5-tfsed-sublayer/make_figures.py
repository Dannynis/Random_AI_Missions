"""Figure for E5: AST weak-head IoU when only attention, only MLP, all, or nothing is fine-tuned.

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
RUNS = {
    "E2 scenes": {"frozen": "e2_tfsed_pretrained/1365850/summary.json",
                  "attn": "e5_tfsed_sublayer/1409177/summary_attn_s0.json",
                  "mlp": "e5_tfsed_sublayer/1409178/summary_mlp_s0.json",
                  "ft": "e2_tfsed_pretrained/1365945/summary.json"},
    "fresh set 1": {"frozen": "e3_tfsed_locality/1389403/summary_frozen_s100.json",
                    "attn": "e5_tfsed_sublayer/1409177/summary_attn_s100.json",
                    "mlp": "e5_tfsed_sublayer/1409178/summary_mlp_s100.json",
                    "ft": "e3_tfsed_locality/1389401/summary_ft_s100.json"},
    "fresh set 2": {"frozen": "e3_tfsed_locality/1389403/summary_frozen_s200.json",
                    "attn": "e5_tfsed_sublayer/1409179/summary_attn_s200.json",
                    "mlp": "e5_tfsed_sublayer/1409179/summary_mlp_s200.json"},
}
MODES = ["frozen", "attn", "mlp", "ft"]
COL = {"frozen": "tab:green", "attn": "tab:blue", "mlp": "tab:orange", "ft": "tab:red"}


def load(p):
    s = json.loads((R / p).read_text())
    w = np.array([v["iou"] for k, v in sorted(s["per_seed"].items()) if k.split("|")[0] == ARM])
    t = s["table"][f"{ARM}|test"]
    return w, t["mass_in_gt"][0], t["clip_map"][0], s["table"]["strong|test"]["iou"][0]


def main():
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for i, (scen, runs) in enumerate(RUNS.items()):
        for j, m in enumerate(MODES):
            if m not in runs:
                continue
            w, mass, mp, strong = load(runs[m])
            x = i + (j - 1.5) * 0.2
            ax[0].bar(x, w.mean(), 0.18, color=COL[m], label=m if i == 0 else None)
            ax[0].scatter(np.full(len(w), x), w, s=8, color="k", alpha=0.5, zorder=3)
            ax[1].scatter(mass, w.mean(), color=COL[m], marker="osD"[i], s=40,
                          label=f"{m}" if i == 0 else None)
            ax[2].scatter(strong, w.mean(), color=COL[m], marker="osD"[i], s=40)
    ax[0].set_xticks(range(3), list(RUNS))
    ax[0].set_ylim(0.12, 0.26)
    ax[0].set_ylabel("weak head T-F IoU")
    ax[0].legend(fontsize=8)
    ax[1].set_xlabel("share of mask mass inside ground truth")
    ax[1].set_ylabel("weak head IoU")
    ax[1].legend(fontsize=8, title="o E2, s fresh1, D fresh2", title_fontsize=7)
    ax[2].set_xlabel("strong-label head IoU")
    ax[2].set_ylabel("weak head IoU")
    fig.suptitle("AST: which sublayers are fine-tuned (5 seeds per bar)")
    fig.tight_layout()
    fig.savefig(Path(__file__).with_name("fig1_sublayer.png"), dpi=130)


if __name__ == "__main__":
    main()
