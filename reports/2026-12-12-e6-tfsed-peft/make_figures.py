"""Figure for E6 (with the finished E7 points): safety vs usefulness of small AST adaptations.

usage: python reports/2026-12-12-e6-tfsed-peft/make_figures.py   (run from the repo root)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARM = "gwrp995_gate"
R = Path("results")
E6, E7 = "e6_tfsed_peft", "e7_tfsed_peft_dose/1429922"
RUNS = {
    "E2 scenes": {"frozen": "e2_tfsed_pretrained/1365850/summary.json", "ln": f"{E6}/1424399/summary_ln_s0.json",
                  "bias": f"{E6}/1424400/summary_bias_s0.json", "lora": f"{E6}/1424400/summary_lora_s0.json",
                  "lpft": f"{E6}/1424399/summary_lpft_s0.json", "ft": "e2_tfsed_pretrained/1365945/summary.json",
                  "bias lr3e-3 (E7)": f"{E7}/summary_bias3e3_s0.json", "lora lr5e-5 (E7)": f"{E7}/summary_lora5e5_s0.json"},
    "fresh set 1": {"frozen": "e3_tfsed_locality/1389403/summary_frozen_s100.json",
                    "ln": f"{E6}/1424399/summary_ln_s100.json", "bias": f"{E6}/1424400/summary_bias_s100.json",
                    "lora": f"{E6}/1424400/summary_lora_s100.json", "lpft": f"{E6}/1424399/summary_lpft_s100.json",
                    "ft": "e3_tfsed_locality/1389401/summary_ft_s100.json"},
    "fresh set 2": {"frozen": "e3_tfsed_locality/1389403/summary_frozen_s200.json",
                    "ln": f"{E6}/1424402/summary_ln_s200.json", "bias": f"{E6}/1424402/summary_bias_s200.json",
                    "lpft": f"{E6}/1424401/summary_lpft_s200.json"},
}
MODES = ["frozen", "ln", "bias", "lora", "lpft", "ft"]
COL = {"frozen": "tab:green", "ln": "tab:olive", "bias": "tab:cyan", "lora": "tab:purple", "lpft": "tab:orange",
       "ft": "tab:red", "bias lr3e-3 (E7)": "tab:blue", "lora lr5e-5 (E7)": "tab:pink"}


def load(p):
    s = json.loads((R / p).read_text())
    w = np.array([v["iou"] for k, v in sorted(s["per_seed"].items()) if k.split("|")[0] == ARM])
    return w, s["table"]["strong|test"]["iou"][0]


def main():
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for i, (scen, runs) in enumerate(RUNS.items()):
        for j, m in enumerate(MODES):
            if m not in runs:
                continue
            w, _ = load(runs[m])
            x = i + (j - 2.5) * 0.14
            ax[0].bar(x, w.mean(), 0.12, color=COL[m], label=m if i == 0 else None)
            ax[0].scatter(np.full(len(w), x), w, s=6, color="k", alpha=0.5, zorder=3)
    ax[0].set_xticks(range(3), list(RUNS))
    ax[0].set_ylim(0.14, 0.26)
    ax[0].set_ylabel("weak head T-F IoU")
    ax[0].legend(fontsize=7, ncol=3)
    runs = RUNS["E2 scenes"]
    fw, fs = load(runs["frozen"])
    ax[1].fill_between([0.02, 0.06], -0.006, 0.02, color="0.9", label="safe and useful")
    ax[1].axhline(0.02, color="0.5", ls="--", lw=0.8)
    ax[1].axvline(0.02, color="0.5", ls="--", lw=0.8)
    for m, p in runs.items():
        w, s = load(p)
        ax[1].scatter(s - fs, fw.mean() - w.mean(), color=COL[m], s=50, marker="o" if "E7" not in m else "s")
        ax[1].annotate(m, (s - fs, fw.mean() - w.mean()), fontsize=7, xytext=(4, -9 if "lora lr" in m else 3), textcoords="offset points")
    ax[1].set_xlabel("strong-label gain over frozen (IoU)")
    ax[1].set_ylabel("weak-head loss vs frozen (IoU)")
    ax[1].set_title("E2 scenes: shaded = safe (S1) and useful (S2); no mode reaches it", fontsize=9)
    fig.tight_layout()
    fig.savefig(Path(__file__).parent / "fig1_peft.png", dpi=130)


if __name__ == "__main__":
    main()
