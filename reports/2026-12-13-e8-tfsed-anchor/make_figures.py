"""Figures for E8 (anchored fine-tuning), with the E6 / E7 points for context.

usage: python reports/2026-12-13-e8-tfsed-anchor/make_figures.py   (run from the repo root)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARM = "gwrp995_gate"
R = Path("results")
E6, E7, E8 = "e6_tfsed_peft", "e7_tfsed_peft_dose", "e8_tfsed_anchor"
FROZEN = {0: "e2_tfsed_pretrained/1365850/summary.json", 100: "e3_tfsed_locality/1389403/summary_frozen_s100.json",
          200: "e3_tfsed_locality/1389403/summary_frozen_s200.json"}
FT0 = "e2_tfsed_pretrained/1365945/summary.json"
SP = {"sp0": 1.0, "sp1": 0.1, "sp2": 0.01, "sp3": 0.001}


def e8(mode, off):
    job = {"sp": "1435148", "fd": "1435149"}[mode[:2]] if off in (0, 100) else {"sp": "1435162", "fd": "1435163"}[mode[:2]]
    return f"{E8}/{job}/summary_{mode}_s{off}.json"


def load(p):
    s = json.loads((R / p).read_text())
    ps = s["per_seed"]
    w = np.array([v["iou"] for k, v in sorted(ps.items()) if k.split("|")[0] == ARM])
    mv = [v.get("move") for k, v in sorted(ps.items()) if k.split("|")[0] == ARM]
    mv = np.array(mv, dtype=float) if mv and mv[0] is not None else None
    return w, s["table"]["strong|test"]["iou"][0], mv


def main():
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    # left: weak IoU against backbone movement, L2-SP dose and distillation
    for off, mk in [(0, "o"), (100, "s"), (200, "^")]:
        fw = load(FROZEN[off])[0].mean()
        ax[0].axhline(fw, color="tab:green", lw=0.8, ls=[":", "--", "-."][off // 100])
        for m in ["sp0", "sp1", "sp2", "sp3", "fd1", "fd10"]:
            p = e8(m, off)
            if not (R / p).exists():
                continue
            w, _, mv = load(p)
            ax[0].scatter(mv.mean(), w.mean(), marker=mk, color="tab:blue" if m.startswith("sp") else "tab:orange", s=40)
            if off == 0:
                lab = f"L2-SP α={SP[m]:g}" if m in SP else f"distill β={m[2:]}"
                ax[0].annotate(lab, (mv.mean(), w.mean()), fontsize=7, xytext=(5, 3), textcoords="offset points")
    ax[0].axhline(load(FT0)[0].mean(), color="tab:red", lw=0.8, label="full fine-tuning (E2 scenes)")
    ax[0].plot([], [], color="tab:green", lw=0.8, label="frozen (one line per scene set)")
    ax[0].set_xscale("log")
    ax[0].set_xlabel("backbone movement ||w − w0|| / ||w0|| (weak arm)")
    ax[0].set_ylabel("weak head T-F IoU")
    ax[0].set_title("circles E2 scenes, squares fresh set 1, triangles fresh set 2", fontsize=9)
    ax[0].legend(fontsize=7, loc="lower left")
    # right: weak loss against strong gain on the E2 scenes, E6/E7/E8
    fw, fs, _ = load(FROZEN[0])
    pts = {"ln (E6)": f"{E6}/1424399/summary_ln_s0.json", "bias (E6)": f"{E6}/1424400/summary_bias_s0.json",
           "lora (E6)": f"{E6}/1424400/summary_lora_s0.json", "lpft (E6)": f"{E6}/1424399/summary_lpft_s0.json",
           "bias 3e-3 (E7)": f"{E7}/1429922/summary_bias3e3_s0.json", "bias 1e-2 (E7)": f"{E7}/1435108/summary_bias1e2_s0.json",
           "lora 5e-5 (E7)": f"{E7}/1429922/summary_lora5e5_s0.json", "ft": FT0}
    pts.update({f"L2-SP α={a:g}": e8(m, 0) for m, a in SP.items()})
    pts.update({"distill β=1": e8("fd1", 0), "distill β=10": e8("fd10", 0)})
    ax[1].fill_between([0.02, 0.06], -0.03, 0.02, color="0.9", label="safe and useful")
    ax[1].axhline(0.02, color="0.5", ls="--", lw=0.8)
    ax[1].axvline(0.02, color="0.5", ls="--", lw=0.8)
    ax[1].axhline(0.0, color="0.7", lw=0.6)
    for lab, p in pts.items():
        w, s, _ = load(p)
        c = "tab:blue" if "L2-SP" in lab else "tab:orange" if "distill" in lab else "tab:red" if lab == "ft" else "0.5"
        ax[1].scatter(s - fs, fw.mean() - w.mean(), color=c, s=40)
        ax[1].annotate(lab, (s - fs, fw.mean() - w.mean()), fontsize=6.5, xytext=(4, 3), textcoords="offset points")
    ax[1].set_xlabel("strong-label gain over frozen (IoU)")
    ax[1].set_ylabel("weak-head loss vs frozen (IoU); below 0 = better than frozen")
    ax[1].set_title("E2 scenes: no mode reaches the shaded corner", fontsize=9)
    fig.tight_layout()
    fig.savefig(Path(__file__).parent / "fig1_anchor.png", dpi=130)


if __name__ == "__main__":
    main()
