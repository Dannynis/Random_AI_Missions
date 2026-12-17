"""Figures and dose table for E9 (mild L2-SP anchor), with the E8 points for the AST 10-10 dose curve.

usage: python reports/2026-12-14-e9-tfsed-mild-anchor/make_figures.py   (run from the repo root)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARM = "gwrp995_gate"
R = Path("results")
E9 = "e9_tfsed_mild_anchor"
ALPHA = {"sp0": 1.0, "sp3e1": 0.3, "sp1": 0.1, "sp3e2": 0.03, "sp2": 0.01, "sp3": 0.001}
# AST 10-10: frozen anchors and L2-SP runs per scene-set offset (E2/E3/E8/E9)
B10 = {
    "frozen": {0: "e2_tfsed_pretrained/1365850/summary.json", 100: "e3_tfsed_locality/1389403/summary_frozen_s100.json",
               200: "e3_tfsed_locality/1389403/summary_frozen_s200.json",
               300: f"{E9}/1446947/summary_frozen_s300.json", 400: f"{E9}/1446947/summary_frozen_s400.json"},
    "ft": {0: "e2_tfsed_pretrained/1365945/summary.json"},
}
for m in ("sp0", "sp1", "sp2", "sp3"):
    B10[m] = {0: f"e8_tfsed_anchor/1435148/summary_{m}_s0.json", 100: f"e8_tfsed_anchor/1435148/summary_{m}_s100.json"}
    if m in ("sp1", "sp2"):
        B10[m][200] = f"e8_tfsed_anchor/1435162/summary_{m}_s200.json"
B10["sp1"].update({300: f"{E9}/1455696/summary_sp1_s300.json", 400: f"{E9}/1446945/summary_sp1_s400.json"})
for m in ("sp3e1", "sp3e2"):
    B10[m] = {0: f"{E9}/1446945/summary_{m}_s0.json", 100: f"{E9}/1446945/summary_{m}_s100.json",
              200: f"{E9}/1446949/summary_{m}_s200.json", 300: f"{E9}/1446945/summary_{m}_s300.json"}
# AST 16-16
B16 = {m: {0: f"{E9}/1446946/summary_{m}_s0.json"} for m in ("frozen", "ft", "sp0", "sp1", "sp2", "sp3e1", "sp3e2")}
B16["frozen"].update({100: f"{E9}/1446946/summary_frozen_s100.json", 200: f"{E9}/1446948/summary_frozen_s200.json"})
B16["sp1"].update({100: f"{E9}/1446946/summary_sp1_s100.json", 200: f"{E9}/1446948/summary_sp1_s200.json"})


def load(p):
    p = R / p
    if not p.exists():
        return None
    s = json.loads(p.read_text())
    ps = s["per_seed"]
    w = {k.split("|")[1] if "|" in k else k: v for k, v in ps.items() if k.split("|")[0] == ARM}
    st = {k.split("|")[1] if "|" in k else k: v for k, v in ps.items() if k.split("|")[0] == "strong"}
    return w, st


def delta(bb, m):
    """mean over scene sets of the seed-paired (mode - frozen) weak IoU and strong IoU, plus mean movement."""
    dw, ds, mv = [], [], []
    for off, p in bb[m].items():
        a, f = load(p), load(bb["frozen"].get(off, "-"))
        if a is None or f is None:
            continue
        ks = sorted(set(a[0]) & set(f[0]))
        dw.append(np.mean([a[0][k]["iou"] - f[0][k]["iou"] for k in ks]))
        kk = sorted(set(a[1]) & set(f[1]))
        ds.append(np.mean([a[1][k]["iou"] - f[1][k]["iou"] for k in kk]))
        mv += [a[0][k].get("move") for k in ks if a[0][k].get("move") is not None]
    return (np.mean(dw), np.mean(ds), np.mean(mv) if mv else np.nan, len(dw)) if dw else None


def main():
    rows = []
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.4))
    for bb, name, c in [(B10, "AST 10-10", "tab:blue"), (B16, "AST 16-16", "tab:purple")]:
        pts = []
        for m, a in sorted(ALPHA.items(), key=lambda x: -x[1]):
            if m not in bb or (d := delta(bb, m)) is None:
                continue
            pts.append((a, *d))
            rows.append((name, f"α = {a:g}", *d))
        if (d := delta(bb, "ft")) is not None:
            rows.append((name, "no anchor", *d))
            for i in (0, 1):
                ax[i].axhline(d[i], color=c, ls=":", lw=0.9, label=f"{name} unanchored")
        p = np.array([x[:3] for x in pts])
        ax[0].plot(p[:, 0], p[:, 1], "o-", color=c, label=name)
        ax[1].plot(p[:, 0], p[:, 2], "o-", color=c, label=name)
    for i, lab in enumerate(["weak-head T-F IoU minus frozen", "strong-label T-F IoU minus frozen"]):
        ax[i].axhline(0, color="tab:green", lw=0.9)
        ax[i].set_xscale("log")
        ax[i].set_xlabel("L2-SP anchor strength α")
        ax[i].set_ylabel(lab)
        ax[i].legend(fontsize=7)
    ax[0].set_ylim(-0.08, 0.03)
    ax[0].set_title("weak labels: a peak at α ≈ 0.1 to 0.3 on both checkpoints", fontsize=9)
    ax[1].set_title("strong labels: gain rises as the anchor loosens", fontsize=9)
    fig.tight_layout()
    out = Path(__file__).parent
    fig.savefig(out / "fig1_dose.png", dpi=130)
    with open(out / "dose_table.md", "w", encoding="utf-8") as f:
        f.write("| Checkpoint | Anchor | weak − frozen | strong − frozen | movement | scene sets |\n|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r[0]} | {r[1]} | {r[2]:+.4f} | {r[3]:+.4f} | {r[4]:.1e} | {r[5]} |\n")
    print((out / "dose_table.md").read_text(encoding="utf-8").encode("ascii", "replace").decode())


if __name__ == "__main__":
    main()
