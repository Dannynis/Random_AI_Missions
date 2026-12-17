"""Figures and dose table for E10 (L2-SP anchor on AudioMAE), next to the AST curves of E8/E9.

usage: python reports/2026-12-17-e10-tfsed-mae-anchor/make_figures.py   (run from the repo root)
"""
import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_spec = importlib.util.spec_from_file_location("e9fig", Path("reports/2026-12-14-e9-tfsed-mild-anchor/make_figures.py"))
e9 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e9)

E10 = "e10_tfsed_mae_anchor"
A, B, C, D = (f"{E10}/{j}" for j in ("1455789", "1455790", "1455791", "1455792"))
BM = {
    "frozen": {0: f"{A}/summary_frozen_s0.json", 100: f"{B}/summary_frozen_s100.json", 200: f"{C}/summary_frozen_s200.json"},
    "ft": {0: f"{A}/summary_ft_s0.json"},
    "sp0": {0: f"{A}/summary_sp0_s0.json", 100: f"{B}/summary_sp0_s100.json", 200: f"{D}/summary_sp0_s200.json"},
    "sp3e1": {0: f"{A}/summary_sp3e1_s0.json", 100: f"{B}/summary_sp3e1_s100.json", 200: f"{D}/summary_sp3e1_s200.json"},
    "sp1": {0: f"{A}/summary_sp1_s0.json", 100: f"{B}/summary_sp1_s100.json", 200: f"{C}/summary_sp1_s200.json"},
    "sp3e2": {0: f"{B}/summary_sp3e2_s0.json"},
    "sp2": {0: f"{B}/summary_sp2_s0.json"},
}
NETS = [(e9.B10, "AST 10-10", "tab:blue"), (e9.B16, "AST 16-16", "tab:purple"), (BM, "AudioMAE", "tab:orange")]


def main():
    rows = []
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.4))
    for bb, name, c in NETS:
        pts = []
        for m, a in sorted(e9.ALPHA.items(), key=lambda x: -x[1]):
            if m not in bb or (d := e9.delta(bb, m)) is None:
                continue
            pts.append((a, *d))
            if bb is BM:
                rows.append((name, f"α = {a:g}", *d))
        if (d := e9.delta(bb, "ft")) is not None:
            ax[0].axhline(d[0], color=c, ls=":", lw=0.9, label=f"{name} unanchored")
            if bb is BM:
                rows.append((name, "no anchor", *d))
        p = np.array([x[:4] for x in pts])
        ax[0].plot(p[:, 0], p[:, 1], "o-", color=c, label=name)
        ax[1].plot(p[:, 3], p[:, 1], "o-", color=c, label=name)
    for i in (0, 1):
        ax[i].axhline(0, color="tab:green", lw=0.9)
        ax[i].set_xscale("log")
        ax[i].set_ylabel("weak-head T-F IoU minus frozen")
        ax[i].set_ylim(-0.08, 0.03)
        ax[i].legend(fontsize=7)
    ax[0].set_xlabel("L2-SP anchor strength α")
    ax[1].set_xlabel("relative backbone movement ‖w − w0‖ / ‖w0‖")
    ax[0].set_title("AudioMAE never rises above frozen; AST peaks at α ≈ 0.1 to 0.3", fontsize=9)
    ax[1].set_title("same data against movement: AudioMAE loses IoU at movements where AST gains", fontsize=9)
    fig.tight_layout()
    out = Path(__file__).parent
    fig.savefig(out / "fig1_dose_mae_vs_ast.png", dpi=130)
    with open(out / "dose_table.md", "w", encoding="utf-8") as f:
        f.write("| Backbone | Anchor | weak − frozen | strong − frozen | movement | scene sets |\n|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r[0]} | {r[1]} | {r[2]:+.4f} | {r[3]:+.4f} | {r[4]:.1e} | {r[5]} |\n")
    print((out / "dose_table.md").read_text(encoding="utf-8").encode("ascii", "replace").decode())


if __name__ == "__main__":
    main()
