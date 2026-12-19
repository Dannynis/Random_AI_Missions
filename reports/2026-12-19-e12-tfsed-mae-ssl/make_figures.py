"""Figure and dose table for E12 (L2-SP anchor on the self-supervised AudioMAE), next to E10 (label-trained AudioMAE)
and the AST curves of E8/E9.

usage: python reports/2026-12-19-e12-tfsed-mae-ssl/make_figures.py   (run from the repo root, after syncing results)
"""
import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, Path(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


e9 = _load("e9fig", "reports/2026-12-14-e9-tfsed-mild-anchor/make_figures.py")
e10 = _load("e10fig", "reports/2026-12-17-e10-tfsed-mae-anchor/make_figures.py")

E12 = "e12_tfsed_mae_ssl"
A, B, C, D, E = (f"{E12}/{j}" for j in ("1492511", "1492512", "1492513", "1492514", "1492523"))
SSL = {
    "frozen": {0: f"{A}/summary_frozen_s0.json", 100: f"{B}/summary_frozen_s100.json", 200: f"{E}/summary_frozen_s200.json"},
    "ft": {0: f"{A}/summary_ft_s0.json", 100: f"{B}/summary_ft_s100.json"},
    "sp0": {0: f"{A}/summary_sp0_s0.json", 100: f"{B}/summary_sp0_s100.json"},
    "sp3e1": {0: f"{A}/summary_sp3e1_s0.json", 100: f"{B}/summary_sp3e1_s100.json", 200: f"{E}/summary_sp3e1_s200.json"},
    "sp1": {0: f"{A}/summary_sp1_s0.json", 100: f"{B}/summary_sp1_s100.json"},
    "sp3e2": {0: f"{C}/summary_sp3e2_s0.json", 100: f"{D}/summary_sp3e2_s100.json"},
    "sp2": {0: f"{C}/summary_sp2_s0.json", 100: f"{D}/summary_sp2_s100.json"},
}
NETS = [(e9.B10, "AST 10-10 (AudioSet labels)", "tab:blue"), (e9.B16, "AST 16-16 (AudioSet labels)", "tab:purple"),
        (e10.BM, "AudioMAE, label fine-tuned (E10)", "tab:orange"), (SSL, "AudioMAE, self-supervised only (E12)", "tab:red")]


def main():
    rows = []
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.4))
    for bb, name, c in NETS:
        pts = []
        for m, a in sorted(e9.ALPHA.items(), key=lambda x: -x[1]):
            if m not in bb or (d := e9.delta(bb, m)) is None:
                continue
            pts.append((a, *d))
            if bb is SSL:
                rows.append((name, f"α = {a:g}", *d))
        if (d := e9.delta(bb, "ft")) is not None:
            ax[0].axhline(d[0], color=c, ls=":", lw=0.9, label=f"{name}, unanchored")
            if bb is SSL:
                rows.append((name, "no anchor", *d))
        p = np.array([x[:4] for x in pts])
        ax[0].plot(p[:, 0], p[:, 1], "o-", color=c, label=name)
        ax[1].plot(p[:, 3], p[:, 1], "o-", color=c, label=name)
    for i in (0, 1):
        ax[i].axhline(0, color="tab:green", lw=0.9)
        ax[i].set_xscale("log")
        ax[i].set_ylabel("weak-head T-F IoU minus frozen")
        ax[i].set_ylim(-0.08, 0.03)
        ax[i].legend(fontsize=6.5)
    ax[0].set_xlabel("L2-SP anchor strength α")
    ax[1].set_xlabel("relative backbone movement ‖w − w0‖ / ‖w0‖")
    ax[0].set_title("self-supervised AudioMAE gains like AST; label-fine-tuned AudioMAE does not", fontsize=9)
    ax[1].set_title("same data against movement", fontsize=9)
    fig.tight_layout()
    out = Path(__file__).parent
    fig.savefig(out / "fig1_dose_ssl_vs_labelled.png", dpi=130)
    with open(out / "dose_table.md", "w", encoding="utf-8") as f:
        f.write("| Backbone | Anchor | weak − frozen | strong − frozen | movement | scene sets |\n|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r[0]} | {r[1]} | {r[2]:+.4f} | {r[3]:+.4f} | {r[4]:.1e} | {r[5]} |\n")
    print((out / "dose_table.md").read_text(encoding="utf-8").encode("ascii", "replace").decode())


if __name__ == "__main__":
    main()
