"""Figure for C1d from the synced summary.json."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("../../results/c1d_llm_corpus_scaling")
src = sys.argv[2] if len(sys.argv) > 2 else "1555303"
d = json.loads((root / src / "summary.json").read_text())
nfull = d["n_full_corpus"]
cols = {"Qwen2.5-0.5B": "#9fc5e8", "Qwen2.5-1.5B": "#5b9bd5", "Qwen2.5-7B": "#0b2f5e"}

fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
for m in d["models"]:
    T = d["tuned"][m]
    ns = sorted(T, key=lambda n: nfull if int(n) == 0 else int(n))
    x = [nfull if int(n) == 0 else int(n) for n in ns]
    v = [T[n] for n in ns]
    a.errorbar(x, [t["mean"] for t in v], yerr=[[t["mean"] - t["lo"] for t in v], [t["hi"] - t["mean"] for t in v]],
               marker="o", color=cols[m], capsize=3,
               label=f"{m.split('-')[-1]} tuned ({d['slopes'][m]['bits_per_decade']:+.2f} bits per tenfold)")
    a.axhline(d["base"][m]["shot128"]["mean"], color=cols[m], ls=":", lw=1)
a.set_xscale("log")
a.set_xlabel("shared corpus size (sentences, nested; the rightmost point is the full corpus)")
a.set_ylabel("lossless bits per sentence (1012 test sentences)")
a.set_title("(a) rate against corpus size; dotted: base coder + 128 in context", fontsize=10)
a.spines[["top", "right"]].set_visible(False); a.legend(fontsize=7, frameon=False)

for m in d["models"]:
    for t, st in sorted(d["train"][m].items()):
        if not t.endswith("__s0"):
            continue
        dev = [p for p in st["dev"] if p["step"] > 0]
        n = st["n_corpus"]
        ls = {5000: ":", 50000: "--", 500000: "-."}.get(n, "-")
        b.plot([p["seen"] for p in dev], [p["bits"] for p in dev], marker=".", color=cols[m], ls=ls, alpha=0.9,
               label=m.split("-")[-1] if n == nfull else None)
for n, ls in ((5000, ":"), (50000, "--"), (500000, "-."), (nfull, "-")):
    b.plot([], [], color="grey", ls=ls, label=f"N = {n:,}")
b.set_xscale("log")
b.set_xlabel("training sentences seen")
b.set_ylabel("dev bits per sentence (header, no overhead)")
b.set_title("(b) dev curves, seed 0: 5k and 50k overfit, 500k and 2M still falling", fontsize=10)
b.spines[["top", "right"]].set_visible(False); b.legend(fontsize=7, frameon=False, ncol=2)
fig.tight_layout()
fig.savefig(Path(__file__).with_name("fig1_corpus_scaling.png"), dpi=150)
