"""Figure for C1b from the synced summary.json."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("../../results/c1b_llm_context_codec")
d = json.loads((root / "1534392" / "summary.json").read_text())
R, D = d["rates"], d["diffs"]
models = ["Qwen2.5-0.5B", "Qwen2.5-1.5B", "Qwen2.5-7B", "Qwen2.5-14B"]
size = [0.5, 1.5, 7, 14]

fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
for arm, c, lab in (("prompt", "#9a9a9a", "one-line prompt (C1)"), ("shot8", "#9fc5e8", "8 corpus sentences in context"),
                    ("shot32", "#5b9bd5", "32 in context"), ("shot128", "#1f5fa8", "128 in context")):
    m = [R[k][arm] for k in models]
    a.errorbar(size, [v["mean"] for v in m], yerr=[[v["mean"] - v["lo"] for v in m], [v["hi"] - v["mean"] for v in m]],
               marker="o", color=c, label=lab, capsize=3)
a.set_xscale("log"); a.set_xticks(size); a.set_xticklabels(["0.5B", "1.5B", "7B", "14B"])
a.set_xlabel("coder size (Qwen2.5 base)"); a.set_ylabel("lossless bits per sentence (1012 test sentences)")
a.set_title("(a) free corpus context vs model size", fontsize=10)
a.spines[["top", "right"]].set_visible(False); a.legend(fontsize=7, frameon=False)

M = "Qwen2.5-7B"
arms = [("nn8", "index, 256-codebook (8 bits)"), ("nn12", "index, 4096 (12 bits)"), ("nn0", "index, 50k (15.6 bits)"),
        ("nn8_free", "neighbour, 256, index not charged"), ("nn0_free", "neighbour, 50k, index not charged"),
        ("nn0_opt", "best of base / 50k index (+1 flag bit)"),
        ("pref2", "decoder-side retrieval, 2 tokens"), ("pref3", "decoder-side retrieval, 3 tokens")]
y = list(range(len(arms)))[::-1]
for yi, (k, lab) in zip(y, arms):
    v = D[M][f"{k}-base"]
    col = "#b0413e" if v["mean"] > 0 else "#2f9e6f"
    if "free" in k:
        col = "#cccccc"
    b.barh(yi, v["mean"], color=col, xerr=[[v["mean"] - v["lo"]], [v["hi"] - v["mean"]]], capsize=3)
b.set_yticks(y); b.set_yticklabels([l for _, l in arms], fontsize=8)
b.axvline(0, color="k", lw=0.8); b.axvline(-1, color="#7a7a7a", ls=":", lw=0.8)
b.text(-1.1, y[0] + 0.3, "X3 bar", fontsize=7, color="#555", ha="right")
b.set_xlabel("bits vs 32-sentence context (Qwen2.5-7B; < 0 is cheaper)")
b.set_title("(b) what the corpus adds on top of in-context sentences", fontsize=10)
b.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig("fig1_context_vs_index.png", dpi=150)
