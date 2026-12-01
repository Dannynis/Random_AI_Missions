"""Figures for C1 from the synced summary.json."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("../../results/c1_llm_sentence_codec")
d = json.loads((root / "1320546" / "summary.json").read_text())
G = "core92"

# fig1: rate vs judge NLI
fig, ax = plt.subplots(figsize=(7, 4.5))
for k, v in d["gist_ref"].items():
    ax.scatter(v["bits"], v["nli"], marker="s", color="#b0413e", zorder=3)
    ax.annotate(k.replace("gist_", "gist "), (v["bits"], v["nli"]), fontsize=7, xytext=(4, -10), textcoords="offset points")
for m, c in (("gpt2", "#bbbbbb"), ("Qwen2.5-0.5B", "#9fc5e8"), ("Qwen2.5-7B", "#1f5fa8")):
    b = min(d["lossless"][m][f"prompt|{G}"][0], d["lossless"][m][f"bos|{G}"][0])
    ax.scatter(b, 1.0, marker="o", color=c, s=50, zorder=3, label=f"lossless, {m}")
for coder, c in (("Qwen2.5-7B", "#2f9e6f"), ("Qwen2.5-1.5B", "#9fd3b8")):
    L = d["lossy"][f"{coder}|Qwen2.5-3B-Instruct"]
    keys = ["cheapest"] + [f"tau{t}" for t in ("0.5", "0.7", "0.8", "0.9", "0.95")]
    xs = [L[f"{k}|{G}"]["bits"][0] for k in keys]
    ys = [L[f"{k}|{G}"]["nli"][0] for k in keys]
    ax.plot(xs, ys, "-^", color=c, label=f"paraphrase-then-code, {coder} coder")
ax.axvline(34.5, ls=":", color="#7a7a7a"); ax.text(34.8, 0.55, "L2 rate bar\n(34.5 bits)", fontsize=7, color="#555")
ax.set_xlabel("bits per sentence (core 92)"); ax.set_ylabel("judge NLI (bidirectional entailment)")
ax.set_xlim(30, 80); ax.set_ylim(0.5, 1.03)
ax.spines[["top", "right"]].set_visible(False); ax.legend(fontsize=7, loc="upper right", frameon=False)
fig.tight_layout(); fig.savefig("fig1_rate_vs_nli.png", dpi=150)

# fig2: lossless ladder
models = ["gpt2", "gpt2-medium", "Qwen2.5-0.5B", "Qwen2.5-1.5B", "Qwen2.5-3B", "Qwen2.5-7B"]
fig, ax = plt.subplots(figsize=(7, 3.8))
for ctx, c in (("bos", "#9a9a9a"), ("prompt", "#1f5fa8")):
    m = [d["lossless"][k][f"{ctx}|{G}"] for k in models]
    x = [d["lossless"][k]["params"] / 1e9 for k in models]
    ax.errorbar(x, [a[0] for a in m], yerr=[[a[0] - a[1] for a in m], [a[2] - a[0] for a in m]],
                fmt="o-", color=c, capsize=2, label=f"context: {ctx}")
ax.axhline(d["gist_ref"]["gist_cola_9"]["bits"], ls="--", color="#b0413e", label="gist codec best point (NLI 0.673)")
ax.set_xscale("log"); ax.set_xlabel("parameters (billions)"); ax.set_ylabel("lossless bits per sentence")
ax.spines[["top", "right"]].set_visible(False); ax.legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig("fig2_lossless_ladder.png", dpi=150)
