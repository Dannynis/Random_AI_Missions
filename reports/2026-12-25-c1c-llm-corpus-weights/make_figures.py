"""Figure for C1c from the synced summary.json (the interim summary, or the final one once synced)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("../../results/c1c_llm_corpus_weights")
src = sys.argv[2] if len(sys.argv) > 2 else "interim"
d = json.loads((root / src / "summary.json").read_text())
R = d["rates"]
models = [m for m in ["Qwen2.5-0.5B", "Qwen2.5-1.5B", "Qwen2.5-7B", "Qwen2.5-14B"] if m in R]
size = {"Qwen2.5-0.5B": 0.5, "Qwen2.5-1.5B": 1.5, "Qwen2.5-7B": 7, "Qwen2.5-14B": 14}

fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
for arm, c, ls, lab in (("base_prompt", "#9a9a9a", "-", "base, one-line prompt (C1)"),
                        ("base_shot128", "#1f5fa8", "-", "base, 128 corpus sentences in context (C1b)"),
                        ("tuned_header", "#d9822b", "-", "tuned on the corpus, header only"),
                        ("tuned_shot128", "#8c3d0f", "--", "tuned + 128 in context")):
    ms = [m for m in models if arm in R[m]]
    v = [R[m][arm] for m in ms]
    a.errorbar([size[m] for m in ms], [x["mean"] for x in v],
               yerr=[[x["mean"] - x["lo"] for x in v], [x["hi"] - x["mean"] for x in v]],
               marker="o", color=c, ls=ls, label=lab, capsize=3)
a.set_xscale("log"); a.set_xticks([size[m] for m in models])
a.set_xticklabels([m.split("-")[-1] for m in models])
a.set_xlabel("coder size (Qwen2.5 base)"); a.set_ylabel("lossless bits per sentence (1012 test sentences)")
a.set_title("(a) the corpus in the weights vs in the context", fontsize=10)
a.spines[["top", "right"]].set_visible(False); a.legend(fontsize=7, frameon=False)

for m, c in zip(models, ("#9fc5e8", "#5b9bd5", "#1f5fa8", "#0b2f5e")):
    for s, st in d["train"].get(m, {}).items():
        dev = [x for x in st["dev"] if x["epoch"] >= 0]
        b.plot([x["epoch"] + 1 for x in dev], [x["bits"] for x in dev], marker="o", color=c, alpha=0.8,
               label=m.split("-")[-1] if s in ("0", 0) else None)
b.set_xticks([1, 2, 3]); b.set_xlabel("epochs on the 50k-sentence corpus")
b.set_ylabel("dev bits per sentence (header context, no overhead)")
b.set_title("(b) the dev rate is lowest after 1-2 epochs (3 seeds per size)", fontsize=10)
b.spines[["top", "right"]].set_visible(False); b.legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(Path(__file__).with_name("fig1_weights_vs_context.png"), dpi=150)
