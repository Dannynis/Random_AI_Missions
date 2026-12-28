"""H1 figure: token savings against same-answer rate and mean KL, per method, task and target size."""
import json, glob, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
root = sys.argv[1] if len(sys.argv) > 1 else "results/h1_input_equivalence"
M = json.load(open(os.path.join(root, "1572754", "metrics.json")))
meths = ["randdel", "lingua2", "rewrite", "tokswap", "null"]
col = dict(randdel="#d62728", lingua2="#1f77b4", rewrite="#2ca02c", tokswap="#9467bd", null="#7f7f7f")
sizes = ["1.5B", "7B", "14B"]
fig, ax = plt.subplots(2, 3, figsize=(14, 8))
for j, s in enumerate(sizes):
    for i, (key, lab) in enumerate([("same", "same answer as on original (%)"), ("kl_mean", "mean KL (nats/token)")]):
        a = ax[i, j]
        for task, ls in [("gsm8k", "-"), ("prontoqa", ":")]:
            for m in meths:
                pts = sorted([v for v in M.values() if v["model"] == f"Qwen2.5-{s}-Instruct" and v["task"] == task and v["method"] == m],
                             key=lambda v: v["savings"])
                if not pts: continue
                x = [100 * p["savings"] for p in pts]; y = [(100 if key == "same" else 1) * p[key] for p in pts]
                a.plot(x, y, ls=ls, marker="o", color=col[m], label=f"{m} ({task})" if j == 0 and i == 0 else None)
        a.set_xlabel("token savings (%)"); a.set_ylabel(lab); a.set_title(f"target Qwen2.5-{s}-Instruct"); a.grid(alpha=.3)
fig.legend(loc="lower center", ncol=5, frameon=False, fontsize=8)
fig.tight_layout(rect=(0, .08, 1, 1))
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig1_savings_fidelity.png")
fig.savefig(out, dpi=130); print(out)
