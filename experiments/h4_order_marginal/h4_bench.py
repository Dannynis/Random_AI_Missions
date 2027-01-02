"""H4: input compression against an order-marginal reference (line H, follow-up 3).

H3 found that reordering the ten paragraphs of a HotpotQA input, with nothing removed, moves the answer distribution
as much as deleting half of it. So a compressor's shift measured on one fixed order mixes lost content with the
model's sensitivity to presentation. H4 pools answers over several paragraph orders, for the original and for each
compressed input (the same orders, applied to the kept paragraphs), and compares the pooled distributions:
  floor_pool   TV between two independent pooled sample sets of the original ((N_ORD+1)*K against the same)
  tv_pool      TV between the pooled compressed set and one pooled original set
  tv_matched   TV between compressed and original under the same order, averaged over orders (K against K)
  spread       TV between the original in two different orders, averaged over order pairs (K against K)
Orders: the original order (reused from H3) plus N_ORD random permutations per item.

Subcommands (state under $RUN_DIR; resumable): prep | evalall <model> | collect
"""
import glob
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if os.environ.get("H4_TINY") == "1":
    os.environ["H3_TINY"] = "1"
sys.path.insert(0, os.path.join(HERE, "..", "h3_presentation_vs_content"))
import h3_bench as h3  # noqa: E402

h2, h1, CK, OUT, K = h3.h2, h3.h1, h3.CK, h3.OUT, h3.K
N_ORD = 2 if os.environ.get("H4_TINY") == "1" else int(os.environ.get("H4_NORD", "4"))
CONDS = [("rerank", "0.25"), ("rerank", "0.5"), ("rerank", "0.75"), ("extract", "0.5"), ("randsent", "0.5")]
COMP = dict(h3.COMP, randsent=h2.c_randsent)


def order_of(it, o):
    idx = list(range(len(it["paras"])))
    if o == 0:
        return idx
    rng = random.Random(f"{it['id']}|order{o}")
    while True:
        rng.shuffle(idx)
        if idx != list(range(len(it["paras"]))):
            return list(idx)


def permute(it, text, order):
    """Reorder the paragraph blocks of a rendered (possibly compressed) text by a paragraph permutation. Blocks are
    'Title: sentences' separated by blank lines, in original paragraph order; each is matched to its paragraph by
    title, in order."""
    blocks = [b for b in text.split("\n\n") if b.strip()]
    pos, j = [], 0
    for b in blocks:
        while j < len(it["paras"]) and not b.startswith(it["paras"][j]["title"] + ": "):
            j += 1
        if j >= len(it["paras"]):
            raise ValueError(f"{it['id']}: block not matched to a paragraph")
        pos.append(j)
        j += 1
    rank = {p: r for r, p in enumerate(order)}
    return "\n\n".join(b for _, b in sorted(zip(pos, blocks), key=lambda x: rank[x[0]]))


def base_texts(items, m, r):
    return {it["id"]: it["text"] for it in items} if m == "orig" else json.load(open(h2.comp_path(m, r)))


def cmd_prep():
    h2.cmd_data()
    items = json.load(open(os.path.join(CK, "items.json")))
    for m, r in CONDS:
        p = h2.comp_path(m, r)
        if not os.path.exists(p):
            out = COMP[m](items, float(r))
            json.dump(out, open(p + ".tmp", "w"))
            os.replace(p + ".tmp", p)
    h3._RR.clear()
    for m, r in [("orig", "1")] + CONDS:       # the identity order must reproduce every text exactly
        T = base_texts(items["hotpot"], m, r)
        bad = sum(permute(it, T[it["id"]], order_of(it, 0)) != T[it["id"]].strip() for it in items["hotpot"])
        print(f"{m} {r}: {bad} of {len(T)} texts not reproduced by the identity order", flush=True)


def texts_for(items, m, r, o):
    T = base_texts(items, m, r)
    if o == 0:
        return T
    return {it["id"]: permute(it, T[it["id"]], order_of(it, o)) for it in items}


def sfx(o):
    return "" if o == 0 else f"_o{o}"


def cmd_evalall(model_name):
    items = json.load(open(os.path.join(CK, "items.json")))["hotpot"]
    for o in range(N_ORD + 1):
        h2.run_cond(model_name, items, f"orig__1{sfx(o)}", texts_for(items, "orig", "1", o), 2 * K)
        for m, r in CONDS:
            h2.run_cond(model_name, items, f"{m}__{r}{sfx(o)}", texts_for(items, m, r, o), K)

# ---------------------------------------------------------------- collect


def load(model, cond, o):
    p = os.path.join(CK, f"eval__{model}__{cond}{sfx(o)}.jsonl")
    if not os.path.exists(p):
        return None
    return {r["id"]: r for r in map(json.loads, open(p))}


def mean(d):
    v = list(d.values()) if isinstance(d, dict) else list(d)
    return sum(v) / max(1, len(v))


def nrm(r):
    return [h2.norm(s) for s in r["samples"]]


def cmd_collect():
    res = {}
    lines = ["| model | condition | n | floor_pool | tv_pool [CI] | tv_pool - floor_pool [paired CI] | tv_matched | "
             "spread | same greedy (order 0) |", "|---|---|---|---|---|---|---|---|---|"]
    models = sorted({os.path.basename(p).split("__")[1]
                     for p in glob.glob(os.path.join(CK, "eval__*__orig__1_o1.jsonl"))})
    R = range(N_ORD + 1)
    for model in models:
        O = [load(model, "orig__1", o) for o in R]
        if any(x is None for x in O):
            continue
        ids = sorted(set.intersection(*[set(x) for x in O]))
        A = {i: [nrm(O[o][i])[:K] for o in R] for i in ids}
        B = {i: [nrm(O[o][i])[K:2 * K] for o in R] for i in ids}
        floor = {i: h2.tv(sum(A[i], []), sum(B[i], [])) for i in ids}
        floor1 = {i: mean(h2.tv(A[i][o], B[i][o]) for o in R) for i in ids}
        pairs = [(a, b) for a in R for b in R if a != b]
        spread = {i: mean(h2.tv(A[i][a], B[i][b]) for a, b in pairs) for i in ids}
        res[f"{model}|orig"] = {"n": len(ids), "floor_pool": mean(floor), "floor_pool_ci": h2.boot_ci(list(floor.values())),
                                "floor_single": mean(floor1), "spread": mean(spread),
                                "spread_ci": h2.boot_ci(list(spread.values()))}
        lines.append(f"| {model} | orig | {len(ids)} | {mean(floor):.3f} | - | - | {mean(floor1):.3f} | "
                     f"{mean(spread):.3f} | 100 |")
        pooled = {}
        for m, r in CONDS:
            C = [load(model, f"{m}__{r}", o) for o in R]
            if any(x is None for x in C):
                continue
            cid = [i for i in ids if all(i in c for c in C)]
            pool = {i: h2.tv(sum([nrm(C[o][i])[:K] for o in R], []), sum(A[i], [])) for i in cid}
            matched = {i: mean(h2.tv(nrm(C[o][i])[:K], A[i][o]) for o in R) for i in cid}
            same = mean([float(h2.norm(C[0][i]["greedy"]) == h2.norm(O[0][i]["greedy"])) for i in cid])
            excess = [pool[i] - floor[i] for i in cid]
            pooled[f"{m}|{r}"] = pool
            v = {"n": len(cid), "tv_pool": mean(pool), "tv_pool_ci": h2.boot_ci(list(pool.values())),
                 "excess": mean(excess), "excess_ci": h3.paired_ci(excess), "tv_matched": mean(matched),
                 "same_greedy_o0": same}
            res[f"{model}|{m}|{r}"] = v
            lines.append(f"| {model} | {m} {r} | {len(cid)} | {mean(floor):.3f} | {v['tv_pool']:.3f} "
                         f"[{v['tv_pool_ci'][0]:.3f}, {v['tv_pool_ci'][1]:.3f}] | {v['excess']:+.3f} "
                         f"[{v['excess_ci'][0]:+.3f}, {v['excess_ci'][1]:+.3f}] | {v['tv_matched']:.3f} | "
                         f"{mean(spread):.3f} | {100 * same:.1f} |")
        a, b = pooled.get("extract|0.5"), pooled.get("rerank|0.5")
        if a and b:
            ii = sorted(set(a) & set(b))
            d = [a[i] - b[i] for i in ii]
            ci = h3.paired_ci(d)
            res[f"{model}|extract-rerank|0.5"] = {"diff": mean(d), "ci": ci}
            lines.append(f"\n{model}: pooled TV, extract 0.5 minus rerank 0.5 = {mean(d):+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")
    json.dump(res, open(os.path.join(OUT, "metrics.json"), "w"), indent=1)
    open(os.path.join(OUT, "summary.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    c, *a = sys.argv[1:]
    {"prep": cmd_prep, "evalall": cmd_evalall, "collect": cmd_collect}[c](*a)
