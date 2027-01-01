"""H3: is the behaviour change left by the best H2 compressor caused by what is removed, or by how the input is
presented? And does a stronger question-aware selector close the gap to the resampling floor?

Same 400 HotpotQA distractor inputs, models, sampling and readout as H2 (answer TV between 8 sampled answers on the
compressed input and 8 on the original, against the resampling floor). H2's reference samples and its extract /
LLMLingua-2 conditions are reused when present in $RUN_DIR/ckpt (they are deterministic per condition), so items are
paired across all conditions.

New conditions (the question is always kept verbatim):
  shuffle     paragraph order permuted, nothing removed (0 % savings)          presentation only
  rerank      sentence extraction scored by a cross-encoder reranker, 25/50/75 % removed, original order
  rerankpara  whole-paragraph extraction scored by the same reranker, 25/50/75 % removed, original order
  longlingua  LongLLMLingua (question-conditioned coarse + fine compression with a 1.5B LM), 25/50/75 % removed,
              original paragraph order
Reused for paired comparisons: extract 0.5, lingua2 0.5 (H2).

Subcommands (state under $RUN_DIR; resumable):
  data | compressall | evalall <model> | collect
"""
import glob
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if os.environ.get("H3_TINY") == "1":
    os.environ["H2_TINY"] = "1"
sys.path.insert(0, os.path.join(HERE, "..", "h2_answer_divergence"))
import h2_bench as h2  # noqa: E402

h1, CK, OUT, K = h2.h1, h2.CK, h2.OUT, h2.K
RATES = ["0.25", "0.5", "0.75"]
NEW = [("shuffle", "0")] + [(m, r) for m in ("rerank", "rerankpara", "longlingua") for r in RATES]
REUSED = [("extract", "0.5"), ("lingua2", "0.5")]
CONDS = NEW + REUSED
RERANKER = "BAAI/bge-reranker-base"
LL_MODEL = "Qwen/Qwen2.5-1.5B"

# ---------------------------------------------------------------- compressors


def c_shuffle(items, rate):
    out = {}
    for it in items["hotpot"]:
        order = list(range(len(it["paras"])))
        random.Random(it["id"]).shuffle(order)
        out[it["id"]] = h2.render([it["paras"][i] for i in order])
    return out


_RR = {}


def rr_scores(pairs, bs=64):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    if not _RR:
        _RR["t"] = AutoTokenizer.from_pretrained(RERANKER)
        _RR["m"] = AutoModelForSequenceClassification.from_pretrained(RERANKER, torch_dtype=torch.float16).cuda().eval()
    T, M, s = _RR["t"], _RR["m"], []
    with torch.no_grad():
        for b in range(0, len(pairs), bs):
            enc = T([p[0] for p in pairs[b:b + bs]], [p[1] for p in pairs[b:b + bs]], padding=True, truncation=True,
                    max_length=512, return_tensors="pt").to("cuda")
            s += M(**enc).logits[:, 0].float().tolist()
    return s


def _rr_cache(items):
    """Reranker scores per sentence and per paragraph, computed once and stored."""
    p = os.path.join(CK, "rr_scores.json")
    if os.path.exists(p):
        return json.load(open(p))
    res = {}
    for it in items["hotpot"]:
        units = [(i, j) for i, q in enumerate(it["paras"]) for j in range(len(q["sents"]))]
        sent = rr_scores([(it["q"], f"{it['paras'][i]['title']}: {it['paras'][i]['sents'][j]}") for i, j in units])
        para = rr_scores([(it["q"], h2.render([q])) for q in it["paras"]])
        res[it["id"]] = {"sent": {f"{i},{j}": v for (i, j), v in zip(units, sent)}, "para": para}
    json.dump(res, open(p + ".tmp", "w"))
    os.replace(p + ".tmp", p)
    return res


def c_rerank(items, rate):
    S = _rr_cache(items)
    return {it["id"]: h2._select(it, 1 - rate, lambda u, s=S[it["id"]]["sent"]: (-s[f"{u[0]},{u[1]}"], u))
            for it in items["hotpot"]}


def c_rerankpara(items, rate):
    """Whole paragraphs by reranker score until the token budget (at least one kept), original order."""
    S = _rr_cache(items)
    out = {}
    for it in items["hotpot"]:
        budget = (1 - rate) * h1.ntok(it["text"])
        keep = []
        for i in sorted(range(len(it["paras"])), key=lambda i: -S[it["id"]]["para"][i]):
            trial = sorted(keep + [i])
            if h1.ntok(h2.render([it["paras"][k] for k in trial])) > budget and keep:
                continue
            keep = trial
        out[it["id"]] = h2.render([it["paras"][k] for k in keep])
    return out


_LL = {}


def c_longlingua(items, rate):
    from llmlingua import PromptCompressor
    if not _LL:
        _LL["pc"] = PromptCompressor(model_name=LL_MODEL, device_map="cuda")
        # llmlingua passes and slices the KV cache as nested lists; this transformers version wants a Cache object.
        from transformers import DynamicCache
        orig = _LL["pc"].model.forward

        def fwd(*a, past_key_values=None, **kw):
            if isinstance(past_key_values, (list, tuple)):
                past_key_values = DynamicCache.from_legacy_cache(tuple(tuple(x) for x in past_key_values)) \
                    if len(past_key_values) else None
            out = orig(*a, past_key_values=past_key_values, **kw)
            if isinstance(getattr(out, "past_key_values", None), DynamicCache):
                out.past_key_values = out.past_key_values.to_legacy_cache()
            return out
        _LL["pc"].model.forward = fwd
    pc, out, fallback = _LL["pc"], {}, 0
    for it in items["hotpot"]:
        ctx = [h2.render([q]) for q in it["paras"]]
        r = pc.compress_prompt(ctx, instruction="", question=it["q"], rate=1.0 - rate,
                               condition_in_question="after_condition", reorder_context="original",
                               dynamic_context_compression_ratio=0.3, condition_compare=True, context_budget="+100",
                               rank_method="longllmlingua")
        t = r["compressed_prompt"].strip()
        if t.endswith(it["q"].strip()):
            t = t[:-len(it["q"].strip())].rstrip()
        else:
            fallback += 1
        out[it["id"]] = t
    print(f"longlingua {rate}: question not found at the end in {fallback} items", flush=True)
    return out


COMP = {"shuffle": c_shuffle, "rerank": c_rerank, "rerankpara": c_rerankpara, "longlingua": c_longlingua,
        "extract": h2.c_extract, "lingua2": h1.c_lingua2}


def cmd_compressall():
    items = json.load(open(os.path.join(CK, "items.json")))
    for m, r in CONDS:
        p = h2.comp_path(m, r)
        if os.path.exists(p):
            continue
        t0 = time.time()
        out = COMP[m](items, float(r))
        json.dump(out, open(p + ".tmp", "w"))
        os.replace(p + ".tmp", p)
        sav = [1 - h1.ntok(out[it["id"]]) / h1.ntok(it["text"]) for it in items["hotpot"]]
        print(f"{m} {r}: mean savings {sum(sav) / len(sav):.3f} ({time.time() - t0:.0f}s)", flush=True)
    for k in ("rr", "pc"):
        (_RR if k == "rr" else _LL).clear()


def cmd_evalall(model_name):
    items = json.load(open(os.path.join(CK, "items.json")))["hotpot"]
    ref = h2.run_cond(model_name, items, "orig__1", {it["id"]: it["text"] for it in items}, 2 * K)
    for m, r in CONDS:
        h2.run_cond(model_name, items, f"{m}__{r}", json.load(open(h2.comp_path(m, r))), K, ref)

# ---------------------------------------------------------------- collect

PAIRS = [("rerank|0.5", "extract|0.5"), ("longlingua|0.5", "lingua2|0.5"), ("longlingua|0.5", "extract|0.5"),
         ("rerankpara|0.5", "rerank|0.5"), ("shuffle|0", "extract|0.5")]


def item_tv(model, cond, A):
    p = os.path.join(CK, f"eval__{model}__{cond.replace('|', '__')}.jsonl")
    if not os.path.exists(p):
        return None
    return {r["id"]: h2.tv([h2.norm(x) for x in r["samples"]], A[r["id"]])
            for r in map(json.loads, open(p)) if r["id"] in A}


def paired_ci(d, n=2000):
    rng = random.Random(0)
    s = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(n))
    return [s[int(0.025 * n)], s[int(0.975 * n)]]


def cmd_collect():
    h2.cmd_collect()
    M = json.load(open(os.path.join(OUT, "metrics.json")))
    paired, lines = {}, ["", "Paired item-level TV differences (a minus b), bootstrap 95 % CI:"]
    for p in sorted(glob.glob(os.path.join(CK, "eval__*__orig__1.jsonl"))):
        model = os.path.basename(p).split("__")[1]
        ref = {r["id"]: r for r in map(json.loads, open(p))}
        A = {i: [h2.norm(x) for x in r["samples"][:K]] for i, r in ref.items()}
        for a, b in PAIRS:
            ta, tb = item_tv(model, a, A), item_tv(model, b, A)
            if not ta or not tb:
                continue
            ids = sorted(set(ta) & set(tb))
            d = [ta[i] - tb[i] for i in ids]
            v = {"n": len(ids), "diff": sum(d) / len(d), "ci": paired_ci(d)}
            paired[f"{model}|{a}|{b}"] = v
            lines.append(f"{model}: {a} - {b} = {v['diff']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}] (n={v['n']})")
        rows = {k: v for k, v in M["rows"].items() if v["model"] == model}
        fl = rows.get(f"{model}|orig|1", {}).get("tv")
        sh, ex = rows.get(f"{model}|shuffle|0"), rows.get(f"{model}|extract|0.5")
        if fl is not None and sh and ex:
            frac = (sh["tv"] - fl) / max(1e-9, ex["tv"] - fl)
            paired[f"{model}|shuffle_share"] = frac
            lines.append(f"{model}: shuffle excess TV / extract-50 % excess TV = {frac:.2f}")
    M["paired"] = paired
    json.dump(M, open(os.path.join(OUT, "metrics.json"), "w"))
    open(os.path.join(OUT, "summary.md"), "a").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    c, *a = sys.argv[1:]
    {"data": h2.cmd_data, "compressall": cmd_compressall, "evalall": cmd_evalall, "collect": cmd_collect}[c](*a)
