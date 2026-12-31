"""H2: input compression on multi-paragraph inputs, scored by the divergence of the model's ANSWER distribution.

H1 found that token-level KL and same-answer rate rank compressors differently, and that a same-length paraphrase
already changes 10-15 % of greedy answers on short maths problems. H2 moves to multi-hop QA over ten paragraphs
(HotpotQA distractor, about 1.3k tokens per input), where compression actually saves something, and scores behaviour by
the distance between answer distributions sampled on the original and on the compressed input, against the
distance between two independent sample sets on the original input (the resampling floor).

Conditions (text = the ten paragraphs; the question is always kept verbatim):
  randdel  random word deletion at 25 / 50 / 75 %                         (floor)
  lingua2  LLMLingua-2 at 25 / 50 / 75 % removed                         (query-agnostic token deletion)
  extract  query-aware sentence extraction to a token budget of 75/50/25 % (lexical IDF overlap with the question)
  randsent random sentence extraction to the same budgets                  (control for sentence granularity)
  support  only the two gold supporting paragraphs                         (oracle reference point)

Subcommands (state under $RUN_DIR; resumable):
  data | compressall | evalall <model> | collect
"""
import glob
import json
import math
import os
import random
import re
import string
import sys
import time
import zlib
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
if os.environ.get("H2_TINY") == "1":
    os.environ["H1_TINY"] = "1"
sys.path.insert(0, os.path.join(HERE, "..", "h1_input_equivalence"))
import h1_bench as h1  # noqa: E402  (tokenizer, model cache, LLMLingua-2, random deletion, token KL)

CK, OUT = h1.CK, h1.OUT
TINY = os.environ.get("H2_TINY") == "1"
DATA = os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "lab_data", "h2")
N_ITEMS = 8 if TINY else 400
K = 4 if TINY else 8            # samples per condition; the original gets 2K (two independent halves)
TEMP = 0.7
MAXNEW = 32
RATES = ["0.25", "0.5", "0.75"]
CONDS = [(m, r) for m in ("randdel", "lingua2", "extract", "randsent") for r in RATES] + [("support", "1")]
SYS = ("Answer the question using the passages. Reply with only the answer: a short phrase, or yes or no.")

# ---------------------------------------------------------------- data


def cmd_data():
    p = os.path.join(CK, "items.json")
    if os.path.exists(p):
        return
    import pandas as pd
    df = pd.read_parquet(os.path.join(DATA, "hotpot_distractor_validation.parquet"))
    rows = list(df.itertuples())
    random.Random(1).shuffle(rows)
    items = []
    for r in rows[:N_ITEMS]:
        paras = [{"title": t, "sents": [s.strip() for s in ss]} for t, ss in
                 zip(r.context["title"], r.context["sentences"])]
        gold_titles = sorted(set(r.supporting_facts["title"]))
        items.append({"id": r.id, "q": r.question, "gold": r.answer, "type": r.type, "paras": paras,
                      "gold_titles": gold_titles, "text": render(paras), "suffix": f"\n\nQuestion: {r.question}"})
    json.dump({"hotpot": items}, open(p + ".tmp", "w"))
    os.replace(p + ".tmp", p)
    print(f"{len(items)} items; mean input tokens {sum(h1.ntok(i['text']) for i in items) / len(items):.0f}")


def render(paras, keep=None):
    """Paragraphs as 'Title: s1 s2 ...'; keep is a set of (paragraph, sentence) indices or None for all."""
    out = []
    for i, p in enumerate(paras):
        ss = [s for j, s in enumerate(p["sents"]) if keep is None or (i, j) in keep]
        if ss:
            out.append(f"{p['title']}: " + " ".join(ss))
    return "\n\n".join(out)

# ---------------------------------------------------------------- compressors


_W = re.compile(r"[a-z0-9]+")
STOP = set("the a an of in on at to for by with and or is was were are be been which who whom what when where how "
           "did does do that this these those from as it its his her their than same both".split())


def _words(s):
    return [w for w in _W.findall(s.lower()) if w not in STOP]


def _select(it, budget_frac, score):
    """Highest-scoring sentences (titles count as part of their sentences) until the token budget, original order."""
    units = [(i, j) for i, p in enumerate(it["paras"]) for j in range(len(p["sents"]))]
    budget = budget_frac * h1.ntok(it["text"])
    keep = set()
    for u in sorted(units, key=score):
        trial = keep | {u}
        if h1.ntok(render(it["paras"], trial)) > budget and keep:
            continue
        keep = trial
    return render(it["paras"], keep)


def c_extract(items, rate):
    out = {}
    for it in items["hotpot"]:
        units = [(i, j) for i, p in enumerate(it["paras"]) for j in range(len(p["sents"]))]
        docs = {u: set(_words(it["paras"][u[0]]["title"] + " " + it["paras"][u[0]]["sents"][u[1]])) for u in units}
        df = Counter(w for d in docs.values() for w in d)
        idf = {w: math.log(1 + len(units) / c) for w, c in df.items()}
        q = set(_words(it["q"]))
        s = {u: sum(idf.get(w, 0) for w in q & docs[u]) for u in units}
        out[it["id"]] = _select(it, 1 - rate, lambda u: (-s[u], u))
    return out


def c_randsent(items, rate):
    rng = random.Random(0)
    out = {}
    for it in items["hotpot"]:
        units = [(i, j) for i, p in enumerate(it["paras"]) for j in range(len(p["sents"]))]
        r = {u: rng.random() for u in units}
        out[it["id"]] = _select(it, 1 - rate, lambda u: r[u])
    return out


def c_support(items, rate):
    return {it["id"]: render([p for p in it["paras"] if p["title"] in it["gold_titles"]]) for it in items["hotpot"]}


COMP = {"randdel": h1.c_randdel, "lingua2": h1.c_lingua2, "extract": c_extract, "randsent": c_randsent,
        "support": c_support}


def comp_path(m, r):
    return os.path.join(CK, f"comp__{m}__{r}.json")


def cmd_compressall():
    items = json.load(open(os.path.join(CK, "items.json")))
    for m, r in CONDS:
        p = comp_path(m, r)
        if os.path.exists(p):
            continue
        t0 = time.time()
        out = COMP[m](items, float(r))
        json.dump(out, open(p + ".tmp", "w"))
        os.replace(p + ".tmp", p)
        sav = [1 - h1.ntok(out[it["id"]]) / h1.ntok(it["text"]) for it in items["hotpot"]]
        print(f"{m} {r}: mean savings {sum(sav) / len(sav):.3f} ({time.time() - t0:.0f}s)", flush=True)

# ---------------------------------------------------------------- answers


def norm(s):
    s = s.strip().splitlines()[0] if s.strip() else ""
    s = re.sub(r"^\s*(final\s+)?answer\s*[:：]\s*", "", s, flags=re.I).lower()
    s = "".join(c for c in s if c not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1(pred, gold):
    p, g = pred.split(), norm(gold).split()
    c = sum((Counter(p) & Counter(g)).values())
    if not p or not g or not c:
        return float(p == g)
    pr, rc = c / len(p), c / len(g)
    return 2 * pr * rc / (pr + rc)


def tv(a, b):
    ca, cb = Counter(a), Counter(b)
    return 0.5 * sum(abs(ca[k] / len(a) - cb[k] / len(b)) for k in set(ca) | set(cb))


def msgs(text, suffix):
    return [{"role": "system", "content": SYS}, {"role": "user", "content": text + suffix}]


def answer_batch(model_name, msgs_list, n_samples):
    """Greedy answer and n_samples sampled answers per prompt (raw strings)."""
    import torch
    m, T = h1.gen_model(model_name), h1.tok()
    enc = T([T.apply_chat_template(x, tokenize=False, add_generation_prompt=True) for x in msgs_list],
            return_tensors="pt", padding=True).to("cuda")
    P = enc["input_ids"].shape[1]
    with torch.no_grad():
        g = m.generate(**enc, max_new_tokens=MAXNEW, do_sample=False, temperature=None, top_p=None, top_k=None,
                       pad_token_id=T.pad_token_id)
        # samples are drawn in chunks of at most SAMPLE_CHUNK sequences per prompt (14B at 16 sequences of
        # 1.4k tokens ran out of memory on a 48 GB GPU)
        chunk = min(n_samples, int(os.environ.get("H2_SAMPLE_CHUNK", 8 if "14B" in model_name else n_samples)))
        samp = [[] for _ in msgs_list]
        for k0 in range(0, n_samples, chunk):
            c = min(chunk, n_samples - k0)
            s = m.generate(**enc, max_new_tokens=MAXNEW, do_sample=True, temperature=TEMP, top_p=1.0, top_k=0,
                           num_return_sequences=c, pad_token_id=T.pad_token_id)
            for i in range(len(msgs_list)):
                samp[i] += [T.decode(s[i * c + k, P:], skip_special_tokens=True).strip() for k in range(c)]
            del s
            torch.cuda.empty_cache()
    greedy = [T.decode(g[i, P:], skip_special_tokens=True).strip() for i in range(len(msgs_list))]
    return greedy, samp


def bs_for(model_name, n_samples):
    """Prompts per batch. Each prompt expands to n_samples sequences of about 1.4k tokens, so the limit is on
    sequences per batch (a batch of 16 prompts x 16 samples ran out of memory on a 48 GB GPU at 1.5B)."""
    if os.environ.get("H2_BS"):                      # small GPUs need 2
        return int(os.environ["H2_BS"])
    seqs = 8 if "14B" in model_name else 32 if "7B" in model_name else 64
    return max(1, seqs // n_samples)


def run_cond(model_name, items, cond, texts, n_samples, ref=None):
    tag = f"{model_name.split('/')[-1]}__{cond}"
    p = os.path.join(CK, f"eval__{tag}.jsonl")
    done = {json.loads(ln)["id"] for ln in open(p)} if os.path.exists(p) else set()
    todo = [it for it in items if it["id"] not in done]
    import torch
    torch.manual_seed(zlib.crc32(cond.encode()))
    t0 = time.time()
    bs = bs_for(model_name, n_samples)
    with open(p, "a") as fh:
        for b in range(0, len(todo), bs):
            chunk = todo[b:b + bs]
            greedy, samp = answer_batch(model_name, [msgs(texts[it["id"]], it["suffix"]) for it in chunk], n_samples)
            for it, gr, ss in zip(chunk, greedy, samp):
                rec = {"id": it["id"], "greedy": gr, "samples": ss, "tok0": h1.ntok(it["text"]),
                       "tok1": h1.ntok(texts[it["id"]])}
                if ref is not None:
                    kl, kl0, _ = h1.divergence(model_name, msgs(it["text"], it["suffix"]),
                                               msgs(texts[it["id"]], it["suffix"]), ref[it["id"]]["greedy"] or ".")
                    rec.update(kl=round(kl, 5), kl0=round(kl0, 5))
                fh.write(json.dumps(rec) + "\n")
            fh.flush()
    if todo:
        print(f"{tag}: {len(todo)} items in {time.time() - t0:.0f}s", flush=True)
    return {json.loads(ln)["id"]: json.loads(ln) for ln in open(p)}


def cmd_evalall(model_name):
    items = json.load(open(os.path.join(CK, "items.json")))["hotpot"]
    ref = run_cond(model_name, items, "orig__1", {it["id"]: it["text"] for it in items}, 2 * K)
    for m, r in CONDS:
        run_cond(model_name, items, f"{m}__{r}", json.load(open(comp_path(m, r))), K, ref)

# ---------------------------------------------------------------- collect


def boot_ci(x, n=2000):
    rng = random.Random(0)
    s = sorted(sum(x[rng.randrange(len(x))] for _ in x) / len(x) for _ in range(n))
    return [s[int(0.025 * n)], s[int(0.975 * n)]]


def kendall(a, b):
    n, c = len(a), 0
    for i in range(n):
        for j in range(i + 1, n):
            c += (1 if (a[i] - a[j]) * (b[i] - b[j]) > 0 else -1 if (a[i] - a[j]) * (b[i] - b[j]) < 0 else 0)
    return c / (n * (n - 1) / 2)


def cmd_collect():
    items = {it["id"]: it for it in json.load(open(os.path.join(CK, "items.json")))["hotpot"]}
    rows = {}
    for p in sorted(glob.glob(os.path.join(CK, "eval__*__orig__1.jsonl"))):
        model = os.path.basename(p).split("__")[1]
        ref = {json.loads(ln)["id"]: json.loads(ln) for ln in open(p)}
        # resampling floor: first half of the original's samples against the second half
        A = {i: [norm(x) for x in r["samples"][:K]] for i, r in ref.items()}
        B = {i: [norm(x) for x in r["samples"][K:]] for i, r in ref.items()}
        floor = [tv(A[i], B[i]) for i in ref]
        rows[f"{model}|orig|1"] = {"model": model, "method": "orig", "rate": 1.0, "n": len(ref), "savings": 0.0,
                                   "tv": sum(floor) / len(floor), "tv_ci": boot_ci(floor), "same": 1.0,
                                   "f1": sum(f1(norm(r["greedy"]), items[i]["gold"]) for i, r in ref.items()) / len(ref)}
        for q in sorted(glob.glob(os.path.join(CK, f"eval__{model}__*.jsonl"))):
            _, _, meth, rate = os.path.basename(q)[:-6].split("__")
            if meth == "orig":
                continue
            R = [json.loads(ln) for ln in open(q)]
            R = [r for r in R if r["id"] in ref]
            t = [tv([norm(x) for x in r["samples"]], A[r["id"]]) for r in R]
            same = [int(norm(r["greedy"]) == norm(ref[r["id"]]["greedy"])) for r in R]
            kl = [r["kl"] for r in R]
            rows[f"{model}|{meth}|{rate}"] = {
                "model": model, "method": meth, "rate": float(rate), "n": len(R),
                "savings": sum(1 - r["tok1"] / r["tok0"] for r in R) / len(R),
                "tv": sum(t) / len(t), "tv_ci": boot_ci(t), "same": sum(same) / len(same), "same_ci": boot_ci(same),
                "kl": sum(kl) / len(kl), "kl_ci": boot_ci(kl),
                "f1": sum(f1(norm(r["greedy"]), items[r["id"]]["gold"]) for r in R) / len(R),
                "item_tv": t, "item_kl": kl}
    # condition-level agreement between token KL and answer TV, per model
    agree = {}
    for model in sorted({v["model"] for v in rows.values()}):
        c = [v for v in rows.values() if v["model"] == model and v["method"] != "orig"]
        if len(c) > 2:
            agree[model] = {"kendall_kl_vs_tv": kendall([v["kl"] for v in c], [v["tv"] for v in c]),
                            "kendall_kl_vs_diff": kendall([v["kl"] for v in c], [1 - v["same"] for v in c])}
    json.dump({"rows": rows, "agreement": agree}, open(os.path.join(OUT, "metrics.json"), "w"))
    lines = ["| model | method | rate | n | savings | answer TV [CI] (floor in orig row) | same greedy | token KL | F1 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for k in sorted(rows):
        v = rows[k]
        lines.append(f"| {v['model']} | {v['method']} | {v['rate']} | {v['n']} | {100 * v['savings']:.1f} % | "
                     f"{v['tv']:.3f} [{v['tv_ci'][0]:.3f}, {v['tv_ci'][1]:.3f}] | {100 * v['same']:.1f} | "
                     f"{v.get('kl', 0):.4f} | {100 * v['f1']:.1f} |")
    lines.append("")
    lines += [f"{m}: Kendall tau (token KL vs answer TV) {a['kendall_kl_vs_tv']:.2f}, "
              f"(token KL vs greedy change) {a['kendall_kl_vs_diff']:.2f}" for m, a in agree.items()]
    open(os.path.join(OUT, "summary.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    c, *a = sys.argv[1:]
    {"data": cmd_data, "compressall": cmd_compressall, "evalall": cmd_evalall, "collect": cmd_collect}[c](*a)
