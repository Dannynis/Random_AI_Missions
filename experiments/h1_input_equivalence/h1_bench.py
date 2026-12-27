"""H1: input compression at equal effect, measured as behaviour equivalence rather than accuracy.

Subcommands (state under $RUN_DIR/ckpt; finished shards are skipped, so the job resumes after preemption):
  data                              build items (GSM8K questions, ProntoQA contexts) from $HF_HOME/lab_data/g1
  compress <method> <rate>          write compressed inputs; rate = target fraction of tokens removed
  eval <model> <method> <rate>      answers and divergence of the target model on compressed vs original input
  collect                           out/metrics.json, out/summary.md

Methods: randdel (random word deletion, the floor), lingua2 (LLMLingua-2), rewrite (an instruction model rewrites under
a token budget), tokswap (meaning-preserving lexical and format substitutions chosen to cut tokens of the target
tokenizer), null (a paraphrase with no length target: the noise floor of an edit that should not change behaviour).
All target models are Qwen2.5-Instruct, which share one tokenizer, so token savings are measured once.
"""
import glob
import json
import math
import os
import random
import re
import sys
import time

RUN = os.environ["RUN_DIR"]
CK = os.path.join(RUN, "ckpt")
OUT = os.path.join(RUN, "out")
DATA = os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "lab_data", "g1")
TINY = os.environ.get("H1_TINY") == "1"
REWRITER = os.environ.get("H1_REWRITER", "Qwen/Qwen2.5-7B-Instruct")
TOKNAME = "Qwen/Qwen2.5-7B-Instruct"
N_ITEMS = {"gsm8k": 400, "prontoqa": 300}
KL_TOKENS = 256
os.makedirs(CK, exist_ok=True)
os.makedirs(OUT, exist_ok=True)

_TOK = None


def tok():
    global _TOK
    if _TOK is None:
        from transformers import AutoTokenizer
        _TOK = AutoTokenizer.from_pretrained(TOKNAME)
        _TOK.padding_side = "left"
    return _TOK


def ntok(s):
    return len(tok()(s, add_special_tokens=False)["input_ids"])

# ---------------------------------------------------------------- data


def _find(pattern):
    hits = sorted(glob.glob(os.path.join(DATA, "**", pattern), recursive=True))
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[0]


def cmd_data():
    p = os.path.join(CK, "items.json")
    if os.path.exists(p):
        return
    import pandas as pd
    rng = random.Random(1)
    gs = [{"id": f"gsm{i}", "text": r["question"].strip(), "suffix": "",
           "gold": r["answer"].split("####")[-1].strip().replace(",", "")}
          for i, r in pd.read_parquet(_find("test-00000-of-00001.parquet")).iterrows()]
    rng.shuffle(gs)
    pq = []
    for i, r in enumerate(json.load(open(_find("ProntoQA_dev*.json")))):
        ans = r.get("answer")
        opts = r.get("options") or []
        if isinstance(ans, str) and len(ans.strip()) == 1 and opts:
            ans = {o.split(")")[0].strip(): o.split(")", 1)[1].strip() for o in opts}.get(ans.strip(), ans)
        q = re.sub(r"\s*Is the following statement true or false\?\s*", " ", r.get("question", "")).strip()
        pq.append({"id": r.get("id", f"pq{i}"), "text": (r.get("context") or "").strip(),
                   "suffix": f"\nIs the following statement true or false? {q}",
                   "gold": "true" if str(ans).strip().lower() in ("true", "a", "yes") else "false"})
    rng.shuffle(pq)
    n = 6 if TINY else None
    items = {"gsm8k": gs[:n or N_ITEMS["gsm8k"]], "prontoqa": pq[:n or N_ITEMS["prontoqa"]]}
    for t, v in items.items():
        print(t, len(v), v[0], flush=True)
    json.dump(items, open(p + ".tmp", "w"))
    os.replace(p + ".tmp", p)

# ---------------------------------------------------------------- compressors


def comp_path(method, rate):
    return os.path.join(CK, f"comp__{method}__{rate}.json")


def c_randdel(items, rate):
    rng = random.Random(0)
    out = {}
    for t, v in items.items():
        for it in v:
            w = it["text"].split(" ")
            k = max(0, round(len(w) * rate))
            drop = set(rng.sample(range(len(w)), k)) if k else set()
            out[it["id"]] = " ".join(x for i, x in enumerate(w) if i not in drop)
    return out


def c_lingua2(items, rate):
    from llmlingua import PromptCompressor
    pc = PromptCompressor(model_name="microsoft/llmlingua-2-xlm-roberta-large-meetingbank", use_llmlingua2=True,
                          device_map="cuda")
    out = {}
    for t, v in items.items():
        for it in v:
            r = pc.compress_prompt(it["text"], rate=1.0 - rate, force_tokens=["\n", "?", ".", "$", "%"])
            out[it["id"]] = r["compressed_prompt"]
    return out


_GEN = {}


def gen_model(name):
    if name not in _GEN:
        import torch
        from transformers import AutoModelForCausalLM
        _GEN.clear()
        m = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype(), device_map="cuda")
        m.eval()
        _GEN[name] = m
    return _GEN[name]


def dtype():
    import torch
    return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


def chat_generate(model_name, msgs_list, max_new=400, bs=32):
    import torch
    m = gen_model(model_name)
    T = tok()
    prompts = [T.apply_chat_template(x, tokenize=False, add_generation_prompt=True) for x in msgs_list]
    res = [None] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]
        enc = T([prompts[i] for i in idx], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            g = m.generate(**enc, max_new_tokens=max_new, do_sample=False, temperature=None, top_p=None,
                           top_k=None, repetition_penalty=1.0, pad_token_id=T.pad_token_id)
        for j, i in enumerate(idx):
            res[i] = T.decode(g[j, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    return res


REWRITE_SYS = ("You compress text for a language model. Rewrite the user's text so that it is as short as possible, "
               "at most {k} tokens, while keeping every fact, number, name, condition and the question itself. You may "
               "drop filler words, use abbreviations, digits and symbols, and reorder. Do not solve the problem, answer the "
               "question or add anything. Output only the rewritten text.")
NULL_SYS = ("Paraphrase the user's text in different words. Keep every fact, number, name, condition and the question "
            "itself, and keep about the same length. Output only the paraphrased text.")


def _rewrite(items, rate, system, budgeted):
    flat = [it for v in items.values() for it in v]
    best = {it["id"]: None for it in flat}
    target = {it["id"]: max(4, math.floor(ntok(it["text"]) * (1 - rate))) for it in flat}
    pending = flat
    for attempt in range(3):
        if not pending:
            break
        k = {it["id"]: max(4, int(target[it["id"]] * (0.85 ** attempt))) for it in pending}
        msgs = [[{"role": "system", "content": system.format(k=k[it["id"]])},
                 {"role": "user", "content": it["text"]}] for it in pending]
        outs = chat_generate(REWRITER, msgs, max_new=2 * max(k.values()) + 64)
        nxt = []
        for it, o in zip(pending, outs):
            cur = best[it["id"]]
            # a rewrite that drops the question (the rewriter answered or truncated it) is not a valid compression
            valid = "?" in o or "?" not in it["text"]
            if valid and (cur is None or ntok(o) < ntok(cur)):
                best[it["id"]] = o
            if budgeted and (best[it["id"]] is None or ntok(best[it["id"]]) > target[it["id"]]):
                nxt.append(it)
            elif not budgeted and best[it["id"]] is None:
                nxt.append(it)
        pending = nxt
    # no valid rewrite in any attempt: fall back to the original text (zero savings), and count it
    fallback = [k for k, v in best.items() if v is None]
    for it in flat:
        if best[it["id"]] is None:
            best[it["id"]] = it["text"]
    print(f"rewrite fallbacks to the original text: {len(fallback)} of {len(flat)}", flush=True)
    return best


def c_rewrite(items, rate):
    return _rewrite(items, rate, REWRITE_SYS, True)


def c_null(items, rate):
    return _rewrite(items, 0.0, NULL_SYS, False)


# Meaning-preserving substitutions, each kept only where it cuts tokens of the target tokenizer in context.
NUMWORDS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
    "eighteen nineteen twenty".split())}
NUMWORDS.update({"thirty": "30", "forty": "40", "fifty": "50", "sixty": "60", "seventy": "70", "eighty": "80",
                 "ninety": "90", "hundred": "100", "half": "1/2", "twice": "2x", "double": "2x", "triple": "3x"})
PHRASES = [("in order to", "to"), ("a lot of", "many"), ("each and every", "every"), ("as well as", "and"),
           ("at the same time", "simultaneously"), ("is equal to", "="), ("percent", "%"), ("per cent", "%"),
           ("dollars", "$"), ("approximately", "about"), ("purchases", "buys"), ("purchased", "bought"),
           ("purchase", "buy"), ("additional", "more"), ("remaining", "left"), ("therefore", "so"),
           ("however", "but"), ("minutes", "min"), ("hours", "h"), ("kilometers", "km"), ("meters", "m"),
           ("does not", "doesn't"), ("do not", "don't"), ("is not", "isn't"), ("are not", "aren't"),
           ("cannot", "can't"), ("will not", "won't"), ("each", "every")]


def _try(text, pat, rep):
    new = re.sub(pat, rep, text)
    return new if ntok(new) < ntok(text) else text


def tokswap_one(text):
    s = re.sub(r"[ \t]+", " ", text).strip()
    for a, b in PHRASES:
        s = _try(s, r"(?i)\b" + re.escape(a) + r"\b", b)
    for w, d in NUMWORDS.items():
        s = _try(s, r"(?i)\b" + w + r"\b", d)
    s = _try(s, r"\$\s*(\d)", r"$\1")
    # optional WordNet pass: replace a word with a same-synset single-word lemma that has fewer tokens in context
    try:
        from nltk.corpus import wordnet as wn
        words = re.findall(r"[A-Za-z]{6,}", s)
        for w in dict.fromkeys(words):
            syns = wn.synsets(w.lower())
            if not syns:
                continue
            cands = [l.name() for l in syns[0].lemmas() if "_" not in l.name() and l.name().lower() != w.lower()]
            for c in sorted(cands, key=lambda c: ntok(" " + c)):
                if ntok(" " + c) < ntok(" " + w):
                    c2 = c.capitalize() if w[0].isupper() else c
                    s = _try(s, r"\b" + re.escape(w) + r"\b", c2)
                    break
    except LookupError:
        pass
    return s


def c_tokswap(items, rate):
    return {it["id"]: tokswap_one(it["text"]) for v in items.values() for it in v}


COMPRESSORS = {"randdel": c_randdel, "lingua2": c_lingua2, "rewrite": c_rewrite, "tokswap": c_tokswap, "null": c_null}


def cmd_compress(method, rate):
    p = comp_path(method, rate)
    if os.path.exists(p):
        print("skip", p)
        return
    items = json.load(open(os.path.join(CK, "items.json")))
    t0 = time.time()
    out = COMPRESSORS[method](items, float(rate))
    json.dump(out, open(p + ".tmp", "w"))
    os.replace(p + ".tmp", p)
    sav = [1 - ntok(out[it["id"]]) / max(1, ntok(it["text"])) for v in items.values() for it in v]
    print(f"{method} {rate}: mean savings {sum(sav)/len(sav):.3f} in {time.time()-t0:.0f}s", flush=True)

# ---------------------------------------------------------------- evaluation

SYS = {"gsm8k": "Solve the problem. Think step by step, then end with a last line \"Answer: <number>\".",
       "prontoqa": "Answer the question using the given facts and rules. Think step by step, then end with a last "
                   "line \"Answer: True\" or \"Answer: False\"."}


def parse(task, text):
    m = list(re.finditer(r"answer\s*[:：]\s*(.+)", text, flags=re.I))
    s = m[-1].group(1) if m else text
    if task == "gsm8k":
        nums = re.findall(r"-?\d[\d,]*\.?\d*", s)
        if not nums:
            return ""
        try:
            return str(float(nums[0].replace(",", "").rstrip("."))).rstrip("0").rstrip(".")
        except ValueError:
            return nums[0]
    low = s.lower()
    return "true" if "true" in low and "false" not in low else "false" if "false" in low else ""


def gold_norm(task, g):
    if task != "gsm8k":
        return g
    try:
        return str(float(g)).rstrip("0").rstrip(".")
    except ValueError:
        return g


def msgs(task, text, suffix):
    return [{"role": "system", "content": SYS[task]}, {"role": "user", "content": text + suffix}]


def eval_path(model, method, rate):
    return os.path.join(CK, f"eval__{model.split('/')[-1]}__{method}__{rate}.jsonl")


def ref_responses(model_name, items):
    """Greedy responses on the original inputs: the behaviour that compression must preserve."""
    p = os.path.join(CK, f"ref__{model_name.split('/')[-1]}.json")
    if os.path.exists(p):
        return json.load(open(p))
    flat = [(t, it) for t, v in items.items() for it in v]
    outs = chat_generate(model_name, [msgs(t, it["text"], it["suffix"]) for t, it in flat], max_new=512,
                         bs=16 if "14B" in model_name else 32)
    ref = {it["id"]: o for (t, it), o in zip(flat, outs)}
    json.dump(ref, open(p, "w"))
    return ref


def divergence(model_name, ctx_a, ctx_b, resp):
    """Mean and first-token KL(p_a || p_b) over the reference response, teacher-forced under both contexts."""
    import torch
    m = gen_model(model_name)
    T = tok()
    r_ids = T(resp, add_special_tokens=False, return_tensors="pt")["input_ids"][0][:KL_TOKENS]
    lps = []
    for ctx in (ctx_a, ctx_b):
        p_ids = T(T.apply_chat_template(ctx, tokenize=False, add_generation_prompt=True), add_special_tokens=False,
                  return_tensors="pt")["input_ids"][0]
        ids = torch.cat([p_ids, r_ids]).unsqueeze(0).to("cuda")
        with torch.no_grad():
            h = m.model(input_ids=ids).last_hidden_state[0, len(p_ids) - 1:len(p_ids) - 1 + len(r_ids)]
            lps.append(torch.log_softmax(m.lm_head(h).float(), -1))
    a, b = lps
    kl = (a.exp() * (a - b)).sum(-1)
    return float(kl.mean()), float(kl[0]), float(kl.max())


def cmd_eval(model_name, method, rate):
    p = eval_path(model_name, method, rate)
    items = json.load(open(os.path.join(CK, "items.json")))
    comp = json.load(open(comp_path(method, rate)))
    done = {json.loads(l)["id"] for l in open(p)} if os.path.exists(p) else set()
    flat = [(t, it) for t, v in items.items() for it in v if it["id"] not in done]
    if not flat:
        print("skip", p)
        return
    ref = ref_responses(model_name, items)
    t0 = time.time()
    outs = chat_generate(model_name, [msgs(t, comp[it["id"]], it["suffix"]) for t, it in flat], max_new=512,
                         bs=16 if "14B" in model_name else 32)
    with open(p, "a") as fh:
        for (t, it), o in zip(flat, outs):
            a0, a1 = parse(t, ref[it["id"]]), parse(t, o)
            kl, kl0, klmax = divergence(model_name, msgs(t, it["text"], it["suffix"]),
                                        msgs(t, comp[it["id"]], it["suffix"]), ref[it["id"]])
            n0, n1 = ntok(it["text"] + it["suffix"]), ntok(comp[it["id"]] + it["suffix"])
            fh.write(json.dumps({"id": it["id"], "task": t, "same": int(a0 == a1 and a0 != ""),
                                 "acc_ref": int(a0 == gold_norm(t, it["gold"])),
                                 "acc": int(a1 == gold_norm(t, it["gold"])), "kl": round(kl, 5),
                                 "kl0": round(kl0, 5), "klmax": round(klmax, 4), "tok0": n0, "tok1": n1,
                                 "comp": comp[it["id"]] if TINY else None}) + "\n")
    print(f"{model_name} {method} {rate}: {len(flat)} items in {time.time()-t0:.0f}s", flush=True)

# ---------------------------------------------------------------- collect


def boot_ci(x, n=2000):
    rng = random.Random(0)
    m = len(x)
    s = sorted(sum(x[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return [s[int(0.025 * n)], s[int(0.975 * n)]]


def cmd_collect():
    rows = {}
    for p in sorted(glob.glob(os.path.join(CK, "eval__*.jsonl"))):
        _, model, method, rate = os.path.basename(p)[:-6].split("__")
        recs = [json.loads(l) for l in open(p)]
        for task in sorted({r["task"] for r in recs}):
            R = [r for r in recs if r["task"] == task]
            sav = [1 - r["tok1"] / r["tok0"] for r in R]
            kl = [r["kl"] for r in R]
            rows[f"{model}|{task}|{method}|{rate}"] = {
                "model": model, "task": task, "method": method, "rate": float(rate), "n": len(R),
                "savings": sum(sav) / len(sav), "same": sum(r["same"] for r in R) / len(R),
                "same_ci": boot_ci([r["same"] for r in R]), "acc": sum(r["acc"] for r in R) / len(R),
                "acc_ref": sum(r["acc_ref"] for r in R) / len(R), "kl_mean": sum(kl) / len(kl),
                "kl_mean_ci": boot_ci(kl), "kl_median": sorted(kl)[len(kl) // 2],
                "kl0_mean": sum(r["kl0"] for r in R) / len(R)}
    json.dump(rows, open(os.path.join(OUT, "metrics.json"), "w"), indent=1)
    lines = ["| model | task | method | rate | n | token savings | same answer [CI] | acc (orig) | mean KL [CI] | "
             "median KL |", "|---|---|---|---|---|---|---|---|---|---|"]
    for k in sorted(rows):
        v = rows[k]
        lines.append(f"| {v['model']} | {v['task']} | {v['method']} | {v['rate']} | {v['n']} | {100*v['savings']:.1f} % "
                     f"| {100*v['same']:.1f} [{100*v['same_ci'][0]:.1f}, {100*v['same_ci'][1]:.1f}] | "
                     f"{100*v['acc']:.1f} ({100*v['acc_ref']:.1f}) | {v['kl_mean']:.4f} [{v['kl_mean_ci'][0]:.4f}, "
                     f"{v['kl_mean_ci'][1]:.4f}] | {v['kl_median']:.4f} |")
    open(os.path.join(OUT, "summary.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "evalall":
        # every condition for one target model in one process (the model is loaded once)
        for spec in sys.argv[3:]:
            m, r = spec.split(":")
            cmd_eval(sys.argv[2], m, r)
        sys.exit(0)
    if c == "compressall":
        for spec in sys.argv[2:]:
            m, r = spec.split(":")
            cmd_compress(m, r)
        sys.exit(0)
    {"data": lambda: cmd_data(), "compress": lambda: cmd_compress(*sys.argv[2:4]),
     "eval": lambda: cmd_eval(*sys.argv[2:5]), "collect": lambda: cmd_collect()}[c]()
