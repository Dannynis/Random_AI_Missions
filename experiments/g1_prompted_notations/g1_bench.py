"""G1: prompted reasoning notations, rate-accuracy frontier across model size.

Subcommands (all state lives under $RUN_DIR; finished shards are skipped, so the job resumes after preemption):
  data                          build the item lists from the local dataset copies in $HF_HOME/lab_data/g1
  gen   <model> <task> <arm> [seed]   generate (greedy if seed is absent, else sampled at T=0.7 on the subset)
  collect                       summarise every shard into out/metrics.json and out/summary.md

Per item we record: correctness, reasoning tokens (generated tokens before the "Answer:" line), reasoning bits
(sum of -log2 p(token) under the generating model, raw logits, no sampling processors), and format compliance.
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
TINY = os.environ.get("G1_TINY") == "1"
os.makedirs(CK, exist_ok=True)
os.makedirs(OUT, exist_ok=True)

TASKS = ["gsm8k", "prontoqa", "strategyqa"]
ARMS = ["direct", "cot", "concise", "cod", "eqs", "domain", "budget"]
SUBSET = 300          # items per task used for the sampled seeds
MAXNEW = {"direct": 24, "cot": 640, "concise": 400, "cod": 320, "eqs": 320, "domain": 320}

# ---------------------------------------------------------------- data

def _find(pattern):
    hits = sorted(glob.glob(os.path.join(DATA, "**", pattern), recursive=True))
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[0]


def load_gsm8k():
    import pandas as pd
    df = pd.read_parquet(_find("test-00000-of-00001.parquet"))
    out = []
    for i, r in df.iterrows():
        gold = r["answer"].split("####")[-1].strip().replace(",", "")
        out.append({"id": f"gsm{i}", "q": r["question"].strip(), "gold": gold})
    return out


def load_prontoqa():
    d = json.load(open(_find("ProntoQA_dev*.json")))
    out = []
    for i, r in enumerate(d):
        ctx = r.get("context") or r.get("facts") or ""
        q = r.get("question", "")
        ans = r.get("answer")
        opts = r.get("options") or []
        # Logic-LM format: options ["A) True", "B) False"], answer "A"/"B"
        if isinstance(ans, str) and len(ans.strip()) == 1 and opts:
            m = {o.split(")")[0].strip(): o.split(")", 1)[1].strip() for o in opts}
            ans = m.get(ans.strip(), ans)
        gold = "true" if str(ans).strip().lower() in ("true", "yes", "a") else "false"
        q = re.sub(r"\s*Is the following statement true or false\?\s*", " ", q).strip()
        out.append({"id": r.get("id", f"pq{i}"),
                    "q": f"{ctx.strip()}\nIs the following statement true or false? {q}", "gold": gold})
    return out


def load_strategyqa():
    path = _find("test.json")
    if "StrategyQA" not in path:
        path = [p for p in glob.glob(os.path.join(DATA, "**", "*.json"), recursive=True) if "StrategyQA" in p
                and p.endswith("test.json")][0]
    d = json.load(open(path))
    if isinstance(d, dict):
        d = d.get("data") or d.get("examples") or list(d.values())
    out = []
    for i, r in enumerate(d):
        a = r.get("answer")
        if isinstance(a, str):
            a = a.strip().lower() in ("true", "yes")
        out.append({"id": r.get("qid", f"sqa{i}"), "q": r["question"].strip(), "gold": "yes" if a else "no"})
    return out


def cmd_data():
    p = os.path.join(CK, "items.json")
    if os.path.exists(p):
        return
    items = {"gsm8k": load_gsm8k(), "prontoqa": load_prontoqa(), "strategyqa": load_strategyqa()}
    rng = random.Random(0)
    for t in TASKS:
        rng.shuffle(items[t])           # fixed order; the first SUBSET items are the sampled subset
        if TINY:
            items[t] = items[t][:6]
        print(t, len(items[t]), items[t][0], flush=True)
    json.dump(items, open(p + ".tmp", "w"))
    os.replace(p + ".tmp", p)

# ---------------------------------------------------------------- prompts

FINAL = "End with a last line of the form \"Answer: <answer>\"."
ANS_FMT = {"gsm8k": "a single number", "prontoqa": "True or False", "strategyqa": "Yes or No"}

DOMAIN = {
    "gsm8k": "Reason only as a chain of arithmetic expressions, one per line, each of the form "
             "name = expression = value, with short variable names and no other words.",
    "prontoqa": "Reason only in first-order logic, one step per line, in the form premise1, premise2 ⊢ conclusion, "
                "using short predicate names such as wumpus(x) → ¬red(x). No other words.",
    "strategyqa": "Reason only as a chain of (entity, relation, value) triples, one per line, joined by → where one "
                  "fact leads to the next. No other words.",
}

SYSTEM = {
    "direct": "Answer the question directly, with no reasoning or explanation. Reply with exactly one line: "
              "\"Answer: <answer>\".",
    "cot": "Think step by step and explain your reasoning. " + FINAL,
    "concise": "Be concise. Think step by step, but keep your reasoning as short as possible. " + FINAL,
    "cod": "Think step by step, but only keep a minimum draft for each thinking step, with 5 words at most per "
           "step. " + FINAL,
    "eqs": "Reason using only symbols: variables, numbers, operators, logical symbols and arrows. Do not use "
           "words in your reasoning. " + FINAL,
}

# One worked exemplar per task, rewritten in every arm's style (same problem in every arm).
EX_Q = {
    "gsm8k": "A baker makes 4 trays of 12 muffins. She sells 30 muffins and gives 5 to a neighbour. "
             "How many muffins are left?",
    "prontoqa": "Every cat is a mammal. Every mammal is warm-blooded. Each warm-blooded animal is not cold. "
                "Tom is a cat.\nIs the following statement true or false? Tom is cold.",
    "strategyqa": "Could a newborn elephant fit in a standard bathtub?",
}
EX_A = {
    "gsm8k": {
        "direct": "Answer: 13",
        "cot": "The baker makes 4 trays with 12 muffins each, so she has 4 × 12 = 48 muffins. She sells 30 of them, "
               "which leaves 48 − 30 = 18. Then she gives 5 to her neighbour, so 18 − 5 = 13 muffins are left.\n"
               "Answer: 13",
        "concise": "4 × 12 = 48 muffins. After selling 30: 18. After giving 5: 13.\nAnswer: 13",
        "cod": "4 trays × 12 = 48\nsold 30: 18\ngave 5: 13\nAnswer: 13",
        "eqs": "4×12=48\n48−30=18\n18−5=13\nAnswer: 13",
        "domain": "m = 4*12 = 48\nr = m-30-5 = 13\nAnswer: 13",
    },
    "prontoqa": {
        "direct": "Answer: False",
        "cot": "Tom is a cat. Every cat is a mammal, so Tom is a mammal. Every mammal is warm-blooded, so Tom is "
               "warm-blooded. Each warm-blooded animal is not cold, so Tom is not cold. The statement \"Tom is cold\" "
               "is therefore false.\nAnswer: False",
        "concise": "Tom is a cat, so a mammal, so warm-blooded, so not cold. The statement is false.\nAnswer: False",
        "cod": "Tom cat → mammal\nmammal → warm-blooded\nwarm-blooded → not cold\nAnswer: False",
        "eqs": "cat(T)\ncat→mammal ⇒ mammal(T)\nmammal→warm ⇒ warm(T)\nwarm→¬cold ⇒ ¬cold(T)\nAnswer: False",
        "domain": "cat(tom), cat(x)→mammal(x) ⊢ mammal(tom)\nmammal(tom), mammal(x)→warm(x) ⊢ warm(tom)\n"
                  "warm(tom), warm(x)→¬cold(x) ⊢ ¬cold(tom)\nAnswer: False",
    },
    "strategyqa": {
        "direct": "Answer: No",
        "cot": "A newborn elephant weighs about 100 kg and stands about 1 metre tall. A standard bathtub is about "
               "1.5 metres long, 0.7 metres wide and holds people up to about 150 kg lying down, but its narrow "
               "width and height make it far too small to contain a metre-tall, 100 kg calf. So a newborn elephant "
               "could not fit in a standard bathtub.\nAnswer: No",
        "concise": "A newborn elephant is about 1 m tall and 100 kg; a bathtub is about 0.7 m wide. It would not "
                   "fit.\nAnswer: No",
        "cod": "newborn elephant ~100 kg, 1 m tall\nbathtub ~0.7 m wide\ntoo small\nAnswer: No",
        "eqs": "calf ≈ 1m tall, 100kg\ntub ≈ 1.5×0.7m\ncalf > tub\nAnswer: No",
        "domain": "(newborn elephant, height, ~1 m) → (newborn elephant, mass, ~100 kg)\n"
                  "(bathtub, width, ~0.7 m) → (calf, fits in bathtub, no)\nAnswer: No",
    },
}


def system_for(task, arm, budget=None):
    if arm == "domain":
        return DOMAIN[task] + " " + FINAL
    if arm == "budget":
        return SYSTEM["eqs"] + f" Use at most {budget} tokens of reasoning before the answer line."
    return SYSTEM[arm]


def messages(task, arm, q, budget=None):
    style = "eqs" if arm == "budget" else arm
    sys_txt = system_for(task, arm, budget) + f" The answer is {ANS_FMT[task]}."
    return [{"role": "system", "content": sys_txt},
            {"role": "user", "content": EX_Q[task]},
            {"role": "assistant", "content": EX_A[task][style]},
            {"role": "user", "content": q}]

# ---------------------------------------------------------------- scoring

def parse(task, text):
    m = list(re.finditer(r"answer\s*[:：]\s*(.+)", text, flags=re.I))
    ok = bool(m)
    s = m[-1].group(1).strip() if m else text.strip().splitlines()[-1] if text.strip() else ""
    if task == "gsm8k":
        nums = re.findall(r"-?\d[\d,]*\.?\d*", s) or re.findall(r"-?\d[\d,]*\.?\d*", text)
        pred = nums[0].replace(",", "").rstrip(".") if nums else ""
        try:
            pred = str(float(pred)).rstrip("0").rstrip(".") if pred else ""
        except ValueError:
            pass
        return pred, ok
    low = s.lower()
    if task == "prontoqa":
        return ("true" if "true" in low and "false" not in low else "false" if "false" in low else ""), ok
    w = re.findall(r"[a-z]+", low)
    return ("yes" if w and w[0] == "yes" else "no" if w and w[0] == "no" else
            "yes" if "yes" in w and "no" not in w else "no" if "no" in w and "yes" not in w else ""), ok


def norm_gold(task, g):
    if task == "gsm8k":
        try:
            return str(float(g)).rstrip("0").rstrip(".")
        except ValueError:
            return g
    return g


def reasoning_span(text):
    """Character offset where the final answer line starts (reasoning is everything before it)."""
    m = list(re.finditer(r"answer\s*[:：]", text, flags=re.I))
    return m[-1].start() if m else len(text)

# ---------------------------------------------------------------- generation

_MODEL = {}


def get_model(name):
    if name in _MODEL:
        return _MODEL[name]
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    major = torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else 0
    dtype = torch.bfloat16 if major >= 8 else torch.float16
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype, device_map="cuda")
    model.eval()
    _MODEL.clear()
    _MODEL[name] = (tok, model)
    return tok, model


def shard_path(model, task, arm, seed):
    tag = "greedy" if seed is None else f"s{seed}"
    return os.path.join(CK, f"{model.split('/')[-1]}__{task}__{arm}__{tag}.jsonl")


def median_cot_tokens(model, task):
    p = shard_path(model, task, "cot", None)
    if not os.path.exists(p):
        raise RuntimeError("budget arm needs the greedy cot shard first")
    v = sorted(json.loads(l)["rtok"] for l in open(p))
    return v[len(v) // 2]


def batch_size(model_name, arm):
    big = "14B" in model_name or "7B" in model_name
    if arm == "direct":
        return 64
    if "3B" in model_name:
        return 32  # 3B in fp16 runs out of memory at 96 on an 11 GB GPU
    return 24 if "14B" in model_name else 48 if big else 96


def reasoning_bits(model, seqs, prompt_mask, P, rtoks, chunk=8):
    """Sum of -log2 p(token) over the first rtok generated tokens of each row, one forward pass per chunk."""
    import torch
    out = []
    L = P + max(rtoks + [1])
    for c in range(0, seqs.shape[0], chunk):
        ids = seqs[c:c + chunk, :L]
        mask = torch.ones_like(ids)
        mask[:, :P] = prompt_mask[c:c + chunk]
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        with torch.no_grad():
            h = model.model(input_ids=ids, attention_mask=mask, position_ids=pos).last_hidden_state
            for j in range(ids.shape[0]):
                r = rtoks[c + j]
                if r == 0:
                    out.append(0.0)
                    continue
                logits = model.lm_head(h[j, P - 1:P - 1 + r]).float()
                lp = torch.log_softmax(logits, -1).gather(-1, ids[j, P:P + r].unsqueeze(-1))
                out.append(float(-lp.sum() / math.log(2)))
    return out


def cmd_gen(model_name, task, arm, seed=None):
    import torch
    seed = None if seed in (None, "", "greedy") else int(seed)
    path = shard_path(model_name, task, arm, seed)
    items = json.load(open(os.path.join(CK, "items.json")))[task]
    if seed is not None:
        items = items[:SUBSET]
    done = set()
    if os.path.exists(path):
        done = {json.loads(l)["id"] for l in open(path)}
    todo = [it for it in items if it["id"] not in done]
    if not todo:
        print("skip", path, flush=True)
        return
    budget = max(8, round(0.25 * median_cot_tokens(model_name, task))) if arm == "budget" else None
    maxnew = 4 * budget + 32 if arm == "budget" else MAXNEW[arm]
    if TINY:
        maxnew = min(maxnew, 160)
    tok, model = get_model(model_name)
    prompts = [tok.apply_chat_template(messages(task, arm, it["q"], budget), tokenize=False,
                                       add_generation_prompt=True) for it in todo]
    order = sorted(range(len(todo)), key=lambda i: len(prompts[i]))
    bs = batch_size(model_name, arm)
    t0 = time.time()
    with open(path, "a") as fh:
        for b in range(0, len(order), bs):
            idx = order[b:b + bs]
            enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to("cuda")
            kw = dict(max_new_tokens=maxnew, return_dict_in_generate=True,
                      pad_token_id=tok.pad_token_id, repetition_penalty=1.0, top_k=None, top_p=None)
            if seed is None:
                kw.update(do_sample=False, temperature=None)
            else:
                torch.manual_seed(seed * 100003 + b)
                kw.update(do_sample=True, temperature=0.7)
            with torch.no_grad():
                g = model.generate(**enc, **kw)
            P = enc["input_ids"].shape[1]
            seqs = g.sequences[:, P:].tolist()
            stops = {tok.eos_token_id, tok.pad_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
            recs = []
            for j, i in enumerate(idx):
                it = todo[i]
                ids = seqs[j]
                n = next((k for k, t in enumerate(ids) if t in stops), len(ids))
                ids = ids[:n]
                text = tok.decode(ids, skip_special_tokens=True)
                cut = reasoning_span(text)
                rtok = min(n, len(tok(text[:cut].rstrip(), add_special_tokens=False)["input_ids"])) \
                    if text[:cut].strip() else 0
                pred, ok = parse(task, text)
                recs.append({"id": it["id"], "pred": pred, "gold": it["gold"],
                             "correct": int(pred != "" and pred == norm_gold(task, it["gold"])),
                             "fmt": int(ok), "rtok": rtok, "gtok": n, "bits": 0.0,
                             "trunc": int(n >= maxnew), "text": text if (TINY or b == 0) else None})
            # bits: teacher-forced pass, -log2 p of each reasoning token under the raw model distribution
            bits = reasoning_bits(model, g.sequences, enc["attention_mask"], P, [r["rtok"] for r in recs])
            for r, v in zip(recs, bits):
                r["bits"] = round(v, 2)
                fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(f"{model_name} {task} {arm} {seed} {b + len(idx)}/{len(order)} {time.time() - t0:.0f}s", flush=True)

# ---------------------------------------------------------------- collect

def boot_ci(x, n=2000, seed=0):
    rng = random.Random(seed)
    m = len(x)
    if m == 0:
        return [float("nan")] * 2
    s = sorted(sum(x[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return [s[int(0.025 * n)], s[int(0.975 * n)]]


def cmd_collect():
    rows = {}
    for p in sorted(glob.glob(os.path.join(CK, "*.jsonl"))):
        model, task, arm, tag = os.path.basename(p)[:-6].split("__")
        recs = [json.loads(l) for l in open(p)]
        if not recs:
            continue
        acc = [r["correct"] for r in recs]
        rt = sorted(r["rtok"] for r in recs)
        rows[f"{model}|{task}|{arm}|{tag}"] = {
            "model": model, "task": task, "arm": arm, "tag": tag, "n": len(recs),
            "acc": sum(acc) / len(acc), "acc_ci": boot_ci(acc),
            "rtok_mean": sum(rt) / len(rt), "rtok_median": rt[len(rt) // 2],
            "bits_mean": sum(r["bits"] for r in recs) / len(recs),
            "fmt": sum(r["fmt"] for r in recs) / len(recs), "trunc": sum(r["trunc"] for r in recs) / len(recs)}
    # paired accuracy differences against cot (greedy), per model and task
    for k, v in rows.items():
        if v["tag"] != "greedy" or v["arm"] == "cot":
            continue
        pc = shard_path(v["model"], v["task"], "cot", None)
        pa = shard_path(v["model"], v["task"], v["arm"], None)
        if not os.path.exists(pc):
            continue
        c = {json.loads(l)["id"]: json.loads(l) for l in open(pc)}
        d = [json.loads(l) for l in open(pa)]
        diff = [r["correct"] - c[r["id"]]["correct"] for r in d if r["id"] in c]
        if diff:
            v["dacc_vs_cot"] = sum(diff) / len(diff)
            v["dacc_vs_cot_ci"] = boot_ci(diff)
            cm = rows.get(f"{v['model']}|{v['task']}|cot|greedy")
            if cm and cm["rtok_median"]:
                v["tok_ratio_vs_cot"] = v["rtok_median"] / cm["rtok_median"]
                v["bits_ratio_vs_cot"] = v["bits_mean"] / cm["bits_mean"] if cm["bits_mean"] else None
    json.dump(rows, open(os.path.join(OUT, "metrics.json"), "w"), indent=1)
    lines = ["| model | task | arm | run | n | acc | Δacc vs CoT [CI] | median rtok | tok ratio | bits | bits ratio | fmt |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in sorted(rows):
        v = rows[k]
        dc = f"{100*v['dacc_vs_cot']:+.1f} [{100*v['dacc_vs_cot_ci'][0]:+.1f}, {100*v['dacc_vs_cot_ci'][1]:+.1f}]" \
            if "dacc_vs_cot" in v else ""
        tr = f"{v['tok_ratio_vs_cot']:.2f}" if v.get("tok_ratio_vs_cot") is not None else ""
        br = f"{v['bits_ratio_vs_cot']:.2f}" if v.get("bits_ratio_vs_cot") is not None else ""
        lines.append(f"| {v['model']} | {v['task']} | {v['arm']} | {v['tag']} | {v['n']} | {100*v['acc']:.1f} | {dc} | "
                     f"{v['rtok_median']} | {tr} | {v['bits_mean']:.1f} | {br} | {v['fmt']:.2f} |")
    open(os.path.join(OUT, "summary.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "data":
        cmd_data()
    elif c == "gen":
        cmd_gen(*sys.argv[2:])
    elif c == "sweep":
        # every shard for one model in one process (the model is loaded once); same order as run.sh documents
        m = sys.argv[2]
        for t in TASKS:
            for a in ["cot", "direct", "concise", "cod", "eqs", "domain", "budget"]:
                cmd_gen(m, t, a)
        if not TINY:
            for s in (0, 1, 2):
                for t in TASKS:
                    for a in ["cot", "concise", "eqs", "domain"]:
                        cmd_gen(m, t, a, s)
    elif c == "collect":
        cmd_collect()
    else:
        raise SystemExit(f"unknown command {c}")
