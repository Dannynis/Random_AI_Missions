"""C1: an LLM as the shared codebook for sentences, against the gist retrieve-and-edit codec.

Subcommands (all resumable: each step writes one JSON into $RUN_DIR/ckpt and is skipped if present):
    python c1_bench.py data                 # Tatoeba test set (same filters/shuffle as the gist codec)
    python c1_bench.py bits <lm>            # lossless code length of every test sentence under a causal LM
    python c1_bench.py para <instruct_lm>   # K paraphrase candidates per sentence
    python c1_bench.py score <coder_lm> <instruct_lm>   # bits + guard + judges of every candidate
    python c1_bench.py collect              # summary.json + verdict numbers -> $RUN_DIR/out

Rates are in bits. The lossless rate is the ideal arithmetic-code length
-sum log2 p(token | context) of the sentence followed by a newline terminator, plus 2 bits of
coder overhead. The gist codec's rate is its digit count times log2(10), which ignores the
delimiters it also needs, so the comparison favours the gist codec.
"""
from __future__ import annotations

import bz2
import json
import math
import os
import random
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch

RUN_DIR = Path(os.environ.get("RUN_DIR", "runs/local"))
CKPT = RUN_DIR / "ckpt"
OUT = RUN_DIR / "out"
DATA = Path(os.environ.get("C1_DATA", Path(os.environ.get("HF_HOME", ".")) / "c1_codec"))
TINY = os.environ.get("C1_TINY") == "1"
N_EXTRA = int(os.environ.get("C1_N", "1000"))  # held-out sentences in the large set (first 80 = core)
K_PARA = int(os.environ.get("C1_K", "24"))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
LOG2E = 1.0 / math.log(2.0)
AC_OVERHEAD = 2.0

TATOEBA_URL = "https://downloads.tatoeba.org/exports/per_language/eng/eng_sentences.tsv.bz2"
README12 = [
    "I love you.",
    "Meet me at the train station at noon.",
    "The quick brown fox jumps over the lazy dog.",
    "Can you send me the report by Friday?",
    "She sells sea shells by the sea shore.",
    "To be or not to be, that is the question.",
    "The weather is nice today, so we went for a walk in the park.",
    "Machine learning models need a lot of data.",
    "The old man was afraid of the dark forest.",
    "My brother bought a new car last week.",
    "Please close the door when you leave the room.",
    "It was the best of times, it was the worst of times.",
]
# Judges and guard. The guard (selects candidates inside the encoder) is never a judge.
NLI_JUDGE = "cross-encoder/nli-deberta-v3-base"          # same judge as the gist-codec reports
NLI_GUARD = "cross-encoder/nli-roberta-base"             # encoder-side guard, different model
COLA_JUDGE = "textattack/roberta-base-CoLA"              # same as the gist-codec reports
SIM_JUDGE = "sentence-transformers/all-mpnet-base-v2"
# Gist-codec operating points on its 92 test sentences (Random-Ideas PR #64 results JSON, 'all').
LOG2_10 = math.log2(10)
GIST_REF = {
    "gist_cola_9": dict(digits=20.793, nli=0.673, cola=0.6111, judge=0.8568, usable=0.4565),
    "gist_cola_5": dict(digits=14.424, nli=0.5689, cola=0.6574, judge=0.8117, usable=0.3587),
    "gist_gpt2_9": dict(digits=17.924, nli=0.5281, cola=0.6116, judge=0.8165, usable=0.3478),
    "gist_unguarded_9": dict(digits=23.12, nli=0.7934, cola=0.4246, judge=0.9088, usable=0.337),
}
for v in GIST_REF.values():
    v["bits"] = v["digits"] * LOG2_10

CONTEXTS = {
    "bos": "",  # just the model's document-start token
    "prompt": "Example sentence from an English language-learning corpus:\n",
}


def jdump(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def jload(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def slug(name: str) -> str:
    return name.split("/")[-1]


# ----------------------------------------------------------------------------- data

def cmd_data():
    path = CKPT / "tests.json"
    if path.exists():
        return
    src = DATA / "eng_sentences.tsv.bz2"
    if not src.exists():
        DATA.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(TATOEBA_URL, src)
    with bz2.open(src, "rt", encoding="utf-8") as f:
        lines = [line.rstrip("\n").split("\t")[-1] for line in f]
    banned = {s.lower() for s in README12}
    lines = sorted({s for s in lines if 3 <= len(s.split()) <= 25 and s.lower() not in banned})
    random.Random(0).shuffle(lines)
    size = 50_000  # the gist codec's reference corpus; held-out sentences come after it
    seen = {s.lower() for s in lines[:size]}
    heldout = [s for s in lines[size:size + 20 * N_EXTRA]
               if 5 <= len(s.split()) <= 15 and s.lower() not in seen][:N_EXTRA]
    tests = [dict(id=f"r{i}", text=s, group="readme12") for i, s in enumerate(README12)]
    tests += [dict(id=f"h{i}", text=s, group="core80" if i < 80 else "extra") for i, s in enumerate(heldout)]
    if TINY:
        tests = tests[:24]
    jdump(dict(n_lines=len(lines), tests=tests), path)
    print(f"data: {len(tests)} test sentences")


def tests():
    return jload(CKPT / "tests.json")["tests"]


# ----------------------------------------------------------------------------- language models

def load_lm(name):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    dtype = torch.float32 if "gpt2" in name else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype, device_map=DEV if DEV == "cuda" else None)
    return tok, model.eval()


def start_ids(tok):
    """Document-start token: BOS if the model has one, otherwise its end-of-text token."""
    for t in (tok.bos_token_id, tok.eos_token_id):
        if t is not None:
            return [t]
    raise ValueError("no start token")


@torch.no_grad()
def code_lengths(tok, model, texts, context="bos", batch=64):
    """Ideal code length in bits of `text + '\\n'` given start token + context string."""
    pre = start_ids(tok) + tok(CONTEXTS[context], add_special_tokens=False)["input_ids"]
    seqs, nlen = [], []
    for t in texts:
        ids = tok(t + "\n", add_special_tokens=False)["input_ids"]
        seqs.append(pre + ids)
        nlen.append(len(ids))
    out = [0.0] * len(texts)
    order = sorted(range(len(texts)), key=lambda i: len(seqs[i]))
    pad = tok.pad_token_id if tok.pad_token_id is not None else start_ids(tok)[0]
    for b in range(0, len(order), batch):
        idx = order[b:b + batch]
        L = max(len(seqs[i]) for i in idx)
        x = torch.full((len(idx), L), pad, dtype=torch.long)
        m = torch.zeros((len(idx), L), dtype=torch.long)
        for r, i in enumerate(idx):
            x[r, :len(seqs[i])] = torch.tensor(seqs[i])
            m[r, :len(seqs[i])] = 1
        x, m = x.to(model.device), m.to(model.device)
        logp = model(input_ids=x, attention_mask=m).logits.float().log_softmax(-1)
        tgt = logp[:, :-1].gather(-1, x[:, 1:, None])[..., 0]  # log p(x_t | x_<t), t >= 1
        for r, i in enumerate(idx):
            n, s = nlen[i], len(seqs[i])
            out[i] = float(-tgt[r, s - 1 - n:s - 1].sum()) * LOG2E
    return out


def cmd_bits(name):
    path = CKPT / f"bits__{slug(name)}.json"
    if path.exists():
        return
    t0 = time.time()
    tok, model = load_lm(name)
    T = tests()
    res = {c: code_lengths(tok, model, [t["text"] for t in T], c) for c in CONTEXTS}
    ntok = [len(tok(t["text"] + "\n", add_special_tokens=False)["input_ids"]) for t in T]
    nparams = sum(p.numel() for p in model.parameters())
    jdump(dict(model=name, params=nparams, ids=[t["id"] for t in T], bits=res, ntok=ntok,
               seconds=time.time() - t0), path)
    print(f"bits {name}: " + ", ".join(f"{c} {np.mean(v):.1f}" for c, v in res.items()))
    del model
    torch.cuda.empty_cache()


# ----------------------------------------------------------------------------- paraphrase candidates

PROMPTS = [
    "Paraphrase the following sentence. Keep its full meaning. Reply with the paraphrase only.\n\n{s}",
    "Rewrite the following sentence as simply and briefly as possible while keeping its meaning. "
    "Reply with the rewritten sentence only.\n\n{s}",
    "Say the gist of the following sentence in as few words as possible, as a short sentence. "
    "Reply with that sentence only.\n\n{s}",
]


def clean(txt: str) -> str:
    txt = txt.strip().split("\n")[0].strip()
    if len(txt) > 1 and txt[0] in "\"'" and txt[-1] in "\"'":
        txt = txt[1:-1].strip()
    return txt


@torch.no_grad()
def cmd_para(name):
    path = CKPT / f"para__{slug(name)}.json"
    done = jload(path) if path.exists() else {"model": name, "cands": {}}
    T = [t for t in tests() if t["id"] not in done["cands"]]
    if not T:
        return
    tok, model = load_lm(name)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    per_prompt = max(1, K_PARA // len(PROMPTS))
    torch.manual_seed(0)
    B = 16
    t0 = time.time()
    for b in range(0, len(T), B):
        chunk = T[b:b + B]
        cands = {t["id"]: [] for t in chunk}
        for p in PROMPTS:
            msgs = [tok.apply_chat_template([{"role": "user", "content": p.format(s=t["text"])}],
                                            tokenize=False, add_generation_prompt=True) for t in chunk]
            enc = tok(msgs, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            gen = model.generate(**enc, do_sample=True, temperature=0.9, top_p=0.95, max_new_tokens=48,
                                 num_return_sequences=per_prompt, pad_token_id=tok.pad_token_id)
            txt = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for j, s in enumerate(txt):
                cands[chunk[j // per_prompt]["id"]].append(clean(s))
        for k, v in cands.items():
            done["cands"][k] = sorted({c for c in v if c})
        jdump(done, path)
        print(f"para {name}: {len(done['cands'])} sentences ({time.time() - t0:.0f}s)", flush=True)
    del model
    torch.cuda.empty_cache()


# ----------------------------------------------------------------------------- judges

def _clf(name):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    return tok, AutoModelForSequenceClassification.from_pretrained(name).to(DEV).eval()


@torch.no_grad()
def _probs(name, a, b=None, batch=128):
    tok, model = _clf(name)
    out = []
    for i in range(0, len(a), batch):
        args = (a[i:i + batch],) if b is None else (a[i:i + batch], b[i:i + batch])
        enc = tok(*args, return_tensors="pt", padding=True, truncation=True, max_length=128).to(DEV)
        out.append(model(**enc).logits.float().softmax(-1).cpu())
    labels = {k.lower(): v for v, k in model.config.id2label.items()}
    return torch.cat(out), labels


def bidir_entail(name, a, b):
    """(mean P(entail) over both directions, max P(contradiction)), as in the gist-codec reports."""
    p, lab = _probs(name, list(a) + list(b), list(b) + list(a))
    n = len(a)
    e, c = lab.get("entailment", 1), lab.get("contradiction", 0)
    return ((p[:n, e] + p[n:, e]) / 2).tolist(), torch.maximum(p[:n, c], p[n:, c]).tolist()


def cola(texts):
    p, _ = _probs(COLA_JUDGE, list(texts))
    return p[:, 1].tolist()


@torch.no_grad()
def mpnet(a, b, batch=256):
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(SIM_JUDGE)
    model = AutoModel.from_pretrained(SIM_JUDGE).to(DEV).eval()

    def emb(x):
        vs = []
        for i in range(0, len(x), batch):
            enc = tok(x[i:i + batch], return_tensors="pt", padding=True, truncation=True, max_length=128).to(DEV)
            h = model(**enc).last_hidden_state
            m = enc["attention_mask"][..., None].float()
            vs.append(torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=-1).cpu())
        return torch.cat(vs)

    return (emb(list(a)) * emb(list(b))).sum(-1).tolist()


def cmd_score(coder, instruct):
    path = CKPT / f"score__{slug(coder)}__{slug(instruct)}.json"
    if path.exists():
        return
    para = jload(CKPT / f"para__{slug(instruct)}.json")["cands"]
    T = tests()
    src, cand, sid = [], [], []
    for t in T:
        for c in [t["text"]] + [c for c in para[t["id"]] if c != t["text"]]:
            src.append(t["text"]); cand.append(c); sid.append(t["id"])
    t0 = time.time()
    tok, model = load_lm(coder)
    bits = code_lengths(tok, model, cand, "prompt")
    del model
    torch.cuda.empty_cache()
    guard, _ = bidir_entail(NLI_GUARD, src, cand)
    nli, con = bidir_entail(NLI_JUDGE, src, cand)
    rec = dict(coder=coder, instruct=instruct, sid=sid, cand=cand, bits=bits, guard=guard, nli=nli,
               contra=con, cola=cola(cand), sim=mpnet(src, cand), seconds=time.time() - t0)
    jdump(rec, path)
    print(f"score {coder} / {instruct}: {len(cand)} candidates ({time.time() - t0:.0f}s)")


# ----------------------------------------------------------------------------- collect

def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, float)
    r = np.random.default_rng(seed)
    m = x[r.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(x.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def select(rows, tau=None, budget=None):
    """rows: candidates of one sentence (row 0 = the original sentence, always guard 1 by definition).
    tau: cheapest candidate whose guard bidirectional entailment >= tau (the original always qualifies).
    budget: best-guard candidate with bits <= budget; if none fits, the cheapest one."""
    if tau is not None:
        ok = [r for r in rows if r["is_orig"] or r["guard"] >= tau]
        return min(ok, key=lambda r: r["bits"])
    fit = [r for r in rows if r["bits"] + AC_OVERHEAD <= budget]
    if not fit:
        return min(rows, key=lambda r: r["bits"])
    return max(fit, key=lambda r: (1.0 if r["is_orig"] else r["guard"], -r["bits"]))


def summarize_choice(chosen, ids):
    sel = [chosen[i] for i in ids]
    nli = [1.0 if r["is_orig"] else r["nli"] for r in sel]  # an exact copy is fully entailed
    usable = [float(n > 0.5 and r["cola"] > 0.5) for n, r in zip(nli, sel)]
    return dict(bits=boot_ci([r["bits"] + AC_OVERHEAD for r in sel]), nli=boot_ci(nli),
                cola=boot_ci([r["cola"] for r in sel]), sim=boot_ci([1.0 if r["is_orig"] else r["sim"] for r in sel]),
                usable=boot_ci(usable), exact=float(np.mean([r["is_orig"] for r in sel])))


def cmd_collect():
    T = tests()
    groups = {"core92": [t["id"] for t in T if t["group"] in ("readme12", "core80")],
              "all": [t["id"] for t in T]}
    summ = dict(gist_ref=GIST_REF, lossless={}, lossy={}, groups={k: len(v) for k, v in groups.items()})
    for f in sorted(CKPT.glob("bits__*.json")):
        d = jload(f)
        pos = {k: i for i, k in enumerate(d["ids"])}
        e = dict(params=d["params"])
        for c, v in d["bits"].items():
            for g, ids in groups.items():
                e[f"{c}|{g}"] = boot_ci([v[pos[i]] + AC_OVERHEAD for i in ids])
        e["tokens|all"] = float(np.mean(d["ntok"]))
        summ["lossless"][slug(d["model"])] = e
    for f in sorted(CKPT.glob("score__*.json")):
        d = jload(f)
        rows = {}
        for k in range(len(d["cand"])):
            rows.setdefault(d["sid"][k], []).append(dict(
                bits=d["bits"][k], guard=d["guard"][k], nli=d["nli"][k], cola=d["cola"][k], sim=d["sim"][k],
                is_orig=len(rows.get(d["sid"][k], [])) == 0, text=d["cand"][k]))
        key = f"{slug(d['coder'])}|{slug(d['instruct'])}"
        e = {"n_cands": float(np.mean([len(v) for v in rows.values()]))}
        for tau in (0.5, 0.7, 0.8, 0.9, 0.95):
            ch = {i: select(r, tau=tau) for i, r in rows.items()}
            for g, ids in groups.items():
                e[f"tau{tau}|{g}"] = summarize_choice(ch, ids)
        for bud in (16, 24, 32, 40, 48, 64):
            ch = {i: select(r, budget=bud) for i, r in rows.items()}
            for g, ids in groups.items():
                e[f"budget{bud}|{g}"] = summarize_choice(ch, ids)
        # oracle-free floor: the cheapest candidate regardless of meaning
        ch = {i: min(r, key=lambda x: x["bits"]) for i, r in rows.items()}
        for g, ids in groups.items():
            e[f"cheapest|{g}"] = summarize_choice(ch, ids)
        ex = []
        for t in T[:12]:
            r = select(rows[t["id"]], tau=0.8)
            ex.append(dict(src=t["text"], out=r["text"], bits=r["bits"] + AC_OVERHEAD,
                           orig_bits=rows[t["id"]][0]["bits"] + AC_OVERHEAD, nli=1.0 if r["is_orig"] else r["nli"]))
        e["examples_tau0.8"] = ex
        summ["lossy"][key] = e
    jdump(summ, OUT / "summary.json")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if "core92" in kk}
                      for k, v in summ["lossless"].items()}, indent=0)[:4000])


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    {"data": cmd_data, "bits": cmd_bits, "para": cmd_para, "score": cmd_score, "collect": cmd_collect}[cmd](*args)
