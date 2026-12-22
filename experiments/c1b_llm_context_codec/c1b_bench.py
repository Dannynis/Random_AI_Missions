"""C1b: once the shared codebook is an LLM, does a shared corpus still buy bits?

Lossless code length of short sentences under a causal LM, with the shared 50k-sentence corpus used in three ways:
    shotK   K random corpus sentences in the context (free: both sides hold them)
    nn      the encoder sends the index of a similar corpus sentence (charged: log2 of the codebook size)
    pref    the decoder retrieves corpus sentences that start with the tokens decoded so far (free)

Subcommands (resumable: each step writes one JSON into $RUN_DIR/ckpt and is skipped if present):
    python c1b_bench.py data            # test set (C1's) + the 50k corpus + context draws + neighbours
    python c1b_bench.py bits <lm>       # per-token code lengths of every test sentence in every arm
    python c1b_bench.py collect         # summary.json with the pre-stated criteria -> $RUN_DIR/out
"""
from __future__ import annotations

import bz2
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "c1_llm_sentence_codec"))
import c1_bench as c1  # noqa: E402
from c1_bench import AC_OVERHEAD, CKPT, LOG2E, OUT, README12, TINY, jdump, jload, slug  # noqa: E402

HEADER1 = c1.CONTEXTS["prompt"]  # C1's one-line prompt
HEADER = "Example sentences from an English language-learning corpus:\n"
SHOTS = (8, 32) if TINY else (8, 32, 128)
DRAWS = 1 if TINY else 3
BASE_SHOT = 32                      # context that the nn and pref arms extend
NN_BITS = (8, 0) if TINY else (8, 12, 0)   # codebook = first 2^B corpus sentences; 0 = the whole corpus
NN_M = 2 if TINY else 4             # candidates the encoder scores per codebook
PREF_T = (2, 3)                     # tokens decoded before the decoder retrieves
PREF_K = 8                          # retrieved sentences
TOK_BUDGET = int(os.environ.get("C1B_TOK_BUDGET", "32000"))
EMBED = "sentence-transformers/all-MiniLM-L6-v2"   # the gist codec's retriever
REF_TOK = "Qwen/Qwen2.5-0.5B"       # the ladder shares one tokenizer; it defines the pref split


# ----------------------------------------------------------------------------- data

def load_corpus():
    src = c1.DATA / "eng_sentences.tsv.bz2"
    with bz2.open(src, "rt", encoding="utf-8") as f:
        lines = [line.rstrip("\n").split("\t")[-1] for line in f]
    banned = {s.lower() for s in README12}
    lines = sorted({s for s in lines if 3 <= len(s.split()) <= 25 and s.lower() not in banned})
    random.Random(0).shuffle(lines)
    return lines[:50_000]


def cmd_data():
    c1.cmd_data()
    path = CKPT / "aux.json"
    if path.exists():
        return
    from transformers import AutoModel, AutoTokenizer

    corpus = load_corpus()
    tests = [t["text"] for t in c1.tests()]
    low = {s.lower() for s in corpus}
    assert not any(t.lower() in low for t in tests), "test sentence inside the corpus"
    draws = {f"{k}_{d}": random.Random(1000 * k + d).sample(range(len(corpus)), k) for k in SHOTS for d in range(DRAWS)}
    # charged retrieval: top-M by cosine inside each codebook
    etok, enc = AutoTokenizer.from_pretrained(EMBED), AutoModel.from_pretrained(EMBED).to(c1.DEV).eval()

    @torch.no_grad()
    def embed(texts, bs=512):  # mean pooling + L2 norm, as the sentence-transformers pipeline of this model
        out = []
        for i in range(0, len(texts), bs):
            b = etok(texts[i:i + bs], padding=True, truncation=True, max_length=128, return_tensors="pt").to(c1.DEV)
            m = b["attention_mask"][..., None].float()
            out.append(torch.nn.functional.normalize((enc(**b).last_hidden_state * m).sum(1) / m.sum(1), dim=-1))
        return torch.cat(out)

    ec, et = embed(corpus), embed(tests)
    del enc
    nn = {}
    for b in NN_BITS:
        size = len(corpus) if b == 0 else min(2 ** b, len(corpus))
        nn[str(b)] = dict(size=size, top=(et @ ec[:size].T).topk(NN_M, dim=1).indices.cpu().tolist())
    # free retrieval: corpus sentences that start with the first t tokens of the test sentence
    tok = AutoTokenizer.from_pretrained(REF_TOK)
    pref = {}
    for t in PREF_T:
        rows = []
        for s in tests:
            ids = tok(s + "\n", add_special_tokens=False)["input_ids"]
            head = tok.decode(ids[:t]) if len(ids) > t else None
            rows.append([i for i, c in enumerate(corpus) if c.startswith(head)][:PREF_K] if head else [])
        pref[str(t)] = rows
    jdump(dict(corpus=corpus, draws=draws, nn=nn, pref=pref), path)
    print(f"aux: corpus {len(corpus)}, tests {len(tests)}, "
          f"pref hit rate {[float(np.mean([bool(r) for r in pref[str(t)]])) for t in PREF_T]}")


# ----------------------------------------------------------------------------- code lengths

@torch.no_grad()
def token_bits(tok, model, contexts, texts):
    """Per-token code length (bits) of `text + '\\n'` after start token + its context string."""
    start = c1.start_ids(tok)
    cache, seqs, nlen = {}, [], []
    for ctx, t in zip(contexts, texts):
        if ctx not in cache:
            cache[ctx] = start + tok(ctx, add_special_tokens=False)["input_ids"]
        ids = tok(t + "\n", add_special_tokens=False)["input_ids"]
        seqs.append(cache[ctx] + ids)
        nlen.append(len(ids))
    out = [None] * len(texts)
    order = sorted(range(len(texts)), key=lambda i: len(seqs[i]))
    pad = tok.pad_token_id if tok.pad_token_id is not None else start[0]
    b = 0
    while b < len(order):
        e = b + 1
        while e < len(order) and (e + 1 - b) * len(seqs[order[e]]) <= TOK_BUDGET:
            e += 1
        idx = order[b:e]
        L = max(len(seqs[i]) for i in idx)
        x = torch.full((len(idx), L), pad, dtype=torch.long)
        m = torch.zeros((len(idx), L), dtype=torch.long)
        for r, i in enumerate(idx):
            x[r, :len(seqs[i])] = torch.tensor(seqs[i])
            m[r, :len(seqs[i])] = 1
        x, m = x.to(model.device), m.to(model.device)
        h = model.model(input_ids=x, attention_mask=m).last_hidden_state
        # the head is applied to the target positions only (the contexts are long)
        rows = torch.cat([torch.full((nlen[i],), r) for r, i in enumerate(idx)])
        cols = torch.cat([torch.arange(len(seqs[i]) - 1 - nlen[i], len(seqs[i]) - 1) for i in idx])
        logp = model.lm_head(h[rows.to(h.device), cols.to(h.device)]).float().log_softmax(-1)
        tgt = torch.cat([torch.tensor(seqs[i][-nlen[i]:]) for i in idx]).to(logp.device)
        bits = (-logp.gather(-1, tgt[:, None])[:, 0] * LOG2E).cpu().tolist()
        p = 0
        for i in idx:
            out[i] = bits[p:p + nlen[i]]
            p += nlen[i]
        b = e
    return out


def shot_ctx(corpus, ids, extra=()):
    return HEADER + "".join(corpus[i] + "\n" for i in list(ids) + list(extra))


def cmd_bits(name):
    path = CKPT / f"bits__{slug(name)}.json"
    res = jload(path) if path.exists() else {}
    aux = jload(CKPT / "aux.json")
    corpus, tests = aux["corpus"], [t["text"] for t in c1.tests()]
    base = aux["draws"][f"{BASE_SHOT}_0"]
    jobs = [("prompt", [HEADER1] * len(tests), tests)]
    for key, ids in aux["draws"].items():
        jobs.append((f"shot{key}", [shot_ctx(corpus, ids)] * len(tests), tests))
    for b, d in aux["nn"].items():
        for j in range(NN_M):  # candidate j of every sentence, neighbour placed last
            jobs.append((f"nn{b}_c{j}", [shot_ctx(corpus, base, [row[j]]) for row in d["top"]], tests))
    for t, rows in aux["pref"].items():
        jobs.append((f"pref{t}", [shot_ctx(corpus, base, row) for row in rows], tests))
    if all(a in res for a, _, _ in jobs):
        return
    tok, model = c1.load_lm(name)
    for arm, ctxs, txt in jobs:
        if arm in res:
            continue
        res[arm] = token_bits(tok, model, ctxs, txt)
        jdump(res, path)
        print(f"{slug(name)} {arm}: {np.mean([sum(r) for r in res[arm]]):.2f} bits", flush=True)


# ----------------------------------------------------------------------------- collect

def boot(v, n=2000, seed=0, q=(2.5, 97.5)):
    v = np.asarray(v, dtype=float)
    rng = np.random.default_rng(seed)
    m = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    lo, hi = np.percentile(m, q)
    return dict(mean=float(v.mean()), lo=float(lo), hi=float(hi), n=len(v))


def arm_totals(res, aux):
    """Per-sentence total bits (with coder overhead and any index cost) for every reported arm."""
    tot = lambda a: np.array([sum(r) for r in res[a]])  # noqa: E731
    out = {"prompt": tot("prompt")}
    for k in SHOTS:
        out[f"shot{k}"] = np.mean([tot(f"shot{k}_{d}") for d in range(DRAWS)], axis=0)
    base = tot(f"shot{BASE_SHOT}_0")
    out["base"] = base
    for b, d in aux["nn"].items():
        cost = math.log2(d["size"])
        cand = np.stack([tot(f"nn{b}_c{j}") for j in range(NN_M)])
        out[f"nn{b}_top1"] = cand[0] + cost               # nearest neighbour by embedding, no search
        out[f"nn{b}"] = cand.min(0) + cost              # best of M; the index names the sentence directly
        out[f"nn{b}_free"] = cand.min(0)                  # the same without the index cost (ceiling)
        out[f"nn{b}_opt"] = np.minimum(base, cand.min(0) + cost) + 1.0   # one flag bit: send an index or not
    for t in aux["pref"]:
        t_ = int(t)
        out[f"pref{t}"] = np.array([sum(a[:t_]) + sum(p[t_:]) if hit else sum(a)
                                    for a, p, hit in zip(res[f"shot{BASE_SHOT}_0"], res[f"pref{t}"], aux["pref"][t])])
    return {k: v + AC_OVERHEAD for k, v in out.items()}


def cmd_collect():
    aux = jload(CKPT / "aux.json")
    tests = c1.tests()
    core = np.array([t["group"] != "extra" for t in tests])
    models = sorted(p.stem.split("__")[1] for p in CKPT.glob("bits__*.json"))
    T = {m: arm_totals(jload(CKPT / f"bits__{m}.json"), aux) for m in models}
    summ = dict(n=len(tests), n_core=int(core.sum()), models=models, rates={}, rates_core={}, diffs={}, criteria={},
                pref_hit={t: float(np.mean([bool(r) for r in rows])) for t, rows in aux["pref"].items()})
    for m in models:
        summ["rates"][m] = {a: boot(v) for a, v in T[m].items()}
        summ["rates_core"][m] = {a: boot(v[core]) for a, v in T[m].items()}
        d = {}
        for a in T[m]:
            if a not in ("prompt", "base"):
                d[f"{a}-prompt"] = boot(T[m][a] - T[m]["prompt"])
                d[f"{a}-base"] = boot(T[m][a] - T[m]["base"])
        summ["diffs"][m] = d
    big = [m for m in models if "7B" in m]
    small = [m for m in models if "0.5B" in m]
    top = f"shot{SHOTS[-1]}"
    if big and small:
        d = boot(T[small[0]][top] - T[big[0]]["prompt"])
        summ["criteria"]["X1"] = dict(diff=d, pass_=d["hi"] <= 0,
                                      what=f"{small[0]} {top} minus {big[0]} prompt, CI upper <= 0")
    ref = big[0] if big else models[-1]
    nb = len(aux["nn"])
    per = {b: boot(T[ref][f"nn{b}"] - T[ref]["base"], q=(2.5 / nb, 100 - 2.5 / nb)) for b in aux["nn"]}
    summ["criteria"]["X2"] = dict(model=ref, per_codebook=per, pass_=any(v["hi"] < 0 for v in per.values()),
                                  what="charged neighbour minus the same context without it, Bonferroni CI below 0")
    d = boot(T[ref]["pref3"] - T[ref]["base"])
    summ["criteria"]["X3"] = dict(model=ref, diff=d, pass_=d["mean"] <= -1.0 and d["hi"] < 0,
                                  what="pref3 minus the same context without retrieval, gain >= 1 bit, CI below 0")
    summ["criteria"]["X4"] = dict(ladder={m: summ["rates"][m][top]["mean"] for m in models},
                                  ladder_prompt={m: summ["rates"][m]["prompt"]["mean"] for m in models},
                                  what=f"descriptive: rate under {top} and under prompt along the ladder")
    jdump(summ, OUT / "summary.json")
    for m in models:
        print(m, {a: round(v["mean"], 2) for a, v in summ["rates"][m].items()})
    print({k: v.get("pass_") for k, v in summ["criteria"].items()})


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "data":
        cmd_data()
    elif cmd == "bits":
        cmd_bits(sys.argv[2])
    elif cmd == "collect":
        cmd_collect()
    else:
        raise SystemExit(__doc__)
