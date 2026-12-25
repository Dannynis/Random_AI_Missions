"""C1d: how many bits does each tenfold of shared corpus buy a tuned LLM coder, and does more data close the size ladder?

C1c found that a LoRA fine-tune on the shared 50k-sentence corpus beats 128 in-context corpus sentences at every model
size, that context adds nothing on top of the tuned coder, and that the dev code length stops falling after one epoch:
50k sentences, not the training schedule, seems to limit what the weights can hold. C1d trains the same coders on
nested shared corpora of 5k, 50k, 500k and all ~2M filtered English Tatoeba sentences (the 50k corpus is C1c's).

Subcommands (resumable: every step writes into $RUN_DIR/ckpt and is skipped if present):
    python c1d_bench.py data                        # C1's test set, C1c's corpus and dev slice, the nested corpora
    python c1d_bench.py train <lm> <size> <seed>    # LoRA fine-tune, dev-checked 10 times, mid-run checkpoints
    python c1d_bench.py bits <lm>                   # code lengths: base (header, shot128) and every tuned adapter
    python c1d_bench.py collect                     # summary.json with the pre-stated criteria -> $RUN_DIR/out
"""
from __future__ import annotations

import bz2
import math
import os
import random
import re
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
for d in ("c1_llm_sentence_codec", "c1b_llm_context_codec", "c1c_llm_corpus_weights"):
    sys.path.insert(0, str(HERE.parent / d))
import c1_bench as c1  # noqa: E402
import c1b_bench as c1b  # noqa: E402
import c1c_bench as c1c  # noqa: E402
from c1_bench import AC_OVERHEAD, CKPT, OUT, TINY, jdump, jload, slug  # noqa: E402

HEADER = c1b.HEADER
TOP = max(c1b.SHOTS)
SIZES = (512, 2048) if TINY else (5_000, 50_000, 500_000, 0)      # 0 = every usable sentence
SEEN_CAP = 4096 if TINY else 500_000   # training sentences seen: min(3 N, max(N, cap)), so 1 epoch from 500k up
N_EVAL = 4 if TINY else 10             # dev checks per run (the best one is kept)
GROUP, BATCH, LR = c1c.GROUP, c1c.BATCH, c1c.LR


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()


# ----------------------------------------------------------------------------- data

def cmd_data():
    c1c.cmd_data()                       # tests.json, aux.json (C1b's 50k corpus + draws), dev.json
    path = CKPT / "corpus_full.json"
    if path.exists():
        return
    src = c1.DATA / "eng_sentences.tsv.bz2"
    with bz2.open(src, "rt", encoding="utf-8") as f:
        lines = [line.rstrip("\n").split("\t")[-1] for line in f]
    banned = {s.lower() for s in c1.README12}
    lines = sorted({s for s in lines if 3 <= len(s.split()) <= 25 and s.lower() not in banned})
    random.Random(0).shuffle(lines)      # the shuffle of C1 / C1b / C1c: the first 50k are their corpus
    base = jload(CKPT / "aux.json")["corpus"]
    assert lines[:len(base)] == base, "the nested corpora must start with C1c's corpus"
    held = {norm(t["text"]) for t in c1.tests()} | {norm(s) for s in jload(CKPT / "dev.json")["dev"]}
    seen = {norm(s) for s in base}
    extra = []
    for s in lines[len(base):]:
        k = norm(s)
        if k in held or k in seen:      # no test or dev sentence, even up to case and punctuation
            continue
        seen.add(k)
        extra.append(s)
    full = base + extra
    if TINY:
        full = full[:max(SIZES)]
    jdump(dict(corpus=full, n_base=len(base)), path)
    print(f"corpus: {len(full)} sentences ({len(base)} from C1c + {len(extra)} new)")


def corpus_of(size):
    full = jload(CKPT / "corpus_full.json")["corpus"]
    return full if size == 0 else full[:size]


def seen_for(n):
    return min(3 * n, max(n, SEEN_CAP))


# ----------------------------------------------------------------------------- train

def tag(name, size, seed):
    return f"{slug(name)}__n{size}__s{seed}"


def cmd_train(name, size, seed):
    size, seed = int(size), int(seed)
    t = tag(name, size, seed)
    stat_path = CKPT / f"train__{t}.json"
    st = jload(stat_path) if stat_path.exists() else dict(step=0, dev=[], losses=[])
    if st.get("finished"):
        return
    corpus = corpus_of(size)
    dev = jload(CKPT / "dev.json")["dev"]
    n_seq = len(corpus) // GROUP
    total = math.ceil(math.ceil(seen_for(len(corpus)) / GROUP) / BATCH)
    evals = sorted({max(1, round(total * (i + 1) / N_EVAL)) for i in range(N_EVAL)})
    torch.manual_seed(seed)
    tok, model = c1.load_lm(name)
    params = c1c.add_lora(model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    opt = torch.optim.AdamW(params.values(), lr=LR, weight_decay=0.0)
    warm = max(1, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    last = CKPT / f"last__{t}.pt"
    if st["step"] and last.exists():
        o = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(o["lora"], strict=False)
        opt.load_state_dict(o["opt"]), sched.load_state_dict(o["sched"])
        print(f"{t}: resumed at step {st['step']}/{total}", flush=True)
    else:
        st = dict(step=0, dev=[], losses=[])
    if not st["dev"]:
        st["dev"].append(dict(step=0, bits=c1c.dev_bits(tok, model, dev)))
        print(f"{t}: dev bits before tuning {st['dev'][0]['bits']:.2f}", flush=True)
    st.update(n_corpus=len(corpus), total_steps=total, n_lora=sum(p.numel() for p in params.values()))
    pad = tok.pad_token_id if tok.pad_token_id is not None else c1.start_ids(tok)[0]
    cache = {}

    def seq(g):                          # global training sequence g -> (epoch, position)
        e = g // n_seq
        if e not in cache:
            cache.clear()
            cache[e] = c1c.train_seqs(tok, corpus, e, seed)
        return cache[e][g % n_seq]

    run = []
    model.train()
    while st["step"] < total:
        s = st["step"]
        chunk = [seq(g) for g in range(s * BATCH, (s + 1) * BATCH)]
        L = max(map(len, chunk))
        x = torch.full((len(chunk), L), pad, dtype=torch.long)
        m = torch.zeros_like(x)
        for r, q in enumerate(chunk):
            x[r, :len(q)], m[r, :len(q)] = torch.tensor(q), 1
        x, m = x.to(model.device), m.to(model.device)
        loss = model(input_ids=x, attention_mask=m, labels=x.masked_fill(m == 0, -100)).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params.values(), 1.0)
        opt.step(), sched.step(), opt.zero_grad(set_to_none=True)
        run.append(loss.item())
        st["step"] = s + 1
        if st["step"] in evals:
            bits = c1c.dev_bits(tok, model, dev)
            model.train()
            best = min([d["bits"] for d in st["dev"][1:]], default=math.inf)
            st["dev"].append(dict(step=st["step"], bits=bits, seen=st["step"] * BATCH * GROUP))
            st["losses"].append(float(np.mean(run)))
            run = []
            if bits < best:
                torch.save(c1c.lora_state(model), CKPT / f"lora__{t}.pt")
                st["best_step"] = st["step"]
            torch.save(dict(lora=c1c.lora_state(model), opt=opt.state_dict(), sched=sched.state_dict()), last)
            jdump(st, stat_path)
            print(f"{t}: step {st['step']}/{total} loss {st['losses'][-1]:.3f} nats/token, dev {bits:.2f} bits",
                  flush=True)
    st["finished"] = True
    jdump(st, stat_path)
    last.unlink(missing_ok=True)


# ----------------------------------------------------------------------------- code lengths

def load_tuned(name, t):
    tok, model = c1.load_lm(name)
    c1c.add_lora(model)
    sd = torch.load(CKPT / f"lora__{t}.pt", map_location="cpu")
    res = model.load_state_dict(sd, strict=False)
    assert not res.unexpected_keys, res.unexpected_keys
    return tok, model.eval()


def cmd_bits(name):
    tests = [t["text"] for t in c1.tests()]
    path = CKPT / f"bits__base__{slug(name)}.json"
    res = jload(path) if path.exists() else {}
    if not {"header", f"shot{TOP}"} <= set(res):
        aux = jload(CKPT / "aux.json")
        tok, model = c1.load_lm(name)
        ctx = {"header": HEADER, f"shot{TOP}": c1b.shot_ctx(aux["corpus"], aux["draws"][f"{TOP}_0"])}
        for arm, c in ctx.items():
            if arm not in res:
                res[arm] = c1b.token_bits(tok, model, [c] * len(tests), tests)
                jdump(res, path)
                print(f"base {slug(name)} {arm}: {np.mean([sum(r) for r in res[arm]]):.2f} bits", flush=True)
        del model
        torch.cuda.empty_cache()
    for st_path in sorted(CKPT.glob(f"train__{slug(name)}__n*.json")):
        t = st_path.stem[len("train__"):]
        out = CKPT / f"bits__tuned__{t}.json"
        if out.exists() or not jload(st_path).get("finished"):
            continue
        tok, model = load_tuned(name, t)
        r = c1b.token_bits(tok, model, [HEADER] * len(tests), tests)
        jdump(dict(header=r), out)
        print(f"tuned {t} header: {np.mean([sum(x) for x in r]):.2f} bits", flush=True)
        del model
        torch.cuda.empty_cache()


# ----------------------------------------------------------------------------- collect

boot = c1b.boot


def cmd_collect():
    tests = c1.tests()
    tot = lambda r: np.array([sum(x) for x in r]) + AC_OVERHEAD  # noqa: E731
    n_full = len(jload(CKPT / "corpus_full.json")["corpus"])
    rows = {}
    for p in CKPT.glob("bits__tuned__*.json"):
        m, n, s = p.stem[len("bits__tuned__"):].split("__")
        rows.setdefault(m, {}).setdefault(int(n[1:]), {})[int(s[1:])] = tot(jload(p)["header"])
    models = sorted(rows, key=lambda m: float(m.split("-")[-1].rstrip("B")))
    summ = dict(n=len(tests), n_full_corpus=n_full, sizes=list(SIZES), models=models, base={}, tuned={},
                per_seed={}, train={}, slopes={}, criteria={})
    mean_of = {}
    for m in models:
        b = jload(CKPT / f"bits__base__{m}.json")
        summ["base"][m] = {a: boot(tot(v)) for a, v in b.items()}
        summ["tuned"][m], summ["per_seed"][m], mean_of[m] = {}, {}, {}
        for n, by_seed in sorted(rows[m].items()):
            v = np.mean(list(by_seed.values()), axis=0)       # mean over fine-tuning seeds, per sentence
            mean_of[m][n] = v
            summ["tuned"][m][n] = boot(v)
            summ["per_seed"][m][n] = {s: float(x.mean()) for s, x in by_seed.items()}
        summ["train"][m] = {p.stem[len("train__"):]: {k: jload(p).get(k) for k in
                                                       ("n_corpus", "total_steps", "best_step", "dev", "n_lora")}
                            for p in CKPT.glob(f"train__{m}__n*.json")}
        ns = [n for n in mean_of[m]]
        if len(ns) >= 2:
            x = np.log10([n_full if n == 0 else n for n in ns])
            y = np.array([mean_of[m][n].mean() for n in ns])
            summ["slopes"][m] = dict(bits_per_decade=float(np.polyfit(x, y, 1)[0]), x=x.tolist(), y=y.tolist())
    a, b_, full = (SIZES[1], SIZES[2], SIZES[3]) if not TINY else (SIZES[0], SIZES[1], None)
    big = next((m for m in models if m.endswith("7B")), None) or (models[-1] if TINY and models else None)
    small = next((m for m in models if m.endswith("0.5B")), None)
    if big and {a, b_} <= set(mean_of[big]):
        d = boot(mean_of[big][b_] - mean_of[big][a])
        every = all(summ["per_seed"][big][b_][s] < summ["tuned"][big][a]["mean"] for s in summ["per_seed"][big][b_])
        summ["criteria"]["S1"] = dict(model=big, diff=d, every_seed=every,
                                      pass_=d["mean"] <= -1.0 and d["hi"] < 0 and every,
                                      what=f"tuned + header at N={b_} minus at N={a}: >= 1 bit cheaper, CI below 0, "
                                           f"every seed")
    if big and small and big != small and all({a, b_} <= set(mean_of[m]) for m in (big, small)):
        g_a = mean_of[small][a] - mean_of[big][a]
        g_b = mean_of[small][b_] - mean_of[big][b_]
        d = boot(g_b - g_a)
        summ["criteria"]["S2"] = dict(gap_at_a=boot(g_a), gap_at_b=boot(g_b), diff=d, pass_=d["hi"] < 0,
                                      what=f"0.5B-7B gap under tuned + header at N={b_} minus at N={a}: CI below 0")
    if big and full is not None and {b_, full} <= set(mean_of[big]):
        d = boot(mean_of[big][full] - mean_of[big][b_])
        summ["criteria"]["S3"] = dict(model=big, diff=d, pass_=d["mean"] <= -0.5 and d["hi"] < 0,
                                      what=f"tuned + header on the full corpus minus N={b_}: >= 0.5 bit cheaper, "
                                           f"CI below 0 (one seed on the full corpus)")
    summ["criteria"]["S4"] = dict(what="descriptive: rate against log corpus size per model, slopes, selected steps",
                                  curve={m: {str(n): summ["tuned"][m][n]["mean"] for n in summ["tuned"][m]}
                                         for m in models})
    jdump(summ, OUT / "summary.json")
    for m in models:
        print(m, {n: round(v["mean"], 2) for n, v in summ["tuned"][m].items()},
              "base", {k: round(v["mean"], 2) for k, v in summ["base"][m].items()})
    print({k: v.get("pass_") for k, v in summ["criteria"].items()})


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "data":
        cmd_data()
    elif cmd == "train":
        cmd_train(*sys.argv[2:5])
    elif cmd == "bits":
        cmd_bits(sys.argv[2])
    elif cmd == "collect":
        cmd_collect()
    else:
        raise SystemExit(__doc__)
