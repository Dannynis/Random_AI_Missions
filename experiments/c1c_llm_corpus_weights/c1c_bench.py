"""C1c: should the shared corpus live in the coder's weights or in its context?

C1b found that a shared 50k-sentence corpus is worth about 8 bits per sentence to an LLM coder as free in-context
examples, and nothing as a charged index. C1c puts the same corpus into the weights instead (a LoRA fine-tune, shared
by both sides in advance like the corpus itself) and compares, at every model size, with and without context.

Subcommands (resumable: every step writes into $RUN_DIR/ckpt and is skipped if present):
    python c1c_bench.py data                 # C1's test set + C1b's corpus and context draws + a dev slice
    python c1c_bench.py train <lm> <seed>    # LoRA fine-tune on the corpus, per-epoch checkpoint, dev-selected epoch
    python c1c_bench.py bits <lm> [seeds]    # per-token code lengths: base and tuned coders, 4 contexts
    python c1c_bench.py collect              # summary.json with the pre-stated criteria -> $RUN_DIR/out
"""
from __future__ import annotations

import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "c1_llm_sentence_codec"))
sys.path.insert(0, str(HERE.parent / "c1b_llm_context_codec"))
import c1_bench as c1  # noqa: E402
import c1b_bench as c1b  # noqa: E402
from c1_bench import AC_OVERHEAD, CKPT, OUT, TINY, jdump, jload, slug  # noqa: E402

HEADER = c1b.HEADER
TOP = max(c1b.SHOTS)                 # 128 (32 in the tiny run)
CTX_SHOTS = (32, TOP) if TOP != 32 else (32,)
RANK = int(os.environ.get("C1C_RANK", "16"))
ALPHA = 2 * RANK
EPOCHS = 1 if TINY else int(os.environ.get("C1C_EPOCHS", "3"))
LR = float(os.environ.get("C1C_LR", "2e-4"))
GROUP = 32                           # corpus sentences per training sequence
BATCH = int(os.environ.get("C1C_BATCH", "8"))
N_TRAIN = 2048 if TINY else None     # tiny run: a slice of the corpus
N_DEV = 64 if TINY else 1000
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


# ----------------------------------------------------------------------------- data

def cmd_data():
    c1b.cmd_data()
    path = CKPT / "dev.json"
    if path.exists():
        return
    import bz2
    src = c1.DATA / "eng_sentences.tsv.bz2"
    with bz2.open(src, "rt", encoding="utf-8") as f:
        lines = [line.rstrip("\n").split("\t")[-1] for line in f]
    banned = {s.lower() for s in c1.README12}
    lines = sorted({s for s in lines if 3 <= len(s.split()) <= 25 and s.lower() not in banned})
    random.Random(0).shuffle(lines)          # the same shuffle as C1b's corpus (its first 50k)
    tests = {t["text"].lower() for t in c1.tests()}
    corpus = set(jload(CKPT / "aux.json")["corpus"])
    dev = [s for s in lines[50_000:] if s.lower() not in tests and s not in corpus][:N_DEV]
    jdump(dict(dev=dev), path)
    print(f"dev: {len(dev)} sentences")


# ----------------------------------------------------------------------------- LoRA

class LoRA(torch.nn.Module):
    def __init__(self, base: torch.nn.Linear, r: int, alpha: int):
        super().__init__()
        self.base = base
        self.A = torch.nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device))
        self.B = torch.nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))
        torch.nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.s = alpha / r

    def forward(self, x):
        return self.base(x) + ((x.float() @ self.A.T) @ self.B.T * self.s).to(x.dtype)


def add_lora(model):
    for p in model.parameters():
        p.requires_grad_(False)
    names = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and n.split(".")[-1] in TARGETS]
    for n in names:
        parent, attr = model.get_submodule(n.rsplit(".", 1)[0]), n.rsplit(".", 1)[1]
        setattr(parent, attr, LoRA(getattr(parent, attr), RANK, ALPHA))
    return {n: p for n, p in model.named_parameters() if p.requires_grad}


def lora_state(model):
    return {n: p.detach().cpu() for n, p in model.named_parameters() if n.endswith(".A") or n.endswith(".B")}


def load_tuned(name, seed):
    tok, model = c1.load_lm(name)
    add_lora(model)
    st = jload(CKPT / f"train__{slug(name)}__s{seed}.json")
    sd = torch.load(CKPT / f"lora__{slug(name)}__s{seed}__e{st['best_epoch']}.pt", map_location="cpu")
    missing = model.load_state_dict(sd, strict=False)
    assert not [k for k in missing.unexpected_keys], missing.unexpected_keys
    return tok, model.eval()


# ----------------------------------------------------------------------------- train

def train_seqs(tok, corpus, epoch, seed):
    order = list(range(len(corpus)))
    random.Random(10_000 * seed + epoch).shuffle(order)
    start = c1.start_ids(tok)
    seqs = []
    for i in range(0, len(order) - GROUP + 1, GROUP):
        text = HEADER + "".join(corpus[j] + "\n" for j in order[i:i + GROUP])
        seqs.append(start + tok(text, add_special_tokens=False)["input_ids"])
    return seqs


def dev_bits(tok, model, dev):
    model.eval()
    with torch.no_grad():
        r = c1b.token_bits(tok, model, [HEADER] * len(dev), dev)
    return float(np.mean([sum(x) for x in r]))


def cmd_train(name, seed):
    seed = int(seed)
    stat_path = CKPT / f"train__{slug(name)}__s{seed}.json"
    st = jload(stat_path) if stat_path.exists() else dict(epochs_done=0, dev=[], steps=0, losses=[])
    if st["epochs_done"] >= EPOCHS and "best_epoch" in st:
        return
    corpus = jload(CKPT / "aux.json")["corpus"]
    if N_TRAIN:
        corpus = corpus[:N_TRAIN]
    dev = jload(CKPT / "dev.json")["dev"]
    torch.manual_seed(seed)
    tok, model = c1.load_lm(name)
    params = add_lora(model)
    n_lora = sum(p.numel() for p in params.values())
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    opt = torch.optim.AdamW(params.values(), lr=LR, weight_decay=0.0)
    steps_per_epoch = math.ceil((len(corpus) // GROUP) / BATCH)
    total = steps_per_epoch * EPOCHS
    warm = max(1, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    if st["epochs_done"]:
        e = st["epochs_done"] - 1
        model.load_state_dict(torch.load(CKPT / f"lora__{slug(name)}__s{seed}__e{e}.pt", map_location="cpu"), strict=False)
        o = torch.load(CKPT / f"opt__{slug(name)}__s{seed}.pt", map_location="cpu", weights_only=False)
        opt.load_state_dict(o["opt"]), sched.load_state_dict(o["sched"])
    if not st["dev"]:
        st["dev"].append(dict(epoch=-1, bits=dev_bits(tok, model, dev)))   # untuned reference
        print(f"{slug(name)} s{seed} dev bits before tuning: {st['dev'][0]['bits']:.2f}", flush=True)
    pad = tok.pad_token_id if tok.pad_token_id is not None else c1.start_ids(tok)[0]
    for epoch in range(st["epochs_done"], EPOCHS):
        model.train()
        seqs = train_seqs(tok, corpus, epoch, seed)
        run = []
        for b in range(0, len(seqs), BATCH):
            chunk = seqs[b:b + BATCH]
            L = max(map(len, chunk))
            x = torch.full((len(chunk), L), pad, dtype=torch.long)
            m = torch.zeros_like(x)
            for r, s in enumerate(chunk):
                x[r, :len(s)], m[r, :len(s)] = torch.tensor(s), 1
            x, m = x.to(model.device), m.to(model.device)
            lab = x.masked_fill(m == 0, -100)
            loss = model(input_ids=x, attention_mask=m, labels=lab).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params.values(), 1.0)
            opt.step(), sched.step(), opt.zero_grad(set_to_none=True)
            run.append(loss.item())
            st["steps"] += 1
        st["losses"].append(float(np.mean(run)))
        torch.save(lora_state(model), CKPT / f"lora__{slug(name)}__s{seed}__e{epoch}.pt")
        torch.save(dict(opt=opt.state_dict(), sched=sched.state_dict()), CKPT / f"opt__{slug(name)}__s{seed}.pt")
        st["dev"].append(dict(epoch=epoch, bits=dev_bits(tok, model, dev)))
        st["epochs_done"] = epoch + 1
        st["n_lora"] = n_lora
        jdump(st, stat_path)
        print(f"{slug(name)} s{seed} epoch {epoch}: train loss {st['losses'][-1]:.3f} nats/token, "
              f"dev {st['dev'][-1]['bits']:.2f} bits/sentence", flush=True)
    tuned = [d for d in st["dev"] if d["epoch"] >= 0]
    st["best_epoch"] = min(tuned, key=lambda d: d["bits"])["epoch"]
    jdump(st, stat_path)
    for e in range(EPOCHS):   # keep only the selected adapter
        if e != st["best_epoch"]:
            (CKPT / f"lora__{slug(name)}__s{seed}__e{e}.pt").unlink(missing_ok=True)
    (CKPT / f"opt__{slug(name)}__s{seed}.pt").unlink(missing_ok=True)


# ----------------------------------------------------------------------------- code lengths

def contexts(aux, n):
    corpus = aux["corpus"]
    out = {"prompt": [c1b.HEADER1] * n, "header": [HEADER] * n}
    for k in CTX_SHOTS:
        out[f"shot{k}"] = [c1b.shot_ctx(corpus, aux["draws"][f"{k}_0"])] * n
    return out


def score(tag, tok, model, aux, tests):
    path = CKPT / f"bits__{tag}.json"
    res = jload(path) if path.exists() else {}
    for arm, ctxs in contexts(aux, len(tests)).items():
        if arm in res:
            continue
        res[arm] = c1b.token_bits(tok, model, ctxs, tests)
        jdump(res, path)
        print(f"{tag} {arm}: {np.mean([sum(r) for r in res[arm]]):.2f} bits", flush=True)


def cmd_bits(name, seeds):
    aux = jload(CKPT / "aux.json")
    tests = [t["text"] for t in c1.tests()]
    arms = set(contexts(aux, 1))
    done = lambda tag: (CKPT / f"bits__{tag}.json").exists() and arms <= set(jload(CKPT / f"bits__{tag}.json"))  # noqa: E731
    if not done(f"base__{slug(name)}"):
        tok, model = c1.load_lm(name)
        score(f"base__{slug(name)}", tok, model, aux, tests)
        del model
        torch.cuda.empty_cache()
    for s in seeds:
        tag = f"tuned__{slug(name)}__s{s}"
        if not done(tag):
            tok, model = load_tuned(name, s)
            score(tag, tok, model, aux, tests)
            del model
            torch.cuda.empty_cache()


# ----------------------------------------------------------------------------- collect

boot = c1b.boot


def boot_diff_of_gaps(a, b, n=2000, seed=0):
    """Paired bootstrap of mean(a) - mean(b) where a, b are per-sentence vectors."""
    return boot(np.asarray(a) - np.asarray(b), n=n, seed=seed)


def cmd_collect():
    tests = c1.tests()
    core = np.array([t["group"] != "extra" for t in tests])
    tot = lambda r, a: np.array([sum(x) for x in r[a]]) + AC_OVERHEAD  # noqa: E731
    models = sorted({p.stem.split("__")[2] for p in CKPT.glob("bits__base__*.json")})
    top = f"shot{TOP}"
    summ = dict(n=len(tests), n_core=int(core.sum()), models=models, rates={}, rates_core={}, diffs={}, train={},
                per_seed={}, criteria={})
    T = {}
    for m in models:
        base = jload(CKPT / f"bits__base__{m}.json")
        seeds = sorted(int(p.stem.split("__s")[-1]) for p in CKPT.glob(f"bits__tuned__{m}__s*.json"))
        tuned = [jload(CKPT / f"bits__tuned__{m}__s{s}.json") for s in seeds]
        arms = list(base)
        t = {f"base_{a}": tot(base, a) for a in arms}
        for a in arms:
            if tuned:
                t[f"tuned_{a}"] = np.mean([tot(r, a) for r in tuned], axis=0)   # mean over fine-tuning seeds
        T[m] = t
        summ["rates"][m] = {k: boot(v) for k, v in t.items()}
        summ["rates_core"][m] = {k: boot(v[core]) for k, v in t.items()}
        summ["per_seed"][m] = {s: {a: float(tot(r, a).mean()) for a in arms} for s, r in zip(seeds, tuned)}
        summ["train"][m] = {s: jload(CKPT / f"train__{m}__s{s}.json") for s in seeds}
        if tuned:
            d = {"tuned_header-base_top": boot(t["tuned_header"] - t[f"base_{top}"]),
                 "tuned_top-tuned_header": boot(t[f"tuned_{top}"] - t["tuned_header"]),
                 "tuned_top-base_top": boot(t[f"tuned_{top}"] - t[f"base_{top}"]),
                 "tuned_prompt-base_prompt": boot(t["tuned_prompt"] - t["base_prompt"]),
                 "tuned_header-base_header": boot(t["tuned_header"] - t["base_header"])}
            summ["diffs"][m] = d
    big = next((m for m in models if m.endswith("7B") and "tuned_header" in T[m]), None)
    small = next((m for m in models if m.endswith("0.5B") and "tuned_header" in T[m]), None)
    if big:
        d = summ["diffs"][big]["tuned_header-base_top"]
        seeds_ok = all(v["header"] < summ["rates"][big][f"base_{top}"]["mean"] for v in summ["per_seed"][big].values())
        summ["criteria"]["W1"] = dict(model=big, diff=d, every_seed=seeds_ok, pass_=d["hi"] < 0 and seeds_ok,
                                      what=f"tuned + header minus base + {top}: CI below 0 and every seed cheaper")
        t = T[big]
        ref = "tuned_header" if t["tuned_header"].mean() <= t[f"base_{top}"].mean() else f"base_{top}"
        d = boot(t[f"tuned_{top}"] - t[ref])
        summ["criteria"]["W2"] = dict(model=big, against=ref, diff=d, pass_=d["mean"] <= -1.0 and d["hi"] < 0,
                                      what=f"tuned + {top} minus the better of tuned + header and base + {top}: "
                                           f">= 1 bit cheaper, CI below 0")
    if big and small:
        g_tuned = T[small]["tuned_header"] - T[big]["tuned_header"]
        g_base = T[small][f"base_{top}"] - T[big][f"base_{top}"]
        d = boot_diff_of_gaps(g_tuned, g_base)
        summ["criteria"]["W3"] = dict(gap_tuned=boot(g_tuned), gap_base=boot(g_base), diff=d, pass_=d["hi"] < 0,
                                      what=f"0.5B-7B gap under tuned + header minus the gap under base + {top}: CI below 0")
    summ["criteria"]["W4"] = dict(
        ladder={m: {k: summ["rates"][m][k]["mean"] for k in summ["rates"][m]} for m in models},
        what="descriptive: every arm along the ladder, adapter size, selected epoch")
    jdump(summ, OUT / "summary.json")
    for m in models:
        print(m, {a: round(v["mean"], 2) for a, v in summ["rates"][m].items()})
    print({k: v.get("pass_") for k, v in summ["criteria"].items()})


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "data":
        cmd_data()
    elif cmd == "train":
        cmd_train(sys.argv[2], sys.argv[3])
    elif cmd == "bits":
        cmd_bits(sys.argv[2], [int(s) for s in sys.argv[3:]])
    elif cmd == "collect":
        cmd_collect()
    else:
        raise SystemExit(__doc__)
