"""G2: does fine-tuning on notation traces close the gap that prompting leaves (G1)?

Same GSM8K training items, three target formats, LoRA fine-tuning of Qwen2.5-Instruct at several sizes:
  nl      the gold rationale in words (calculator annotations removed), then "Answer: N"
  eqs     only the gold calculator equations, one per line, then "Answer: N"
  direct  "Answer: N" only
Evaluation: greedy on the GSM8K test set, with reasoning tokens and reasoning bits (self-information under the tuned
model), reusing G1's parser and bits code.

Subcommands (state under $RUN_DIR; resumable after preemption):
  data                    build train.json and test.json
  sweep <model>           for seed in 0..2, arm in (nl, eqs, direct): train (checkpointed) then evaluate
  collect                 summarise into out/metrics.json and out/summary.md
"""
import json
import math
import os
import random
import re
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "g1_prompted_notations"))
import g1_bench as g1  # noqa: E402  (parser, bits, data paths)

RUN = os.environ["RUN_DIR"]
CK = os.path.join(RUN, "ckpt")
OUT = os.path.join(RUN, "out")
TINY = os.environ.get("G2_TINY") == "1"
os.makedirs(CK, exist_ok=True)
os.makedirs(OUT, exist_ok=True)

ARMS = ["nl", "eqs", "direct"]
SEEDS = [0] if TINY else [int(s) for s in os.environ.get("G2_SEEDS", "0 1 2").split()]
EPOCHS = 1 if TINY else 2
BATCH = 16
MICRO = int(os.environ.get("G2_MICRO", "16"))  # micro-batch size; 14B needs 4 on a 48 GB GPU
RANK, ALPHA = 16, 32
LR = float(os.environ.get("G2_LR", "2e-4"))
SAVE_EVERY = 100
MAXNEW = {"nl": 400, "eqs": 200, "direct": 24}
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
SYSTEM = ("Solve the maths problem. End with a last line of the form \"Answer: <answer>\". "
          "The answer is a single number.")
ANN = re.compile(r"<<([^<>]*)>>")


def jload(p):
    return json.load(open(p))


def jdump(o, p):
    tmp = p + ".tmp"
    json.dump(o, open(tmp, "w"))
    os.replace(tmp, p)

# ---------------------------------------------------------------- data

def target_text(arm, sol):
    body, ans = sol.split("####")
    ans = ans.strip().replace(",", "")
    if arm == "direct":
        return f"Answer: {ans}"
    if arm == "eqs":
        eqs = [e.strip() for e in ANN.findall(body)]
        return "\n".join(eqs) + f"\nAnswer: {ans}"
    lines = [ANN.sub("", ln).strip() for ln in body.strip().splitlines()]
    return "\n".join(ln for ln in lines if ln) + f"\nAnswer: {ans}"


def cmd_data():
    p = os.path.join(CK, "train.json")
    if os.path.exists(p):
        return
    import pandas as pd
    df = pd.read_parquet(g1._find("train-00000-of-00001.parquet"))
    train = [{"id": f"tr{i}", "q": r["question"].strip(), "sol": r["answer"]}
             for i, r in df.iterrows() if ANN.search(r["answer"])]      # same items in every arm
    test = g1.load_gsm8k()
    if TINY:
        train, test = train[:256], test[:48]
    jdump(train, p)
    jdump(test, os.path.join(CK, "test.json"))
    print(f"train {len(train)} items (with at least one equation), test {len(test)}")

# ---------------------------------------------------------------- LoRA


def add_lora(model):
    import torch

    class _LoRA(torch.nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base
            self.A = torch.nn.Parameter(torch.empty(RANK, base.in_features, device=base.weight.device))
            self.B = torch.nn.Parameter(torch.zeros(base.out_features, RANK, device=base.weight.device))
            self.s = ALPHA / RANK

        def forward(self, x):
            return self.base(x) + ((x.float() @ self.A.T) @ self.B.T * self.s).to(x.dtype)

    for p in model.parameters():
        p.requires_grad_(False)
    names = [n for n, m in model.named_modules()
             if isinstance(m, torch.nn.Linear) and n.split(".")[-1] in TARGETS]
    for n in names:
        parent, attr = model.get_submodule(n.rsplit(".", 1)[0]), n.rsplit(".", 1)[1]
        setattr(parent, attr, _LoRA(getattr(parent, attr)))
    return {n: p for n, p in model.named_parameters() if p.requires_grad}


def reset_lora(params, seed):
    import torch
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in params.items():
            if n.endswith(".A"):
                bound = 1 / math.sqrt(p.shape[1])          # kaiming_uniform(a=sqrt(5)) bound
                p.copy_((torch.rand(p.shape, generator=g) * 2 - 1) * bound)
            else:
                p.zero_()

# ---------------------------------------------------------------- train


def tag(model_name, arm, seed):
    return f"{model_name.split('/')[-1]}__{arm}__s{seed}"


def encode(tok, arm, rows):
    out = []
    for r in rows:
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["q"]}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        full = tok.apply_chat_template(msgs + [{"role": "assistant", "content": target_text(arm, r["sol"])}],
                                       tokenize=False)
        assert full.startswith(prompt)
        ids = tok(full, add_special_tokens=False)["input_ids"]
        n_p = len(tok(prompt, add_special_tokens=False)["input_ids"])
        out.append((ids, n_p))
    return out


def train(tok, model, params, model_name, arm, seed):
    import torch
    t = tag(model_name, arm, seed)
    final = os.path.join(CK, f"lora__{t}.pt")
    if os.path.exists(final):
        model.load_state_dict(torch.load(final, map_location="cpu"), strict=False)
        return
    stp = os.path.join(CK, f"state__{t}.json")
    st = jload(stp) if os.path.exists(stp) else {"step": 0, "losses": []}
    reset_lora(params, seed)
    data = encode(tok, arm, jload(os.path.join(CK, "train.json")))
    order = []
    for e in range(EPOCHS):
        o = list(range(len(data)))
        random.Random(1000 * seed + e).shuffle(o)
        order += o
    batches = [order[i:i + BATCH] for i in range(0, len(order), BATCH)]
    total = len(batches)
    warm = max(1, total // 20)
    opt = torch.optim.AdamW(params.values(), lr=LR, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    if st["step"]:
        model.load_state_dict(torch.load(os.path.join(CK, f"part__{t}.pt"), map_location="cpu"), strict=False)
        o = torch.load(os.path.join(CK, f"opt__{t}.pt"), map_location="cpu", weights_only=False)
        opt.load_state_dict(o["opt"]), sched.load_state_dict(o["sched"])
        print(f"{t}: resume at step {st['step']}/{total}", flush=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train()
    pad = tok.pad_token_id
    t0, run = time.time(), []
    for s in range(st["step"], total):
        chunk = [data[i] for i in batches[s]]
        # Micro-batches with token-weighted accumulation: the same update as one batch of BATCH, in less memory.
        ntok = sum(len(ids) - n_p for ids, n_p in chunk)
        tot = 0.0
        for c0 in range(0, len(chunk), MICRO):
            sub = chunk[c0:c0 + MICRO]
            L = max(len(ids) for ids, _ in sub)
            x = torch.full((len(sub), L), pad, dtype=torch.long)
            m = torch.zeros_like(x)
            lab = torch.full_like(x, -100)
            for r, (ids, n_p) in enumerate(sub):
                x[r, :len(ids)] = torch.tensor(ids)
                m[r, :len(ids)] = 1
                lab[r, n_p:len(ids)] = torch.tensor(ids[n_p:])
            w = sum(len(ids) - n_p for ids, n_p in sub) / ntok
            loss = model(input_ids=x.cuda(), attention_mask=m.cuda(), labels=lab.cuda()).loss * w
            loss.backward()
            tot += loss.item()
        torch.nn.utils.clip_grad_norm_(params.values(), 1.0)
        opt.step(), sched.step(), opt.zero_grad(set_to_none=True)
        run.append(tot)
        if (s + 1) % SAVE_EVERY == 0 or s + 1 == total:
            st["step"] = s + 1
            st["losses"].append(float(sum(run) / len(run)))
            run = []
            torch.save({n: p.detach().cpu() for n, p in params.items()}, os.path.join(CK, f"part__{t}.pt"))
            torch.save({"opt": opt.state_dict(), "sched": sched.state_dict()}, os.path.join(CK, f"opt__{t}.pt"))
            jdump(st, stp)
            print(f"{t}: step {s + 1}/{total} loss {st['losses'][-1]:.3f} {time.time() - t0:.0f}s", flush=True)
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    model.eval()
    torch.save({n: p.detach().cpu() for n, p in params.items()}, final)
    for f in (f"part__{t}.pt", f"opt__{t}.pt"):
        p = os.path.join(CK, f)
        if os.path.exists(p):
            os.remove(p)

# ---------------------------------------------------------------- evaluate


def evaluate(tok, model, model_name, arm, seed):
    import torch
    path = os.path.join(CK, f"eval__{tag(model_name, arm, seed)}.jsonl")
    items = jload(os.path.join(CK, "test.json"))
    done = {json.loads(ln)["id"] for ln in open(path)} if os.path.exists(path) else set()
    todo = [it for it in items if it["id"] not in done]
    if not todo:
        return
    model.eval()
    tok.padding_side = "left"
    prompts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": it["q"]}],
                                       tokenize=False, add_generation_prompt=True) for it in todo]
    order = sorted(range(len(todo)), key=lambda i: len(prompts[i]))
    bs = 24 if "14B" in model_name else 48 if "7B" in model_name else 64
    maxnew = MAXNEW[arm]
    stops = {tok.eos_token_id, tok.pad_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    with open(path, "a") as fh:
        for b in range(0, len(order), bs):
            idx = order[b:b + bs]
            enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad():
                g = model.generate(**enc, max_new_tokens=maxnew, do_sample=False, temperature=None, top_p=None,
                                   top_k=None, return_dict_in_generate=True, pad_token_id=tok.pad_token_id)
            P = enc["input_ids"].shape[1]
            recs = []
            for j, i in enumerate(idx):
                it = todo[i]
                ids = g.sequences[j, P:].tolist()
                n = next((k for k, t in enumerate(ids) if t in stops), len(ids))
                text = tok.decode(ids[:n], skip_special_tokens=True)
                cut = g1.reasoning_span(text)
                rtok = min(n, len(tok(text[:cut].rstrip(), add_special_tokens=False)["input_ids"])) \
                    if text[:cut].strip() else 0
                pred, ok = g1.parse("gsm8k", text)
                recs.append({"id": it["id"], "pred": pred, "gold": it["gold"],
                             "correct": int(pred != "" and pred == g1.norm_gold("gsm8k", it["gold"])),
                             "fmt": int(ok), "rtok": rtok, "gtok": n, "trunc": int(n >= maxnew),
                             "text": text if (TINY or b == 0) else None})
            bits = g1.reasoning_bits(model, g.sequences, enc["attention_mask"], P, [r["rtok"] for r in recs])
            for r, v in zip(recs, bits):
                r["bits"] = round(v, 2)
                fh.write(json.dumps(r) + "\n")
            fh.flush()


def cmd_sweep(model_name):
    tok, model = g1.get_model(model_name)
    params = add_lora(model)
    print(f"{model_name}: {sum(p.numel() for p in params.values()) / 1e6:.1f} M LoRA parameters", flush=True)
    for seed in SEEDS:
        for arm in ARMS:
            t0 = time.time()
            tok.padding_side = "right"
            train(tok, model, params, model_name, arm, seed)
            evaluate(tok, model, model_name, arm, seed)
            print(f"{tag(model_name, arm, seed)} done in {time.time() - t0:.0f}s", flush=True)
            cmd_collect(quiet=True)

# ---------------------------------------------------------------- collect


def cmd_collect(quiet=False):
    import glob
    rows = {}
    for p in sorted(glob.glob(os.path.join(CK, "eval__*.jsonl"))):
        model, arm, seed = os.path.basename(p)[6:-6].split("__")
        R = [json.loads(ln) for ln in open(p)]
        if not R:
            continue
        rt = sorted(r["rtok"] for r in R)
        rows[f"{model}|{arm}|{seed}"] = {
            "model": model, "arm": arm, "seed": seed, "n": len(R),
            "acc": sum(r["correct"] for r in R) / len(R),
            "acc_ci": list(g1.boot_ci([r["correct"] for r in R])),
            "rtok_median": rt[len(rt) // 2], "rtok_mean": sum(rt) / len(rt),
            "bits_mean": sum(r["bits"] for r in R) / len(R),
            "fmt": sum(r["fmt"] for r in R) / len(R), "trunc": sum(r["trunc"] for r in R) / len(R)}
    for p in sorted(glob.glob(os.path.join(CK, "state__*.json"))):
        model, arm, seed = os.path.basename(p)[7:-5].split("__")
        k = f"{model}|{arm}|{seed}"
        if k in rows:
            rows[k]["train_loss"] = jload(p)["losses"]
    jdump(rows, os.path.join(OUT, "metrics.json"))
    lines = ["| model | arm | seed | n | acc | 95% CI | median rtok | mean bits | fmt | trunc |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in sorted(rows.items()):
        lines.append(f"| {v['model']} | {v['arm']} | {v['seed']} | {v['n']} | {100 * v['acc']:.1f} | "
                     f"[{100 * v['acc_ci'][0]:.1f}, {100 * v['acc_ci'][1]:.1f}] | {v['rtok_median']} | "
                     f"{v['bits_mean']:.1f} | {v['fmt']:.2f} | {v['trunc']:.3f} |")
    open(os.path.join(OUT, "summary.md"), "w").write("\n".join(lines) + "\n")
    if not quiet:
        print("\n".join(lines))


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    {"data": cmd_data, "sweep": cmd_sweep, "collect": cmd_collect}[cmd](*a)
