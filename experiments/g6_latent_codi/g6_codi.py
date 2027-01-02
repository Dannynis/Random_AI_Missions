"""G6: latent reasoning as the token floor of line G. Does reasoning in a few continuous thought vectors cross the
accuracy wall that every text format hit between 30 and 60 reasoning tokens (G1 to G5)?

CODI-style self-distillation (Shen et al. 2025, arXiv 2502.21074), re-implemented on Qwen2.5-Instruct with LoRA.
One shared model plays two roles on each training item:
  teacher   prompt -> equation CoT -> "The answer is:" -> answer          (cross-entropy on CoT + answer)
  student   prompt -> <bot> -> K continuous thoughts -> <eot> "The answer is:" -> answer   (cross-entropy on answer)
A continuous thought is the last-layer hidden state of the previous position passed through a small trainable MLP
projection and fed back as the next input embedding. The student's hidden states at the last token of
"The answer is:" are pulled toward the (detached) teacher's at every layer with an L1 loss normalised by the
teacher's standard deviation: loss = CE_teacher + CE_student + GAMMA * distill.

Arms on the same training items (GSM8k-Aug equation CoT, subsampled), 3 seeds per size:
  codi     the above, K = 6 thoughts
  eqs      teacher only: explicit equation-CoT SFT (the text-format reference on the same data)
  direct   answer-only SFT (no reasoning), the floor the latents must beat
Evaluation: greedy on the full GSM8K test set. Reasoning length: K latent vectors for codi, median generated reasoning
tokens for eqs, 0 for direct.

Subcommands (state under $RUN_DIR; resumable after preemption):
  data | sweep <model> | collect
"""
import json
import math
import os
import random
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "g2_notation_sft"))
import g2_sft as g2  # noqa: E402  (LoRA, json helpers; imports g1 for model loading, GSM8K test set and parser)

g1 = g2.g1
CK, OUT = g2.CK, g2.OUT
TINY = os.environ.get("G6_TINY") == "1"
DATA = os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "lab_data", "g6",
                    "gsm8k_aug", "gsm8k_aug_train.json")
N_TRAIN = 512 if TINY else int(os.environ.get("G6_NTRAIN", "40000"))
N_TEST = 48 if TINY else (int(os.environ["G6_NTEST"]) if os.environ.get("G6_NTEST") else None)
ARMS = os.environ.get("G6_ARMS", "codi eqs direct").split()
SEEDS = [0] if TINY else [int(s) for s in os.environ.get("G6_SEEDS", "0 1 2").split()]
K_LAT = int(os.environ.get("G6_K", "6"))
GAMMA = float(os.environ.get("G6_GAMMA", "20"))
BATCH = 16
MICRO = int(os.environ.get("G6_MICRO", "16"))
LR = float(os.environ.get("G6_LR", "4e-4"))
EPOCHS = 1
SAVE_EVERY = 100
g2.RANK, g2.ALPHA = 64, 64
SYSTEM = "Solve the maths problem. The answer is a single number."
MARK = "The answer is:"
BOT, EOT = "<|box_start|>", "<|box_end|>"       # existing Qwen2.5 special tokens, unused in text
MAXNEW = {"codi": 16, "eqs": 160, "direct": 16}

# ---------------------------------------------------------------- data


def cot_lines(cot):
    return "\n".join(e.strip() for e in re.findall(r"<<([^<>]*)>>", cot))


def cmd_data():
    p = os.path.join(CK, "train.json")
    if os.path.exists(p):
        return
    d = json.load(open(DATA))
    rows = [{"id": f"aug{i}", "q": q.strip(), "cot": cot_lines(c), "ans": a.strip().replace(",", "")}
            for i, (q, c, a) in enumerate(zip(d["question"], d["cot"], d["answer"]))]
    rows = [r for r in rows if r["cot"] and re.fullmatch(r"-?[\d.]+", r["ans"])]
    random.Random(0).shuffle(rows)
    train = rows[:N_TRAIN]
    test = g1.load_gsm8k()
    if N_TEST:
        test = test[:N_TEST]
    g2.jdump(train, p)
    g2.jdump(test, os.path.join(CK, "test.json"))
    print(f"train {len(train)} of {len(rows)} usable GSM8k-Aug items; test {len(test)}")

# ---------------------------------------------------------------- encoding


class Enc:
    def __init__(self, tok):
        self.t = tok
        self.bot, self.eot = tok.convert_tokens_to_ids(BOT), tok.convert_tokens_to_ids(EOT)
        self.end = tok.convert_tokens_to_ids("<|im_end|>")
        self.mark = tok(MARK, add_special_tokens=False)["input_ids"]

    def prompt(self, q):
        s = self.t.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}],
                                       tokenize=False, add_generation_prompt=True)
        return self.t(s, add_special_tokens=False)["input_ids"]

    def ans(self, a):
        return self.t(" " + a, add_special_tokens=False)["input_ids"] + [self.end]

    def teacher(self, r, with_cot=True):
        """ids, index where the loss starts, index of the last MARK token."""
        p = self.prompt(r["q"])
        body = self.t(r["cot"] + "\n", add_special_tokens=False)["input_ids"] if with_cot else []
        ids = p + body + self.mark + self.ans(r["ans"])
        return ids, len(p), len(p) + len(body) + len(self.mark) - 1

# ---------------------------------------------------------------- model pieces


def make_proj(d, device):
    import torch
    return torch.nn.Sequential(torch.nn.Linear(d, d), torch.nn.GELU(), torch.nn.Linear(d, d),
                               torch.nn.LayerNorm(d)).to(device=device, dtype=torch.float32)


def reset_proj(proj, seed):
    import torch
    torch.manual_seed(10_000 + seed)
    for m in proj:
        if hasattr(m, "reset_parameters"):
            m.reset_parameters()


def left_pad(seqs, pad):
    import torch
    L = max(len(s) for s in seqs)
    x = torch.full((len(seqs), L), pad, dtype=torch.long)
    m = torch.zeros_like(x)
    for i, s in enumerate(seqs):
        x[i, L - len(s):] = torch.tensor(s)
        m[i, L - len(s):] = 1
    return x, m


def latent_rollout(model, proj, prefix_ids, prefix_mask, k):
    """Embeddings of [prefix; z_1..z_k] and the mask. Each z_j is computed from a full forward over everything before
    it (no KV cache, so gradient checkpointing stays usable); prefixes are left-padded so latents are contiguous."""
    import torch
    emb = model.get_input_embeddings()
    x = emb(prefix_ids)
    m = prefix_mask
    for _ in range(k):
        pos = (m.cumsum(-1) - 1).clamp(min=0)
        h = model.model(inputs_embeds=x, attention_mask=m, position_ids=pos).last_hidden_state[:, -1]
        z = proj(h.float()).to(x.dtype)
        x = torch.cat([x, z[:, None]], 1)
        m = torch.cat([m, torch.ones_like(m[:, :1])], 1)
    return x, m


def student_forward(model, proj, enc, rows, k):
    """Student CE on the answer and all-layer hidden states at the last MARK token."""
    import torch
    emb = model.get_input_embeddings()
    pre, pm = left_pad([enc.prompt(r["q"]) + [enc.bot] for r in rows], enc.t.pad_token_id)
    pre, pm = pre.cuda(), pm.cuda()
    x, m = latent_rollout(model, proj, pre, pm, k)
    suf = [[enc.eot] + enc.mark + enc.ans(r["ans"]) for r in rows]
    S = max(len(s) for s in suf)
    sid = torch.full((len(rows), S), enc.t.pad_token_id, dtype=torch.long)
    sm = torch.zeros_like(sid)
    lab = torch.full_like(sid, -100)
    for i, s in enumerate(suf):
        sid[i, :len(s)] = torch.tensor(s)
        sm[i, :len(s)] = 1
        lab[i, len(enc.mark) + 1:len(s)] = torch.tensor(s[len(enc.mark) + 1:])
    x = torch.cat([x, emb(sid.cuda())], 1)
    m = torch.cat([m, sm.cuda()], 1)
    pos = (m.cumsum(-1) - 1).clamp(min=0)
    out = model(inputs_embeds=x, attention_mask=m, position_ids=pos, output_hidden_states=True)
    P = x.shape[1] - S
    logits = out.logits[:, P - 1:-1]                       # predicts suffix tokens
    ce = torch.nn.functional.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), lab.cuda().reshape(-1),
                                           ignore_index=-100, reduction="sum")
    n = int((lab != -100).sum())
    mark_pos = P + len(enc.mark)                           # suffix = eot + mark..., last mark token index
    hs = torch.stack([h[:, mark_pos] for h in out.hidden_states[1:]], 1)   # B x layers x d
    return ce, n, hs


def teacher_forward(model, enc, rows, with_cot=True):
    import torch
    T = [enc.teacher(r, with_cot) for r in rows]
    L = max(len(t[0]) for t in T)
    x = torch.full((len(rows), L), enc.t.pad_token_id, dtype=torch.long)
    m = torch.zeros_like(x)
    lab = torch.full_like(x, -100)
    for i, (ids, s0, _) in enumerate(T):
        x[i, :len(ids)] = torch.tensor(ids)
        m[i, :len(ids)] = 1
        lab[i, s0:len(ids)] = torch.tensor(ids[s0:])
    out = model(input_ids=x.cuda(), attention_mask=m.cuda(), output_hidden_states=True)
    logits = out.logits[:, :-1]
    ce = torch.nn.functional.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                                           lab[:, 1:].cuda().reshape(-1), ignore_index=-100, reduction="sum")
    n = int((lab[:, 1:] != -100).sum())
    idx = torch.tensor([t[2] for t in T], device=x.device).cuda()
    hs = torch.stack([h[torch.arange(len(rows)), idx] for h in out.hidden_states[1:]], 1)
    return ce, n, hs

# ---------------------------------------------------------------- train


def tag(model_name, arm, seed):
    return f"{model_name.split('/')[-1]}__{arm}__s{seed}"


def train(enc, model, params, proj, model_name, arm, seed):
    import torch
    t = tag(model_name, arm, seed)
    final = os.path.join(CK, f"lora__{t}.pt")
    if os.path.exists(final):
        sd = torch.load(final, map_location="cpu")
        model.load_state_dict(sd["lora"], strict=False)
        proj.load_state_dict(sd["proj"])
        return
    stp = os.path.join(CK, f"state__{t}.json")
    st = g2.jload(stp) if os.path.exists(stp) else {"step": 0, "losses": []}
    g2.reset_lora(params, seed)
    reset_proj(proj, seed)
    data = g2.jload(os.path.join(CK, "train.json"))
    order = list(range(len(data)))
    random.Random(1000 * seed).shuffle(order)
    batches = [order[i:i + BATCH] for i in range(0, len(order), BATCH)]
    total, warm = len(batches), max(1, len(batches) // 20)
    trainable = list(params.values()) + (list(proj.parameters()) if arm == "codi" else [])
    opt = torch.optim.AdamW(trainable, lr=LR, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    if st["step"]:
        sd = torch.load(os.path.join(CK, f"part__{t}.pt"), map_location="cpu")
        model.load_state_dict(sd["lora"], strict=False)
        proj.load_state_dict(sd["proj"])
        o = torch.load(os.path.join(CK, f"opt__{t}.pt"), map_location="cpu", weights_only=False)
        opt.load_state_dict(o["opt"]), sched.load_state_dict(o["sched"])
        print(f"{t}: resume at step {st['step']}/{total}", flush=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train()
    t0, run = time.time(), []
    for s in range(st["step"], total):
        rows = [data[i] for i in batches[s]]
        parts = {"t": 0.0, "s": 0.0, "d": 0.0}
        for c0 in range(0, len(rows), MICRO):
            sub = rows[c0:c0 + MICRO]
            w = len(sub) / len(rows)
            if arm == "direct":
                ce, n, _ = teacher_forward(model, enc, sub, with_cot=False)
                loss = ce / n * w
                parts["t"] += loss.item()
            elif arm == "eqs":
                ce, n, _ = teacher_forward(model, enc, sub)
                loss = ce / n * w
                parts["t"] += loss.item()
            else:
                ce_t, n_t, h_t = teacher_forward(model, enc, sub)
                ce_s, n_s, h_s = student_forward(model, proj, enc, sub, K_LAT)
                h_t = h_t.detach().float()
                dist = ((h_s.float() - h_t).abs().mean(-1) / h_t.std(-1).clamp(min=1e-4)).mean()
                lt, ls, ld = ce_t / n_t * w, ce_s / n_s * w, GAMMA * dist * w
                loss = lt + ls + ld
                parts["t"] += lt.item()
                parts["s"] += ls.item()
                parts["d"] += ld.item()
            loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 2.0)
        opt.step(), sched.step(), opt.zero_grad(set_to_none=True)
        run.append(parts)
        if (s + 1) % SAVE_EVERY == 0 or s + 1 == total:
            st["step"] = s + 1
            st["losses"].append({k: float(sum(r[k] for r in run) / len(run)) for k in parts})
            run = []
            torch.save({"lora": {n: p.detach().cpu() for n, p in params.items()}, "proj": proj.state_dict()},
                       os.path.join(CK, f"part__{t}.pt"))
            torch.save({"opt": opt.state_dict(), "sched": sched.state_dict()}, os.path.join(CK, f"opt__{t}.pt"))
            g2.jdump(st, stp)
            print(f"{t}: step {s + 1}/{total} loss {st['losses'][-1]} {time.time() - t0:.0f}s", flush=True)
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    model.eval()
    torch.save({"lora": {n: p.detach().cpu() for n, p in params.items()}, "proj": proj.state_dict()}, final)
    for f in (f"part__{t}.pt", f"opt__{t}.pt"):
        p = os.path.join(CK, f)
        if os.path.exists(p):
            os.remove(p)

# ---------------------------------------------------------------- evaluate


def last_number(text):
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return nums[0].replace(",", "").rstrip(".") if nums else ""


def same_value(pred, gold):
    try:
        return abs(float(pred) - float(gold)) < 1e-6
    except ValueError:
        return False


def evaluate(enc, model, proj, model_name, arm, seed):
    import torch
    path = os.path.join(CK, f"eval__{tag(model_name, arm, seed)}.jsonl")
    items = g2.jload(os.path.join(CK, "test.json"))
    done = {json.loads(ln)["id"] for ln in open(path)} if os.path.exists(path) else set()
    todo = [it for it in items if it["id"] not in done]
    if not todo:
        return
    model.eval()
    T = enc.t
    bs = 16 if "14B" in model_name else 32 if "7B" in model_name else 64
    emb = model.get_input_embeddings()
    with open(path, "a") as fh:
        for b in range(0, len(todo), bs):
            chunk = todo[b:b + bs]
            with torch.no_grad():
                if arm == "codi":
                    pre, pm = left_pad([enc.prompt(it["q"]) + [enc.bot] for it in chunk], T.pad_token_id)
                    x, m = latent_rollout(model, proj, pre.cuda(), pm.cuda(), K_LAT)
                    tail = torch.tensor([enc.eot] + enc.mark, device=x.device)[None].expand(len(chunk), -1)
                    x = torch.cat([x, emb(tail)], 1)
                    m = torch.cat([m, torch.ones_like(tail)], 1)
                    g = model.generate(inputs_embeds=x, attention_mask=m, max_new_tokens=MAXNEW[arm],
                                       do_sample=False, temperature=None, top_p=None, top_k=None,
                                       pad_token_id=T.pad_token_id)
                    gen = [g[i].tolist() for i in range(len(chunk))]
                else:
                    pre, pm = left_pad([enc.prompt(it["q"]) for it in chunk], T.pad_token_id)
                    g = model.generate(input_ids=pre.cuda(), attention_mask=pm.cuda(), max_new_tokens=MAXNEW[arm],
                                       do_sample=False, temperature=None, top_p=None, top_k=None,
                                       pad_token_id=T.pad_token_id)
                    gen = [g[i, pre.shape[1]:].tolist() for i in range(len(chunk))]
            for it, ids in zip(chunk, gen):
                n = next((k for k, t in enumerate(ids) if t in (enc.end, T.eos_token_id, T.pad_token_id)), len(ids))
                text = T.decode(ids[:n], skip_special_tokens=True)
                if arm == "codi":
                    ans_txt, rtok = text, K_LAT
                else:
                    cut = text.rfind(MARK)
                    ans_txt = text[cut + len(MARK):] if cut >= 0 else ""
                    rtok = len(T(text[:cut], add_special_tokens=False)["input_ids"]) if cut > 0 else 0
                pred = last_number(ans_txt)
                gold = g1.norm_gold("gsm8k", it["gold"])
                fh.write(json.dumps({"id": it["id"], "pred": pred, "gold": gold, "correct": int(same_value(pred, gold)),
                                     "fmt": int(arm == "codi" or cut >= 0), "rtok": rtok, "gtok": n,
                                     "trunc": int(n >= MAXNEW[arm]),
                                     "text": text if (TINY or b == 0) else None}) + "\n")
            fh.flush()


def cmd_sweep(model_name):
    tok, model = g1.get_model(model_name)
    tok.padding_side = "left"
    enc = Enc(tok)
    params = g2.add_lora(model)
    proj = make_proj(model.config.hidden_size, model.device)
    print(f"{model_name}: {sum(p.numel() for p in params.values()) / 1e6:.1f} M LoRA + "
          f"{sum(p.numel() for p in proj.parameters()) / 1e6:.1f} M projection parameters", flush=True)
    for seed in SEEDS:
        for arm in ARMS:
            t0 = time.time()
            train(enc, model, params, proj, model_name, arm, seed)
            evaluate(enc, model, proj, model_name, arm, seed)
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
            "acc": sum(r["correct"] for r in R) / len(R), "acc_ci": list(g1.boot_ci([r["correct"] for r in R])),
            "rtok_median": rt[len(rt) // 2], "fmt": sum(r["fmt"] for r in R) / len(R),
            "trunc": sum(r["trunc"] for r in R) / len(R)}
        sp = os.path.join(CK, f"state__{model}__{arm}__{seed}.json")
        if os.path.exists(sp):
            rows[f"{model}|{arm}|{seed}"]["train_loss"] = g2.jload(sp)["losses"]
    g2.jdump(rows, os.path.join(OUT, "metrics.json"))
    lines = ["| model | arm | seed | n | acc | 95% CI | median reasoning length | fmt | trunc |",
             "|---|---|---|---|---|---|---|---|---|"]
    for k, v in sorted(rows.items()):
        lines.append(f"| {v['model']} | {v['arm']} | {v['seed']} | {v['n']} | {100 * v['acc']:.1f} | "
                     f"[{100 * v['acc_ci'][0]:.1f}, {100 * v['acc_ci'][1]:.1f}] | {v['rtok_median']} | "
                     f"{v['fmt']:.2f} | {v['trunc']:.3f} |")
    open(os.path.join(OUT, "summary.md"), "w").write("\n".join(lines) + "\n")
    if not quiet:
        print("\n".join(lines))


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    {"data": cmd_data, "sweep": cmd_sweep, "collect": cmd_collect}[cmd](*a)
