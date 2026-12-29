"""G3: fine-tune each model on its OWN correct chain of thought, kept in words or reduced to its equations.

G2 found that equation-only gold traces are as good as word gold traces, but that fine-tuning on GSM8K's gold
rationales drops every model 18 to 21 points below its own prompted CoT. G3 replaces the gold data by the model's own
greedy CoT on the same training questions (only the ones it got right), in two formats:
  own_nl   the model's own CoT text, then "Answer: N"
  own_eqs  only the arithmetic equations found in that same CoT, one per line, then "Answer: N"
Both arms use the same items (correct AND at least one equation extracted). Training, evaluation, tokens and bits are
G2's code, unchanged.

Subcommands (state under $RUN_DIR; resumable):
  data              GSM8K train/test (G2's item set)
  gen <model>       greedy CoT with G1's CoT prompt on every training question (resumable shard)
  build <model>     own_nl / own_eqs targets for that model
  sweep <model>     3 seeds x 2 arms: LoRA train then evaluate (G2 code)
  collect           out/metrics.json, out/summary.md, out/data_stats.json
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if os.environ.get("G3_TINY") == "1":
    os.environ["G2_TINY"] = "1"
sys.path.insert(0, os.path.join(HERE, "..", "g1_prompted_notations"))
sys.path.insert(0, os.path.join(HERE, "..", "g2_notation_sft"))
import g1_bench as g1  # noqa: E402
import g2_sft as g2  # noqa: E402

CK, OUT, TINY = g2.CK, g2.OUT, g2.TINY
ARMS = ["own_nl", "own_eqs"]
GEN_MAX = 400


def short(m):
    return m.split("/")[-1]


def gen_path(m):
    return os.path.join(CK, f"gen__{short(m)}.jsonl")


def train_path(m):
    return os.path.join(CK, f"train__{short(m)}.json")

# ---------------------------------------------------------------- generation (base model, G1's CoT prompt)


def cmd_gen(model_name):
    import torch
    items = g2.jload(os.path.join(CK, "train.json"))
    path = gen_path(model_name)
    done = {json.loads(ln)["id"] for ln in open(path)} if os.path.exists(path) else set()
    todo = [it for it in items if it["id"] not in done]
    if not todo:
        return
    tok, model = g1.get_model(model_name)
    tok.padding_side = "left"
    prompts = [tok.apply_chat_template(g1.messages("gsm8k", "cot", it["q"]), tokenize=False,
                                       add_generation_prompt=True) for it in todo]
    order = sorted(range(len(todo)), key=lambda i: len(prompts[i]))
    bs = 24 if "14B" in model_name else 48 if "7B" in model_name else 64
    stops = {tok.eos_token_id, tok.pad_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    with open(path, "a") as fh:
        for b in range(0, len(order), bs):
            idx = order[b:b + bs]
            enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad():
                g = model.generate(**enc, max_new_tokens=GEN_MAX, do_sample=False, temperature=None, top_p=None,
                                   top_k=None, pad_token_id=tok.pad_token_id)
            P = enc["input_ids"].shape[1]
            for j, i in enumerate(idx):
                it = todo[i]
                ids = g[j, P:].tolist()
                n = next((k for k, t in enumerate(ids) if t in stops), len(ids))
                text = tok.decode(ids[:n], skip_special_tokens=True)
                pred, ok = g1.parse("gsm8k", text)
                gold = it["sol"].split("####")[-1].strip().replace(",", "")
                fh.write(json.dumps({"id": it["id"], "text": text, "pred": pred, "fmt": int(ok), "ntok": n,
                                     "correct": int(pred != "" and pred == g1.norm_gold("gsm8k", gold))}) + "\n")
            fh.flush()
            if b // bs % 20 == 0:
                print(f"gen {short(model_name)}: {b + len(idx)}/{len(order)}", flush=True)

# ---------------------------------------------------------------- equation extraction


_NUM = r"-?\$?\d[\d,]*(?:\.\d+)?"
_EQ = re.compile(rf"((?:{_NUM}|[\s()+\-*/^%]|\$)+?)\s*=\s*\$?\s*({_NUM})")


def _clean(t):
    t = t.replace("\\times", "*").replace("×", "*").replace("\\cdot", "*").replace("÷", "/").replace("\\div", "/")
    t = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1)/(\2)", t)
    t = re.sub(r"\\[()\[\]]|\\text\{[^{}]*\}|\\,|\\%|\\\$", " ", t)
    t = re.sub(r"(?<=\d)\s*x\s*(?=\$?\d)", "*", t)       # "4 x 12", "18 x $2"
    t = re.sub(r"(?<=\d)/\s*[A-Za-z]+", "", t)                # "$10/hour"
    t = re.sub(r"(\d)\s+[A-Za-z]+(?:\s+[A-Za-z]+)?(?=\s*[*/+\-=])", r"\1", t)  # "8 hours * 10", "5 apples = 5"
    return t


def extract_eqs(text):
    """Arithmetic equations 'lhs = value' with at least one operator in lhs, in order, de-duplicated."""
    body = _clean(text[:g1.reasoning_span(text)])
    out = []
    for lhs, rhs in _EQ.findall(body):
        lhs = re.sub(r"\s+", "", lhs.replace("$", "").replace(",", "")).strip("+-*/^ ")
        rhs = rhs.replace("$", "").replace(",", "")
        if not re.search(r"\d[+\-*/^%(]|\)[+\-*/^%]", lhs) or not re.search(r"\d", lhs):
            continue
        lhs = lhs.lstrip("(") if lhs.count("(") > lhs.count(")") else lhs
        e = f"{lhs}={rhs}"
        if e not in out:
            out.append(e)
    return out


def cmd_build(model_name):
    p = train_path(model_name)
    if os.path.exists(p):
        return
    items = {it["id"]: it for it in g2.jload(os.path.join(CK, "train.json"))}
    gens = [json.loads(ln) for ln in open(gen_path(model_name))]
    rows, n_corr = [], 0
    for r in gens:
        if not r["correct"] or not r["fmt"] or r["ntok"] >= GEN_MAX:
            continue
        n_corr += 1
        eqs = extract_eqs(r["text"])
        if not eqs:
            continue
        ans = r["pred"]
        reasoning = r["text"][:g1.reasoning_span(r["text"])].rstrip()
        rows.append({"id": r["id"], "q": items[r["id"]]["q"],
                     "sol": {"own_nl": f"{reasoning}\nAnswer: {ans}", "own_eqs": "\n".join(eqs) + f"\nAnswer: {ans}"}})
    g2.jdump(rows, p)
    stats = {"generated": len(gens), "correct_clean": n_corr, "kept": len(rows),
             "gen_acc": sum(r["correct"] for r in gens) / max(1, len(gens)),
             "eqs_per_item": sum(r["sol"]["own_eqs"].count("\n") for r in rows) / max(1, len(rows)),
             "last_eq_is_answer": sum(r["sol"]["own_eqs"].split("\n")[-2].split("=")[-1].rstrip("0").rstrip(".")
                                      == r["sol"]["own_eqs"].split("Answer: ")[-1].rstrip("0").rstrip(".")
                                      for r in rows) / max(1, len(rows))}
    sp = os.path.join(OUT, "data_stats.json")
    allst = g2.jload(sp) if os.path.exists(sp) else {}
    allst[short(model_name)] = stats
    g2.jdump(allst, sp)
    print(f"build {short(model_name)}: {stats}", flush=True)
    for r in rows[:3]:
        print("----\n" + r["sol"]["own_nl"] + "\n  =>\n" + r["sol"]["own_eqs"], flush=True)

# ---------------------------------------------------------------- train + eval with G2's code


def cmd_sweep(model_name):
    tp = train_path(model_name)
    real_jload = g2.jload
    g2.jload = lambda p: real_jload(tp if os.path.basename(p) == "train.json" else p)
    g2.target_text = lambda arm, sol: sol[arm]
    g2.ARMS = ARMS
    g2.MAXNEW.update({"own_nl": 400, "own_eqs": 200})
    g2.cmd_sweep(model_name)


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    {"data": g2.cmd_data, "gen": cmd_gen, "build": cmd_build, "sweep": cmd_sweep,
     "collect": g2.cmd_collect}[cmd](*a)
