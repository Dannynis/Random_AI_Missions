"""G5: does a model-written shorthand under a hard character budget fill the gap between equations and words?

G4 trained each model on its own verified chain of thought (CoT) in three rule-built views: full words (`v_nl`),
equation sentences (`v_lines`) and bare equations (`v_eqs`). Accuracy fell almost linearly as text was cut, and
no view beat prompting the base model to "be concise". G5 lets a model choose what to keep instead of a rule:
a fixed rewriter LLM rewrites each verified CoT into a shorthand under a hard character budget (40 % or 20 % of the
original). A rewrite is accepted only if it fits the budget, its last number equals the answer, and it contains every
intermediate result of the verified trace; the rewriter's greedy output is preferred, else the first valid sample.
Arms (same items in all three):
  s_nl   the verified CoT, unchanged (control)
  sh40   shorthand, at most 40 % of the CoT's characters
  sh20   shorthand, at most 20 % of the CoT's characters
Training, evaluation, tokens and bits are G2's code, unchanged (via G3/G4).

Subcommands (state under $RUN_DIR; resumable):
  data | gen <model> | build <model>   (G4: verified traces -> train__<model>.json)
  rewrite <model>                       shorthand candidates from the rewriter, per budget
  build5 <model>                        accepted rewrites -> train5__<model>.json
  sweep <model> | collect
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if os.environ.get("G5_TINY") == "1":
    os.environ["G4_TINY"] = "1"
sys.path.insert(0, os.path.join(HERE, "..", "g4_verified_steps"))
import g4_steps as g4  # noqa: E402

g1, g2, g3 = g4.g1, g4.g2, g4.g3
CK, OUT, TINY = g2.CK, g2.OUT, g2.TINY
ARMS = ["s_nl", "sh40", "sh20"]
BUDGETS = {"sh40": 0.40, "sh20": 0.20}
REWRITER = os.environ.get("G5_REWRITER", "Qwen/Qwen2.5-1.5B-Instruct" if TINY else "Qwen/Qwen2.5-7B-Instruct")
N_SAMPLES = 4          # greedy + 4 samples per item and budget; the shortest valid candidate is kept
MIN_CHARS = 24

RW_SYS = ("You compress worked solutions of maths word problems into a terse private shorthand that a solver can "
          "follow. Keep every quantity and every computation needed to reach the answer, in order. Drop restatements "
          "of the problem, explanations, units and politeness. Use symbols, abbreviations and arrows freely. "
          "The last number you write must be the final answer. Output only the shorthand.")
RW_EX_Q = ("Tom buys 3 packs of 12 pencils and gives away 10. How many pencils does he have left?")
RW_EX_SOL = ("First, find how many pencils Tom buys: 3 packs with 12 pencils each gives 3 * 12 = 36 pencils. "
             "Then he gives away 10, so he has 36 - 10 = 26 pencils left.")
RW_EX_OUT = {"sh40": "pencils 3*12=36\n36-10=26", "sh20": "3*12=36\n-10=26"}


def rw_path(m):
    return os.path.join(CK, f"rw__{g3.short(m)}.jsonl")


def train5_path(m):
    return os.path.join(CK, f"train5__{g3.short(m)}.json")


def reasoning_of(sol_nl):
    return sol_nl.rsplit("\nAnswer:", 1)[0].rstrip()


def budget_chars(text, frac):
    return max(MIN_CHARS, int(frac * len(text)))


def rw_messages(q, reasoning, n):
    ex_n = budget_chars(RW_EX_SOL, 0.4)
    return [{"role": "system", "content": RW_SYS},
            {"role": "user", "content": f"Problem: {RW_EX_Q}\nSolution: {RW_EX_SOL}\nAt most {ex_n} characters."},
            {"role": "assistant", "content": RW_EX_OUT["sh40"]},
            {"role": "user", "content": f"Problem: {q}\nSolution: {reasoning}\nAt most {n} characters."}]


def last_num(s):
    nums = re.findall(r"-?\d[\d,]*\.?\d*", s)
    return nums[-1].replace(",", "").rstrip(".") if nums else ""


def valid(cand, n, ans, values):
    """Fits the budget, ends at the answer, and keeps every intermediate result of the verified trace (so steps
    cannot be dropped: a first tiny test without this check collapsed to near answer-only rewrites)."""
    if not (0 < len(cand) <= n) or "Answer" in cand or not g4.same_num(last_num(cand) or "nan", ans):
        return False
    nums = [x.replace(",", "").rstrip(".") for x in re.findall(r"-?\d[\d,]*\.?\d*", cand)]
    return all(any(g4.same_num(x, v) or g4.same_num(x.lstrip("-"), v.lstrip("-")) for x in nums) for v in values)


def cmd_rewrite(model_name):
    import torch
    rows = g2.jload(g3.train_path(model_name))
    path = rw_path(model_name)
    done = {(json.loads(ln)["id"], json.loads(ln)["arm"]) for ln in open(path)} if os.path.exists(path) else set()
    jobs = [(r, a) for r in rows for a in BUDGETS if (r["id"], a) not in done]
    if not jobs:
        return
    tok, model = g1.get_model(REWRITER)
    tok.padding_side = "left"
    stops = {tok.eos_token_id, tok.pad_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    prompts = []
    for r, a in jobs:
        reas = reasoning_of(r["sol"]["v_nl"])
        prompts.append(tok.apply_chat_template(rw_messages(r["q"], reas, budget_chars(reas, BUDGETS[a])),
                                               tokenize=False, add_generation_prompt=True))
    order = sorted(range(len(jobs)), key=lambda i: len(prompts[i]))
    bs = 8 if TINY else 16
    torch.manual_seed(0)

    def dec(ids):
        ids = ids.tolist()
        k = next((j for j, t in enumerate(ids) if t in stops), len(ids))
        return tok.decode(ids[:k], skip_special_tokens=True).strip()

    with open(path, "a") as fh:
        for b in range(0, len(order), bs):
            idx = order[b:b + bs]
            enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to("cuda")
            P = enc["input_ids"].shape[1]
            with torch.no_grad():
                g = model.generate(**enc, max_new_tokens=200, do_sample=False, temperature=None, top_p=None,
                                   top_k=None, pad_token_id=tok.pad_token_id)
                s = model.generate(**enc, max_new_tokens=200, do_sample=True, temperature=0.7, top_p=0.95,
                                   num_return_sequences=N_SAMPLES, pad_token_id=tok.pad_token_id)
            for j, i in enumerate(idx):
                r, a = jobs[i]
                cands = [dec(g[j, P:])] + [dec(s[j * N_SAMPLES + k, P:]) for k in range(N_SAMPLES)]
                fh.write(json.dumps({"id": r["id"], "arm": a, "cands": cands}) + "\n")
            fh.flush()
            if b // bs % 50 == 0:
                print(f"rewrite {g3.short(model_name)}: {b + len(idx)}/{len(order)}", flush=True)


def cmd_build5(model_name):
    p = train5_path(model_name)
    if os.path.exists(p):
        return
    rows = g2.jload(g3.train_path(model_name))
    rw = {}
    for ln in open(rw_path(model_name)):
        x = json.loads(ln)
        rw[(x["id"], x["arm"])] = x["cands"]
    out, why = [], {a: {"greedy_valid": 0, "any_valid": 0, "over_budget": 0, "missing_step": 0} for a in BUDGETS}
    for r in rows:
        reas = reasoning_of(r["sol"]["v_nl"])
        ans = r["sol"]["v_nl"].rsplit("Answer: ", 1)[1].strip()
        sol = {"s_nl": r["sol"]["v_nl"]}
        values = [e.rsplit("=", 1)[1] for e in g3.extract_eqs(r["sol"]["v_nl"])]
        for a, frac in BUDGETS.items():
            n = budget_chars(reas, frac)
            cands = rw.get((r["id"], a), [])
            ok = [c for c in cands if valid(c, n, ans, values)]
            if cands and valid(cands[0], n, ans, values):
                why[a]["greedy_valid"] += 1
            if ok:
                why[a]["any_valid"] += 1
                sol[a] = ok[0] + f"\nAnswer: {ans}"          # greedy if valid, else the first valid sample
            elif cands:
                why[a]["over_budget" if all(len(c) > n for c in cands) else "missing_step"] += 1
        if all(a in sol for a in BUDGETS):
            out.append({"id": r["id"], "q": r["q"], "sol": sol})
    g2.jdump(out, p)
    k = max(1, len(out))
    stats = {"verified": len(rows), "kept": len(out), "per_budget": why,
             "chars": {a: sum(len(x["sol"][a]) for x in out) / k for a in ARMS}}
    sp = os.path.join(OUT, "data_stats.json")
    allst = g2.jload(sp) if os.path.exists(sp) else {}
    allst[g3.short(model_name)] = stats
    g2.jdump(allst, sp)
    print(f"build5 {g3.short(model_name)}: {json.dumps(stats)}", flush=True)
    for x in out[:4]:
        print("----\n" + "\n  =>\n".join(x["sol"][a] for a in ARMS), flush=True)


def cmd_sweep(model_name):
    tp = train5_path(model_name)
    real_jload = g2.jload
    g2.jload = lambda p: real_jload(tp if os.path.basename(p) == "train.json" else p)
    g2.target_text = lambda arm, sol: sol[arm]
    g2.ARMS = ARMS
    g2.MAXNEW.update({"s_nl": 400, "sh40": 200, "sh20": 160})
    g2.cmd_sweep(model_name)


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    {"data": g2.cmd_data, "gen": g3.cmd_gen, "build": g4.cmd_build, "rewrite": cmd_rewrite, "build5": cmd_build5,
     "sweep": cmd_sweep, "collect": g2.cmd_collect}[cmd](*a)
