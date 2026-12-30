"""G4: is the gap between a model's own CoT and its equations caused by noisy extraction or by the words?

G3 fine-tuned each model on its own correct CoT kept in words (`own_nl`, within 1.3 points of prompted CoT at 3B and
7B) or reduced to the equations found in it (`own_eqs`, 18 to 30 points lower). 14 % of the `own_eqs` training targets
contained a false equation and about 20 % did not end at the answer. G4 rebuilds the targets on a VERIFIED subset only
(every extracted equation is arithmetically true and the last one equals the answer) and adds a middle format:
  v_nl     the model's own CoT, unchanged (control on the verified subset)
  v_lines  only the sentences of that CoT that contain an equation, each with the sentence just before it
           (what is computed, then the computation); everything else (restatements, checks, summaries) dropped
  v_eqs    only the verified equations, one per line (as G3's own_eqs)
All three arms use the same items. Training, evaluation, tokens and bits are G2's code, unchanged.

Subcommands (state under $RUN_DIR; resumable):
  data | gen <model> | build <model> | sweep <model> | collect
`gen` reuses G3's code; run.sh can copy G3's generations in from $G4_GEN_DIR to skip it.
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if os.environ.get("G4_TINY") == "1":
    os.environ["G3_TINY"] = "1"
sys.path.insert(0, os.path.join(HERE, "..", "g3_selfdistill_notation"))
import g3_sd as g3  # noqa: E402

g1, g2 = g3.g1, g3.g2
CK, OUT, TINY = g2.CK, g2.OUT, g2.TINY
ARMS = ["v_nl", "v_lines", "v_eqs"]
_ARITH = re.compile(r"^[\d.+\-*/^%()]+$")


def eq_true(e):
    """True / False for an extracted 'lhs=value' equation; None if it cannot be evaluated safely."""
    lhs, rhs = e.rsplit("=", 1)
    if not _ARITH.match(lhs):
        return None
    try:
        v = eval(lhs.replace("^", "**").replace("%", "/100"), {"__builtins__": {}}, {})  # digits and operators only
        r = float(rhs)
    except Exception:
        return None
    return abs(v - r) <= 1e-2 * max(1.0, abs(r))


def same_num(a, b):
    try:
        return abs(float(a) - float(b)) <= 1e-6 * max(1.0, abs(float(b)))
    except ValueError:
        return False


def segments(reasoning):
    """Lines, then sentences; a display-math block \\[ ... \\] becomes one segment."""
    t = re.sub(r"\\\[\s*(.*?)\s*\\\]", lambda m: "\\[ " + " ".join(m.group(1).split()) + " \\]", reasoning, flags=re.S)
    out = []
    for line in t.split("\n"):
        out += [s for s in re.split(r"(?<=[.!?:])\s+(?=[A-Z\\])", line.strip()) if s.strip()]
    return out


def lines_view(reasoning):
    seg = segments(reasoning)
    keep = set()
    for i, s in enumerate(seg):
        if g3.extract_eqs(s):
            keep.add(i)
            if i > 0:
                keep.add(i - 1)
    return "\n".join(seg[i] for i in sorted(keep))


def cmd_build(model_name):
    p = g3.train_path(model_name)
    if os.path.exists(p):
        return
    items = {it["id"]: it for it in g2.jload(os.path.join(CK, "train.json"))}
    gens = [json.loads(ln) for ln in open(g3.gen_path(model_name))]
    rows, why = [], {"correct_clean": 0, "no_eq": 0, "false_eq": 0, "last_not_answer": 0}
    for r in gens:
        if not r["correct"] or not r["fmt"] or r["ntok"] >= g3.GEN_MAX:
            continue
        why["correct_clean"] += 1
        eqs = g3.extract_eqs(r["text"])
        if not eqs:
            why["no_eq"] += 1
            continue
        if not all(eq_true(e) for e in eqs):
            why["false_eq"] += 1
            continue
        if not same_num(eqs[-1].rsplit("=", 1)[1], r["pred"]):
            why["last_not_answer"] += 1
            continue
        ans = r["pred"]
        reasoning = r["text"][:g1.reasoning_span(r["text"])].rstrip()
        lv = lines_view(reasoning)
        rows.append({"id": r["id"], "q": items[r["id"]]["q"],
                     "sol": {"v_nl": f"{reasoning}\nAnswer: {ans}", "v_lines": f"{lv}\nAnswer: {ans}",
                             "v_eqs": "\n".join(eqs) + f"\nAnswer: {ans}"}})
    g2.jdump(rows, p)
    n = max(1, len(rows))
    stats = dict(why, generated=len(gens), kept=len(rows),
                 chars={a: sum(len(r["sol"][a]) for r in rows) / n for a in ARMS})
    sp = os.path.join(OUT, "data_stats.json")
    allst = g2.jload(sp) if os.path.exists(sp) else {}
    allst[g3.short(model_name)] = stats
    g2.jdump(allst, sp)
    print(f"build {g3.short(model_name)}: {stats}", flush=True)
    for r in rows[:3]:
        print("----\n" + "\n  =>\n".join(r["sol"][a] for a in ARMS), flush=True)


def cmd_sweep(model_name):
    tp = g3.train_path(model_name)
    real_jload = g2.jload
    g2.jload = lambda p: real_jload(tp if os.path.basename(p) == "train.json" else p)
    g2.target_text = lambda arm, sol: sol[arm]
    g2.ARMS = ARMS
    g2.MAXNEW.update({"v_nl": 400, "v_lines": 300, "v_eqs": 200})
    g2.cmd_sweep(model_name)


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    {"data": g2.cmd_data, "gen": g3.cmd_gen, "build": cmd_build, "sweep": cmd_sweep,
     "collect": g2.cmd_collect}[cmd](*a)
