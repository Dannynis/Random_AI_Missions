"""Score E10 (AudioMAE backbone). Pass each summary as <mode>@<offset>=<path>.

usage: python e10_report.py frozen@0=<..> ft@0=<..> sp0@0=<..> sp3e1@0=<..> sp1@0=<..> frozen@100=<..> sp0@100=<..>
       sp3e1@100=<..> sp1@100=<..> [sp3e2@0=<..> sp2@0=<..> frozen@200=<..> ...]
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "e4_tfsed_cnn"))
from e4_report import paired, row, seeds  # noqa: E402

GAIN = 0.01      # R1 / R2: mode - frozen >= +0.01 weak IoU, mean, and > 0 on >= 4/5 seeds
DAMAGE = 0.03    # R0: frozen - ft >= 0.03 (unanchored fine-tuning damage replicates)
CAND = ("sp0", "sp3e1", "sp1")   # alpha = 1, 0.3, 0.1: the E9 plateau


def move(s, arm="gwrp995_gate"):
    v = [x.get("move") for k, x in s.get("per_seed", {}).items() if k.split("|")[0] == arm]
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


def gain(s, mode, off):
    f, m = f"frozen@{off}", f"{mode}@{off}"
    if f not in s or m not in s:
        return None
    d = paired(s[f], s[m])           # frozen - mode, per seed
    d.pop("pass_")
    g = [-x for x in d["per_seed"]]
    return dict(mean=round(-d["mean"], 4), per_seed=[round(x, 4) for x in g],
                pass_=bool(-d["mean"] >= GAIN and sum(x > 0 for x in g) >= 4))


def main():
    r = {k: json.loads(Path(p).read_text()) for k, p in (a.split("=", 1) for a in sys.argv[1:])}
    s = {k: seeds(v) for k, v in r.items()}
    res = {"table": {k: dict(row(v), move=move(v)) for k, v in sorted(r.items())}}
    ft = gain(s, "ft", 0)
    res["R0_damage"] = None if ft is None else dict(frozen_minus_ft=-ft["mean"], pass_=-ft["mean"] >= DAMAGE)
    r1 = [gain(s, "sp1", o) for o in (0, 100)]
    res["R1_sets"] = r1
    res["R1_pass"] = None if None in r1 else all(x["pass_"] for x in r1)
    sel = {m: gain(s, m, 0) for m in CAND}
    sel = {m: v for m, v in sel.items() if v is not None}
    if sel:
        best = max(sel, key=lambda m: sel[m]["mean"])
        conf = gain(s, best, 100)
        res["R2"] = dict(selected_on_set0=best, set0=sel[best], set100=conf,
                         pass_=None if conf is None else conf["pass_"])
    print(json.dumps(res, indent=1, default=lambda o: o.item() if isinstance(o, np.generic) else str(o)))


if __name__ == "__main__":
    main()
