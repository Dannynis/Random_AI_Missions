"""Score E12 (self-supervised AudioMAE backbone). Pass each summary as <mode>@<offset>=<path>.

usage: python e12_report.py frozen@0=<..> ft@0=<..> sp0@0=<..> ... frozen@100=<..> ft@100=<..> ... [mae20k@0=<E10 frozen@0>]
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "e4_tfsed_cnn"))
from e4_report import paired, row, seeds  # noqa: E402

GAIN = 0.01                                  # K1 / K2: >= +0.01 weak IoU, mean, and > 0 on >= 4/5 seeds
CAND = ("sp0", "sp3e1", "sp1", "sp3e2", "sp2")   # alpha = 1, 0.3, 0.1, 0.03, 0.01


def move(s, arm="gwrp995_gate"):
    v = [x.get("move") for k, x in s.get("per_seed", {}).items() if k.split("|")[0] == arm]
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


def gain(s, mode, off, ref="frozen"):
    f, m = f"{ref}@{off}", f"{mode}@{off}"
    if f not in s or m not in s:
        return None
    d = paired(s[f], s[m])           # ref - mode, per seed
    d.pop("pass_")
    g = [-x for x in d["per_seed"]]
    return dict(mean=round(-d["mean"], 4), per_seed=[round(x, 4) for x in g],
                pass_=bool(-d["mean"] >= GAIN and sum(x > 0 for x in g) >= 4))


def main():
    r = {k: json.loads(Path(p).read_text()) for k, p in (a.split("=", 1) for a in sys.argv[1:])}
    s = {k: seeds(v) for k, v in r.items()}
    res = {"table": {k: dict(row(v), move=move(v)) for k, v in sorted(r.items())}}
    res["ft_minus_frozen"] = {o: gain(s, "ft", o) for o in (0, 100)}
    sel = {m: gain(s, m, 0) for m in CAND}
    sel = {m: v for m, v in sel.items() if v is not None}
    if sel:
        best = max(sel, key=lambda m: sel[m]["mean"])
        k1, k2 = gain(s, best, 100), gain(s, best, 100, ref="ft")
        res["selected_on_set0"] = dict(mode=best, vs_frozen_set0=sel[best], vs_ft_set0=gain(s, best, 0, ref="ft"))
        res["K1_vs_frozen_set100"] = k1
        res["K2_vs_ft_set100"] = k2
        res["K1_pass"] = None if k1 is None else k1["pass_"]
        res["K2_pass"] = None if k2 is None else k2["pass_"]
    print(json.dumps(res, indent=1, default=lambda o: o.item() if isinstance(o, np.generic) else str(o)))


if __name__ == "__main__":
    main()
