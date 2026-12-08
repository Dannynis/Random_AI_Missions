"""Score E4 from the summary_<mode>_s<offset>.json files of the runs (all copied into one folder).

usage: python e4_report.py <dir with summary_*.json> [E2/E3 AST summaries to show alongside, as label=path ...]
"""
import json
import sys
from pathlib import Path

import numpy as np

ARM = "gwrp995_gate"


def load(d):
    out = {}
    for f in Path(d).glob("summary_*.json"):
        _, mode, off = f.stem.split("_")
        out[f"{mode}@{off[1:]}"] = json.loads(f.read_text())
    return out


def seeds(s, arm=ARM):
    ps = s["per_seed"]
    return {int(k.split("|")[1]): v["iou"] for k, v in ps.items() if k.split("|")[0] == arm}


def energy(s):
    c = s["criteria"]["Q1_beats_energy"]["iou"]["per_seed"]
    me = seeds(s)
    return {k: me[k] - d for k, d in zip(sorted(me), c)}


def paired(a, b, bar=0.03, need=4):
    ks = sorted(set(a) & set(b))
    d = [a[k] - b[k] for k in ks]
    m = float(np.mean(d)) if d else float("nan")
    w = int(sum(x > 0 for x in d))
    return dict(mean=m, positive=w, n=len(d),
                pass_=bool(d and m >= bar and w >= need), per_seed=[round(x, 4) for x in d])


def row(s):
    t = s["table"]
    g = lambda a, m="iou": round(t[f"{a}|test"][m][0], 4) if f"{a}|test" in t else None
    return {ARM: g(ARM), "energy": g(f"energy@{ARM}"), "strong": g("strong"), "mass_in_gt": g(ARM, "mass_in_gt"),
            "clip_map": g(ARM, "clip_map")}


def main():
    r = load(sys.argv[1])
    res = {}
    if "frozen@0" in r:
        res["C1_frozen_beats_energy"] = paired(seeds(r["frozen@0"]), energy(r["frozen@0"]))
    for off in ("0", "100"):
        if f"frozen@{off}" in r and f"ft@{off}" in r:
            res[f"C{2 if off == '0' else 3}_frozen_beats_ft_s{off}"] = paired(seeds(r[f"frozen@{off}"]),
                                                                           seeds(r[f"ft@{off}"]))
    res["table"] = {k: row(v) for k, v in sorted(r.items())}
    for a in sys.argv[2:]:
        lab, p = a.split("=", 1)
        res["table"][lab] = row(json.loads(Path(p).read_text()))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
