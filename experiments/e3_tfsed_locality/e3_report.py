"""Score E3's pre-stated criteria from summary files.

usage: python e3_report.py <dir with summary_<mode>_s<offset>.json files> [<E2 ft summary> <E2 frozen summary>]

The E2 ft and frozen summaries are the offset-0 anchors for P3 (same scenes and seeds as the E3 offset-0 runs).
"""
import json
import sys
from pathlib import Path

import numpy as np

A, E = "gwrp995_gate", "energy@gwrp995_gate"
SEEDS = range(5)
S = {}
for f in Path(sys.argv[1]).glob("summary_*_s*.json"):
    mode, off = f.stem[len("summary_"):].rsplit("_s", 1)
    S[(mode, int(off))] = json.loads(f.read_text())
if len(sys.argv) > 3:
    S.setdefault(("ft", 0), json.loads(Path(sys.argv[2]).read_text()))
    S.setdefault(("frozen", 0), json.loads(Path(sys.argv[3]).read_text()))


def iou(key, arm):
    ps = S[key]["per_seed"]
    return np.array([ps[f"{arm}|{s}"]["iou"] for s in SEEDS if f"{arm}|{s}" in ps])


def paired(x, y, bar=0.03):
    d = x - y
    return dict(mean=float(d.mean()), wins=int((d >= bar).sum()), positive=int((d > 0).sum()), n=len(d),
                pass_=bool(d.mean() >= bar and (d >= bar).sum() >= 4), per_seed=[round(float(v), 4) for v in d])


out = {}
if ("frozen", 100) in S:
    out["P1_frozen_beats_energy_fresh"] = paired(iou(("frozen", 100), A), iou(("frozen", 100), E))
if ("frozen", 100) in S and ("ft", 100) in S:
    out["P2_frozen_beats_ft_fresh"] = paired(iou(("frozen", 100), A), iou(("ft", 100), A))
order = [m for m in ("frozen", "top2", "top4", "ft") if (m, 0) in S]
means = {m: float(iou((m, 0), A).mean()) for m in order + [m for m in ("lr5e6",) if (m, 0) in S]}
if len(order) == 4:
    v = [means[m] for m in order]
    out["P3_monotone_in_depth"] = dict(pass_=bool(all(a > b for a, b in zip(v, v[1:]))), means=means)
if "lr5e6" in means and len(order) == 4:
    out["P4_lowlr_between"] = dict(pass_=bool(means["ft"] < means["lr5e6"] < means["frozen"]), means=means)
out["table"] = {f"{m}@{o}": {arm: round(float(iou((m, o), arm).mean()), 4) for arm in (A, E, "strong")
                             if len(iou((m, o), arm))}
                | {"mass_in_gt": round(S[(m, o)]["table"][f"{A}|test"]["mass_in_gt"][0], 3),
                   "clip_map": round(S[(m, o)]["table"][f"{A}|test"]["clip_map"][0], 3)}
                for m, o in sorted(S)}
print(json.dumps(out, indent=1))
