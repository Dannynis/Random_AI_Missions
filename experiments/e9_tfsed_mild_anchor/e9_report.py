"""Score E9. Pass each summary as <key>=<path>; keys are <mode>@<offset> for the 10-10 checkpoint and
b16:<mode>@<offset> for the 16-16 checkpoint.

usage: python e9_report.py frozen@300=<..> sp1@300=<..> frozen@400=<..> sp1@400=<..> b16:frozen@0=<..> b16:sp1@0=<..>
       b16:frozen@100=<..> b16:sp1@100=<..> [sp3e1@0=<..> ... dose and descriptive configs]
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "e4_tfsed_cnn"))
from e4_report import paired, row, seeds  # noqa: E402

GAIN = 0.01   # W1 / W2: sp1 - frozen >= +0.01 weak IoU, mean, and > 0 on >= 4/5 seeds


def move(s, arm="gwrp995_gate"):
    v = [x.get("move") for k, x in s.get("per_seed", {}).items() if k.split("|")[0] == arm]
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


def gain(s, pre, off):
    f, m = f"{pre}frozen@{off}", f"{pre}sp1@{off}"
    if f not in s or m not in s:
        return None
    d = paired(s[f], s[m])           # frozen - sp1, per seed
    d.pop("pass_")
    g = [-x for x in d["per_seed"]]
    return dict(mean=round(-d["mean"], 4), per_seed=[round(x, 4) for x in g],
                pass_=bool(-d["mean"] >= GAIN and sum(x > 0 for x in g) >= 4))


def main():
    r = {k: json.loads(Path(p).read_text()) for k, p in (a.split("=", 1) for a in sys.argv[1:])}
    s = {k: seeds(v) for k, v in r.items()}
    res = {"table": {k: dict(row(v), move=move(v)) for k, v in sorted(r.items())}}
    w1 = [gain(s, "", o) for o in (300, 400)]
    w2 = [gain(s, "b16:", o) for o in (0, 100)]
    res["W1_sets"], res["W2_sets"] = w1, w2
    res["W1_pass"] = None if None in w1 else all(x["pass_"] for x in w1)
    res["W2_pass"] = None if None in w2 else all(x["pass_"] for x in w2)
    print(json.dumps(res, indent=1, default=lambda o: o.item() if isinstance(o, np.generic) else str(o)))


if __name__ == "__main__":
    main()
