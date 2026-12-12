"""Score E8. Copy the summary_<mode>_s*.json of the E8 runs into one folder and pass the anchors.

usage: python e8_report.py <dir> frozen0=<E2 frozen summary> frozen100=<E3 frozen@100> ft0=<E2 ft summary>
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "e4_tfsed_cnn"))
from e4_report import load, paired, row, seeds  # noqa: E402

MODES = ("sp3", "sp2", "sp1", "sp0", "fd1", "fd10")
SAFE = 0.02      # S1 as in E6
USEFUL = 0.02    # S2 as in E6


def move(s, arm="gwrp995_gate"):
    v = [x.get("move") for k, x in s.get("per_seed", {}).items() if k.split("|")[0] == arm]
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


def main():
    r = load(sys.argv[1])
    for a in sys.argv[2:]:
        lab, p = a.split("=", 1)
        r[{"frozen0": "frozen@0", "frozen100": "frozen@100", "ft0": "ft@0"}[lab]] = json.loads(Path(p).read_text())
    s = {k: seeds(v) for k, v in r.items()}
    tab = {k: dict(row(v), move=move(v), move_strong=move(v, "strong")) for k, v in sorted(r.items())}
    res = {}
    for m in MODES:
        o, ok = {}, []
        for off in ("0", "100"):
            k, f = f"{m}@{off}", f"frozen@{off}"
            if k not in s or f not in s or not s[k]:
                ok.append(False)
                continue
            d = paired(s[f], s[k])
            d.pop("pass_")
            d["safe"] = bool(d["mean"] <= SAFE and sum(x <= SAFE for x in d["per_seed"]) >= 4)
            o[f"S1_s{off}"] = d
            ok.append(d["safe"])
        o["S1_both"] = all(ok)
        if f"{m}@0" in tab and tab[f"{m}@0"]["strong"] is not None:
            g = tab[f"{m}@0"]["strong"] - tab["frozen@0"]["strong"]
            o["S2_strong_gain_s0"] = round(float(g), 4)
            o["safe_and_useful"] = bool(o["S1_both"] and g >= USEFUL)
        res[m] = o
    res["A_pass"] = any(res[m].get("safe_and_useful") for m in MODES)
    w = [tab.get(k, {}).get("gwrp995_gate") for k in ("sp0@0", "sp1@0", "sp2@0", "sp3@0", "ft@0")]
    mv = [tab.get(k, {}).get("move") for k in ("sp0@0", "sp1@0", "sp2@0", "sp3@0")]
    res["M_pass"] = None if None in w + mv else bool(all(a >= b for a, b in zip(w, w[1:]))
                                                       and all(a < b for a, b in zip(mv, mv[1:])))
    res["table"] = tab
    print(json.dumps(res, indent=1, default=lambda o: o.item() if isinstance(o, np.generic) else str(o)))


if __name__ == "__main__":
    main()
