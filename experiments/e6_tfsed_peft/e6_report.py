"""Score E6. Copy the summary_<mode>_s*.json of the E6 runs into one folder and pass the frozen AST anchors.

usage: python e6_report.py <dir with summary_{ln,bias,lora,lpft}_s*.json>
         frozen0=<E2 frozen summary> frozen100=<E3 frozen@100> [ft0=<E2 ft summary> ft100=<E3 ft@100>]
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "e4_tfsed_cnn"))
from e4_report import load, paired, row, seeds  # noqa: E402

MODES = ("ln", "bias", "lora", "lpft")
SAFE = 0.02      # S1: frozen - mode <= 0.02 on average and on >= 4/5 seeds, on both scene sets
USEFUL = 0.02    # S2: strong-label IoU of the mode - frozen >= +0.02 (run mean, E2 scenes)


def main():
    r = load(sys.argv[1])
    for a in sys.argv[2:]:
        lab, p = a.split("=", 1)
        r[{"frozen0": "frozen@0", "ft0": "ft@0", "frozen100": "frozen@100", "ft100": "ft@100"}[lab]] = \
            json.loads(Path(p).read_text())
    s = {k: seeds(v) for k, v in r.items()}
    tab = {k: row(v) for k, v in sorted(r.items())}
    res = {}
    for m in MODES:
        out, safe = {}, []
        for off in ("0", "100"):
            k, f = f"{m}@{off}", f"frozen@{off}"
            if k not in s or f not in s:
                safe.append(False)
                continue
            d = paired(s[f], s[k])   # frozen - mode
            d.pop("pass_")
            ok = d["mean"] <= SAFE and sum(x <= SAFE for x in d["per_seed"]) >= 4
            out[f"S1_frozen_minus_{m}_s{off}"] = dict(d, safe=bool(ok))
            safe.append(ok)
        s1 = all(safe)
        out["S1_safe_both_sets"] = bool(s1)
        if f"{m}@0" in tab and "frozen@0" in tab:
            g = tab[f"{m}@0"]["strong"] - tab["frozen@0"]["strong"]
            out["S2_strong_gain_s0"] = dict(value=round(float(g), 4), pass_=bool(g >= USEFUL))
            out["safe_and_useful"] = bool(s1) and g >= USEFUL
        if f"{m}@0" in s and "ft@0" in s:
            out[f"D_{m}_minus_ft_s0"] = paired(s[f"{m}@0"], s["ft@0"])
        res[m] = out
    res["table"] = tab
    print(json.dumps(res, indent=1, default=lambda o: o.item() if isinstance(o, np.generic) else str(o)))


if __name__ == "__main__":
    main()
