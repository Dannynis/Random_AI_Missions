"""Score E7. Copy the summary_<mode>_s*.json of the E7 run (and, for reference, E6's bias / lora) into one folder.

usage: python e7_report.py <dir> frozen0=<E2 frozen summary> frozen100=<E3 frozen@100> [ft0=<E2 ft summary>]
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "e4_tfsed_cnn"))
from e4_report import load, paired, row, seeds  # noqa: E402

SAFE = 0.02      # S1 as in E6: frozen - mode <= 0.02 on average and on >= 4/5 seeds, on both scene sets
USEFUL = 0.02    # S2 as in E6: strong-label IoU - frozen >= +0.02 (run means, offset 0)
HARM = 0.04      # D2: frozen - lora5e5 >= 0.04 on average and on >= 4/5 seeds = damage without large movement


def safe(s, m, off):
    k, f = f"{m}@{off}", f"frozen@{off}"
    if k not in s or f not in s:
        return None
    d = paired(s[f], s[k])
    d.pop("pass_")
    d["safe"] = bool(d["mean"] <= SAFE and sum(x <= SAFE for x in d["per_seed"]) >= 4)
    return d


def main():
    r = load(sys.argv[1])
    for a in sys.argv[2:]:
        lab, p = a.split("=", 1)
        r[{"frozen0": "frozen@0", "frozen100": "frozen@100", "ft0": "ft@0"}[lab]] = json.loads(Path(p).read_text())
    s = {k: seeds(v) for k, v in r.items()}
    tab = {k: row(v) for k, v in sorted(r.items())}
    res = {}
    for m in ("bias", "bias3e3", "bias1e2"):
        o = {f"S1_s{off}": safe(s, m, off) for off in ("0", "100")}
        o["S1_both"] = all(v is not None and v["safe"] for v in o.values())
        if f"{m}@0" in tab:
            g = tab[f"{m}@0"]["strong"] - tab["frozen@0"]["strong"]
            o["S2_strong_gain_s0"] = round(float(g), 4)
            o["safe_and_useful"] = bool(o["S1_both"] and g >= USEFUL)
        res[m] = o
    res["D1_bitfit_dose_pass"] = any(res[m].get("safe_and_useful") for m in ("bias3e3", "bias1e2"))
    for m in ("lora", "lora5e5"):
        d = safe(s, m, "0")
        if d:
            d["harm"] = bool(d["mean"] >= HARM and sum(x >= HARM for x in d["per_seed"]) >= 4)
        res[m] = d
    d = res.get("lora5e5")
    res["D2_lora_low_lr"] = None if not d else ("safe: damage tracks movement" if d["safe"] else
                                                "harm: damage without large movement" if d["harm"] else "inconclusive")
    res["table"] = tab
    print(json.dumps(res, indent=1, default=lambda o: o.item() if isinstance(o, np.generic) else str(o)))


if __name__ == "__main__":
    main()
