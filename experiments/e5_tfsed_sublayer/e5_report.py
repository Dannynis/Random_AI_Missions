"""Score E5. Copy the attn/mlp summary_*.json of the E5 runs into one folder and pass the AST anchors.

usage: python e5_report.py <dir with summary_attn_s*.json, summary_mlp_s*.json>
         frozen0=<E2 frozen summary> ft0=<E2 ft summary> frozen100=<E3 frozen@100> ft100=<E3 ft@100>
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "e4_tfsed_cnn"))
from e4_report import load, paired, row, seeds  # noqa: E402


def main():
    r = load(sys.argv[1])
    for a in sys.argv[2:]:
        lab, p = a.split("=", 1)
        r[{"frozen0": "frozen@0", "ft0": "ft@0", "frozen100": "frozen@100", "ft100": "ft@100"}[lab]] = \
            json.loads(Path(p).read_text())
    s = {k: seeds(v) for k, v in r.items()}
    res = {}
    if "mlp@0" in s and "ft@0" in s:
        res["M1_mlp_beats_ft_s0"] = paired(s["mlp@0"], s["ft@0"])
    if "mlp@0" in s and "attn@0" in s:
        res["M2_mlp_beats_attn_s0"] = paired(s["mlp@0"], s["attn@0"])
    if "mlp@100" in s and "attn@100" in s:
        res["M3_mlp_beats_attn_s100"] = paired(s["mlp@100"], s["attn@100"])
    for off in ("0", "100"):   # descriptive
        for m in ("attn", "mlp"):
            if f"{m}@{off}" in s and f"frozen@{off}" in s:
                res[f"D_frozen_minus_{m}_s{off}"] = paired(s[f"frozen@{off}"], s[f"{m}@{off}"])
    res["table"] = {k: row(v) for k, v in sorted(r.items())}
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
