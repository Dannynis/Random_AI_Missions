"""Tables for the several-devices follow-up (README, 2026-12-05).

usage: python multidev_report.py sim <eval_multidev_seed*.json ...>
       python multidev_report.py room <label=real_*.json ...> [--combine name=labelA,labelB,...] [--streams N]

`sim`: success (CRC accepted at list size 1, 1 % false-alarm rule, two-fold) per condition, mean over the seed files,
and best-of-K selection over independent recordings (`ota`, `ota#1`, `ota#2`): per stream the accepted decode with
the highest score wins, and the false-alarm threshold is set on the highest of the K unmarked scores.
`room`: the same table per scored recording, pooled over the marked conditions, with Wilson 95 % intervals, and
optional best-of-K selection over several microphones' recordings of one playback (`--combine`). `--streams N`
keeps only streams 0..N-1, for a cut set that played the first N streams of each condition (per-recording arrays
always hold every stream of the full set, and absent ones would otherwise count as misses).
"""
from __future__ import annotations

import json
import sys

import numpy as np

RULE = "crc@1"
KEEP = None                                                     # --streams N: only the first N streams were played


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def threshold_for(sc_n, out_n, fa):
    s = np.sort(np.where(out_n, sc_n, -np.inf))[::-1]
    k = int(np.floor(fa * len(s)))
    return float(s[k]) if k < len(s) else -np.inf


def two_fold(correct, out_p, sc_p, out_n, sc_n, fa=0.01):
    """Interleaved halves: threshold from one half's unmarked scores, applied to the other half."""
    B = len(correct); half = np.arange(B) % 2 == 0
    suc, wrong, fal = [], [], []
    for cal, ev in ((half, ~half), (~half, half)):
        thr = threshold_for(sc_n[cal], out_n[cal], fa)
        acc = out_p[ev] & (sc_p[ev] > thr)
        suc.append((acc & correct[ev]).mean()); wrong.append((acc & ~correct[ev]).mean())
        fal.append((out_n[ev] & (sc_n[ev] > thr)).mean())
    return float(np.mean(suc)), float(np.mean(wrong)), float(np.mean(fal))


def per_rec(row):
    p = row["per_rec"]
    a = [np.array(p[k])[:KEEP] for k in ("correct", "out_pos", "score_pos", "out_neg", "score_neg")]
    c, op, sp, on, sn = a[0].astype(bool), a[1].astype(bool), a[2].astype(float), a[3].astype(bool), a[4].astype(float)
    return c, op, sp, on, sn


def select(rows):
    """Best-of-K over recordings of the same streams: the accepted decode with the highest score."""
    C, OP, SP, ON, SN = (np.stack(x) for x in zip(*(per_rec(r) for r in rows)))
    sp = np.where(OP, SP, -np.inf); sn = np.where(ON, SN, -np.inf)
    k = sp.argmax(0); i = np.arange(sp.shape[1])
    return C[k, i], OP.any(0), sp.max(0), ON.any(0), sn.max(0)


def find(rows, method, target, cond):
    for r in rows:
        if r["method"] == method and r["target"] == target and r["condition"] == cond and r["rule"] == RULE:
            return r
    return None


def sim(files):
    data = [json.load(open(f)) for f in files]
    keys = []
    for r in data[0]["rows"]:
        k = (r["method"], r["target"], r["condition"])
        if r["rule"] == RULE and k not in keys:
            keys.append(k)
    print(f"{'method':10s} {'target':8s} {'condition':16s} " + " ".join(f"seed{d['seed']}" for d in data) + "   mean")
    for m, t, c in keys:
        v = [find(d["rows"], m, t, c) for d in data]
        v = [x["fa1"]["success"] for x in v if x]
        print(f"{m:10s} {t:8s} {c:16s} " + " ".join(f"{x:5.3f}" for x in v) + f"   {np.mean(v):5.3f}")
    print("\nbest-of-K selection over independent recordings (two-fold, 1 % false alarms)")
    for base in ("ota", "ota_noisy"):
        for m, t in dict.fromkeys((k[0], k[1]) for k in keys):
            out = []
            for K in (1, 2, 3):
                v = []
                for d in data:
                    rows = [find(d["rows"], m, t, base if j == 0 else f"{base}#{j}") for j in range(K)]
                    if all(rows):
                        v.append(two_fold(*select(rows))[0])
                out.append(np.mean(v) if v else np.nan)
            print(f"{m:10s} {t:8s} {base:10s} K=1 {out[0]:5.3f}  K=2 {out[1]:5.3f}  K=3 {out[2]:5.3f}")


def room(args):
    global KEEP
    if "--streams" in args:
        i = args.index("--streams"); KEEP = int(args[i + 1]); args = args[:i] + args[i + 2:]
    comb = {}
    while "--combine" in args:
        i = args.index("--combine"); name, labels = args[i + 1].split("=", 1)
        comb[name] = labels.split(","); args = args[:i] + args[i + 2:]
    data = {k: json.load(open(v)) for k, v in (a.split("=", 1) for a in args)}
    first = next(iter(data.values()))
    conds = list(dict.fromkeys((r["method"], r["target"]) for r in first["rows"] if r["rule"] == RULE and r["condition"] == "real"))

    def table(label, getrows):
        tot_k = tot_n = 0; cells = []; fas = []
        for m, t in conds:
            rows = getrows(m, t)
            if not all(rows):
                cells.append("     -"); continue
            c, op, sp, on, sn = select(rows) if len(rows) > 1 else per_rec(rows[0])
            s, w, f = two_fold(c, op, sp, on, sn)
            cells.append(f"{s:6.2f}"); tot_k += s * len(c); tot_n += len(c); fas.append(f)
        lo, hi = wilson(tot_k, tot_n)
        print(f"{label:22s} " + " ".join(cells) + f" | pooled {tot_k / max(tot_n, 1):5.3f} [{lo:4.2f},{hi:4.2f}] n={tot_n}"
              f" FA={np.mean(fas) if fas else float('nan'):.3f}")

    print(" " * 23 + " ".join(f"{(m.replace('ours', 'o') + '/' + t.replace('pesq', ''))[-6:]:>6s}" for m, t in conds))
    for label, d in data.items():
        table(label, lambda m, t, d=d: [find(d["rows"], m, t, "real")])
        print(f"{'':22s}   (alignment corr median {d.get('align_corr_median', float('nan')):.3f}, "
              f"level {d.get('rec_rms_db', float('nan')):.1f} dBFS)")
    for name, labels in comb.items():
        table("best of " + name, lambda m, t: [find(data[l]["rows"], m, t, "real") for l in labels])


if __name__ == "__main__":
    (sim if sys.argv[1] == "sim" else room)(sys.argv[2:])
