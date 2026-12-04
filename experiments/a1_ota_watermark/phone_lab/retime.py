"""Repair a recording whose capture dropped whole buffers, using the playlist that was played (reference-aided).

usage: python retime.py <playlist.wav> <recording.wav> <out.wav> [--report out.json]

Some browser capture paths drop 10 to 40 ms buffers a few times a minute. Every drop makes the rest of the recording
arrive early by the dropped length, which breaks any decoder that assumes a steady clock. This tool tracks the lag
between the recording and the playlist in short blocks, finds the points where the lag steps down, and inserts
silence of the dropped length there, so the repaired file has one steady lag again (the slow drift between the two
clocks is left alone). The dropped audio itself is lost: each repair leaves a hole of the dropped length.

It only uses the playlist as a timing reference, the same information the scorer's own per-item alignment uses.
Recordings repaired this way are marked as such wherever they are reported.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import scipy.io.wavfile as wf
import scipy.signal as ss

SR = 16000


def xc_peak(win, seg):
    """Best lag of seg inside win (win longer) by phase-transform cross-correlation over 200-7000 Hz, and a
    confidence: how many standard deviations the peak stands above the rest of the search range."""
    n = 1 << int(np.ceil(np.log2(len(win))))
    W, S = np.fft.rfft(win, n), np.fft.rfft(seg, n)
    f = np.fft.rfftfreq(n, 1 / SR)
    X = W * np.conj(S)
    X = np.where((f > 200) & (f < 7000), X / (np.abs(X) + 1e-9), 0)
    c = np.fft.irfft(X, n)[:len(win) - len(seg) + 1]
    k = int(np.argmax(c))
    return k, float((c[k] - c.mean()) / (c.std() + 1e-12))


def track(rec, pl, block=2.0, hop=1.0, search=0.12, conf_min=8.0):
    """Lag (seconds, recording minus playlist) per block; NaN where the playlist is silent or the peak is weak."""
    nb, nh, ns = int(block * SR), int(hop * SR), int(search * SR)
    act = np.convolve(pl.astype(np.float64) ** 2, np.ones(nb) / nb, "same") > 1e-6
    # coarse lag from the first 30 s of programme
    s0 = int(np.argmax(act)); seg = pl[s0:s0 + 30 * SR]
    k, _ = xc_peak(rec[:s0 + len(seg) + 30 * SR], seg)
    lag = k - s0
    t, lags, conf = [], [], []
    for s in range(s0, len(pl) - nb, nh):
        if not act[s + nb // 2]:
            continue
        a = s + lag - ns
        if a < 0 or a + nb + 2 * ns > len(rec):
            continue
        k, c = xc_peak(rec[a:a + nb + 2 * ns], pl[s:s + nb])
        t.append(s / SR); conf.append(c)
        if c >= conf_min:
            lag = a + k - s                                  # follow the track (drops only ever move it down)
            lags.append(lag / SR)
        else:
            lags.append(np.nan)
    return np.array(t), np.array(lags), np.array(conf)


def steps(t, lags, min_step=0.006, hold=3):
    """Change points of the lag track: a step counts when the next `hold` confident blocks agree with the new level."""
    ok = ~np.isnan(lags)
    tt, ll = t[ok], lags[ok]
    out = []
    i = 0
    level = np.median(ll[:5]) if len(ll) >= 5 else (ll[0] if len(ll) else 0.0)
    lag0 = level
    while i < len(ll):
        d = ll[i] - level
        if abs(d) >= min_step and i + hold <= len(ll) and np.all(np.abs(ll[i:i + hold] - ll[i]) < min_step / 2):
            out.append({"t": float(tt[i - 1] if i else tt[0]), "t_next": float(tt[i]), "step_s": float(d)})
            level = ll[i]
        elif abs(d) < min_step:
            level = 0.9 * level + 0.1 * ll[i]               # slow clock drift
        i += 1
    return lag0, out


def repair(rec, lag0, st, pl, block=2.0):
    """Insert (or remove) samples at each step so the lag stays at its first level.

    The step is only known to lie between two blocks; inside that stretch the change point is the one that
    maximises the correlation with the playlist (old lag before it, new lag after it)."""
    recf = rec.astype(np.float32)
    out, pos, level = [], 0, lag0
    for s in st:
        a, b = int(s["t"] * SR), min(int((s["t_next"] + block) * SR), len(pl))
        ref = pl[a:b]
        ia, ib = a + int(round(level * SR)), a + int(round((level + s["step_s"]) * SR))
        if min(ia, ib) < 0 or max(ia, ib) + len(ref) > len(recf):
            c = len(ref) // 2
        else:
            pa, pb = np.cumsum(ref * recf[ia:ia + len(ref)]), np.cumsum(ref * recf[ib:ib + len(ref)])
            c = int(np.argmax(pa + (pb[-1] - pb)))
        cut = min(max(ia + c, pos), len(rec))
        n = -int(round(s["step_s"] * SR))                   # samples lost (positive) at this step
        out.append(rec[pos:cut])
        if n > 0:
            out.append(np.zeros(n, rec.dtype)); pos = cut
        else:
            pos = min(cut - n, len(rec))                    # samples were duplicated: skip them
        s["cut_s"] = cut / SR
        level += s["step_s"]
    out.append(rec[pos:])
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("playlist"); ap.add_argument("recording"); ap.add_argument("out")
    ap.add_argument("--report", default="")
    ap.add_argument("--passes", type=int, default=4)
    a = ap.parse_args()
    sr, pl = wf.read(a.playlist); assert sr == SR
    sr, rec = wf.read(a.recording); assert sr == SR
    plf, recf = pl.astype(np.float32) / 32768, rec.astype(np.float32) / 32768
    t, lags, conf = track(recf, plf)
    lag0, st = steps(t, lags)
    fixed = repair(rec, lag0, st, plf)
    for _ in range(a.passes - 1):                           # frequent small drops: repair what the first pass exposed
        t2, lags2, conf2 = track(fixed.astype(np.float32) / 32768, plf)
        _, more = steps(t2, lags2)
        if not more:
            break
        fixed = repair(fixed, lag0, more, plf); st = st + more
    wf.write(a.out, SR, fixed)
    t2, lags2, conf2 = track(fixed.astype(np.float32) / 32768, plf)
    _, st2 = steps(t2, lags2)
    ok = ~np.isnan(lags)
    rep = {"blocks": int(len(t)), "confident": float(ok.mean()) if len(t) else 0.0, "lag0_s": float(lag0),
           "steps": len(st), "lost_s": float(-sum(s["step_s"] for s in st)),
           "minutes": float((t[-1] - t[0]) / 60) if len(t) else 0.0,
           "steps_left_after_repair": len(st2),
           "confident_after": float((~np.isnan(lags2)).mean()) if len(t2) else 0.0,
           "within_3ms_after": float(np.mean(np.abs(lags2[~np.isnan(lags2)] - np.nanmedian(lags2)) < 0.003))
           if np.any(~np.isnan(lags2)) else None,
           "step_list": st}
    print(json.dumps({k: v for k, v in rep.items() if k != "step_list"}))
    if a.report:
        json.dump(rep, open(a.report, "w"), indent=1)


if __name__ == "__main__":
    main()
