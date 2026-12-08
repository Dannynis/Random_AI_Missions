"""Arrival times of the chirp markers in a recording of a two-loudspeaker run.

usage: python chirp_offsets.py <recording.wav> [<recording.wav> ...] [--json out.json]

The marked copies of a set carry a 0.3 s log chirp (300-6000 Hz) 0.5 s into the playlist and 0.5 s after its end;
one loudspeaker plays the up-chirp copy, the other the down-chirp copy. A matched filter for each chirp finds when
each loudspeaker's marker reached this microphone, at the start and at the end of the run. The difference (down
minus up) is the arrival offset the decoder actually saw; its change from start to end is the drift between the two
players' clocks over the run.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import scipy.io.wavfile as wf
import scipy.signal as ss

SR = 16000


def chirp(up):
    t = np.arange(int(0.3 * SR)) / SR
    f0, f1 = (300, 6000) if up else (6000, 300)
    return (ss.chirp(t, f0, t[-1], f1, method="logarithmic") * np.hanning(len(t)) ** 0.25).astype(np.float32)


def find(x, c):
    """Peak of the matched filter (whitened over 300-6000 Hz) and how far it stands above the rest (z-score)."""
    n = 1 << int(np.ceil(np.log2(len(x) + len(c))))
    X, C = np.fft.rfft(x, n), np.fft.rfft(c, n)
    f = np.fft.rfftfreq(n, 1 / SR)
    Y = np.where((f > 300) & (f < 6000), X * np.conj(C) / (np.abs(X) + 1e-9), 0)
    y = np.abs(ss.hilbert(np.fft.irfft(Y, n)[:len(x)]))
    k = int(np.argmax(y))
    return k / SR, float((y[k] - np.median(y)) / (y.std() + 1e-12))


def measure(path, start_win=(0.0, 8.0), end_len=10.0):
    sr, x = wf.read(path)
    assert sr == SR, sr
    x = x.astype(np.float32) / 32768
    out = {}
    a, b = int(start_win[0] * SR), int(start_win[1] * SR)
    e = max(0, len(x) - int(end_len * SR))
    for name, up in (("up", True), ("down", False)):
        c = chirp(up)
        t0, z0 = find(x[a:b], c)
        t1, z1 = find(x[e:], c)
        out[name] = {"start_s": a / SR + t0, "start_z": z0, "end_s": e / SR + t1, "end_z": z1}
    out["offset_start_ms"] = 1000 * (out["down"]["start_s"] - out["up"]["start_s"])
    out["offset_end_ms"] = 1000 * (out["down"]["end_s"] - out["up"]["end_s"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recordings", nargs="+")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    res = {}
    for p in a.recordings:
        r = measure(p); res[p] = r
        print(f"{p}: offset start {r['offset_start_ms']:+7.1f} ms (z {r['up']['start_z']:.0f}/{r['down']['start_z']:.0f}),"
              f" end {r['offset_end_ms']:+7.1f} ms (z {r['up']['end_z']:.0f}/{r['down']['end_z']:.0f})")
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
