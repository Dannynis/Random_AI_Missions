"""E11 bench: the E2-E10 weak-label T-F head trained on real recordings (DESED weak set, clip tags only) and scored on
time stamps (DESED real validation set): PSDS scenario 1, collar-based event F1 and clip-level metrics.

usage:
  python e11_bench.py build                 # audio -> E1 log-mel (10 s, 625 x 64) + backbone filterbank -> feature cache
  python e11_bench.py worker <w> <nw>       # trains/evaluates seeds w, w+nw, ... for E2_MODE (skips finished)
  python e11_bench.py collect               # $RUN_DIR/out/summary.json for E2_MODE

env: E2_MODE (frozen | ft | sp0 | sp3e1 | sp1 | sp3e2 | sp2), E2_BACKBONE (ast | audiomae), E2_AST, E2_TINY as in
     ../e2_tfsed_pretrained/e2_bench.py. E11_DESED_DIR = DESED root (default $LAB_DATA/desed) with
       audio/train/weak/*.wav, metadata/train/weak.tsv                      (filename, event_labels)
       audio/validation/validation/*.wav, metadata/validation/validation.tsv (filename, onset, offset, event_label)
     E11_FEAT_DIR = feature cache shared by all modes (default $LAB_DATA/desed_feats). E11_BATCH (default 16).

Model, gate, pooling, loss, optimiser, schedule and the L2-SP anchor are E2's (imported, unchanged); only the data,
the clip length (10 s instead of 4 s) and the evaluation differ. The head is the gated GWRP arm `gwrp995_gate`.

Frame score (pre-stated, primary): the class mask's maximum over frequency bins, median-filtered over 27 frames
(0.43 s). Secondary: the mean over frequency bins. Event detections at a threshold are the runs of frames above it.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e2_tfsed_pretrained"))
os.environ.setdefault("E2_ARMS", "gwrp995_gate")
import e2_bench as e2  # noqa: E402
from e2_bench import tp, sc  # noqa: E402

CLASSES = ["Alarm_bell_ringing", "Blender", "Cat", "Dishes", "Dog", "Electric_shaver_toothbrush", "Frying",
           "Running_water", "Speech", "Vacuum_cleaner"]
ARM = "gwrp995_gate"
SR, CLIP_S = 16000, 10.0
CFG = sc.SceneConfig(n_frames=625)            # 16 ms hop, 625 frames = 10 s
HOP_S = CFG.hop / SR
MEDFILT = 27
TINY = e2.TINY
LAB = Path(os.environ.get("LAB_DATA") or Path(os.environ.get("HF_HOME", ".")) / "lab_data")
DESED = Path(os.environ.get("E11_DESED_DIR") or LAB / "desed")
FEAT = Path(os.environ.get("E11_FEAT_DIR") or LAB / "desed_feats") / ("tiny" if TINY else "full")
e2.BATCH = int(os.environ.get("E11_BATCH", "16"))
SEEDS = e2.SEEDS
N_TINY = dict(train=48, val=16, test=24)
PSDS_THR = np.linspace(0.01, 0.99, 50)
OUT = e2.OUT


def _fkey():
    return "audiomae" if e2.BACKBONE == "audiomae" else "ast"   # both use the 128-bin Kaldi filterbank


def feat_path(split, kind):
    return FEAT / (f"{split}_{kind}.npy" if kind != "meta" else f"{split}_meta.json")


def _load_wave(path):
    import soundfile as sf
    import librosa
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(1)
    if sr != SR:
        x = librosa.resample(x, orig_sr=sr, target_sr=SR)
    n = int(CLIP_S * SR)
    return np.pad(x, (0, max(0, n - len(x))))[:n].astype(np.float32)


def _read_tsv(p):
    import pandas as pd
    return pd.read_csv(p, sep="\t")


def _splits():
    """-> {split: (filenames, labels (N, C))} and the validation ground truth table."""
    weak = _read_tsv(DESED / "metadata" / "train" / "weak.tsv")
    weak = weak[[(DESED / "audio" / "train" / "weak" / f).exists() for f in weak.filename]]
    rng = np.random.default_rng(11)
    idx = rng.permutation(len(weak))
    nv = len(weak) // 5
    lab = np.array([[c in str(t).split(",") for c in CLASSES] for t in weak.event_labels], dtype=np.float32)
    fn = weak.filename.to_numpy()
    out = dict(train=(fn[idx[nv:]], lab[idx[nv:]]), val=(fn[idx[:nv]], lab[idx[:nv]]))
    gt = _read_tsv(DESED / "metadata" / "validation" / "validation.tsv")
    vfn = sorted(f for f in gt.filename.unique() if (DESED / "audio" / "validation" / "validation" / f).exists())
    g = gt.dropna(subset=["event_label"])
    vlab = np.array([[((g.filename == f) & (g.event_label == c)).any() for c in CLASSES] for f in vfn], np.float32)
    out["test"] = (np.array(vfn), vlab)
    if TINY:
        out = {s: (f[:N_TINY[s]], y[:N_TINY[s]]) for s, (f, y) in out.items()}
    return out


def _dir(split):
    return DESED / "audio" / ("validation/validation" if split == "test" else "train/weak")


def build():
    FEAT.mkdir(parents=True, exist_ok=True)
    fe = sc.MelFrontend(CFG)
    for s, (fn, lab) in _splits().items():
        if all(feat_path(s, k).exists() for k in ("logmel", _fkey(), "meta")):
            continue
        t0 = time.time()
        wave = np.stack([_load_wave(_dir(s) / f) for f in fn])
        lm = np.stack([10 * np.log10(np.maximum(fe.mel_power(w[:CFG.n_samples]), 1e-10)) for w in wave])
        fb = e2.fbank(wave)
        for k, v in (("logmel", lm.astype(np.float16)), (_fkey(), fb)):
            tmp = FEAT / f"{s}_{k}.{os.getpid()}.tmp.npy"
            np.save(tmp, v)
            tmp.replace(feat_path(s, k))
        tmp = FEAT / f"{s}_meta.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(dict(filenames=list(map(str, fn)), labels=lab.tolist())))
        tmp.replace(feat_path(s, "meta"))
        print(f"built {s}: {len(fn)} clips, logmel {lm.shape}, fbank {fb.shape} ({time.time() - t0:.0f}s)", flush=True)


def load(split):
    m = json.loads(feat_path(split, "meta").read_text())
    d = SimpleNamespace(logmel=np.load(feat_path(split, "logmel")).astype(np.float32),
                        labels=np.array(m["labels"], np.float32), gt=None, filenames=m["filenames"])
    return d, torch.from_numpy(np.load(feat_path(split, _fkey())))


@torch.no_grad()
def frame_scores(model, d, fb, norm, batch=16):
    """-> clip probs (N, C), frame scores (N, C, T) for max- and mean-over-frequency."""
    from scipy.ndimage import median_filter
    mu, sd, _, fmu = norm
    X = tp.normalise(d.logmel, mu, sd)
    c, fmax, fmean = [], [], []
    for i in range(0, len(X), batch):
        o = model(X[i:i + batch].to(e2.DEV), e2.fb_norm(fb[i:i + batch].to(e2.DEV), fmu))
        m = o["masks"].float()                       # (B, C, T, F)
        c.append(o["clip"].float().cpu().numpy())
        fmax.append(m.amax(-1).cpu().numpy())
        fmean.append(m.mean(-1).cpu().numpy())
    filt = lambda a: median_filter(np.concatenate(a), size=(1, 1, MEDFILT), mode="nearest")  # noqa: E731
    return np.concatenate(c), filt(fmax), filt(fmean)


def detections(scores, filenames, thr):
    """Runs of frames above thr (per class, or one value for all) -> list of (filename, onset, offset, label)."""
    thr = np.broadcast_to(np.asarray(thr, dtype=np.float32), (len(CLASSES),))
    rows = []
    for i, f in enumerate(filenames):
        for ci, c in enumerate(CLASSES):
            on = np.concatenate([[False], scores[i, ci] > thr[ci], [False]])
            ch = np.flatnonzero(np.diff(on.astype(np.int8)))
            for a, b in zip(ch[::2], ch[1::2]):
                rows.append((f, a * HOP_S, min(b * HOP_S, CLIP_S), c))
    return rows


def _gt_tables(filenames):
    import pandas as pd
    gt = _read_tsv(DESED / "metadata" / "validation" / "validation.tsv")
    gt = gt[gt.filename.isin(set(filenames))].dropna(subset=["event_label"])[["filename", "onset", "offset", "event_label"]]
    dur = _read_tsv(DESED / "metadata" / "validation" / "validation_durations.tsv") \
        if (DESED / "metadata" / "validation" / "validation_durations.tsv").exists() else None
    if dur is None:
        dur = pd.DataFrame(dict(filename=list(filenames), duration=CLIP_S))
    dur = dur[dur.filename.isin(set(filenames))][["filename", "duration"]]
    return gt.reset_index(drop=True), dur.reset_index(drop=True)


def psds1(scores, filenames):
    """DCASE PSDS scenario 1 (dtc = gtc = 0.7, alpha_ct = 0, alpha_st = 1, max eFPR 100/h) over 50 thresholds."""
    import pandas as pd
    from psds_eval import PSDSEval
    gt, dur = _gt_tables(filenames)
    ev = PSDSEval(dtc_threshold=0.7, gtc_threshold=0.7, cttc_threshold=0.3, ground_truth=gt, metadata=dur)
    for t in PSDS_THR:
        det = pd.DataFrame(detections(scores, filenames, t), columns=["filename", "onset", "offset", "event_label"])
        ev.add_operating_point(det)
    return float(ev.psds(alpha_ct=0.0, alpha_st=1.0, max_efpr=100).value)


def event_f1(det_rows, filenames):
    """Collar-based event F1 (DCASE: onset collar 200 ms, offset collar max(200 ms, 20 % of the event)), macro over
    classes with any reference event; greedy one-to-one matching in onset order."""
    gt, _ = _gt_tables(filenames)
    f1s = {}
    for c in CLASSES:
        tp_ = fp = fn_ = 0
        for f in filenames:
            ref = gt[(gt.filename == f) & (gt.event_label == c)][["onset", "offset"]].to_numpy()
            est = sorted((a, b) for (ff, a, b, cc) in det_rows if ff == f and cc == c)
            used = np.zeros(len(ref), bool)
            for a, b in est:
                hit = False
                for j, (ro, rf) in enumerate(ref):
                    if not used[j] and abs(a - ro) <= 0.2 and abs(b - rf) <= max(0.2, 0.2 * (rf - ro)):
                        used[j] = hit = True
                        break
                tp_ += hit
                fp += not hit
            fn_ += int((~used).sum())
        if tp_ + fn_ > 0:
            f1s[c] = 2 * tp_ / max(2 * tp_ + fp + fn_, 1)
    return float(np.mean(list(f1s.values()))) if f1s else 0.0, f1s


def clip_metrics(clip, y, thr=0.5):
    from sklearn.metrics import average_precision_score
    ap = [average_precision_score(y[:, c], clip[:, c]) for c in range(y.shape[1]) if 0 < y[:, c].sum() < len(y)]
    pred = clip >= thr
    f1 = []
    for c in range(y.shape[1]):
        if y[:, c].sum() == 0:
            continue
        t = (pred[:, c] & (y[:, c] > 0)).sum()
        f1.append(2 * t / max(pred[:, c].sum() + y[:, c].sum(), 1))
    return float(np.mean(ap)) if ap else float("nan"), float(np.mean(f1)) if f1 else 0.0


def choose_thresholds(fscore_val, y_val):
    """Per class: the frame-score threshold whose clip decision (max over frames > thr) maximises clip F1 on the weak
    validation split. Uses clip tags only."""
    s = fscore_val.max(-1)
    grid = np.linspace(0.05, 0.95, 19)
    out = []
    for c in range(y_val.shape[1]):
        yc = y_val[:, c] > 0
        f = [2 * (yc & (s[:, c] > t)).sum() / max((s[:, c] > t).sum() + yc.sum(), 1) for t in grid]
        out.append(float(grid[int(np.argmax(f))]))
    return out


def run_seed(seed, data, fbs, norm):
    res = e2.CK / f"res_{e2.MODE}_{ARM}_s{seed}.json"
    if res.exists():
        return
    t0 = time.time()
    model, ck = e2.train(ARM, seed, data["train"], fbs["train"], norm)
    model.eval()
    _, fv, _ = frame_scores(model, data["val"], fbs["val"], norm)
    thr = choose_thresholds(fv, data["val"].labels)
    te = data["test"]
    clip, fmax, fmean = frame_scores(model, te, fbs["test"], norm)
    fn = te.filenames
    f1, f1c = event_f1(detections(fmax, fn, thr), fn)
    f1_05, _ = event_f1(detections(fmax, fn, 0.5), fn)
    cmap, cf1 = clip_metrics(clip, te.labels)
    r = dict(mode=e2.MODE, arm=ARM, seed=seed, train_s=time.time() - t0, move=e2.movement(model.net), thr=thr,
             test=dict(psds1=psds1(fmax, fn), psds1_mean=psds1(fmean, fn), event_f1=f1, event_f1_05=f1_05,
                       event_f1_per_class=f1c, clip_map=cmap, clip_f1=cf1, n_clips=len(fn)))
    tmp = res.with_suffix(".tmp")
    tmp.write_text(json.dumps(r, default=float))
    tmp.rename(res)
    ck.unlink(missing_ok=True)
    t = r["test"]
    print(f"done {e2.MODE} s{seed}: PSDS1 {t['psds1']:.3f} (mean-f {t['psds1_mean']:.3f}) event F1 {t['event_f1']:.3f} "
          f"clip mAP {t['clip_map']:.3f} ({time.time() - t0:.0f}s)", flush=True)


def worker(w, nw):
    todo = [s for i, s in enumerate(SEEDS) if i % nw == w and not (e2.CK / f"res_{e2.MODE}_{ARM}_s{s}.json").exists()]
    if not todo:
        return
    e2.CK.mkdir(parents=True, exist_ok=True)
    data, fbs = {}, {}
    for s in ("train", "val", "test"):
        data[s], fbs[s] = load(s)
    tr = data["train"]
    mu, sd = float(tr.logmel.mean()), float(tr.logmel.std())
    gate_db = ((np.percentile(tr.logmel, 50) - mu) / sd, (np.percentile(tr.logmel, 99) - mu) / sd)
    fmu = float(fbs["train"][:2000].float().mean())
    for seed in todo:
        run_seed(seed, data, fbs, (mu, sd, gate_db, fmu))


def collect():
    OUT.mkdir(parents=True, exist_ok=True)
    rs = {}
    for f in e2.CK.glob(f"res_{e2.MODE}_*.json"):
        r = json.loads(f.read_text())
        rs[r["seed"]] = r
    keys = ("psds1", "psds1_mean", "event_f1", "event_f1_05", "clip_map", "clip_f1")
    table = {k: [float(np.mean([r["test"][k] for r in rs.values()])), float(np.std([r["test"][k] for r in rs.values()])),
                 len(rs)] for k in keys} if rs else {}
    per_seed = {str(s): {**{k: r["test"][k] for k in keys}, "move": r.get("move")} for s, r in sorted(rs.items())}
    summ = dict(mode=e2.MODE, backbone=e2.BACKBONE, ast=e2.AST if e2.BACKBONE == "ast" else None, tiny=TINY,
                epochs=e2.EPOCHS, batch=e2.BATCH, n_results=len(rs),
                n_clips={s: len(json.loads(feat_path(s, "meta").read_text())["filenames"]) for s in ("train", "val", "test")
                         if feat_path(s, "meta").exists()},
                table=table, per_seed=per_seed)
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    print(json.dumps(dict(mode=e2.MODE, n=len(rs), **{k: round(v[0], 3) for k, v in table.items()}), indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build":
        build()
    elif cmd == "worker":
        worker(int(sys.argv[2]), int(sys.argv[3]))
    elif cmd == "collect":
        collect()
