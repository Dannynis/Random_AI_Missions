"""E1 scenes: real ESC-50 recordings mixed into real ambient backgrounds, with exact T-F ground truth.

The scene recipe follows the TF-SED synthetic benchmark (1-3 labelled events, 0-2 unlabelled distractors,
event SNR 0-20 dB against the background, GT = pixels where a source's mel power exceeds the sum of all
other sources). The difference is that every source is a real recording:

* labelled events: 20 ESC-50 classes of short, foreground sounds (TARGETS)
* background: one ESC-50 ambient recording (BACKGROUNDS) plus faint pink noise, unlabelled
* distractors: events from every other ESC-50 class, unlabelled

Splits are by ESC-50 fold, so test recordings are never seen in training: folds 1-3 train, 4 val, 5 test.
A second test set (`test_gain`) re-renders the test scenes with a random global gain of +-12 dB, to probe
how much an absolute-level gate depends on calibrated input level.
"""

from __future__ import annotations

import io
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TARGETS = ["dog", "rooster", "pig", "cow", "cat", "hen", "crow", "crying_baby", "sneezing", "clapping",
           "coughing", "laughing", "door_wood_knock", "keyboard_typing", "can_opening", "church_bells",
           "siren", "car_horn", "glass_breaking", "chainsaw"]
BACKGROUNDS = ["rain", "sea_waves", "crackling_fire", "crickets", "wind", "insects", "airplane", "engine"]
SPLIT_FOLDS = {"train": (1, 2, 3), "val": (4,), "test": (5,), "test_gain": (5,)}
SPLIT_SEED = {"train": 1, "val": 2, "test": 3, "test_gain": 3}   # test_gain = test scenes, re-gained
SCENE_SEED_OFFSET = int(os.environ.get("E1_SCENE_SEED_OFFSET", "0"))   # 0 = the E1 scenes; E3 draws a fresh set


@dataclass
class SceneConfig:
    sr: int = 16000
    n_fft: int = 512
    hop: int = 256
    n_frames: int = 250            # about 4 s
    n_mels: int = 64
    fmin: float = 50.0
    fmax: float = 8000.0
    n_targets: tuple = (1, 3)
    n_distractors: tuple = (0, 2)
    snr_db: tuple = (0.0, 20.0)
    bg_rms: float = 0.01
    pink_rel_db: float = -20.0     # pink noise floor relative to the ambient background
    max_event_s: float = 3.0
    trim_db: float = 30.0
    gain_db: float = 0.0           # +- range of a random global gain (test_gain only)

    @property
    def n_samples(self) -> int:
        return (self.n_frames - 1) * self.hop


ESC50_HF = ("ashraq/esc50", ["data/train-00000-of-00002-2f1ab7b824ec751f.parquet",
                             "data/train-00001-of-00002-27425e5c1846b494.parquet"])


def esc50_rows(folds):
    """Yield (category, waveform, sr) for ESC-50 clips in ``folds``.

    Default source: the Hugging Face parquet mirror of ESC-50 (fetched once into the HF cache).
    E1_ESC50_DIR=<dir> reads the original layout (`meta/esc50.csv` + `audio/*.wav`) instead.
    """
    import soundfile as sf
    if os.environ.get("E1_ESC50_DIR"):
        import pandas as pd
        root = Path(os.environ["E1_ESC50_DIR"])
        meta = pd.read_csv(root / "meta" / "esc50.csv")
        for r in meta[meta.fold.isin(folds)].itertuples():
            x, sr = sf.read(root / "audio" / r.filename, dtype="float32", always_2d=True)
            yield r.category, x.mean(1), sr
        return
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    pq_dir = os.environ.get("E1_ESC50_PARQUET")  # optional folder holding the two mirror parquet files
    for f in ESC50_HF[1]:
        src = (Path(pq_dir) / Path(f).name) if pq_dir else hf_hub_download(ESC50_HF[0], f, repo_type="dataset")
        t = pq.read_table(src, columns=["fold", "category", "audio"]).to_pylist()
        for r in t:
            if r["fold"] in folds:
                x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32", always_2d=True)
                yield r["category"], x.mean(1), sr


def _pink(rng, n):
    x = rng.standard_normal(n)
    f = np.fft.rfft(x)
    f /= np.sqrt(np.maximum(np.arange(len(f)), 1))
    y = np.fft.irfft(f, n)
    return y / (np.sqrt(np.mean(y ** 2)) + 1e-12)


def _ramp(n, sr, ramp_s=0.01):
    k = min(n // 2, int(ramp_s * sr))
    r = np.ones(n)
    if k > 0:
        r[:k] = np.linspace(0, 1, k)
        r[-k:] = np.linspace(1, 0, k)
    return r


class Pool:
    """Resampled ESC-50 waveforms of one split, grouped by role."""

    def __init__(self, folds, cfg: SceneConfig):
        import librosa
        self.targets = {c: [] for c in TARGETS}
        self.backgrounds, self.distractors = [], []
        for cat, x, sr in esc50_rows(folds):
            x = librosa.resample(x, orig_sr=sr, target_sr=cfg.sr) if sr != cfg.sr else x
            if cat in BACKGROUNDS:
                if np.sqrt(np.mean(x ** 2)) > 1e-5:
                    self.backgrounds.append(x)
                continue
            y, _ = librosa.effects.trim(x, top_db=cfg.trim_db)
            if len(y) < int(0.1 * cfg.sr) or np.sqrt(np.mean(y ** 2)) < 1e-5:
                continue
            (self.targets[cat] if cat in self.targets else self.distractors).append(y)
        self.target_classes = [c for c in TARGETS if self.targets[c]]


class MelFrontend:
    def __init__(self, cfg: SceneConfig):
        import librosa
        self.cfg = cfg
        self.fb = librosa.filters.mel(sr=cfg.sr, n_fft=cfg.n_fft, n_mels=cfg.n_mels, fmin=cfg.fmin, fmax=cfg.fmax)
        self.win = np.hanning(cfg.n_fft + 1)[:-1]

    def mel_power(self, x):
        c = self.cfg
        pad = np.pad(x, (c.n_fft // 2, c.n_fft // 2))
        idx = np.arange(c.n_fft)[None, :] + c.hop * np.arange(c.n_frames)[:, None]
        return np.abs(np.fft.rfft(pad[idx] * self.win, axis=-1)) ** 2 @ self.fb.T


def _event(rng, x, cfg):
    m = int(cfg.max_event_s * cfg.sr)
    if len(x) > m:
        o = rng.integers(0, len(x) - m)
        x = x[o:o + m]
    x = x * _ramp(len(x), cfg.sr)
    return x / (np.sqrt(np.mean(x ** 2)) + 1e-12)


def make_scene(rng, pool: Pool, cfg: SceneConfig, fe: MelFrontend, with_wave: bool = False):
    n = cfg.n_samples
    b = pool.backgrounds[rng.integers(len(pool.backgrounds))]
    o = rng.integers(0, max(1, len(b) - n))
    bg = np.zeros(n)
    seg = b[o:o + n]
    bg[:len(seg)] = seg
    bg = bg / (np.sqrt(np.mean(bg ** 2)) + 1e-12) * cfg.bg_rms
    bg = bg + _pink(rng, n) * cfg.bg_rms * 10 ** (cfg.pink_rel_db / 20)
    n_t = rng.integers(cfg.n_targets[0], cfg.n_targets[1] + 1)
    n_d = rng.integers(cfg.n_distractors[0], cfg.n_distractors[1] + 1) if pool.distractors else 0
    names = list(rng.choice(pool.target_classes, size=min(n_t, len(pool.target_classes)), replace=False))
    srcs = {}
    for k, name in enumerate(names + [None] * n_d):
        x = pool.targets[name][rng.integers(len(pool.targets[name]))] if name else \
            pool.distractors[rng.integers(len(pool.distractors))]
        x = _event(rng, x, cfg)[:n] * cfg.bg_rms * 10 ** (rng.uniform(*cfg.snr_db) / 20)
        on = rng.integers(0, max(1, n - len(x)))
        y = np.zeros(n)
        y[on:on + len(x)] = x
        key = name if name else f"_d{k}"
        srcs[key] = srcs.get(key, 0) + y
    gain = 10 ** (rng.uniform(-cfg.gain_db, cfg.gain_db) / 20) if cfg.gain_db else 1.0
    mix = (bg + sum(srcs.values())) * gain
    p_src = {k: fe.mel_power(v) for k, v in srcs.items()}
    total = fe.mel_power(bg) + sum(p_src.values())
    gt = np.zeros((len(TARGETS), cfg.n_frames, cfg.n_mels), dtype=bool)
    active = np.zeros((cfg.n_frames, cfg.n_mels), dtype=bool)
    for k, p in p_src.items():
        dom = p > (total - p)
        active |= dom
        if not k.startswith("_d"):
            gt[TARGETS.index(k)] = dom
    labels = np.zeros(len(TARGETS), dtype=np.float32)
    for c in names:
        labels[TARGETS.index(c)] = 1.0
    out = (10 * np.log10(fe.mel_power(mix) + 1e-10)).astype(np.float32), labels, gt, active
    return out + (mix.astype(np.float32),) if with_wave else out


@dataclass
class SceneData:
    logmel: np.ndarray   # (N,T,F) float32 dB
    labels: np.ndarray   # (N,C)
    gt: np.ndarray       # (N,C,T,F) bool
    active: np.ndarray   # (N,T,F) bool


def build_split(split: str, n: int, cfg: SceneConfig | None = None, with_wave: bool = False):
    """Scenes of one split. with_wave=True also returns the mixture waveforms (same scenes, same RNG draws)."""
    cfg = cfg or SceneConfig()
    if split == "test_gain":
        cfg = SceneConfig(**{**cfg.__dict__, "gain_db": 12.0})
    pool = Pool(SPLIT_FOLDS[split], cfg)
    fe = MelFrontend(cfg)
    rng = np.random.default_rng(SPLIT_SEED[split] + SCENE_SEED_OFFSET)
    out = [make_scene(rng, pool, cfg, fe, with_wave) for _ in range(n)]
    d = SceneData(*(np.stack([o[i] for o in out]) for i in range(4)))
    return (d, np.stack([o[4] for o in out])) if with_wave else d


def save(d: SceneData, path: Path):
    np.savez(path, logmel=d.logmel.astype(np.float16), labels=d.labels,
             gt=np.packbits(d.gt, axis=-1), active=np.packbits(d.active, axis=-1), F=d.logmel.shape[-1])


def load(path: Path, gt: bool = True) -> SceneData:
    z = np.load(path)
    Fm = int(z["F"])
    return SceneData(z["logmel"].astype(np.float32), z["labels"],
                     np.unpackbits(z["gt"], axis=-1, count=Fm).astype(bool) if gt else None,
                     np.unpackbits(z["active"], axis=-1, count=Fm).astype(bool))


if __name__ == "__main__":
    d = build_split(sys.argv[1], int(sys.argv[2]))
    print(d.logmel.shape, d.labels.sum(0), d.gt.mean(), d.active.mean())
