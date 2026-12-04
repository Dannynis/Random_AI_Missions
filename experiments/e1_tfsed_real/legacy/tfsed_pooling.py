"""Weak-label T-F segmentation heads, losses and T-F metrics (CPU scale).

Re-implements the training objectives of the TF-SED lineage on one small
U-Net so they can be compared against exact T-F ground truth
(``tfsed_synth.py``):

* ``gwrp99``      TF_SED.ipynb (v1): sigmoid masks -> GWRP(d=0.99) -> clip BCE.
* ``gwrp90``      v2's sharper GWRP(d=0.9), nothing else.
* ``v2``          TF_SED_v2.ipynb: GWRP(0.9) + L1 + TV + absolute-dB energy
                  gate + low-weight negative-class frame loss (the part of
                  v2's frame supervision that needs only clip labels).
* ``gmp`` / ``gap``  global max / average pooling over T x F.
* ``lsp``         linear-softmax pooling, sum(y^2)/sum(y) (Wang et al. 2019).
* ``autopool``    learned per-class softmax temperature (McFee et al. 2018).
* ``v24``         TF_SED_v24_weak.ipynb (pathway-compile): separate GAP clip
                  head + attention map = sigmoid x min-max energy gate^2,
                  trained by focal clip BCE + ranking hinge + max-pool MIL
                  + frequency concentration + TV + L1.
* ``strong``      pixel BCE on the true T-F masks (upper bound, not weak).

All arms share the encoder/decoder, optimiser, schedule and data; only the
head and loss differ.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, asdict, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score


# --------------------------------------------------------------------------
# model

def _block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class TFUNet(nn.Module):
    """Small U-Net: log-mel (B,1,T,F) -> per-class logits (B,C,T,F).

    Also returns the bottleneck features for heads that need a separate clip
    classifier (v24). Channel widths 16-32-64-128, ~0.47 M params.
    """

    def __init__(self, n_classes: int, width: int = 16):
        super().__init__()
        w = width
        self.e1, self.e2, self.e3 = _block(1, w), _block(w, 2 * w), _block(2 * w, 4 * w)
        self.bott = _block(4 * w, 8 * w)
        self.d3 = _block(8 * w + 4 * w, 4 * w)
        self.d2 = _block(4 * w + 2 * w, 2 * w)
        self.d1 = _block(2 * w + w, w)
        self.head = nn.Conv2d(w, n_classes, 1)
        nn.init.constant_(self.head.bias, -2.0)
        self.feat_dim = 8 * w

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(F.avg_pool2d(e1, 2))
        e3 = self.e3(F.avg_pool2d(e2, 2))
        b = self.bott(F.avg_pool2d(e3, 2))
        up = lambda z, ref: F.interpolate(z, size=ref.shape[-2:], mode="nearest")
        d3 = self.d3(torch.cat([up(b, e3), e3], 1))
        d2 = self.d2(torch.cat([up(d3, e2), e2], 1))
        d1 = self.d1(torch.cat([up(d2, e1), e1], 1))
        return self.head(d1), b


# --------------------------------------------------------------------------
# pooling operators (masks (B,C,T,F) in [0,1] -> clip probs (B,C))

def gwrp(masks: torch.Tensor, decay: float) -> torch.Tensor:
    """Global weighted rank pooling (Kong et al. 2019): sorted pixels, weights d^i."""
    flat = masks.flatten(2)
    srt, _ = flat.sort(dim=-1, descending=True)
    w = decay ** torch.arange(srt.shape[-1], dtype=srt.dtype, device=srt.device)
    return (srt * w).sum(-1) / w.sum()


def linear_softmax(masks: torch.Tensor) -> torch.Tensor:
    flat = masks.flatten(2)
    return (flat ** 2).sum(-1) / flat.sum(-1).clamp_min(1e-7)


def autopool(masks: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    flat = masks.flatten(2)
    w = torch.softmax(alpha[None, :, None] * flat, dim=-1)
    return (w * flat).sum(-1)


def power_mean_freq(masks, p=2.0):
    return (masks.pow(p).mean(dim=-1) + 1e-8).pow(1.0 / p)


def aniso_tv(masks, freq_ratio=0.1):
    dt = (masks[:, :, 1:] - masks[:, :, :-1]).abs().mean()
    df = (masks[..., 1:] - masks[..., :-1]).abs().mean()
    return dt + freq_ratio * df


def freq_concentration(attn):
    aF = attn.shape[-1]
    idx = torch.linspace(0, 1, aF, device=attn.device)
    p = attn / attn.sum(-1, keepdim=True).clamp_min(1e-8)
    mu = (p * idx).sum(-1)
    var = (p * (idx - mu[..., None]) ** 2).sum(-1)
    act = (attn.amax(-1) > 0.05).float()
    return (var * act).mean()


def focal_bce(pred, target, gamma=2.0, pos_weight=5.0):
    pred = pred.clamp(1e-6, 1 - 1e-6)
    pt = target * pred + (1 - target) * (1 - pred)
    w = target * pos_weight + (1 - target)
    bce = -(target * pred.log() + (1 - target) * (1 - pred).log())
    return ((1 - pt) ** gamma * w * bce).mean()


def ranking_hinge(scores, y, margin=0.2):
    v = scores[:, None, :] - scores[:, :, None] + margin   # v[b,i,j] = s_j - s_i + m
    pair = y[:, :, None] * (1 - y[:, None, :])            # i positive, j negative
    return (F.relu(v) * pair).sum() / pair.sum().clamp_min(1)


def minmax_gate(x, power=2.0):
    """v24's input energy gate: per-clip min-max normalised log-mel, ^power."""
    e = x[:, 0]
    lo = e.flatten(1).min(1).values[:, None, None]
    hi = e.flatten(1).max(1).values[:, None, None]
    return ((e - lo) / (hi - lo + 1e-8)) ** power


def abs_db_gate(logmel_db, floor, ceil):
    """v2's gate: linear ramp from ``floor`` dB (0) to ``ceil`` dB (1)."""
    return ((logmel_db - floor) / (ceil - floor)).clamp(0, 1)


# --------------------------------------------------------------------------
# arms

ARMS = {
    # name: dict(pool=..., decay=..., gate=..., regs=...)
    "gwrp99": dict(pool="gwrp", decay=0.99),
    "gwrp90": dict(pool="gwrp", decay=0.9),
    "gwrp999": dict(pool="gwrp", decay=0.999),
    "gwrp9999": dict(pool="gwrp", decay=0.9999),
    "gwrp50": dict(pool="gwrp", decay=0.5),
    "v2": dict(pool="gwrp", decay=0.9, gate="absdb", l1=1e-3, tv=0.05, neg_frame=0.1),
    # ablations decomposing v2: gate alone, v2 without gate, v2 at v1's decay
    "gwrp99_gate": dict(pool="gwrp", decay=0.99, gate="absdb"),
    "v2_nogate": dict(pool="gwrp", decay=0.9, l1=1e-3, tv=0.05, neg_frame=0.1),
    "v2_d99": dict(pool="gwrp", decay=0.99, gate="absdb", l1=1e-3, tv=0.05, neg_frame=0.1),
    "gmp": dict(pool="max"),
    "gap": dict(pool="mean"),
    "lsp": dict(pool="lsp"),
    "autopool": dict(pool="autopool"),
    "v24": dict(pool="v24", gate="minmax"),
    "v24_nogate": dict(pool="v24", gate=None),
    "lsp_gate": dict(pool="lsp", gate="minmax"),
    "strong": dict(pool="strong"),
}


class WeakSED(nn.Module):
    """U-Net + pooling head for one arm. forward -> dict(masks, clip)."""

    def __init__(self, arm: str, n_classes: int, gate_db=(0.0, 1.0), width: int = 16):
        super().__init__()
        self.arm, self.spec = arm, ARMS[arm]
        self.net = TFUNet(n_classes, width)
        if self.spec["pool"] == "autopool":
            self.alpha = nn.Parameter(torch.ones(n_classes))
        if self.spec["pool"] == "v24":
            self.clip_head = nn.Linear(self.net.feat_dim, n_classes)
            nn.init.constant_(self.clip_head.bias, -2.0)
        self.gate_db = gate_db  # in normalised-input units for the abs-dB gate

    def forward(self, x):
        logits, b = self.net(x)
        m = torch.sigmoid(logits)
        g = self.spec.get("gate")
        if g == "minmax":
            m = m * minmax_gate(x)[:, None]
        elif g == "absdb":
            m = m * abs_db_gate(x[:, 0], *self.gate_db)[:, None]
        p = self.spec["pool"]
        if p == "gwrp":
            clip = gwrp(m, self.spec["decay"])
        elif p == "max":
            clip = m.flatten(2).amax(-1)
        elif p == "mean":
            clip = m.flatten(2).mean(-1)
        elif p == "lsp":
            clip = linear_softmax(m)
        elif p == "autopool":
            clip = autopool(m, self.alpha)
        elif p == "v24":
            clip = torch.sigmoid(self.clip_head(b.mean((2, 3))))
        elif p == "strong":
            clip = m.flatten(2).amax(-1)
        return dict(masks=m, clip=clip.clamp(1e-6, 1 - 1e-6), logits=logits)

    def loss(self, out, y, gt=None):
        s, m = self.spec, out["masks"]
        p = s["pool"]
        if p == "strong":
            return F.binary_cross_entropy_with_logits(out["logits"], gt.float())
        if p == "v24":  # TF_SED_v24_weak.ipynb train_v24_weak defaults
            clip, mil = out["clip"], m.flatten(2).amax(-1).clamp(1e-6, 1 - 1e-6)
            return (1.5 * focal_bce(clip, y) + 0.5 * ranking_hinge(clip, y)
                    + 0.5 * F.binary_cross_entropy(mil, y) + 0.3 * freq_concentration(m)
                    + 0.01 * aniso_tv(m, freq_ratio=2.0) + 1e-3 * m.mean())
        loss = F.binary_cross_entropy(out["clip"], y)
        if s.get("l1"):
            loss = loss + s["l1"] * m.mean()
        if s.get("tv"):
            loss = loss + s["tv"] * aniso_tv(m)
        if s.get("neg_frame"):
            fr = power_mean_freq(m)                               # (B,C,T)
            w = (1 - y)[:, :, None].expand_as(fr)
            loss = loss + s["neg_frame"] * (F.binary_cross_entropy(fr.clamp(1e-6, 1 - 1e-6),
                                                                   torch.zeros_like(fr), weight=w))
        return loss


# --------------------------------------------------------------------------
# training

@dataclass
class TrainConfig:
    epochs: int = 20
    batch: int = 32
    lr: float = 2e-3
    weight_decay: float = 1e-4
    width: int = 16
    threads: int = 4


def normalise(logmel: np.ndarray, mu: float, sd: float) -> torch.Tensor:
    return torch.from_numpy((logmel - mu) / sd).float()[:, None]


def train_arm(arm: str, train, cfg: TrainConfig, seed: int, mu: float, sd: float,
              gate_db=(0.0, 1.0), log=None) -> WeakSED:
    """Train one arm on ``train`` (a ``SceneData``); returns the model in eval mode."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(cfg.threads)
    C = train.labels.shape[1]
    model = WeakSED(arm, C, gate_db=gate_db, width=cfg.width)
    X = normalise(train.logmel, mu, sd)
    Y = torch.from_numpy(train.labels)
    G = torch.from_numpy(train.gt) if arm == "strong" else None
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    n = len(X)
    steps = cfg.epochs * (n // cfg.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=steps, pct_start=0.1)
    g = torch.Generator().manual_seed(seed)
    model.train()
    t0 = time.time()
    for ep in range(cfg.epochs):
        perm = torch.randperm(n, generator=g)
        tot = 0.0
        for i in range(n // cfg.batch):
            idx = perm[i * cfg.batch:(i + 1) * cfg.batch]
            out = model(X[idx])
            loss = model.loss(out, Y[idx], G[idx] if G is not None else None)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        if log and (ep == cfg.epochs - 1 or ep % 5 == 0):
            log(f"  {arm} s{seed} ep{ep + 1} loss {tot / (n // cfg.batch):.4f} ({time.time() - t0:.0f}s)")
    model.eval()
    return model


@torch.no_grad()
def predict(model: WeakSED, data, mu, sd, batch: int = 64):
    X = normalise(data.logmel, mu, sd)
    masks, clips = [], []
    for i in range(0, len(X), batch):
        o = model(X[i:i + batch])
        masks.append(o["masks"].numpy().astype(np.float16))
        clips.append(o["clip"].numpy())
    return np.concatenate(masks), np.concatenate(clips)


# --------------------------------------------------------------------------
# metrics

@dataclass
class TFMetrics:
    clip_map: float            # macro AP of clip probabilities
    tf_auc: float              # per-class pixel AUC over all test pixels, macro
    tf_disc_auc: float         # positive clips, foreground pixels only: own class vs other events
    frame_auc: float           # per-class frame AUC (max over freq), macro
    iou: float                 # mean IoU over (clip, true class) at the val-chosen threshold
    iou_thr: float
    mass_in_gt: float          # fraction of a true class's mask mass lying on its GT pixels
    per_class: dict = field(default_factory=dict)


def _iou(masks_c, gt_c, thr):
    pred = masks_c >= thr
    inter = (pred & gt_c).sum((1, 2))
    union = (pred | gt_c).sum((1, 2))
    return inter / np.maximum(union, 1)


def choose_iou_threshold(masks, data, grid=None) -> float:
    """Global threshold maximising mean IoU over (clip, true class) pairs on a val set."""
    grid = grid if grid is not None else np.concatenate([np.geomspace(1e-3, 0.05, 8), np.linspace(0.1, 0.9, 17)])
    pairs = np.argwhere(data.labels > 0)
    m = masks[pairs[:, 0], pairs[:, 1]].astype(np.float32)
    gt = data.gt[pairs[:, 0], pairs[:, 1]]
    scores = [_iou(m, gt, t).mean() for t in grid]
    return float(grid[int(np.argmax(scores))])


def _auc(t, s):
    # lab guard (only change to this file): NaN instead of an error when a class has no positives in a small split
    t = np.asarray(t)
    return roc_auc_score(t, s) if 0 < t.mean() < 1 else np.nan


def evaluate(masks, clips, data, iou_thr: float, classes) -> TFMetrics:
    """All T-F metrics for one model's predictions on ``data``."""
    C = data.labels.shape[1]
    per = {}
    tf_aucs, disc_aucs, fr_aucs, mass = [], [], [], []
    for c in range(C):
        mc = masks[:, c].astype(np.float32)
        gc = data.gt[:, c]
        # pixel AUC over all clips (detection + localisation); subsample negatives
        rng = np.random.default_rng(c)
        neg = np.flatnonzero(~gc.ravel())
        neg = rng.choice(neg, size=min(len(neg), 400_000), replace=False)
        pos = np.flatnonzero(gc.ravel())
        s = np.concatenate([mc.ravel()[pos], mc.ravel()[neg]])
        t = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
        tf_aucs.append(_auc(t, s))
        # discriminative AUC: clips containing c, pixels dominated by some event
        pc = data.labels[:, c] > 0
        act = data.active[pc]
        sel_s = mc[pc][act]
        sel_t = gc[pc][act]
        disc_aucs.append(roc_auc_score(sel_t, sel_s) if 0 < sel_t.mean() < 1 else np.nan)
        # frame AUC: GT frame active if >= 2 class pixels dominate
        fr_gt = gc.sum(-1) >= 2
        fr_s = mc.max(-1)
        fr_aucs.append(_auc(fr_gt.ravel(), fr_s.ravel()))
        ms = mc[pc]
        mass.append(float((ms * gc[pc]).sum() / max(ms.sum(), 1e-9)))
        per[classes[c]] = dict(tf_auc=tf_aucs[-1], tf_disc_auc=disc_aucs[-1], frame_auc=fr_aucs[-1],
                               ap=float(average_precision_score(data.labels[:, c], clips[:, c])),
                               iou=float(_iou(mc[pc], gc[pc], iou_thr).mean()), mass_in_gt=mass[-1])
    pairs = np.argwhere(data.labels > 0)
    ious = _iou(masks[pairs[:, 0], pairs[:, 1]].astype(np.float32), data.gt[pairs[:, 0], pairs[:, 1]], iou_thr)
    return TFMetrics(
        clip_map=float(average_precision_score(data.labels, clips, average="macro")),
        tf_auc=float(np.nanmean(tf_aucs)), tf_disc_auc=float(np.nanmean(disc_aucs)),
        frame_auc=float(np.nanmean(fr_aucs)), iou=float(ious.mean()), iou_thr=iou_thr,
        mass_in_gt=float(np.mean(mass)), per_class=per)


def energy_baseline(data, clips, power: float = 2.0) -> np.ndarray:
    """Class-blind control: mask_c = clip prob_c x min-max energy gate^power.

    Answers "is the learned mask better than 'where it is loud'?"
    """
    e = data.logmel
    lo = e.reshape(len(e), -1).min(1)[:, None, None]
    hi = e.reshape(len(e), -1).max(1)[:, None, None]
    g = ((e - lo) / (hi - lo + 1e-8)) ** power
    return (clips[:, :, None, None] * g[:, None]).astype(np.float16)
