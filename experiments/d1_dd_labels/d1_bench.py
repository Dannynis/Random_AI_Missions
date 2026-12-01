"""D1: learned (KRR) labels vs early-stopped-teacher soft labels on random real CIFAR images,
scored on students of other architectures.

Stages (each resumable; one file per unit of work under $RUN_DIR/ckpt):
  prefetch                 download CIFAR-10/100 once into $LAB_DATA/cifar
  teachers <ds>            train ConvNet and ResNet-18 teachers on the 45k pool, store logits on all
                           50k training images at epochs TEACHER_EPOCHS
  krr <ds>                 learn KRR labels (random-ConvNet features, labels only) for every image set
  worker select|final <wid> <nw> [ds]
                           train students; one JSON per run
  choose                   pick each label family's config on the validation split (selection image set)
  collect                  paired summaries -> $RUN_DIR/out/summary.json

Paths come from env only (RUN_DIR, LAB_DATA). Set D1_TINY=1 for a pipeline check.
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TINY = os.environ.get("D1_TINY") == "1"
DATA = os.environ.get("LAB_DATA", os.path.expanduser("~/lab_data"))
RUN_DIR = Path(os.environ.get("RUN_DIR", "./_run"))
CKPT, OUT = RUN_DIR / "ckpt", RUN_DIR / "out"
for p in (CKPT / "runs", CKPT / "teachers", CKPT / "krr", OUT):
    p.mkdir(parents=True, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

DATASETS = ["cifar10"] if TINY else os.environ.get("D1_DATASETS", "cifar10 cifar100").split()
IPCS = [10] if TINY else [10, 50]
STUDENTS = ["convnet", "resnet18", "vit", "mlp"]
TEACHER_ARCHS = ["convnet", "resnet18"]
TEACHER_EPOCHS = [1, 2] if TINY else [2, 5, 15, 40]
TEMPS = [4] if TINY else [2, 4, 8]
MIX_EPOCHS = [2] if TINY else [5, 15]
SEL_SET = 100                                   # image-set seed used only for selection
FINAL_SETS = [0] if TINY else [0, 1, 2, 3, 4]
INITS = [0] if TINY else [0, 1]
KRR_STEPS = 50 if TINY else 1500
N_VAL = 5000
MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
STD = torch.tensor([0.247, 0.243, 0.261]).view(1, 3, 1, 1)


def ncls(ds):
    return 100 if ds == "cifar100" else 10


# ----------------------------------------------------------------------------- data
_CACHE = {}


def load(ds):
    """Normalised GPU tensors: train (50k), test (10k); fixed pool / val split of train."""
    if ds in _CACHE:
        return _CACHE[ds]
    import torchvision as tv
    C = tv.datasets.CIFAR100 if ds == "cifar100" else tv.datasets.CIFAR10
    root = os.path.join(DATA, "cifar")
    out = []
    for train in (True, False):
        d = C(root, train=train, download=False)
        x = torch.tensor(d.data).permute(0, 3, 1, 2).float().div(255)
        x = ((x - MEAN) / STD).to(DEV)
        out += [x, torch.tensor(d.targets, device=DEV)]
    xtr, ytr, xte, yte = out
    perm = torch.randperm(len(xtr), generator=torch.Generator().manual_seed(0)).to(DEV)
    val, pool = perm[:N_VAL], perm[N_VAL:]
    if TINY:
        pool, val, xte, yte = pool[:5000], val[:1000], xte[:2000], yte[:2000]
    _CACHE[ds] = dict(xtr=xtr, ytr=ytr, xte=xte, yte=yte, pool=pool, val=val)
    return _CACHE[ds]


def image_set(ds, ipc, seed):
    """Indices into the 50k training set: ipc random pool images per class."""
    D = load(ds)
    g = torch.Generator().manual_seed(1000 + seed)
    ypool = D["ytr"][D["pool"]].cpu()
    idx = []
    for c in range(ncls(ds)):
        cand = D["pool"].cpu()[ypool == c]
        idx.append(cand[torch.randperm(len(cand), generator=g)[:ipc]])
    return torch.cat(idx).to(DEV)


def augment(x):
    """Random crop (pad 4, reflect) + horizontal flip, per image, on GPU."""
    n = len(x)
    xp = F.pad(x, (4, 4, 4, 4), mode="reflect")
    ar = torch.arange(32, device=x.device)
    r = torch.randint(0, 9, (n, 1), device=x.device) + ar[None]
    c = torch.randint(0, 9, (n, 1), device=x.device) + ar[None]
    flip = torch.rand(n, 1, device=x.device) < 0.5
    c = torch.where(flip, c.flip(1), c)
    return xp[torch.arange(n, device=x.device)[:, None, None, None],
              torch.arange(3, device=x.device)[None, :, None, None],
              r[:, None, :, None], c[:, None, None, :]]


# ----------------------------------------------------------------------------- models
class ConvNet(nn.Module):
    """Dataset-distillation ConvNet: 3 x [conv3x3 - instance norm - ReLU - avgpool2], width 128."""

    def __init__(self, n_out, width=128, depth=3):
        super().__init__()
        layers, c = [], 3
        for _ in range(depth):
            layers += [nn.Conv2d(c, width, 3, padding=1), nn.GroupNorm(width, width, affine=True),
                       nn.ReLU(inplace=True), nn.AvgPool2d(2)]
            c = width
        self.features = nn.Sequential(*layers, nn.Flatten())
        self.head = nn.Linear(width * (32 >> depth) ** 2, n_out)

    def embed(self, x):
        return self.features(x)

    def forward(self, x):
        return self.head(self.features(x))


def resnet18(n_out):
    import torchvision as tv
    m = tv.models.resnet18(num_classes=n_out)
    m.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    m.maxpool = nn.Identity()
    return m


class ViT(nn.Module):
    """Small ViT: patch 4 (64 tokens), dim 192, depth 6, 3 heads, pre-norm, cls token."""

    def __init__(self, n_out, dim=192, depth=6, heads=3, patch=4):
        super().__init__()
        self.patch = nn.Conv2d(3, dim, patch, patch)
        n = (32 // patch) ** 2
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.randn(1, n + 1, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(dim, heads, 4 * dim, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, n_out)

    def forward(self, x):
        t = self.patch(x).flatten(2).transpose(1, 2)
        t = torch.cat([self.cls.expand(len(t), -1, -1), t], 1) + self.pos
        return self.head(self.norm(self.enc(t))[:, 0])


class MLP(nn.Module):
    def __init__(self, n_out, hidden=1024):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(3072, hidden), nn.ReLU(inplace=True),
                                 nn.Linear(hidden, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, n_out))

    def forward(self, x):
        return self.net(x)


def make(arch, n_out):
    return {"convnet": ConvNet, "resnet18": resnet18, "vit": ViT, "mlp": MLP}[arch](n_out).to(DEV)


@torch.no_grad()
def predict(net, x, bs=1000):
    net.eval()
    with torch.autocast("cuda", torch.bfloat16, enabled=DEV == "cuda"):
        return torch.cat([net(x[i:i + bs]).float() for i in range(0, len(x), bs)])


def accuracy(net, x, y):
    return float((predict(net, x).argmax(1) == y).float().mean())


def atomic_save(obj, path, as_json=False):
    tmp = Path(str(path) + ".tmp")
    if as_json:
        tmp.write_text(json.dumps(obj, indent=1))
    else:
        torch.save(obj, tmp)
    os.replace(tmp, path)


# ----------------------------------------------------------------------------- teachers
def train_teachers(ds):
    D = load(ds)
    C = ncls(ds)
    for arch in TEACHER_ARCHS:
        final = CKPT / "teachers" / f"{ds}_{arch}.pt"
        if final.exists():
            continue
        torch.manual_seed(0)
        net = make(arch, C)
        E = TEACHER_EPOCHS[-1]
        lr = 0.05 if arch == "convnet" else 0.1
        opt = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4, nesterov=True)
        bs = 256
        steps_per = math.ceil(len(D["pool"]) / bs)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=E * steps_per, pct_start=0.15)
        state = CKPT / "teachers" / f"{ds}_{arch}_state.pt"
        logits, accs, start = {}, {}, 0
        if state.exists():
            s = torch.load(state, map_location=DEV)
            net.load_state_dict(s["net"]); opt.load_state_dict(s["opt"]); sched.load_state_dict(s["sched"])
            logits, accs, start = s["logits"], s["accs"], s["epoch"]
        for ep in range(start, E):
            net.train()
            perm = D["pool"][torch.randperm(len(D["pool"]), device=DEV)]
            for k in range(steps_per):
                b = perm[k * bs:(k + 1) * bs]
                with torch.autocast("cuda", torch.bfloat16, enabled=DEV == "cuda"):
                    loss = F.cross_entropy(net(augment(D["xtr"][b])), D["ytr"][b])
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            if ep + 1 in TEACHER_EPOCHS:
                logits[ep + 1] = predict(net, D["xtr"]).half().cpu()
                accs[ep + 1] = {"test": accuracy(net, D["xte"], D["yte"]),
                                "val": accuracy(net, D["xtr"][D["val"]], D["ytr"][D["val"]])}
                print(f"teacher {ds} {arch} ep {ep + 1}: {accs[ep + 1]}", flush=True)
            atomic_save({"net": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                         "logits": logits, "accs": accs, "epoch": ep + 1}, state)
        atomic_save({"logits": logits, "accs": accs}, final)
        state.unlink()


# ----------------------------------------------------------------------------- KRR labels
def krr_predict(fs, ys, ft, reg=1e-3):
    kss = fs @ fs.T
    lam = reg * kss.diagonal().mean()
    alpha = torch.linalg.solve(kss + lam * torch.eye(len(fs), device=fs.device), ys)
    return (ft @ fs.T) @ alpha


def learn_krr_labels(ds, ipc, seed):
    """Labels-only KRR distillation (Random-Ideas PR #38 recipe, lifted to CIFAR): two random
    ConvNets per step, linear-kernel KRR on their normalised features, CE on 10 x prediction."""
    path = CKPT / "krr" / f"{ds}_ipc{ipc}_s{seed}.pt"
    if path.exists():
        return
    D = load(ds)
    C = ncls(ds)
    torch.manual_seed(seed)
    idx = image_set(ds, ipc, seed)
    xs = D["xtr"][idx]
    ys = (F.one_hot(D["ytr"][idx], C).float() - 1.0 / C).requires_grad_(True)
    opt = torch.optim.Adam([ys], lr=0.01)
    per = 32 if C == 10 else 10
    ypool = D["ytr"][D["pool"]]
    byc = [D["pool"][ypool == c] for c in range(C)]
    t0, losses = time.time(), []
    for it in range(KRR_STEPS):
        real = torch.cat([b[torch.randint(len(b), (per,), device=DEV)] for b in byc])
        xr, yr = D["xtr"][real], D["ytr"][real]
        fs_l, fr_l = [], []
        with torch.no_grad():
            for _ in range(2):
                f = ConvNet(C).to(DEV)
                a, b = f.embed(xs), f.embed(xr)
                sc = a.norm(dim=1).mean() + 1e-6
                fs_l.append(a / sc); fr_l.append(b / sc)
        pred = krr_predict(torch.cat(fs_l, 1), ys, torch.cat(fr_l, 1))
        loss = F.cross_entropy(pred * 10.0, yr)
        opt.zero_grad(); loss.backward(); opt.step()
        if it % 100 == 0:
            losses.append((it, float(loss)))
    atomic_save({"idx": idx.cpu(), "labels": ys.detach().cpu(), "loss": losses,
                 "seconds": time.time() - t0}, path)
    print(f"krr {ds} ipc{ipc} s{seed}: {time.time() - t0:.0f}s loss {losses[-1]}", flush=True)


def krr_stage(ds):
    for ipc in IPCS:
        for s in [SEL_SET] + FINAL_SETS:
            learn_krr_labels(ds, ipc, s)


# ----------------------------------------------------------------------------- label arms
_TL = {}


def teacher_logits(ds, arch, ep):
    if (ds, arch) not in _TL:
        _TL[(ds, arch)] = torch.load(CKPT / "teachers" / f"{ds}_{arch}.pt")["logits"]
    return _TL[(ds, arch)][ep].float().to(DEV)


def build_labels(ds, ipc, seed, arm):
    """arm: 'hard' | 'krr_mse' | 'krr_T{T}' | 't{arch}_e{ep}_T{T}' | 'mix_e{ep}_T{T}'.
    Returns (idx, targets, mode, T)."""
    D = load(ds)
    kr = torch.load(CKPT / "krr" / f"{ds}_ipc{ipc}_s{seed}.pt")
    idx = kr["idx"].to(DEV)
    if arm == "hard":
        return idx, D["ytr"][idx], "ce", 1.0
    if arm == "krr_mse":
        return idx, kr["labels"].to(DEV), "mse", 1.0
    T = float(arm.split("_T")[1])
    if arm.startswith("krr_"):
        return idx, 10.0 * kr["labels"].to(DEV), "kd", T
    ep = int(arm.split("_e")[1].split("_")[0])
    if arm.startswith("mix_"):
        k = 10.0 * kr["labels"].to(DEV)
        t = teacher_logits(ds, "convnet", ep)[idx]
        k = k - k.mean(1, keepdim=True); t = t - t.mean(1, keepdim=True)
        t = t * (k.norm(dim=1).mean() / (t.norm(dim=1).mean() + 1e-6))
        return idx, 0.5 * k + 0.5 * t, "kd", T
    arch = "convnet" if arm.startswith("tconvnet") else "resnet18"
    return idx, teacher_logits(ds, arch, ep)[idx], "kd", T


def select_arms():
    arms = ["hard", "krr_mse"] + [f"krr_T{T}" for T in TEMPS]
    for a in TEACHER_ARCHS:
        arms += [f"t{a}_e{e}_T{T}" for e in TEACHER_EPOCHS for T in TEMPS]
    arms += [f"mix_e{e}_T{T}" for e in MIX_EPOCHS for T in TEMPS]
    return arms


FAMILIES = {"hard": "hard", "krr": "krr_", "tconvnet": "tconvnet_", "tresnet18": "tresnet18_", "mix": "mix_"}


def family_of(arm):
    for f, p in FAMILIES.items():
        if arm == p or (p.endswith("_") and arm.startswith(p)):
            return f
    raise ValueError(arm)


# ----------------------------------------------------------------------------- students
def train_student(ds, arch, x, y, mode, T, init, steps):
    torch.manual_seed(init)
    net = make(arch, ncls(ds))
    if arch == "vit":
        opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=0.05)
    else:
        opt = torch.optim.SGD(net.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    n, bs = len(x), 256
    net.train()
    for _ in range(steps):
        b = torch.randint(n, (bs,), device=DEV) if n > bs else torch.arange(n, device=DEV)
        with torch.autocast("cuda", torch.bfloat16, enabled=DEV == "cuda"):
            out = net(augment(x[b])).float()
        if mode == "ce":
            loss = F.cross_entropy(out, y[b])
        elif mode == "mse":
            loss = ((out - y[b]) ** 2).sum(1).mean()
        else:
            loss = F.kl_div(F.log_softmax(out / T, 1), F.softmax(y[b] / T, 1), reduction="batchmean") * T * T
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if not torch.isfinite(loss):
            break
    return net


def steps_for(ipc):
    return 50 if TINY else (1000 if ipc == 10 else 2000)


def run_one(stage, ds, ipc, arch, arm, seed, init):
    key = f"{stage}|{ds}|ipc{ipc}|{arch}|{arm}|s{seed}|i{init}"
    path = CKPT / "runs" / (key.replace("|", "__") + ".json")
    if path.exists():
        return
    D = load(ds)
    t0 = time.time()
    idx, y, mode, T = build_labels(ds, ipc, seed, arm)
    net = train_student(ds, arch, D["xtr"][idx], y, mode, T, init, steps_for(ipc))
    if stage == "select":
        acc = accuracy(net, D["xtr"][D["val"]], D["ytr"][D["val"]])
    else:
        acc = accuracy(net, D["xte"], D["yte"])
    rec = dict(stage=stage, ds=ds, ipc=ipc, arch=arch, arm=arm, seed=seed, init=init, acc=acc,
               seconds=time.time() - t0)
    atomic_save(rec, path, as_json=True)
    print(key, f"{acc:.4f}", f"{rec['seconds']:.0f}s", flush=True)


def tasks(stage, only_ds=None):
    out = []
    for ds in DATASETS:
        if only_ds and ds != only_ds:
            continue
        for ipc in IPCS:
            for arch in STUDENTS:
                if stage == "select":
                    out += [(stage, ds, ipc, arch, a, SEL_SET, 0) for a in select_arms()]
                else:
                    ch = json.loads((OUT / "choice.json").read_text())[f"{ds}|ipc{ipc}|{arch}"]
                    for a in ch.values():
                        out += [(stage, ds, ipc, arch, a, s, i) for s in FINAL_SETS for i in INITS]
    # heavy cells first, spread across workers
    return sorted(set(out), key=lambda t: (-t[2], t))


def worker(stage, wid, nw, only_ds=None):
    for k, t in enumerate(tasks(stage, only_ds)):
        if k % nw == wid:
            run_one(*t)


def read_runs(stage):
    return [json.loads(p.read_text()) for p in (CKPT / "runs").glob(f"{stage}__*.json")]


def choose():
    """Per (ds, ipc, student) and label family: the config with the highest validation accuracy
    on the selection image set. 'tbest' is the better of the two teacher families."""
    recs = read_runs("select")
    choice, table = {}, {}
    for ds in DATASETS:
        for ipc in IPCS:
            for arch in STUDENTS:
                cell = {r["arm"]: r["acc"] for r in recs if (r["ds"], r["ipc"], r["arch"]) == (ds, ipc, arch)}
                ch = {}
                for f in FAMILIES:
                    cand = {a: v for a, v in cell.items() if family_of(a) == f}
                    if cand:
                        ch[f] = max(cand, key=cand.get)
                choice[f"{ds}|ipc{ipc}|{arch}"] = ch
                table[f"{ds}|ipc{ipc}|{arch}"] = cell
    atomic_save(choice, OUT / "choice.json", as_json=True)
    atomic_save(table, OUT / "select_val.json", as_json=True)
    print(json.dumps(choice, indent=1))


def paired(a, b):
    a, b = np.asarray(a), np.asarray(b)
    d = a - b
    rng = np.random.default_rng(0)
    bs = [rng.choice(d, len(d)).mean() for _ in range(2000)]
    return dict(mean=float(d.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                wins=int((d > 0).sum()), n=int(len(d)))


def collect():
    choice = json.loads((OUT / "choice.json").read_text())
    sel = json.loads((OUT / "select_val.json").read_text())
    recs = read_runs("final")
    teach = {}
    for ds in DATASETS:
        p = CKPT / "teachers" / f"{ds}_{TEACHER_ARCHS[0]}.pt"
        if p.exists():
            teach[ds] = {a: torch.load(CKPT / "teachers" / f"{ds}_{a}.pt")["accs"] for a in TEACHER_ARCHS}
    summary = {"choice": choice, "teachers": teach, "cells": {}}
    for cell, ch in choice.items():
        ds, ipc, arch = cell.split("|")
        ipc = int(ipc[3:])
        # tbest: the teacher family with the higher validation accuracy
        tf = max(("tconvnet", "tresnet18"), key=lambda f: sel[cell].get(ch.get(f, ""), -1))
        ch = dict(ch, tbest=ch[tf])
        acc = {}
        for f, a in ch.items():
            rs = sorted((r for r in recs if (r["ds"], r["ipc"], r["arch"], r["arm"]) == (ds, ipc, arch, a)),
                        key=lambda r: (r["seed"], r["init"]))
            acc[f] = [r["acc"] for r in rs]
        n = min(len(v) for v in acc.values())
        c = {"arm": ch, "n": n,
             "mean": {f: float(np.mean(v)) if v else None for f, v in acc.items()},
             "std": {f: float(np.std(v)) if v else None for f, v in acc.items()}}
        if n:
            c["krr_vs_tbest"] = paired(acc["krr"][:n], acc["tbest"][:n])
            c["mix_vs_tbest"] = paired(acc["mix"][:n], acc["tbest"][:n])
            c["krr_vs_hard"] = paired(acc["krr"][:n], acc["hard"][:n])
            c["tbest_vs_hard"] = paired(acc["tbest"][:n], acc["hard"][:n])
        summary["cells"][cell] = c
    # pre-stated criteria (README)
    crit = {}
    for ds in DATASETS:
        c10 = [summary["cells"].get(f"{ds}|ipc10|{a}", {}) for a in ("resnet18", "vit", "mlp")]
        ok = [x.get("krr_vs_tbest", {}) for x in c10]
        crit[f"D1|{ds}"] = sum(1 for p in ok if p and p["mean"] >= 0.01 and p["wins"] >= 0.8 * p["n"])
        m = summary["cells"].get(f"{ds}|ipc10|convnet", {}).get("mix_vs_tbest", {})
        crit[f"D2|{ds}"] = bool(m and m["mean"] >= 0.005 and m["wins"] >= 0.8 * m["n"])
    summary["criteria"] = crit
    atomic_save(summary, OUT / "summary.json", as_json=True)
    print(json.dumps(crit, indent=1))


def prefetch():
    import torchvision as tv
    root = os.path.join(DATA, "cifar")
    for C in (tv.datasets.CIFAR10, tv.datasets.CIFAR100):
        C(root, train=True, download=True); C(root, train=False, download=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prefetch":
        prefetch()
    elif cmd == "teachers":
        train_teachers(sys.argv[2])
    elif cmd == "krr":
        krr_stage(sys.argv[2])
    elif cmd == "worker":
        worker(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5] if len(sys.argv) > 5 else None)
    elif cmd == "choose":
        choose()
    elif cmd == "collect":
        collect()
    else:
        raise SystemExit(f"unknown command {cmd}")
