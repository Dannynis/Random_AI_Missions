"""D1b: does redrawing the random ConvNet kernel at every step regularise KRR label learning?

Same images, students, training and evaluation as D1 (`experiments/d1_dd_labels`); only the way the random-feature
kernel is sampled while the labels are learned changes. Kernel arms (`KARMS`):
  fresh2   2 new random ConvNets per step (the D1 / Random-Ideas PR #38 recipe)
  fixed1   one pair of random ConvNets drawn once and kept for all steps
  pool4    4 fixed pairs, cycled
  pool32   32 fixed pairs, cycled
  fresh8   8 new random ConvNets per step (same redraw, lower per-step kernel noise)

Stages (resumable; one file per unit of work under $RUN_DIR/ckpt):
  krr <ds>                      learn labels for every kernel arm and image set, plus the KRR self-check
  worker select|final <wid> <nw>
  choose                        per (ds, student, kernel arm): best of krr_mse / krr_T{2,4,8} on the selection set
  collect                       -> $RUN_DIR/out/summary.json with the pre-stated criteria
Paths come from env only (RUN_DIR, LAB_DATA). D1_TINY=1 for a pipeline check.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "d1_dd_labels"))
import d1_bench as B  # noqa: E402

TINY = B.TINY
DATASETS = ["cifar10"] if TINY else os.environ.get("D1_DATASETS", "cifar10 cifar100").split()
IPC = 10
KARMS = ["fresh2", "fixed1", "pool4"] if TINY else ["fresh2", "fixed1", "pool4", "pool32", "fresh8"]
STUDENTS = ["convnet", "mlp"] if TINY else B.STUDENTS
LABEL_ARMS = ["krr_mse", "krr_T4"] if TINY else ["krr_mse", "krr_T2", "krr_T4", "krr_T8"]
SEL_SET, FINAL_SETS, INITS = B.SEL_SET, B.FINAL_SETS, B.INITS
CKPT, OUT, DEV = B.CKPT, B.OUT, B.DEV
(CKPT / "krr_b").mkdir(parents=True, exist_ok=True)
(CKPT / "runs_b").mkdir(parents=True, exist_ok=True)


def kernel_sampler(karm, C, seed):
    """Returns f(it) -> list of random ConvNets to use at step it."""
    if karm.startswith("fresh"):
        k = int(karm[5:])
        return lambda it: [B.ConvNet(C).to(DEV) for _ in range(k)]
    n_pairs = 1 if karm == "fixed1" else int(karm[4:])
    with torch.random.fork_rng(devices=[0] if DEV == "cuda" else []):
        torch.manual_seed(10_000 + seed)
        pool = [[B.ConvNet(C).to(DEV) for _ in range(2)] for _ in range(n_pairs)]
    return lambda it: pool[it % n_pairs]


def feats(nets, xs, xr):
    fs_l, fr_l = [], []
    with torch.no_grad():
        for f in nets:
            a, b = f.embed(xs), f.embed(xr)
            sc = a.norm(dim=1).mean() + 1e-6
            fs_l.append(a / sc); fr_l.append(b / sc)
    return torch.cat(fs_l, 1), torch.cat(fr_l, 1)


@torch.no_grad()
def krr_acc(nets_list, xs, ys, x, y, bs=1000):
    """Accuracy of the KRR predictor (softmax-averaged over the given kernels) on (x, y)."""
    out = 0
    for nets in nets_list:
        pred = []
        for i in range(0, len(x), bs):
            fs, ft = feats(nets, xs, x[i:i + bs])
            pred.append(B.krr_predict(fs, ys, ft))
        out = out + torch.softmax(10 * torch.cat(pred), 1)
    return float((out.argmax(1) == y).float().mean())


def learn(ds, seed, karm):
    path = CKPT / "krr_b" / f"{ds}_s{seed}_{karm}.pt"
    if path.exists():
        return
    D = B.load(ds)
    C = B.ncls(ds)
    torch.manual_seed(seed)
    idx = B.image_set(ds, IPC, seed)
    xs = D["xtr"][idx]
    y0 = F.one_hot(D["ytr"][idx], C).float() - 1.0 / C
    ys = y0.clone().requires_grad_(True)
    opt = torch.optim.Adam([ys], lr=0.01)
    per = 32 if C == 10 else 10
    ypool = D["ytr"][D["pool"]]
    byc = [D["pool"][ypool == c] for c in range(C)]
    sample = kernel_sampler(karm, C, seed)
    t0, losses = time.time(), []
    for it in range(B.KRR_STEPS):
        real = torch.cat([b[torch.randint(len(b), (per,), device=DEV)] for b in byc])
        fs, fr = feats(sample(it), xs, D["xtr"][real])
        loss = F.cross_entropy(B.krr_predict(fs, ys, fr) * 10.0, D["ytr"][real])
        opt.zero_grad(); loss.backward(); opt.step()
        if it % 100 == 0:
            losses.append((it, float(loss)))
    lab = ys.detach()
    # self-check on the validation split: KRR predictor under the kernels the labels were trained with
    # (up to 4 pairs of the arm; fresh arms: the 4 new draws below) and under 4 new random pairs
    nv = 1000 if TINY else 5000
    xv, yv = D["xtr"][D["val"][:nv]], D["ytr"][D["val"][:nv]]
    torch.manual_seed(20_000 + seed)
    fresh = [[B.ConvNet(C).to(DEV) for _ in range(2)] for _ in range(4)]
    own = fresh if karm.startswith("fresh") else [sample(i) for i in range(1 if karm == "fixed1" else 4)]
    chk = dict(own=krr_acc(own, xs, lab, xv, yv), fresh=krr_acc(fresh, xs, lab, xv, yv),
               onehot_fresh=krr_acc(fresh, xs, y0, xv, yv))
    off = lab.clone()
    off[torch.arange(len(idx), device=DEV), D["ytr"][idx]] = float("nan")
    off = off.cpu().numpy()
    stats = dict(off_min=float(np.nanmin(off)), off_mean=float(np.nanmean(off)), norm=float(lab.norm(dim=1).mean()))
    B.atomic_save({"idx": idx.cpu(), "labels": lab.cpu(), "loss": losses, "check": chk, "stats": stats,
                   "seconds": time.time() - t0}, path)
    print(f"krr {ds} s{seed} {karm}: {time.time() - t0:.0f}s loss {losses[-1]} check {chk} {stats}", flush=True)


def krr_stage(ds):
    for s in [SEL_SET] + FINAL_SETS:
        for k in KARMS:
            learn(ds, s, k)


def build(ds, seed, karm, arm):
    D = B.load(ds)
    kr = torch.load(CKPT / "krr_b" / f"{ds}_s{seed}_{karm}.pt")
    idx = kr["idx"].to(DEV)
    if arm == "hard":
        return idx, D["ytr"][idx], "ce", 1.0
    if arm == "krr_mse":
        return idx, kr["labels"].to(DEV), "mse", 1.0
    return idx, 10.0 * kr["labels"].to(DEV), "kd", float(arm.split("_T")[1])


def run_one(stage, ds, arch, karm, arm, seed, init):
    key = f"{stage}|{ds}|{arch}|{karm}|{arm}|s{seed}|i{init}"
    path = CKPT / "runs_b" / (key.replace("|", "__") + ".json")
    if path.exists():
        return
    D = B.load(ds)
    t0 = time.time()
    idx, y, mode, T = build(ds, seed, karm, arm)
    net = B.train_student(ds, arch, D["xtr"][idx], y, mode, T, init, B.steps_for(IPC))
    x, yy = (D["xtr"][D["val"]], D["ytr"][D["val"]]) if stage == "select" else (D["xte"], D["yte"])
    rec = dict(stage=stage, ds=ds, arch=arch, karm=karm, arm=arm, seed=seed, init=init,
               acc=B.accuracy(net, x, yy), seconds=time.time() - t0)
    B.atomic_save(rec, path, as_json=True)
    print(key, f"{rec['acc']:.4f}", f"{rec['seconds']:.0f}s", flush=True)


def tasks(stage):
    out = []
    for ds in DATASETS:
        for arch in STUDENTS:
            if stage == "select":
                out += [(stage, ds, arch, k, a, SEL_SET, 0) for k in KARMS for a in LABEL_ARMS]
            else:
                ch = json.loads((OUT / "choice_b.json").read_text())
                out += [(stage, ds, arch, "fresh2", "hard", s, i) for s in FINAL_SETS for i in INITS]
                for k in KARMS:
                    a = ch[f"{ds}|{arch}|{k}"]
                    out += [(stage, ds, arch, k, a, s, i) for s in FINAL_SETS for i in INITS]
    return sorted(set(out), key=lambda t: (t[2] != "vit", t))


def worker(stage, wid, nw):
    for j, t in enumerate(tasks(stage)):
        if j % nw == wid:
            run_one(*t)


def runs(stage):
    return [json.loads(p.read_text()) for p in (CKPT / "runs_b").glob(f"{stage}__*.json")]


def choose():
    recs = runs("select")
    ch = {}
    for ds in DATASETS:
        for arch in STUDENTS:
            for k in KARMS:
                cell = {r["arm"]: r["acc"] for r in recs if (r["ds"], r["arch"], r["karm"]) == (ds, arch, k)}
                ch[f"{ds}|{arch}|{k}"] = max(cell, key=cell.get)
    B.atomic_save(ch, OUT / "choice_b.json", as_json=True)
    print(json.dumps(ch, indent=1))


def collect():
    ch = json.loads((OUT / "choice_b.json").read_text())
    acc = {}
    for r in runs("final"):
        if r["arm"] == "hard":
            k = "hard"
        elif ch[f"{r['ds']}|{r['arch']}|{r['karm']}"] == r["arm"]:
            k = r["karm"]
        else:
            continue
        acc.setdefault((r["ds"], r["arch"], k), {})[(r["seed"], r["init"])] = r["acc"]
    keys = [(s, i) for s in FINAL_SETS for i in INITS]

    def vec(ds, arch, k):
        d = acc.get((ds, arch, k), {})
        return [d[x] for x in keys if x in d]

    summary = {"choice": ch, "cells": {}, "check": {}, "criteria": {}}
    for ds in DATASETS:
        for arch in STUDENTS:
            c = {k: dict(mean=float(np.mean(v)), std=float(np.std(v)), n=len(v))
                 for k in KARMS + ["hard"] if (v := vec(ds, arch, k))}
            for k in KARMS[1:]:
                a, b = vec(ds, arch, "fresh2"), vec(ds, arch, k)
                if a and len(a) == len(b):
                    c[f"fresh2_vs_{k}"] = B.paired(a, b)
            summary["cells"][f"{ds}|{arch}"] = c
        for k in KARMS:
            cks = [torch.load(p)["check"] | torch.load(p)["stats"]
                   for p in sorted((CKPT / "krr_b").glob(f"{ds}_s*_{k}.pt"))
                   if not p.name.startswith(f"{ds}_s{SEL_SET}_")]
            summary["check"][f"{ds}|{k}"] = {m: float(np.mean([x[m] for x in cks])) for m in cks[0]} if cks else {}
        # R1: fresh2 beats fixed1 by >= 1 pt with >= 8/10 paired wins on >= 3 of the 4 students
        r1 = [summary["cells"][f"{ds}|{a}"].get("fresh2_vs_fixed1") for a in STUDENTS]
        n1 = sum(1 for p in r1 if p and p["mean"] >= 0.01 and p["wins"] >= 0.8 * p["n"])
        summary["criteria"][f"R1|{ds}"] = dict(students_passing=n1, pass_=n1 >= min(3, len(STUDENTS)))
        # R2: student-mean accuracy non-decreasing fixed1 -> pool4 -> pool32 -> fresh2 (0.3 pt tolerance per step)
        order = [k for k in ("fixed1", "pool4", "pool32", "fresh2") if k in KARMS]
        m = [float(np.mean([summary["cells"][f"{ds}|{a}"][k]["mean"] for a in STUDENTS])) for k in order]
        summary["criteria"][f"R2|{ds}"] = dict(order=order, student_mean=m,
                                               pass_=all(m[i + 1] >= m[i] - 0.003 for i in range(len(m) - 1)))
    B.atomic_save(summary, OUT / "summary.json", as_json=True)
    print(json.dumps(summary["criteria"], indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "krr":
        krr_stage(sys.argv[2])
    elif cmd == "worker":
        worker(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    elif cmd == "choose":
        choose()
    elif cmd == "collect":
        collect()
    else:
        raise SystemExit(f"unknown command {cmd}")
