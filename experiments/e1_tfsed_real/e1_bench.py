"""E1 bench: weak-label T-F segmentation heads on real-recording scenes.

usage:
  python e1_bench.py build                 # scenes -> $RUN_DIR/ckpt/scenes_<split>.npz (resumable per split)
  python e1_bench.py worker <w> <nw>       # trains/evaluates (arm, seed) jobs w, w+nw, ... (skips finished)
  python e1_bench.py collect               # $RUN_DIR/out/summary.json with the pre-stated criteria

The heads, losses and T-F metrics are the TF-SED lineage's (`legacy/tfsed_pooling.py`, copied unchanged);
only the training loop is new (GPU, mixed precision off, checkpoint per epoch).
env: E1_TINY=1 for a smoke-scale run.
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent / "legacy"))
import tfsed_pooling as tp  # noqa: E402
import e1_scenes as sc       # noqa: E402

# The scenes are 250 frames instead of 128, so GWRP needs a slower decay to keep the same effective
# fraction of pixels: d=0.995 on 250x64 weighs about as many top pixels per unit area as 0.99 on 128x64.
tp.ARMS["gwrp995"] = dict(pool="gwrp", decay=0.995)
tp.ARMS["gwrp995_gate"] = dict(pool="gwrp", decay=0.995, gate="absdb")

TINY = bool(os.environ.get("E1_TINY"))
ARMS = ["gwrp99", "gwrp99_gate", "gwrp995", "gwrp995_gate", "gwrp90", "v2", "gmp", "lsp", "strong"]
SEEDS = [0, 1] if TINY else [0, 1, 2, 3, 4]
N = dict(train=64, val=32, test=32, test_gain=32) if TINY else \
    dict(train=10000, val=1000, test=2000, test_gain=2000)
EPOCHS = 2 if TINY else 30
WIDTH = int(os.environ.get("E1_WIDTH", 8 if TINY else 32))  # E1_WIDTH=64: capacity check
BATCH = 32
LR = 2e-3
RUN = Path(os.environ.get("RUN_DIR", "run_local"))
CK, OUT = RUN / "ckpt", RUN / "out"
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def split_path(s):
    return CK / f"scenes_{s}.npz"


def build():
    CK.mkdir(parents=True, exist_ok=True)
    for s, n in N.items():
        if split_path(s).exists():
            continue
        t0 = time.time()
        d = sc.build_split(s, n)
        tmp = CK / f"scenes_{s}.tmp.npz"
        sc.save(d, tmp)
        tmp.rename(split_path(s))
        print(f"built {s}: {n} scenes, gt frac {d.gt.mean():.4f}, labels/clip {d.labels.sum(1).mean():.2f} "
              f"({time.time() - t0:.0f}s)", flush=True)


def jobs():
    return [(a, s) for s in SEEDS for a in ARMS]


def train(arm, seed, tr, mu, sd, gate_db):
    """GPU version of tp.train_arm with a per-epoch checkpoint (preemption-safe)."""
    ck = CK / f"model_{arm}_s{seed}.pt"
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = tp.WeakSED(arm, tr.labels.shape[1], gate_db=gate_db, width=WIDTH).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    n = len(tr.labels)
    spe = n // BATCH
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * spe, pct_start=0.1)
    start = 0
    if ck.exists():
        st = torch.load(ck, map_location=DEV, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        start = st["epoch"]
    X = tp.normalise(tr.logmel, mu, sd)
    Y = torch.from_numpy(tr.labels)
    G = torch.from_numpy(tr.gt) if arm == "strong" else None
    model.train()
    t0 = time.time()
    for ep in range(start, EPOCHS):
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed * 1000 + ep))
        tot = 0.0
        for i in range(spe):
            idx = perm[i * BATCH:(i + 1) * BATCH]
            out = model(X[idx].to(DEV, non_blocking=True))
            loss = model.loss(out, Y[idx].to(DEV), G[idx].to(DEV) if G is not None else None)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), epoch=ep + 1),
                   ck)
        if ep == EPOCHS - 1 or ep % 5 == 0:
            print(f"  {arm} s{seed} ep{ep + 1} loss {tot / spe:.4f} ({time.time() - t0:.0f}s)", flush=True)
    model.eval()
    return model, ck


@torch.no_grad()
def predict(model, d, mu, sd, batch=64):
    X = tp.normalise(d.logmel, mu, sd)
    m, c = [], []
    for i in range(0, len(X), batch):
        o = model(X[i:i + batch].to(DEV))
        m.append(o["masks"].float().cpu().numpy().astype(np.float16))
        c.append(o["clip"].float().cpu().numpy())
    return np.concatenate(m), np.concatenate(c)


def run_job(arm, seed, data, norm):
    res = CK / f"res_{arm}_s{seed}.json"
    if res.exists():
        return
    tr, va = data["train"], data["val"]
    mu, sd, gate_db = norm
    t0 = time.time()
    model, ck = train(arm, seed, tr, mu, sd, gate_db)
    mv, cv = predict(model, va, mu, sd)
    thr = tp.choose_iou_threshold(mv, va)
    r = dict(arm=arm, seed=seed, iou_thr=thr, train_s=time.time() - t0)
    for s in ("test", "test_gain"):
        mt, ct = predict(model, data[s], mu, sd)
        r[s] = asdict(tp.evaluate(mt, ct, data[s], thr, sc.TARGETS))
        if arm == "gwrp99_gate":   # class-blind energy control, sharing this arm's clip detector
            thr_e = tp.choose_iou_threshold(tp.energy_baseline(va, cv), va)
            r[f"energy_{s}"] = asdict(tp.evaluate(tp.energy_baseline(data[s], ct), ct, data[s], thr_e, sc.TARGETS))
    tmp = res.with_suffix(".tmp")
    tmp.write_text(json.dumps(r, default=float))
    tmp.rename(res)
    ck.unlink(missing_ok=True)   # finished: keep only the result JSON
    print(f"done {arm} s{seed}: test IoU {r['test']['iou']:.3f} disc {r['test']['tf_disc_auc']:.3f} "
          f"gain IoU {r['test_gain']['iou']:.3f} ({time.time() - t0:.0f}s)", flush=True)


def worker(w, nw):
    todo = [j for i, j in enumerate(jobs()) if i % nw == w and not (CK / f"res_{j[0]}_s{j[1]}.json").exists()]
    if not todo:
        return
    need_gt = any(a == "strong" for a, _ in todo)
    data = {s: sc.load(split_path(s), gt=(s != "train" or need_gt)) for s in N}
    tr = data["train"]
    mu, sd = float(tr.logmel.mean()), float(tr.logmel.std())
    gate_db = ((np.percentile(tr.logmel, 50) - mu) / sd, (np.percentile(tr.logmel, 99) - mu) / sd)
    for arm, seed in todo:
        run_job(arm, seed, data, (mu, sd, gate_db))


def _paired(rs, a, b, key, s="test"):
    d = [rs[(a, k)][s][key] - rs[(b, k)][s][key] for k in SEEDS if (a, k) in rs and (b, k) in rs]
    return dict(mean=float(np.mean(d)) if d else None, wins=int(sum(x > 0 for x in d)), n=len(d),
                per_seed=[float(x) for x in d])


def collect():
    OUT.mkdir(parents=True, exist_ok=True)
    rs = {}
    for f in CK.glob("res_*.json"):
        r = json.loads(f.read_text())
        rs[(r["arm"], r["seed"])] = r
        if "energy_test" in r:
            rs[("energy", r["seed"])] = dict(test=r["energy_test"], test_gain=r["energy_test_gain"])
    arms = ARMS + ["energy"]
    table = {}
    for a in arms:
        for s in ("test", "test_gain"):
            v = [rs[(a, k)][s] for k in SEEDS if (a, k) in rs]
            if v:
                table[f"{a}|{s}"] = {m: [float(np.mean([x[m] for x in v])), float(np.std([x[m] for x in v])), len(v)]
                                     for m in ("iou", "tf_disc_auc", "clip_map", "frame_auc", "mass_in_gt")}
    g = _paired(rs, "gwrp99_gate", "gwrp99", "iou")
    g_auc = _paired(rs, "gwrp99_gate", "gwrp99", "tf_disc_auc")
    e = _paired(rs, "gwrp99_gate", "energy", "iou")
    dcy = _paired(rs, "gwrp99", "gwrp90", "iou")
    need = 4 if not TINY else 1
    crit = dict(
        R1_gate=dict(pass_=bool(g["mean"] is not None and g["mean"] >= 0.05 and g["wins"] >= need
                                and g_auc["mean"] >= -0.01), iou=g, disc_auc=g_auc),
        R2_beats_energy=dict(pass_=bool(e["mean"] is not None and e["mean"] >= 0.03 and e["wins"] >= need), iou=e),
        R3_decay=dict(pass_=bool(dcy["mean"] is not None and dcy["mean"] >= 0.05 and dcy["wins"] >= need), iou=dcy),
        D_strong_gap=_paired(rs, "strong", "gwrp99_gate", "iou"),
        D_decay995=_paired(rs, "gwrp995_gate", "gwrp99_gate", "iou"),
        D_gain_shift={a: _paired({(a, k): dict(x=rs[(a, k)]["test_gain"]) for k in SEEDS if (a, k) in rs} |
                                 {("ref", k): dict(x=rs[(a, k)]["test"]) for k in SEEDS if (a, k) in rs},
                                 a, "ref", "iou", s="x") for a in arms},
    )
    per_class = {}
    for a in ("gwrp99_gate", "strong", "energy"):
        v = [rs[(a, k)]["test"]["per_class"] for k in SEEDS if (a, k) in rs]
        if v:
            per_class[a] = {c: float(np.mean([x[c]["iou"] for x in v])) for c in v[0]}
    summ = dict(n_results=len(rs), tiny=TINY, epochs=EPOCHS, width=WIDTH, n=N, criteria=crit, table=table,
                per_class_iou=per_class)
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    print(json.dumps(dict(n=len(rs), R1=crit["R1_gate"]["pass_"], R2=crit["R2_beats_energy"]["pass_"],
                          R3=crit["R3_decay"]["pass_"],
                          iou={k.split("|")[0]: round(v["iou"][0], 3) for k, v in table.items() if k.endswith("|test")}),
                     indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build":
        build()
    elif cmd == "worker":
        worker(int(sys.argv[2]), int(sys.argv[3]))
    elif cmd == "collect":
        collect()
