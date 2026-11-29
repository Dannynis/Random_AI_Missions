"""B7 step 2: a noise/imbalance-aware learned query policy vs DIRECT and the best fixed rule.

Step 1 (reports/2026-11-26-b7-hard-al) showed that TypiClust, the best rule on clean CIFAR, is beaten on hard
pools: Coreset wins long-tailed CIFAR-100 and Margin/BADGE win 40 % symmetric noise. No single fixed rule wins every
regime. Step 2 asks whether a policy that sees *regime features* (how imbalanced the pool looks, how noisy the
labels look) and is meta-trained only on synthetic hard tasks can match the per-regime best rule everywhere and beat
DIRECT, a hand-designed method made for exactly this setting.

Arms (all on the step-1 hard tasks, same seeds, same features and readouts):
  typiclust, coreset, margin, badge   fixed rules (re-run here so every contrast is paired)
  direct                              DIRECT-style one-vs-rest threshold search with minority-first budget
                                      (simplified re-implementation of arXiv 2312.09196, see README)
  policy_b7                           A2 v2 policy features + 4 regime features, GRPO from scratch on synthetic
                                      hard 10-way tasks built from CIFAR-100 classes 0-49 (never on the eval tasks)

    python b7_policy.py train <feat>     # meta-train (resumable)
    python b7_policy.py eval <feat>      # every arm x seed x task (resumable per run)
    python b7_policy.py collect

Env: RUN_DIR, LAB_DATA, AL_TINY=1, B7_NOREGIME=1 (ablation: regime features zeroed), AL_SEEDS (10), AL_ITERS (GRPO iterations, 300), B7_ARMS (comma list, default all).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "a2_al_policy"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import al_lib as L  # noqa: E402
import b7_bench as B  # noqa: E402

TINY = B.TINY
CKPT, OUT = B.RUN_DIR / "ckpt", B.RUN_DIR / "out"
SEEDS = B.SEEDS
BUDGETS = B.BUDGETS
TRAIN_BUDGETS = [10, 20, 40] if TINY else [10, 20, 40, 80, 160, 320]
N_FEAT = len(L.POLICY_FEATURES_V2) + 4
NOREGIME = os.environ.get("B7_NOREGIME") == "1"   # ablation: regime features held at zero (train and eval)


# ----------------------------------------------------------------------------
# DIRECT-style baseline
# ----------------------------------------------------------------------------

def _best_threshold(s_lab: torch.Tensor, pos: torch.Tensor):
    """1-D threshold on scores that minimises class-balanced error of 'score >= t => class c'."""
    o = s_lab.argsort()
    s, p = s_lab[o], pos[o].float()
    n_pos, n_neg = p.sum().clamp_min(1), (1 - p).sum().clamp_min(1)
    # threshold between i-1 and i: below are predicted negative
    fn = torch.cat([torch.zeros(1, device=s.device), p.cumsum(0)])          # positives below
    fp = (1 - p).sum() - torch.cat([torch.zeros(1, device=s.device), (1 - p).cumsum(0)])  # negatives above
    err = fn / n_pos + fp / n_neg
    i = int(err.argmin())
    if i == 0:
        return float(s[0]) - 1e-6
    if i == len(s):
        return float(s[-1]) + 1e-6
    return float(0.5 * (s[i - 1] + s[i]))


def q_direct(task, lab, B_, pred, gen):
    """Per class c (fewest labels first, round robin), order the pool by the probe's p(c|x), find the
    class-balanced optimal separation threshold from the labelled points, and label the unlabelled point
    closest to it. Points already picked this round are excluded. Cold start (no probe yet) is random, as in
    DIRECT."""
    if pred is None or len(lab) == 0:
        return L.q_random(task, lab, B_, pred, gen)
    P = pred(task.X)
    yl = task.y[lab]
    cnt = torch.bincount(yl, minlength=task.n_cls)
    order = torch.argsort(cnt.float() + 1e-3 * torch.rand(task.n_cls, generator=gen).to(cnt.device))
    unl = L._unl_mask(task, lab)
    thr = {}
    picks = []
    k = 0
    while len(picks) < B_:
        c = int(order[k % task.n_cls]); k += 1
        if c not in thr:
            pos = yl == c
            thr[c] = _best_threshold(P[lab, c], pos) if pos.any() else float(P[unl, c].max())
        d = (P[:, c] - thr[c]).abs().masked_fill(~unl, float("inf"))
        j = int(d.argmin())
        if not math.isfinite(float(d[j])):
            break
        picks.append(j); unl[j] = False
    return torch.tensor(picks, device=task.X.device, dtype=torch.long)


# ----------------------------------------------------------------------------
# policy with regime features
# ----------------------------------------------------------------------------

def regime_features(task, cur, pred):
    """4 scalars broadcast to every candidate:
    imbalance of the probe's predicted class histogram over the pool (1 - normalised entropy),
    imbalance of the labelled-set label histogram,
    leave-one-out 1-NN label disagreement among labelled points (rises with label noise),
    the probe's training error on the labelled set (rises with label noise)."""
    n_cls = task.n_cls
    z = torch.zeros(4, device=task.X.device)
    if NOREGIME or pred is None or len(cur) < 2:
        return z
    ph = torch.bincount(pred(task.X).argmax(1), minlength=n_cls).float()
    ph = ph / ph.sum()
    z[0] = 1 - float(-(ph * ph.clamp_min(1e-12).log()).sum()) / math.log(n_cls)
    yl = task.y[cur]
    lh = torch.bincount(yl, minlength=n_cls).float(); lh = lh / lh.sum()
    z[1] = 1 - float(-(lh * lh.clamp_min(1e-12).log()).sum()) / math.log(n_cls)
    S = task.X[cur] @ task.X[cur].T
    S.fill_diagonal_(-2)
    z[2] = float((yl[S.argmax(1)] != yl).float().mean())
    z[3] = float((pred(task.X[cur]).argmax(1) != yl).float().mean())
    return z


def q_policy_b7(policy, sub_batches=4, greedy=True, record=None):
    def q(task, lab, B_, pred, gen, progress=0.0):
        picks = torch.zeros(0, dtype=torch.long, device=task.X.device)
        sizes = [B_ // sub_batches + (1 if i < B_ % sub_batches else 0) for i in range(sub_batches)]
        a = L.round_clusters(task, lab, B_, gen)
        rg = regime_features(task, lab, pred)
        for b in sizes:
            if b == 0:
                continue
            cur = torch.cat([lab, picks])
            f = torch.cat([L.policy_features(task, cur, pred, progress), L.cluster_features(task, cur, a),
                           rg.expand(len(task.X), 4)], 1)
            cand = L._unl_mask(task, cur).nonzero().squeeze(1)
            with torch.no_grad():
                s = policy(f[cand])
            if greedy:
                sel = s.topk(b).indices
            else:
                gmb = -torch.log(-torch.log(torch.rand(len(s), generator=gen).to(s.device).clamp(1e-9, 1 - 1e-9)))
                sel = (s + gmb).topk(b).indices
            if record is not None:
                record.append((f[cand].detach(), sel.detach()))
            picks = torch.cat([picks, cand[sel]])
        return picks
    return q


def synthetic_task(X, y, Xt, yt, rng):
    """A random 10-way task from CIFAR-100 classes 0-49 with a random regime: clean, long-tail
    (rho 10-100), symmetric noise (20-50 %) or asymmetric noise (20-45 %). Test labels stay clean."""
    cl = sorted(rng.choice(50, 10, replace=False).tolist())
    seed = int(rng.integers(1 << 30))
    clt = torch.tensor(cl, device=y.device)
    m, mt = torch.isin(y, clt), torch.isin(yt, clt)
    remap = torch.full((100,), -1, device=y.device, dtype=torch.long)
    remap[clt] = torch.arange(10, device=y.device)
    Xp, yp, Xte, yte = X[m], remap[y[m]], Xt[mt], remap[yt[mt]]
    regime = ["clean", "longtail", "sym", "asym"][int(rng.integers(4))]
    rho = float(rng.uniform(10, 100))
    if regime == "longtail":
        Xl, yl = B.longtail_pool(Xp, yp, 10, seed % 100000, rho=rho)
        if len(Xl) > 3 * TRAIN_BUDGETS[-1] // 2 + 101:   # enough points for the kNN lists and budgets
            Xp, yp = Xl, yl
        else:                                             # only hit on the tiny smoke-test features
            regime = "clean"
    elif regime == "sym":
        yp, _ = B.add_label_noise(yp, 10, seed % 100000, float(rng.uniform(0.2, 0.5)), "sym")
    elif regime == "asym":
        yp, _ = B.add_label_noise(yp, 10, seed % 100000, float(rng.uniform(0.2, 0.45)), "asym")
    return L.Task(Xp, yp, Xte, yte, 10).prepare(seed=seed % 1000), seed, regime


def train(feat):
    d = CKPT / feat; d.mkdir(parents=True, exist_ok=True)
    pt = d / ("policy_b7_noregime.pt" if NOREGIME else "policy_b7.pt")
    iters = 3 if TINY else int(os.environ.get("AL_ITERS", 300))
    G = 4 if TINY else 8
    policy = L.Policy(N_FEAT).to(L.DEV)
    opt = torch.optim.Adam(policy.parameters(), lr=3e-3)
    start, log = 0, []
    if pt.exists():
        blob = torch.load(pt)
        policy.load_state_dict(blob["policy"]); opt.load_state_dict(blob["opt"])
        start, log = blob["iter"], blob["log"]
    if start >= iters:
        return policy.eval()
    X, y, Xt, yt = B.load_feats(feat, "cifar100")
    rng = np.random.default_rng(4242 + start)      # resume: fresh but deterministic stream
    for it in range(start, iters):
        t0 = time.time()
        task, seed, regime = synthetic_task(X, y, Xt, yt, rng)
        rewards, recs = [], []
        for g in range(G):
            rec: list = []
            lin, _ = L.run_episode(task, q_policy_b7(policy, greedy=False, record=rec), TRAIN_BUDGETS,
                                   seed * 31 + g, eval_lp=False)
            rewards.append(L.auc(lin, TRAIN_BUDGETS)); recs.append(rec)
        r = torch.tensor(rewards)
        adv = (r - r.mean()) / (r.std() + 1e-6)
        loss = 0.0
        for a, rec in zip(adv, recs):
            loss = loss - a.item() * sum(L.pl_logprob(policy, f, s) for f, s in rec) / G
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        log.append({"iter": it, "regime": regime, "reward_mean": float(r.mean()), "reward_std": float(r.std()),
                    "seconds": time.time() - t0})
        print(f"rl {it} {regime:8s} reward {r.mean():.4f} +- {r.std():.4f} {time.time() - t0:.1f}s", flush=True)
        if (it + 1) % 10 == 0 or it + 1 == iters:
            torch.save({"policy": policy.state_dict(), "opt": opt.state_dict(), "iter": it + 1, "log": log},
                       str(pt) + ".tmp")
            os.replace(str(pt) + ".tmp", pt)
    return policy.eval()


def evaluate(feat):
    arms = os.environ.get("B7_ARMS", "typiclust,coreset,margin,badge,direct,policy_b7").split(",")
    fns = {m: L.BASELINES[m] for m in arms if m in L.BASELINES}
    if "direct" in arms:
        fns["direct"] = q_direct
    if "policy_b7" in arms:
        fns["policy_b7_noregime" if NOREGIME else "policy_b7"] = q_policy_b7(train(feat), greedy=True)
    for seed in SEEDS:
        tasks, meta = B.hard_tasks(feat, seed)
        for tn, task in tasks.items():
            for m, fn in fns.items():
                B.run_and_save(tn, task, m, fn, seed, feat, meta)
        collect()


def collect():
    rows = [json.loads(p.read_text()) for p in CKPT.rglob("*__*__s*.json")]
    if not rows:
        print("no runs yet"); return
    by = {}
    for r in rows:
        for rd in ("linear", "lp"):
            by.setdefault((r["feat"], r["task"], r["method"], rd), {})[r["seed"]] = r[f"auc_{rd}"]
    summ = {"n_runs": len(rows), "agg": {}, "contrasts": {}}
    for (fe, t, m, rd), v in by.items():
        a = np.array(list(v.values()))
        summ["agg"][f"{fe}|{t}|{m}|{rd}"] = {"mean": float(a.mean()), "std": float(a.std()), "n": len(a)}
    for (fe, t, m, rd), v in by.items():
        if not m.startswith("policy_b7"):
            continue
        for ref in ("typiclust", "direct", "coreset", "margin", "badge"):
            w = by.get((fe, t, ref, rd), {})
            s = sorted(set(v) & set(w))
            if s:
                dd = np.array([v[i] - w[i] for i in s])
                summ["contrasts"][f"{fe}|{t}|{m}-{ref}|{rd}"] = {
                    "mean": float(dd.mean()), "n_pos": int((dd > 0).sum()), "n": len(s)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1))
    print(f"collected {len(rows)} runs")
    for k, v in sorted(summ["contrasts"].items()):
        print(f"  {k}: {v['mean']:+.4f} ({v['n_pos']}/{v['n']})")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "eval"
    feat = sys.argv[2] if len(sys.argv) > 2 else "dinov2-base"
    {"train": lambda: train(feat), "eval": lambda: evaluate(feat), "collect": collect}[cmd]()
