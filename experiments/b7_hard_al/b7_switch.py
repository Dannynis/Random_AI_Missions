"""B7 step 3: detect the regime, then apply a fixed rule (no learned query policy).

Step 2 closed the learned-policy direction, but the regime features carried signal. This step
asks if a plain two-stage rule closes the gap to the per-regime best rule:
  1. calibrate (synthetic tasks only, CIFAR-100 classes 0-49, the step-2 generator):
     - for each regime, the best of {typiclust, coreset, margin, badge} by mean AUC -> rule map;
     - a 4-way logistic regime classifier on the 4 step-2 regime features + log budget,
       recorded along TypiClust episodes.
  2. evaluate on the step-1 hard pools (10 seeds):
     switch        round 1 TypiClust, then classifier -> rule map, re-decided every round
     switch_oracle the true regime -> rule map (upper bound for the detector)
     and the four fixed rules.
Nothing in step 1 uses the evaluation pools. Env as b7_policy.py; B7_CAL_TASKS (per regime, default 12).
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
import b7_policy as P  # noqa: E402

TINY = B.TINY
CKPT, OUT = B.RUN_DIR / "ckpt", B.RUN_DIR / "out"
REGIMES = ["clean", "longtail", "sym", "asym"]
RULES = ["typiclust", "coreset", "margin", "badge"]
N_CAL = 2 if TINY else int(os.environ.get("B7_CAL_TASKS", 12))
TASK_REGIME = {"c100_longtail": "longtail", "c10_sym40": "sym", "c10_asym40": "asym"}


def feat_vec(task, lab, pred):
    z = P.regime_features(task, lab, pred)
    return torch.cat([z, torch.tensor([math.log(max(len(lab), 1)) / math.log(1000)], device=z.device)])


def calibrate(feat):
    path = CKPT / feat / "switch_calib.json"
    if path.exists():
        return json.loads(path.read_text())
    path.parent.mkdir(parents=True, exist_ok=True)
    part = CKPT / feat / "switch_calib_partial.json"
    st = json.loads(part.read_text()) if part.exists() else {"tasks": []}
    X, y, Xt, yt = B.load_feats(feat, "cifar100")
    rng = np.random.default_rng(777)
    have = {r: 0 for r in REGIMES}
    k, draws = 0, 0
    while min(have.values()) < N_CAL and draws < 50 * N_CAL * len(REGIMES):
        draws += 1
        task, seed, regime = P.synthetic_task(X, y, Xt, yt, rng)
        if have[regime] >= N_CAL:
            continue
        have[regime] += 1
        k += 1
        if k <= len(st["tasks"]):
            continue                                       # resume: already done (same rng stream)
        t0 = time.time()
        rec = {"regime": regime, "auc": {}, "feats": []}
        for m in RULES:
            fn = L.BASELINES[m]
            if m == "typiclust":
                def fn(task, lab, B_, pred, gen, _f=L.BASELINES[m], _r=rec):
                    if pred is not None and len(lab) >= 2:
                        _r["feats"].append(feat_vec(task, lab, pred).tolist())
                    return _f(task, lab, B_, pred, gen)
            lin, _ = L.run_episode(task, fn, P.TRAIN_BUDGETS, seed, eval_lp=False)
            rec["auc"][m] = L.auc(lin, P.TRAIN_BUDGETS)
        st["tasks"].append(rec)
        part.write_text(json.dumps(st))
        print(f"cal {k} {regime:8s} " + " ".join(f"{m} {v:.4f}" for m, v in rec["auc"].items())
              + f" {time.time() - t0:.0f}s", flush=True)
    rule_map = {}
    for r in REGIMES:
        ts = [t for t in st["tasks"] if t["regime"] == r]
        if not ts:                 # only on the tiny smoke-test features
            rule_map[r] = "typiclust"; continue
        a = {m: float(np.mean([t["auc"][m] for t in ts])) for m in RULES}
        rule_map[r] = max(a, key=a.get)
    Xf = torch.tensor([f for t in st["tasks"] for f in t["feats"]])
    yf = torch.tensor([REGIMES.index(t["regime"]) for t in st["tasks"] for _ in t["feats"]])
    mu, sd = Xf.mean(0), Xf.std(0) + 1e-6
    W = torch.zeros(Xf.shape[1], 4, requires_grad=True)
    b = torch.zeros(4, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], max_iter=200)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(((Xf - mu) / sd) @ W + b, yf) + 1e-3 * (W ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    train_acc = float(((((Xf - mu) / sd) @ W + b).argmax(1) == yf).float().mean())
    out = {"rule_map": rule_map, "W": W.detach().tolist(), "b": b.detach().tolist(), "mu": mu.tolist(),
           "sd": sd.tolist(), "train_acc": train_acc, "n_feats": len(Xf),
           "rule_auc": {r: {m: float(np.mean([t["auc"][m] for t in st["tasks"] if t["regime"] == r]))
                            for m in RULES} for r in REGIMES if have[r]}}
    path.write_text(json.dumps(out, indent=1))
    print("calibration:", json.dumps({k: out[k] for k in ("rule_map", "train_acc", "n_feats")}), flush=True)
    return out


def make_switch(cal, oracle_regime=None, log=None):
    W, b = torch.tensor(cal["W"]), torch.tensor(cal["b"])
    mu, sd = torch.tensor(cal["mu"]), torch.tensor(cal["sd"])

    def q(task, lab, B_, pred, gen):
        if oracle_regime is not None:
            regime = oracle_regime
        elif pred is None or len(lab) < 2:
            regime = None
        else:
            f = feat_vec(task, lab, pred).cpu()
            regime = REGIMES[int((((f - mu) / sd) @ W + b).argmax())]
        rule = "typiclust" if regime is None else cal["rule_map"][regime]
        if log is not None:
            log.append((len(lab), regime, rule))
        return L.BASELINES[rule](task, lab, B_, pred, gen)
    return q


def evaluate(feat):
    cal = calibrate(feat)
    decisions = {}
    for seed in B.SEEDS:
        tasks, meta = B.hard_tasks(feat, seed)
        for tn, task in tasks.items():
            for m in RULES:
                B.run_and_save(tn, task, m, L.BASELINES[m], seed, feat, meta)
            lg: list = []
            B.run_and_save(tn, task, "switch", make_switch(cal, log=lg), seed, feat, meta)
            if lg:
                decisions[f"{tn}|s{seed}"] = lg
            if tn in TASK_REGIME:
                B.run_and_save(tn, task, "switch_oracle", make_switch(cal, oracle_regime=TASK_REGIME[tn]),
                               seed, feat, meta)
        dp = CKPT / feat / "switch_decisions.json"
        old = json.loads(dp.read_text()) if dp.exists() else {}
        old.update(decisions)
        dp.write_text(json.dumps(old))
        collect(feat)


def collect(feat="dinov2-base"):
    rows = [json.loads(p.read_text()) for p in (CKPT / feat).glob("*__*__s*.json")]
    by = {}
    for r in rows:
        for rd in ("linear", "lp"):
            by.setdefault((r["task"], r["method"], rd), {})[r["seed"]] = r[f"auc_{rd}"]
    summ = {"agg": {}, "contrasts": {}, "criteria": {}}
    for (t, m, rd), v in by.items():
        a = np.array(list(v.values()))
        summ["agg"][f"{t}|{m}|{rd}"] = {"mean": float(a.mean()), "std": float(a.std()), "n": len(a)}
    tasks = sorted({t for t, _, _ in by})
    for t in tasks:
        for rd in ("linear", "lp"):
            fixed = {m: np.mean(list(by.get((t, m, rd), {0: np.nan}).values())) for m in RULES}
            best = max(fixed, key=lambda m: -np.inf if np.isnan(fixed[m]) else fixed[m])
            for arm in ("switch", "switch_oracle"):
                v = by.get((t, arm, rd), {})
                for ref in ("typiclust", best):
                    w = by.get((t, ref, rd), {})
                    s = sorted(set(v) & set(w))
                    if s:
                        dd = np.array([v[i] - w[i] for i in s])
                        summ["contrasts"][f"{t}|{arm}-{ref}|{rd}"] = {
                            "mean": float(dd.mean()), "n_pos": int((dd > 0).sum()), "n": len(s),
                            "ref_is_best_fixed": ref == best}
    # pre-stated S1/S2 (linear readout, switch arm)
    s1_hits, s1_bad, s2_ok = 0, False, True
    for t in tasks:
        c = summ["contrasts"].get(f"{t}|switch-typiclust|linear")
        if c:
            s1_hits += c["mean"] >= 0.01 and c["n_pos"] >= 0.8 * c["n"]
            s1_bad |= c["mean"] < -0.005
        bc = [v for k, v in summ["contrasts"].items()
              if k.startswith(f"{t}|switch-") and k.endswith("|linear") and v["ref_is_best_fixed"]]
        if bc:
            s2_ok &= bc[0]["mean"] >= -0.01
    summ["criteria"] = {"S1": bool(s1_hits >= 2 and not s1_bad), "S1_hits": int(s1_hits), "S2": bool(s2_ok)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary_switch.json").write_text(json.dumps(summ, indent=1))
    for k in ("switch_calib.json", "switch_decisions.json"):
        p = CKPT / feat / k
        if p.exists():
            (OUT / k).write_text(p.read_text())
    print(json.dumps(summ["criteria"]))
    for k, v in sorted(summ["contrasts"].items()):
        print(f"  {k}: {v['mean']:+.4f} ({v['n_pos']}/{v['n']})")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "eval"
    feat = sys.argv[2] if len(sys.argv) > 2 else "dinov2-base"
    {"calibrate": lambda: calibrate(feat), "eval": lambda: evaluate(feat), "collect": lambda: collect(feat)}[cmd]()
