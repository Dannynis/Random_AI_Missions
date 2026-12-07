# E2: a pretrained audio transformer knows the classes, but fine-tuned on weak labels it still loses to a class-blind energy mask; frozen, it wins

**2026-12-07** · experiment `experiments/e2_tfsed_pretrained` · follows `reports/2026-12-05-e1-tfsed-real`

## Question

E1 found that every weak-label T-F head lost to a class-blind "where it is loud" mask on scenes built from real
ESC-50 recordings. The U-Net was trained from scratch and barely learned the classes (clip mAP 0.56), so E1 could not
tell "weak T-F supervision does not localise" from "the tagger was too weak". E2 runs the same scenes, heads, losses
and metrics on AST base (AudioSet checkpoint) with a light decoder, in three backbone modes: fine-tuned (`ft`),
frozen, and the same architecture from random init (`scratch`). 5 arms × 5 seeds per mode. Each mode ran on one GPU
(5.7 h fine-tuned and 10.5 h random-init on a 48 GB GPU; 6.2 h frozen on an 11 GB GPU).

## Pre-stated criteria (mode `ft`, paired by seed)

- **Q1:** `gwrp995_gate` − its energy control ≥ +0.03 IoU on average and on ≥ 4/5 seeds.
- **Q2:** `strong` − `gwrp995_gate` ≤ 0.105 (half of E1's gap).
- **Q3:** `gwrp995_gate` at `ft` − at `scratch` ≥ +0.03 on average and on ≥ 4/5 seeds.

## Verdict: Q1 FAIL, Q2 FAIL, Q3 PASS (at the bar)

| Criterion | Result | Verdict |
|---|---|---|
| Q1 weak head − energy control (`ft`) | −0.015 (0/5 seeds positive) | FAIL |
| Q2 gap to strong labels (`ft`) | 0.229 (E1: 0.210) | FAIL |
| Q3 `ft` − `scratch` | +0.031; per seed +0.031, +0.023, +0.032, +0.037, +0.031 (4/5 at ≥ 0.03, 5/5 positive) | PASS, just at the bar |

By the reading stated in advance (Q3 passes, Q1 fails), the failure belongs to weak T-F supervision itself, not to
the tagger. Pretraining raised clip mAP from 0.36 (random init) to 0.71, well above E1's 0.56, and the fine-tuned
weak head still did not beat the class-blind mask.

The frozen mode, a descriptive arm, does not fit that reading (next section).

![Modes](fig1_modes.png)

## Test IoU by mode (mean of 5 seeds; std ≤ 0.004 except the ungated arms, ≤ 0.032)

| Arm | frozen | fine-tuned | random init | E1 (U-Net w64) |
|---|---|---|---|---|
| `gwrp995_gate` (weak, under test) | **0.234** | 0.170 | 0.139 | 0.118 |
| its energy control | 0.195 | 0.185 | 0.189 | 0.157 |
| `gwrp995` (no gate) | 0.172 | 0.194 | 0.159 | |
| `strong` | 0.354 | **0.399** | 0.247 | 0.328 |
| clip mAP of `gwrp995_gate` | 0.759 | 0.710 | 0.360 | 0.56 |
| discriminative T-F AUC of `gwrp995_gate` | 0.585 | 0.519 | 0.525 | |
| share of mask mass inside ground truth | 0.73 | 0.35 | 0.63 | |

## The frozen backbone (descriptive, not pre-stated)

- With the backbone fixed, the weak head beats its energy control by **+0.039 IoU on 5/5 seeds** (+0.034 to +0.042),
  which would clear the Q1 bar. The gap to strong labels is 0.120, just above the Q2 bar.
- Fine-tuning the same backbone with the same weak loss lowers the weak head by **−0.064 on 5/5 seeds**, while it
  *raises* the strong-label arm (+0.045). Fine-tuning helps when the labels say where; it hurts when they only say
  what.
- In the frozen mode the level gate helps (+0.062 IoU, 5/5) and raises the discriminative AUC (+0.034). In the
  fine-tuned mode it hurts (−0.024 IoU) and lowers the discriminative AUC by 0.105. In E1 the gate gained +0.024.
- Frozen beats the energy control on 14 of 20 classes (most on rooster, cow, dog, +0.15 to +0.17). Chainsaw, crow
  and clapping lose in every mode; these are broadband or impulsive classes where the loudest bins are the event.
- A ±12 dB level shift costs under 0.015 IoU in every mode.
- One plausible mechanism: fine-tuning on clip tags lets self-attention spread class evidence over all patch tokens.
  The clip score improves, but the per-token map loses locality (mask mass inside ground truth falls from 0.73 to
  0.35). This is a hypothesis, not tested here.

This is a single post-hoc contrast. The frozen run used fewer worker processes on a smaller GPU, with the same
epochs, scenes and seeds. It needs a pre-stated replication before it counts. That replication is E3
(`experiments/e3_tfsed_locality`).

## Prior work

The weakly-supervised object localisation literature in vision usually keeps the backbone frozen and trains a small
head (for example TriLite, arXiv 2602.23120), and frozen first stages are common in sound event detection with
large pretrained models (ATST-SED, arXiv 2309.08153). We found no controlled comparison of frozen against fine-tuned
backbones for weak-label T-F masks scored against exact ground truth.

## Caveats

- One backbone (AST, whose checkpoint was itself fine-tuned on AudioSet tags). The random-init control was not tuned.
- Fixed scene set (2 000 test scenes from E1); seeds vary training only.
- The Q3 pass is at the bar (+0.031 against +0.03), with one seed below it.

## Reproduce

`E2_MODE=ft|frozen|scratch experiments/e2_tfsed_pretrained/run.sh` (one GPU each). Figures:
`python make_figures.py <ft summary.json> <frozen summary.json> <scratch summary.json>`.
