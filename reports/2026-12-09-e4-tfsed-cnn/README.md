# E4: on a CNN tagger, fine-tuning does not destroy weak-label T-F localisation; the E3 damage is transformer-specific

**2026-12-09** · experiment `experiments/e4_tfsed_cnn` · follows `reports/2026-12-08-e3-tfsed-locality`

## Question

E3 showed that fine-tuning AST (a ViT-style audio transformer) on clip tags drops its weak-label T-F head from
0.234 to 0.170 IoU, below a class-blind energy mask. Does the same happen with a CNN tagger, whose receptive
fields are local? E4 runs the E3 protocol unchanged on PANNs CNN14 (16 kHz AudioSet checkpoint): frozen, last 2
blocks fine-tuned (`top2`), all fine-tuned (`ft`). Each runs on the E2 scenes (offset 0) and E3's fresh scene set
(offset 100), with `gwrp995_gate` plus its energy control and `strong`, 5 seeds. Three runs of 3.7 to 4.8 h, one GPU
each (two 48 GB GPUs and one 11 GB GPU).

## Pre-stated criteria (paired by seed)

- **C1:** `frozen@0` weak head − its energy control ≥ +0.03 IoU on average, positive on ≥ 4/5 seeds.
- **C2:** `frozen@0` − `ft@0` ≥ +0.03, positive on ≥ 4/5 seeds.
- **C3:** the same as C2 on the fresh set.
- Reading stated in advance: if C1 fails, CNN14's frozen features do not localise better than energy, and C2 is read
  only descriptively.

## Verdict: C1 FAIL, C2 FAIL, C3 FAIL

| Criterion | Result | Verdict |
|---|---|---|
| C1 frozen − energy (E2 scenes) | +0.013; per seed +0.013, +0.011, +0.014, +0.012, +0.013 (5/5 positive, below the bar) | FAIL |
| C2 frozen − fine-tuned (E2 scenes) | −0.006; per seed −0.008, −0.006, −0.004, −0.005, −0.008 (0/5) | FAIL |
| C3 frozen − fine-tuned (fresh scenes) | −0.006; per seed −0.010, −0.006, −0.003, −0.008, −0.004 (0/5) | FAIL |

C2 and C3 fail in the opposite direction from AST: on CNN14, fine-tuning slightly *helps* the weak head, on every
seed and both scene sets. Under the pre-stated reading (C1 fails), C2 and C3 are descriptive. The descriptive
contrast with AST is still sharp, because the effect has the opposite sign and every seed agrees.

![CNN14 vs AST](fig1_cnn_vs_ast.png)

*Left: weak-head IoU per backbone training mode on the E2 scenes (bars; dots are seeds), with the energy control
(black ticks). Middle: weak head − energy control per seed (dashed: the +0.03 bar). Right: weak-head IoU against
the share of mask mass inside the ground truth (run means).*

## All configurations (`gwrp995_gate` unless noted, means over 5 seeds)

| Backbone, mode, scenes | Weak head IoU | Energy | Weak − energy | Strong labels | Mass in GT | Clip mAP |
|---|---|---|---|---|---|---|
| CNN14 frozen, E2 | 0.201 | 0.188 | +0.013 | 0.325 | 0.64 | 0.72 |
| CNN14 frozen, fresh | 0.205 | 0.183 | +0.021 | 0.325 | 0.63 | 0.72 |
| CNN14 top2, E2 | 0.203 | 0.185 | +0.018 | 0.330 | 0.55 | 0.70 |
| CNN14 top2, fresh | 0.207 | 0.181 | +0.026 | 0.330 | 0.55 | 0.71 |
| CNN14 fine-tuned, E2 | 0.207 | 0.186 | +0.021 | 0.337 | 0.55 | 0.72 |
| CNN14 fine-tuned, fresh | 0.211 | 0.181 | +0.030 | 0.335 | 0.54 | 0.72 |
| AST frozen, E2 (E2 run) | 0.234 | 0.195 | +0.039 | 0.354 | 0.73 | 0.76 |
| AST fine-tuned, E2 (E2 run) | 0.170 | 0.185 | −0.015 | 0.399 | 0.35 | 0.71 |

## What this says

- **The E3 damage is specific to the transformer.** Fine-tuning moves AST's weak head by −0.064 and CNN14's by
  +0.006, under the same bench, data, heads, epochs and learning rates. This is consistent with the token-mixing
  explanation: clip-level training lets self-attention spread class evidence across patch tokens, while a CNN's
  receptive fields keep evidence local. E4 does not test the mechanism itself; that is E5.
- **The CNN's frozen features localise worse than AST's.** CNN14 frozen beats energy by only +0.013 (AST +0.039).
  The best weak-label T-F mask in the whole line is still frozen AST (0.234 to 0.240).
- **CNN masks spread too, but IoU does not suffer.** Fine-tuning lowers CNN14's mask mass inside the ground truth
  from 0.64 to 0.55, yet IoU rises slightly. On AST the mass falls from 0.73 to 0.35 and IoU falls with it.
- **Clip mAP does not separate the cases.** CNN14 keeps mAP at 0.72 when fine-tuned. AST loses 0.05. Overfitting
  as such cannot be ruled out for AST, but E3's lr/10 run already showed locality falling with mAP held.
- **Practical rule, refined:** freeze a pretrained *transformer* backbone for weak-label T-F masks; a CNN backbone
  can be fine-tuned, but it starts lower.

## Caveats

- One CNN (CNN14, 64 mel bins at 16 kHz), one transformer (AST, 128 bins). The two front ends and feature grids
  differ (CNN14 block 4 at time/8 × freq/8; AST 12 frequency × ~39 time patches), so absolute IoU between the
  backbones is not a like-for-like comparison of architectures. The within-backbone frozen − fine-tuned contrast is.
- One source dataset (ESC-50 recordings in synthetic scenes, 10 target classes) and one decoder.
- Mask mass and mAP are run means, not per seed.

## Files

- Results: `results/e4_tfsed_cnn/` (`summary_<mode>_s<offset>.json` per run); AST anchors in
  `results/e2_tfsed_pretrained/` and `results/e3_tfsed_locality/`.
- Scorer: `experiments/e4_tfsed_cnn/e4_report.py`; figure: `make_figures.py` here (run from the repo root).
