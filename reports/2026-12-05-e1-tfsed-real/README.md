# E1: on real recordings the level gate helps only a little, and a class-blind energy mask beats every weak head

**2026-12-05** · experiment `experiments/e1_tfsed_real` · origin: Random-Ideas TF-SED runs (PRs #18, #31, #47)

## Question

The TF-SED daily runs trained a U-Net from clip-level tags only and scored its per-class time-frequency masks against
exact ground truth on synthetic scenes (tones, chirps, sirens over pink noise). They found that an absolute-dB gate
doubles the IoU of GWRP pooling (0.257 → 0.517), that GWRP decay 0.9 is a hidden regression, and that the ungated head
is no better than a class-blind "where it is loud" mask. Do these hold on scenes built from real recordings?

Protocol in `experiments/e1_tfsed_real/README.md`: 20 ESC-50 event classes mixed into 8 ambient classes with
unlabelled distractors, fold-disjoint splits (10 000 / 1 000 / 2 000 scenes), 9 arms × 5 seeds plus the energy
control, at U-Net width 32 and, as a capacity check stated before any full result, width 64. Each width ran on one
48 GB GPU (3.8 h and 9.1 h).

## Pre-stated criteria

- **R1 (gate):** `gwrp99_gate` − `gwrp99` test IoU ≥ +0.05 on average and on ≥ 4/5 seeds, with discriminative T-F AUC
  not worse by more than 0.01.
- **R2 (beats energy):** `gwrp99_gate` − `energy` IoU ≥ +0.03 on average and on ≥ 4/5 seeds.
- **R3 (decay):** `gwrp99` − `gwrp90` IoU ≥ +0.05 on average and on ≥ 4/5 seeds.
- A finding counts as robust only if it holds at both widths.

## Verdict: R1 FAIL, R2 FAIL, R3 not robust (borderline at both widths)

| Criterion | Width 32 | Width 64 | Verdict |
|---|---|---|---|
| R1 gate, IoU gain | +0.025 (5/5 seeds) | +0.024 (5/5) | FAIL: half the +0.05 bar |
| R1 gate, discriminative AUC change | −0.027 | −0.030 | FAIL: worse than −0.01 |
| R2 gated head − energy control | −0.056 (0/5) | −0.054 (0/5) | FAIL |
| R3 decay 0.99 − 0.9 | +0.048 (5/5) | +0.052 (5/5) | FAIL at 32, PASS at 64: not robust |

**R1: FAIL.** The gate gain is real and has the same sign on all 10 runs, but it is +0.025, a tenth of the +0.26 seen
on synthetic scenes. The gate also lowers the discriminative AUC by 0.03, so it makes masks more "loud-shaped" and
less class-specific.

**R2: FAIL.** The class-blind energy mask (the gated arm's own clip probabilities times the squared level) scores
0.155 / 0.157 IoU. No weak head exceeds 0.118. On synthetic scenes the gated head beat this control by a wide
margin. Here the control wins on every seed at both widths.

**R3: borderline.** The 0.99 − 0.9 gap is +0.048 and +0.052, straddling the +0.05 bar. The direction is confirmed
(GWRP 0.9 gives 0.025 IoU, a third of 0.99), but by the pre-stated rule it is not a robust pass.

### Test IoU and clip mAP, mean ± std over 5 seeds

| Arm | IoU, width 32 | IoU, width 64 | Clip mAP, width 64 | Disc. T-F AUC, width 64 |
|---|---|---|---|---|
| GMP | 0.011 ± 0.002 | 0.010 ± 0.002 | 0.535 | 0.519 |
| GWRP 0.9 | 0.025 ± 0.002 | 0.026 ± 0.002 | 0.547 | 0.537 |
| linear softmax | 0.031 ± 0.001 | 0.029 ± 0.001 | 0.516 | 0.544 |
| v2 (0.9 + gate + regularisers) | 0.044 ± 0.002 | 0.048 ± 0.001 | 0.545 | 0.526 |
| GWRP 0.99 | 0.074 ± 0.003 | 0.078 ± 0.002 | 0.575 | 0.588 |
| GWRP 0.995 | 0.097 ± 0.005 | 0.103 ± 0.003 | 0.585 | 0.603 |
| GWRP 0.99 + gate | 0.099 ± 0.003 | 0.102 ± 0.001 | 0.557 | 0.558 |
| GWRP 0.995 + gate | 0.113 ± 0.002 | **0.118 ± 0.002** | 0.559 | 0.563 |
| energy control (class-blind) | 0.155 ± 0.003 | 0.157 ± 0.001 | 0.557 | 0.573 |
| strong labels (upper bound) | 0.329 ± 0.001 | 0.328 ± 0.001 | 0.651 | 0.816 |

![IoU by arm](fig1_iou_by_arm.png)

## What else the runs show

- **The weak models barely learn the classes.** Clip mAP is 0.52-0.59 for every weak arm and only 0.65 with strong
  labels. The training folds hold 24 source recordings per class, so the U-Net trained from scratch memorises
  recordings instead of learning classes. The discriminative T-F AUC of the weak heads (0.52-0.60) is close to
  chance. This is the main difference from the synthetic benchmark, where the classes were trivially separable.
- **Capacity does not help.** Doubling the width moves every number by less than 0.01. The strong-label ceiling is
  identical (0.329 vs 0.328).
- **The slower decay is better.** GWRP 0.995 beats 0.99 by +0.014 / +0.015 IoU with the gate (5/5 seeds at both
  widths), as expected for the longer 250-frame grid.
- **The gate is not fragile to level.** Under a ±12 dB global gain shift the gated arms lose 0.007-0.009 IoU, the
  ungated arms 0.004-0.005. The feared weak point of an absolute gate is small here.
- **The strong-label gap is 0.23 / 0.225**, three times the IoU of the gated weak head.
- **Per class** (width 64, figure 2): the gated weak head beats the energy control on 4 of 20 classes (door knock,
  rooster, glass breaking, cat), which are short or narrow-band. The energy control wins by the most on long,
  loud, wideband classes (chainsaw, clapping, crow, church bells).

![Per class](fig2_per_class.png)

## Reading

The synthetic finding that "the gate carries the localisation" depended on the tagger working. On real events with
few source recordings, the weak model does not learn class-specific evidence, so its masks are worse than a rule that
ignores the class. The gate then adds a little of that same rule. The result says more about the tagger than
about pooling.

That gives one concrete follow-up, E2 (`experiments/e2_tfsed_pretrained`): the same scenes, heads and metrics on
top of an audio transformer pretrained on a large tagging corpus, with a same-architecture random-init control. If
the weak head still loses to the energy control when the tagger is strong, the conclusion extends to weak T-F
supervision in general.

## Caveats

- One dataset and one scene recipe. ESC-50 has 40 clips per class, so the recording-level diversity is low by design.
- Ground truth is "this source dominates the pixel", which favours loud pixels and so favours the energy control.
- The energy control uses the gated arm's clip probabilities. With a clip mAP near 0.56 it is mostly a level mask
  on the classes the tagger calls present.
- The IoU threshold is chosen on validation per run. All differences are paired by seed.
