# E3. Does fine-tuning on clip tags destroy a pretrained transformer's T-F localisation?

Follow-up to E2 (`experiments/e2_tfsed_pretrained`, report `reports/2026-12-07-e2-tfsed-pretrained`).

In E2, AST base fine-tuned on clip tags gave a weak-label T-F head that lost to a class-blind energy mask (−0.015
IoU, Q1 FAIL). The same backbone kept frozen, a descriptive arm, beat the energy mask by +0.039 on 5/5 seeds, and was
+0.064 above the fine-tuned head on 5/5 seeds, while fine-tuning helped the strong-label arm (+0.045). Mask mass inside
the ground truth fell from 0.73 (frozen) to 0.35 (fine-tuned). That contrast was not pre-stated, was measured on one
fixed scene set, and the frozen run used a different GPU and worker count.

## Hypothesis

Fine-tuning on clip tags lets the backbone spread class evidence across all patch tokens: the clip score improves but
the per-token map loses locality. If so, (a) the frozen advantage replicates on a fresh scene set, and (b) the damage
grows with how much of the backbone is trained.

## Prior work

Weakly-supervised object localisation in vision mostly keeps the backbone frozen and trains a small head (e.g.
TriLite, arXiv 2602.23120). Sound event detection with large pretrained models often freezes the encoder in a first
stage (ATST-SED, arXiv 2309.08153). A search on 2026-12-07 found no controlled frozen-versus-fine-tuned comparison for weak-label
T-F masks scored against exact ground truth, and none that varies trainable depth.

## Protocol

E2's scenes, model (`ASTSeg`), heads, losses, metrics and optimiser, unchanged. Arms: `gwrp995_gate` (with its
class-blind energy control) and `strong`, 5 seeds each.

- **Fresh scenes (scene seed offset 100):** same generator and folds, new random draws. Modes `frozen` and `ft`.
- **Trainable depth (E2 scenes, offset 0):** `top2` and `top4` fine-tune only the last 2 / 4 of 12 encoder blocks
  (+ final norm) at the E2 backbone lr 5e-5; E2's `frozen` (0 blocks) and `ft` (12 blocks) are the end points.
- **Learning rate (E2 scenes):** `lr5e6`, all blocks at a 10× lower backbone lr.
- Runs (one GPU each): `ft@100 lr5e6@0` (48 GB GPU), `top2@0 top4@0` (48 GB GPU), `frozen@100 frozen@200`
  (11 GB GPU). `frozen@200`, a second fresh scene set, is descriptive only.

## Pre-stated criteria (paired by seed, 5 seeds; written before any E3 result)

- **P1, frozen beats energy on fresh scenes:** `frozen@100` `gwrp995_gate` − its energy control ≥ +0.03 IoU on
  average and on ≥ 4/5 seeds.
- **P2, fine-tuning hurts on fresh scenes:** `frozen@100` − `ft@100` (`gwrp995_gate`) ≥ +0.03 on average and on
  ≥ 4/5 seeds.
- **P3, dose in depth:** mean `gwrp995_gate` IoU strictly decreasing over frozen > top2 > top4 > ft (offset 0).
- **P4, dose in lr:** mean `lr5e6` lies strictly between `ft` and `frozen` (offset 0).
- **Reading.** P1 and P2 pass: the E2 contrast is real, and "freeze the backbone" is the practical rule for weak-label
  T-F masks from a pretrained tagger. P3/P4 pass as well: the loss scales with backbone movement, which supports the
  token-mixing explanation. P1 fails: the E2 frozen result was a property of that scene set.
- **Descriptive:** `strong` per mode (does fine-tuning still help with strong labels?), mask mass in ground truth,
  clip mAP, per-class IoU.

## Running

`E3_CONFIGS="top2@0 top4@0" run.sh` runs the listed configurations in sequence, each in `$RUN_DIR/<mode>-s<offset>`
(resumable), and copies each `summary.json` to `$RUN_DIR/out/summary_<mode>_s<offset>.json`. `run.sh tiny` is the
smoke test. Score with `python e3_report.py <out dir> <E2 ft summary> <E2 frozen summary>`.
