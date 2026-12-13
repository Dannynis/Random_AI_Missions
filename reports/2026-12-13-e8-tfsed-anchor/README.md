# E8: anchoring full fine-tuning does not give a safe and useful AST adaptation, but a mild L2-SP anchor makes the weak head *better* than frozen

**2026-12-13** · experiment `experiments/e8_tfsed_anchor` · follows `reports/2026-12-12-e6-tfsed-peft` · also closes E7
(`experiments/e7_tfsed_peft_dose`)

## Question

E3 to E6: fine-tuning AST on clip tags drops the weak head's T-F IoU from about 0.234 (frozen) to about 0.17. Small
adaptations (LayerNorm-only, BitFit, low-lr LoRA) keep the frozen locality but gain at most +0.016 strong-label IoU.
E7 showed that the same LoRA is safe at a 10× lower learning rate, so the damage seemed to follow how far the
backbone moves. E8 lets all weights train at the E3 learning rate (5e-5, 15 epochs) and limits movement explicitly:
- `sp0` … `sp3`: L2-SP, loss + α/2 · Σ (w − w0)², α = 1, 0.1, 0.01, 0.001.
- `fd1`, `fd10`: distillation of the final token grid to a frozen copy of the pretrained backbone, β = 1, 10.

5 seeds per config, arms `gwrp995_gate` (weak, clip tags) and `strong` (T-F labels), on the E2 scenes (offset 0)
and E3's fresh set (offset 100); `sp1`, `sp2`, `fd1`, `fd10` also ran on the second fresh set (offset 200,
descriptive). Every run records the backbone movement ‖w − w0‖/‖w0‖. Compute: two 48 GB GPUs (5.6 h and 10.8 h)
and two 11 GB GPUs.

## Pre-stated criteria (README, before any full result)

- **S1 safe:** frozen − mode ≤ 0.02 weak-head IoU on average and on ≥ 4/5 seeds, on both scene sets.
- **S2 useful:** strong-label IoU − frozen ≥ +0.02 (E2 scenes).
- **A PASS** if any mode meets S1 and S2.
- **M PASS** if the weak IoU (E2 scenes) is ordered sp0 ≥ sp1 ≥ sp2 ≥ sp3 ≥ ft and the movement sp0 < sp1 < sp2 < sp3.
- **F** (feature anchor vs weight anchor at matched strong gain) is descriptive.

## Verdicts: A FAIL, M FAIL, F: the weight anchor is better

| Mode | frozen − mode, E2 scenes | frozen − mode, fresh set 1 | S1 | strong gain | S2 | movement |
|---|---|---|---|---|---|---|
| L2-SP α = 1 (`sp0`) | −0.008 (5/5 below 0) | −0.004 | PASS | +0.002 | FAIL | 1.1e-4 |
| L2-SP α = 0.1 (`sp1`) | **−0.017** (5/5 below 0) | **−0.014** | PASS | +0.008 | FAIL | 6.8e-4 |
| L2-SP α = 0.01 (`sp2`) | +0.032 (0/5 ≤ 0.02) | +0.037 | FAIL | +0.015 | FAIL | 3.4e-3 |
| L2-SP α = 0.001 (`sp3`) | +0.055 (0/5) | +0.062 | FAIL | +0.032 | PASS | 9.9e-3 |
| distill β = 10 (`fd10`) | +0.023 (0/5) | +0.026 | FAIL | −0.001 | FAIL | 1.4e-2 |
| distill β = 1 (`fd1`) | +0.057 (0/5) | +0.061 | FAIL | −0.003 | FAIL | 2.2e-2 |

- **A FAIL.** No anchored mode is both safe and useful. The L2-SP dose curve passes from "safe, no strong gain" to
  "strong gain, locality gone" between α = 0.1 and α = 0.01, and the strong gain is only +0.015 when the weak head
  has already lost 0.032.
- **M FAIL.** Movement is ordered as predicted (1.1e-4 < 6.8e-4 < 3.4e-3 < 9.9e-3), and sp1 ≥ sp2 ≥ sp3 ≥ ft holds,
  but the weak IoU is *not* monotone: α = 0.1 beats α = 1 (0.251 vs 0.242, 5/5 seeds). The curve rises, then falls
  steeply.
- **F: weight anchoring wins.** Distilling the token grid adds no strong-label gain at all (−0.001 / −0.003) and still
  costs 0.023 to 0.057 weak IoU, while moving the weights further than any L2-SP arm.
- **E7 closed. D1 FAIL.** BitFit at lr 1e-2 stays safe (frozen − mode +0.008 / +0.011) but its strong gain stays at
  +0.014; 3e-3: +0.016. A larger BitFit dose does not make it useful. (D2, settled 2026-12-12: LoRA at lr 5e-5 is
  safe, −0.002.)

![E8](fig1_anchor.png)

*Left: weak-head IoU against backbone movement (log scale) for the L2-SP doses (blue) and distillation (orange) on
three scene sets; green lines are frozen, red is unanchored fine-tuning. Right: weak-head loss against strong-label
gain on the E2 scenes for every E6, E7 and E8 mode; the shaded corner is safe and useful.*

## Unexpected: a mild anchor improves the weak head

Not pre-stated, so this is a finding to confirm, not a claim yet. L2-SP at α = 0.1 is above frozen on every seed of
all three scene sets:

| Scene set | frozen | `sp1` | difference | clip mAP frozen → `sp1` | mass in GT |
|---|---|---|---|---|---|
| E2 scenes | 0.234 | 0.251 | +0.017 (5/5) | 0.759 → 0.791 | 0.73 → 0.73 |
| fresh set 1 | 0.239 | 0.252 | +0.014 (5/5) | 0.764 → 0.794 | 0.74 → 0.71 |
| fresh set 2 | 0.240 | 0.257 | +0.016 (5/5) | 0.766 → 0.793 | 0.74 → 0.73 |

The mask keeps its mass on the target (0.73) while the clip classifier improves by 3 mAP points. α = 1 gives about
half the gain. No E6/E7 mode did this: BitFit and LayerNorm-only stay within ±0.005 of frozen. So a whole-network
change of under 0.1 % of the weight norm sharpens the weak head, and a change about 5× larger (α = 0.01) collapses
the mask mass to 0.38.

## What this says

- **Movement size predicts damage within one method, not across methods.** Distillation at β = 10 moves the weights
  4× more than L2-SP at α = 0.01 and loses less weak IoU (0.023 vs 0.032), yet gains nothing on strong labels. The
  direction of the movement matters, not only its size.
- **For strong labels, gains need movement that breaks weak locality.** Across E6 to E8, every mode with a strong
  gain ≥ +0.02 loses ≥ 0.05 weak IoU. The paper's message for the T-F weak-label setting stays "freeze, or move very
  little", and E8 adds that "very little" can be better than frozen.
- **Limits.** One backbone (AST 10-10), synthetic ESC-50 scenes, 15 epochs. The α = 0.1 gain is post hoc.

## Follow-up

E9 (`experiments/e9_tfsed_mild_anchor`) confirms the mild-anchor gain with pre-stated criteria on a new scene set,
locates the peak (α = 0.03 and 0.3 added), and replicates it on a second AST checkpoint with a coarser patch grid.

## Reproduce

`experiments/e8_tfsed_anchor/README.md` (run and scoring commands); figure: `python
reports/2026-12-13-e8-tfsed-anchor/make_figures.py` from the repo root after syncing results.
