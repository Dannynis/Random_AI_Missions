# E9: does a mild L2-SP anchor improve weak-label T-F localisation?

Follows E8 (`experiments/e8_tfsed_anchor`, report `reports/2026-12-13-e8-tfsed-anchor`).

## Why

E8 found, without having predicted it, that full fine-tuning of AST with an L2-SP anchor at α = 0.1 puts the weak
head's T-F IoU *above* the frozen backbone on all three scene sets: +0.017, +0.014, +0.016, 5/5 seeds each, with
clip mAP +0.03 and the mask mass on the target unchanged (0.73). α = 1 gives about half of that; α = 0.01 collapses
the mask. Because the gain was found after the fact, it needs a confirmation with criteria stated in advance, on
scene sets it has not seen, and on a second backbone.

## Hypotheses

- **W1 (confirmation):** on two new scene sets, L2-SP α = 0.1 beats frozen AST 10-10 on weak-head IoU.
- **W2 (replication):** the same holds for a second AST checkpoint with a 16 × 16 patch stride
  (`MIT/ast-finetuned-audioset-16-16-0.442`; non-overlapping patches give a coarser token grid: 8 frequency
  patches instead of 12, and about 40 % as many time patches).
- **P (descriptive):** where the peak lies. α = 0.3 and α = 0.03 fill in the E8 curve (1, 0.1, 0.01, 0.001).

## Prior work (search 2026-12-13)

L2-SP (Li et al., arXiv 1802.01483) is a transfer-learning regulariser evaluated on classification. Fine-tuning
pretrained audio transformers for sound event detection (ATST-Frame, arXiv 2309.08153; DCASE fine-tuning of ATST /
PaSST / BEATs, arXiv 2408.00791) trains with frame-level labels. No result was found on whether a weight anchor
improves T-F localisation learned from clip-level labels.

## Protocol

The E2/E3/E8 bench, unchanged: full fine-tuning at lr 5e-5 for 15 epochs plus α/2 · Σ (w − w0)² over the backbone
weights, arms `gwrp995_gate` (weak, clip tags) and `strong` (T-F labels), 5 seeds, `move` = ‖w − w0‖/‖w0‖ recorded.
Scene sets are drawn by scene-seed offset (0 = E2 scenes, 100 / 200 = E3/E8 fresh sets, 300 / 400 = new here).

| Job | Checkpoint | Configs |
|---|---|---|
| confirm + dose | 10-10 | `sp1@300 sp1@400 sp3e1@0 sp3e2@0 sp3e1@100 sp3e2@100 sp3e1@300 sp3e2@300` |
| replication + dose | 16-16 | `frozen@0 sp1@0 frozen@100 sp1@100 ft@0 sp2@0 sp0@0 sp3e1@0 sp3e2@0` |
| frozen anchors | 10-10 | `frozen@300 frozen@400` |
| descriptive | 16-16 | `frozen@200 sp1@200` |
| descriptive | 10-10 | `sp3e1@200 sp3e2@200` |

Baselines: the frozen backbone on the same scenes and seeds (the reference for every criterion), unanchored
fine-tuning (E2/E3, and `ft@0` on 16-16), E6 BitFit / LayerNorm-only, E7 low-lr LoRA. The 16-16 `ft@0` and `sp2@0`
check that fine-tuning damage and the cliff also replicate on the second checkpoint; `sp0`, `sp3e1`, `sp3e2` give
its dose curve. The tiny run (both modes, 16-16 checkpoint) passed before the full runs.

## Pre-stated criteria (written before any E9 result)

Paired by seed, weak head `gwrp995_gate`, IoU on the test scenes:
- **W1 PASS** if sp1 − frozen ≥ +0.01 on average and > 0 on ≥ 4/5 seeds, at offset 300 **and** at offset 400 (10-10).
- **W2 PASS** if the same holds on the 16-16 checkpoint at offsets 0 **and** 100.
- If W1 and W2 pass, the mild anchor is a method result: "a weight anchor makes fine-tuning on clip tags improve
  T-F localisation instead of destroying it". If W1 passes and W2 fails, it is specific to AST 10-10.
- **P** is descriptive: report the weak IoU and movement for α ∈ {1, 0.3, 0.1, 0.03, 0.01, 0.001}.

## Running

`E9_CONFIGS="sp3e1@0" run.sh tiny` for a smoke test (add `E2_AST=MIT/ast-finetuned-audioset-16-16-0.442` for the
second checkpoint, which must be in the Hugging Face cache). To score: `python e9_report.py <key>=<summary> ...`
(keys in the script's docstring).
