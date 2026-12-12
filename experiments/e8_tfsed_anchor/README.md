# E8: anchored full fine-tuning on the weak-label T-F bench

Follows E6 (`experiments/e6_tfsed_peft`) and E7 (`experiments/e7_tfsed_peft_dose`).

## Why

- E3: full fine-tuning of AST on clip tags wipes out the weak head's T-F locality (frozen 0.234 vs ft 0.170 IoU).
- E6: LayerNorm-only and BitFit keep locality (frozen − mode ≤ 0.006) but gain only +0.013 / +0.015 strong-label
  IoU. LoRA (lr 5e-4) and LP-FT break locality.
- E7: the same LoRA at lr 5e-5 is safe (frozen − lora5e5 = −0.002, 5/5 seeds). So the damage tracks how far the
  backbone moves, not which weights move. But the small-movement modes gain at most +0.016 on strong labels.

If damage is a function of movement, then constraining movement explicitly while letting **all** weights train
should trace a trade-off curve. The question is whether some point on it is both safe for weak labels and useful
with strong labels, which no E6/E7 mode was.

## Hypotheses

- **A (headline):** an anchored full fine-tuning mode meets E6's S1 (safe) and S2 (useful).
- **M (mechanism):** under L2-SP, weak-label IoU falls monotonically as the anchor weakens, and the recorded
  backbone movement ‖w − w0‖/‖w0‖ rises monotonically.
- **F (descriptive):** anchoring the *features* (distillation to the frozen token grid) beats anchoring the
  *weights* at a matched strong-label gain.

## Prior work (search 2026-12-12)

- L2-SP (Li et al., ICML 2018, arXiv 1802.01483): penalises distance to the pretrained weights during transfer.
- Feature distillation to the pretrained teacher during fine-tuning (Wei et al., arXiv 2205.14141) improves
  fine-tuning and changes the attention patterns.
- LP-FT (arXiv 2202.10054) targets feature distortion; E6 found it does not keep locality here.
- Weakly supervised localisation with transformers (e.g. TeD-Loc, arXiv 2501.12632) uses attention or patch maps.
  None of these measures whether anchoring keeps weak-label T-F localisation in audio.

## Protocol

The E2/E3/E6 bench on AST (`MIT/ast-finetuned-audioset-10-10-0.4593`), unchanged except for the backbone
objective. Full fine-tuning at the E3 learning rate 5e-5, 15 epochs, with:
- `sp3`, `sp2`, `sp1`, `sp0`: L2-SP, loss + α/2 · Σ (w − w0)², α = 1e-3, 1e-2, 1e-1, 1 (over all trainable backbone weights).
- `fd1`, `fd10`: loss + β · ‖g − g0‖² / ‖g0‖², where g is the final token grid and g0 comes from a frozen copy of
  the pretrained backbone. β = 1, 10.

The arms are `gwrp995_gate` (weak, clip tags) and `strong` (T-F labels), 5 seeds each, on the E2 scenes (offset 0)
and E3's fresh set (offset 100). Every result also records the backbone movement `move`. Baselines and anchors:
frozen (E2 @0, E3 @100), full fine-tuning (E2 @0, E3 @100), E6 `bias` / `ln`, E7 `lora5e5`.

Compute: two 48 GB GPUs, 11 to 15 h per job (L2-SP: eight configs, about 15 h; distillation: four configs).

## Pre-stated criteria (written before any E8 result)

For each mode, the same rules as E6:
- **S1 safe:** frozen − mode ≤ 0.02 weak-head IoU on average and on ≥ 4/5 seeds, on both scene sets.
- **S2 useful:** strong-label IoU − frozen ≥ +0.02 (run means, offset 0).
- **A PASS** if any E8 mode meets S1 and S2.
- **M PASS** if the weak-head IoU at offset 0 is ordered sp0 ≥ sp1 ≥ sp2 ≥ sp3 ≥ ft, and the mean `move`
  is ordered sp0 < sp1 < sp2 < sp3. (α = 1e-3 was added after the smoke test and before any full result, to make
  sure the dose range reaches close to unanchored fine-tuning.)
- **F** is descriptive only.

## Running

`E8_CONFIGS="sp1@0 fd1@0" run.sh tiny` for a smoke test. To score:
`python e8_report.py <dir with summary_*.json> frozen0=<E2 frozen> frozen100=<E3 frozen@100> ft0=<E2 ft>`.
