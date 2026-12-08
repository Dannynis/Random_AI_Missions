# E4. Is the fine-tuning damage to weak-label T-F localisation specific to transformers?

Follow-up to E3 (`experiments/e3_tfsed_locality`, report `reports/2026-12-08-e3-tfsed-locality`).

E3 showed on AST (a ViT-style audio transformer) that a weak-label T-F head on the frozen backbone beats both the
class-blind energy mask (+0.047 IoU, 5/5 seeds) and the same head on the fine-tuned backbone (+0.071, 5/5) on a fresh
scene set. The damage already appears when only the last 2 of 12 blocks are trained. Fine-tuning also lowered clip mAP
(0.76 frozen against 0.70 to 0.71 fine-tuned), so on these training folds (24 source recordings per class) part of
the damage may be plain overfitting rather than attention spreading class evidence across tokens. Against pure
overfitting: all blocks at a 10× lower learning rate kept clip mAP at 0.74 and still lost most of the locality.

## Hypothesis

If the loss of locality comes from global self-attention mixing tokens, a CNN with local receptive fields should
lose much less when it is fine-tuned. If it comes from fitting a small training set, a CNN should lose just as much.

## Prior work

Two-stage recipes for sound event detection with large pretrained encoders (ATST-SED, arXiv 2309.08153; and DCASE
2024 systems built on PaSST) train first with the encoder frozen and then fine-tune with heavy regularisation. They
cite overfitting on limited data as the reason. A search on 2026-12-08 found no controlled frozen-versus-fine-tuned
comparison of weak-label T-F masks, scored against exact ground truth, across a CNN and a transformer backbone.

## Protocol

The E2/E3 bench, unchanged except for the backbone: PANNs CNN14 (16 kHz AudioSet checkpoint, mAP 0.438), fed its
own 64-bin log-mel front end. Features = block-4 output (512 ch, time/8, freq/8) concatenated with block-6 output
(2048 ch) upsampled to that grid. The projection, log-mel stem, decoder, heads, losses, optimiser, epochs (15) and
learning rates (head 1e-3, backbone 5e-5) are E2's. No dropout. In `frozen`, BN statistics are fixed. In `top2`,
only blocks 5 and 6 train; the frozen blocks keep fixed BN statistics.
Arms: `gwrp995_gate` (with its class-blind energy control) and `strong`, 5 seeds.

Runs (one GPU each): `ft@0 ft@100`, `top2@0 top2@100`, `frozen@0 frozen@100` (offset 0 = E2 scenes, 100 = E3's
fresh set).

## Pre-stated criteria (paired by seed, 5 seeds; written before any E4 result)

- **C1, frozen CNN beats energy:** `frozen@0` `gwrp995_gate` − its energy control ≥ +0.03 IoU on average, positive on
  ≥ 4/5 seeds.
- **C2, fine-tuning hurts the CNN:** `frozen@0` − `ft@0` (`gwrp995_gate`) ≥ +0.03 on average, positive on ≥ 4/5 seeds.
- **C3, replicated on fresh scenes:** the same as C2 at offset 100.
- **Reading.** C2 and C3 pass: the damage is not specific to self-attention. The practical rule "freeze the backbone
  for weak-label T-F masks" then holds across architectures, and token mixing by attention is not needed to explain it. C2 fails
  while C1 passes: the damage is specific to the transformer, which supports the token-mixing explanation.
  C1 fails: CNN14's frozen features do not localise better than energy, and C2 is read only descriptively.
- **Descriptive:** `top2`, `strong` per mode, mask mass in ground truth, clip mAP, side by side with AST.

## Running

`E4_CONFIGS="ft@0 ft@100" run.sh` (or `run.sh tiny`). Score with
`python e4_report.py <dir with summary_*.json> [ast_frozen=<path> ast_ft=<path>]`.
