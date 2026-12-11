# E6. Does any small adaptation keep frozen AST's weak-label T-F localisation?

Follow-up to E3 (`reports/2026-12-08-e3-tfsed-locality`) and E5 (`reports/2026-12-11-e5-tfsed-sublayer`).

E3: fine-tuning AST on clip tags drops the weak-label T-F head from 0.234 to 0.170 IoU, and training only the last 2
blocks already removes most of the gain. E5: training only the attention sublayers or only the MLP sublayers does
the same damage (0.174 / 0.165; mask mass in ground truth 0.73 → 0.35 in every trained mode). Each of those modes
moves millions of weights at the full-fine-tuning learning rate. All of them help the strong-label head by +0.03 to
+0.05 IoU. So the practical question is whether *some* adaptation keeps the frozen locality and still adapts
usefully.

## Hypothesis

The damage grows with how far the per-token features move. Adaptations that can move them only a little
(LayerNorm-only, bias-only, low-rank) keep the frozen weak-label locality. LP-FT, which trains the head on frozen
features first so that fine-tuning starts from a good head, distorts the features less than plain fine-tuning
(Kumar et al.).

## Prior work

- LP-FT (Kumar et al., "Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution",
  arXiv 2202.10054): a random head makes fine-tuning distort pretrained features, and linear probing first reduces this.
- BitFit (arXiv 2106.10199), LoRA (arXiv 2106.09685), LayerNorm tuning: standard parameter-efficient fine-tuning.
- SED with pretrained transformers: ATST-SED (arXiv 2309.08153) and CP-JKU's DCASE 2024 system (arXiv 2408.00791)
  train with the transformer frozen first and then fine-tune, citing overfitting. Task-aware adapters for PaSST
  (Interspeech 2023) are a PEFT variant aimed at frame-level SED.
- A search on 2026-12-11 found no comparison of PEFT modes, or of LP-FT, for *weak-label* T-F localisation.

## Protocol

The E2/E3 bench on AST, unchanged except for what trains in the backbone:
- `ln`: only the LayerNorm weights and biases (pre-norms in all 12 blocks + final norm, ~37 k parameters), lr 1e-3.
- `bias`: BitFit, only the bias terms in the encoder and final norm (~100 k), lr 1e-3.
- `lora`: rank-8 LoRA (alpha 16) on query and value in all 12 blocks (~295 k), lr 5e-4, base weights frozen.
- `lpft`: 15 epochs with the backbone frozen (the `frozen` recipe), then 15 epochs of full fine-tuning, with the
  backbone at 5e-5 on its own 10 % warm-up + cosine schedule. The head keeps one one-cycle schedule over all 30
  epochs. This mode gets 30 epochs, but its first 15 have no backbone backward pass.
- The PEFT learning rates are the usual ones for these methods. They are set higher than the fine-tuning lr on
  purpose, so that the test is not "safe because nothing moved". S2 checks that the adaptation does something.
Arms `gwrp995_gate` (with its class-blind energy control) and `strong`, 5 seeds. Offset 0 = E2 scenes, 100 = E3's
fresh scene set; offset 200 runs descriptively where a small-GPU slot is free. Anchors (not re-run): `frozen` and
`ft` from E2 (offset 0) and E3 (offset 100).

## Pre-stated criteria (written before any E6 result; per mode, paired by seed, 5 seeds)

- **S1, safe:** `frozen` − mode (`gwrp995_gate` IoU) ≤ 0.02 on average and ≤ 0.02 on ≥ 4/5 seeds, on *both* scene
  sets (offsets 0 and 100).
- **S2, useful:** the mode's strong-label head IoU − frozen's ≥ +0.02 (run means, offset 0). Frozen strong = 0.354,
  fine-tuned 0.399.
- **Headline:** a mode that meets S1 and S2 is a *safe adaptation* for the transformer backbone. If none does, the
  practical rule stays "freeze it". If a mode meets S1 but not S2, it only shows that too little moved.
- **Descriptive:** mode − ft (weak head), mask mass in ground truth, clip mAP. For `lpft`, whether the 15 probing
  epochs alone match frozen. Because it starts from frozen, this checks the implementation.

## Running

`E6_CONFIGS="lpft@0 lpft@100" run.sh` (or `run.sh tiny`). Score with
`python e6_report.py <dir> frozen0=<E2 frozen summary> frozen100=<E3 frozen@100> ft0=<E2 ft summary> ft100=<E3 ft@100>`.
