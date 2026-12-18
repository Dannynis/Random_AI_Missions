# E13: does anchored fine-tuning help localisation on AST before any audio training (ImageNet DeiT initialisation)?

Follows E9 (`reports/2026-12-14-e9-tfsed-mild-anchor`), E10 (`reports/2026-12-17-e10-tfsed-mae-anchor`) and E12
(`experiments/e12_tfsed_mae_ssl`).

## Why

A mild L2-SP anchor (α = 0.1 to 1) beats the frozen backbone on weak-label time-frequency (T-F) localisation on two
AudioSet-trained AST checkpoints (E9, 40/40 seed × scene-set pairs), but not on AudioMAE fine-tuned on AudioSet-20k
(E10). E12 asks whether the anchor helps on AudioMAE before any label training. E13 asks the same question on AST:
is the E9 gain a property of the AST architecture and its DeiT-derived recipe, or of the AudioSet-trained token grid?

The backbone is the exact AST architecture of E9 (`MIT/ast-finetuned-audioset-10-10-0.4593`: 128 mel bins, 16 × 16
patches with stride 10, 12 frequency × 101 time positions), initialised the way AST itself was before AudioSet
training: from ImageNet DeiT-B/16-384 (distilled, `facebook/deit-base-distilled-patch16-384`). The patch kernel is
summed over the three RGB channels. The 24 × 24 position grid is interpolated to 101 time positions and centre-cropped
to 12 frequency positions. The class and distillation tokens and all encoder weights are copied. It has no audio
training at all.

E12 and E13 together separate two readings of E10:
- The anchor helps when the starting grid is not yet label-shaped, on any backbone (E12 and E13 pass).
- The anchor gain needs AST's AudioSet-trained grid (E13 fails here, while E9 passes on the same architecture).

## Hypotheses

- **J1:** anchored fine-tuning on clip tags beats the frozen DeiT-initialised AST on weak-head T-F IoU.
- **J2:** it also beats unanchored fine-tuning from the same initialisation.
- **D (descriptive):** the dose curve over α ∈ {1, 0.3, 0.1, 0.03, 0.01}, movement, clip mAP and strong-label IoU, next
  to the AudioSet AST (E9), AudioMAE (E10) and self-supervised AudioMAE (E12). The gap between the frozen AudioSet AST
  and the best DeiT-initialised run measures what AudioSet training contributes to the localisation.

## Prior work (search 2026-12-18)

- AST (arXiv 2104.01778) reports that ImageNet initialisation is crucial for AudioSet tagging, and gives the conversion
  used here.
- ASiT (arXiv 2211.13189) reports that ImageNet initialisation alone falls well short of in-domain pretraining on
  AudioSet-20k tagging (32.3 vs 37.4 mAP).
- Positional-encoding work (arXiv 2110.06999) reduces AST's dependence on ImageNet initialisation.
- All of these measure clip classification. No study of weight anchoring or weak-label T-F localisation from an
  image-only initialisation was found.

## Protocol

The E2 to E12 bench, unchanged apart from the initialisation (`E2_AST_INIT=deit`). Input scaling stays AST's published
filterbank normalisation. Full fine-tuning runs at lr 5e-5 for 15 epochs, with the L2-SP penalty α/2 · Σ (w − w0)² over
the backbone, where w0 is the DeiT-initialised weights. Arms are `gwrp995_gate` (weak, clip tags) and `strong` (T-F
labels). Each config uses 5 seeds, 10k training scenes and 2k test scenes per set. Movement is ‖w − w0‖ / ‖w0‖.

| Job | Configs |
|---|---|
| A (48 GB GPU) | `frozen@0 ft@0 sp0@0 sp3e1@0 sp1@0` |
| B (48 GB GPU) | `frozen@100 ft@100 sp0@100 sp3e1@100 sp1@100` |
| C (11 GB GPU) | `sp3e2@0 sp2@0` |
| D (11 GB GPU) | `sp3e2@100 sp2@100` |
| E (11 GB GPU, descriptive) | `frozen@200 sp3e1@200` |

Baselines: the frozen DeiT-initialised AST and unanchored fine-tuning from it, on the same scenes and seeds. E9's
AudioSet AST (frozen, ft and α = 0.1) on sets 0 and 100 is the comparison point for the descriptive part.

## Pre-stated criteria (written 2026-12-18, before any E13 result and before the E12 result was seen)

Weak head `gwrp995_gate`, test IoU, paired by seed. The α with the largest mean gain over frozen on scene set 0 (from
all five) is selected. Then, on scene set 100:
- **J1 PASS** if selected α − frozen ≥ +0.01 on average and > 0 on ≥ 4/5 seeds.
- **J2 PASS** if selected α − ft ≥ +0.01 on average and > 0 on ≥ 4/5 seeds.

Reading, with E12 (K1, K2):
- J1 and J2 pass, together with K1 and K2: the anchor helps whenever the grid is not yet label-shaped. The TF-SED
  method claim becomes "anchor clip-tag fine-tuning from a label-free initialisation".
- J1 and J2 pass, K1 fails: the anchor gain belongs to the AST architecture and recipe, not to AudioSet training.
- J1 fails: on AST, the gain needs the AudioSet-trained grid. The anchor preserves an already good localiser and does
  not build one.

## Running

- Smoke test: `E13_CONFIGS="sp1@0 frozen@0" run.sh tiny`.
- Scoring: `python e13_report.py <mode>@<offset>=<summary> ...` (same selection rule as `e12_report.py`).
- The DeiT weights (about 350 MB) must already be on disk at `$HF_HOME/lab_data/deit_b384/model.safetensors`.
- The conversion was checked on the workstation:
  - All 199 encoder tensors map.
  - The converted position grid has cosine 0.85 with the AudioSet AST's (whose training started from the same
    conversion).
  - The patch kernel has cosine 0.999 and matching scale.
