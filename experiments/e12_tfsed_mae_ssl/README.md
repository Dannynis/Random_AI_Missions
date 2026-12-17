# E12: does anchored fine-tuning help localisation on a self-supervised AudioMAE (no label training)?

Follows E10 (`reports/2026-12-17-e10-tfsed-mae-anchor`).

## Why

A mild L2-SP anchor (α = 0.1 to 1) beats the frozen backbone on weak-label time-frequency (T-F) localisation on two
AST checkpoints (E9), but not on AudioMAE fine-tuned on AudioSet-20k (E10: the best α ties frozen, and weak IoU falls as
the anchor loosens). The E10 report offers a post-hoc reading: AudioMAE's label-fine-tuned token grid is already as
class-selective as clip tags can make it, so there is nothing left for a small clip-tag update to add. E12 tests that
reading on a grid that has never seen labels: the same AudioMAE ViT-B/16 after masked-autoencoder pretraining only
(`gaunernst/vit_base_patch16_1024_128.audiomae_as2m`, timm weights). Same architecture, filterbank, token grid and bench
as E10. Only the checkpoint changes (`E2_MAE_VARIANT=pt`: token pooling and the encoder's final norm, as in the
checkpoint).

On a label-free grid the frozen backbone is expected to be weak (MAE-style features are known to need fine-tuning, for
example Bird-MAE, arXiv 2504.12880), so beating frozen is the easy half. The harder question is whether the anchor still
beats unanchored fine-tuning, which on every earlier backbone destroyed localisation.

## Hypotheses

- **K1:** anchored fine-tuning on clip tags beats the frozen self-supervised backbone on weak-head T-F IoU.
- **K2:** it also beats unanchored fine-tuning, so the anchor is still needed when the starting grid is label-free.
- **D (descriptive):** the dose curve over α ∈ {1, 0.3, 0.1, 0.03, 0.01}, movement, clip mAP and strong-label IoU, next
  to AST (E9) and label-fine-tuned AudioMAE (E10).

## Prior work (search 2026-12-17)

AudioMAE (arXiv 2207.06405) fine-tunes the whole encoder for tagging. Frozen MAE-style audio encoders trail fine-tuning
by a wide margin (Bird-MAE, arXiv 2504.12880). L2-SP (arXiv 1802.01483) is evaluated on classification. No study of
weight anchoring and weak-label T-F localisation on a self-supervised audio encoder was found.

## Protocol

The E2 to E10 bench, unchanged apart from the checkpoint. Full fine-tuning at lr 5e-5 for 15 epochs, L2-SP penalty
α/2 · Σ (w − w0)² over the backbone. Arms are `gwrp995_gate` (weak, clip tags) and `strong` (T-F labels). 5 seeds, 10k
training scenes and 2k test scenes per set. Movement is ‖w − w0‖ / ‖w0‖.

| Job | Configs |
|---|---|
| A (48 GB GPU) | `frozen@0 ft@0 sp0@0 sp3e1@0 sp1@0` |
| B (48 GB GPU) | `frozen@100 ft@100 sp0@100 sp3e1@100 sp1@100` |
| C (11 GB GPU) | `sp3e2@0 sp2@0` |
| D (11 GB GPU) | `sp3e2@100 sp2@100` |
| E (11 GB GPU, descriptive) | `frozen@200 sp3e1@200` |

Baselines: the frozen self-supervised AudioMAE and unanchored fine-tuning on the same scenes and seeds. E10's frozen
label-fine-tuned AudioMAE is the comparison point for the descriptive part.

## Pre-stated criteria (written 2026-12-17, before any E12 result)

Weak head `gwrp995_gate`, test IoU, paired by seed. The α with the largest mean gain over frozen on scene set 0 (from
all five) is selected. Then, on scene set 100:
- **K1 PASS** if selected α − frozen ≥ +0.01 on average and > 0 on ≥ 4/5 seeds.
- **K2 PASS** if selected α − ft ≥ +0.01 on average and > 0 on ≥ 4/5 seeds.

Reading:
- K1 and K2 PASS: the E10 reading holds. Anchored clip-tag training adds localisation when the grid has not been
  label-trained, and the anchor is what keeps it.
- K1 PASS, K2 FAIL: any clip-tag training helps a label-free grid, and the anchor adds nothing over plain fine-tuning.
- K1 FAIL: the reading is wrong. The anchor gain is something particular to AST.

## Running

Smoke test: `E12_CONFIGS="sp1@0 frozen@0" run.sh tiny`. To score: `python e12_report.py <mode>@<offset>=<summary> ...`.
