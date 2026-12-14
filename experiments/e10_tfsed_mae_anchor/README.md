# E10: does the mild L2-SP anchor replicate on a non-AST audio transformer (AudioMAE)?

Follows E9 (`reports/2026-12-14-e9-tfsed-mild-anchor`).

## Why

E9 showed, on two AST checkpoints, that full fine-tuning on clip tags with an L2-SP anchor (α = 0.1 to 1) improves
the weak head's time-frequency (T-F) IoU over the frozen backbone, while unanchored fine-tuning loses about 0.06. Both
checkpoints share AST's recipe: a DeiT initialisation from ImageNet followed by supervised AudioSet training. E10 asks
whether the effect belongs to the method or to that recipe. It uses AudioMAE (Huang et al. 2022): a ViT-B/16 pretrained
by masked spectrogram autoencoding on AudioSet (no ImageNet, no labels), then fine-tuned on AudioSet-20k
(`gaunernst/vit_base_patch16_1024_128.audiomae_as2m_ft_as20k`, timm weights). It takes the same 128-bin filterbank and
input scaling as AST. Non-overlapping 16 × 16 patches give an 8-frequency × 25-time token grid on the 4 s scenes,
close to AST 16-16 (8 × 24).

## Hypotheses

- **R0 (does the premise hold):** unanchored fine-tuning damages AudioMAE's weak-label localisation as it does AST's.
- **R1 (replication at the E9 α):** L2-SP α = 0.1 beats the frozen backbone.
- **R2 (replication with the peak allowed to move):** the best of α ∈ {1, 0.3, 0.1}, chosen on scene set 0, beats
  frozen on scene set 100.
- **P (descriptive):** the dose curve α ∈ {1, 0.3, 0.1, 0.03, 0.01} and whether the cliff again sits at a relative
  movement of about 2 to 3e-3.

## Prior work (search 2026-12-14)

L2-SP (arXiv 1802.01483) is evaluated on classification. AudioMAE has been fine-tuned on weak AudioSet labels for
tagging (e.g. arXiv 2508.15429). SED work on audio transformers (arXiv 2309.08153, 2408.00791) fine-tunes with
frame-level labels and fights overfitting with staged training. No result was found on weight anchoring and
weak-label T-F localisation for AudioMAE.

## Protocol

The E2–E9 bench, unchanged apart from the backbone (`E2_BACKBONE=audiomae`, class `MAESeg` in
`../e2_tfsed_pretrained/e2_bench.py`). Full fine-tuning runs at lr 5e-5 for 15 epochs with α/2 · Σ (w − w0)² over the
backbone. Arms are `gwrp995_gate` (weak, clip tags) and `strong` (T-F labels). There are 5 seeds, 10k training scenes,
and 2k test scenes per set. Movement is ‖w − w0‖/‖w0‖.

| Job | Configs |
|---|---|
| A (48 GB GPU) | `frozen@0 ft@0 sp1@0 sp3e1@0 sp0@0` |
| B (48 GB GPU) | `frozen@100 sp1@100 sp3e1@100 sp0@100 sp3e2@0 sp2@0` |
| C (11 GB GPU, descriptive) | `frozen@200 sp1@200` |
| D (11 GB GPU, descriptive) | `sp3e1@200 sp0@200` |

Baselines: the frozen AudioMAE on the same scenes and seeds (the reference for every criterion), unanchored
fine-tuning, and the AST results of E3/E8/E9 for comparison.

## Pre-stated criteria (written before any E10 result)

Paired by seed, weak head `gwrp995_gate`, test IoU:
- **R0 PASS** if frozen − ft ≥ +0.03 on set 0. If R0 fails, AudioMAE's localisation is not fragile, and R1/R2 are
  reported but not read as a replication of the "anchor rescues fine-tuning" story.
- **R1 PASS** if sp1 − frozen ≥ +0.01 on average and > 0 on ≥ 4/5 seeds, on set 0 **and** set 100.
- **R2 PASS** if the α ∈ {1, 0.3, 0.1} with the largest mean gain on set 0 meets the same bar on set 100.
- If R1 or R2 passes, the anchored-fine-tuning result generalises beyond AST's training recipe. If both fail, it is
  specific to AST.

## Running

`E10_CONFIGS="sp1@0 frozen@0" run.sh tiny` for a smoke test. To score: `python e10_report.py <mode>@<offset>=<summary> ...`.
