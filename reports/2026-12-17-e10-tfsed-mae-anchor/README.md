# E10: the mild L2-SP anchor does not replicate on AudioMAE (R0 PASS, R1 FAIL, R2 FAIL)

Experiment: `experiments/e10_tfsed_mae_anchor`. Follows E9 (`reports/2026-12-14-e9-tfsed-mild-anchor`).

## Question

E9 showed on two AST checkpoints that full fine-tuning on clip tags with a mild L2-SP anchor (α = 0.1 to 1) improves
the weak head's time-frequency (T-F) IoU over the frozen backbone. Both AST checkpoints share one recipe (ImageNet DeiT
initialisation, then supervised AudioSet training). E10 repeats the test on AudioMAE ViT-B/16 (masked-spectrogram
autoencoder pretraining on AudioSet, then fine-tuned on AudioSet-20k). The bench, data, head, loss, learning rate,
epochs and seeds are the same as E9. Only the backbone changes.

## Pre-stated criteria (from the experiment README, written before any result)

Weak head `gwrp995_gate`, test IoU, paired by seed, 5 seeds:
- **R0:** frozen − ft ≥ +0.03 on scene set 0 (the premise: unanchored fine-tuning damages localisation).
- **R1:** α = 0.1 − frozen ≥ +0.01 on average and > 0 on ≥ 4/5 seeds, on set 0 **and** set 100.
- **R2:** the α in {1, 0.3, 0.1} with the largest mean gain on set 0 meets the same bar on set 100.

## Results

| Criterion | Scene set | mean | per seed | verdict |
|---|---|---|---|---|
| R0 frozen − ft | 0 | **+0.069** | | pass |
| R1 α = 0.1 − frozen | 0 | **−0.003** | −0.003 −0.002 −0.003 −0.002 −0.003 | fail |
| R1 α = 0.1 − frozen | 100 | **−0.002** | +0.001 −0.005 −0.000 −0.001 −0.002 | fail |
| R2 (selected α = 1 on set 0: −0.001) | 100 | **−0.001** | +0.001 −0.002 −0.002 +0.000 +0.000 | fail |

- **R0 PASS.** Unanchored fine-tuning loses 0.069 weak IoU on AudioMAE, about the same as on AST (0.064 / 0.063). The
  share of mask mass inside the target falls from 0.61 to 0.34. The fragility of weak-label localisation under
  fine-tuning holds on three backbones from two training recipes.
- **R1 FAIL, R2 FAIL.** No anchor strength beats the frozen AudioMAE. The best (α = 0.3 and 1) tie it to within 0.001,
  and the weak IoU falls steadily as the anchor loosens. On the descriptive third set (200) the picture is the same
  (α = 0.1: −0.001).

![dose curve](fig1_dose_mae_vs_ast.png)

Dose table (mean over scene sets of the seed-paired difference; movement is ‖w − w0‖ / ‖w0‖):

| Backbone | Anchor | weak − frozen | strong − frozen | movement | scene sets |
|---|---|---|---|---|---|
| AudioMAE | α = 1 | −0.0009 | +0.0007 | 4.1e-05 | 3 |
| AudioMAE | α = 0.3 | −0.0007 | +0.0017 | 1.1e-04 | 3 |
| AudioMAE | α = 0.1 | −0.0017 | +0.0029 | 2.7e-04 | 3 |
| AudioMAE | α = 0.03 | −0.0089 | +0.0048 | 6.9e-04 | 1 |
| AudioMAE | α = 0.01 | −0.0202 | +0.0071 | 1.5e-03 | 1 |
| AudioMAE | no anchor | −0.0687 | +0.0348 | 2.5e-02 | 1 |

The AST rows are in the E9 dose table.

### Descriptive observations
- **Movement.** At the same α, AudioMAE moves about 2.5 times less than AST 10-10 (α = 0.1: 2.7e-4 against 6.8e-4).
  Plotted against movement (right panel), AudioMAE already loses IoU at movements where both AST checkpoints gain
  (for example −0.009 at 6.9e-4, where AST 10-10 gains +0.015). So the difference is not just a rescaling of α.
- **Clip tagging still improves.** Clip mAP rises from 0.80 (frozen) to 0.81 at α = 0.1 and 0.82 at α = 0.03. The
  anchored fine-tuning does learn the task. It just does not sharpen the mask on AudioMAE.
- **Strong labels.** As on AST, the strong-label gain grows as the anchor loosens, and stays ≤ +0.007 at every α where
  the weak IoU is within 0.02 of frozen.

## Interpretation

The positive part of the E9 result (a mild anchor makes weak-label localisation better than frozen) belongs to the AST
recipe, not to anchored fine-tuning in general. The negative part (unanchored fine-tuning destroys it, and the damage
tracks how far the weights move) replicates on a backbone with different pretraining. One reading: AST's supervised
ImageNet-then-AudioSet recipe leaves its token grid less class-selective, so a small amount of clip-tag training adds
localisation, while AudioMAE's fine-tuned grid is already as selective as clip tags can make it. This is a guess, and
E10 does not test it.

For the TF-SED write-up this means the method claim is limited to AST checkpoints. The robust, general finding is the
fragility (three backbones, two recipes) and the movement-dose relation.

## Prior work

L2-SP (arXiv 1802.01483) is evaluated on classification. SED work on audio transformers (arXiv 2309.08153,
2408.00791) fine-tunes with frame labels and staged training. No study of weight anchoring and weak-label T-F
localisation on AudioMAE was found (search 2026-12-14).

## Setup

Scenes are 4 s mixtures of ESC-50 clips with T-F masks, 10k training and 2k test scenes per set, 5 seeds, 15 epochs,
lr 5e-5, each job on a single 48 GB GPU or a single 11 GB GPU.

## Reproduce

`python experiments/e10_tfsed_mae_anchor/e10_report.py <mode>@<offset>=<summary> ...` for the criteria, and
`python reports/2026-12-17-e10-tfsed-mae-anchor/make_figures.py` for the figure and table (both from the repo root, on
the synced `results/e10_tfsed_mae_anchor/`).
