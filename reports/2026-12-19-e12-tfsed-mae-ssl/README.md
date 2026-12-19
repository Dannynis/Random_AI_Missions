# E12: on a self-supervised AudioMAE the mild L2-SP anchor does help weak-label localisation (K1 PASS, K2 PASS)

Experiment: `experiments/e12_tfsed_mae_ssl`. Follows E10 (`reports/2026-12-17-e10-tfsed-mae-anchor`) and E9
(`reports/2026-12-14-e9-tfsed-mild-anchor`).

## Question

E9 found that full fine-tuning on clip tags with a mild L2-SP anchor improves the weak head's time-frequency (T-F)
IoU over the frozen backbone on two AST checkpoints. E10 found no such gain on AudioMAE after its AudioSet-20k label
fine-tuning. The post-hoc reading was that a token grid already trained on labels leaves nothing for the anchor to add.
E12 tests that reading on the same AudioMAE ViT-B/16 *before any label training* (masked-spectrogram pretraining
only). The bench, data, head, loss, learning rate, epochs and seeds are the same as E9 and E10. Only the backbone
weights change.

## Pre-stated criteria (from the experiment README, written before any result)

Weak head `gwrp995_gate`, test IoU, paired by seed, 5 seeds. The anchor strength is picked on scene set 0 among
α ∈ {1, 0.3, 0.1, 0.03, 0.01} and tested on set 100:
- **K1:** the selected α beats frozen by ≥ +0.01 on average and is > 0 on ≥ 4/5 seeds.
- **K2:** the selected α beats unanchored fine-tuning by the same bar.

## Results

| Criterion | Scene set | mean | per seed | verdict |
|---|---|---|---|---|
| selection: α = 0.03 − frozen | 0 | +0.0104 | +0.011 +0.008 +0.013 +0.009 +0.010 | (selected) |
| **K1** α = 0.03 − frozen | 100 | **+0.0118** | +0.018 +0.014 +0.006 +0.012 +0.010 | **pass** |
| **K2** α = 0.03 − unanchored ft | 100 | **+0.0626** | +0.068 +0.061 +0.059 +0.065 +0.060 | **pass** |
| premise: unanchored ft − frozen | 0 / 100 | −0.051 / −0.051 | all 10 seeds < 0 | |

![dose curve](fig1_dose_ssl_vs_labelled.png)

Dose table (mean over scene sets of the seed-paired difference; movement is ‖w − w0‖ / ‖w0‖):

| Backbone | Anchor | weak − frozen | strong − frozen | movement | scene sets |
|---|---|---|---|---|---|
| AudioMAE, self-supervised only | α = 1 | +0.0040 | +0.0017 | 3.6e-05 | 2 |
| AudioMAE, self-supervised only | α = 0.3 | +0.0070 | +0.0017 | 8.8e-05 | 3 |
| AudioMAE, self-supervised only | α = 0.1 | +0.0102 | +0.0023 | 2.1e-04 | 2 |
| AudioMAE, self-supervised only | α = 0.03 | +0.0111 | +0.0037 | 5.6e-04 | 2 |
| AudioMAE, self-supervised only | α = 0.01 | +0.0099 | +0.0023 | 1.3e-03 | 2 |
| AudioMAE, self-supervised only | no anchor | −0.0507 | +0.0089 | 2.9e-02 | 2 |

Absolute weak IoU, set 0 / set 100: frozen 0.212 / 0.215, α = 0.03 0.223 / 0.227, unanchored 0.162 / 0.164. The
label-fine-tuned AudioMAE of E10, frozen, scores 0.245 on set 0. On the descriptive set 200, α = 0.3 gains +0.007,
the same as on sets 0 and 100.

### Descriptive observations
- **The curve has the AST shape.** Plotted against movement (right panel), the self-supervised AudioMAE lies on the
  AST curves: about +0.01 between 2e-4 and 1.3e-3 relative movement. The label-fine-tuned AudioMAE lies below zero over
  the same range. Every α tested beats frozen on both sets.
- **Unanchored fine-tuning still damages localisation** (−0.051), slightly less than on the label-trained backbones
  (−0.063 to −0.069). Mask mass inside the target falls from 0.73 to 0.36.
- **Clip tagging improves with the anchor** (clip mAP 0.75 frozen → 0.76 to 0.77 at α ≤ 0.1), while unanchored
  fine-tuning lowers it (0.70).
- **Label pretraining still wins in absolute terms.** The best anchored self-supervised model (0.227) stays below the
  frozen label-trained AudioMAE (0.245). The anchor recovers some of what label pretraining gives, not all of it.

## Interpretation

E12 supports the reading proposed after E10. A mild anchor helps weak-label T-F localisation when the backbone's token
grid has not already been shaped by AudioSet-20k label fine-tuning on this architecture (self-supervised AudioMAE), and
on AST, whose grid was shaped by AudioSet labels in a different recipe. It does not help on the label-fine-tuned
AudioMAE. So the method claim is not "AST only". It is narrower than "any backbone" and depends on the pretraining
stage, which one more architecture or initialisation would be needed to pin down (see E13 in `HYPOTHESES.md`).

The general result across E3 to E12 still stands: unanchored fine-tuning on clip tags damages weak-label localisation on
every transformer backbone tested (four checkpoints, three recipes), and the damage tracks how far the weights move.

## Limits
- One self-supervised checkpoint, two scene sets for the claim, synthetic scenes built from ESC-50 clips.
- The anchor strength was picked on set 0. The gains at α = 0.01 to 0.1 are within 0.002 of each other, so the choice
  of α hardly matters in this range.
- 5 seeds per configuration. Seeds vary the head and data order; the scene sets are fixed.
