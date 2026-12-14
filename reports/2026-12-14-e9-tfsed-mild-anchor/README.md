# E9: a mild L2-SP anchor makes clip-tag fine-tuning improve weak-label T-F localisation (W1 PASS, W2 PASS)

Experiment: `experiments/e9_tfsed_mild_anchor` (criteria stated in its README before any result).
Follows E8 (`reports/2026-12-13-e8-tfsed-anchor`), where L2-SP α = 0.1 beat the frozen backbone without having been
predicted to.

## Question

Unanchored fine-tuning of AST on clip tags destroys the weak head's time-frequency (T-F) localisation (E3: about
−0.06 IoU). E8 found, after the fact, that an L2-SP anchor towards the pretrained weights at α = 0.1 instead put the
weak head *above* the frozen backbone. E9 checks this on scene sets that were never used before (W1) and on a second
AST checkpoint with a coarser token grid (W2), and fills in the dose curve (P).

## Setup

The E2/E3/E8 bench, unchanged. Synthetic scenes are built from real ESC-50 clips. Full fine-tuning runs at lr 5e-5 for
15 epochs, with α/2 · Σ (w − w0)² added on the backbone. There are two arms: weak (`gwrp995_gate`, clip tags only) and
strong (T-F labels, a reference). Each config uses 5 seeds and 10k training scenes, and is tested on 2k scenes per
scene set. Movement is ‖w − w0‖/‖w0‖. Each config trained on one GPU (48 GB or 11 GB).

## Results

### Pre-stated criteria (weak head IoU, mode − frozen, paired by seed)

| Criterion | Checkpoint | Scene set | mean | per seed | verdict |
|---|---|---|---|---|---|
| W1 | AST 10-10 | 300 (new) | **+0.014** | +0.018 +0.013 +0.017 +0.009 (seed 4 pending) | pass |
| W1 | AST 10-10 | 400 (new) | **+0.013** | +0.016 +0.016 +0.012 +0.014 +0.010 | pass |
| W2 | AST 16-16 | 0 | **+0.010** | +0.011 +0.011 +0.008 +0.012 +0.008 | pass (at the bar) |
| W2 | AST 16-16 | 100 | **+0.011** | +0.011 +0.009 +0.009 +0.009 +0.014 | pass |

- **W1 PASS.** One seed of α = 0.1 on set 300 was lost when a checkpoint write failed (out of disk) and is being
  re-run. The other four seeds pass. The verdict holds unless the missing seed is below −0.006.
- **W2 PASS**, but only just on set 0 (+0.0100 against a bar of +0.01). Every one of the 10 paired seeds is positive,
  so the sign is solid. The size is a little smaller than on 10-10. On the descriptive third set (200) the 16-16 gain is
  +0.012.
- Across all scene sets and both checkpoints, α = 0.1 beats frozen on **39/39** seed × scene-set pairs (E8 plus E9, the
  pending seed excluded). The smallest single gain is +0.0035.

### Dose curve (P, descriptive)

![dose](fig1_dose.png)

Values are averaged over the scene sets available for each point (`dose_table.md`; E8 supplies α = 1, 0.1, 0.01 and
0.001 on 10-10):

| Checkpoint | Anchor | weak − frozen | strong − frozen | movement |
|---|---|---|---|---|
| AST 10-10 | α = 1 | +0.006 | +0.002 | 1.1e-4 |
| AST 10-10 | α = 0.3 | +0.012 | +0.004 | 2.9e-4 |
| AST 10-10 | α = 0.1 | **+0.015** | +0.007 | 6.8e-4 |
| AST 10-10 | α = 0.03 | +0.002 | +0.011 | 1.7e-3 |
| AST 10-10 | α = 0.01 | −0.034 | +0.015 | 3.4e-3 |
| AST 10-10 | no anchor | −0.064 | +0.045 | — |
| AST 16-16 | α = 1 | +0.009 | +0.005 | 1.9e-4 |
| AST 16-16 | α = 0.3 | **+0.012** | +0.007 | 5.3e-4 |
| AST 16-16 | α = 0.1 | +0.011 | +0.008 | 1.2e-3 |
| AST 16-16 | α = 0.03 | −0.004 | +0.011 | 3.0e-3 |
| AST 16-16 | α = 0.01 | −0.031 | +0.013 | 5.8e-3 |
| AST 16-16 | no anchor | −0.063 | +0.031 | 5.8e-2 |

- The weak-label curve has the same shape on both checkpoints. It is flat and positive for α between 0.1 and 1, has a
  cliff between 0.03 and 0.01, and unanchored fine-tuning loses about 0.06.
- The cliff sits at a movement of about 2 to 3e-3 on both checkpoints. The peak is at about 0.5 to 1e-3.
- Clip mAP rises with every anchored run (10-10 α = 0.1: 0.75 → 0.78). The mask mass on the target stays close to frozen
  for α ≥ 0.1 (10-10: 0.72 to 0.73 vs 0.74 frozen; 16-16: 0.68 to 0.69 vs 0.71). It falls at α = 0.03 (0.60 to 0.64) before the IoU drops, so it warns of the cliff early.
- On strong labels the trade-off is monotone: looser anchors gain more. No α reaches E6's "useful" bar (+0.02 strong)
  while staying safe. The positive result is on the weak labels.

## Interpretation

Fine-tuning on clip tags does not have to destroy T-F localisation. With the backbone held within about 1e-3 relative
distance of its pretrained weights, the tags improve the token grid that the weak head reads. Further away it collapses.
This replicates on two AST checkpoints with different patch strides and on five independent scene sets. The window is
narrow, though (α from 0.1 to 1 helps; 0.03 is already neutral), so α has to be chosen on validation data in practice.

## Limits

- All scenes are synthetic mixtures of ESC-50 clips. A real strongly labelled SED set (e.g. DESED) is still needed.
- Both backbones are AST (same architecture and pretraining recipe). A non-AST audio transformer is the next
  replication.
- The gain is small in absolute terms (+0.01 to +0.015 IoU on a base of about 0.24).
- The criteria were fixed before E9, but α = 0.1 was chosen from E8 results. W1/W2 use only scene sets and a checkpoint
  that E8 did not see.

## Reproduce

`python experiments/e9_tfsed_mild_anchor/e9_report.py <key>=<summary> ...` (keys in the script). The figure and dose
table come from `python reports/2026-12-14-e9-tfsed-mild-anchor/make_figures.py`.
