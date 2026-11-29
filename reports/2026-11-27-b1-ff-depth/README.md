# B1: layer-local learning composes with depth on CIFAR, then plateaus — and trails backprop by 12-23 pp (5-9 pp with aux heads, not closed by width)

**2026-11-27** · verdict for B1. Origin: Random-Ideas PR #46 (`2026-11-11-forward-forward-negatives`) and PR #60
(`2026-11-25-ff-selfsup-pairwise`). Code: `experiments/b1_ff_depth/b1_depth.py`. Results:
`results/b1_ff_depth/1303586/summary.json`. Full run: 3 rules × depth {4, 8, 12} × CIFAR-10/100 × 3 seeds = 54 cells
on a single 48 GB GPU (~3 h wall clock, 3 cells at a time). Figures: `make_figures.py`.

## Question

On MNIST with a 3×500 MLP, the daily runs split Forward-Forward's gap to backprop into **locality** (free: greedy
layer-local cross-entropy beat the backprop MLP) and **the goodness objective** (the cost). Their sharpest negative was
that **depth added nothing** to a local learner — the layers acted like independent one-layer classifiers. MNIST can't
test whether locality composes, because one layer is nearly enough there. On CIFAR it is not.

Same conv stack for every rule (3×3 conv → BN → ReLU blocks, widths 64→512, stride-2 where width grows, GAP + linear
head), crop+flip augmentation, SGD + cosine, 40 epochs:
- **`bp`**: end-to-end backprop (40 epochs for the whole network). Detached per-block linear probes give its depth
  curve.
- **`local_ce`**: greedy layer-local cross-entropy. Each block gets **40 epochs of its own** on the frozen,
  detached output of the blocks below, with its own linear-on-GAP CE head. This is locality with a standard loss.
- **`ff`**: greedy layer-local goodness with the pairwise SymBa loss (supervised Forward-Forward, label written into
  extra input channels, no BN, RMS norm between blocks). The readout is a neutral-overlay linear probe per block. This
  is locality plus the goodness loss.

Local rules therefore get *more* optimisation steps than backprop (depth × 40 epochs), so a gap is not a step
shortage.

## Pre-stated criteria

- **H1 parity (pass):** on CIFAR-10, the best local rule is within **3 pp** of `bp` at equal depth on ≥2/3 seeds.
- **H2 composition (pass):** for the best local rule, the deepest block's probe beats the first block's by **≥5 pp** on
  CIFAR-10 on ≥2/3 seeds. **Fail:** the local depth curve is flat while `bp`'s is not.

## Verdict

- **H1: FAIL.** The gap to backprop is large, and it widens with depth until both plateau.
- **H2: PASS as stated (+33 pp, 3/3 seeds).** Local CE composes, unlike on MNIST. The caveat the bar didn't anticipate
  is that it **stops composing at about block 7**, while backprop keeps gaining to block 10-12.

Test accuracy at the last block, mean of 3 seeds (seed std ≤ 0.007 everywhere):

| dataset | depth | bp | local CE | FF goodness | gap bp − local CE |
|---|---|---|---|---|---|
| CIFAR-10 | 4 | 0.852 | 0.727 | 0.431 | 12.5 pp |
| CIFAR-10 | 8 | 0.932 | 0.767 | 0.435 | 16.4 pp |
| CIFAR-10 | 12 | 0.933 | 0.765 | 0.379 | 16.7 pp |
| CIFAR-100 | 4 | 0.574 | 0.429 | 0.115 | 14.5 pp |
| CIFAR-100 | 8 | 0.727 | 0.510 | 0.145 | 21.7 pp |
| CIFAR-100 | 12 | 0.730 | 0.497 | 0.124 | 23.3 pp |

![accuracy vs depth](fig1_acc_vs_depth.png)

### Where each rule stops composing (depth-12 networks)

| | CIFAR-10 block 1 | block 6 | peak (block) | block 12 |
|---|---|---|---|---|
| bp | 0.26 | 0.69 | 0.933 (12) | 0.933 |
| local CE | 0.43 | 0.76 | 0.768 (7) | 0.765 |
| FF goodness | 0.30 | 0.45 | 0.454 (6) | 0.379 |

![block curves](fig2_block_curves.png)

What the curves show:
1. **Greedy blocks are discriminative early.** Local CE's block-1 probe is 0.43 against backprop's 0.26: each greedy
   block is pushed to be a good classifier by itself.
2. **They stop gaining after ~7 blocks.** Blocks 7-12 add +0.0 pp on CIFAR-10 and slightly hurt on CIFAR-100
   (0.510 → 0.497). Backprop's early blocks are worse probes but keep information that later blocks use; its curve
   crosses local CE at block 7 (CIFAR-10) and block 9 (CIFAR-100).
3. **The goodness objective is far worse at conv depth than on MNIST.** It peaks at block 6 and then *degrades*
   (0.45 → 0.38 on CIFAR-10). It is 42-61 pp below backprop and 30-39 pp below local CE, so on CIFAR both locality
   and the goodness loss are costs, and the goodness loss is the larger one.

So the MNIST conclusion ("locality is free, the loss is the cost") does **not** carry over to a hard task. The
threshold → pairwise loss fix that closed FF's gap on MNIST leaves it about 50 pp behind backprop on CIFAR-10. Even with a
standard CE loss, greedy locality costs 12-23 pp and caps useful depth at about 7 blocks.

## Relation to prior work

Greedy layerwise CE on CIFAR trailing backprop by a few points with *strong* auxiliary heads is known (Belilovsky et
al., ICML 2019; Nøkland & Eidnes, 2019). The plateau matches the **information collapse** described by InfoPro (Wang et
al., ICLR 2021, arXiv 2101.10832): a module trained only on its own CE throws away input information that later
modules need. InfoPro fixes this with a reconstruction term. Our linear-on-GAP local head is deliberately the
weakest readout, which is the FF-style setting (one linear readout per layer). That is why the gap here is larger
than in those papers. What this report adds is a controlled three-way decomposition (bp / local CE / FF goodness) at
equal architecture with a full per-block depth curve, showing where each rule stops composing.

## Follow-up B1b (2026-11-28/29): is the gap locality, or the weak local objective?  P1 FAIL, P2 FAIL

Two stronger local objectives at depth {8, 12}, same seeds, epochs and schedule as the main sweep:
- **`local_aux`**: Belilovsky-style auxiliary head per block (conv + 2×2 pool + linear) instead of linear-on-GAP.
- **`local_rec_clip`**: local CE plus an InfoPro-style 1×1 reconstruction of the block input (weight 1), with the
  gradient norm clipped to 1.0. The unclipped `local_rec` diverged at the first 256-wide block in every seed (probes at
  chance from block 5 on), so the clipped variant was written down as the repair before re-running. The unclipped
  cells are kept in the results as an instrument failure.

Pre-stated: **P1**, the best variant is within 3 pp of `bp` at d8 on CIFAR-10. **P2**, `local_rec_clip`'s block-12
probe beats its block-6 probe by ≥2 pp on CIFAR-10 at d12 (the plateau lifts).

| depth-8 test accuracy, 3 seeds | CIFAR-10 | CIFAR-100 |
|---|---|---|
| `bp` | 0.932 | 0.727 |
| `local_aux` | 0.873 ± 0.001 | 0.654 ± 0.001 |
| `local_rec_clip` | 0.764 ± 0.005 | 0.486 ± 0.004 |
| `local_ce` (main sweep) | 0.768 | 0.513 |

- **P1: FAIL.** `local_aux` closes about two thirds of the local-CE gap (16.4 pp down to 5.8 pp on CIFAR-10) but not
  parity. It also moves the plateau *earlier*: its probe saturates at block 4 (CIFAR-10) and peaks at block 5 then
  declines on CIFAR-100 (0.654 → 0.632 by block 12).
- **P2: FAIL.** `local_rec_clip` gains only +0.5 pp from block 6 to block 12 on CIFAR-10 (+1.1 pp on CIFAR-100, which
  then also declines after block 8). It is indistinguishable from plain local CE (0.765 vs 0.766 at d12): with
  clipping, the reconstruction term at weight 1 neither helps nor hurts. We did not tune its weight further, as no new
  bar was stated for that.

![B1b block curves](fig3_b1b_objectives.png)

## Follow-up B1c (2026-11-28/29): does width close the gap?  W1 FAIL, W2 FAIL

Prior work (arXiv 2610.00753) reports that width lets greedy layer-wise self-supervised learning rival backprop, and
Belilovsky et al. used wide blocks. B1c multiplies every block's channels by 2 and 4 (`B1_WMULT`) for `bp` and
`local_aux` at depth 8, 3 seeds. Pre-stated: **W1**, within 3 pp at ×4 on CIFAR-10. **W2**, the ×4 gap is ≥2 pp smaller
than the ×1 gap of 5.8 pp.

| depth 8, gap = bp − local_aux | ×1 | ×2 | ×4 |
|---|---|---|---|
| CIFAR-10 bp / local_aux | 0.932 / 0.873 | 0.939 / 0.884 | 0.942 / 0.889 |
| CIFAR-10 gap | 5.8 pp | 5.5 pp | **5.3 pp** |
| CIFAR-100 bp / local_aux | 0.727 / 0.654 | 0.753 / 0.662 | 0.769 / 0.675 |
| CIFAR-100 gap | 7.3 pp | 9.1 pp | **9.3 pp** |

Seed std ≤ 0.0025 in every cell.

- **W1: FAIL** (5.3 pp at ×4).
- **W2: FAIL.** The gap shrinks by only 0.5 pp on CIFAR-10 and *widens* by 2 pp on CIFAR-100, because backprop gains
  more from width (+4.2 pp) than the local learner (+2.2 pp). The local learner's early plateau (block 3-4) is the same
  at every width.

![B1c width](fig4_b1c_width.png)

## Overall B1 conclusion

At controlled architecture and schedule on CIFAR, greedy layer-local supervised learning trails backprop by 5-9 pp even
with the strongest objective tried (conv auxiliary heads), 16x more parameters (×4 width), and depth-× more optimisation
steps. The gap does not shrink with width, and every local objective stops composing after 4-8 blocks. The
reconstruction repair for information collapse, at the weight tried, did not lift the plateau. B1 is closed; the
LLM-scale sequel is already covered by published work (see `HYPOTHESES.md`). Figures for B1b/B1c:
`make_figures_b1bc.py`; results in `results/b1_ff_depth/{1309619,1309620}` (B1b) and `{1309642,1309643}` (B1c).

## Caveats

- One architecture family (plain conv, no residuals) and one optimiser recipe tuned for backprop (SGD 0.1, cosine).
  Local rules may prefer other learning rates. The FF arm especially got no tuning beyond the MNIST recipe.
- `ff` readout uses a neutral label overlay with linear probes. Hinton's goodness-over-all-labels readout was not
  tried, though on MNIST the two readouts were close.
- B1b/B1c used one learning-rate recipe; the aux-head variant had one conv layer more in its readout than bp.
- Each local block trains for 40 epochs on a frozen base, so local rules used up to 12× backprop's per-block
  optimisation. A shorter local schedule could only make them look worse.
