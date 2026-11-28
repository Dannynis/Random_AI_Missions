# B8: which examples to write into a nearest-neighbour memory, on foundation features

**2026-11-28** · experiment `experiments/b8_exemplar_select` · origin Random-Ideas PR #62 · 10 seeds × 3 encoders × 2 datasets
(360 class-incremental runs, about 50 min on one small GPU, features cached).

## Verdict

| Pre-stated test (CIFAR-100, DINOv2 ViT-B/14, 20 items per class) | Result | Seeds | Verdict |
|---|---|---|---|
| **H1:** k-center beats random by ≥0.02 final accuracy | **+0.036** (0.844 vs 0.809) | 10/10 | **PASS** |
| **H2:** best real-exemplar arm beats one class mean (NCM) by ≥0.01 | **−0.020** (k-center 0.844 vs NCM 0.864) | 0/10 | **FAIL** |

- **Selection transfers.** The PR #62 effect (k-center writes beat random) is not a weak-encoder artefact. It holds
  for every encoder and both datasets on 10/10 seeds. It shrinks as the encoder gets stronger: +0.048 / +0.036 /
  +0.022 on CIFAR-100 for ViT-S / B / L.
- **But a single class mean beats every memory of real images**, at every budget up to 40 per class, on all six
  encoder × dataset cells (0/10 seeds each). With foundation features, the question "which real images to store" is
  dominated by storing no images at all.
- **The best memory is k-means centroids (not real points).** 20 centroids per class with the same top-3 cosine
  readout give 0.885 on CIFAR-100 / ViT-B: +0.021 over NCM and within 0.002 of storing all 500 training images (0.887).
  This multi-prototype idea is published: FeNeC (arXiv 2503.14301) extends single-prototype FeCAM with k-means
  centroids on a frozen backbone, and HydraCIL (arXiv 2606.09960) uses k-means prototypes for routing. So it is a
  replication, not a new result.

![Final accuracy vs memory budget](fig1_budget_curves.png)

![Gains at 20 per class vs encoder size](fig2_gains_vs_encoder.png)

## Numbers (final accuracy over all classes after the last stage, mean of 10 seeds)

CIFAR-100, 10 stages × 10 classes:

| Encoder | random@20 | herding@20 | k-center@20 | k-means centroids@20 | NCM | all images |
|---|---|---|---|---|---|---|
| ViT-S/14 | 0.726 | 0.758 | 0.773 | 0.835 | 0.801 | 0.841 |
| ViT-B/14 | 0.809 | 0.830 | 0.844 | 0.885 | 0.864 | 0.887 |
| ViT-L/14 | 0.867 | 0.887 | 0.889 | 0.916 | 0.902 | 0.918 |

CIFAR-10, 5 stages × 2 classes:

| Encoder | random@20 | herding@20 | k-center@20 | k-means centroids@20 | NCM | all images |
|---|---|---|---|---|---|---|
| ViT-S/14 | 0.912 | 0.934 | 0.944 | 0.962 | 0.951 | 0.970 |
| ViT-B/14 | 0.951 | 0.959 | 0.970 | 0.981 | 0.974 | 0.985 |
| ViT-L/14 | 0.963 | 0.975 | 0.982 | 0.992 | 0.987 | 0.993 |

Seed standard deviation is ≤0.004 for every arm at 20/class. Herding and k-center are deterministic given the class
features, so their spread is zero or tiny. At 1 item per class they coincide (both store the point nearest the mean).

## Protocol
As pre-stated in the experiment README. Frozen DINOv2 features (CLS + mean patch token, L2-normalised).
Class-incremental CIFAR-100 (10 stages) and CIFAR-10 (5 stages), each seed with its own class order and selection
randomness. Memory is written once per class and never rewritten. Readout: top-3 cosine neighbours, scores
Σ exp(cos/0.1). NCM uses the nearest class mean.

Note: with a frozen encoder and no rewrites, *final* accuracy does not depend on class order (only average
incremental accuracy does), so the seed spread measures selection randomness alone.

## What this means
- For the Random-Ideas memory-classifier line, the practical recommendation is to store k-means centroids, or the
  class mean if storage is tight, not images. Exemplar selection only matters if raw examples must be kept (for
  example, to fine-tune the encoder later).
- No GPU-scale follow-up is planned: the open part is covered by FeNeC-style multi-prototype methods.
