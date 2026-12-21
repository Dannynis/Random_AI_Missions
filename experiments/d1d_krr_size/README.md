# D1d: is label size what makes labels from a cleaner random-feature kernel transfer worse?

Follow-up to D1c (`experiments/d1c_krr_noise`, report `reports/2026-12-21-d1c-krr-noise`). D1 line, follow-up 3 of 3
(the last one).

## Hypothesis

In labels-only KRR distillation (10 random real images per class, labels learned through kernel ridge regression on
random ConvNet features, nets redrawn at every step), a kernel built from 8 nets per step gives worse labels for ViT
and MLP students than one built from 2 nets (D1b, D1c). D1c refuted the reading that the kernel noise acts as a
ridge: a larger ridge made the 8-net labels worse. In every D1c arm, though, the size of the labels (mean row norm)
tracked the loss on the ViT and MLP students: 1 net < 2 nets < 8 nets < 8 nets with a larger ridge.

Reading under test: the kernel noise helps because it keeps the labels small. If so, holding the 8-net labels at the
size of the 2-net labels *while they are learned* gives back what the 8-net kernel lost. A plain rescale after
learning should not be enough, because the students already pick their loss temperature on a selection set.

## Arms

Every arm draws new random ConvNet-128 nets at each of the 1500 steps, ridge 1e-3 (the D1 value).

| Arm | Nets per step | Size control |
|---|---|---|
| `fresh2` (D1 recipe) | 2 | none |
| `fresh8` | 8 | none |
| `fresh8s` | 8 | the `fresh8` labels rescaled once, after learning, to the mean row norm of `fresh2` |
| `fresh8n` | 8 | after every step, all labels rescaled so the mean row norm stays at or below that of `fresh2` |
| `fresh8c` | 8 | after every step, every row clipped to the mean row norm of `fresh2` |

The target norm comes from the `fresh2` labels of the same dataset and image set. `hard` (one-hot cross-entropy) is a
reference. The way the labels are used (MSE, or KD at T ∈ {2, 4, 8}) is chosen per arm and student on the validation
split of the selection image set, as in D1.

## Protocol

CIFAR-10 and CIFAR-100, IPC 10, D1's image sets. Students: ConvNet-128, ViT (patch 4, dim 192, depth 6), MLP
(2×1024), 1000 steps. Final scores on the test set: 5 image sets × 2 student inits = 10 paired runs per cell.
`fresh2` and `fresh8` are re-run so that every contrast is paired within this experiment.

## Pre-stated criteria (written before any D1d run)

- **S1 (label size mediates):** per student, the size-controlled arm picked on the selection set (`fresh8n` or
  `fresh8c`) recovers at least half of the `fresh2` − `fresh8` gap. Students whose gap is under 0.5 pt do not count
  as passing. Pass on at least 2 of the 3 students, per dataset. (On CIFAR-100 the ConvNet-128 student had a negative
  gap in D1c, so both the ViT and the MLP must pass there.)
- **S2 (descriptive):** the same measure for `fresh8s`. If S2 holds as well, the effect is pure scale and the
  temperature selection was simply too coarse.
- The reading is supported if S1 holds on both datasets. S1 failing on both closes the line: label size is then a
  symptom, not the cause.
- **Descriptive:** on the CIFAR-100 ConvNet-128 student, where 8 nets beat 2 nets, does size control remove the
  advantage?

## Prior work

- Label Solve (Nguyen et al., ICLR 2021, arXiv 2011.00050) solves for the least-norm labels under a fixed exact
  kernel; it does not study label size against transfer across student architectures.
- Soft labels carry most of the gain of recent distillation methods (Qin et al., NeurIPS 2024, arXiv 2406.10485).
- Student generalisation depends on how well the supervision aligns with the student's kernel ("supervision
  complexity", arXiv 2301.12245). This is the closest framing; it is not tested for labels learned through a
  random-feature kernel.
- RFAD (arXiv 2210.12067) treats the finite-width kernel error as a cost; the implicit ridge of random features is
  known for regression (arXiv 2002.08404), and D1c showed it does not carry over to label learning.
- No test was found of a label-size constraint during KRR label learning.

## Compute

Small models only (ConvNet-128 kernels, students ≤ 3 M parameters). One 11 GB GPU per dataset with 2 workers,
about 4 h for CIFAR-10 and 10 h for CIFAR-100.

## Reproduce

`D1_DATASETS=cifar10 ./run.sh` (and `cifar100`), with `RUN_DIR` and `LAB_DATA` set. `./run.sh tiny` is a pipeline
check: CIFAR-10, 2 students, 50 KRR steps, 50 student steps.
