# D1b: does redrawing the random kernel regularise KRR label learning?

Follow-up to D1 (`experiments/d1_dd_labels`, report `reports/2026-12-02-d1-dd-labels`). Origin: Random-Ideas
`2026-12-19-dd-krr-kernel` (PR #84).

## Hypothesis

Labels-only KRR distillation learns soft labels for a few real images by backpropagating through kernel ridge
regression on the features of *freshly drawn* random ConvNets at every step. On MNIST (PR #84), an exact, noise-free
MLP-NNGP kernel gave worse student labels than its random-feature version (−2.1 to −2.7 pt on every student), even
though its own KRR predictor was more accurate. Reading: redrawing the random features each step keeps the labels from
overfitting one kernel, and that is part of why they transfer to students of other architectures. This was not tested
there.

D1b tests the reading directly on CIFAR. Only the kernel sampling during label learning changes. The images, kernel
family (random ConvNet-128), loss, optimiser, step count, students, student training and evaluation are those of D1.

## Arms (kernel sampling while the labels are learned)

| Arm | Kernels seen over 1500 steps | Per-step kernel |
|---|---|---|
| `fresh2` (D1 recipe) | 3000 random ConvNets | 2 nets |
| `pool32` | 32 fixed pairs, cycled | 2 nets |
| `pool4` | 4 fixed pairs, cycled | 2 nets |
| `fixed1` | 1 fixed pair | 2 nets |
| `fresh8` (descriptive) | 12000 random ConvNets | 8 nets (lower per-step noise) |

`hard` (one-hot cross-entropy on the same images) is a reference. For each kernel arm and student, the way the labels
are used (MSE, or KD at T ∈ {2, 4, 8}) is chosen on the validation split of the selection image set (seed 100), as in
D1.

## Protocol

CIFAR-10 and CIFAR-100, IPC 10, random real images from the 45k pool (D1's image sets). Students: ConvNet-128,
ResNet-18, ViT (patch 4, dim 192, depth 6) and MLP (2×1024), 1000 steps, as in D1. Final scores on the test set:
5 image sets × 2 student inits = 10 paired runs per cell.

Diagnostics per label set: the KRR predictor's validation accuracy under the kernels the labels were trained with
(`own`) and under 4 new random pairs (`fresh`), plus the most negative off-class entry. If the reading is right,
`fixed1` should score higher on `own` than on `fresh`, and should push its labels further from the simplex.

## Pre-stated criteria

- **R1 (redraw helps):** `fresh2` beats `fixed1` by ≥ 1 pt with ≥ 8/10 paired wins on at least 3 of the 4 students.
  Judged per dataset. The reading is supported if R1 holds on both CIFAR-10 and CIFAR-100.
- **R2 (dose):** the mean accuracy over the 4 students does not decrease along `fixed1` → `pool4` → `pool32` →
  `fresh2` (0.3 pt tolerance per step), on each dataset.
- **R3 (descriptive):** `fresh8` against `fresh2` separates the number of distinct kernels from per-step noise. If
  `fresh8` ≥ `fresh2`, the gain comes from kernel diversity rather than from noise.

## Prior work

- RFAD (Loo et al., NeurIPS 2022, arXiv 2210.12067) replaces KIP's exact NTK with random-feature NNGP estimates from
  randomly initialised finite networks, mainly for speed, and reports competitive accuracy.
- FRePo (Zhou et al., NeurIPS 2022, arXiv 2206.00719) keeps a pool of networks and refreshes them so that the
  distilled set does not memorise one network.
- Neither isolates, at fixed kernel family and fixed compute, the number of distinct kernels seen during label-only
  learning, or measures its effect on labels that transfer across student architectures. That is the measurement here.

## Compute

Small models only (ConvNet-128 kernel, students ≤ 11 M parameters). It runs on one 11 GB GPU per dataset with
2 workers: about 60 label sets, 160 selection runs and 240 final runs per dataset.

## Reproduce

`D1_DATASETS=cifar10 ./run.sh` (and `cifar100`), with `RUN_DIR` and `LAB_DATA` set. `./run.sh tiny` is a pipeline
check: CIFAR-10, 3 kernel arms, 2 students, 50 KRR steps, 50 student steps.
