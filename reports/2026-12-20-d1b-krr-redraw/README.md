# D1b: redrawing the random kernel helps KRR label learning on CIFAR-10 and CIFAR-100; a less noisy kernel hurts most students

**2026-12-20** · experiment `experiments/d1b_krr_redraw` · origin: D1 (`reports/2026-12-02-d1-dd-labels`) and
Random-Ideas PR #84 · **final (CIFAR-100 added 2026-12-21): R1 PASS, R2 PASS on both datasets**

## Question

Labels-only KRR distillation learns soft labels for 10 random real images per class by backpropagating through kernel
ridge regression on the features of random ConvNets. The D1 recipe draws 2 new random nets at every step. Does that
redrawing regularise the labels, so that they transfer better to students of other architectures?

Only the kernel sampling during label learning changes between arms. Images, kernel family, loss, optimiser, step
count, students and student training are those of D1. Each cell is 5 image sets × 2 student inits = 10 paired runs.

## Pre-stated criteria

- **R1:** `fresh2` beats `fixed1` by ≥ 1 pt with ≥ 8/10 paired wins on at least 3 of the 4 students, per dataset.
- **R2:** the student-mean accuracy does not decrease along `fixed1` → `pool4` → `pool32` → `fresh2` (0.3 pt
  tolerance per step).
- **R3 (descriptive):** `fresh8` against `fresh2`.

## Verdict on CIFAR-10: R1 PASS, R2 PASS; R3 goes against the simple reading

Test accuracy (%), mean of 10 runs:

| Student | hard labels | 1 fixed pair | 4 fixed pairs | 32 fixed pairs | fresh pair per step (D1) | fresh 8 nets per step |
|---|---|---|---|---|---|---|
| ConvNet-128 | 31.7 | 41.1 | 42.7 | 43.0 | **43.2** | 42.0 |
| ResNet-18 | 27.2 | 29.5 | 30.3 | 30.7 | **31.0** | 29.3 |
| ViT | 23.6 | 22.8 | 23.7 | 23.7 | **23.8** | 23.3 |
| MLP | 25.0 | 31.0 | 32.4 | 32.7 | **32.7** | 30.8 |
| mean of 4 | | 31.1 | 32.3 | 32.5 | 32.7 | 31.4 |

Paired differences, `fresh2` minus the arm (pt, 95 % bootstrap CI, wins out of 10):

| Student | − 1 fixed pair | − 4 fixed pairs | − 32 fixed pairs | − fresh 8 nets |
|---|---|---|---|---|
| ConvNet-128 | +2.10 [+1.91, +2.34], 10/10 | +0.46 [+0.23, +0.71], 8/10 | +0.18 [−0.01, +0.41], 7/10 | +1.15 [+1.01, +1.30], 10/10 |
| ResNet-18 | +1.43 [+0.94, +1.90], 10/10 | +0.70 [+0.43, +0.94], 9/10 | +0.23 [+0.06, +0.39], 9/10 | +1.71 [+1.37, +2.05], 10/10 |
| ViT | +0.99 [+0.36, +1.44], 9/10 | +0.10 [−0.13, +0.34], 7/10 | +0.12 [−0.25, +0.45], 7/10 | +0.51 [+0.18, +0.86], 8/10 |
| MLP | +1.71 [+1.56, +1.84], 10/10 | +0.30 [+0.16, +0.44], 8/10 | +0.03 [−0.12, +0.20], 6/10 | +1.88 [+1.58, +2.21], 10/10 |

- **R1 PASS** (3 of 4 students; the ViT is at +0.99 pt, just under the 1 pt bar).
- **R2 PASS:** the student mean rises 31.1 → 32.3 → 32.5 → 32.7. Most of the gain arrives with 4 distinct pairs, and
  32 pairs are within 0.2 pt of a fresh pair per step.
- **R3:** `fresh8` is worse than `fresh2` on all four students, by 0.5 to 1.9 pt. On ResNet-18 and the MLP it is no
  better than a single fixed pair. It sees four times as many distinct nets as `fresh2`, so the number of distinct
  kernels is not what makes the labels good.

![students](fig1_students_vs_kernel_sampling.png)

## Verdict on CIFAR-100: R1 PASS, R2 PASS; R3 depends on the student

Test accuracy (%), mean of 10 runs:

| Student | hard labels | 1 fixed pair | 4 fixed pairs | 32 fixed pairs | fresh pair per step (D1) | fresh 8 nets per step |
|---|---|---|---|---|---|---|
| ConvNet-128 | 18.3 | 30.3 | 32.6 | 33.0 | 32.7 | **34.5** |
| ResNet-18 | 12.6 | 18.8 | 21.8 | **22.3** | 22.3 | 21.8 |
| ViT | 10.0 | 11.4 | 17.8 | 19.8 | **20.0** | 15.2 |
| MLP | 10.7 | 15.2 | 17.6 | 19.2 | **19.5** | 16.2 |
| mean of 4 | | 18.9 | 22.4 | 23.6 | 23.6 | 21.9 |

Paired differences, `fresh2` minus the arm (pt, 95 % bootstrap CI, wins out of 10):

| Student | − 1 fixed pair | − 4 fixed pairs | − 32 fixed pairs | − fresh 8 nets |
|---|---|---|---|---|
| ConvNet-128 | +2.39 [+2.16, +2.62], 10/10 | +0.12 [−0.03, +0.28], 6/10 | −0.26 [−0.43, −0.08], 2/10 | −1.76 [−1.97, −1.55], 0/10 |
| ResNet-18 | +3.53 [+3.32, +3.75], 10/10 | +0.48 [+0.32, +0.65], 10/10 | −0.05 [−0.15, +0.05], 2/10 | +0.53 [+0.39, +0.68], 10/10 |
| ViT | +8.62 [+8.39, +8.88], 10/10 | +2.20 [+1.94, +2.44], 10/10 | +0.16 [−0.09, +0.41], 6/10 | +4.83 [+4.51, +5.12], 10/10 |
| MLP | +4.26 [+4.07, +4.47], 10/10 | +1.92 [+1.64, +2.20], 10/10 | +0.24 [+0.01, +0.47], 7/10 | +3.32 [+2.99, +3.62], 10/10 |

- **R1 PASS** (4 of 4 students, all 10/10). The effect is larger than on CIFAR-10: +2.4 to +8.6 pt.
- **R2 PASS:** the student mean rises 18.9 → 22.4 → 23.6 → 23.6. Here 4 pairs are not enough for the ViT and the MLP
  (2 pt short); 32 pairs match a fresh pair per step.
- **R3:** `fresh8` loses to `fresh2` on ResNet-18, the ViT and the MLP (by 0.5, 4.8 and 3.3 pt, all 10/10) but
  **wins on the ConvNet-128 student by 1.8 pt (10/10)**. That student has the architecture of the kernel's nets.
  So a less noisy kernel gives labels that fit the kernel's own architecture better and other architectures worse.
- Diagnostics on CIFAR-100 (KRR validation accuracy under own / new kernels; mean label row norm): 1 fixed pair
  0.283 / 0.211, norm 5.1; 4 pairs 0.339 / 0.300, norm 3.5; 32 pairs 0.331 / 0.325, norm 3.1; fresh pair 0.329, norm
  3.1; fresh 8 nets 0.295, norm 4.6. The single fixed pair overfits its kernel by 7 pt. Unlike on CIFAR-10, the
  `fresh8` labels also give a *less* accurate KRR predictor than `fresh2` (0.295 against 0.329) after the same 1500
  steps.

## Diagnostics (CIFAR-10)

| Arm | KRR val. acc., own kernels | KRR val. acc., new kernels | most negative off-class label | mean label row norm |
|---|---|---|---|---|
| 1 fixed pair | 0.438 | 0.426 | −0.99 | 0.85 |
| 4 fixed pairs | 0.447 | 0.440 | −0.89 | 0.76 |
| 32 fixed pairs | 0.443 | 0.443 | −0.86 | 0.74 |
| fresh pair per step | 0.446 | 0.446 | −0.86 | 0.74 |
| fresh 8 nets per step | 0.445 | 0.445 | −1.15 | 0.90 |

(One-hot labels under new kernels: 0.256. For the fresh arms "own" and "new" are the same kernels.)

- A single fixed pair overfits its kernel: 1.2 pt better under its own pair than under new ones, with larger labels.
  The overfit is gone by 32 pairs.
- `fresh8` does not overfit a kernel and its own KRR predictor is as accurate as `fresh2`'s (0.445 against 0.446).
  Yet its labels are the largest of all arms and the worst for students among the redrawn arms. This matches
  Random-Ideas PR #84, where an exact kernel gave a more accurate KRR predictor and worse student labels.

![diagnostics](fig2_kernel_overfit_and_label_norm.png)

## Reading

Two separate effects are visible on both datasets:

1. Labels learned against one fixed kernel overfit it. A handful of distinct kernels removes this.
2. Independently, a kernel averaged over more random nets per step gives larger labels that transfer worse. The
   candidate explanation is that the estimation noise of a two-net kernel acts like extra ridge on the KRR solve.
   D1c (`reports/2026-12-21-d1c-krr-noise`) tested this and **refuted it**: a 10× or 100× larger ridge makes the
   8-net labels worse, not better. On CIFAR-100 the less noisy kernel helps the student that shares the kernel's
   architecture and hurts the others, so the noise level trades fit to the kernel's architecture against transfer.

## Caveats

- IPC 10 only, one kernel family (ConvNet-128), one ridge (1e-3).
- `fresh8` also has four times the feature dimension per kernel; D1c separates noise from ridge, not from dimension.
- All arms are far below the D1 early-stopped-teacher baseline on CNN students; this run is about the mechanism of
  label learning, not a new best method.

## Reproduce

`D1_DATASETS=cifar10 experiments/d1b_krr_redraw/run.sh` (one 11 GB GPU, about 15 h; CIFAR-100 about 35 h). Figures:
`python make_figures.py <summary.json> [<summary.json>]`.
