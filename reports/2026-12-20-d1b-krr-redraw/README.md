# D1b: redrawing the random kernel helps KRR label learning on CIFAR-10, but a less noisy kernel hurts

**2026-12-20** · experiment `experiments/d1b_krr_redraw` · origin: D1 (`reports/2026-12-02-d1-dd-labels`) and
Random-Ideas PR #84 · **interim: CIFAR-10 complete, CIFAR-100 still running**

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

## Diagnostics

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

Two separate effects are visible on CIFAR-10:

1. Labels learned against one fixed kernel overfit it. A handful of distinct kernels removes this.
2. Independently, a kernel averaged over more random nets per step gives larger labels that transfer worse. The
   candidate explanation is that the estimation noise of a two-net kernel acts like extra ridge on the KRR solve.
   This is not tested here. D1c (`experiments/d1c_krr_noise`) tests it with 1, 2 and 8 nets per step and with a
   10× and 100× larger ridge on the 8-net kernel.

## Caveats

- CIFAR-10 only so far. The supporting reading in the README needs R1 on CIFAR-100 as well; the verdict line and the
  tables will be extended when that run ends.
- IPC 10 only, one kernel family (ConvNet-128), one ridge (1e-3).
- `fresh8` also has four times the feature dimension per kernel; D1c separates noise from ridge, not from dimension.
- All arms are far below the D1 early-stopped-teacher baseline on CNN students; this run is about the mechanism of
  label learning, not a new best method.

## Reproduce

`D1_DATASETS=cifar10 experiments/d1b_krr_redraw/run.sh` (one 11 GB GPU, about 15 h). Figures:
`python make_figures.py <summary.json> [<summary.json>]`.
