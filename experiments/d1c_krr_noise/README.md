# D1c: is the per-step noise of the random-feature kernel acting as a ridge in KRR label learning?

Follow-up to D1b (`experiments/d1b_krr_redraw`). D1 line, follow-up 2 of 3.

## Hypothesis

D1b's CIFAR-10 result (2026-12-20) has two parts. Redrawing the random ConvNets at every step helps (fresh pair per
step beats one fixed pair by 1.0 to 2.1 pt on all four students). But the descriptive arm `fresh8`, which also redraws
every step and builds each kernel from 8 nets instead of 2, is *worse* than `fresh2` on every student (−0.5 to −1.9
pt, 8/10 to 10/10 paired losses) and falls to the level of the single fixed pair on ResNet-18 and the MLP. Its labels
sit further from the simplex (row norm 0.90 against 0.74). Random-Ideas PR #84 saw the same direction on MNIST: an
exact, noise-free kernel made worse labels than its random-feature version.

So kernel *diversity* is not enough. Reading: a kernel built from few random nets is a noisy estimate, and that noise
regularises the labels like a ridge on the KRR solve. If the reading is right:

1. the dose continues below 2 nets: one net per step is at least as good as two, and
2. a larger ridge gives the 8-net kernel back what it lost.

## Arms

Every arm draws new random ConvNet-128 nets at every one of the 1500 steps. Only the number of nets per kernel and the
ridge change (ridge is relative to the mean kernel diagonal, as in D1).

| Arm | Nets per step | Ridge |
|---|---|---|
| `fresh1` | 1 | 1e-3 |
| `fresh2` (D1 recipe) | 2 | 1e-3 |
| `fresh8` | 8 | 1e-3 |
| `fresh8r2` | 8 | 1e-2 |
| `fresh8r1` | 8 | 1e-1 |
| `fresh2r2` (descriptive) | 2 | 1e-2 |

`hard` (one-hot cross-entropy on the same images) is a reference. The way the labels are used (MSE, or KD at
T ∈ {2, 4, 8}) is chosen per arm and student on the validation split of the selection image set (seed 100), as in D1.

## Protocol

CIFAR-10 and CIFAR-100, IPC 10, D1's image sets. Students: ConvNet-128, ViT (patch 4, dim 192, depth 6) and MLP
(2×1024), 1000 steps. ResNet-18 is left out to fit the compute (it is the slow student and agreed with the others in
D1b). Final scores on the test set: 5 image sets × 2 student inits = 10 paired runs per cell. `fresh2` and `fresh8`
are re-run here so that every contrast is paired within this experiment.

## Pre-stated criteria (written before any D1c run, and before D1b's CIFAR-100 result)

- **N1 (noise dose):** the student-mean accuracy is ordered `fresh1` ≥ `fresh2` ≥ `fresh8` (0.3 pt tolerance per
  step), and `fresh1` beats `fresh8` by ≥ 1 pt with ≥ 8/10 paired wins on at least 2 of the 3 students. Per dataset.
- **N2 (a ridge substitutes for the noise):** per student, the ridge variant of `fresh8` (`fresh8r2` or `fresh8r1`,
  picked on the selection set) recovers at least half of the `fresh2` − `fresh8` gap. Students whose gap is under
  0.5 pt do not count as passing. Pass on at least 2 of the 3 students, per dataset.
- The reading is supported if N1 and N2 hold on both datasets. N1 without N2 means the noise does something a plain
  ridge does not. N2 without N1 means two nets is already near the optimum.
- **Descriptive:** `fresh2r2` shows whether the D1 ridge was simply too small for every arm.

## Prior work

- RFAD (Loo et al., NeurIPS 2022, arXiv 2210.12067) uses random-feature NNGP estimates in place of the exact kernel
  for speed and treats the finite-width error as a cost to be reduced with more networks.
- FRePo (Zhou et al., NeurIPS 2022, arXiv 2206.00719) refreshes a pool of networks to avoid memorising one network.
- Random-feature noise acting as an implicit ridge is known for regression itself (Jacot et al., "Implicit
  regularization of random feature models", ICML 2020, arXiv 2002.08404). It has not been tested, as far as found,
  for labels *learned through* the kernel and then given to students of other architectures.

## Compute

Small models only (ConvNet-128 kernels, students ≤ 3 M parameters). One 11 GB GPU per dataset with 2 workers.

## Reproduce

`D1_DATASETS=cifar10 ./run.sh` (and `cifar100`), with `RUN_DIR` and `LAB_DATA` set. `./run.sh tiny` is a pipeline
check: CIFAR-10, 4 arms, 2 students, 50 KRR steps, 50 student steps.
