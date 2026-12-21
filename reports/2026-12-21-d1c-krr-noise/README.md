# D1c: the noise of a few-net kernel is not a ridge in KRR label learning

**2026-12-21** · experiment `experiments/d1c_krr_noise` · origin: D1b (`reports/2026-12-20-d1b-krr-redraw`) and
Random-Ideas PR #84 · D1 line, follow-up 2 of 3

## Question

Labels-only KRR distillation learns soft labels for 10 random real images per class through kernel ridge regression
on the features of random ConvNets, redrawn at every step. D1b found that a kernel built from 8 nets per step gives
worse labels for students than one built from 2 nets. The reading under test: the estimation noise of a few-net
kernel regularises the labels like extra ridge on the KRR solve. If so, (1) one net per step is at least as good as
two, and (2) a larger ridge gives the 8-net kernel back what it lost.

All arms redraw the nets at every step. Only the number of nets per kernel (1, 2, 8) and the ridge (1e-3, 1e-2, 1e-1
of the mean kernel diagonal) change. CIFAR-10 and CIFAR-100, IPC 10, students ConvNet-128, ViT and MLP, 10 paired runs
per cell (5 image sets × 2 student inits).

## Pre-stated criteria

- **N1:** student-mean accuracy ordered `fresh1` ≥ `fresh2` ≥ `fresh8` (0.3 pt tolerance), and `fresh1` beats
  `fresh8` by ≥ 1 pt with ≥ 8/10 wins on at least 2 of 3 students. Per dataset.
- **N2:** the ridge variant of `fresh8` picked on the selection set recovers at least half of the `fresh2` −
  `fresh8` gap on at least 2 of 3 students. Per dataset.
- The reading is supported only if N1 and N2 hold on both datasets.

## Verdict: N1 PASS on CIFAR-10, FAIL on CIFAR-100; N2 FAIL on both. The reading is refuted.

Test accuracy (%), mean of 10 runs:

| Dataset | Student | hard | 1 net | 2 nets (D1) | 8 nets | 8 nets, ridge 1e-2 | 8 nets, ridge 1e-1 | 2 nets, ridge 1e-2 |
|---|---|---|---|---|---|---|---|---|
| CIFAR-10 | ConvNet-128 | 31.7 | **43.5** | 43.2 | 42.0 | 41.7 | 39.0 | 42.9 |
| CIFAR-10 | ViT | 23.6 | **23.9** | 23.8 | 23.3 | 23.2 | 21.6 | 23.8 |
| CIFAR-10 | MLP | 25.0 | **33.8** | 32.7 | 30.8 | 30.7 | 28.4 | 32.5 |
| CIFAR-10 | mean of 3 | | 33.7 | 33.2 | 32.1 | | | |
| CIFAR-100 | ConvNet-128 | 18.3 | 30.3 | 32.7 | **34.5** | 34.5 | 33.5 | 33.2 |
| CIFAR-100 | ViT | 10.0 | 18.4 | **20.0** | 15.2 | 13.9 | 12.5 | 19.9 |
| CIFAR-100 | MLP | 10.7 | **20.9** | 19.5 | 16.2 | 16.1 | 15.1 | 19.2 |
| CIFAR-100 | mean of 3 | | 23.2 | 24.1 | 21.9 | | | |

Paired differences (pt, 95 % bootstrap CI, wins out of 10):

| Dataset | Student | 1 net − 8 nets | 2 nets − 1 net | 2 nets − 8 nets | 2 nets − 8 nets ridge 1e-2 | 2 nets − 8 nets ridge 1e-1 |
|---|---|---|---|---|---|---|
| CIFAR-10 | ConvNet-128 | +1.48 [+1.06, +1.87], 10/10 | −0.34 [−0.69, +0.07], 3/10 | +1.15 [+1.01, +1.30], 10/10 | +1.52 [+1.33, +1.70], 10/10 | +4.15 [+3.83, +4.47], 10/10 |
| CIFAR-10 | ViT | +0.57 [+0.20, +0.85], 9/10 | −0.06 [−0.38, +0.25], 5/10 | +0.51 [+0.18, +0.86], 8/10 | +0.68 [+0.27, +1.03], 8/10 | +2.20 [+1.64, +2.82], 10/10 |
| CIFAR-10 | MLP | +2.97 [+2.49, +3.44], 10/10 | −1.09 [−1.45, −0.77], 0/10 | +1.88 [+1.58, +2.21], 10/10 | +2.01 [+1.67, +2.33], 10/10 | +4.26 [+3.79, +4.74], 10/10 |
| CIFAR-100 | ConvNet-128 | −4.23 [−4.43, −4.06], 0/10 | +2.48 [+2.34, +2.60], 10/10 | −1.76 [−1.97, −1.55], 0/10 | −1.74 [−1.94, −1.56], 0/10 | −0.82 [−0.97, −0.65], 0/10 |
| CIFAR-100 | ViT | +3.28 [+2.99, +3.57], 10/10 | +1.56 [+1.15, +1.94], 10/10 | +4.83 [+4.51, +5.12], 10/10 | +6.10 [+5.85, +6.38], 10/10 | +7.51 [+7.29, +7.74], 10/10 |
| CIFAR-100 | MLP | +4.73 [+4.43, +5.03], 10/10 | −1.41 [−1.61, −1.22], 0/10 | +3.32 [+2.99, +3.62], 10/10 | +3.36 [+3.07, +3.64], 10/10 | +4.38 [+4.17, +4.60], 10/10 |

- **N1, CIFAR-10: PASS.** The student mean falls 33.7 → 33.2 → 32.1 from 1 to 2 to 8 nets. One net beats 8 nets by
  ≥ 1 pt on the ConvNet and the MLP (10/10 each).
- **N1, CIFAR-100: FAIL.** The order is broken: 2 nets (24.1) beat 1 net (23.2). One net still beats 8 nets on the
  ViT and the MLP, but the ConvNet-128 student prefers *more* nets at every step of the dose (30.3 → 32.7 → 34.5).
- **N2: FAIL on both datasets, 0 of 3 students.** A 10× larger ridge leaves the 8-net labels where they were or
  makes them worse (−0.1 to −1.3 pt against plain 8 nets). A 100× larger ridge costs another 1 to 3 pt. No student
  recovers any part of the gap.
- **Descriptive:** a 10× ridge on the 2-net kernel changes little (−0.3 to +0.5 pt), so the D1 ridge was not simply
  too small.

![noise and ridge](fig1_noise_and_ridge.png)

## Diagnostics

| Dataset | Arm | KRR val. acc., own kernels | KRR val. acc., new kernels | mean label row norm |
|---|---|---|---|---|
| CIFAR-10 | 1 net | 0.437 | 0.437 | 0.64 |
| CIFAR-10 | 2 nets | 0.446 | 0.446 | 0.74 |
| CIFAR-10 | 8 nets | 0.445 | 0.445 | 0.90 |
| CIFAR-10 | 8 nets, ridge 1e-2 | 0.445 | 0.445 | 0.93 |
| CIFAR-10 | 8 nets, ridge 1e-1 | 0.446 | 0.428 | 1.29 |
| CIFAR-100 | 1 net | 0.322 | 0.322 | 2.35 |
| CIFAR-100 | 2 nets | 0.329 | 0.329 | 3.05 |
| CIFAR-100 | 8 nets | 0.295 | 0.295 | 4.60 |
| CIFAR-100 | 8 nets, ridge 1e-2 | 0.301 | 0.291 | 4.83 |
| CIFAR-100 | 8 nets, ridge 1e-1 | 0.323 | 0.269 | 6.19 |

("Own" uses the arm's ridge; "new" uses ridge 1e-3 for every arm.)

- The label size grows with the number of nets per kernel, and it grows again with the ridge. A ridge shrinks the
  KRR predictor, and the learned labels grow to compensate. So a ridge on the solve moves the labels in the same
  direction as a cleaner kernel, the opposite of what the reading needs.
- Label size tracks transfer to the ViT and the MLP in every arm. It does not track the ConvNet-128 student on
  CIFAR-100, which is best with the large 8-net labels.

## Reading

- Kernel noise does regularise the learned labels (fewer nets, smaller labels), but an explicit ridge on the KRR
  solve is not a substitute for it. In label learning the ridge sits inside the function the labels are optimised
  through, so the labels undo it.
- The best noise level depends on the student. Labels from a cleaner kernel fit the kernel's own architecture
  better: on CIFAR-100 the ConvNet-128 student gains 4.2 pt from 1 to 8 nets. Students of other architectures lose
  3 to 5 pt along the same path. On CIFAR-10 the same split is not visible; every student prefers fewer nets.
- For the two students without a convolutional prior the result is consistent across datasets: 1 or 2 nets per
  step, never 8. The MLP prefers a single net on both datasets (+1.1 and +1.4 pt over two, 10/10).
- What is untested: whether a direct penalty on label size reproduces the benefit of the noise. The diagnostics
  suggest it for the ViT and MLP students, but that is post hoc.

## Caveats

- IPC 10, one kernel family (ConvNet-128), 1500 label-learning steps for every arm. The 8-net kernel on CIFAR-100
  also has a less accurate KRR predictor after those steps (0.295 against 0.329), so part of its loss on that dataset
  may be slower optimisation and not only label size.
- More nets also means a larger feature dimension per kernel; noise and dimension are not separated.
- ResNet-18 was left out to fit the compute. In D1b it sided with the ViT and MLP (8 nets worse on both datasets).
- All arms stay below the tuned early-stopped-teacher baseline of D1 on CNN students. This is about the mechanism
  of label learning, not a new best method.

## Reproduce

`D1_DATASETS=cifar10 experiments/d1c_krr_noise/run.sh` (and `cifar100`; one 11 GB GPU each, 4 to 10 h). Figure:
`python make_figures.py <summary.json> <summary.json>`.
