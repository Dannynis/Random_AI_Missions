# D1d: label size explains part of why a cleaner kernel gives labels that transfer worse, not all of it

**2026-12-22** · experiment `experiments/d1d_krr_size` · origin: D1c (`reports/2026-12-21-d1c-krr-noise`) ·
D1 line, follow-up 3 of 3 (the last one)

## Question

Labels-only KRR distillation learns soft labels for 10 random real images per class through kernel ridge regression
on the features of random ConvNets, redrawn at every step. A kernel built from 8 nets per step gives worse labels for
ViT and MLP students than one built from 2 nets (D1b, D1c), and the 8-net labels are larger. The reading under test:
the noise of a few-net kernel helps because it keeps the labels small. If so, holding the 8-net labels at the 2-net
size while they are learned gives back what the 8-net kernel lost.

Arms, all at ridge 1e-3 with nets redrawn each step: 2 nets; 8 nets; 8 nets rescaled once after learning to the
2-net mean row norm (`fresh8s`); 8 nets with the mean row norm capped at that size after every step (`fresh8n`);
8 nets with every row clipped to that size after every step (`fresh8c`). CIFAR-10 and CIFAR-100, IPC 10, students
ConvNet-128, ViT and MLP, 10 paired runs per cell (5 image sets × 2 student inits).

## Pre-stated criteria

- **S1:** per student, the size-controlled arm picked on the selection set (`fresh8n` or `fresh8c`) recovers at
  least half of the `fresh2` − `fresh8` gap. Students with a gap under 0.5 pt do not count. Pass on at least 2 of 3
  students, per dataset.
- **S2 (descriptive):** the same for `fresh8s`.
- The reading is supported only if S1 holds on both datasets.

## Verdict: S1 PASS on CIFAR-10, FAIL on CIFAR-100; S2 FAIL on both. The reading is not supported as stated.

Test accuracy (%), mean of 10 runs:

| Dataset | Student | hard | 2 nets (D1) | 8 nets | 8 nets, rescaled after | 8 nets, mean size capped | 8 nets, rows clipped |
|---|---|---|---|---|---|---|---|
| CIFAR-10 | ConvNet-128 | 31.7 | **43.2** | 42.0 | 42.0 | 42.6 | 42.6 |
| CIFAR-10 | ViT | 23.6 | **23.8** | 23.3 | 22.9 | 23.4 | 23.3 |
| CIFAR-10 | MLP | 25.0 | **32.7** | 30.8 | 31.1 | 32.0 | 32.1 |
| CIFAR-100 | ConvNet-128 | 18.3 | 32.7 | **34.5** | 32.5 | 33.0 | 33.1 |
| CIFAR-100 | ViT | 10.0 | **20.0** | 15.2 | 16.1 | 16.8 | 16.8 |
| CIFAR-100 | MLP | 10.6 | **19.5** | 16.2 | 15.9 | 17.0 | 17.0 |

Share of the 2-net − 8-net gap that size control gives back (pt over plain 8 nets, 95 % bootstrap CI, wins out of 10):

| Dataset | Student | gap (pt) | S1: size held during learning (picked arm) | share | S2: rescaled after learning | share |
|---|---|---|---|---|---|---|
| CIFAR-10 | ConvNet-128 | +1.15 | +0.61 [+0.36, +0.89], 10/10 (mean capped) | 53 % | −0.04 [−0.22, +0.14], 4/10 | −3 % |
| CIFAR-10 | ViT | +0.51 | −0.06 [−0.51, +0.33], 4/10 (rows clipped) | −12 % | −0.41 [−0.98, +0.19], 3/10 | −80 % |
| CIFAR-10 | MLP | +1.88 | +1.31 [+0.81, +1.78], 9/10 (rows clipped) | 70 % | +0.31 [+0.04, +0.58], 7/10 | 16 % |
| CIFAR-100 | ConvNet-128 | −1.76 | −1.34 [−1.59, −1.13], 0/10 (rows clipped) | n/a | −1.98 [−2.19, −1.76], 0/10 | n/a |
| CIFAR-100 | ViT | +4.83 | +1.67 [+1.43, +1.89], 10/10 (mean capped) | 35 % | +0.98 [+0.58, +1.37], 10/10 | 20 % |
| CIFAR-100 | MLP | +3.32 | +0.84 [+0.56, +1.11], 9/10 (mean capped) | 25 % | −0.29 [−0.63, +0.06], 3/10 | −9 % |

- **S1, CIFAR-10: PASS (2 of 3).** Holding the label size gives back 53 % of the gap on the ConvNet and 70 % on the
  MLP. The ViT gap is only 0.5 pt and nothing is recovered.
- **S1, CIFAR-100: FAIL (0 of 3).** Size control helps the ViT and the MLP reliably (+1.7 and +0.8 pt, 10/10 and
  9/10), but that is 35 % and 25 % of gaps of 4.8 and 3.3 pt. Most of the loss remains.
- **S2: FAIL on both datasets, 0 of 3.** Rescaling after learning recovers a fifth of the gap at best. The effect is
  not pure scale; the constraint has to act while the labels are learned.
- **Descriptive, CIFAR-100 ConvNet-128:** the 8-net labels beat the 2-net labels by 1.8 pt on the kernel's own
  architecture, and every size control removes most of that advantage (34.5 → 32.5 to 33.1, against 32.7 for 2 nets).
  The large labels are what this student gains from.
- Mean capping and row clipping give the same result within 0.2 pt in every cell.

![size control](fig1_size_control.png)

## Diagnostics

| Dataset | Arm | KRR val. acc. | mean label row norm |
|---|---|---|---|
| CIFAR-10 | 2 nets | 0.446 | 0.74 |
| CIFAR-10 | 8 nets | 0.445 | 0.90 |
| CIFAR-10 | 8 nets, rescaled after | 0.444 | 0.74 |
| CIFAR-10 | 8 nets, mean capped | 0.445 | 0.74 |
| CIFAR-10 | 8 nets, rows clipped | 0.440 | 0.67 |
| CIFAR-100 | 2 nets | 0.329 | 3.05 |
| CIFAR-100 | 8 nets | 0.295 | 4.60 |
| CIFAR-100 | 8 nets, rescaled after | 0.298 | 3.05 |
| CIFAR-100 | 8 nets, mean capped | 0.312 | 3.05 |
| CIFAR-100 | 8 nets, rows clipped | 0.308 | 3.05 |

- The size targets were met in every controlled arm.
- On CIFAR-100 the plain 8-net arm has a less accurate KRR predictor than the 2-net arm (0.295 against 0.329). Size
  control during learning closes about half of that (0.312), and the student gains follow the same proportion. So on
  this dataset part of the 8-net loss sits in the label learning itself, which a size cap only partly repairs.

## Reading

- Label size is a real but partial mediator. Where the gap is small (CIFAR-10, 1 to 2 pt), keeping the 8-net labels
  at the 2-net size returns more than half of it. Where the gap is large (CIFAR-100, 3 to 5 pt), it returns a
  quarter to a third.
- The size has to be held during learning. A rescale afterwards does nothing useful, so the students' own choice of
  loss temperature was not the limiting factor.
- The same large labels that hurt the ViT and the MLP help the ConvNet-128 student on CIFAR-100. This agrees with
  D1c: a cleaner kernel trades fit to the kernel's own architecture against transfer, and label size carries part
  of that trade in both directions.
- Across D1b to D1d: redraw the kernel at every step; use 1 or 2 nets per step unless the student shares the
  kernel's architecture; neither a ridge nor a size cap replaces the noise of a few-net kernel.

## Caveats

- IPC 10, one kernel family (ConvNet-128), 1500 label-learning steps for every arm. On CIFAR-100 the 8-net arm may
  simply be under-optimised at 1500 steps; a longer schedule was not run.
- The size target is a single number (the mean row norm of the 2-net labels). Other notions of size, such as the
  norm in the kernel's own geometry, were not tested.
- The ViT gap on CIFAR-10 is at the 0.5 pt threshold, so that cell carries little information.
- All arms stay below the tuned early-stopped-teacher baseline of D1 on CNN students. This is about the mechanism
  of label learning, not a new best method.

## Reproduce

`D1_DATASETS=cifar10 experiments/d1d_krr_size/run.sh` (and `cifar100`; one 11 GB GPU each, 3 to 9 h). Figure:
`python make_figures.py <summary.json> <summary.json>`.
