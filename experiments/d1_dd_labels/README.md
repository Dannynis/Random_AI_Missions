# D1. Learned KRR labels vs early-stopped-teacher soft labels on random real CIFAR images

**Origin.** Random-Ideas dataset-distillation line: PR #38 (`dataset_distillation`), PR #50 (`dd_teacher_labels`) and
PR #66 (`2026-12-01-dd-krr-logits`). On MNIST with 10 random real images per class, labels learned by kernel ridge
regression (KRR) over random ConvNet features beat knowledge distillation (KD) from a full-data ConvNet teacher on an
unseen MLP student by +1.65 pt (IPC 10) and +8.4 pt (IPC 1). PR #66 ruled out the loss and most of the teacher
architecture as the cause. A ½ KRR + ½ teacher logit mix was the best ConvNet label set. All of that is MNIST, 3 image
sets, and a fully trained teacher.

**Question.** Does the KRR-label advantage survive on CIFAR-10/100, with students that are far from the KRR kernel
(ResNet-18, a small ViT, an MLP)? And does it survive against the strongest known label baseline for random real
images: soft labels from an *early-stopped* expert, chosen on validation (Qin, Deng & Alvarez-Melis, "A Label is Worth
a Thousand Images in Dataset Distillation", NeurIPS 2024, arXiv 2406.10485)?

## Protocol (`d1_bench.py`, `run.sh`)

- **Data.** CIFAR-10 and CIFAR-100. A fixed 5k slice of the training set is the validation split. Teachers, KRR targets
  and image sets come only from the other 45k. Test numbers use the full 10k test set.
- **Image sets.** IPC ∈ {10, 50} random real images per class. Seed 100 is used only for selection. Seeds 0-4 are
  used for final scores, each with 2 student inits, so there are 10 paired runs per cell.
- **Label arms** (all on the same images):
  - `hard`: one-hot labels with cross-entropy.
  - `tconvnet` / `tresnet18`: KD from a ConvNet-128 or ResNet-18 teacher trained on the 45k (40 epochs, one-cycle).
    The teacher checkpoint is chosen from epochs {2, 5, 15, 40} and T from {2, 4, 8}. This is the early-stopped expert
    baseline. `tbest` is whichever of the two teacher families scores higher on validation.
  - `krr`: labels-only KRR distillation (PR #38 recipe). Two random ConvNet-128 feature nets per step, linear-kernel
    KRR on normalised features, CE on 10 × the KRR prediction, Adam 0.01, 1500 steps. It is scored either with MSE or
    as logits under KD with T ∈ {2, 4, 8}.
  - `mix`: ½ (10 × KRR) + ½ ConvNet-teacher logits, scale-matched. Teacher epoch ∈ {5, 15}, T ∈ {2, 4, 8}.
- **Selection.** For every (dataset, IPC, student) and family, the config with the best validation accuracy on the
  selection set (seed 100) is fixed, then scored on test with seeds 0-4. Every family gets the same budget of
  validation choices: 12 for the teacher families, 4 for KRR, 6 for mix.
- **Students.** ConvNet-128 (instance norm, the KRR kernel's family), CIFAR ResNet-18 (BN), ViT (patch 4, dim 192,
  depth 6) and MLP (2×1024). Training: 1000 steps (IPC 10) or 2000 (IPC 50), batch ≤ 256, random crop and flip,
  cosine schedule. SGD 0.01 for the CNNs and the MLP, AdamW 5e-4 for the ViT. Labels are stored per image, not
  recomputed under augmentation.
- **Statistics.** Paired differences over the 10 (set, init) runs, with bootstrap 95 % CIs and win counts.

## Pre-stated criteria

- **D1 (transfer):** at IPC 10, `krr` beats `tbest` by ≥ 1 pt with ≥ 8/10 paired wins on at least 2 of the 3
  non-ConvNet students (ResNet-18, ViT, MLP). This must hold on both CIFAR-10 and CIFAR-100. If it fails, the MNIST
  result does not carry to natural images against a tuned early-stopped expert.
- **D2 (mix):** at IPC 10 on the ConvNet student, `mix` beats `tbest` by ≥ 0.5 pt with ≥ 8/10 wins, on each dataset.
- **D3 (IPC scaling, descriptive):** report the `krr` − `tbest` gap at IPC 50. Qin et al. predict that the value of
  label structure shrinks as IPC grows.
- Report every cell, including those where hard labels win.

## Prior work

- Qin et al. 2024 (arXiv 2406.10485): random real images with early-stopped expert soft labels match the best
  distillation methods. This is the main baseline here.
- Label-only distillation: Bohdal et al. 2020 (arXiv 2006.08572). KIP / Label Solve with KRR: Nguyen et al. 2021
  (arXiv 2011.00050, 2107.13034). TESLA's soft-label assignment (arXiv 2211.10586).
- None of these runs the head-to-head between KRR-learned labels and a validation-tuned early-stopped expert on
  random real images across student architectures. That comparison is what this experiment adds.

## Compute

One 48 GB GPU per dataset, with 3 workers sharing it. The selection grid has 35 arms × 4 students × 2 IPCs, and the
final stage has 5 families × 10 runs per cell. Teachers train in about 10-20 minutes, and KRR labels take minutes per
image set.
