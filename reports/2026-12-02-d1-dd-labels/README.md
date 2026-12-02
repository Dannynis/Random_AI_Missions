# D1: KRR-learned labels do not beat a tuned early-stopped teacher on CIFAR

**2026-12-02** · experiment `experiments/d1_dd_labels` · origin: Random-Ideas PRs #38, #50, #66
(`2026-12-01-dd-krr-logits`)

## Question

On MNIST with 10 random real images per class, labels learned by kernel ridge regression (KRR) over random ConvNet
features beat knowledge distillation from a fully trained teacher on an unseen MLP student. Does that hold on
CIFAR-10/100, on students far from the KRR kernel (ResNet-18, a small ViT, an MLP), against the strongest known label
baseline for random real images: soft labels from an early-stopped expert whose epoch and temperature are chosen on
validation (Qin et al., NeurIPS 2024)?

Protocol in `experiments/d1_dd_labels/README.md`. Every label family got its configuration picked on a held-out
validation split using a separate image set (seed 100). It was then scored on the test set with 5 image sets × 2
student inits = 10 paired runs per cell. `tbest` is the better of the ConvNet and ResNet-18 teacher families on
validation. Each run used one 48 GB GPU per dataset (CIFAR-10: about 2 h, CIFAR-100: about 3 h).

## Pre-stated criteria

- **D1 (transfer):** at IPC 10, KRR beats `tbest` by ≥ 1 pt with ≥ 8/10 paired wins on at least 2 of the 3
  non-ConvNet students, on **both** datasets.
- **D2 (mix):** at IPC 10 on the ConvNet student, ½ KRR + ½ teacher beats `tbest` by ≥ 0.5 pt with ≥ 8/10 wins, on each dataset.
- **D3 (descriptive):** the KRR − `tbest` gap at IPC 50.

## Verdict: D1 FAIL, D2 FAIL (passes on CIFAR-10 only), D3: the gap turns sharply negative at IPC 50

**D1: FAIL.** On CIFAR-10 KRR labels pass on 0 of 3 non-ConvNet students. They tie or trail the tuned teacher:
ResNet-18 −0.7 pt, ViT −0.9 pt, MLP +0.6 pt (5/10 wins). On CIFAR-100 they pass on 2 of 3: ViT +1.5 pt and MLP
+4.6 pt, both 10/10 wins. ResNet-18 trails by 3.4 pt. The criterion needs both datasets, so the MNIST result does not
carry to natural images against this baseline.

**D2: FAIL.** The mix beats the teacher on the ConvNet by +2.4 pt on CIFAR-10 (9/10 wins) but trails it by 0.5 pt on
CIFAR-100 (1/10 wins).

**D3.** At IPC 50 the KRR labels fall well behind on CIFAR-100: −15.4 pt on ConvNet, −15.7 pt on ResNet-18 and −7.4
pt on ViT. On the ConvNet and ResNet-18 they score below plain hard labels (31.5 vs 35.7 and 28.6 vs 29.1). Only the
MLP keeps a gain (+1.0 pt, 10/10). On CIFAR-10 at IPC 50 the gap is −2.4 / −4.0 / −0.1 / +1.2 pt. The labels-only KRR
recipe was built for 10-100 images. With 5000 images and 100 classes it breaks down, which fits Qin et al.'s
prediction that label structure matters less as IPC grows. It is also a recipe limit we did not tune.

### Test accuracy (%), mean of 10 paired runs

| Cell | hard | ConvNet teacher | ResNet-18 teacher | KRR | mix | KRR − tbest (wins) | mix − tbest (wins) |
|---|---|---|---|---|---|---|---|
| C10 IPC10 ConvNet | 31.7 | 43.1 | 33.2 | 43.2 | **45.4** | +0.2 (4) | +2.4 (9) |
| C10 IPC10 ResNet-18 | 27.1 | 31.9 | 32.9 | 31.1 | **33.7** | −0.7 (4) | +1.8 (10) |
| C10 IPC10 ViT | 23.5 | 25.1 | 24.8 | 23.9 | **25.7** | −0.9 (3) | +0.9 (8) |
| C10 IPC10 MLP | 25.0 | 32.0 | 27.6 | 32.6 | **32.9** | +0.6 (5) | +0.9 (7) |
| C10 IPC50 ConvNet | 49.2 | 60.7 | 51.9 | 58.3 | **61.9** | −2.4 (0) | +1.2 (10) |
| C10 IPC50 ResNet-18 | 41.5 | **51.4** | 51.0 | 47.4 | 50.0 | −4.0 (0) | −1.4 (0) |
| C10 IPC50 ViT | 33.1 | **36.5** | 34.9 | 36.4 | 36.4 | −0.1 (3) | −0.1 (5) |
| C10 IPC50 MLP | 35.3 | 42.3 | 37.7 | 43.5 | **43.9** | +1.2 (10) | +1.6 (10) |
| C100 IPC10 ConvNet | 18.4 | **34.1** | 23.9 | 32.7 | 33.6 | −1.4 (0) | −0.5 (1) |
| C100 IPC10 ResNet-18 | 12.6 | **25.7** | 20.6 | 22.3 | 23.9 | −3.4 (0) | −1.8 (0) |
| C100 IPC10 ViT | 10.0 | 18.6 | 14.3 | 20.0 | **20.5** | +1.5 (10) | +1.9 (10) |
| C100 IPC10 MLP | 10.7 | 15.1 | 12.7 | **19.7** | 16.2 | +4.6 (10) | +1.2 (10) |
| C100 IPC50 ConvNet | 35.7 | **46.9** | 41.7 | 31.5 | 35.6 | −15.4 (0) | −11.4 (0) |
| C100 IPC50 ResNet-18 | 29.1 | **44.3** | 43.5 | 28.6 | 31.0 | −15.7 (0) | −13.4 (0) |
| C100 IPC50 ViT | 21.9 | **37.6** | 28.1 | 30.3 | 36.1 | −7.4 (0) | −1.6 (0) |
| C100 IPC50 MLP | 18.9 | 22.4 | 21.1 | **23.5** | 19.5 | +1.0 (10) | −2.9 (0) |

## What the result does say

- **Where KRR labels win, the student has a weak image prior.** The MLP is the only student where KRR beats the teacher
  in most cells: 3 of 4 cells with 10/10 wins, and +4.6 pt on CIFAR-100 IPC 10. The ViT gains only on CIFAR-100 IPC 10.
  On the CNN students the teacher wins. This matches the MNIST finding, which also used an MLP student. In that
  setting the teacher was never tuned, so the earlier gain was mostly a weak baseline.
- **The mix is the strongest arm on CIFAR-10 at IPC 10**, on every student (+0.9 to +2.4 pt). It does not transfer to
  CIFAR-100. The mix is only one validation-tuned blend, so this is a narrow, modest gain.
- **Early stopping.** On CIFAR-10 validation picks early teacher checkpoints (epoch 2-5 out of 40) for most cells,
  as Qin et al. report. On CIFAR-100 it picks the last checkpoint (epoch 40) everywhere. Our grid stops at 40 epochs,
  so a longer-trained CIFAR-100 teacher could be stronger still. That would only widen the KRR deficit there.

## Caveats

- One KRR recipe (PR #38: linear kernel on random ConvNet-128 features, 1500 Adam steps). It was not re-tuned for
  CIFAR or for IPC 50. A kernel ablation (NTK / pretrained features) might change the IPC-50 picture. The pre-stated
  criterion did not allow that tuning.
- Short student training: 1000 / 2000 steps. Qin et al. train longer and reach higher absolute accuracy, so the
  absolute numbers here are below the published ones. The comparison is at equal student compute.
- Labels are fixed per image and not recomputed under augmentation. Recomputing teacher labels per augmented view
  would probably strengthen the teacher further.

## Decision

D1 is closed as a negative. KRR-learned labels are not a general replacement for a tuned early-stopped expert on
natural images. The one surviving effect, KRR labels helping an MLP or ViT student at very low IPC on CIFAR-100, is
small in scope. It would need a kernel or pretrained-feature study to grow into anything. That is not queued.

## Figures

### 1. Label arms against the best early-stopped teacher
Blue: KRR labels. Orange: the ½ KRR + ½ teacher mix. Error bars: 95 % bootstrap CI over 10 paired runs. Dotted:
the +1 pt bar of D1.

![vs teacher](fig1_vs_teacher.png)

### 2. Test accuracy of every arm

![all arms](fig2_all_arms.png)
