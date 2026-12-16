# E11: does the mild L2-SP anchor improve weak-label event localisation on real recordings?

Status: **built and smoke-tested (2026-12-16), not launched.** It follows E9 (`reports/2026-12-14-e9-tfsed-mild-anchor`)
and E10. `e11_bench.py` and `run.sh` ran end to end at tiny scale on a synthetic stand-in with the DESED layout
(`make_fake_desed.py`, a 2-layer random AST, CPU). The PSDS1 and event-F1 code returns 1.0 on ground-truth scores.
Still to do before launch: the DESED audio on disk, a tiny run on a real GPU with the full AST (memory at batch 16
with 10 s inputs), and the weak-only CRNN baseline.

## Why

E3 to E10 all score localisation on scenes mixed from ESC-50 clips, where the exact T-F ground truth is known. The open
gap for the TF-SED short paper is a set of real recordings with human event annotations. Those exist only as time
stamps (onset, offset, class), so E11 scores the time axis only. The weak head's T-F mask is summed over frequency to
give per-class frame activity.

## Hypotheses

- **T0 (premise on real data):** unanchored fine-tuning on clip tags damages event localisation relative to the frozen
  backbone.
- **T1 (the E9 result on real data):** L2-SP α = 0.1 beats the frozen backbone on event localisation.
- **T2 (descriptive):** the dose α ∈ {1, 0.3, 0.1, 0.03, 0.01}, and whether the cliff sits at the same relative
  movement (2 to 3e-3) as on the mixed scenes.

## Data

- **Train (clip tags only):** the DESED weak set. These are 1,578 real 10 s domestic recordings with clip tags for 10
  classes. The unlabelled in-domain set is not used.
- **Test (time stamps):** the DESED real validation set (1,168 clips, strong labels).
- Source: the DESED annotations (Zenodo record 3565749) and the `desed` package's `download_real`, which fetches the
  audio from its original web source. Some files will be missing. Report the number of usable clips and use the
  same clips for every arm.
- Download on the workstation and copy to the compute side, as for earlier data.
- 10 s clips at 16 kHz with a 128-bin filterbank, as for AST. AST takes 10.24 s inputs, so the bench's 4 s scene length
  becomes a parameter.

## Protocol

- Backbone: AST 10-10 (the E9 W1 checkpoint), plus AudioMAE if E10 replicates.
- The E2–E10 weak head `gwrp995_gate` with the same training recipe (lr 5e-5, 15 epochs; L2-SP α/2 · Σ (w − w0)²).
- Arms: `frozen`, `ft`, `sp1` (α 0.1), `sp3e1`, `sp0`, `sp3e2`, `sp2`. 5 seeds.
- Frame score (fixed before any result): the gated class mask's **maximum over frequency bins**, median-filtered over
  27 frames (0.43 s at the 16 ms hop). Secondary score: the mean over frequency bins (`psds1_mean`). Detections at a
  threshold are runs of frames above it.
- Metrics:
  - PSDS scenario 1 (`psds_eval`: dtc = gtc = 0.7, α_ct = 0, α_st = 1, max eFPR 100/h, 50 thresholds 0.01 to 0.99).
  - Collar-based event F1, macro over classes (onset collar 200 ms, offset collar max(200 ms, 20 % of the event)).
    Per-class thresholds use clip tags only: the frame-score threshold whose clip decision (any frame above it) has
    the best clip F1 on a fixed 20 % split of the weak set. Event F1 at a fixed 0.5 is also reported.
  - Clip mAP and clip macro F1 at 0.5.
- Inputs: 10 s at 16 kHz. The head's log-mel grid is 625 × 64 (E1 front end, 16 ms hop). The backbone filterbank has
  998 frames: 12 × 99 AST patches, or 8 × 63 AudioMAE patches. Batch 16 (32 in E2 to E10); lr and epochs unchanged.
- Baselines:
  - The frozen backbone, which is the reference for every criterion.
  - A CRNN trained on the same weak set (weak-only DCASE-style baseline, equal labels).
  - Published DESED validation numbers for systems trained with strong or synthetic labels, as a ceiling reference
    only.

## Pre-stated criteria (to be fixed before any E11 result)

Paired by seed, on the DESED validation set:
- **T0 PASS** if frozen − ft ≥ +0.03 PSDS1.
- **T1 PASS** if sp1 − frozen ≥ +0.02 PSDS1 on average and > 0 on ≥ 4/5 seeds, and event F1 does not drop.
- If T1 passes, the anchored-fine-tuning result holds on real recordings with human labels, and the TF-SED paper has
  a real-data result. If it fails, report the result as specific to the mixed scenes.

## Prior work (search 2026-12-15)

- DESED systems that use pretrained transformers (ATST-Frame, arXiv 2309.08153; PaSST with adapters, DCASE 2023
  Li et al.) fine-tune with strong and synthetic labels plus mean-teacher training on unlabelled data. They fight
  overfitting with staged training or adapters, not with a weight anchor.
- A weak-to-strong pseudo-label study (arXiv 2501.03740) is frame-level only.
- We found nothing that applies L2-SP to weak-label SED.

## Cost

Training on 1,578 clips × 15 epochs is small. Seven arms × 5 seeds fit on one 48 GB GPU in about 10 h, with a second
backbone on the other.
