# E1. Weak-label time-frequency sound-event segmentation on real recordings

Source: the TF-SED daily-run thread (Random-Ideas PRs #18, #31, #47). That thread trained a U-Net with only
clip-level tags and pooled per-class T-F masks into clip probabilities. It scored the masks against exact T-F
ground truth on *synthetic* scenes: tones, chirps and sirens over pink noise. Three findings came out of it:

1. An absolute-dB energy gate on the masks carries almost all the localisation quality. On GWRP(0.99), IoU went
   from 0.257 to 0.517 (CI [+0.255, +0.267]). The ungated head was no better than a class-blind "where it is
   loud" control (0.236).
2. GWRP decay 0.99 is optimal. Sharper pooling (0.9, as in TF_SED_v2) silently collapses wideband classes.
3. A large gap to strong labels remains (IoU 0.643), driven by under-coverage. Neither competitive masks (PR #31)
   nor self-training (PR #47) closes it.

None of this has been checked on real sounds, where events are wideband, textured and recorded with their own noise
floor.

## Hypothesis

The gate finding is a property of weak T-F supervision, not of the toy signals. On scenes built from real recordings,
gating GWRP masks by absolute level raises T-F IoU by a large margin, and the gated head beats the class-blind
energy control.

## Prior work

- Kong et al., "Sound event detection and time-frequency segmentation from weakly labelled data", IEEE/ACM TASLP
  2019 (arXiv 1804.04715). This paper introduced GWRP for this task. It evaluated on DCASE 2018 Task 2 events
  remixed into Task 1 scenes and reported T-F segmentation F1 0.218 on average. It had no energy gate and no
  class-blind control.
- Pishdadian, Wichern and Le Roux, "Finding strength in weakness: learning to separate sounds with weak
  supervision" (arXiv 1911.02182). This work covers weakly-labelled *separation* on UrbanSound8K mixtures. Its
  objective differs: it learns separation, not a segmentation head.
- A 2025 pseudo-strong-label SED paper (arXiv 2501.03740) is frame-level only.
- We found no study that tests a level gate or a class-blind energy control for weak T-F segmentation on
  real-event mixtures.

## Protocol

- **Data (`e1_scenes.py`).** ESC-50 at 16 kHz, 4 s scenes, 64-bin log-mel (250 frames).
  - Labelled: 20 foreground classes (dog, rooster, …, glass_breaking, chainsaw), 1-3 events per scene, trimmed
    at 30 dB and cropped to at most 3 s.
  - Background: one of 8 ambient classes (rain, sea waves, fire, crickets, wind, insects, airplane, engine), plus
    pink noise 20 dB lower.
  - Distractors: 0-2 events from any other ESC-50 class, unlabelled.
  - Event SNR is drawn from U(0, 20) dB.
  - Ground truth: pixels where one source's mel power exceeds the sum of all others, as in the synthetic benchmark.
  - Folds 1-3 train (10 000 scenes), fold 4 validation (1 000), fold 5 test (2 000). Train and test recordings are
    disjoint.
  - `test_gain` re-renders the test scenes with a random global gain of ±12 dB. It is an eval-only probe of how much
    an *absolute* gate depends on calibrated level.
- **Model.** The lineage's U-Net at width 32 (4× the daily-run width), AdamW 2e-3, one-cycle, 30 epochs, batch 32.
  Heads and losses are imported unchanged (`legacy/tfsed_pooling.py`). The one edit there makes a per-class AUC NaN
  (skipped in the mean) when a split has no positives for that class; it only matters at tiny scale.
- **Arms (5 seeds each):**
  - `gwrp99`, `gwrp99_gate`
  - `gwrp995`, `gwrp995_gate`: the decay rescaled for the longer grid
  - `gwrp90`, `v2` (GWRP 0.9 + gate + L1/TV + negative-frame loss), `gmp`, `lsp` (linear softmax)
  - `strong`: pixel BCE on the true masks, the upper bound
  - `energy`: class-blind control, the `gwrp99_gate` clip probabilities × min-max level².
- **Metrics.** Mean IoU over (clip, present class) pairs at a threshold chosen on validation; discriminative T-F AUC;
  clip mAP; frame AUC; mask mass inside GT; per-class IoU.

## Pre-stated criteria (paired by seed, 5 seeds)

- **R1, the gate transfers.** `gwrp99_gate` − `gwrp99` test IoU ≥ +0.05 on average and on ≥ 4/5 seeds, with
  discriminative AUC not worse by more than 0.01.
- **R2, better than "where it is loud".** `gwrp99_gate` − `energy` IoU ≥ +0.03 on average and on ≥ 4/5 seeds.
- **R3, the decay regression.** `gwrp99` − `gwrp90` IoU ≥ +0.05 on average and on ≥ 4/5 seeds.
- **Descriptive:**
  - the strong-label gap
  - `gwrp995_gate` vs `gwrp99_gate`
  - the IoU drop of every arm under the ±12 dB gain shift (the gate's weak point)
  - per-class IoU, wideband vs tonal classes.
- **Capacity check (added 2026-12-04, before any full result).** The same 9 arms × 5 seeds are run at U-Net width 64
  (`E1_WIDTH=64`, 8× the daily-run width), with everything else unchanged. R1-R3 are scored at each width
  separately. A finding is stated as robust only if it holds at both widths. If R1/R2 pass at 32 and fail at 64,
  the gate's value is reported as a capacity effect.

## Running

`run.sh tiny` is the smoke test (64 train scenes, 2 epochs). `run.sh` is the full run: 45 trainings on one GPU,
2 processes. It resumes from `$RUN_DIR/ckpt` at every stage. `make_fake_esc50.py <dir>` writes a synthetic tree in
the ESC-50 layout for offline tests (`E1_ESC50_DIR=<dir>/ESC-50-master`). Output: `$RUN_DIR/out/summary.json`.

ESC-50 (Piczak 2015, CC BY-NC 3.0) is read from its Hugging Face parquet mirror (`ashraq/esc50`) at run time and never committed.

**Status (2026-12-03):** validated end to end on the offline fake tree only. The Hugging Face mirror loader and the real-data tiny run are still pending.
