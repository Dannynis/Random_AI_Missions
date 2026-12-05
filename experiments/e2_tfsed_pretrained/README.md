# E2. Weak-label T-F segmentation on a pretrained audio transformer

Follow-up to E1 (`experiments/e1_tfsed_real`, report `reports/2026-12-05-e1-tfsed-real`).

E1 took the TF-SED lineage's weak-label heads to scenes built from real ESC-50 recordings. Every weak head lost to a
class-blind "where it is loud" mask (0.118 vs 0.157 IoU), and the level gate gained only +0.025. But the U-Net
trained from scratch on 24 source recordings per class barely learned the classes at all: clip mAP 0.52-0.59,
discriminative T-F AUC near chance. So E1 could not tell two explanations apart:

1. Weak T-F supervision does not localise real events. Pooling a mask into a clip tag never rewards a
   class-specific mask more than a loud one.
2. The tagger was simply too weak, and a model that knows the classes would localise them.

## Hypothesis

Explanation 2. With an audio transformer pretrained on a large tagging corpus, the same heads on the same scenes
produce class-specific masks: the best weak head beats the class-blind energy control, and the gap to strong labels
shrinks.

## Prior work

- Kong et al., TASLP 2019 (arXiv 1804.04715): GWRP T-F segmentation from weak labels with a CNN trained from
  scratch. No pretrained backbone, no class-blind control.
- Weakly-labelled separation: arXiv 1911.02182 and arXiv 2002.02065 (AudioSet-scale, anchor segments from a
  pretrained tagger). The objective is separation quality, not mask localisation against exact ground truth.
- Pretrained audio transformers for sound event detection (e.g. arXiv 2409.09546) are scored on frame-level
  detection with strong labels. Zero-shot separation work (arXiv 2112.07891) notes that a class-token transformer
  does not localise by itself.
- Search on 2026-12-05 found no study that scores weak-label T-F masks from a pretrained audio transformer against
  exact T-F ground truth, or against a class-blind energy mask.

## Protocol

- **Data.** The E1 scenes, unchanged: same generator, seeds, splits (10 000 / 1 000 / 2 000, fold-disjoint), ground
  truth and ±12 dB `test_gain` probe. The builder also keeps each mixture waveform to compute the backbone's own
  128-bin filterbank (10 ms hop), shifted by one fixed gain so that its training-set mean is zero.
- **Model (`e2_bench.py`, `ASTSeg`).** AST base (87 M parameters, AudioSet checkpoint). Position embeddings are
  cropped to the 4 s input. The 12 × 39 patch-token grid is projected to 128 channels, upsampled to the 250 × 64
  mask grid, concatenated with a 32-channel conv stem of the scene log-mel, and decoded by two 3 × 3 conv layers.
  Gate, pooling, losses and all metrics are imported from E1.
- **Backbone modes (one run each):**
  - `ft`: pretrained, fine-tuned (backbone lr 5e-5, decoder 1e-3, 15 epochs).
  - `frozen`: pretrained, backbone fixed (15 epochs).
  - `scratch`: the same architecture from random init (lr 3e-4, 30 epochs). This control separates pretraining
    from architecture. It is untuned.
- **Arms (5 seeds each):** `gwrp995_gate`, `gwrp995`, `gwrp99_gate`, `gwrp99`, `strong`, plus the class-blind energy
  control of each gated arm (that arm's clip probabilities × min-max level²). AdamW, one-cycle, batch 32, mixed
  precision in the backbone.
- **Reference numbers from E1 (width 64):** `gwrp995_gate` 0.118, energy 0.157, `strong` 0.328, clip mAP 0.56.

## Pre-stated criteria (paired by seed, 5 seeds, mode `ft`)

`gwrp995_gate` was the best weak arm in E1 and is fixed here as the weak arm under test.

- **Q1, class-specific masks.** `gwrp995_gate` − its own energy control: test IoU ≥ +0.03 on average and on ≥ 4/5
  seeds.
- **Q2, the gap shrinks.** `strong` − `gwrp995_gate` IoU ≤ 0.105, half of the E1 gap (0.210).
- **Q3, it is the pretraining.** `gwrp995_gate` IoU at `ft` − at `scratch` ≥ +0.03 on average and on ≥ 4/5 seeds.
- **Reading.** Q1 and Q3 pass: E1's failure was the tagger, and weak T-F supervision works once the classes are
  known. Q3 passes (clip mAP rises) but Q1 fails: the failure belongs to weak T-F supervision itself, which is the
  stronger negative.
- **Descriptive:** clip mAP per mode; `frozen` vs `ft`; the gate gain (`gwrp995_gate` − `gwrp995`) and its
  discriminative-AUC cost; the gain-shift drop; per-class IoU.

## Running

`run.sh tiny` is the smoke test (64 scenes, 2 epochs). `E2_MODE=ft|frozen|scratch run.sh` is one full run on one
GPU (2 processes). It resumes from `$RUN_DIR/ckpt` at every stage. Output: `$RUN_DIR/out/summary.json`.

The backbone checkpoint (`MIT/ast-finetuned-audioset-10-10-0.4593`) is read from the Hugging Face cache. ESC-50
(Piczak 2015, CC BY-NC 3.0) is read at run time and never committed.
