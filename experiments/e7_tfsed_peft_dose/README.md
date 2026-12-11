# E7. Learning-rate dose of BitFit and LoRA on the weak-label T-F bench

Follow-up to E6 (`experiments/e6_tfsed_peft`). Interim E6 results on 2026-12-11 (5 seeds, offset 0 unless stated):

- BitFit (`bias`, lr 1e-3) keeps frozen AST's weak-label locality: frozen − bias = −0.001 (offset 0) and +0.005
  (offset 100), every seed within 0.007. But its strong-label gain is +0.015, under E6's +0.02 "useful" bar.
- LoRA (rank 8 on q/v, lr 5e-4, about 0.3 M trainable weights) breaks it as badly as full fine-tuning: frozen − lora =
  +0.051, mask mass in ground truth 0.73 → 0.37.
- LP-FT breaks it too (+0.057 / +0.062).

So "few trainable weights" is not what keeps locality. Two questions follow.

## Hypotheses

- **D1 (BitFit dose):** BitFit at a higher learning rate moves enough to be useful (strong-label head ≥ +0.02 over
  frozen) and stays safe for the weak-label head.
- **D2 (LoRA mechanism):** is LoRA's damage due to how far it moves (lr 5e-4 is 10x the full fine-tuning lr), or to
  *what* it changes (the query/value projections, that is, the attention patterns)? Run the same LoRA at 5e-5.

## Prior work

A search on 2026-12-11 found no comparison of BitFit and LoRA learning-rate sensitivity for feature distortion
or localisation. Related: a CLIP study finds BitFit prone to forgetting and LoRA less so (arXiv 2402.09613), the opposite
of what E6 shows for T-F locality. Tuned PEFT methods reach similar VTAB accuracy (arXiv 2409.16434). The "LoRA
learns less and forgets less" results (arXiv 2405.09673) concern LLMs and accuracy, not spatial structure.

## Protocol

The E2/E3/E6 bench on AST, unchanged except for the backbone learning rate:
- `bias3e3`, `bias1e2`: BitFit (encoder + final-norm bias terms) at lr 3e-3 / 1e-2.
- `lora5e5`: E6's LoRA (rank 8, alpha 16, q and v in all 12 blocks) at lr 5e-5.
Arms `gwrp995_gate` and `strong`, 5 seeds. Configs: `bias3e3@0 bias1e2@0 lora5e5@0 bias3e3@100 bias1e2@100`, in one
job on a small GPU (about 4.5 h per config). Anchors: `frozen` from E2 (offset 0) and E3 (offset 100), plus E6's `bias` and
`lora`.

## Pre-stated criteria (written before any E7 result)

- **D1 PASS** if `bias3e3` or `bias1e2` meets E6's S1 (frozen − mode ≤ 0.02 on average and on ≥ 4/5 seeds, at both
  offsets) and S2 (strong-label IoU − frozen ≥ +0.02, offset 0).
- **D2:** frozen − `lora5e5` ≤ 0.02 (mean and ≥ 4/5 seeds) → the damage tracks movement. ≥ 0.04 (mean and ≥ 4/5
  seeds) → LoRA on q/v damages locality even at a small lr: the attention projections, not the step size, are the
  cause. In between → inconclusive.
- Descriptive: mask mass in ground truth, clip mAP, and the full dose curve together with E6's `bias` at 1e-3.

## Running

`E7_CONFIGS="bias3e3@0" run.sh` (or `run.sh tiny`). Score with
`python e7_report.py <dir> frozen0=<E2 frozen summary> frozen100=<E3 frozen@100> ft0=<E2 ft summary>`.
