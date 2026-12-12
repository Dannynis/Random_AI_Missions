# E6: LayerNorm-only and BitFit keep AST's weak-label T-F locality but barely help; LoRA and LP-FT break it

**2026-12-12** · experiment `experiments/e6_tfsed_peft` · follows `reports/2026-12-11-e5-tfsed-sublayer` · E7 points
(`experiments/e7_tfsed_peft_dose`) are included where finished

## Question

E3 and E5: fine-tuning AST on clip tags, whether all of it, the top blocks, only attention or only the MLPs, drops
the weak head's T-F IoU from about 0.234 to about 0.17, below a class-blind energy mask. Is there a small adaptation
that keeps the frozen backbone's locality (safe) and still helps when strong T-F labels are available (useful)?
Four modes, each 15 epochs on the E3 bench, 5 seeds, arms `gwrp995_gate` (weak, clip tags) and `strong`:
- `ln`: LayerNorm weights and biases only, lr 1e-3.
- `bias`: BitFit, bias terms only, lr 1e-3.
- `lora`: rank-8 LoRA on query and value in all 12 blocks, lr 5e-4.
- `lpft`: LP-FT, 15 epochs with the backbone frozen, then 15 epochs of full fine-tuning.

Each mode ran on the E2 scenes (offset 0) and E3's fresh set (offset 100); `ln`, `bias` and `lpft` also ran
descriptively on the second fresh set (offset 200). Compute: two 48 GB GPUs (7.5 to 10.6 h) and two 11 GB GPUs.

## Pre-stated criteria (paired by seed)

- **S1 safe:** frozen − mode ≤ 0.02 weak-head IoU on average and on ≥ 4/5 seeds, on both scene sets.
- **S2 useful:** strong-label IoU − frozen ≥ +0.02 (run means, E2 scenes).
- Headline: a mode that meets S1 and S2 is a safe adaptation.

## Verdict: no mode is both safe and useful

| Mode | frozen − mode, E2 scenes | frozen − mode, fresh set | S1 | strong gain | S2 |
|---|---|---|---|---|---|
| `ln` | −0.002 (5/5 ≤ 0.02) | +0.002 (5/5) | PASS | +0.013 | FAIL |
| `bias` | −0.001 (5/5) | +0.005 (5/5) | PASS | +0.015 | FAIL |
| `lora` | +0.051 (0/5) | +0.056 (0/5) | FAIL | +0.024 | PASS |
| `lpft` | +0.057 (0/5) | +0.062 (0/5) | FAIL | +0.047 | PASS |

On the second fresh set (descriptive), `ln` and `bias` are slightly *above* frozen (0.244 / 0.244 vs 0.240) and
`lpft` loses 0.058.

![E6 modes](fig1_peft.png)

*Left: weak-head IoU per mode and scene set (dots are seeds). Right: weak-head loss against strong-label gain, both
relative to frozen, on the E2 scenes. The squares are finished E7 learning-rate doses.*

## All configurations (`gwrp995_gate` unless noted, means over 5 seeds)

| Config | Weak head IoU | Energy | Strong labels | Mass in GT | Clip mAP |
|---|---|---|---|---|---|
| frozen, E2 scenes | 0.234 | 0.195 | 0.354 | 0.73 | 0.76 |
| ln, E2 scenes | 0.236 | 0.195 | 0.366 | 0.67 | 0.77 |
| bias, E2 scenes | 0.235 | 0.195 | 0.368 | 0.66 | 0.77 |
| lora, E2 scenes | 0.183 | 0.190 | 0.378 | 0.37 | 0.70 |
| lpft, E2 scenes | 0.177 | 0.194 | 0.401 | 0.35 | 0.74 |
| ft, E2 scenes | 0.170 | 0.185 | 0.399 | 0.35 | 0.71 |
| frozen, fresh set 1 | 0.239 | 0.192 | 0.358 | 0.74 | 0.76 |
| ln / bias / lora / lpft, fresh set 1 | 0.236 / 0.233 / 0.183 / 0.177 | | 0.371 / 0.371 / 0.379 / 0.401 | | |
| frozen, fresh set 2 | 0.240 | 0.198 | 0.365 | 0.74 | 0.77 |
| ln / bias / lpft, fresh set 2 | 0.244 / 0.244 / 0.182 | | 0.381 / 0.382 / 0.405 | | |

## What this says

- **Few trainable weights do not make an adaptation safe.** LoRA trains about 3× more weights than BitFit and
  damages locality almost as much as full fine-tuning. LP-FT, the standard remedy for feature distortion, does
  not help: after its probe phase it ends where full fine-tuning ends (lpft − ft = +0.007 weak IoU).
- **The safe modes are safe because they move little.** E7 (partly finished) runs the same LoRA at lr 5e-5 and it
  becomes safe (frozen − lora5e5 = −0.002, 4/5 seeds at or below 0). BitFit at 3e-3 stays safe (+0.005 / +0.013).
  The damage tracks how far the backbone moves, not which weights move.
- **But nothing that moves little helps much.** Every safe point gains 0.012 to 0.016 strong-label IoU, under the
  pre-stated +0.02. The mask mass inside the ground truth already starts to drop in the safe modes (0.73 → 0.66).
- **Recommendation stands:** for weak-label T-F masks from a pretrained tagger, freeze the backbone. If strong labels
  exist, full fine-tuning still gives the largest gain (+0.045).

## Follow-up

E8 (`experiments/e8_tfsed_anchor`) asks whether anchoring the movement explicitly (L2-SP towards the pretrained weights,
or distillation to the frozen token features) while all weights train reaches the safe-and-useful corner that no E6/E7
mode reached. E7's last config (BitFit at lr 1e-2 on the E2 scenes) is being re-run after an out-of-memory failure.

## Caveats

- One backbone (AST) and synthetic ESC-50 scene mixtures; T-F ground truth comes from the mixing.
- One learning rate per E6 mode. E7 covers part of the dose question.
- The S2 bar (+0.02) is a pre-stated convention; BitFit at +0.015 is close, and with more seeds it would not change
  the reading that the safe gains are about a third of full fine-tuning's.
