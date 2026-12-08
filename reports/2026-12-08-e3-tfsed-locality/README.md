# E3: fine-tuning a pretrained audio transformer on clip tags destroys its weak-label T-F localisation; freezing it is the rule

**2026-12-08** · experiment `experiments/e3_tfsed_locality` · follows `reports/2026-12-07-e2-tfsed-pretrained`

## Question

In E2 a weak-label T-F head on AST, fine-tuned on clip tags, lost to a class-blind energy mask. The same head on the
*frozen* backbone won. That contrast was descriptive, not pre-stated, and came from one scene set. E3 tests it with
criteria stated in advance. It replicates frozen against fine-tuned on a fresh scene set, and it varies how much of
the backbone moves: the last 2 or 4 of 12 blocks fine-tuned, or all blocks at a 10× lower learning rate.
Arms: `gwrp995_gate` (with its energy control) and `strong`, 5 seeds each. Three runs, one GPU each: 3.3 h and
1.4 h on a 48 GB GPU, 5.4 h on an 11 GB GPU.

## Pre-stated criteria (paired by seed)

- **P1:** on a fresh scene set, `frozen` − energy control ≥ +0.03 IoU on average and positive on ≥ 4/5 seeds.
- **P2:** on the fresh set, `frozen` − `ft` ≥ +0.03 on average and positive on ≥ 4/5 seeds.
- **P3:** mean IoU strictly decreasing over frozen > top2 > top4 > ft (E2 scenes).
- **P4:** `lr5e6` strictly between `ft` and `frozen` (E2 scenes).

## Verdict: P1 PASS, P2 PASS, P3 PASS, P4 PASS

| Criterion | Result | Verdict |
|---|---|---|
| P1 frozen − energy, fresh scenes | +0.047; per seed +0.043, +0.046, +0.048, +0.053, +0.045 (5/5) | PASS |
| P2 frozen − fine-tuned, fresh scenes | +0.071; per seed +0.062, +0.072, +0.073, +0.077, +0.070 (5/5) | PASS |
| P3 frozen > top2 > top4 > ft | 0.234 > 0.185 > 0.176 > 0.170 | PASS |
| P4 ft < lr/10 < frozen | 0.170 < 0.187 < 0.234 | PASS |

The E2 contrast is real. Both fresh scene sets reproduce the E2 numbers almost exactly (frozen 0.239 and 0.240
against 0.234; fine-tuned 0.168 against 0.170). The order with trainable depth holds as stated, but its shape is a
cliff, not a slope: training only the last 2 blocks already removes 0.049 of the 0.064 gap.

![depth, fresh scenes, tagging vs locality](fig1_depth.png)

*Left: weak head, energy control and strong labels against the number of fine-tuned blocks (diamonds: all blocks at
lr/10). Middle: the fresh scene set (same colours; dots are seeds). Right: clip mAP against the share of mask mass
inside the ground truth (mass is the run mean, so each mode's points sit on one line).*

## All configurations (`gwrp995_gate` unless noted, means over 5 seeds)

| Config | Weak head IoU | Energy | Strong labels | Mass in GT | Clip mAP |
|---|---|---|---|---|---|
| frozen, E2 scenes | 0.234 | 0.195 | 0.354 | 0.73 | 0.76 |
| frozen, fresh set 1 | 0.239 | 0.192 | 0.358 | 0.74 | 0.76 |
| frozen, fresh set 2 (descriptive) | 0.240 | 0.198 | 0.365 | 0.74 | 0.77 |
| top 2 blocks | 0.185 | 0.189 | 0.349 | 0.39 | 0.70 |
| top 4 blocks | 0.176 | 0.188 | 0.361 | 0.35 | 0.71 |
| all blocks, lr/10 | 0.187 | 0.195 | 0.388 | 0.38 | 0.74 |
| fine-tuned, E2 scenes | 0.170 | 0.185 | 0.399 | 0.35 | 0.71 |
| fine-tuned, fresh set 1 | 0.168 | 0.181 | 0.399 | 0.35 | 0.70 |

## What this says

- **For weak-label T-F masks from a pretrained tagger, freeze the backbone.** Frozen is the only configuration where
  the weak head beats "where it is loud", and it does so on three scene sets and on every seed. Any backbone
  movement, even 2 blocks or a 10× smaller learning rate, puts the weak head back below the energy mask.
- **Fine-tuning helps strong labels and hurts weak ones.** With T-F ground truth for training, full fine-tuning gains
  +0.045 over frozen. With clip tags only, it loses 0.064 to 0.071.
- **It is not only overfitting.** Fine-tuning does lower clip mAP here (0.76 frozen against 0.70 to 0.71), so part
  of the effect could be fitting 24 source recordings per class. But the lr/10 run keeps tagging close to frozen
  (0.74) and still loses most of the locality (mass in GT 0.38 against 0.73). The map degrades faster than the tag.
  This fits the explanation that clip-level training lets the top blocks spread class evidence over patch tokens.
- **Not yet shown:** whether this is specific to self-attention. That is E4: the same protocol on a CNN tagger
  (PANNs CNN14).

## Caveats

- One backbone (AST base, AudioSet-supervised), one source dataset (ESC-50 recordings mixed into synthetic scenes,
  10 target classes), one decoder design.
- The decoder upsamples a 12-frequency token grid; a finer native grid could change absolute numbers.
- Mask mass is reported only as a run mean, not per seed.

## Files

- Results: `results/e3_tfsed_locality/` (one folder per run, `summary_<mode>_s<offset>.json`); the E2 anchors are
  `results/e2_tfsed_pretrained/`.
- Scorer: `experiments/e3_tfsed_locality/e3_report.py`; figure: `make_figures.py` here.
