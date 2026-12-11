# E5: attention-only and MLP-only fine-tuning both destroy AST's weak-label T-F localisation

**2026-12-11** · experiment `experiments/e5_tfsed_sublayer` · follows `reports/2026-12-08-e3-tfsed-locality` and
`reports/2026-12-09-e4-tfsed-cnn`

## Question

E3: fine-tuning AST on clip tags drops its weak-label T-F head from 0.234 to 0.170 IoU. E4: the same protocol on
CNN14 shows no damage. Is the transformer damage carried by self-attention, which moves evidence between tokens,
or by the per-token MLPs? E5 trains only the attention sublayers (`attn`, ~2.4 M parameters per block) or only the
MLP sublayers (`mlp`, ~4.7 M per block) in all 12 blocks, with the E3 bench otherwise unchanged (lr 5e-5, 15 epochs).
Each mode ran on the E2 scenes (offset 0), on E3's fresh set (offset 100) and, descriptively, on E3's second fresh set
(offset 200). Every configuration has 5 seeds. Three runs of 4.1 to 10.3 h, one GPU each (two 48 GB GPUs and one 11 GB GPU).
Anchors `frozen` and `ft` come from E2/E3 and were not re-run.

## Pre-stated criteria (paired by seed)

- **M1:** `mlp@0` − `ft@0` ≥ +0.03 IoU on average, positive on ≥ 4/5 seeds.
- **M2:** `mlp@0` − `attn@0` ≥ +0.03, positive on ≥ 4/5 seeds.
- **M3:** M2 on the fresh set (offset 100).
- Reading stated in advance: if M2 fails because both modes are low, any movement of the residual stream breaks
  locality, and attention routing is not the sole cause.

## Verdict: M1 FAIL, M2 FAIL, M3 FAIL (both modes low)

| Criterion | Result | Verdict |
|---|---|---|
| M1 mlp − ft (E2 scenes) | −0.005; per seed +0.002, +0.001, −0.005, −0.008, −0.012 (2/5) | FAIL |
| M2 mlp − attn (E2 scenes) | −0.008; per seed −0.003, −0.007, −0.009, −0.009, −0.015 (0/5) | FAIL |
| M3 mlp − attn (fresh set) | −0.013; per seed −0.011, −0.008, −0.017, −0.013, −0.016 (0/5) | FAIL |

Each sublayer type on its own does almost all the damage of full fine-tuning: frozen − attn = +0.060 / +0.062 and
frozen − mlp = +0.069 / +0.075 on the two sets (5/5 seeds each). The small difference points the other way from
the hypothesis: MLP-only is slightly *worse* than attention-only, on every seed of both pre-stated sets and on the
third set.

![sublayer fine-tuning](fig1_sublayer.png)

*Left: weak-head IoU per mode and scene set (bars; dots are seeds). Middle: weak-head IoU against the share of mask
mass inside the ground truth (run means). Right: weak-head IoU against the strong-label head's IoU for the same
mode.*

## All configurations (`gwrp995_gate` unless noted, means over 5 seeds)

| Mode, scenes | Weak head IoU | Energy control | Strong labels | Mass in GT | Clip mAP |
|---|---|---|---|---|---|
| frozen, E2 | 0.234 | 0.195 | 0.354 | 0.73 | 0.76 |
| attn, E2 | 0.174 | 0.190 | 0.399 | 0.35 | 0.73 |
| mlp, E2 | 0.165 | 0.183 | 0.388 | 0.35 | 0.72 |
| ft, E2 | 0.170 | 0.185 | 0.399 | 0.35 | 0.71 |
| frozen, fresh 1 | 0.239 | 0.192 | 0.358 | 0.74 | 0.76 |
| attn, fresh 1 | 0.177 | 0.190 | 0.398 | 0.34 | 0.73 |
| mlp, fresh 1 | 0.164 | 0.180 | 0.387 | 0.35 | 0.71 |
| ft, fresh 1 | 0.168 | 0.181 | 0.399 | 0.35 | 0.70 |
| frozen, fresh 2 | 0.240 | 0.198 | 0.365 | 0.74 | 0.77 |
| attn, fresh 2 | 0.177 | 0.194 | 0.406 | 0.35 | 0.74 |
| mlp, fresh 2 | 0.170 | 0.186 | 0.396 | 0.35 | 0.72 |

## What this says

- **The token-mixing explanation, in its simple form, is wrong.** Freezing all attention weights and training only
  the per-token MLPs does not protect locality. Training only attention does not do more damage than training only
  the MLPs. Every trained configuration ends at the same point: mask mass in GT ~0.35 (frozen 0.73), weak head
  below the energy control.
- **The damage looks like a property of moving the residual stream at all**, not of one sublayer. This matches
  E3's cliff (training only the last 2 blocks already removes most of the gain). A plausible reading: the frozen,
  still-attention-mixed features already mark where each event is, and any clip-level update reshapes the
  per-token features toward clip evidence, which the weak head then spreads across the clip. E5 does not identify
  why the CNN is immune; local receptive fields remain the obvious candidate.
- **Every fine-tuned mode helps the strong-label head (+0.03 to +0.05) and lowers clip mAP.** The trade-off for
  weak labels is unchanged: freeze the transformer backbone.
- **Next (E6):** does any *small* adaptation keep frozen locality: LayerNorm-only, bias-only (BitFit), low-rank
  (LoRA), or training the head first and fine-tuning afterwards (LP-FT, which is known to reduce feature distortion)?

## Caveats

- One backbone (AST), one source dataset (ESC-50 events in synthetic scenes, 10 target classes), one decoder.
- `mlp` moves twice as many weights as `attn`. This could explain the small mlp < attn gap, but not the large
  shared drop from frozen.
- Mass in GT, strong IoU and mAP are run means, not per seed.

## Files

- Results: `results/e5_tfsed_sublayer/` (`summary_<mode>_s<offset>.json`); anchors in `results/e2_tfsed_pretrained/`
  and `results/e3_tfsed_locality/`.
- Scorer: `experiments/e5_tfsed_sublayer/e5_report.py`; figure: `make_figures.py` here (run from the repo root).
