# E5. Which AST sublayer carries the fine-tuning damage to weak-label T-F localisation: attention or MLP?

Follow-up to E3 (`reports/2026-12-08-e3-tfsed-locality`) and E4 (`reports/2026-12-09-e4-tfsed-cnn`).

E3: fine-tuning AST on clip tags drops the weak-label T-F head from 0.234 to 0.170 IoU (below the class-blind energy
mask), and training only the last 2 blocks already removes most of the gain. E4: the same protocol on CNN14 shows
no such damage (fine-tuned − frozen = +0.006, 5/5 seeds, on both scene sets). So the damage is specific to the
transformer. A candidate explanation is token mixing: clip-level training teaches self-attention to route class
evidence across patch tokens, so the per-token features stop marking where the event is.

## Hypothesis

If the damage comes from what self-attention learns to route between tokens, then fine-tuning only the
attention sublayers should cause most of it. Fine-tuning only the per-token MLP sublayers, which cannot move
information between tokens on their own, should keep most of the frozen locality.

## Prior work

Touvron et al. ("Three things everyone should know about ViTs", arXiv 2203.09795) show that fine-tuning only the
attention weights is enough to adapt a ViT for classification. "Attention transfer" (arXiv 2411.09702) shows that
the pretrained inter-token routing alone carries much of what fine-tuning transfers. Weakly supervised object
localisation with ViTs (ViTOL, arXiv 2204.06772) changes the architecture and does not compare sublayers. A search
on 2026-12-09 found no comparison of attention-only against MLP-only fine-tuning for weakly supervised
localisation, in vision or in audio.

## Protocol

The E2/E3 bench on AST, unchanged except for which backbone parameters train (lr 5e-5, 15 epochs, as in `ft`):
- `attn`: in all 12 blocks only the self-attention sublayer (q, k, v, output projection) and its pre-norm train
  (about 2.4 M parameters per block).
- `mlp`: in all 12 blocks only the MLP sublayer and its pre-norm train (about 4.7 M per block, twice as many).
- Patch embedding and position embeddings stay frozen in both; the final norm trains in both.
Arms `gwrp995_gate` (with its class-blind energy control) and `strong`, 5 seeds. Offset 0 = E2 scenes, 100 =
E3's fresh scene set. Anchors (not re-run): `frozen` and `ft` from E2 (offset 0) and E3 (offset 100).

The parameter counts are unequal, against the hypothesis: `mlp` moves twice as many weights as `attn`.

## Pre-stated criteria (paired by seed, 5 seeds; written before any E5 result)

- **M1, MLP-only fine-tuning is less damaging than full fine-tuning:** `mlp@0` − `ft@0` (`gwrp995_gate`) ≥ +0.03 IoU
  on average, positive on ≥ 4/5 seeds.
- **M2, attention is the damaging sublayer:** `mlp@0` − `attn@0` ≥ +0.03, positive on ≥ 4/5 seeds.
- **M3, replicated on fresh scenes:** M2 at offset 100.
- **Reading.** M1 to M3 pass: the damage runs through attention, which supports the token-mixing explanation; the
  practical rule softens to "freeze attention" (MLP adaptation is then allowed). M2 fails because both are low:
  any movement of the residual stream breaks locality, and attention routing is not the sole cause. M2 fails
  because both are high: the damage needs both sublayers to move together.
- **Descriptive:** frozen − attn and frozen − mlp, strong labels per mode, mask mass in ground truth, clip mAP.
  A third run repeats `attn` and `mlp` on E3's second fresh scene set (offset 200, frozen anchor only).

## Running

`E5_CONFIGS="attn@0 attn@100" run.sh` (or `run.sh tiny`). Score with
`python e5_report.py <dir> frozen0=<E2 frozen summary> ft0=<E2 ft summary> frozen100=<E3 frozen@100> ft100=<E3 ft@100>`.
