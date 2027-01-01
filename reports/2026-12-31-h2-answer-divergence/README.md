# H2: compressing multi-paragraph inputs, scored by the answer distribution (line H, follow-up 1)

Experiment: `experiments/h2_answer_divergence`. Status: **final** (14B added 2027-01-01).
**R1 FAIL, R2 FAIL (passes at 1.5B and 7B, CIs overlap at 14B), R3 FAIL.**

## Setup (from the experiment README)
- **Inputs:** 400 HotpotQA distractor questions, ten paragraphs each (about 1.3k tokens).
- **Compressors**, each at 25 / 50 / 75 % of tokens removed:
  - query-aware sentence extraction (`extract`);
  - LLMLingua-2 (`lingua2`);
  - random sentences (`randsent`);
  - random word deletion (`randdel`).
- **Oracle:** the two gold paragraphs (`support`).
- **Behaviour readout:** total variation (TV) between 8 sampled answers on the compressed input and 8 on the original.
  It is compared with the **resampling floor**: TV between two sets of 8 samples on the original. Also reported: same
  greedy answer, token-level KL over the original greedy answer, and F1 against gold.

## Results (mean over 400 items, bootstrap 95 % CI)
| model | condition | savings | answer TV [CI] | same greedy | token KL | F1 |
|---|---|---|---|---|---|---|
| 1.5B | original (floor) | 0 % | 0.180 [0.161, 0.199] | 100 | 0 | 49.4 |
| 1.5B | extract 50 % | 50.4 % | 0.357 [0.324, 0.391] | 67.8 | 0.389 | 46.8 |
| 1.5B | lingua2 50 % | 47.3 % | 0.525 [0.489, 0.562] | 47.0 | 0.612 | 41.5 |
| 1.5B | randsent 50 % | 50.4 % | 0.579 [0.541, 0.616] | 43.0 | 1.478 | 33.1 |
| 1.5B | randdel 50 % | 50.1 % | 0.683 [0.649, 0.719] | 31.0 | 1.837 | 26.3 |
| 1.5B | support (oracle) | 83.5 % | 0.484 [0.446, 0.524] | 53.0 | 1.280 | 55.8 |
| 7B | original (floor) | 0 % | 0.049 [0.039, 0.061] | 100 | 0 | 66.1 |
| 7B | extract 25 % | 25.4 % | 0.173 [0.145, 0.205] | 82.0 | 0.330 | 61.6 |
| 7B | extract 50 % | 50.4 % | 0.213 [0.180, 0.249] | 78.8 | 0.457 | 61.2 |
| 7B | extract 75 % | 75.3 % | 0.340 [0.298, 0.381] | 65.0 | 1.282 | 60.5 |
| 7B | lingua2 50 % | 47.3 % | 0.332 [0.293, 0.375] | 66.5 | 0.979 | 63.2 |
| 7B | randsent 50 % | 50.4 % | 0.484 [0.439, 0.530] | 51.7 | 2.278 | 44.7 |
| 7B | randdel 50 % | 50.1 % | 0.615 [0.572, 0.660] | 38.5 | 2.447 | 43.3 |
| 7B | support (oracle) | 83.5 % | 0.294 [0.253, 0.336] | 70.8 | 1.479 | 76.6 |
| 14B | original (floor) | 0 % | 0.035 [0.026, 0.046] | 100 | 0 | 71.6 |
| 14B | extract 25 % | 25.4 % | 0.144 [0.115, 0.176] | 87.2 | 0.450 | 69.4 |
| 14B | extract 50 % | 50.4 % | 0.209 [0.173, 0.246] | 79.5 | 0.751 | 66.4 |
| 14B | extract 75 % | 75.3 % | 0.350 [0.307, 0.394] | 64.5 | 1.844 | 55.0 |
| 14B | lingua2 25 % | 23.3 % | 0.191 [0.155, 0.226] | 82.8 | 0.389 | 71.2 |
| 14B | lingua2 50 % | 47.3 % | 0.270 [0.230, 0.310] | 73.5 | 1.001 | 65.8 |
| 14B | randsent 50 % | 50.4 % | 0.500 [0.452, 0.544] | 49.8 | 3.220 | 41.4 |
| 14B | randdel 50 % | 50.1 % | 0.579 [0.531, 0.624] | 42.8 | 2.987 | 43.0 |
| 14B | support (oracle) | 83.5 % | 0.269 [0.229, 0.310] | 72.8 | 1.539 | 73.0 |

All 12 non-oracle conditions per size are in the figure. Full tables are in the run summary.

![TV against savings](fig1_tv_vs_savings.png)

## Verdicts (criteria pre-stated in the experiment README)
- **R1 (half the input at equal behaviour, at 7B and 14B): FAIL at both.** At 14B the best 50 % condition
  (extraction) has TV 0.209 against a bar of 0.085 and keeps 79.5 % of greedy answers. The best 50 % condition at 7B is
  query-aware extraction. Its answer TV is 0.213, against a bar of floor + 0.05 = 0.099. It keeps the greedy answer on
  78.8 % of items, against a bar of 90 %. Even at 25 % removed, it changes the greedy answer on 18 % of items.
- **R2 (extraction beats LLMLingua-2 at 50 %, non-overlapping CIs, at all sizes): FAIL, narrowly.** The TVs are
  0.357 against 0.525 at 1.5B and 0.213 against 0.332 at 7B (clear passes). At 14B they are 0.209 [0.173, 0.246]
  against 0.270 [0.230, 0.310]. Extraction is still lower, but the CIs overlap by 0.016, so the pre-stated bar is not
  met. The gap shrinks with size: 0.168, 0.119, 0.061. The largest model is the most tolerant of query-agnostic token
  deletion.
- **R3 (token KL is a poor proxy for answer TV, tau < 0.6 at 2 or more sizes): FAIL, settled.** Kendall's tau between
  mean token KL and mean answer TV across the 12 conditions is 0.85 at 1.5B and 7B and 0.77 at 14B. At the level of conditions,
  token KL ranks compressors as the answer distribution does. H1's disagreement between the two readouts came from
  short inputs and same-answer rates, and it does not carry over here.

## What it says
- **Query awareness does the work, not sentence granularity.** At 50 % removed, random sentences are almost as bad
  as LLMLingua-2 (TV 0.484 against 0.332 at 7B). Extraction by question overlap is far better (0.213).
- **Behaviour and accuracy diverge.** Keeping only the gold paragraphs raises F1 by 10.5 points at 7B (76.6 against
  66.1), yet changes the greedy answer on 29 % of items. A compressor can make the model *better* while making it
  behave *differently*. Accuracy-only evaluations, as in most prior work, cannot tell these apart.
- **Larger models are more stable but no more compressible at equal behaviour.** The floor falls from 0.180 (1.5B)
  to 0.049 (7B) to 0.035 (14B). Every compressor's TV also drops, but at 7B and 14B extraction stays 0.11 to 0.18 above
  the floor at 25 to 50 % removed.
- **The oracle pattern holds at 14B:** gold paragraphs alone change the greedy answer on 27 % of items while F1 moves
  only +1.4 points (73.0 against 71.6).
- **The cost grows smoothly with savings.** No compressor reaches the floor even at 25 % removed. The 10 distractor
  paragraphs are not inert: removing them moves the answer distribution.

## Limits
- One dataset (HotpotQA distractor), one model family, and 8 samples per side. The TV estimate is biased upward at
  small K; the floor uses the same K, so comparisons with the floor are fair.
- `extract` uses lexical overlap only. A trained query-aware compressor (LongLLMLingua) was not run.
