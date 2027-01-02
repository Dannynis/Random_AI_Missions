# H3: presentation against content in input compression (line H, follow-up 2)

Experiment: `experiments/h3_presentation_vs_content`. Status: **final**.
**V1 PASS, V2 PASS, V3 FAIL, V4 FAIL.**

## Question
H2 found that no compressor removes half of a 1.3k-token multi-paragraph input while keeping the answer distribution
of Qwen2.5 7B / 14B near the resampling floor. H3 asks two things:
- How much of that shift is caused by a mere change of presentation, as opposed to lost content?
- Do stronger, question-aware selectors close the gap?

## Setup (from the experiment README)
- **Items:** the same 400 HotpotQA distractor items, prompt, sampling (8 answers at T = 0.7, plus greedy) and readout
  as H2. All conditions are paired by item with H2's reference samples.
- **New conditions:**
  - `shuffle`: paragraphs in a random order, nothing removed;
  - `rerank`: sentences chosen by a cross-encoder reranker (bge-reranker-base), 25 / 50 / 75 % removed, original order;
  - `rerankpara`: whole paragraphs by the same scores;
  - `longlingua`: LongLLMLingua with a 1.5B scoring LM, original paragraph order.
- **Readout:** answer total variation (TV) to the original; resampling floor = TV between two sample sets on the
  original.

## Results (mean over 400 items, bootstrap 95 % CI)
| model | condition | savings | answer TV [CI] | same greedy | F1 |
|---|---|---|---|---|---|
| 7B | original (floor) | 0 % | 0.049 [0.039, 0.061] | 100 | 66.1 |
| 7B | **shuffle, nothing removed** | 0 % | 0.237 [0.201, 0.274] | 76.2 | 67.7 |
| 7B | lexical extraction 50 % (H2) | 50.4 % | 0.213 [0.180, 0.249] | 78.8 | 61.2 |
| 7B | reranker sentences 25 % | 25.4 % | 0.156 [0.130, 0.185] | 83.5 | 65.7 |
| 7B | reranker sentences 50 % | 50.3 % | 0.180 [0.148, 0.213] | 82.5 | 65.4 |
| 7B | reranker sentences 75 % | 75.4 % | 0.282 [0.243, 0.323] | 71.8 | 66.4 |
| 7B | reranker paragraphs 50 % | 52.7 % | 0.232 [0.195, 0.270] | 75.8 | 66.8 |
| 7B | LLMLingua-2 50 % (H2) | 47.3 % | 0.332 [0.293, 0.375] | 66.5 | 63.2 |
| 7B | LongLLMLingua 50 % | 53.3 % | 0.402 [0.358, 0.452] | 60.5 | 56.4 |
| 14B | original (floor) | 0 % | 0.035 [0.026, 0.046] | 100 | 71.6 |
| 14B | **shuffle, nothing removed** | 0 % | 0.189 [0.155, 0.224] | 81.2 | 71.1 |
| 14B | lexical extraction 50 % (H2) | 50.4 % | 0.209 [0.173, 0.246] | 79.5 | 66.4 |
| 14B | reranker sentences 25 % | 25.4 % | 0.125 [0.098, 0.152] | 88.5 | 71.5 |
| 14B | reranker sentences 50 % | 50.3 % | 0.168 [0.134, 0.204] | 83.8 | 70.8 |
| 14B | reranker sentences 75 % | 75.4 % | 0.240 [0.201, 0.281] | 76.0 | 66.1 |
| 14B | reranker paragraphs 50 % | 52.7 % | 0.201 [0.165, 0.238] | 80.0 | 70.7 |
| 14B | LLMLingua-2 50 % (H2) | 47.3 % | 0.270 [0.230, 0.310] | 73.5 | 65.8 |
| 14B | LongLLMLingua 50 % | 53.3 % | 0.346 [0.300, 0.390] | 65.5 | 59.4 |

Paired item-level differences in TV (a minus b, 95 % CI):

| model | comparison | difference |
|---|---|---|
| 7B | reranker 50 % − lexical 50 % | −0.033 [−0.064, −0.004] |
| 7B | LongLLMLingua 50 % − LLMLingua-2 50 % | +0.069 [+0.019, +0.120] |
| 7B | reranker paragraphs 50 % − reranker sentences 50 % | +0.052 [+0.021, +0.084] |
| 7B | shuffle − lexical 50 % | +0.024 [−0.014, +0.063] |
| 14B | reranker 50 % − lexical 50 % | −0.041 [−0.073, −0.011] |
| 14B | LongLLMLingua 50 % − LLMLingua-2 50 % | +0.076 [+0.029, +0.121] |
| 14B | reranker paragraphs 50 % − reranker sentences 50 % | +0.033 [+0.002, +0.067] |
| 14B | shuffle − lexical 50 % | −0.019 [−0.054, +0.019] |

![TV against savings](fig1_tv_vs_savings.png)

Kendall's tau between token KL and answer TV across conditions: 0.86 (7B) and 0.88 (14B), as in H2.

## Verdicts (criteria pre-stated in the experiment README)
- **V1 (presentation explains much of the gap): PASS.** At both sizes, shuffle's excess TV over the floor is at least
  half of lexical extraction 50 %'s excess TV. The ratios are 1.15 at 7B and 0.89 at 14B.
  - Reordering ten paragraphs, with every word kept, moves the answer distribution as much as deleting half the input.
  - It changes the greedy answer on 24 % (7B) and 19 % (14B) of items, while F1 stays the same (67.7 against 66.1;
    71.1 against 71.6).
- **V2 (a stronger selector helps): PASS.** Reranker sentence extraction beats lexical extraction at 50 % at both
  sizes, with paired CIs below zero. It is the best compressor in the study at every budget.
- **V3 (question conditioning helps token deletion): FAIL.** LongLLMLingua is *worse* than question-agnostic
  LLMLingua-2 at 50 %, by +0.07 TV at both sizes (CIs above zero), and its F1 is lower.
  - Caveats: the scoring LM is 1.5B, and we used our own adapter for the library's cache interface in this
    transformers version (see the experiment README).
  - The sentence and paragraph levels of its coarse stage keep the original order, so reordering is not the cause.
- **V4 (half the input at equal behaviour): FAIL.** The best 50 % condition (reranker sentences) has TV 0.180 / 0.168
  against bars of 0.099 / 0.085, and keeps 82.5 / 83.8 % of greedy answers against a bar of 90 %.

## What it means
- **The resampling floor is the wrong bar for "equal effect".** A presentation-only change, which a user could just
  as well have made, shifts behaviour by TV 0.19 to 0.24. Reranker extraction keeps the original order. At 25 to 50 %
  removed, it shifts behaviour *less* than that shuffle (0.13 to 0.18). Paragraph selection at 50 % is about equal
  to it.
  - So, judged against the model's own sensitivity to harmless rewrites, reranker extraction at up to 50 % is within
    the range of "the same input, presented differently".
  - Judged against resampling noise, no compressor passes.
- **Order-preserving selection beats token deletion by a wide margin.** Among selectors, sentences beat whole
  paragraphs. Question-aware LongLLMLingua did not help token deletion here.
- The claim "a compressor changes the answer on 17 % of items" must be read against "a reorder changes it on 19 to
  24 %". Accuracy-only evaluations (F1 barely moves) hide both effects.

## Limits
- One shuffle per item. Order sensitivity varies by item, and an order-marginal reference needs several orders per
  item (this is the next experiment).
- One dataset (HotpotQA distractor) and one model family.
- Shuffle and the compressors are different perturbations. V1 compares their sizes; it does not split a compressor's
  shift into a presentation part and a content part.

## Next (line H)
H4: measure compression against an **order-marginal reference**.
- For each item, pool answers over several random paragraph orders of the original. Pool the compressed input over
  the same orders of its kept units.
- Test whether reranker extraction at 25 / 50 % is within the original's own across-order spread. This separates
  the content loss from presentation sensitivity.

## Reproduce
`experiments/h3_presentation_vs_content/run.sh 7B 14B` with H2's run folder as `H3_SRC_DIR`. Figure:
`python reports/2027-01-02-h3-presentation-vs-content/make_figures.py` from the repo root.
