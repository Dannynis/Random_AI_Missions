# H3: presentation against content in multi-paragraph input compression (line H, follow-up 2)

## Hypothesis and question
H2 found that no compressor reaches the resampling floor of the answer distribution, even at 25 % removed. The best
one, query-aware sentence extraction at 50 %, leaves 7B and 14B at a total variation (TV) of about 0.21 against floors
of 0.05 and 0.035. Even the gold paragraphs alone change about 27 % of greedy answers. H3 separates two causes:
1. **Presentation:** the model reacts to *how* the input looks (order, where the evidence sits, missing context
   around it), not to lost information. Test: permute the paragraph order and remove nothing.
2. **Selection quality:** lexical extraction keeps the wrong sentences. Test: stronger question-aware selectors at
   the same budgets: a cross-encoder reranker (sentences, and whole paragraphs) and LongLLMLingua
   (question-conditioned coarse + fine compression).

## Protocol
- Same 400 HotpotQA distractor items, prompt, sampling (8 answers at T = 0.7, greedy) and readout as H2.
  Sizes: Qwen2.5-7B-Instruct and Qwen2.5-14B-Instruct. Inference only.
- H2's reference samples and its `extract` and `lingua2` 50 % conditions are reused, so all conditions are paired
  by item.
- New conditions:
  - `shuffle`: paragraphs in a random order, nothing removed;
  - `rerank`: sentences by `bge-reranker-base` score, at 25 / 50 / 75 % removed, original order;
  - `rerankpara`: whole paragraphs by the same score, at the same budgets;
  - `longlingua`: LongLLMLingua with Qwen2.5-1.5B as the scoring LM, original paragraph order.
- Item-level paired bootstrap (2000 resamples) for differences between conditions.

## Baselines
Resampling floor (two independent sample sets on the original), H2's `extract` (lexical IDF overlap) and
`lingua2` (LLMLingua-2, question-agnostic), and H2's random controls and gold-paragraph oracle.

## Pre-stated criteria (written before any run)
- **V1 (presentation explains much of the gap):** at both 7B and 14B, `shuffle`'s excess TV over the floor is at least
  half of `extract` 50 %'s excess TV.
- **V2 (a stronger selector helps):** at both 7B and 14B, `rerank` 50 % has lower TV than `extract` 50 %, with the
  paired 95 % CI of the item difference below zero.
- **V3 (question conditioning helps token deletion):** at both 7B and 14B, `longlingua` 50 % has lower TV than
  `lingua2` 50 %, with the paired CI below zero.
- **V4 (H2's R1 retried):** at 7B or 14B, some 50 % condition reaches TV ≤ floor + 0.05 and keeps ≥ 90 % of greedy
  answers.
- Reported either way: savings achieved, same-greedy rates, F1, and paragraph against sentence granularity
  (`rerankpara` against `rerank`).

## Expected
V2 and V3 PASS: better selectors should keep the bridge facts. V4 FAIL. V1 uncertain: order effects in multi-document
QA are documented for accuracy, but their share of the *answer-distribution* shift is unknown.

## Prior work (checked 2027-01-01)
- Order sensitivity in multi-document and RAG QA is well documented for accuracy. Examples: lost-in-the-middle
  positional bias, Stable-RAG (arXiv 2601.02993), where answers shift across retrieval orders even with the gold
  document first, and arXiv 2505.15561 and 2505.11754 on positional bias and multi-hop order.
- LongLLMLingua (arXiv 2310.06839) is scored by accuracy. None of these measure how much of a compressor's
  behaviour change is a presentation effect; H3 measures that against a resampling floor.

## Run
`run.sh tiny 1.5B` for the pipeline check; `run.sh 7B 14B` for the full run, with H2's `ckpt/` (items,
compressions, 7B and 14B evaluations) copied into the run's `ckpt/` first. One 48 GB GPU; the 14B model needs more
than 11 GB of GPU memory.
