# H4: input compression against an order-marginal reference (line H, follow-up 3)

## Question
H3 found that shuffling the ten paragraphs of a HotpotQA input, with nothing removed, moves Qwen2.5's answer
distribution as much as deleting half of the input (TV 0.24 at 7B, 0.19 at 14B). The best compressor keeps the
original order (reranker sentence extraction). At 25 to 50 % removed it shifts behaviour less than that reorder,
but still far above the resampling floor.

A compressor's shift measured on one fixed order therefore mixes two things:
- the content it removed;
- the model's item-specific sensitivity to presentation, which a compression also perturbs.

H4 asks: once the answer distribution is averaged over presentations, is what is left of a good compressor's shift
within resampling noise?

## Protocol
- Items, prompt and sampling as in H2 and H3: 400 HotpotQA distractor items (ten paragraphs, about 1.3k tokens);
  8 answers at T = 0.7, plus greedy. Models: Qwen2.5-7B-Instruct and 14B-Instruct. Inference only.
- Orders: the original paragraph order plus 4 random permutations per item (fixed seeds).
  - A compressed input is reordered with the same permutation applied to the paragraphs it kept. No text changes.
  - The identity order is checked to reproduce every text exactly.
- Conditions: the original (16 samples per order, two independent halves of 8); reranker sentence extraction at
  25 / 50 / 75 % removed; lexical extraction at 50 %; random sentences at 50 % (content-loss control). The last three
  are 8 samples per order. The original-order evaluations are reused from H3, paired by item.
- Readouts per item:
  - `floor_pool`: TV between the two pooled halves of the original (40 against 40 answers);
  - `tv_pool`: TV between the pooled compressed answers (40) and one pooled half of the original (40);
  - `tv_matched`: compressed against original under the same order, averaged over orders (8 against 8);
  - `spread`: the original in one order against the original in another, averaged over order pairs (8 against 8).
- Bootstrap 95 % CIs over items, paired where two conditions are compared.

## Baselines
- Resampling floor, pooled (`floor_pool`) and single-order.
- The original's own across-order spread.
- Random sentences at 50 % as a control that really loses content: pooling must not wash out its shift.

## Pre-stated criteria (written before any run)
- **M1 (a light compression is presentation-equivalent):** at both 7B and 14B, reranker 25 % has
  `tv_pool − floor_pool` ≤ 0.05.
- **M2 (half the input, presentation-equivalent):** at both 7B and 14B, reranker 50 % has `tv_pool − floor_pool`
  ≤ 0.05.
- **M3 (pooling removes most of the single-order gap):** at both sizes, reranker 50 %'s pooled excess
  (`tv_pool − floor_pool`) is at most half of its single-order excess in H3: 0.131 at 7B (0.180 − 0.049) and 0.133 at
  14B (0.168 − 0.035).
- **M4 (content differences survive pooling):** at both sizes, random sentences at 50 % has a pooled excess of at
  least 0.15, and lexical extraction at 50 % is above reranker 50 % (paired CI of the difference above zero).
- Reported either way: `tv_matched` against the single-order H3 numbers, `spread` against H3's shuffle TV, and the
  pooled excess at 75 %.

## Expected
M4 PASS: random deletion loses answers, not only presentation. M1 likely PASS. M2 and M3 uncertain: H3's
order-matched 50 % shift (0.17 to 0.18) is smaller than the shuffle's, but some of it may be item-specific order
effects that pooling averages out.

## Prior work (checked 2027-01-02)
- Order sensitivity in multi-document QA is documented as an effect on accuracy: "lost in the middle" (Liu et al.
  2023), and order-robust RAG such as Stable-RAG (arXiv 2601.02993) and arXiv 2505.15561 / 2505.11754.
- Compression papers (LLMLingua family, RECOMP, reranker-based context pruning) score against one fixed order, by
  accuracy.
- The line's survey (`reports/2026-12-27-h0-input-compression-survey`) found no study that uses the model's own
  presentation sensitivity as the reference for "same behaviour" when judging a compressor. H4 tests that reference.

## Run
`run.sh tiny 1.5B` (8 items, 4 samples, 2 extra orders) for the pipeline check; `run.sh 7B 14B` with
`H4_SRC_DIR=<H3 run's checkpoint folder>` for the full run on one 48 GB GPU. 14B with 16 samples of 1.4k tokens
needs more than 11 GB.
