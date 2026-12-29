# H2: compressing multi-paragraph inputs, scored by the answer distribution (line H, follow-up 1)

## Hypothesis
H1 (short GSM8K and ProntoQA inputs) found that nothing saved more than about 20 % of tokens without changing many
answers, that a same-length paraphrase already changes 10 to 15 % of greedy answers, and that token-level KL and
same-answer rate rank compressors differently (random deletion of 10 % has low KL but changes 42 to 46 % of answers).
H2 moves to inputs where compression matters, ten Wikipedia paragraphs per multi-hop question, and asks two things:
can half of such an input be removed while the model's **answer distribution** stays as close to the original as two
independent sample sets on the original are to each other, and does a query-aware extractor beat query-agnostic token
deletion at that?

## Prior work (from `reports/2026-12-27-h0-input-compression-survey`, rechecked 2026-12-29)
- LongLLMLingua (2310.06839) is query-aware and reports accuracy against gold on multi-document QA; its KL is a
  compression objective, not a behaviour readout.
- An empirical study of six prompt compressors on 13 datasets (2505.00019) finds larger effects in long contexts and
  more hallucination, scored against gold answers and response length.
- GMSA (2505.12215) states the goal as matching the answer distributions on the original and compressed input, but
  scores task accuracy.
- RECOMP and CompAct compress retrieved documents for QA, scored by EM / F1.
- Not found: compressors compared by the divergence of the sampled answer distribution, measured against a resampling
  floor, next to token-level KL.

## Protocol
- **Inputs:** 400 random HotpotQA (distractor) validation questions. The input is ten titled paragraphs (about 1.3k
  tokens); the question is always kept verbatim after the passages.
- **Target models:** Qwen2.5-Instruct 1.5B, 7B, 14B. Prompt: answer with a short phrase or yes or no, up to 32 tokens.
- **Conditions:** `randdel` (random word deletion), `lingua2` (LLMLingua-2, query-agnostic), `extract` (query-aware
  sentence extraction: sentences ranked by IDF-weighted word overlap with the question, kept in original order up to a
  token budget), `randsent` (random sentences to the same budget, the control for sentence granularity), each at 25 /
  50 / 75 % removed; plus `support` (only the two gold supporting paragraphs, an oracle point).
- **Behaviour readouts per item:** greedy answer and K = 8 samples at T = 0.7 on each compressed input; greedy and
  2K = 16 samples on the original. Answers are normalised (case, punctuation, articles). Answer TV = total variation
  distance between the K compressed-input samples and the first K original samples. **Resampling floor** = TV between
  the first and second K original samples. Also: greedy answer unchanged, token-level KL over the original greedy
  answer (H1's code), F1 against gold.
- **Statistics:** bootstrap 95 % CIs over items; the three sizes are three replications.

## Pre-stated criteria (written before any full run)
- **R1 (half the input at equal behaviour):** at 7B and at 14B, some non-oracle condition at the 50 % target saves at
  least 45 % of tokens, has mean answer TV at most the resampling floor + 0.05, and keeps the greedy answer on at least
  90 % of items.
- **R2 (query-aware extraction beats query-agnostic deletion):** at the 50 % target, `extract` has a lower mean answer
  TV than `lingua2` at all three sizes, with non-overlapping CIs.
- **R3 (token KL is a poor proxy for behaviour):** across the 12 non-oracle conditions, Kendall's tau between mean
  token KL and mean answer TV is below 0.6 at 2 or more sizes.
- **Reported either way:** savings against TV, greedy change and F1 for every condition and size; the floor; `extract`
  against `randsent` (does query awareness or sentence granularity do the work); `support` as the reference.

## Expected
R2 PASS (deleting tokens without the question removes the bridge entity; extraction keeps whole sentences that name
it). R1 uncertain: dropping distractor paragraphs should change little, but the model's sampled answers may shift in
wording. R3 uncertain: H1 suggests the two readouts disagree.

## Compute
Inference only. One 48 GB GPU, three sizes in one job: about 43k short generations per size over 1.3k-token prompts,
about 6 to 9 h in all. Qualifies for the strong tier by model size (7B and 14B target models run at scale).

## Files
- `h2_bench.py`: data, compressors (reuses H1's LLMLingua-2, random deletion and token KL), sampling, collection.
- `run.sh [tiny] [sizes]`: resumable driver. Output: `out/metrics.json`, `out/summary.md`.

## Tiny test (2026-12-29, 8 items, 1.5B, K = 4)
The pipeline ran end to end on an 11 GB GPU with 2 prompts per batch (the first try ran out of memory at 16).
Measured savings match the targets (24 to 25 %, 48 to 50 %, 73 to 75 %; the gold paragraphs alone save 84 %). With
K = 4 the resampling floor is high (TV 0.34): two small sample sets differ by chance. Both sides of every comparison use
the same number of samples, so the floor and the compressed-input TV carry the same bias. The full run uses K = 8.
