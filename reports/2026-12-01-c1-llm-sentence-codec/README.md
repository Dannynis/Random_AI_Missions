# C1: a shared LLM codes a sentence exactly in fewer bits than the gist codec spends on an approximation

**2026-12-01** · experiment `experiments/c1_llm_sentence_codec` · origin: Random-Ideas `sentence_expression/lossy/`
(PRs #30, #48, #64)

## Question

The gist retrieve-and-edit codec writes a sentence as an index into a shared 50k-sentence corpus plus a few word
edits. Its best point (CoLA guard, 9 numbers) costs about 69 bits per sentence and keeps judge NLI 0.673. If the
shared codebook is a pretrained language model instead of a corpus, how many bits does a sentence cost:
- **exactly** (arithmetic coding under the LM), and
- **approximately** (an instruct model proposes paraphrases and gists, an encoder-side NLI guard filters them, and the
  cheapest accepted one is coded under the LM)?

Same Tatoeba test set (core 92 sentences, plus a 1012-sentence set) and the same judges as the gist-codec reports.
All numbers below are means over sentences with 95 % bootstrap CIs. Everything is deterministic, so there are no
training seeds; the CI is over sentences.

## Pre-stated criteria (core 92)

- **L1:** Qwen2.5-7B lossless rate ≤ 69 bits.
- **L2:** some point of the 7B lossy arm reaches judge NLI ≥ 0.673 and usable ≥ 0.457 at ≤ 34.5 bits (half the gist rate).
- **L3:** the lossless rate falls monotonically along the Qwen2.5 ladder (0.5B → 7B).

## Verdict: L1 PASS (by a wide margin), L2 FAIL, L3 FAIL (flat until 3B)

**L1: PASS.** Under Qwen2.5-7B with a fixed one-line prompt as context, the exact sentence costs **44.4 bits
[41.7, 47.2]**, against 69.1 bits for the gist codec's best approximation. Even GPT-2 small, with no prompt, costs
57.0 bits [54.0, 60.2]. Every model in the ladder beats the gist codec's best point while sending the sentence exactly.

| Coder | bos context | prompt context |
|---|---|---|
| GPT-2 (124M) | 57.0 [54.0, 60.2] | 62.1 |
| GPT-2 medium (355M) | 54.8 [51.9, 57.8] | 63.6 |
| Qwen2.5-0.5B | 55.5 | 47.5 [44.6, 50.4] |
| Qwen2.5-1.5B | 53.6 | 47.5 [44.8, 50.3] |
| Qwen2.5-3B | 59.1 | 47.5 [44.6, 50.5] |
| Qwen2.5-7B | 53.4 | **44.4 [41.7, 47.2]** |
| gist codec, CoLA guard, 9 numbers (lossy, NLI 0.673) | | 69.1 |

On the 1012-sentence set the 7B prompt rate is 48.2 bits [47.2, 49.0]. The ranking is the same.

**L2: FAIL.** The cheapest guarded candidate under the 7B coder costs **39.0 bits** (judge NLI 0.878, usable 0.859).
That is only 5.4 bits below lossless and well above the 34.5-bit bar. With a guard threshold τ = 0.5 it is 39.5 bits at
NLI 0.903 / usable 0.913, and at τ = 0.95 it is 41.8 bits at NLI 0.993. Every lossy point is far better than the gist
codec in both rate and quality, but paraphrasing saves little: Tatoeba sentences are about 9.5 tokens long, and a
shorter wording of a short, predictable sentence is not much cheaper under a good LM. A 1.5B coder shifts the whole
curve up by about 2.5-3 bits.

The budget mode did not add operating points: no candidate fits budgets of 16-32 bits, so it falls back to the
cheapest candidate there.

**L3: FAIL as stated.** With the prompt context, 0.5B, 1.5B and 3B are all at 47.5 bits; only 7B drops, by 3 bits.
That is about 0.8 bits per doubling of parameters from 0.5B to 7B. With the bos context the 3B model is worse than the
0.5B one. A 14B or 32B follow-up would buy one or two bits at most, so it is not worth the disk.

![rate vs NLI](fig1_rate_vs_nli.png)

![lossless ladder](fig2_lossless_ladder.png)

## What this means for the gist-codec line

The gist codec is dominated whenever the decoder can hold a pretrained LM. An exact copy under a 0.5B model is cheaper
than its best lossy point, and the paraphrase arm adds a few more bits of savings at NLI near 0.9. The Random-Ideas
daily runs should stop tuning the retrieve-and-edit code against these judges. The only regime where it could still
matter is when the decoder cannot hold an LM at all, and even then GPT-2 small (124M) is enough to beat it.

## Caveats

- The gist rate is digits × log2(10) and ignores the delimiters its integer code needs, so it is, if anything,
  understated. The LM rates include 2 bits of arithmetic-coder overhead and a terminator.
- The prompt is part of the shared codebook, as the corpus is for the gist codec. Its cost is not charged per sentence.
- The Tatoeba export can differ from the one used in PR #64 in a few core sentences.
- The paraphraser was Qwen2.5-3B-Instruct, chosen for the disk budget. A stronger paraphraser could lower the lossy
  floor somewhat. The floor here is set by short sentences, not by the paraphraser's skill, so a large change is unlikely.

## Prior work

Lossless LLM coding of text is known (LLMZip, arXiv 2306.04050; Delétang et al., ICLR 2024, arXiv 2309.10668). Lossy
LLM text compression is covered by arXiv 2510.22207, 2605.29000 and 2604.02343. This run adds the head-to-head at equal
bits with a retrieval-and-edit sentence code on that code's own test set and judges.

## Reproduce

`experiments/c1_llm_sentence_codec/run.sh` (one 48 GB GPU, under one hour). Figures:
`python make_figures.py <results dir>`.
