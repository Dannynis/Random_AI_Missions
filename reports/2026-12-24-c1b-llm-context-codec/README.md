# C1b: once an LLM codes the sentences, a shared corpus helps only as free context, never as a sent index

**2026-12-24** · experiment `experiments/c1b_llm_context_codec` · origin: C1 (`reports/2026-12-01-c1-llm-sentence-codec`) ·
C1 line, follow-up 1 of 3

## Question

C1 showed that coding a sentence losslessly under an LLM (Qwen2.5-7B, 44 bits) beats the gist codec's lossy
retrieval-edit code (69 bits). C1 gave the LLM a one-line prompt and dropped the gist codec's 50k-sentence shared
corpus. C1b asks whether the two shared codebooks add up, using the corpus three ways:

- **free context:** K random corpus sentences in the LLM context (K = 8, 32, 128; 3 draws);
- **charged index (the gist codec's idea):** the encoder sends the index of a similar corpus sentence (best of the
  4 MiniLM nearest neighbours), costing log2 of the codebook size (256, 4096 or all 50k sentences);
- **free decoder-side retrieval:** after the first 2 or 3 tokens are decoded, up to 8 corpus sentences that start
  with them are added to the context.

The reference for the last two is `base`, a fixed 32-sentence context. Coders: Qwen2.5 base 0.5B, 1.5B, 7B and 14B.
The test set is C1's 1012 held-out Tatoeba sentences (none in the corpus). CIs are paired bootstrap over sentences.

## Pre-stated criteria (from the experiment README, written before the run)

- **X1:** 0.5B with 128 in-context sentences costs no more than 7B with the bare prompt (CI upper end ≤ 0).
- **X2:** on 7B, a charged index beats `base` for at least one codebook size (Bonferroni CI below 0).
- **X3:** on 7B, decoder-side retrieval (3 tokens) is at least 1 bit cheaper than `base`.
- **X4 (descriptive):** the ladder to 14B under context and under the prompt.
- Expected before the run: X1 PASS, X2 FAIL, X3 uncertain.

## Verdict: X1 PASS, X2 FAIL, X3 FAIL

![C1b](fig1_context_vs_index.png)

Lossless bits per sentence, 1012 test sentences (core 92 in brackets):

| Coder | prompt (C1) | 8 in context | 32 in context | 128 in context | 32 + index, 256 | 32 + index, 50k | 32 + decoder retrieval |
|---|---|---|---|---|---|---|---|
| 0.5B | 51.6 [47.5] | 46.2 | 44.8 | 44.0 [41.0] | 49.9 | 53.2 | 44.6 |
| 1.5B | 51.6 [47.6] | 44.6 | 43.0 | 42.1 [39.0] | 48.2 | 51.5 | 42.7 |
| 7B | 48.2 [44.5] | 43.4 | 41.7 | 40.7 [37.9] | 47.4 | 50.6 | 41.4 |
| 14B | 49.7 [46.4] | 42.9 | 41.3 | 40.3 [37.4] | 47.0 | 50.4 | 41.1 |

- **X1 PASS.** 0.5B with 128 corpus sentences in its context costs 44.0 bits, 4.2 bits less than 7B with the
  prompt (95 % CI [−4.7, −3.7]). Free context is worth more than a 14× larger model: on every coder, 128 in-context
  sentences save 7.4 to 9.5 bits over the prompt, while going from 0.5B to 14B under the prompt saves 1.9 bits.
- **X2 FAIL, by a wide margin.** On 7B, sending the index of the best of 4 neighbours costs +5.8, +7.9 and +9.0 bits
  over `base` for codebooks of 256, 4096 and 50k (all CIs well above 0). The neighbour is informative: with its index
  not charged it saves 2.2 bits (256) and 6.6 bits (50k). But that is 27 % and 42 % of what the index costs.
  Letting the encoder fall back to `base` per sentence (one flag bit) still costs +0.5 bits on average: the index
  pays for itself on too few sentences to cover the flag. The same holds on all four coders.
- **X3 FAIL.** Decoder-side retrieval saves 0.21 bits on 7B (CI [−0.39, −0.03]): real but a fifth of the bar. The
  prefix lookup found a match for 87 % of sentences with 2 tokens and 60 % with 3, so the test was not starved of
  hits; same-prefix corpus sentences add almost nothing once 32 random ones are in context.
- **X4.** Under 128 in-context sentences the rate falls steadily with size (44.0 → 42.1 → 40.7 → 40.3); the 7B → 14B
  step is 0.5 bits. Under the bare prompt the ladder is not monotone: 14B costs 1.5 bits more than 7B. With context
  the 14B coder is the best, which suggests the prompt-only numbers mostly measure how well a model guesses the
  register of Tatoeba sentences, a thing a few examples settle.

## What it means

The gist codec's central move, spending bits on an index into a shared corpus, has no value once an LLM does the
coding. The corpus is still worth a lot, but only as free context that tells the coder what kind of text to expect:
about 8 bits per sentence, more than every model doubling from 0.5B to 14B combined. A nearest neighbour carries a
few more bits about the specific sentence, but never as many as it takes to name it.

## Caveats

- One corpus (Tatoeba English) of short, simple sentences. On longer or more domain-specific text a neighbour might
  carry more than its index costs.
- The neighbour is chosen by MiniLM similarity from the 4 nearest, as in the gist codec. A search over more
  candidates scored by the coder itself would favour the index arm, at a large encoder cost.
- Rates are ideal code lengths plus 2 bits of coder overhead, as in C1; no arithmetic coder was run end to end.
- Deterministic given the context draws; the `shotK` arms average 3 draws, the others use one fixed draw.

## Reproduce

`experiments/c1b_llm_context_codec/run.sh` with `RUN_DIR` and `HF_HOME` set. One 48 GB GPU, 1 h 51 min for the whole
ladder. `python make_figures.py <results dir>` redraws the figure from `summary.json`.
