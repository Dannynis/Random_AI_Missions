# C1c: the shared corpus belongs in the LLM coder's weights; context adds nothing once it is there

**2026-12-25** · experiment `experiments/c1c_llm_corpus_weights` · origin: C1b (`reports/2026-12-24-c1b-llm-context-codec`) ·
C1 line, follow-up 2 of 3

Status: **final.** W1 to W3 were settled on the complete 0.5B, 1.5B and 7B arms (3 fine-tuning seeds each). The
descriptive 14B tuned arm (1 seed) first ran out of GPU memory in its last scoring step; it was resumed with a smaller
scoring batch and finished on 2026-12-26. Its row is added below. No criterion depends on it.

## Question

C1b found that the gist codec's 50k-sentence shared corpus is worth about 8 bits per sentence to an LLM coder as free
in-context examples, and nothing as a charged index. Both sides could also share the corpus through the weights: each
fine-tunes the same coder on it once, in advance, and the adapter becomes part of the shared codebook. C1c compares
the two routes at every model size, alone and together.

- Coders: Qwen2.5 base 0.5B, 1.5B, 7B (3 LoRA seeds each) and 14B (1 seed).
- LoRA: rank 16 on all attention and MLP projections, trained on the corpus packed as the header plus 32 sentences
  per sequence, 3 epochs. The epoch is picked on 1000 disjoint dev sentences.
- Contexts: C1's one-line prompt, the header alone, and the header plus 32 or 128 corpus sentences.
- Test set: C1's 1012 held-out sentences. Rates are lossless bits per sentence including 2 bits of coder overhead.
  Tuned rates are averaged over seeds per sentence, and CIs are paired bootstrap over sentences.

## Pre-stated criteria (from the experiment README, written before the run)

- **W1:** on 7B, tuned + header is cheaper than base + 128 in context (CI below 0, every seed).
- **W2:** on 7B, tuned + 128 in context is at least 1 bit cheaper than the better of those two (CI below 0).
- **W3:** the 0.5B − 7B gap under tuned + header is smaller than under base + 128 in context (CI below 0).
- **W4 (descriptive):** the ladder including 14B, adapter sizes, selected epochs, the prompt context under tuning.
- Expected before the run: W1 PASS, W2 FAIL, W3 uncertain.

## Verdict: W1 PASS, W2 FAIL, W3 PASS

![C1c](fig1_weights_vs_context.png)

Lossless bits per sentence, 1012 test sentences:

| Coder | base, prompt | base, header | base, 128 in context | tuned, prompt | tuned, header | tuned, 128 in context |
|---|---|---|---|---|---|---|
| 0.5B | 51.6 | 53.5 | 44.0 | 41.1 | 41.1 | 41.0 |
| 1.5B | 51.6 | 51.6 | 42.1 | 39.7 | 39.7 | 39.6 |
| 7B | 48.2 | 48.9 | 40.8 | 38.5 | 38.5 | 38.5 |
| 14B | 49.7 | 50.5 | 40.3 | 38.1 | 38.0 | 38.0 |

- **W1 PASS.** Tuned 7B with the header alone costs 2.24 bits less than base 7B with 128 in-context sentences
  (CI [−2.52, −1.97]). All three seeds are cheaper on their own (38.5 bits each). The weights win at every size:
  −2.86 bits on 0.5B and −2.46 on 1.5B.
- **W2 FAIL.** On the tuned 7B coder, 128 in-context sentences change the rate by +0.02 bits (CI [−0.03, +0.07]).
  On 0.5B and 1.5B they save 0.06 and 0.05 bits. Once the corpus is in the weights, showing it again in the context
  carries nothing.
- **W3 PASS.** Tuning shrinks the 0.5B − 7B gap from 3.18 bits (base + 128 in context) to 2.56 bits (tuned + header).
  The difference is −0.62 bits, CI [−0.81, −0.45]. The ladder flattens, but a tuned 0.5B is still 2.6 bits behind a
  tuned 7B.
- **W4 (so far):**
  - The selected epoch is 2 of 3 for 0.5B and 1.5B and 1 of 3 for 7B, in every seed (panel b). The third epoch
    always makes the dev rate worse, by up to 1.5 bits on 7B. 50k sentences is a small training set for a 7B adapter.
  - Tuning on the corpus format also fixes C1's prompt context: tuned + prompt is within 0.02 bits of tuned + header,
    a gain of 9.7 to 11.9 bits over the base coder under the prompt.
  - Adapter sizes: 8.8 M (0.5B), 18.5 M (1.5B) and 40.4 M (7B) parameters. The corpus itself is about 2 MB of text.
  - Seeds agree to within 0.1 bit at every size.
  - Tuned 14B (1 seed, added 2026-12-26): 38.04 bits with the header, 0.47 bits below tuned 7B and 2.26 bits below
    base 14B with 128 in context (CI [−2.54, −2.00]). Context on top changes it by −0.004 bits. Its best epoch is 1 of
    3, as on 7B, and its adapter has 68.8 M parameters. The tuned ladder is 41.1 → 39.7 → 38.5 → 38.0 bits from 0.5B
    to 14B.

## What it means

- For an LLM sentence codec with a shared corpus, the corpus is best spent on fine-tuning the coder. That beats the
  best context use C1b found, at every size, and makes the context step unnecessary, which also saves the cost of a
  long context at coding time.
- The gain from the weights over the context (2.2 to 2.9 bits) is smaller than the gain from the context over the bare
  prompt (7 to 9.5 bits). Most of what the corpus teaches is the register and format of the sentences, which 128
  examples already show. The extra comes from facts about the distribution that only many examples carry.
- The dev curves suggest the weights could hold more than 50k sentences can teach. That is the question of C1d
  (`experiments/c1d_llm_corpus_scaling`), which trains on nested shared corpora from 5k to 2M sentences.

## Caveats

- This is the same distribution: the corpus, dev and test sentences all come from one shuffle of Tatoeba. A shared
  corpus from another source would help less, by either route.
- The adapter is a far larger codebook to distribute than the corpus (40 M parameters against 2 MB of text). As in
  C1b, neither is charged per sentence. The comparison is about which makes a sentence cheaper.
- One LoRA recipe was tried (rank 16, lr 2e-4, one batch size). A tuned recipe could widen the gap in W1, and would
  not change W2.

## Reproduce

`experiments/c1c_llm_corpus_weights/run.sh` with `RUN_DIR` and `HF_HOME` set. The figure:
`python make_figures.py ../../results/c1c_llm_corpus_weights 1555246` from this folder (the final summary, all four
sizes). The earlier interim summary was made by the experiment's own `collect` step on the 0.5B, 1.5B and 7B arms.
