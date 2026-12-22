# C1b: once the shared codebook is an LLM, does a shared corpus still buy bits?

Follow-up to C1 (`experiments/c1_llm_sentence_codec`, report `reports/2026-12-01-c1-llm-sentence-codec`). C1 line,
follow-up 1 of 3.

## Hypothesis

The gist codec of the Random-Ideas `sentence_expression/lossy/` line shares a 50k-sentence corpus between encoder and
decoder and sends an index into it plus edits. C1 showed that sharing a language model instead dominates it: Qwen2.5-7B
codes the exact sentence in 44 bits against 69 bits for the gist code's approximation. C1 also found the rate almost
flat in model size (47.5 bits from 0.5B to 3B, 44.4 at 7B).

C1 gave the LLM a one-line prompt and nothing else. The corpus was thrown away. The open question is whether the two
codebooks add up, and how:

1. **Free context.** Both sides hold the corpus, so corpus sentences can sit in the LLM's context at no cost in
   bits. Does that substitute for model size?
2. **Charged index (the gist codec's own idea).** The encoder sends the index of a similar corpus sentence, and the
   LLM codes the sentence given that neighbour. The index costs log2(codebook size) bits. Does it pay for itself?
3. **Free retrieval at the decoder.** After the first few tokens are decoded, the decoder can look up corpus
   sentences that start the same way and add them to the context. No bits are sent for this.

## Arms

All arms report the lossless code length of `sentence + newline` in bits, plus 2 bits of arithmetic-coder overhead,
as in C1. Coders: Qwen2.5 base 0.5B, 1.5B, 7B and 14B (one shared tokenizer).

| Arm | Context | Side information |
|---|---|---|
| `prompt` (C1) | C1's one-line prompt | none |
| `shotK`, K = 8, 32, 128 | a header and K random corpus sentences; mean of 3 draws | none |
| `base` | the first 32-sentence draw; reference for the two arms below | none |
| `nnB`, B = 8, 12, all | `base` plus one neighbour from a codebook of the first 2^B corpus sentences (all = 50k). The encoder scores the 4 nearest by MiniLM cosine and sends the cheapest. | log2(codebook size) bits |
| `nnB_opt` | per sentence, the cheaper of `base` and `nnB` | 1 flag bit, plus the index when used |
| `nnB_free` | as `nnB` without charging the index (ceiling, descriptive) | not charged |
| `prefT`, T = 2, 3 | the first T tokens are coded under `base`; the rest under `base` plus up to 8 corpus sentences that start with those T tokens | none |

The retriever is `all-MiniLM-L6-v2`, the one the gist codec uses.

## Protocol

Tatoeba English with C1's filters, shuffle and split: the 50k-sentence corpus, and C1's test set of 1012 held-out
sentences (12 README sentences plus 1000 held-out ones; no test sentence is in the corpus). The core subset is the
gist codec's 92 sentences. Everything is deterministic given the seeds of the context draws, so there are no training
seeds. CIs are bootstrap over sentences (2000 resamples) on paired per-sentence differences.

## Pre-stated criteria (written before any C1b run; 1012-sentence set)

- **X1 (context substitutes for parameters):** Qwen2.5-0.5B with `shot128` costs no more than Qwen2.5-7B with
  `prompt`: the 95 % CI of the paired difference has its upper end ≤ 0.
- **X2 (the index pays for itself):** on Qwen2.5-7B, for at least one codebook size, `nnB` (index charged) is cheaper
  than `base`, with the Bonferroni-corrected CI (three codebooks) below 0.
- **X3 (free retrieval helps):** on Qwen2.5-7B, `pref3` is at least 1 bit cheaper than `base`, with the 95 % CI
  below 0.
- **X4 (descriptive, scale):** the rate along the ladder 0.5B → 14B under `shot128` and under `prompt`, and the
  7B → 14B step. C1 judged a 14B run not worth it under the bare prompt; this checks the same with context.
- Expected before the run: X1 PASS, X2 FAIL, X3 uncertain. X2 failing would mean that the gist codec's central move,
  spending bits on a corpus index, has no value once an LLM does the coding. `nnB_opt` and `nnB_free` say how far
  it is from paying.

## Prior work

- Lossless LLM coding of text: LLMZip (arXiv 2306.04050); "Language Modeling Is Compression" (arXiv 2309.10668),
  which notes that in-context conditioning drives offline compression of long streams.
- Domain adaptation of the coder: LoRA adapters fitted to a domain improve LLM arithmetic coding by about 2× on
  LLM-generated text (arXiv 2604.02343). That changes the weights; here the weights are fixed and the corpus enters
  through the context or through a sent index.
- Mixing an LLM with online n-gram predictors (Nacrith, arXiv 2602.19626) adapts to the stream being compressed,
  not to a shared corpus.
- kNN-LM (arXiv 1911.00172) retrieves by the hidden state of the prefix to improve perplexity on long documents.
- No test was found of a charged retrieval index against free in-context corpus samples for single short sentences,
  nor of decoder-side prefix retrieval in a compressor. Searched 2026-12-22.

## Compute

The 7B and 14B coders need 15 and 30 GB of GPU memory for the weights alone, so the full run takes one 48 GB GPU.
About 12 M tokens of scoring per model, a few hours in total. `./run.sh tiny` is a pipeline check with the 0.5B
coder, 24 sentences and reduced arms; it fits an 11 GB GPU.

## Reproduce

`./run.sh` with `RUN_DIR` and `HF_HOME` set (`C1B_LMS` overrides the ladder). Results: `$RUN_DIR/out/summary.json`.
