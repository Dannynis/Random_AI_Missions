# C1c: should a shared corpus live in the LLM coder's weights or in its context?

Follow-up to C1b (`reports/2026-12-24-c1b-llm-context-codec`). C1 line, follow-up 2 of 3.

## Hypothesis

C1b found that the gist codec's 50k-sentence shared corpus is worth about 8 bits per sentence to an LLM coder as free
in-context examples (128 random corpus sentences), and nothing as a charged index. Encoder and decoder could just as
well share the corpus through the weights: both sides fine-tune the same coder on it once, in advance, and the
adapter is then part of the shared codebook like the corpus itself. C1c asks:

1. Do the weights carry the corpus better than the context, at every model size?
2. Do the two add up, or is context redundant once the coder is tuned?
3. Does tuning flatten the model-size ladder (a tuned 0.5B close to a tuned 7B)?

## Arms

Coders: Qwen2.5 base 0.5B, 1.5B, 7B (3 fine-tuning seeds each) and 14B (1 seed, descriptive). For each coder, base
and tuned, four contexts:

| Context | What it is |
|---|---|
| `prompt` | C1's one-line prompt |
| `header` | C1b's header line only, no examples |
| `shot32` | header + C1b's first 32-sentence draw |
| `shot128` | header + C1b's first 128-sentence draw |

Tuning: LoRA rank 16 (alpha 32) on all attention and MLP projections, the base weights frozen. Training text is the
50k corpus packed as the header plus 32 random corpus sentences per sequence, loss on every token, AdamW lr 2e-4 with
a cosine schedule, batch 8 sequences, 3 epochs. The epoch is picked by the code length of 1000 dev sentences under the
header context. The dev sentences come from the same Tatoeba shuffle after the corpus and are in neither the corpus
nor the test set. Only the selected adapter is kept.

Rates are lossless code lengths of `sentence + newline` in bits plus 2 bits of coder overhead, as in C1 and C1b, on
C1's 1012 test sentences (no test sentence is in the corpus). Tuned rates are averaged over seeds per sentence, and
CIs are paired bootstrap over sentences.

## Pre-stated criteria (written before any C1c run; 1012-sentence set, Qwen2.5-7B unless stated)

- **W1 (weights beat context):** tuned + `header` is cheaper than base + `shot128`. The 95 % CI of the paired
  difference is below 0, and every seed is cheaper on its own.
- **W2 (they add up):** tuned + `shot128` is at least 1 bit cheaper than the better of tuned + `header` and base +
  `shot128`, with the CI below 0.
- **W3 (tuning flattens the ladder):** the 0.5B − 7B gap under tuned + `header` is smaller than the 0.5B − 7B gap
  under base + `shot128` (paired CI of the difference of gaps below 0).
- **W4 (descriptive):** every arm along the ladder including 14B, the adapter size, the selected epochs, and whether
  tuning on the corpus format also helps C1's `prompt` context.
- Expected before the run: W1 PASS, W2 FAIL, W3 uncertain. With 600k in-domain tokens of training, the weights
  should hold more about the corpus than 128 examples can show, and what context adds after that should be small.

## Accounting

The shared-codebook cost differs between the two routes, and the report states both: the corpus is about 2 MB of
text, while a rank-16 adapter is about 9 M (0.5B) to 69 M (14B) parameters. Neither is charged per sentence, as in
C1b. The question is which one makes a sentence cheaper, not which one is cheaper to distribute.

## Prior work (searched 2026-12-24)

- FineZip (arXiv 2409.17141) LoRA-tunes an LLM on the very data it compresses ("online" memorisation) and charges
  the adapter. Here the coder is tuned on a disjoint shared corpus and tested on held-out sentences.
- Domain LoRA coders (arXiv 2604.02343) improve LLM arithmetic coding of LLM-generated text about 2× with
  domain-fitted adapters.
- "Language Modeling Is Compression" (arXiv 2309.10668) frames in-context learning as the compression mechanism.
- No head-to-head of the same shared corpus in the weights against in the context, across model sizes, on short
  held-out sentences was found.

## Compute

The 7B and 14B fine-tunes need about 15 and 30 GB of GPU memory for the frozen weights alone, plus activations, so
the full run takes one 48 GB GPU. An estimated 3 to 5 h in total. `./run.sh tiny` (0.5B, 2048 training sentences,
1 epoch, 24 test sentences) fits an 11 GB GPU.

## Reproduce

`./run.sh` with `RUN_DIR` and `HF_HOME` set (`C1C_LMS`, `C1C_SEEDS` override). Results: `$RUN_DIR/out/summary.json`.
