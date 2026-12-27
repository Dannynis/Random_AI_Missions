# H1: input compression at equal effect, scored by behaviour equivalence

First experiment of line H. Prior work and the gap are in `reports/2026-12-27-h0-input-compression-survey`: prompt
compressors are mature, but nearly all are scored by task accuracy against gold answers. Whether the model *behaves
the same* on the compressed input (same answer, and a close output distribution) is rarely measured, and
tokenizer-aware rewording was not found.

## Question
At a given token saving, which kind of input compression keeps the model's behaviour closest to its behaviour on the
original input, and how large is that divergence compared with an edit that should change nothing (a same-length
paraphrase)?

## Protocol
- **Target models:** Qwen2.5-Instruct 1.5B, 7B and 14B (one shared tokenizer, so savings are measured once).
- **Inputs:** 400 GSM8K test questions (the whole question is compressed) and 300 ProntoQA problems (the facts and rules
  are compressed; the final question is kept verbatim).
- **Compressors:**
  - `randdel`: random word deletion at 10 / 20 / 35 % (the floor).
  - `lingua2`: LLMLingua-2 (public XLM-R large checkpoint) at rate 0.9 / 0.8 / 0.65, keeping newlines, `?`, `.`, `$`, `%`.
  - `rewrite`: Qwen2.5-7B-Instruct rewrites the text to at most 90 / 80 / 65 % of its tokens, keeping every fact,
    number, name and the question (up to 3 tries with a tighter budget; the shortest output is kept).
  - `tokswap`: tokenizer-aware substitution with no length target: phrase and number-word rules and same-synset
    WordNet lemmas, each applied only where it removes target-tokenizer tokens in context.
  - `null`: a same-length paraphrase by the same rewriter: the noise floor of a meaning-preserving edit.
- **Behaviour readouts, per item and model:** the greedy chain-of-thought answer on the original input is the
  reference. On the compressed input we record (a) whether the parsed answer is the same; (b) the mean KL(p_orig ‖
  p_comp) of the next-token distributions over the first 256 tokens of the reference response, teacher-forced under
  both inputs, and the KL at its first token; (c) accuracy against gold, for comparison with prior work.
- **Statistics:** bootstrap 95 % CIs over items. The compressors are deterministic, so items are the unit of variance;
  the three sizes are three replications of the ranking.

## Pre-stated criteria (written before any full run)
- **Q1 (meaning-preserving rewriting beats deletion at equal savings):** on GSM8K at 7B and at 14B, `rewrite` at the 20 %
  target achieves a mean saving of at least 15 %, keeps the same answer on at least 95 % of items, and has a mean KL at
  most half of `lingua2`'s at the 20 % target, with non-overlapping CIs.
- **Q2 (tokenizer-aware substitution is a smaller perturbation than a paraphrase):** at all three sizes, `tokswap` saves
  at least 3 % of tokens on average and has a lower mean KL than `null` on both tasks.
- **Q3 (the ranking transfers across sizes):** at the 20 % target, the KL ordering `rewrite` < `lingua2` < `randdel` holds
  on GSM8K at all three sizes.
- **Reported either way:** the full savings-against-KL and savings-against-same-answer curves per task and size;
  whether accuracy hides divergence (items where accuracy is unchanged but the answer differs from the reference).

## Expected
Q1 likely PASS (deletion of words breaks numerals and relations in short maths problems). Q2 uncertain: the savings of
pure substitution on short, plain text may be below 3 %. Q3 likely PASS.

## Known limits of this first run
Inputs are short (GSM8K, ProntoQA). Long-context QA, where compressors are usually applied, is the obvious next set.
The rewriter is a 7B model, which is also one of the target models.

## Tiny test (2026-12-27, 6 items per task, 1.5B as both rewriter and target)
The whole pipeline ran end to end (all 11 conditions, reference responses, KL, collection). Two problems were found in
the `rewrite` arm and fixed before the full run. First, the 1.5B rewriter sometimes solved the GSM8K problem in place
of compressing it ("James runs 120 miles a week.", with the question gone). Second, it ignored the token budget, so all
three targets gave the same output. The rewrite prompt now says not to solve or answer the problem. A rewrite that
drops the question mark of an input that has one is rejected and retried (3 attempts for every arm, including `null`).
If no attempt is valid, the item keeps its original text, and the run counts these fallbacks. The full run uses the 7B
rewriter, and savings are always reported as measured, not as targeted. `tokswap` saved 2 % on GSM8K and 0 % on
ProntoQA at this size, so Q2's 3 % bar may fail.

## Compute
Inference only: one 48 GB GPU, about 6 to 9 h for the three sizes. Qualifies for the strong GPUs by model size (7B and
14B target models, a 7B rewriter).

## Files
- `h1_bench.py`: data, the five compressors, evaluation with divergence, collection.
- `run.sh [tiny] [sizes]`: resumable driver. Output: `out/metrics.json`, `out/summary.md`.
