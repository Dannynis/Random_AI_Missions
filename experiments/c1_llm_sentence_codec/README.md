# C1. An LLM as the shared codebook for sentences, against the gist retrieve-and-edit codec

**Origin.** The Random-Ideas `sentence_expression/lossy/` line (PRs #30, #48, #64). There, a sentence is written as a
short integer code: an index into a shared 50k-sentence Tatoeba corpus plus a few word edits, protected by a GPT-2 or
CoLA guard. The best point so far (PR #64, CoLA guard, 9 numbers) uses 20.8 digits per sentence and reaches NLI
bidirectional entailment 0.673, CoLA 0.611 and a "usable" share of 0.457 on 92 test sentences. None of those runs
compared against the obvious large-model alternative: share a language model instead of a corpus, and code the sentence
under it.

**Question.** At equal rate (bits per sentence), how does the gist codec compare with
1. **lossless** arithmetic coding of the exact sentence under a pretrained causal LM (GPT-2 to Qwen2.5-7B), and
2. a **lossy** "paraphrase, then code" arm: an instruction-tuned LLM (Qwen2.5-3B-Instruct) proposes paraphrases, the encoder sends the
   cheapest one (under the coding LM) that an encoder-side NLI guard accepts, and the decoder needs only the LM?

## Protocol (`c1_bench.py`, `run.sh`)

- **Data.** Tatoeba English, with the same filters, shuffle (seed 0), 50k-sentence split and held-out rule as the gist
  codec (`retrieve_edit.load_corpus`). The core set is the codec's 92 sentences: its 12 README sentences plus the first
  80 held-out ones. The Tatoeba export changes over time, so the core set can differ in a few sentences from PR #64.
  A larger set of 1012 sentences (12 + the first 1000 held-out) is reported too.
- **Lossless rate.** `-Σ log2 p(token | start, context)` over the sentence plus a newline terminator, plus 2 bits of
  arithmetic-coder overhead. Two shared contexts: the bare document-start token (`bos`), and a fixed one-line prompt
  (`prompt`). The prompt is part of the codebook, like the gist codec's corpus. Models: GPT-2 (124M), GPT-2 medium (355M),
  Qwen2.5 0.5B / 1.5B / 3B / 7B base.
- **Gist rate.** Digits × log2(10) from the PR #64 results. This ignores the delimiters the integer code also needs,
  so it favours the gist codec.
- **Lossy arm.** Qwen2.5-3B-Instruct samples 24 candidates per sentence (8 "paraphrase, keep the full meaning", 8
  "rewrite as simply and briefly as possible", 8 "the gist in as few words as possible"; T = 0.9, top-p 0.95). Candidates plus the original are coded under
  Qwen2.5-7B with the `prompt` context, and also under Qwen2.5-1.5B to see the coder-size effect.
  - The encoder-side guard is `cross-encoder/nli-roberta-base` bidirectional entailment. It is never a judge.
  - Two operating modes. **τ mode:** send the cheapest candidate with guard ≥ τ (τ ∈ {0.5, …, 0.95}); the original
    always qualifies, so the rate is never above lossless. **Budget mode:** at a bit budget B, send the candidate with
    the highest guard score that fits.
- **Judges** (the same as the gist-codec reports): `cross-encoder/nli-deberta-v3-base` bidirectional entailment (mean
  of both directions), `textattack/roberta-base-CoLA` P(acceptable), mpnet cosine, and usable = NLI > 0.5 and CoLA > 0.5.
  An exact copy counts as NLI 1.
- **Statistics.** Everything is deterministic given the seeds, so there are no training seeds. CIs are bootstrap over
  sentences (2000 resamples). Generation is seeded once. Each step is checkpointed as one JSON, so a preempted job
  resumes where it stopped.

## Pre-stated criteria (core 92 sentences)

- **L1 (lossless dominates the gist codec's best point):** Qwen2.5-7B lossless mean rate (best of the two contexts,
  with overhead) ≤ 69 bits, the gist CoLA-guard 9-number rate. If it holds, the gist codec is dominated: an exact copy
  at no more bits than a code that keeps NLI 0.673.
- **L2 (lossy beats the gist codec by 2× in rate):** some τ point of the 7B lossy arm has mean judge NLI ≥ 0.673 and
  usable ≥ 0.457 at ≤ 34.5 bits (half the gist rate).
- **L3 (scale):** within the Qwen2.5 ladder, the lossless rate falls monotonically from 0.5B to 7B. Report the gain
  per doubling of parameters, to say whether 14B / 32B are worth a follow-up.
- Report every negative: if L1 fails, give the gap. If the lossy arm only reaches the gist rate at lower NLI, say so.

## Prior work

- LLM arithmetic coding is a known lossless compressor: LLMZip (Valmeekam et al., 2023, arXiv 2306.04050) and
  "Language Modeling Is Compression" (Delétang et al., ICLR 2024, arXiv 2309.10668). Both measure long texts in bits
  per character, not single short sentences against a structured code.
- Lossy text compression with LLMs: an error-bounded predictive-coding scheme with a masked LM decoder (arXiv
  2510.22207); strategic deletion with LLM reconstruction (AACL 2026, arXiv 2605.29000); a 2026 study of LLM lossy
  compression rates (arXiv 2604.02343). None of these compares with a retrieval-and-edit sentence code, and none
  uses paraphrase-then-code with a separate guard and judge.
- So the general idea is not new. What this run adds is the head-to-head at equal bits on the gist codec's own test set
  and judges, which decides whether that research line should continue.

## Compute

One 48 GB GPU, a few hours: LM scoring of about 1000 sentences per model, plus about 24k sampled paraphrases from a 3B
instruct model. The paraphraser is 3B rather than 7B to stay within the disk budget for model weights.
