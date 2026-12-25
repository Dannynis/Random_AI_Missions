# C1d: how many bits does each tenfold of shared corpus buy a tuned LLM coder?

Follow-up to C1c (`experiments/c1c_llm_corpus_weights`). C1 line, follow-up 3 of 3, the line's last experiment.

## Hypothesis

C1c's partial results (0.5B, 1.5B and 7B, all three seeds) showed three things:

- A LoRA fine-tune on the shared 50k-sentence corpus codes a held-out sentence about 2.3 bits cheaper than 128
  in-context corpus sentences on Qwen2.5-7B (38.5 against 40.8 bits).
- Context adds nothing on top of the tuned coder (at most 0.1 bit).
- The dev code length is lowest after the first or second epoch and rises after that.

So the 50k sentences, not the training schedule, seem to limit what the weights can carry. Both sides of the codec can
share far more text than 50k sentences. The filtered English Tatoeba export has about 2M usable sentences. C1d asks:

1. How fast does the tuned coder's rate fall with the size of the shared corpus (bits per tenfold)?
2. Does more shared data close the model-size ladder, so that a tuned 0.5B approaches a tuned 7B?
3. Is the curve still falling at the full 2M?

## Arms

Coders: Qwen2.5 base 0.5B and 7B (3 fine-tuning seeds each), 1.5B (1 seed, descriptive). The corpora are nested
prefixes of one ordering: N = 5k, 50k, 500k and all usable sentences (about 2M). The first 50k are exactly C1b's and
C1c's corpus. The rest follow in the same fixed shuffle. A sentence is dropped if it equals a test or dev sentence, or
an earlier corpus sentence, after lowercasing and removing punctuation.

Training is C1c's recipe: LoRA rank 16 (alpha 32) on all attention and MLP projections, sequences of the header plus
32 corpus sentences, loss on every token, AdamW lr 2e-4, batch 8 sequences, warm-up then cosine. The training length
is min(3N, max(N, 500k)) sentences seen: 3 epochs for 5k and 50k, 1 epoch for 500k and the full corpus. Dev code length
(C1c's 1000 dev sentences under the header) is checked 10 times per run, and the best checkpoint is kept. The checks
also make the run resumable.

Scoring: each tuned coder codes C1's 1012 test sentences under the header context. Each base coder is scored under
the header and under 128 in-context corpus sentences, as references. Rates are lossless code lengths of
`sentence + newline` plus 2 bits of coder overhead, as in C1 to C1c. Tuned rates are averaged over seeds per sentence,
and CIs are paired bootstrap over sentences.

## Pre-stated criteria (written before any C1d run; 1012-sentence test set)

- **S1 (more shared data keeps paying):** on 7B, tuned + header at N = 500k is at least 1 bit cheaper than at
  N = 50k. The CI is below 0, and every 500k seed is cheaper than the 50k mean.
- **S2 (data closes the ladder):** the 0.5B − 7B gap under tuned + header is smaller at N = 500k than at N = 50k
  (paired CI of the difference of gaps below 0).
- **S3 (no saturation at the top):** on 7B, the full corpus is at least 0.5 bit cheaper than N = 500k, CI below 0.
  This rests on one fine-tuning seed, so it is the weakest claim. C1c's seeds differed by under 0.1 bit.
- **S4 (descriptive):** rate against log N for every model, the fitted bits per tenfold, the selected checkpoints
  and the base references.
- Expected before the run: S1 PASS, S2 FAIL (the 7B coder should gain at least as much from data as 0.5B), S3
  uncertain.

## Prior work (searched 2026-12-25)

- Zhang et al., "When Scaling Meets LLM Finetuning" (arXiv 2402.17193) fit a joint law of fine-tuning data size and
  model size for LoRA and prompt tuning, judged by downstream metrics. Their law predicts that the model size matters
  more than more fine-tuning data, which is the S2 question measured here in bits.
- FineZip (arXiv 2409.17141) and domain LoRA coders (arXiv 2604.02343) tune LLM compressors on the data or the domain.
  Neither sweeps the size of a shared, disjoint corpus.
- No measurement of a codec's per-sentence rate against the size of a shared corpus in the weights, across model
  sizes, was found.

## Compute

Fine-tuning 7B needs about 15 GB for the frozen weights plus activations and optimizer state, so one 48 GB GPU. The
7B runs see about 4M training sentences in total, and the whole plan is an estimated 8 to 12 h on one GPU.
`./run.sh tiny` (0.5B, corpora of 512 and 2048 sentences, 24 test sentences) fits an 11 GB GPU.

## Reproduce

`./run.sh` with `RUN_DIR` and `HF_HOME` set. Results: `$RUN_DIR/out/summary.json`.
