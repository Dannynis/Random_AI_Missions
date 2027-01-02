# Hypothesis backlog

Ranked by paper potential times how much large-scale compute changes the answer.
Origin links point at the Random-Ideas daily PRs. Status: `todo`, `running`, `done`, `dropped`.

## Tier A: paper candidates

### A1. Over-the-air audio watermarking against published neural watermarks  (`done`, pass: `reports/2026-11-24-a1-ota-watermark`; stress / real-set seeds 1-4 / DeAR still extending)
- **Origin:** Random-Ideas PRs #19, #33, #45, #57. Learned code + soft-Viterbi convolutional code + blind sync + CRC took
  simulated over-the-air message success from 0.025 to ~0.8 (16 bits in 8 s), on small models and 2-3 seeds.
- **Why scale matters:** needs a full-size encoder/decoder trained on real speech and music (LibriSpeech, FMA, MUSDB)
  through a realistic differentiable channel (measured room impulse responses, loudspeaker/microphone responses,
  noise, resampling, clock drift, MP3/Opus), and head-to-head baselines.
- **Strong test:** AudioSeal and WavMark (public checkpoints) versus our system under the same channel set, at matched
  audibility (PESQ / ViSQOL / SI-SNR), 16 and 32 bit payloads, 5 seeds. Report message success at <= 1 % false alarm,
  bit error rate, and detection AUC, per channel.
- **Pass:** ours beats both baselines on re-recorded (speaker to microphone) channels by a clear margin at equal audibility.
- **Link-code follow-up (done 2026-12-04, R1/R2 FAIL):** Random-Ideas PR #67's K=9 rate-1/4 code (+0.03-0.04 on the
  small model) ties the repeated K=7 code on the 5 full-size models (0.997-1.000 on every air channel at PESQ 4.0;
  −0.003 on `ota_noisy` 8 s). The full-size model has no link-layer headroom at that point.
- **Spectral reallocation in training (done 2026-12-04, P1 FAIL):**
  - Training the water-filling curve in does not beat applying it post hoc (0.79 vs 0.93 at PESQ 4.5).
  - Removing the LSD bound collapses decoding at matched PESQ.
  - The post-hoc curve is the recommended form. Its audibility at equal PESQ still needs a listening test, which
    needs the owner.
- **Next after the simulated run (needs the owner's hardware):** play the 300 test streams of one seed through a real
  loudspeaker and record them with a phone / laptop microphone in two rooms; rerun the same receivers on the recordings.
- **Candidate follow-up considered 2026-12-06: robustness to neural-codec resynthesis (EnCodec / DAC / SNAC).**
  Not built: crowded. Neural codecs are the known weak point of AudioSeal and WavMark even when trained with them
  (arXiv 2505.19663). Latent-space marks robust to resynthesis (Latent-Mark, arXiv 2603.05310; DeltaMark, arXiv
  2609.25830), cross-codec training with frozen codecs made differentiable (arXiv 2611.04716), and a codec-internal
  probe that finds no transfer from 24 kHz to 16 kHz EnCodec (arXiv 2607.21132) cover it. The only open part is the
  joint chain (play-and-record, then a neural codec), which is a narrow extension of the Opus follow-up above.
  Revisit only if the owner wants A1 pushed toward a paper on that combination.

### A2. Learned query policies for cold-start active learning, beyond MNIST  (`done`, negative: `reports/2026-11-24-a2-al-policy`)
- **Origin:** GAL sessions and PRs #16, #36. A 15-feature MLP policy trained with group-relative RL beat BALD and
  TypiClust-style warmup on 10/10 seeds on MNIST and transferred to Fashion-MNIST.
- **Why scale matters:** CIFAR-10/100 and ImageNet-100 with a self-supervised backbone (DINOv2 features) and a
  semi-supervised learner need thousands of short training runs for policy training and evaluation.
- **Strong test:** pool-based policy versus Random, Entropy, BADGE, Coreset, TypiClust and ProbCover under the same
  semi-supervised learner; policy meta-trained on one dataset and tested on others; real noisy labels (CIFAR-10N);
  10 seeds; budgets 10 to 1000 labels.
- **Pass:** policy trained on dataset A beats the best hand-made rule on datasets B and C in label-efficiency AUC.

### A3. LLM-generated network weights with a real LLM  (`done`, fail: `reports/2026-11-24-a3-llm-weights`; 7B generator 0.668 vs its scaffold 0.687)
- **Origin:** PRs #14, #34 and the `llm_weights` project. All runs used a CPU stand-in for Qwen; a fitted ridge
  scaffold matched logistic regression and the generator hurt.
- **Why scale matters:** the actual hypothesis (an LLM conditioned on a dataset description emits useful weights)
  was never tested with an LLM. Needs Qwen2.5 / Llama-3 class models (7B and larger) with LoRA.
- **Strong test:** LoRA-tuned LLM emitting weight deltas for tabular tasks from an SCM prior, versus TabPFN,
  logistic regression, the fitted scaffold, and in-context prompting of the same LLM. Held-out real datasets (OpenML-CC18).
- **Pass:** generator beats the scaffold and in-context baseline on held-out real datasets.
- **Candidate considered 2026-12-20: open-weight LLMs writing network weights directly ("weight-space programming").**
  Not built: crowded and already negative for open weights. WeightBench (arXiv 2611.18553) scores the one open-weight
  model at 0.000 on its write track against 0.83 for the best closed model. A replication (arXiv 2611.21449) has
  a 27B open model averaging under 5 on three MinAtar games against about 450 for the best closed model. A local
  7B to 32B ladder would repeat that floor. Revisit only if the owner wants it for their own work on this topic.

### G. Compressed reasoning language: how far can an LLM's reasoning be compressed?  (`running`, owner line 2026-12-26; survey `reports/2026-12-27-g0-reasoning-compression-survey`)
- **Question:** the model reasons in its own compact language (symbolic notation, a trained shorthand, a learned
  discrete code, or continuous latents) in place of natural-language chain of thought. Measure reasoning tokens and
  bits against accuracy (the rate-accuracy frontier) at 1.5B to 14B on maths, logic and multi-hop sets.
- **Survey (57 papers, 2022 to 2026-12):** prompted notations hold within about 3 points at about 40 % of the CoT tokens
  on 7B and larger models but lose 8 to 25 points at 1.5 to 3B; below 10 % of the tokens only latent methods remain, at
  a cost of 13 points or more. No paper compares all four families on the same models across sizes, and none reports
  bits.
- **G1 (`done` 2026-12-28, 3B added 2026-12-29; report `reports/2026-12-28-g1-prompted-notations`): N1 FAIL,
  N2 not applicable, N3 PASS.** Prompted notations at about a fifth of CoT's tokens cost 27.4 / 24.9 / 10.1 points on
  GSM8K (1.5B / 7B / 14B; 27.7 at 3B). "Be concise" keeps 14B within 0.1 points at 47 % of the tokens. Notation tokens carry far
  fewer bits than prose (14B `eqs`: 16 % of the tokens, 4 % of the bits). On StrategyQA the triple notation beats CoT
  at 7B and 14B, where CoT barely beats no reasoning.
- **G2 (`done` 2026-12-30, report `reports/2026-12-29-g2-notation-sft`): T1 PASS, T2 FAIL, T3 FAIL.** At equal data,
  LoRA fine-tuning on bare gold equations is as accurate as on gold word rationales at every size (+0.2 to +1.0
  points) at 35 to 37 % of the reasoning tokens. It beats the best prompted notation by 7 to 9 points up to 7B, but not
  at 14B (83.1 against 83.8). Both SFT arms sit 11 to 21 points below the base model's prompted CoT: the gold
  rationales, not the notation, are the bottleneck.
- **G3 (`done` 2026-12-30, report `reports/2026-12-30-g3-selfdistill-notation`): U1 PASS, U2 FAIL, U3 FAIL.** Fine-tuning
  on the model's own correct CoT keeps prompted accuracy at 3B and 7B (−1.3, −1.1). The same traces reduced to their
  equations lose 19 to 30 points and are worse than the gold equations; the rule-based extraction is noisy (14 % of
  items hold a false equation, 20 % miss the last step).
- **G4 (`done` 2026-12-31, report `reports/2026-12-31-g4-verified-steps`): W1 FAIL, W2 FAIL, W3 PASS.** On verified
  own traces only, equations beat G3's unfiltered equations by just 2 to 4 points (7B 75.1, equal to gold equations).
  Equation sentences keep 6 to 11 points less than full words (7B: 91.0 words, 84.6 sentences, 75.1 equations).
  Extraction noise is small; the words carry computation. No rule-built text format beats prompted "be concise".
- **G5 (`done` 2027-01-01, report `reports/2027-01-01-g5-budget-shorthand`): S1 FAIL, S2 FAIL, S3 FAIL.** A 7B model
  asked to rewrite verified own CoT under a 40 % or 20 % character budget writes equations with short labels at about
  10 % of the characters under both budgets (identical on about 60 % of items). Fine-tuned on that, 7B reaches 78.1 %
  at 36 tokens, against 90.8 for the words, 75.1 for bare equations and 83.5 for prompted concise at 62 tokens.
  Across G1 to G5, every text format below about 60 tokens costs 10 to 17 points at 3B and 7B.
- **G6 (`running`, built 2027-01-01, `experiments/g6_latent_codi`; first run collapsed, being fixed 2027-01-02):**
  latent reasoning as the token floor. CODI-style
  self-distillation (6 continuous thoughts, distilled at the answer token from an equation-CoT teacher in the same
  LoRA model) on 40k GSM8k-Aug items at 1.5B / 3B / 7B, against equation-CoT SFT and answer-only SFT on the same items,
  3 seeds. Criteria L1 to L3: does hidden-state reasoning cross the wall that every text format hits between 30 and
  60 tokens? The first run's `codi` arm collapsed (2 % on GSM8K at 1.5B and 3B, below answer-only at 16 / 19 %;
  equation SFT 55.0 / 66.6 %): once the learning rate reached its peak, the teacher's loss rose from 0.5 to about 3,
  while the distillation term fell to about 0. Three learning-rate and distillation-weight settings are being tested
  at 1.5B before the rerun. The 7B `eqs` and `direct` arms are running.
- **Next arms:** learned discrete code with a length penalty, continuous latents as the token floor.

### H. Input compression at equal effect  (`running`, owner line 2026-12-26; survey `reports/2026-12-27-h0-input-compression-survey`)
- **Question:** compress, reorder or rephrase an input (including tokenizer-aware word swaps) so the model reads fewer
  tokens but behaves the same: same answer, and a small divergence between output distributions, not only accuracy.
- **Survey (53 papers):** compressors from 2x to 500x are mature (LLMLingua family, RL compressors, soft tokens,
  text as image), but nearly all are scored by task accuracy. Output-distribution divergence on the original and
  compressed input is rare, and tokenizer-aware synonym substitution was not found.
- **H1 (`done` 2026-12-28, report `reports/2026-12-28-h1-input-equivalence`): Q1 FAIL, Q2 FAIL, Q3 FAIL.** On short
  inputs, LLMLingua-2 is the smallest perturbation at 10 to 20 % savings (88.5 % same answers and KL 0.027 at 19 %
  savings on 14B). The 7B rewriter ignores the budget (about 38 % savings at every target) and keeps 76 to 79 % of
  answers. A same-length paraphrase already changes 10 to 15 % of answers. Tokenizer-aware substitution saves only 0 to
  1 %. Token-level KL over the reference response and same-answer rate rank the methods differently, so neither alone
  scores a compressor.
- **H2 (`done` 2027-01-01, report `reports/2026-12-31-h2-answer-divergence`): R1 FAIL, R2 FAIL (narrowly), R3 FAIL.**
  On 400 HotpotQA distractor inputs (about 1.3k tokens), no compressor reaches the resampling floor even at 25 %
  removed, at 1.5B, 7B or 14B. At 14B, query-aware extraction at 50 % has answer TV 0.209 (floor 0.035) and keeps
  79.5 % of greedy answers. It beats LLMLingua-2 clearly at 1.5B and 7B, but at 14B the CIs overlap (0.209 against 0.270).
  Its advantage shrinks with size. Token KL ranks conditions as answer TV does (tau 0.77 to 0.85). The gold-paragraph
  oracle changes 27 to 47 % of answers while raising F1: behaviour and accuracy diverge.
- **H3 (`done` 2027-01-02, report `reports/2027-01-02-h3-presentation-vs-content`): V1 PASS, V2 PASS, V3 FAIL,
  V4 FAIL.** Shuffling the ten paragraphs, with nothing removed, shifts the answer distribution by TV 0.24 (7B) and 0.19
  (14B), as much as lexical extraction at 50 %. Order-preserving reranker sentence extraction is the best compressor
  at every budget (50 %: TV 0.18 / 0.17). At 25 to 50 % removed it shifts behaviour *less* than a reorder, but no
  condition reaches the resampling floor. LongLLMLingua (1.5B scorer) is worse than LLMLingua-2. The resampling floor
  is the wrong bar for "equal effect"; the model's sensitivity to harmless presentation changes must be part of it.
- **H4 (`todo`, next):** an order-marginal reference. Pool answers over several paragraph orders of the original and
  of each compressed input, and test whether reranker extraction at 25 / 50 % stays within the original's own
  across-order spread.

### F1. Does label fine-tuning erase token-level evidence localisation in a 1-8B LLM, and does a mild L2-SP anchor keep it?  (`running`: approved by the owner 2026-12-26 as a new line; not built yet, after G and H)
- **Origin:** the weak-label sound-event line (E3, E9, E12): fine-tuning on clip tags destroyed time-frequency
  localisation, and a mild L2-SP anchor gave part of it back on two of three backbones. F1 asks the same question in
  text, where models of about 1 B parameters and more are the norm.
- **Sketch:** Qwen2.5 1.5B / 7B fine-tuned for document-level labels on a dataset with human evidence spans
  (for example ERASER-style rationales), full fine-tuning against LoRA against full fine-tuning with a mild L2-SP
  anchor at matched accuracy; localisation read with a fixed attribution method against the spans, 3 seeds.
  Qualifies for the strong GPUs by model size (7B full fine-tuning does not fit in 11 GB).
- **Prior work (searched 2026-12-23):** explanation drift during fine-tuning is tracked in arXiv 2601.11625, and
  explanation-regularised training is evaluated in ER-Test (arXiv 2205.12542) and arXiv 2407.16693. No test of a
  plain parameter anchor (L2-SP) as a way to keep attributions was found.
- **Why not built:** it carries a result from a closed line into a new modality, so whether it counts as a new line
  is the owner's call.
