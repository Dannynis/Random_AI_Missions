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
- **G4 (`running`, built 2026-12-30, `experiments/g4_verified_steps`, criteria W1 to W3):** the model's own verified
  traces only (all equations true, last equation = answer), as full words, as equation sentences with the sentence
  before each (about 67 % of the characters), or as equations only. Separates extraction noise from what the words carry.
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
- **H2 (`running`, built 2026-12-29, first full run ran out of memory 2026-12-30 and was resubmitted with a cap on
  sequences per batch; `experiments/h2_answer_divergence`, criteria R1 to R3):** 400 HotpotQA
  distractor questions (ten paragraphs, about 1.3k tokens); random deletion, LLMLingua-2, query-aware sentence
  extraction and random sentences at 25 / 50 / 75 % removed, plus the gold paragraphs as an oracle; 1.5B / 7B / 14B.
  Behaviour = total variation between 8 sampled answers on the compressed and the original input, against a resampling
  floor, next to greedy change, token KL and F1.

## Tier B: scale checks that settle open questions

### B1. Forward-Forward: is the loss the problem, not locality?  (`done`: `reports/2026-11-27-b1-ff-depth` — H1 FAIL, H2 PASS with plateau; B1b P1/P2 FAIL; B1c W1/W2 FAIL)
- **Origin:** PR #46 (MNIST: Hinton recipe 7.26 % error, pairwise loss 1.98 %, local cross-entropy 1.49 %, backprop
  1.85 %) and PR #60 (label-free pairwise FF 2.11 %, threshold 4.03 %). Both found locality is free and the threshold
  loss is the cost, but on MNIST **depth adds nothing** for a local learner.
- **Strong test:** CIFAR-10/100 with conv blocks; bp vs greedy local-CE vs goodness/pairwise-FF at equal arch and
  epochs, depth sweep {4,8,12}, 3 seeds. Two pre-stated questions: H1 parity (best local within 3 pp of bp on
  CIFAR-10), H2 composition (deepest-block probe beats first by ≥5 pp — does locality compose with depth on a hard
  task, unlike MNIST?). Prior work: Belilovsky et al. greedy layerwise (ICML 2019), Nøkland & Eidnes local errors.
- **Result (2026-11-27, 54 cells):** H1 FAIL — greedy local CE trails backprop by 12.5/16.4/16.7 pp on CIFAR-10 at
  depth 4/8/12 (CIFAR-100: 14.5-23.3 pp). H2 PASS as stated (+33 pp block 1 → best) but local CE **plateaus at ~block
  7** while bp keeps composing to block 10-12. FF goodness (pairwise) is far worse at conv depth (0.43-0.46 CIFAR-10,
  peaks at block 6 then degrades). The MNIST finding "locality is free" does not carry to CIFAR.
- **B1b (running):** does a stronger local objective (Belilovsky aux head `local_aux`, InfoPro-style reconstruction
  `local_rec`) close the gap and lift the plateau? Pre-stated: within 3 pp of bp at d8 CIFAR-10; block 12 beats block 6
  by ≥2 pp.
- **B1b result (2026-11-28):** P1 FAIL — the Belilovsky-style aux head (`local_aux`) reaches 0.874 at d8 CIFAR-10
  against bp 0.932 (5.8 pp gap, 3/3 seeds) and plateaus at block 4. `local_rec` diverged at the first 256-wide block in
  every seed; P2 is being re-run with a gradient-clipped variant (`local_rec_clip`).
- **B1b P2 result (2026-11-29):** FAIL — the clipped reconstruction variant gains +0.5 pp from block 6 to 12 and is
  indistinguishable from plain local CE (0.765 vs 0.766, d12 CIFAR-10).
- **B1c result (2026-11-29):** W1/W2 FAIL — at ×4 width the bp − local_aux gap is 5.3 pp on CIFAR-10 (×1: 5.8 pp) and
  widens on CIFAR-100 (7.3 → 9.3 pp), because backprop gains more from width. Closed.
- **LLM-scale sequel: covered.** arXiv 2610.04867 (NeurIPS 2026) already measures greedy local LM pretraining at
  125M-400M (K = 2/4 blocks, attention aux heads recover 22-41 % of the gap); SOLO (arXiv 2609.35440) goes to 1B+. Not
  building it unless a new angle appears.
- **Earlier note on the sequel:** greedy local learning for language-model pretraining (arXiv 2610.04867 studies the
  gap and objective design) — check that paper before building.

### B2. Differentiable logic-gate networks at depth  (`todo`)
- **Origin:** PR #56. Straight-through forward took depth-12 training from 10 % to 86.7 %.
- **Strong test:** CIFAR-10 at the published network sizes, depth 6 to 48, versus the published residual-init
  and Gumbel variants. Check prior work first (a 2025 paper may cover this).
- **Prior-work check (2026-11-27): crowded.** Residual initialisation already trains DLGNs past 6 layers (Petersen et
  al., "Convolutional DLGNs", NeurIPS 2024, arXiv 2411.04732, 86.3% CIFAR-10); a reparametrisation fixes depth with 4×
  less memory and 8.5× fewer steps ("Light DLGNs", arXiv 2510.03250); straight-through training of gates and
  connections at depth is in arXiv 2607.09399. The daily run's ST trick is covered. Keep only as a cheap replication
  check unless a new angle appears; deprioritised below B5.
- **2026-12-25 note:** the daily run `2026-12-25-difflogic-sparsity-pareto` found that a pass-through prior on the
  gate logits gives a much better accuracy / live-gate front than a narrower network on MNIST. A GPU version on
  CIFAR-10 would fit the small tier. Prior work is close: trained Top-K connection sparsity (LILogicNet,
  arXiv 2511.12340), multi-stage pruning with SAT-based equivalence (arXiv 2507.02585), and TreeLogicNet's gate
  counts. A run would have to beat those, not just a narrow net. Not built.

### B3. Mixture-of-experts routing versus dense at real scale  (`todo`)
- **Origin:** PRs #3, #20, #40, #52. Learned routers recover 24-82 % of oracle gain; self-supervised features in a
  dense model beat every router.
- **Strong test:** small transformer language model (GPT-2 small scale) with MoE layers on a multi-domain corpus,
  dense at equal compute, oracle domain routing as the ceiling.
- **Prior-work check (2026-11-27): largely covered by DEMix** (Gururangan et al., NAACL 2022, arXiv 2108.05036):
  domain-expert FFN layers versus dense at 125M-1.3B with oracle domain routing, and a learned-vs-domain routing
  comparison in its appendix A.5. A B3 run at GPT-2 scale would mostly replicate it. The daily-run angle that is still
  open is narrower: *does a dense model's own self-supervised features route better than a trained router* (the
  "features beat every router" finding) — worth a build only if that survives a read of DEMix A.5 and later
  routing-analysis papers. Deprioritised until then.
- **Prior-work check 2 (2026-12-02): the narrow angle is covered too.** c-BTM (Gururangan et al. 2023, arXiv
  2303.14177) routes experts by k-means clusters of a pretrained LM's context embeddings and compares against a
  learned top-2 MoE. A parameter-free online-k-means router matches learned routers on perplexity at 1B scale
  (arXiv 2605.12476). Dropped unless a new angle appears.

### B4. Neural cellular automata: persistence schedule  (`done`: `reports/2026-11-24-b4-nca-schedule`)
- **Origin:** PRs #28, #44, #58. Reversed re-seed schedule (2 to 8) was best on 1 seed.
- **Strong test:** 5 seeds, plus mid-switch schedule; CIFAR-10 / larger canvases. Cheap.
- **Result (30 seeds):** H1 confirmed — rising 2 -> 8 beats constant 2 on anytime accuracy 30/30 seeds (+0.019,
  CI [+0.014, +0.025]). H2 (timing not amount) not confirmed by the pre-stated 80%-of-seeds bar: 2 -> 8 beats
  equal-data const5 on only 21/30 (70%), though the mean gain is real (+0.017, CI excludes 0); const5 ties const2.
  A lower-starting wider ramp 1 -> 8 is the best arm (ties 2 -> 8, beats const2 18/20); 2 -> 12 overshoots and hurts
  persistence. The rising *shape* from a low start is what helps.

### B5. Network growth controller versus size sweep at CIFAR scale  (`todo`)
- **Origin:** nn_builder sessions, PRs #15, #32, #54. Ties a 5-size sweep at one third of the compute on toy tasks.
- **Strong test:** ResNet / small ViT width-depth growth on CIFAR-10/100, versus ASHA at equal total compute,
  3-5 controller training seeds.
- **Prior-work check (2026-12-02): crowded, weak origin.** Growing width and depth during training on CIFAR /
  ImageNet is well covered: Firefly (arXiv 2102.08574), GradMax, and function-preserving incremental growth
  (arXiv 2306.12700). On toy tasks the daily-run controller only *tied* a validation-picked static sweep (PR #15), and
  its GRPO variants were negative (PRs #32, #54). A CIFAR build would most likely replicate "static sweep + validation
  is enough". Deprioritised; not building without a sharper hypothesis.

### B6. Adversarial audio evaluation: simulated versus real channel transfer  (`todo`, manual)
- **Origin:** PR #13. Not to be run automatically; listed for the owner to drive.

### B7. Learned query policies where typicality is a poor prior  (`done`: step 1 PASS `reports/2026-11-26-b7-hard-al`; step 2 P1/P2/P3 FAIL, step 3 S1/S2 FAIL `reports/2026-11-30-b7-policy`)
- **Origin:** A2 (2026-11-24): on clean CIFAR with DINOv2 features TypiClust leaves about 0.001 AUC of headroom and no
  learned policy beats it. Typicality should fail on noisy labels (CIFAR-10N) and long-tailed pools.
- **Strong test:** the A2 pipeline on CIFAR-10N (worst label set) and a long-tailed CIFAR-100 pool, 10 seeds; policy
  meta-trained on synthetic label noise only.
- **Step 1 result (2026-11-26, precondition test):** PASS. On long-tailed CIFAR-100, Coreset beats TypiClust by +0.063
  AUC (lp, 10/10 seeds) / +0.028 (linear); on 40% symmetric noise, Margin/BADGE beat it by +0.045/+0.034 (linear,
  8/10). Under 40% *asymmetric* noise no rule clears the 0.01 bar — TypiClust holds there. So typicality is a poor
  prior exactly where coverage (long-tail) or uncertainty (symmetric noise) is the right geometry. The policy build is
  justified but its real bar is DIRECT (arXiv 2312.09196) and the ICML-2026 foundation-prior AL method, not just the
  generic rules.
- **Step 2 (running, 2026-11-29):** regime-aware GRPO policy (A2 v2 features + 4 regime features), meta-trained only
  on synthetic hard 10-way tasks from CIFAR-100 classes 0-49, vs TypiClust / Coreset / Margin / BADGE and a
  DIRECT-style baseline on the step-1 pools, ViT-B/L/g, 10 seeds, plus a no-regime-features ablation. Pre-stated
  P1-P3 in `experiments/b7_hard_al/README.md`. Missing baseline: the ICML 2026 foundation-prior method (arXiv 2606.07630).
- **Step 2 result (2026-11-30, ViT-B, 10 seeds):** P1/P2/P3 FAIL, direction closed. Linear readout, the policy vs
  TypiClust: −0.001 (long tail), +0.014 (sym, 6/10), −0.040 (asym). It trails the per-regime best fixed rule by
  0.03-0.05 everywhere. Regime features help on long tail (+0.020, 9/10) and sym noise (+0.032) but hurt on asym. The
  DIRECT-style baseline does not beat TypiClust on the long tail either. The ViT-L/g replications were cancelled.
  Remaining lever, not a learned policy: detect the regime, then apply the fixed rule.
- **Step 3 result (2026-12-02):** S1/S2 FAIL on ViT-B and ViT-L. The regime detector was calibrated on synthetic
  10-way tasks and never recognises the 100-way long tail (it calls it noise). The synthetic rule map also picks
  TypiClust where Margin wins on the ViT-L noisy pools. The oracle-regime switch gains +0.03 on the long tail
  (10/10). B7 is closed.

### B8. Exemplar selection for a memory (nearest-neighbour) classifier at scale  (`done`: `reports/2026-11-28-b8-exemplar-select` — H1 PASS, H2 FAIL)
- **Origin:** Random-Ideas PR #62 (`2026-11-27-memory-exemplar-select`). On 47-way class-incremental EMNIST with a
  frozen 93k-param encoder, k-center (k-means medoid) writes beat random by +0.062 at 20/class and +0.127 at 5/class
  (5 seeds); a readout-optimised swap selector overfits and doubles forgetting.
- **Strong test:** same protocol on class-incremental ImageNet-100 / CIFAR-100 with a frozen foundation encoder
  (DINOv2 / CLIP), budgets 1-40 per class, versus random, herding, and the pretrained-feature CIL baselines
  (prototype / RanPAC-style). Mostly feature extraction plus kNN — small tier. Check prior work on coreset selection
  for prototype/kNN CIL first.
- **Result (2026-11-28, 10 seeds, ViT-S/B/L, CIFAR-10/100):** H1 PASS — k-center beats random by +0.036 at
  20/class (CIFAR-100, ViT-B, 10/10 seeds), and the gain shrinks with encoder strength (+0.048/+0.036/+0.022). H2 FAIL —
  one class mean (NCM) beats every real-exemplar memory up to 40/class (−0.020, 0/10 seeds). k-means centroids as
  memory reach 0.885, within 0.002 of storing every image; this multi-prototype result is already published (FeNeC,
  arXiv 2503.14301). No follow-up.
- **Candidate considered 2026-12-15 (Random-Ideas PR #80): facility-location writes.** Facility location beats k-center
  by +0.013 (5/5 seeds) at 20/class on the small EMNIST encoder and ties it at 5/class. Not built. With a foundation
  encoder, B8 found that a single class mean beats every real-exemplar memory and k-means centroids nearly match storing
  everything. That leaves no headroom for a better real-exemplar selector.

### C1. An LLM as the shared codebook for sentences vs the gist codec  (`done`: `reports/2026-12-01-c1-llm-sentence-codec` — L1 PASS, L2 FAIL, L3 FAIL)
- **Origin:** Random-Ideas `sentence_expression/lossy/` (PRs #30, #48, #64). The best gist code is 20.8 digits
  (≈69 bits) per sentence at NLI 0.673 (CoLA guard, 9 numbers). It was never compared with coding the sentence under a
  large LM.
- **Strong test:** lossless LM code length (GPT-2 → Qwen2.5-7B) and a lossy paraphrase-then-code arm (7B instruct
  proposes, an NLI guard filters, the cheapest is sent) on the codec's own test set and judges. Pre-stated L1-L3 in
  `experiments/c1_llm_sentence_codec/README.md`.
- **Prior work:** LLMZip and Delétang et al. cover lossless LLM compression of long text. 2025-26 papers cover lossy
  LLM text compression. The new part is the head-to-head at equal bits with the retrieval-edit code.
- **Result (2026-12-01):** L1 PASS — Qwen2.5-7B codes the exact sentence in 44.4 bits [41.7, 47.2] vs the gist
  codec's 69.1 bits at NLI 0.673; even GPT-2 small (57.0 bits, no prompt) beats it. L2 FAIL — the cheapest guarded
  paraphrase costs 39.0 bits (NLI 0.878, usable 0.859), only 5 bits under lossless, far from 34.5. L3 FAIL — flat at
  47.5 bits from 0.5B to 3B, 44.4 at 7B (~0.8 bits per doubling); no 14B/32B follow-up. The gist-codec line is dominated.

### C1b. Once an LLM is the shared codebook, does a shared corpus still buy bits?  (`done`: `reports/2026-12-24-c1b-llm-context-codec` — X1 PASS, X2 FAIL, X3 FAIL)
- **Origin:** C1. The LLM got a one-line prompt and the gist codec's 50k-sentence corpus was thrown away; the rate
  was almost flat in model size.
- **Strong test:** lossless rate of C1's 1012 test sentences under Qwen2.5 0.5B / 1.5B / 7B / 14B with the corpus
  used three ways: random corpus sentences in the context (free), a sent index of a similar corpus sentence (charged
  log2 of the codebook size), and decoder-side retrieval from the tokens decoded so far (free).
- **Pre-stated (README):** X1: 0.5B with 128 in-context sentences ≤ 7B with the bare prompt. X2: a charged index
  beats the same context without it on 7B. X3: decoder-side retrieval gains ≥ 1 bit on 7B. X4 (descriptive): the
  ladder to 14B under context.
- **Prior work:** LLMZip (arXiv 2306.04050), Delétang et al. (arXiv 2309.10668), domain LoRA coders (arXiv
  2604.02343), Nacrith (arXiv 2602.19626), kNN-LM (arXiv 1911.00172). No test of a charged retrieval index against
  free in-context corpus samples for short sentences was found.
- **Result (2026-12-24):** X1 PASS — 0.5B with 128 in-context corpus sentences codes in 44.0 bits, 4.2 below 7B
  with the prompt; free context saves 7.4-9.5 bits on every coder, more than 0.5B → 14B. X2 FAIL — a sent index costs
  +5.8 / +7.9 / +9.0 bits (256 / 4096 / 50k codebook) on 7B; uncharged, the neighbour saves only 2.2-6.6 bits.
  X3 FAIL — decoder-side prefix retrieval saves 0.2 bits. X4: 40.7 → 40.3 bits from 7B to 14B under context; under
  the bare prompt 14B is worse than 7B. The corpus pays only as free context, never as a charged index.
- **Line:** C1 line, follow-up 1 of 3.

### C1c. Should the shared corpus live in the LLM coder's weights or in its context?  (`done` 2026-12-25: W1 PASS, W2 FAIL, W3 PASS; report `reports/2026-12-25-c1c-llm-corpus-weights`; 14B row added 2026-12-26)
- **Origin:** C1b. The corpus is worth about 8 bits per sentence as free in-context examples and nothing as a sent
  index. Both sides could instead share a coder fine-tuned on the corpus.
- **Strong test:** LoRA (rank 16, all projections) on the 50k corpus for Qwen2.5 0.5B / 1.5B / 7B (3 seeds) and 14B
  (1 seed), epoch picked on a disjoint dev slice; base and tuned coders scored under the prompt, the header alone,
  32 and 128 in-context corpus sentences on C1's 1012 test sentences.
- **Pre-stated (README):** W1: tuned + header beats base + 128 in context on 7B (CI below 0, every seed). W2: tuned +
  128 in context beats the better of the two by >= 1 bit. W3: tuning shrinks the 0.5B-7B gap. W4 descriptive.
- **Prior work:** FineZip (arXiv 2409.17141) tunes on the data it compresses; domain LoRA coders (arXiv 2604.02343).
  No head-to-head of one shared corpus in the weights against in the context across sizes was found.
- **Result:** tuned 7B + header is 2.24 bits cheaper than base 7B + 128 in context; context on top of the tuned
  coder adds nothing (+0.02); tuning shrinks the 0.5B-7B gap from 3.18 to 2.56 bits. Tuned ladder 41.1 / 39.7 / 38.5 /
  38.0 bits for 0.5B / 1.5B / 7B / 14B.
- **Line:** C1 line, follow-up 2 of 3.

### C1d. How many bits does each tenfold of shared corpus buy a tuned LLM coder?  (`done` 2026-12-26: S1 PASS, S2 FAIL, S3 PASS; report `reports/2026-12-26-c1d-llm-corpus-scaling`)
- **Origin:** C1c. A LoRA coder tuned on the 50k corpus beats 128 in-context sentences, context adds nothing on top,
  and the dev rate stops falling after one epoch. So the corpus size, not the schedule, looks like the limit.
- **Strong test:** nested shared corpora of 5k, 50k (C1c's), 500k and all ~2M filtered Tatoeba sentences. Qwen2.5
  0.5B and 7B with 3 seeds, 1.5B with 1 seed. C1c's recipe, the checkpoint picked on the dev slice.
- **Pre-stated (README):** S1: on 7B, 500k is at least 1 bit cheaper than 50k (CI, every seed). S2: the 0.5B-7B gap
  is smaller at 500k than at 50k. S3: on 7B, the full corpus is at least 0.5 bit cheaper than 500k (one seed). S4
  descriptive.
- **Prior work:** arXiv 2402.17193 fits a joint law of fine-tuning data size and model size, judged on downstream
  metrics. No sweep of a shared corpus's size against a codec's rate across model sizes was found.
- **Result (2026-12-26):** about 1.2 to 1.4 bits per sentence per tenfold of shared corpus on every coder, close to
  linear in log N from 5k to 2.0M, still falling at the full corpus (7B: 39.97 / 38.59 / 37.50 / 36.76). S1: 500k
  vs 50k on 7B −1.08 bits (CI [−1.21, −0.95]). S2: the 0.5B-7B gap stays at about 2.5 bits (−0.07, CI crosses 0).
  S3: full vs 500k −0.74 bits. Data and model size add up; data does not replace size.
- **Line:** C1 line, follow-up 3 of 3. **The line is closed** (C1, C1b, C1c, C1d); nothing more without the owner.

### D1. Learned KRR labels vs early-stopped-teacher soft labels on random real CIFAR images  (`done`: `reports/2026-12-02-d1-dd-labels` — D1 FAIL, D2 FAIL)
- **Origin:** Random-Ideas PRs #38, #50, #66. On MNIST, KRR-learned labels on 10 random real images per class beat
  full-teacher KD on an unseen MLP by +1.65 pt (IPC 10) and +8.4 pt (IPC 1). The loss and the teacher's architecture
  were ruled out as the cause.
- **Strong test:** CIFAR-10/100, IPC 10/50, ConvNet / ResNet-18 / ViT / MLP students. The baseline is an early-stopped
  expert with its epoch and T tuned on validation (Qin et al., NeurIPS 2024), plus the ½ KRR + ½ teacher mix.
  5 image sets × 2 inits. Pre-stated D1-D3 in `experiments/d1_dd_labels/README.md`.
- **Result (2026-12-02):** D1 FAIL. On CIFAR-10, KRR labels pass on 0 of 3 non-ConvNet students against the tuned
  early-stopped teacher (−0.9 to +0.6 pt). On CIFAR-100 they pass on 2 of 3 (ViT +1.5, MLP +4.6 pt, 10/10), but
  ResNet-18 trails by 3.4 pt. D2 FAIL: the mix gains +2.4 pt on the CIFAR-10 ConvNet, but trails by 0.5 pt on CIFAR-100.
  At IPC 50, KRR labels fall 7-16 pt behind on CIFAR-100 CNN/ViT students, below hard labels on the CNNs. KRR labels
  help only weak-prior students (the MLP) at low IPC. Closed.

### D1b. Does redrawing the random kernel regularise KRR label learning?  (`done` 2026-12-21: R1 PASS, R2 PASS on both datasets; report `reports/2026-12-20-d1b-krr-redraw`)
- **Origin:** D1 and Random-Ideas PR #84 (an exact, noise-free MLP-NNGP kernel gave worse labels than its
  random-feature version on MNIST, although its own KRR predictor was more accurate).
- **Strong test:** CIFAR-10/100, IPC 10, D1's images, students and training. Only the kernel sampling changes:
  fresh 2 nets per step (D1), 32 / 4 / 1 fixed pairs, and fresh 8 nets per step. 10 paired runs per cell.
- **Pre-stated (README):** R1: fresh2 beats fixed1 by ≥ 1 pt (≥ 8/10 wins) on ≥ 3 of 4 students, on both datasets.
  R2: the student-mean accuracy does not decrease from fixed1 to pool4 to pool32 to fresh2.
- **Line:** D1 line, follow-up 1 of 3.
- **Interim (2026-12-20, CIFAR-10; report `reports/2026-12-20-d1b-krr-redraw`):** R1 PASS (fresh2 − fixed1 +1.0 to
  +2.1 pt, 9-10/10 wins; 3 of 4 students clear the 1 pt bar, the ViT is at +0.99). R2 PASS (student mean 31.1 → 32.3 →
  32.5 → 32.7). R3: `fresh8` is *worse* than `fresh2` on every student (−0.5 to −1.9 pt) and no better than `fixed1`
  on ResNet-18 and the MLP, so kernel diversity alone is not the cause.
- **Final (2026-12-21, CIFAR-100):** R1 PASS on 4 of 4 students (+2.4 to +8.6 pt, all 10/10). R2 PASS (student mean
  18.9 → 22.4 → 23.6 → 23.6). `fresh8` loses on ResNet-18, ViT and MLP (−0.5 to −4.8 pt) but *wins* on the ConvNet-128
  student (+1.8 pt, 10/10), the kernel's own architecture.

### D1c. Is the per-step noise of the random-feature kernel acting as a ridge?  (`done` 2026-12-21: N1 PASS on CIFAR-10, FAIL on CIFAR-100; N2 FAIL on both; report `reports/2026-12-21-d1c-krr-noise`)
- **Origin:** D1b's R3 on CIFAR-10 and Random-Ideas PR #84: a less noisy kernel gives an equally accurate KRR
  predictor but larger labels that transfer worse.
- **Strong test:** CIFAR-10/100, IPC 10, D1's images; ConvNet, ViT and MLP students. Every arm redraws the nets each
  step: 1, 2 or 8 nets per kernel at ridge 1e-3, 8 nets at ridge 1e-2 and 1e-1, 2 nets at ridge 1e-2 (descriptive).
- **Pre-stated (README):** N1: student mean ordered fresh1 ≥ fresh2 ≥ fresh8, and fresh1 beats fresh8 by ≥ 1 pt
  (≥ 8/10 wins) on ≥ 2 of 3 students. N2: the selected ridge variant of fresh8 recovers at least half of the
  fresh2 − fresh8 gap on ≥ 2 of 3 students. Per dataset.
- **Prior work:** implicit ridge of random-feature models in regression (arXiv 2002.08404); not tested for labels
  learned through the kernel.
- **Line:** D1 line, follow-up 2 of 3.
- **Result (2026-12-21):** the reading is refuted. A 10× or 100× larger ridge makes the 8-net labels worse on every
  student (0 of 3 recover any of the gap, both datasets): the ridge sits inside the function the labels are learned
  through, and the labels grow to undo it. The noise dose holds on CIFAR-10 (1 net ≥ 2 nets > 8 nets). On CIFAR-100
  the ConvNet-128 student prefers more nets (30.3 → 32.7 → 34.5) while the ViT and MLP prefer few, so the noise level
  trades fit to the kernel's architecture against transfer. Untested: a direct penalty on label size (the one
  follow-up left on this line).

### D1d. Is label size what makes labels from a cleaner kernel transfer worse?  (`done` 2026-12-22: S1 PASS on CIFAR-10, FAIL on CIFAR-100; S2 FAIL on both; report `reports/2026-12-22-d1d-krr-size`)
- **Origin:** D1c's diagnostics: label size (mean row norm) grows with the nets per kernel and with the ridge, and
  tracks the loss on ViT and MLP students in every arm.
- **Strong test:** CIFAR-10/100, IPC 10, D1's images; ConvNet, ViT and MLP students. 8 nets per step with the labels
  held at the size of the 2-net labels while they are learned (global rescale, or per-row clip), against a plain
  rescale after learning, plain 8 nets and 2 nets.
- **Pre-stated (README):** S1: the size-controlled arm picked on the selection set recovers at least half of the
  fresh2 − fresh8 gap on ≥ 2 of 3 students, per dataset. S2 (descriptive): the same for the plain rescale.
- **Prior work:** Label Solve (arXiv 2011.00050), supervision complexity (arXiv 2301.12245); no test of a label-size
  constraint during KRR label learning was found.
- **Result (2026-12-22):** label size is a partial mediator. Holding the 8-net labels at the 2-net size during
  learning gives back 53 % (ConvNet) and 70 % (MLP) of the gap on CIFAR-10, but only 35 % (ViT) and 25 % (MLP) on
  CIFAR-100. A rescale after learning recovers nothing useful (0 of 3 on both). On the CIFAR-100 ConvNet-128
  student, where 8 nets win, size control removes most of the advantage (34.5 → 33.0).
- **Line:** D1 line, follow-up 3 of 3. **The line is closed** (4 experiments); nothing more without the owner.

### E1. Weak-label T-F sound-event segmentation on real recordings  (`done`: `reports/2026-12-05-e1-tfsed-real` — R1 FAIL, R2 FAIL, R3 not robust)
- **Origin:** TF-SED daily runs, PRs #18, #31, #47 (synthetic scenes only). An absolute-dB gate lifted GWRP(0.99) IoU
  from 0.257 to 0.517, and the ungated head was no better than a class-blind energy control. GWRP 0.9 was a hidden
  regression. The strong-label gap (0.643) survived competitive masks and self-training.
- **Strong test:** ESC-50 events mixed into ESC-50 ambient backgrounds, with exact T-F ground truth. Fold-disjoint
  splits, a 4× wider U-Net, 9 arms × 5 seeds, a class-blind energy control, and a ±12 dB gain-shift probe.
  Pre-stated R1 (gate), R2 (beats energy), R3 (decay) are in the README.
- **Prior-work check (2026-12-03):** GWRP T-F segmentation is Kong et al. TASLP 2019 (arXiv 1804.04715), evaluated
  on remixed DCASE 2018, F1 0.218, with no gate and no class-blind control. Weakly-labelled separation is covered by
  arXiv 1911.02182 (a different objective). No test of a level gate on real-event mixtures was found.
- **Result (2026-12-05, 9 arms × 5 seeds at widths 32 and 64):** R1 FAIL — the gate gains +0.025 IoU (10/10 runs),
  half the bar and a tenth of the synthetic gain, and costs 0.03 discriminative AUC. R2 FAIL — the class-blind energy
  mask scores 0.157 against 0.118 for the best weak head (0/5 seeds at both widths). R3 borderline (+0.048 / +0.052
  against a +0.05 bar). Strong labels reach 0.328. The weak models barely learn the classes (clip mAP 0.52-0.59, 24
  source recordings per class), so the test says more about the tagger than about pooling.

### E2. Weak-label T-F segmentation on a pretrained audio transformer  (`done`: `reports/2026-12-07-e2-tfsed-pretrained` — Q1 FAIL, Q2 FAIL, Q3 PASS at the bar; frozen backbone beats the energy mask, descriptive)
- **Origin:** E1. Its failure has two possible causes: weak T-F supervision does not localise real events, or the
  from-scratch tagger was too weak to know the classes.
- **Strong test:** the E1 scenes, heads and metrics on AST base (AudioSet checkpoint) with a light decoder at the
  mask resolution. Three backbone modes: fine-tuned, frozen, and the same architecture from random init. 5 arms × 5
  seeds each, with the class-blind energy control.
- **Pre-stated (README):** Q1 the best weak arm beats its energy control by ≥ +0.03 IoU; Q2 the strong-label gap
  halves (≤ 0.105); Q3 fine-tuned beats random init by ≥ +0.03. Q3 pass with Q1 fail would be the stronger negative:
  weak T-F supervision fails even when the tagger is good.
- **Prior-work check (2026-12-05):** pretrained audio transformers are scored on frame-level detection with strong
  labels (arXiv 2409.09546); weak-label separation uses pretrained taggers for anchors (arXiv 2002.02065). No study
  was found that scores weak-label T-F masks from a pretrained transformer against exact ground truth or an energy mask.
- **Result (2026-12-07, 5 arms × 5 seeds per mode):** fine-tuned: weak head 0.170 vs energy 0.185 (Q1 FAIL, 0/5),
  gap to strong 0.229 (Q2 FAIL). Fine-tuned − random init +0.031 (Q3 PASS at the bar). Clip mAP 0.71 (E1 0.56).
  Descriptive: the *frozen* backbone gives 0.234 vs energy 0.195 (+0.039, 5/5 seeds) and beats the fine-tuned head by
  +0.064 (5/5), while fine-tuning helps strong labels (+0.045). Mask mass inside ground truth: 0.73 frozen, 0.35
  fine-tuned. Pre-stated follow-up: E3.

### E3. Does fine-tuning on clip tags destroy T-F localisation?  (`done` 2026-12-08, PASS: P1-P4; report `reports/2026-12-08-e3-tfsed-locality`)
- **Origin:** E2's post-hoc frozen-vs-fine-tuned contrast.
- **Strong test:** frozen and fine-tuned on a fresh scene set (replication), plus a dose axis on the E2 scenes:
  fine-tune only the last 2 / 4 of 12 blocks, or all blocks at a 10× lower lr. `gwrp995_gate` + energy control and
  `strong`, 5 seeds each.
- **Pre-stated (README):** P1 frozen beats energy by ≥ +0.03 on fresh scenes (≥ 4/5 seeds); P2 frozen beats
  fine-tuned by ≥ +0.03 on fresh scenes; P3 IoU strictly decreasing frozen > top2 > top4 > ft; P4 lr5e6 between ft
  and frozen.
- **Prior-work check (2026-12-07):** frozen backbones with light heads are standard in weakly-supervised object
  localisation (TriLite, arXiv 2602.23120) and common as a first stage in SED (ATST-SED, arXiv 2309.08153). No
  controlled frozen-vs-fine-tuned or trainable-depth comparison for weak-label T-F masks was found.
- **If P1/P2 pass:** a second backbone (a CNN tagger such as PANNs, or an SSL audio model) to see whether the effect
  is specific to self-attention; then a larger event set.
- **Result (2026-12-08, 5 seeds):** P1 frozen − energy on fresh scenes +0.047 (5/5); P2 frozen − fine-tuned +0.071
  (5/5); P3 0.234 > 0.185 (top2) > 0.176 (top4) > 0.170 (ft); P4 lr/10 0.187. All PASS. The depth curve is a cliff:
  2 trained blocks remove most of the gain. lr/10 keeps clip mAP 0.74 (frozen 0.76, ft 0.71) but mask mass in GT
  falls to 0.38 (frozen 0.73), so the loss is not only overfitting. Fine-tuning still helps strong labels (+0.045).

### E4. Is the fine-tuning damage specific to transformers?  (`done` 2026-12-09, `experiments/e4_tfsed_cnn`)
- **Origin:** E3.
- **Strong test:** the E3 protocol on PANNs CNN14 (16 kHz AudioSet): frozen, fine-tuned, last 2 blocks, on the E2
  scenes and E3's fresh set; `gwrp995_gate` + energy control and `strong`, 5 seeds.
- **Pre-stated (README):** C1 frozen CNN beats energy ≥ +0.03 (≥ 4/5 positive); C2 frozen − ft ≥ +0.03 on the E2
  scenes; C3 the same on the fresh set.
- **Prior-work check (2026-12-08):** two-stage frozen-then-fine-tune SED recipes (ATST-SED arXiv 2309.08153; DCASE
  2024 PaSST systems) cite overfitting; no frozen-vs-fine-tuned weak-label T-F comparison across CNN and transformer.
- **Next:** if the effect holds on both, a self-supervised backbone (no tag pretraining) and a larger event set.
- **Result (2026-12-09, 5 seeds):** C1 FAIL (frozen CNN14 − energy +0.013, 5/5 positive, below the bar); C2 FAIL
  (frozen − ft −0.006, 0/5); C3 FAIL (−0.006, 0/5). Fine-tuning slightly helps the CNN on every seed, while it costs
  AST 0.064: the damage is transformer-specific. CNN14's frozen features localise worse than AST's (0.201 against
  0.234). Report `reports/2026-12-09-e4-tfsed-cnn`.

### E5. Attention or MLP: which AST sublayer carries the fine-tuning damage?  (`done` 2026-12-11, FAIL: M1-M3; report `reports/2026-12-11-e5-tfsed-sublayer`)
- **Origin:** E3 + E4.
- **Strong test:** the E3 bench on AST with only the attention sublayers (`attn`) or only the MLP sublayers (`mlp`)
  trained in all 12 blocks, on the E2 scenes and E3's fresh set, 5 seeds; anchors frozen / ft from E2 and E3.
- **Pre-stated (README):** M1 mlp − ft ≥ +0.03 (≥ 4/5); M2 mlp − attn ≥ +0.03 (≥ 4/5) on the E2 scenes; M3 M2 on
  the fresh set.
- **Prior-work check (2026-12-09):** attention-only fine-tuning suffices for ViT classification (arXiv 2203.09795);
  attention transfer (arXiv 2411.09702); no attention-vs-MLP fine-tuning comparison for weakly supervised
  localisation found.
- **Result (2026-12-11, 5 seeds):** M1 FAIL (mlp − ft −0.005, 2/5); M2 FAIL (mlp − attn −0.008, 0/5); M3 FAIL
  (−0.013, 0/5). Both sublayer-only modes lose almost all of the frozen locality (frozen − attn +0.060, frozen − mlp
  +0.069; mass in GT 0.73 → 0.35 for every trained mode). The simple token-mixing explanation is wrong: any
  movement of the residual stream breaks locality. Report `reports/2026-12-11-e5-tfsed-sublayer`.

### E6. Does any small adaptation keep frozen AST's weak-label locality?  (`done` 2026-12-12, FAIL: no mode safe and useful; report `reports/2026-12-12-e6-tfsed-peft`)
- **Origin:** E3 + E5.
- **Strong test:** the E3 bench on AST with four low-movement adaptations: LayerNorm-only, bias-only (BitFit),
  LoRA r=8 on query/value, and LP-FT (15 epochs with the backbone frozen, then 15 epochs of full fine-tuning). Each
  runs on the E2 scenes and E3's fresh set, 5 seeds.
- **Pre-stated (README):** per mode, S1 safe: frozen − mode ≤ 0.02 on average (≤ 0.02 on ≥ 4/5 seeds) on both sets;
  S2 useful: strong-label IoU − frozen ≥ +0.02 (run mean). Headline: any mode that meets S1 and S2 is a safe adaptation.
- **Prior-work check (2026-12-11):** LP-FT (Kumar et al., arXiv 2202.10054) reduces feature distortion under
  fine-tuning; SED systems on frozen-then-fine-tuned transformers (ATST-SED arXiv 2309.08153, DCASE 2024
  CP-JKU arXiv 2408.00791) cite overfitting; task-aware adapters for PaSST (Interspeech 2023). No comparison of
  PEFT modes for weak-label T-F localisation was found.
- **Interim (2026-12-11, 6 of 8 strong configs):** BitFit safe on both sets (frozen − bias −0.001 / +0.005) but its
  strong-label gain is +0.015 (S2 fails). LoRA (+0.051) and LP-FT (+0.057 / +0.062) are not safe. LayerNorm-only is
  still running.
- **Result (2026-12-12):** S1 PASS for `ln` (−0.002 / +0.002) and `bias` (−0.001 / +0.005); S1 FAIL for `lora`
  (+0.051 / +0.056) and `lpft` (+0.057 / +0.062). S2: ln +0.013, bias +0.015 (FAIL); lora +0.024, lpft +0.047. No mode
  is both. LP-FT ends where full fine-tuning ends.

### E7. Learning-rate dose of BitFit and LoRA  (`done` 2026-12-13: D1 FAIL, D2 damage tracks movement; `experiments/e7_tfsed_peft_dose`, report `reports/2026-12-13-e8-tfsed-anchor`)
- **Origin:** E6 interim. BitFit keeps locality but moves too little; LoRA with only ~0.3 M weights breaks it.
- **Strong test:** BitFit at lr 3e-3 and 1e-2 (both scene sets), and E6's LoRA at lr 5e-5 (offset 0), 5 seeds.
- **Pre-stated (README):** D1 PASS if a higher-lr BitFit meets E6's S1 and S2. D2: frozen − lora5e5 ≤ 0.02 means
  the damage tracks movement; ≥ 0.04 means q/v adaptation damages locality even at a small lr.
- **Prior-work check (2026-12-11):** no BitFit-vs-LoRA lr comparison for feature distortion or localisation found;
  a CLIP forgetting study (arXiv 2402.09613) finds the reverse ordering for forgetting.
- **D2 (2026-12-12): safe, damage tracks movement.** frozen − lora5e5 = −0.002 (per seed −0.003, +0.004, −0.007,
  −0.006, −0.001); strong gain +0.012. BitFit 3e-3: safe on both sets (+0.005 / +0.013), strong +0.016 (S2 fails).
  D1 waits for `bias1e2@0` (re-run after an out-of-memory failure); at offset 100 bias1e2 is safe (+0.011).
- **D1 (2026-12-13): FAIL.** BitFit 1e-2 is safe (+0.008 / +0.011) but its strong gain is +0.014 (3e-3: +0.016).

### E8. Anchored full fine-tuning: L2-SP and feature distillation  (`done` 2026-12-13: A FAIL, M FAIL; `experiments/e8_tfsed_anchor`, report `reports/2026-12-13-e8-tfsed-anchor`)
- **Origin:** E6 + E7. Damage tracks movement, yet every low-movement mode gains ≤ +0.016 strong IoU.
- **Strong test:** full fine-tuning at lr 5e-5 with an L2-SP anchor (α = 1e-3, 1e-2, 1e-1, 1) or feature distillation to
  the frozen token grid (β = 1, 10), both scene sets, 5 seeds; backbone movement recorded per run.
- **Pre-stated (README):** A PASS if any mode meets E6's S1 and S2. M PASS if, under L2-SP, the weak IoU is ordered
  sp0 ≥ sp1 ≥ sp2 ≥ sp3 ≥ ft and the movement is ordered sp0 < … < sp3. F (feature vs weight anchor) descriptive.
- **Prior-work check (2026-12-12):** L2-SP (arXiv 1802.01483); feature distillation in fine-tuning (arXiv
  2205.14141). Neither tests weak-label localisation.
- **Result (2026-12-13):** A FAIL: L2-SP α = 1 / 0.1 are safe (frozen − mode −0.008 / −0.017) with strong gain
  +0.002 / +0.008; α = 0.01 / 0.001 lose 0.032 / 0.055. Distillation (β = 1, 10) loses 0.057 / 0.023 and gains nothing on
  strong labels. M FAIL: movement is monotone in α, weak IoU is not (α = 0.1 > α = 1). F: the weight anchor beats the
  feature anchor. Unexpected: α = 0.1 beats frozen by +0.014 to +0.017 on all three scene sets (5/5 seeds each),
  clip mAP +0.03. Post hoc; confirmed in E9.

### E9. A mild L2-SP anchor improves weak-label T-F localisation  (`done` 2026-12-14: W1 PASS, W2 PASS; report `reports/2026-12-14-e9-tfsed-mild-anchor`)
- **Origin:** E8's post-hoc finding: L2-SP α = 0.1 is above frozen on 15/15 seed × scene-set pairs.
- **Strong test:** α = 0.1 on a new scene set (offset 300); α = 0.03 and 0.3 to locate the peak; replication on a
  second AST checkpoint with a 16 × 16 patch stride (coarser token grid), frozen vs α = 0.1, two scene sets; 5 seeds.
- **Pre-stated (README):** W1 PASS if sp1 − frozen ≥ +0.01 weak IoU (mean, and > 0 on ≥ 4/5 seeds) at offset 300.
  W2 PASS if the same holds on the second checkpoint at offsets 0 and 100. P (peak location) descriptive.
- **Result (2026-12-14):** W1 PASS (+0.014 / +0.013 on sets 300 / 400, 5/5 seeds each; the re-run seed came in at
  +0.016 on 2026-12-17). W2 PASS on AST 16-16 (+0.010, at the bar, and +0.011). α = 0.1 beats frozen on 40/40 seed × set pairs over both
  checkpoints. P: the same dose curve on both checkpoints. It is flat and positive for α = 0.1 to 1, with a cliff between
  0.03 and 0.01 (movement about 2 to 3e-3). Strong-label gain stays ≤ +0.015 at every safe α.
- **Next:** replicate on a non-AST audio transformer and on real strongly labelled recordings (E10).

### E10. Does the mild-anchor result replicate on a non-AST transformer (AudioMAE)?  (`done` 2026-12-17: R0 PASS, R1 FAIL, R2 FAIL; report `reports/2026-12-17-e10-tfsed-mae-anchor`)
- **Origin:** E9 (W1, W2 PASS on two AST checkpoints that share one training recipe).
- **Strong test:** AudioMAE ViT-B/16 (masked-autoencoder pretraining, fine-tuned on AudioSet-20k): frozen, unanchored ft,
  L2-SP α ∈ {1, 0.3, 0.1, 0.03, 0.01}; scene sets 0, 100 (200 descriptive); 5 seeds.
- **Pre-stated (README):** R0 frozen − ft ≥ 0.03; R1 α = 0.1 − frozen ≥ +0.01 (> 0 on ≥ 4/5 seeds) on sets 0 and 100;
  R2 the best α in {1, 0.3, 0.1} picked on set 0 meets the same bar on set 100.
- **Result (2026-12-17):** R0 PASS (unanchored ft loses 0.069, as on AST). R1 FAIL (α = 0.1: −0.003 / −0.002) and
  R2 FAIL (α = 1: −0.001): no anchor beats frozen AudioMAE, and weak IoU falls steadily as the anchor loosens, even at
  movements where AST gains. Clip mAP still rises (0.80 → 0.81). The positive anchor result is specific to the AST
  recipe; the fragility and the movement-dose relation generalise.

### E12. Does anchored fine-tuning help localisation on a self-supervised AudioMAE (no label training)?  (`done` 2026-12-19: K1 PASS, K2 PASS; report `reports/2026-12-19-e12-tfsed-mae-ssl`)
- **Origin:** E10. The anchor gain seen on AST is absent on label-fine-tuned AudioMAE. Post-hoc reading: that grid is
  already as class-selective as clip tags can make it. E12 tests the reading on the same architecture before any label
  training.
- **Strong test:** self-supervised AudioMAE ViT-B/16: frozen, unanchored ft, L2-SP α ∈ {1, 0.3, 0.1, 0.03, 0.01};
  scene sets 0 and 100 (200 descriptive); 5 seeds.
- **Pre-stated (README):** best α picked on set 0. K1: it beats frozen by ≥ +0.01 weak IoU on set 100 (> 0 on ≥ 4/5
  seeds). K2: it beats unanchored ft by the same bar.
- **Result:** α = 0.03 was selected on set 0 (+0.010). On set 100 it beats frozen by +0.012 (5/5 seeds) and unanchored
  ft by +0.063 (5/5). Every α in {1, ..., 0.01} beats frozen. Against movement the curve lies on the AST curves. The
  best anchored model (0.227) still trails the frozen label-fine-tuned AudioMAE (0.245).

### E13. Does anchored fine-tuning help localisation on AST before any audio training (ImageNet DeiT init)?  (`todo`, on hold: the weak-label line is closed pending the owner; built and smoke-tested 2026-12-18, `experiments/e13_tfsed_ast_deit`)
- **Origin:** E9 and E10. Is the E9 anchor gain a property of the AST architecture and recipe, or of its AudioSet-trained
  token grid? It is the AST counterpart of E12.
- **Strong test:** the E9 AST architecture initialised from ImageNet DeiT-B/16-384 as in the AST paper, with no audio
  training. Arms: frozen, unanchored ft, L2-SP α ∈ {1, 0.3, 0.1, 0.03, 0.01}. Scene sets 0 and 100 (200 descriptive),
  5 seeds.
- **Pre-stated (README):** the best α is picked on set 0. J1: it beats frozen by ≥ +0.01 weak IoU on set 100 (> 0 on
  ≥ 4/5 seeds). J2: it beats unanchored ft by the same bar.

## Tier C: cheap sweeps
- Seeds and ablations for any Tier A/B experiment.
- B4 in full.
- Dataset-distillation label ablations (PRs #38, #50) on CIFAR-10.

### E11. Does the mild anchor improve weak-label event localisation on real recordings (DESED)?  (`todo`, built and smoke-tested `experiments/e11_tfsed_desed`; waits on the DESED audio)
- **Why:** E3 to E10 score on mixed ESC-50 scenes. DESED has real domestic recordings with clip tags (weak set) and
  human onset/offset labels (validation set), so it tests the E9 result on real data, on the time axis only.
- **Criteria (draft):** T0 frozen − ft ≥ +0.03 PSDS1; T1 L2-SP α = 0.1 − frozen ≥ +0.02 PSDS1, > 0 on ≥ 4/5 seeds.
- **Next:** build the clip-length and time-only scoring changes in the bench, fetch the data on the workstation, and
  validate at tiny scale.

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
