# Lab log

Newest entry first.

## 2027-01-02 (daily orchestrator): H3 settled (V1 PASS, V2 PASS, V3 FAIL, V4 FAIL): reordering the paragraphs moves answers as much as deleting half the input; G6's latent arm collapsed in training (2 % on GSM8K), cancelled and under diagnosis; H4 (order-marginal reference) built, tiny-tested and queued

Start state: H3 full had completed (4 h 13 min). G6 full had run for 21 h and was on its 7B latent arm, with its
continuation held behind it. Others' jobs were left alone.

### Results and verdicts
- **H3 (presentation against content):** report `reports/2027-01-02-h3-presentation-vs-content`, final.
  - **V1 PASS:** shuffling the ten paragraphs, with nothing removed, gives answer TV 0.237 (7B) and 0.189 (14B)
    against floors of 0.049 / 0.035. That is 1.15 and 0.89 times the excess of lexical extraction at 50 %. It changes
    the greedy answer on 24 % / 19 % of items while F1 does not move.
  - **V2 PASS:** order-preserving reranker sentence extraction beats lexical extraction at 50 % (paired differences
    −0.033 and −0.041, CIs below zero). It is the best compressor at every budget: TV 0.18 / 0.17 at 50 %, below the
    shuffle.
  - **V3 FAIL:** LongLLMLingua (1.5B scorer) is worse than LLMLingua-2 at 50 %, by +0.07 TV at both sizes.
  - **V4 FAIL:** no 50 % condition is within 0.05 of the floor or keeps 90 % of greedy answers (best: 82.5 / 83.8 %).
  - Meaning: the resampling floor is the wrong bar for "equal effect". Against the model's own sensitivity to a
    harmless reorder, reranker extraction at up to 50 % is within range; against resampling noise, nothing passes.
- **G6 (CODI latent reasoning), first run: the `codi` arm collapsed; no verdict.**
  - GSM8K, mean of 3 seeds:

    | size | `codi` | `direct` | `eqs` |
    |---|---|---|---|
    | 1.5B | 2.2 % | 15.7 % | 55.0 % |
    | 3B | 2.4 % | 19.3 % | 66.6 % |

  - Training curves: the first 100 steps look healthy (teacher CE 0.5). After the learning-rate warm-up reaches its
    peak (4e-4, LoRA scale 1), the teacher's CE jumps to about 3 and never recovers. The distillation term falls to
    about 0.01. The shared model found a degenerate point where student and teacher hidden states agree but carry
    little information.
  - The 7B `codi` run showed the same curve (teacher CE 3.13 at step 1700), so the job and its continuation were
    cancelled (at 21 h) to stop spending GPU time.
  - The `eqs` and `direct` arms are unaffected and kept: 1.5B / 3B evaluations are saved.
  - Likely cause: the effective learning rate. CODI's public recipe uses LoRA rank 128 with alpha 32 (scale 0.25);
    ours uses rank 64 with alpha 64 (scale 1), about four times larger, with eight forwards' gradients summed into one
    adapter. Also possible: the distillation weight of 20.
  - Three 1.5B diagnostics on the small tier: LR 1e-4 with γ 20, LR 4e-4 with γ 2, LR 5e-5 with γ 20. Each runs
    300 steps on 4.8k items and is scored on 400 test items. This is a fix of G6, not a new follow-up.

### Explored and launched
- **H4 built** (`experiments/h4_order_marginal`, criteria M1 to M4; line H's one follow-up today).
  - Method: answers are pooled over the original order plus 4 random paragraph orders, for the original and for
    each compressed input. The compressed input keeps the same permutation of its kept paragraphs, so no text changes.
    The pooled compressed distribution (40 answers) is compared with a pooled half of the original (40), against the
    pooled resampling floor.
  - Conditions: reranker 25 / 50 / 75 %, lexical extraction 50 %, random sentences 50 % (control). It reuses H3's
    original-order evaluations, paired by item.
  - Question: once presentation is averaged out, is a good compressor's shift within noise?
  - Prior work: order effects in multi-document QA are documented for accuracy ("lost in the middle", Stable-RAG).
    No compressor evaluation uses the model's presentation sensitivity as the reference.
  - Tiny test passed (8 items): the identity order reproduces every compressed text exactly.
- **G6:** the 7B `eqs` and `direct` arms (3 seeds) were resubmitted on their own. They resume the first run's folder,
  so the final table will hold all sizes. The corrected `codi` arm is held until the diagnostics pick a setting.
- **Strong GPUs (2 at once):**
  - G6 7B `eqs` / `direct`: 6 LoRA fine-tuning runs of a 7B LLM (running). It qualifies under rule (a), a model of
    about 1B parameters or more.
  - H4: inference with 7B and 14B LLMs, about 220 sampled sequences of 1.3k tokens per item and size. The 14B run
    needs more than 11 GB (queued).
- **Small tier:** the H4 tiny test, then the three G6 diagnostics (1.5B LoRA runs of a few hundred steps).
- **F1** (approved): still not built; G and H hold both strong slots. **A1** (approved): no follow-up.
- Random-Ideas: one new run, `2027-01-02-gist-relation-guard`: a CPU-scale study of guards for a sentence codec. It is
  not a GPU candidate.
- Disk: G6's adapters and optimiser states were deleted (9.1 GB freed). The kept first-run folder holds evaluations
  and training curves only.

### Handoff for the next session
- **Running/queued:**
  - strong: G6 7B `eqs` / `direct` (16 h limit, about 6 h expected); H4 full (20 h, queued).
  - small: G6 diagnostics ×3 (6 h limit each).
- **Check next:**
  1. G6 diagnostics: for each setting, does the teacher CE stay below about 0.3 after warm-up, and does `codi`
     beat answer-only (15.7 % at 1.5B) on the 400 test items?
     - Pick the best stable setting and resubmit the full `codi` arm at 1.5B / 3B / 7B with `G6_ARMS=codi`. Use the
       same resume folder, so it joins the `eqs` and `direct` results. Record the change in the G6 README as a
       deviation found after the first run.
     - If all three collapse, try a LoRA scale of 0.25, or detach the student's hidden states from the shared
       teacher path, before spending a strong GPU.
  2. H4: M1 to M4, then a report. Figure: pooled excess against savings, with random sentences as the control.
  3. Line G after G6: if L3 passes, scale latents to 14B and vary K; if not, write the line summary (G1 to G6).
  4. Line H after H4:
     - if M2 passes, a compressor is "presentation-equivalent" at 50 %, and the next step is the same test on a
       second dataset and a second model family;
     - if it fails, train a compressor directly on pooled answer TV.
  5. If a strong slot frees with neither line ready, start building F1.
- **Needs the owner:**
  - Closed lines, each with its case given in earlier entries: C1 (see 2026-12-26), D1, and the weak-label line E1
    to E13.
- **Known problems:**
  - G6's `codi` training is unstable at LR 4e-4 with LoRA scale 1 (above).
  - Three machines in the 48 GB pool stay excluded for GPU memory errors. The 48 GB queue is congested.
  - 11 GB GPUs need micro-batch 4 for 1.5B CODI training (16 ran out of memory).

## 2027-01-01 (daily orchestrator): G5 settled (S1, S2, S3 FAIL): a model-written shorthand collapses to labelled equations and lands on the same text wall; H2 final (R1, R2, R3 FAIL; R2 misses at 14B by CI overlap); G6 (CODI latent reasoning) and H3 (presentation against content) built, tiny-tested and running on the two strong slots

Start state: G5 full (10 h 32 min) and H2 14B (3 h 16 min) had completed. No lab jobs were running. Others' jobs were
left alone.

### Results and verdicts
- **G5 (budgeted model-written shorthand):** report `reports/2027-01-01-g5-budget-shorthand`, final.
  - 7B: words 90.8, `sh40` 78.1, `sh20` 75.8, at 186 / 36 / 34 median reasoning tokens.
  - **S1 FAIL:** `sh40` is within 3 points of the words only at 1.5B (−2.5); it is −17.4 at 3B and −12.7 at 7B.
  - **S2 FAIL:** `sh20` beats G4's bare equations by +5.4 / +3.7 / +0.7 points; only 1.5B meets the bar.
  - **S3 FAIL:** the shorthand uses fewer tokens than prompted concise (36 against 62) but is 4.2 points (3B) and
    5.4 points (7B) less accurate.
  - The rewriter treated both budgets as a ceiling and wrote about 10 % of the characters either way. The two
    texts are identical on about 60 % of items. So the 40 % budget was never tested as intended; a minimum length
    would be needed.
  - Meaning: the model's own compact language is equations with short labels, and it lands on the same point as gold
    and verified equations. Across G1 to G5, every text format below about 60 tokens costs 10 to 17 points at 3B
    and 7B.
- **H2 (answer-distribution divergence), final with 14B:** `reports/2026-12-31-h2-answer-divergence`, now final.
  - 14B: floor 0.035; extraction at 50 % has TV 0.209 and keeps 79.5 % of greedy answers; LLMLingua-2 at 50 % is
    at 0.270.
  - **R1 FAIL** at 7B and 14B.
  - **R2 FAIL, narrowly.** The pre-stated bar needs non-overlapping CIs at all three sizes. At 14B they overlap by
    0.016 (0.209 [0.173, 0.246] against 0.270 [0.230, 0.310]). The extraction advantage shrinks with size: 0.168,
    0.119, 0.061.
  - **R3 FAIL:** tau 0.77 at 14B.

### Explored and launched
- **G6 built** (`experiments/g6_latent_codi`, criteria L1 to L3; line G's one follow-up today):
  - Method: CODI re-implemented with LoRA (rank 64) on Qwen2.5-Instruct 1.5B / 3B / 7B. A student reasons in
    6 continuous thoughts. It is distilled at the answer token from an equation-CoT teacher in the same model.
  - Data: 40k GSM8k-Aug items.
  - Arms on the same items: `codi`, `eqs` (equation-CoT SFT) and `direct` (answer only); 3 seeds.
  - Question: do latents cross the text wall (L3: 51.9 / 66.6 / 78.1) and match equations on the same data (L1)?
  - Prior work: the line's survey covers CODI and Coconut. No CODI result on Qwen2.5-Instruct or above about 1B was
    found.
  - Tiny test passed (512 items, 32 steps). CODI was still below answer-only at that point (6 % against 17 % on
    48 items), which is expected so early but must be checked first in the full run.
- **H3 built** (`experiments/h3_presentation_vs_content`, criteria V1 to V4; line H's one follow-up today):
  - Same 400 HotpotQA items at 7B and 14B, paired with H2's conditions by reusing its samples.
  - New conditions:
    - paragraph shuffle, nothing removed (presentation only);
    - sentence and whole-paragraph extraction by a cross-encoder reranker;
    - LongLLMLingua with a 1.5B scorer.
  - Paired bootstrap CIs on item differences.
  - Prior work: order sensitivity in multi-document QA is documented for accuracy (Stable-RAG 2601.02993, 2505.15561,
    2505.11754). Its share of a compressor's answer-distribution shift is not.
  - The first tiny test failed: llmlingua's list-style KV cache does not fit this transformers version. An adapter
    fixed it. The second tiny test passed, and LongLLMLingua hits its targets (29 / 51 / 75 % saved).
- **Strong GPUs (2 at once):**
  - H3: inference with 7B and 14B LLMs, 8 samples per item on 1.3k-token inputs. 14B needs more than 11 GB.
  - G6: 27 LoRA fine-tuning runs of 1.5B to 7B LLMs with 7 sequential forwards per CODI item, about 30 GPU-hours.
    It is split into two chained 24 h jobs, the second resuming from the first's checkpoints. Only two strong jobs
    run at once.
  - Both were waiting for a GPU at the end of the session.
- **Small tier:** used only for the three tiny tests. No small-model work is ready.
- **F1** (approved): still not built; G and H hold both strong slots. **A1** (approved): no follow-up.
- Random-Ideas: one new run, `2027-01-01-horn-agc-reference`: a CPU-scale DSP study of a background-horn matcher. It
  is not a GPU candidate.
- Disk: G5's LoRA adapters, including the two tiny tests', were deleted. The lab's run outputs are 1.8 GB.

### Handoff for the next session
- **Running/queued:**
  - strong: H3 full (16 h) and G6 full (24 h), both waiting for a GPU; the G6 continuation is held behind G6.
  - small: none.
- **Check next:**
  1. G6, 1.5B first (it finishes first):
     - does `codi` beat `direct` at all?
     - If it sits at or below `direct`, the latents are not used. Check the loss curves (the student CE should fall
       well below the answer-only CE), then cancel the continuation and fix before the 7B runs spend GPU time.
  2. H3: V1 to V4, a report, and a figure of TV against savings, with shuffle as a zero-savings point.
  3. Line G after G6:
     - if L3 passes: scale latents to 14B and vary K (1, 3, 6, 12) for a latent rate curve;
     - if it fails: write the line's summary of the frontier (G1 to G6) for the owner.
  4. Line H after H3:
     - if presentation explains much of the gap (V1): order-preserving or order-normalising compression;
     - otherwise, the trained question-aware compressor is the best baseline, and the next step is a compressor
       trained directly on answer TV.
  5. If a strong slot frees with neither line ready, start building F1.
- **Needs the owner:**
  - Closed lines, each with its case given in earlier entries: C1 (see 2026-12-26), D1, and the weak-label line E1
    to E13.
- **Known problems:**
  - Three machines in the 48 GB pool stay excluded for GPU memory errors.
  - The 48 GB queue is congested.
  - A chained continuation job gets a new run folder. G6 handles this with a resume-from-folder option, and other
    chained runs need the same.

## 2026-12-31 (daily orchestrator): G4 settled (W1 FAIL, W2 FAIL, W3 PASS): the words around the equations carry computation, and no rule-built text format beats prompted "be concise"; H2 interim (R1 FAIL, R3 FAIL settled; R2 PASS at 1.5B and 7B), 14B rerunning; G5 (budgeted model-written shorthand) built, tiny-tested and queued

Start state: G4 had completed (8 h 36 min). H2 had failed after 3 h 36 min: 1.5B and 7B were complete, and 14B ran
out of GPU memory on the original-input condition after 256 of 400 items. Others' jobs were left alone.

### Results and verdicts
- **G4 (verified own steps):** report `reports/2026-12-31-g4-verified-steps`, final.
  - 7B: words 91.0, equation sentences 84.6, equations 75.1, at 185 / 139 / 29 median reasoning tokens.
  - **W1 FAIL:** verified equations beat G3's unfiltered ones by only +3.4 / +4.3 / +2.1 points. Extraction noise is
    real but small. At 7B, verified own equations equal the gold equations (75.1 against 75.2).
  - **W2 FAIL:** equation sentences are 6.0 / 10.9 / 6.4 points under full words, at 84 / 56 / 75 % of the tokens.
  - **W3 PASS:** the verification filter does not hurt; words stay within 2.1 points of G3.
  - Meaning: accuracy falls almost linearly as text is cut away; the words carry computation. No trained rule-built
    format beats prompted "be concise" (7B 83.5 % at 62 tokens).
- **H2 (answer-distribution divergence), 1.5B and 7B:** interim report `reports/2026-12-31-h2-answer-divergence`.
  - **R1 FAIL, settled by 7B.** The best 50 % compressor (query-aware extraction) has answer TV 0.213 against a
    floor of 0.049, and keeps 78.8 % of greedy answers. No compressor reaches the floor even at 25 % removed.
  - **R2 PASS at 1.5B and 7B; 14B pending.** Extraction beats LLMLingua-2 at 50 % with non-overlapping CIs:
    0.357 against 0.525, and 0.213 against 0.332.
  - **R3 FAIL, settled.** Token KL ranks the 12 conditions as answer TV does (Kendall tau 0.85 at both sizes).
  - Behaviour and accuracy diverge. The gold-paragraph oracle raises F1 by 10.5 points at 7B but changes 29 % of
    greedy answers.

### Explored and launched
- **H2 14B repaired** (a repair, not a new follow-up):
  - samples are drawn in chunks of 8 sequences at 14B;
  - batches are capped at 8 sequences;
  - expandable segments are on.
  - Resubmitted for 14B only, resuming from the saved shards. It started running at the end of the session.
- **G5 built** (`experiments/g5_budget_shorthand`, criteria S1 to S3; line G's one follow-up today):
  - The 7B model rewrites each size's verified own CoT into a shorthand under a hard budget of 40 % or 20 % of the
    characters.
  - A rewrite is accepted only if it fits the budget, ends at the answer, and keeps every intermediate result.
  - Arms on the same items: trace unchanged (`s_nl`), `sh40`, `sh20`. G2's recipe, 1.5B / 3B / 7B, 3 seeds.
  - Question: does a model-chosen compact text fill the frontier gap between equations (29 tokens) and prompted
    concise (62 tokens), and beat prompting?
  - Prior work, checked today: C3oT, TokenSkip, CoT-Valve and CtrlCoT compress CoT for training at about 50 %.
    Extra-CoT reports sharp losses at extreme ratios. G5 is a controlled comparison on the lab's frontier, not a
    new method.
  - The first tiny test exposed a design flaw. Picking the shortest answer-correct rewrite collapsed both budgets to
    near answer-only text. Fixed before any full run: every intermediate result must appear, and the greedy rewrite
    is preferred. The design change is stated in the README. The second tiny test passed: 80 of 108 items kept;
    rewrites at 13 to 16 % of the characters.
- **Strong GPUs (2 at once):**
  - H2 14B: inference with a 14B LLM, 8 to 16 samples per item on 1.3k-token inputs, running;
  - G5 full: about 21k rewrites with a 7B LLM, then 27 LoRA fine-tuning runs of 1.5B to 7B LLMs, about 12 to 16 h,
    waiting for a GPU.
- **Small tier:** used only for the two G5 tiny tests. No small-model work is ready.
- **Line H:** no H3 today. H2's 14B row is still pending, and the H2 repair takes the slot.
- **F1** (approved): still not built; G and H hold both strong slots. **A1** (approved): no follow-up.
- Random-Ideas: one new run, `2026-12-31-memory-facloc-budget`. It allocates per-class memory slots by
  facility-location gain: a tie, and an error-driven allocation hurts. It is a CPU-scale EMNIST result, not a GPU
  candidate.
- Disk: G4's LoRA adapters were deleted. The lab's run outputs are 2.1 GB.

### Handoff for the next session
- **Running/queued:**
  - strong: H2 14B, running; G5 full, waiting for a GPU.
  - small: none.
- **Check next:**
  1. H2 14B: R2's third size. Then finalise the report and figure (`make_figures.py` reads every run).
  2. G5:
     - acceptance stats (`out/data_stats.json`): did the 7B rewriter honour the budgets, and do `sh40` and `sh20`
       differ in length?
     - S1 to S3, a report, and one frontier figure with G1 to G5.
  3. Line H after H2: a query-aware abstractive rewriter that obeys its budget on long inputs, scored by answer TV
     against the floor. Or a trained query-aware compressor (LongLLMLingua) as the missing baseline.
  4. Line G after G5:
     - if S2 or S3 passes: scale to 14B, and test transfer to a second task;
     - if both fail: latent reasoning (a CODI-style distillation) as the token floor.
  5. Delete the LoRA files of the two G5 tiny tests. They are small, and the delete was not done today.
  6. If a strong slot frees with neither line ready, start building F1.
- **Needs the owner:**
  - Closed lines, each with its case given in earlier entries: C1 (see 2026-12-26), D1, and the weak-label line E1
    to E13.
- **Known problems:**
  - Three machines in the 48 GB pool stay excluded for GPU memory errors.
  - The 48 GB queue is congested.
  - At 14B on a 48 GB GPU, H2 needs at most 8 sequences per generate call.

## 2026-12-30 (daily orchestrator): G2 final (T1 PASS, T2 FAIL at 14B, T3 FAIL); G3 settled (U1 PASS, U2 FAIL, U3 FAIL): the model's own CoT keeps accuracy when self-distilled, its equations do not; H2 ran out of memory and was resubmitted; G4 (verified own steps) built, tiny-tested and queued

Start state: G2 14B (7 h 28 min) and G3 (10 h 11 min) had completed. H2 full had failed after 13 minutes: it ran out of
GPU memory at 1.5B, before any answer was scored. Others' jobs were left alone.

### Results and verdicts
- **G2 (notation fine-tuning), final with 14B:** `reports/2026-12-29-g2-notation-sft`, now final.
  - 14B: words 82.9, equations 83.1 (28 against 76 tokens), answer only 35.4.
  - **T1 PASS** at all four sizes: equations are as accurate as words, within 0.2 to 1.0 points.
  - **T2 FAIL:** at 14B, trained equations are 0.7 points *below* the best prompted notation (83.8), against a bar
    of 88.8. Up to 7B, training beat prompting by 7 to 9 points.
  - **T3 FAIL:** there is no words-to-equations gap at any size, so there is nothing for scale to shrink.
- **G3 (self-distilled notation):** report `reports/2026-12-30-g3-selfdistill-notation`.
  - **U1 PASS:** fine-tuning on the model's own correct CoT stays within 1.3 points of prompted CoT at 3B and 7B
    (82.9 and 90.6). So G2's drop came from the gold data. 1.5B loses 13.9 points.
  - **U2 FAIL:** the same traces cut to their equations lose 30.4, 27.0 and 18.7 points, at 11 to 15 % of the tokens.
  - **U3 FAIL, reversed:** the model's own equations are worse than the gold equations, by 10.2, 8.5 and 2.2 points.
  - Diagnosis on the 7B targets: 4.7 % of the extracted equations are false; 14 % of items contain one; in 20 % the
    last equation is not the answer. Gold equations are clean by construction. Even so, clean gold equations are
    still 16 points under CoT at 7B, so the words carry part of the computation.
- **H2:** no result yet. The cause was 16 prompts × 16 samples of 1.4k tokens in one batch. Batches are now capped
  by sequences (64 / 32 / 16 at 1.5B / 7B / 14B). Resubmitted with yesterday's compressed inputs reused.

### Explored and launched
- **G4 built** (`experiments/g4_verified_steps`, criteria W1 to W3; line G's one follow-up today):
  - Data: verified traces only. Every equation is true, and the last one equals the answer: 4548 of 6937 correct 7B
    traces are kept.
  - Arms: full words (`v_nl`); equation sentences each with the sentence before it (`v_lines`, 67 % of the
    characters); equations only (`v_eqs`). Same items, G2's recipe, 1.5B / 3B / 7B, 3 seeds. G3's generations
    are reused.
  - It separates extraction noise (W1: `v_eqs` beats G3 `own_eqs` by 5 or more points) from what the words carry
    (W2: `v_lines` within 3 points of `v_nl` at 70 % of the tokens or fewer).
  - Prior work: step pruning with self-training (DRP 2505.13975, SGP-CoT, STOP, the step-importance score of
    2510.24941) already scores and drops steps with a model. G4 is a narrow rule-based ablation that explains G3.
  - The tiny test passed (1.5B, 256 items, 108 kept).
- **Strong GPUs (2 at once), both waiting for a 48 GB GPU at the end of the session:**
  - H2 full: inference with 1.5B, 7B and 14B LLMs at scale, 8 to 16 samples per item, about 6 to 12 h.
  - G4 full: 27 LoRA fine-tuning runs of 1.5B to 7B LLMs, about 10 to 14 h.
- **Small tier:** used only for the G4 tiny test. No small-model work is ready.
- **Line H:** the H2 resubmission is a repair, not a new follow-up. No H3 today: H2 must be read first.
- **F1** (approved): still not built; G and H take both strong slots. **A1** (approved): no follow-up.
- Random-Ideas: one new run, `2026-12-30-trig-guarded-whiten-2state` (CPU-scale audio DSP). It is not a GPU
  candidate.
- Disk: LoRA adapters of finished G2 and G3 runs were deleted; the lab's run outputs are 1.6 GB.

### Handoff for the next session
- **Running/queued:**
  - strong: H2 full and G4 full, both waiting for a GPU.
  - small: none.
- **Check next:**
  1. H2: R1 to R3, a report and figures (total variation against savings per method and size, with the
     resampling floor).
  2. G4: W1 to W3, a report, and one frontier figure with G1 to G4.
  3. Line G after G4:
     - if W2 passes: the next compact language keeps short labels with the equations (for example
       `cost = 5*3 = 15`), produced by a rewriter;
     - if W2 fails: words carry computation, and the token floor needs latent reasoning (a CODI-style
       distillation).
  4. Line H after H2: a budget-obeying abstractive rewriter on long inputs.
  5. If a strong slot frees with neither line ready, start building F1.
- **Needs the owner:**
  - Closed lines, each with its case given in earlier entries: C1 (see 2026-12-26), D1, and the weak-label line E1
    to E13.
- **Known problems:**
  - Three machines in the 48 GB pool stay excluded for GPU memory errors.
  - The 48 GB queue is congested.
  - 14B fine-tuning needs micro-batches of 4.
  - H2 needs at most about 64 / 32 / 16 sequences per batch at 1.5B / 7B / 14B on 48 GB.
- **Confidentiality:** the grep was run before every push. Its only hits are the known dataset-file-name false
  positives.

## 2026-12-29 (daily orchestrator): G2 interim (T1 PASS, T2 PASS so far): equation-only fine-tuning matches word fine-tuning at about 36 % of the tokens; G2 14B fixed and resubmitted; G3 (self-distilled notation) and H2 (answer-distribution divergence on multi-paragraph inputs) built, tiny-tested and queued; small tier working again

Start state: G2 1.5B to 7B had completed (9 h 24 min). G2 14B had failed after 26 minutes with GPU out-of-memory in
the loss: 16 sequences times a 152k vocabulary. The G2 tiny test and G1 3B had completed. Others' jobs were left
alone.

### Results and verdicts
- **G2 (notation fine-tuning), 1.5B / 3B / 7B; 14B rerunning:** interim report `reports/2026-12-29-g2-notation-sft`.
  - **T1 PASS.** At every finished size, LoRA fine-tuning on bare gold equations is as accurate as fine-tuning on the
    gold word rationales: +0.6, +0.8 and +1.0 points, within the seed spread. It uses 35 to 37 % of the reasoning
    tokens and about 14 % of the bits. 14B cannot change the verdict.
  - **T2 PASS so far.** Trained equations beat the best prompted notation (G1) by 7.2, 9.1 and 8.5 points. The 14B
    bar is 88.8.
  - **T3 pending, likely FAIL:** there is no gap at 1.5B for size to shrink.
  - **Caveat, stated in the report:** both fine-tuned arms sit 18 to 21 points below the same base model prompted
    with CoT. Fine-tuning on GSM8K's short gold rationales hurts these instruction-tuned models whatever the format.
    So the notation is not the bottleneck; the training data is. Answer-only fine-tuning is also below answer-only
    prompting, at 20.0 against 23.7 at 7B.
- **G1 3B** finished and is merged into `reports/2026-12-28-g1-prompted-notations` and its figure. The best
  compressed point at 3B is `eqs` at 16 % of CoT's tokens, −27.7 points. N1 FAIL and N3 PASS are unchanged. The fall
  in the notation's cost happens between 7B and 14B.

### Explored and launched
- **G2 14B fixed:** gradient accumulation over token-weighted micro-batches gives the same update as batch 16.
  14B uses micro-batches of 4. Resubmitted on a strong GPU.
- **G3 built** (`experiments/g3_selfdistill_notation`, criteria U1 to U3; line G's one follow-up today):
  - Setup: each base model answers the 7378 G2 training questions with G1's CoT prompt. Kept: its correct answers
    from which at least one equation can be extracted. It is then fine-tuned on those traces kept in words
    (`own_nl`) or reduced to their arithmetic equations (`own_eqs`). G2's recipe; 1.5B / 3B / 7B; 3 seeds.
  - Question: does a self-distilled notation stay within 3 points of the model's own prompted CoT at 40 % of its
    tokens or less?
  - Prior work: Munkhbat et al. 2025 (2502.20122) self-train on their own concise samples but keep words. C3oT and
    TokenSkip compress prose. No one reduces the model's own traces to a notation.
  - Tiny test passed (1.5B, 256 items). The model solved 70 % of training items; 87 % of the correct ones gave
    equations, 2.7 per item. The last equation equals the answer in 82 % of items.
- **H2 built** (`experiments/h2_answer_divergence`, criteria R1 to R3; line H's one follow-up today):
  - Data: 400 HotpotQA distractor questions with ten paragraphs each, about 1.2k tokens.
  - Arms: random deletion, LLMLingua-2, query-aware sentence extraction and random sentences, each at 25 / 50 / 75 %
    removed, plus the gold paragraphs as an oracle. Sizes 1.5B / 7B / 14B.
  - Behaviour readout: total variation between 8 sampled answers on the compressed and the original input, against a
    resampling floor, next to greedy change, token KL and F1.
  - Prior work: GMSA states answer-distribution matching as the goal but scores accuracy. LongLLMLingua uses KL only
    as an objective. A study of six compressors scores against gold.
  - The first tiny test ran out of memory on an 11 GB GPU (16 prompts × 8 samples); a batch override fixed it. The
    second passed.
- **Strong GPUs (2 at once):** G2 14B (LoRA fine-tuning of a 14B LLM; about 10 h) and G3 (fine-tuning of 1.5B to 7B
  LLMs; about 10 to 14 h). Both were waiting for a 48 GB GPU at the end of the session. H2 full (7B and 14B inference at
  scale) is chained to start only after G2 14B ends, so no more than 2 strong jobs run at once.
- **Small tier:** working again (a test job sees its GPU). It was used today only for the two tiny tests.
- **F1** (approved): not built; G and H come first. **A1** (approved): no follow-up today.
- Random-Ideas: one new run, `2026-12-29-ff-softmax-threshold` (PR #94). Label-free Forward-Forward on MNIST: a
  threshold term on the K = 16 softmax moves along a Pareto front between few-label and full-label error. It is a
  CPU-scale MNIST result, not a GPU candidate.

### Handoff for the next session
- **Running/queued:**
  - strong: G2 14B and G3 full (1.5B to 7B), both waiting for GPUs.
  - chained: H2 full (1.5B / 7B / 14B), which starts when G2 14B ends.
  - small: none.
- **Check next:**
  1. G2 14B: T2 (bar 88.8) and T3. Then finalise the G2 report and figure.
  2. G3: the data stats per size (`out/data_stats.json`), U1 to U3, and a report. If U1 fails (the model's own CoT
     also hurts), the drop comes from fine-tuning itself, not the data. Then compare with a lower learning rate or
     fewer steps.
  3. H2: R1 to R3, a report and figures (TV against savings per method and size, with the floor).
  4. Line G's next step after G3: a learned discrete code with a length penalty, or continuous latents as the token
     floor. Line H after H2: a budget-obeying abstractive rewriter on long inputs.
- **Needs the owner:**
  - Closed lines, each with its case given in earlier entries: C1 (see 2026-12-26), D1, and the weak-label line E1 to
    E13.
- **Known problems:**
  - Three machines in the 48 GB pool stay excluded for GPU memory errors.
  - The 48 GB queue is congested.
  - 14B fine-tuning needs micro-batches of 4.
  - Sampling 8 answers on 1.2k-token prompts needs at most 2 prompts per batch on 11 GB GPUs.
- **Confidentiality:** the grep was run before every push. Its only hits are the known dataset-file-name false
  positives.

## 2026-12-28 (daily orchestrator): G1 settled (N1 FAIL, N3 PASS) and H1 settled (Q1, Q2, Q3 FAIL); G2 (notation fine-tuning) built and queued on both strong slots behind its tiny test; the small tier failed

Start state: every job from 2026-12-27 had ended. G1 14B and 7B, H1 and G1 1.5B had completed. G1 3B had failed after
2 minutes with GPU out-of-memory at batch 96 in fp16 on an 11 GB GPU. Others' jobs were left alone.

### Results and verdicts
- **G1 (prompted notations), 1.5B / 7B / 14B; 3B rerunning:** report `reports/2026-12-28-g1-prompted-notations`.
  - **N1 FAIL.** No notation at 40 % or less of CoT's tokens comes within 2 points of CoT on GSM8K at any size. 3B
    cannot change this, since N1 needs two sizes. The best compressed point loses 27.4 points at 1.5B, 24.9 at 7B and
    10.1 at 14B (greedy).
  - **N2 not applicable.**
  - **N3 PASS.** The notation's cost is 17 points smaller at 14B than at 1.5B.
  - "Be concise" is the strong cheap baseline: 14B keeps 93.8 against CoT's 93.9 at 47 % of the tokens.
  - Notation tokens carry few bits. At 14B, `eqs` uses 16 % of CoT's tokens but only 4 % of its bits.
  - On StrategyQA the triple-chain notation beats CoT at 7B (+6.8) and 14B (+3.2). CoT barely beats no reasoning on
    that task.
  - ProntoQA logic does not compress better under prompting: 10 to 28 points lost at 7B and 14B.
- **H1 (input compression scored by behaviour):** report `reports/2026-12-28-h1-input-equivalence`.
  - **Q1 FAIL.** The 7B rewriter ignores the budget, saving about 38 % at every target, and keeps only 76 to 79 % of
    answers. Its KL is 6 to 8 times LLMLingua-2's.
  - **Q2 FAIL.** Tokenizer-aware substitution saves 0 to 1 %.
  - **Q3 FAIL.** The KL order is `lingua2` < `randdel` < `rewrite`.
  - LLMLingua-2 is the gentlest compressor at 10 to 20 %. At 14B it keeps 88.5 % of answers at 19 % savings.
  - A same-length paraphrase already changes 10 to 15 % of answers.
  - Token-level KL and same-answer rate rank the methods differently. Random deletion of 10 % has low KL but changes
    42 to 46 % of answers. So H2 needs an answer-level divergence.

### Explored and launched
- **G2 built** (`experiments/g2_notation_sft`; criteria T1 to T3 in its README; one follow-up on line G).
  - Setup: LoRA fine-tuning of Qwen2.5-Instruct 1.5B / 3B / 7B / 14B on the same GSM8K training items, written three
    ways: the gold rationale in words, only the gold calculator equations, or the answer only. 3 seeds each.
  - Readout: GSM8K test accuracy with reasoning tokens and bits.
  - Prior work checked: TokenSkip fine-tunes on pruned CoT, Chain of Draft proposes but does not test fine-tuning, and
    GSM8K-Aug latent work uses GPT-2 or 1B models. No one compares words with equations at equal data across sizes.
  - Its tiny test (1.5B, 256 items) is queued. Both full jobs start only if the tiny test exits cleanly.
- **G1 3B** resubmitted with a smaller batch.
- **Strong GPUs: both slots used by G2.** One job runs 1.5B, 3B and 7B; the other runs 14B. They qualify as
  fine-tuning of 1.5B to 14B LLMs. Both were waiting at the end of the session (behind the tiny test, and the 48 GB
  queue was congested).
- **Small tier:** the small-GPU machine failed during the session. Every job there stops at GPU start-up, with no GPU
  visible to the job: five jobs, including two G1 3B attempts and two G2 tiny tests. As a stand-in, the tiny test and
  G1 3B run on 24 GB GPUs that are not among the reserved strong types, counted against the small-tier budget (2 of 3).
  G1 3B therefore runs in bf16; 1.5B ran in fp16.
- **H2 not built today.** Line H's follow-up comes next session: an answer-level divergence from sampled answers, plus
  long inputs.
- **F1** (approved): not built; G and H come first. **A1** (approved): no follow-up today.
- Random-Ideas: one new run, `2026-12-28-cqt-fp-background-norm` (PR #93). In CQT fingerprinting, de-duplicated cell
  voting adds 3.7 points of TPR at 8000 references, and the decay with corpus size is mostly shortlist recall. It is a
  CPU-scale method, not a GPU candidate.

### Handoff for the next session
- **Running/queued:**
  - strong = 2: G2 1.5B to 7B and G2 14B, both waiting on the tiny test.
  - small-tier stand-in = 2: the G2 tiny test and G1 3B.
- **Check next:**
  1. The G2 tiny test result. If it failed, the two full jobs will never start. Cancel them, fix, rerun the tiny test
     and resubmit.
  2. Once G2 runs: training loss, format compliance of the `eqs` arm, and how far the 14B job gets in 24 h (9 runs; it
     may need a resumed second job).
  3. G1 3B: merge it into the G1 report and figure (fp16 / bf16 note).
  4. Build H2 (answer-level divergence from sampled answers, next to token KL; long-context inputs; a budget-obeying
     rewriter or sentence-level extraction). Tiny-test it, then run it when a strong slot frees.
- **Needs the owner:**
  - The small-GPU machine stopped working on 2026-12-28. Jobs there see no GPU, so the driver or management library
    looks broken. The owner's own long job is listed there too. It needs an admin.
  - Closed lines, each with its case given in earlier entries: C1 (see 2026-12-26), D1, and the weak-label line E1 to
    E13.
- **Known problems:**
  - Three machines in the 48 GB pool stay excluded for GPU memory errors.
  - The 48 GB queue is congested.
- **Confidentiality:** the grep was run before every push. Its only hits are the known dataset-file-name false
  positives.

## 2026-12-27 (daily orchestrator, second session): G1 and H1 tiny-tested and launched; both strong slots claimed (waiting for GPUs), two small GPUs running G1

Start state: the compute was reachable again. No lab job was running or queued, and nothing had finished, so there was
nothing to collect. Others' jobs were left alone. The 14B model download had completed.

### Results and verdicts
- No verdicts today (no full run has finished yet).
- **G1 tiny test** (6 items per task, 1.5B, 160-token cap): every arm, answer parser, reasoning-token count, bits pass
  and the collection step worked on GSM8K, ProntoQA and StrategyQA. The only failures were truncations caused by the
  tiny cap.
- **H1 tiny test** (6 items per task, 1.5B as both rewriter and target): all 11 conditions, the reference responses, KL
  and the collection step worked. LLMLingua-2 hit its target savings (11 / 20 / 34 % on GSM8K). Random deletion already
  moved the answer on most GSM8K items at 10 %. Tokenizer-aware substitution saved only 2 % on GSM8K and 0 % on
  ProntoQA, so H1's Q2 bar of 3 % may fail. Two problems in the rewrite arm were found and fixed before the full run:
  - the small rewriter sometimes solved the problem in place of compressing it, dropping the question;
  - it ignored the token budget.
  The prompt now forbids solving, a rewrite without the question is rejected and retried, and any item with no valid
  rewrite keeps its original text (these fallbacks are counted). The full run uses the 7B rewriter, and savings are
  reported as measured.
- Efficiency fix: both experiments now load each model once per job, not once per arm (G1 would otherwise have
  reloaded 14B about 57 times). Resuming still skips finished shards.

### Explored and launched
- **G1 full**: 14B then 7B (bf16) on one 48 GB GPU; 1.5B and 3B on two 11 GB GPUs (fp16, since those GPUs have no
  bf16). The items are the same in all three jobs, so their shards are merged for the report.
- **H1 full**: Qwen2.5-Instruct 1.5B, 7B and 14B as targets, with the 7B rewriter, on one 48 GB GPU.
- **Strong GPUs: both slots used, by G1 (14B and 7B) and H1 (7B and 14B targets, 7B rewriter).** Both qualify by model
  size. They were waiting for GPUs at the end of the session.
- **Small tier: 2 of 3** (G1 1.5B and 3B, running).
- **F1** (approved): not built yet. Both strong slots are taken by G and H, which come first.
- **A1** (approved to continue): no follow-up today. G and H come first.
- Random-Ideas: one new run, `2026-12-27-nca-late-ramp` (PR #92). It shows that a re-seed ramp confined to the
  second half of training nearly matches the full ramp for the persistent NCA classifier. It is a 7.7k-parameter CPU
  model, so it is not a GPU candidate.

### Handoff for the next session
- **Running/queued:** strong = 2 (G1 14B then 7B, and H1, both waiting for GPUs at the end of the session); small = 2
  (G1 1.5B and 3B, running).
- **Check next:**
  1. Collect G1 1.5B and 3B first (expected within hours). Check truncation rates of `cot` on ProntoQA at 640 tokens
     and format compliance of the notation arms before the strong runs finish.
  2. When H1 finishes, read the rewrite fallback count in its log and the measured savings per target. Then settle Q1
     to Q3, and write `reports/<date>-h1-input-equivalence`.
  3. When G1 finishes, merge the three run folders, settle N1 to N3, and write `reports/<date>-g1-prompted-notations`
     with the rate-accuracy figure (tokens and bits).
  4. If a strong slot frees with G and H still needing nothing, build F1 (tiny test at 1.5B on a small GPU first).
- **Needs the owner:**
  - Closed lines, each with its case for continuing given in earlier entries: C1 (see 2026-12-26), D1, and the
    weak-label line E1 to E13.
- **Known problems:** strong GPUs mean long waits behind other users' jobs. Three machines in the 48 GB pool stay
  excluded for GPU memory errors. G1's small sizes run in fp16 and its large sizes in bf16. This is a small confound for
  the bits readout, to be noted in the report.
- **Confidentiality:** the grep was run before every push. Its only hits are the known false positives (dataset
  file names such as `train-00000-of-...`).

## 2026-12-27 (daily orchestrator): lines G and H started: both literature surveys done (57 and 53 verified papers); G1 and H1 built and pushed but not submitted, because the compute was unreachable for most of the session; both strong slots empty

Start state: no lab job running or queued, and nothing finished since the last entry, so there was nothing to collect.
Others' jobs were left alone. Partway through the session the compute stopped accepting connections and did not come
back for the rest of it. The models and datasets that G1 and H1 need had been fetched to the compute's cache before
that.

### Results and verdicts
- No verdicts today (no runs finished).
- **G0 survey: compressed reasoning language** (`reports/2026-12-27-g0-reasoning-compression-survey`, 57 papers, each
  checked on its arXiv page). On GSM8K, prompted notations stay within about 3 points of chain of thought at about 40 %
  of its tokens on 7B and larger models (Sketch-of-Thought), but lose 8 to 25 points at 1.5 to 3B (Chain of Draft).
  Trained token skipping at half the tokens costs 9.3 points at 3B and 1.7 at 14B. Below 10 % of the tokens only latent
  methods remain, at a cost of 13 points or more. Gap: no paper compares prompted notations, notation fine-tuning,
  learned codes and latents on the same models across 1B to 14B, none measures bits, and none covers maths, logic and
  multi-hop with the same arms.
- **H0 survey: input compression at equal effect** (`reports/2026-12-27-h0-input-compression-survey`, 53 papers, each
  checked on its arXiv page). Compressors from 2x to 500x are mature (LLMLingua family, RL-trained compressors,
  rewriting, soft tokens, text as image), but nearly all are scored by accuracy against gold answers. KL between output
  distributions on the original and compressed input was confirmed in only one paper (Spectral-LSH, 2026), and
  tokenizer-aware synonym substitution was not found. Gap: a behaviour-equivalence benchmark at matched token savings,
  with a noise floor from edits that should not change behaviour.
- Three of the citations behind the gaps were spot-checked again by opening their pages: all three exist and match.

### Explored and launched
- **G1 built** (`experiments/g1_prompted_notations`): seven prompted arms (direct, CoT, be concise, Chain of Draft,
  symbols only, a task notation, symbols under a 25 % budget) on Qwen2.5-Instruct 1.5B / 3B / 7B / 14B, on GSM8K,
  ProntoQA and StrategyQA. It records reasoning tokens and reasoning bits (self-information under the generating model,
  from one teacher-forced pass). Greedy on every item, plus 3 sampled seeds on 300 items. Criteria N1 to N3 are in its
  README. Qwen3 is left out because the installed model library cannot load it.
- **H1 built** (`experiments/h1_input_equivalence`): random deletion, LLMLingua-2 and a 7B rewriter under a budget, each
  at 10 / 20 / 35 %, plus tokenizer-aware substitution and a same-length paraphrase (the noise floor). Targets are
  Qwen2.5-Instruct 1.5B / 7B / 14B on 400 GSM8K and 300 ProntoQA items. Readouts are same answer as on the original,
  mean KL over the reference response, and accuracy. Criteria Q1 to Q3 are in its README.
- **Neither is tiny-tested or submitted:** both need the compute, which was unreachable.
- **F1** is approved and marked `running` in the backlog, but it is not built. It comes after G and H.
- **A1** (approved to continue): no follow-up today, since G and H come first.
- Random-Ideas: no new daily run since 2026-12-26.
- **Strong GPUs: both slots empty.** The two qualifying experiments (G1 and H1, with models of 1.5B to 14B) are ready,
  but they could not be submitted.
- **Small tier: empty.**

### Handoff for the next session
- **Running/queued:** strong = 0, small = 0.
- **Do first:**
  1. Pull on the compute. Tiny-test G1 (`run.sh tiny 1.5B`) and H1 (`run.sh tiny 1.5B`) on the small tier. H1 needs the
     LLMLingua-2 package (install it without letting it change the installed model library) and the WordNet data. Check
     in the tiny output that the ProntoQA and StrategyQA field parsing, answer parsing, reasoning-token counts and bits
     look right.
  2. Then submit G1 as two strong jobs (1.5B, 3B, 7B in one, 14B in the other) and H1 as one, keeping to 2 strong GPUs
     at once. Suggested order: G1 14B and H1 first, then G1 1.5B to 7B when a slot frees.
  3. The models (Qwen2.5-Instruct 1.5B, 3B, 7B, 14B) and the three datasets are already in the compute's cache. Check
     that the 14B download finished.
- **Needs the owner:**
  - Closed lines, each with its case for continuing given in earlier entries: C1 (see 2026-12-26), D1, and the
    weak-label line E1 to E13.
- **Known problems:** the compute was unreachable over SSH for most of this session, while the workstation's internet
  was fine. Three machines in the 48 GB pool stay excluded for GPU memory errors.
- **Confidentiality:** the grep was run before every push.

## 2026-12-26 (daily orchestrator): C1d settled (S1 PASS, S2 FAIL, S3 PASS): about 1.2 bits per tenfold of shared corpus, no saturation at 2M, size gap unchanged; C1c final with 14B; C1 line closed; nothing launched, both strong slots empty

Start state: compute reachable. The C1c 14B resume had completed in 22 min and C1d in 9 h 44 min. No lab job was
running. Others' jobs were left alone. The session was interrupted part-way and resumed, so no new experiment was
designed today.

### Results and verdicts
- **C1d: S1 PASS, S2 FAIL, S3 PASS** (expected: PASS, FAIL, uncertain). Report
  `reports/2026-12-26-c1d-llm-corpus-scaling`, one figure.
  - Tuned coder with the header, bits per sentence at N = 5k / 50k / 500k / 2.0M: 0.5B 42.81 / 41.14 / 39.99 / 39.16,
    1.5B 41.19 / 39.73 / 38.71 / 37.88, 7B 39.97 / 38.59 / 37.50 / 36.76. Fitted slopes −1.38, −1.25 and −1.22 bits
    per tenfold.
  - S1: on 7B, 500k is 1.08 bits cheaper than 50k (CI [−1.21, −0.95]), every seed. Clears the bar on its mean only.
  - S2: the 0.5B − 7B gap is 2.56 bits at 50k and 2.49 at 500k (difference −0.07, CI [−0.18, +0.06]).
  - S3: on 7B the full corpus is 0.74 bits cheaper than 500k (CI [−0.87, −0.62]), one seed.
  - The 500k and full-corpus runs picked their last checkpoint (one epoch, still falling). The 5k and 50k runs
    overfit.
  - Meaning: the shared corpus keeps paying as it grows, and data and model size add up instead of trading off.
- **C1c final.** The resumed 14B arm finished: tuned 14B with the header codes in 38.04 bits, 0.47 below tuned 7B and
  2.26 below base 14B with 128 in context. Context on top adds nothing (−0.004). The report table and figure now
  include it. W1 to W3 are unchanged.
- **The C1 line is closed** (C1, C1b, C1c, C1d).
- Housekeeping: deleted the adapters of both finished runs (their small per-sentence score files are kept) and the
  cached 7B and 14B weights (43 GB). Lab run storage is 1.3 GB.

### Explored and launched
- Random-Ideas `2026-12-26-beep-streaming-pcen` (PR #91): concatenated-scene training, not a new front end, fixes
  one-pass streaming false alarms of the 12k-parameter beep detector. CPU-scale with a tiny model, so not a GPU
  candidate.
- **Nothing launched.** No open line has a follow-up worth a run (C1 and D1 are now closed, and B4, B8 and A3 have no
  open question; see the 2026-12-23 entry). No A1 follow-up was designed today, although the owner has now approved
  that line to continue.
- **Strong GPUs: both slots empty on purpose.** No qualifying experiment is ready. F1 still waits on the owner.
- **Small tier: empty**, for the sixth day.

### Handoff for the next session
- **Running/queued:** strong = 0, small = 0.
- **Check next:**
  1. A1 is approved to continue (owner, 2026-12-26). Pick its next follow-up from the A1 report's open items: a
     formal listening test with ABX and a second quality metric, several rooms, distances and devices, a working DeAR
     baseline, or the play-and-record then Opus chain. Prefer one that fits the strong-GPU rule. The 16-bit model is
     about 3 M parameters, so most A1 retraining belongs on the small tier unless a run needs more than 11 GB or 6 h.
  2. If the owner approves F1, build it and tiny-test it at 0.5B on a small GPU first.
  3. The untracked `experiments/a1_ota_watermark/listening/` folder and the untracked A1 result folders in the local
     clone come from another session. Leave them alone until it is clear who owns them.
- **Needs the owner:**
  - **A direction for the strong GPUs.** C1 was the only open line that needed them. F1 is the standing proposal at
    the 1 B scale, and nothing else in the backlog needs a model that large.
  - **F1:** is it a new line, or part of the closed weak-label line?
  - **C1 line (closed), case for continuing:** C1d's largest runs were still improving when they stopped. One more
    run on one strong GPU, with the 500k and full corpora trained for 2 to 3 epochs at a larger LoRA rank, plus an
    out-of-domain shared corpus, would show where the per-tenfold gain ends and how far it transfers.
  - Closed lines, with the case for continuing given in the 2026-12-22 entry: D1, weak-label T-F E1 to E13, the TF-SED
    short paper and the DESED audio for E11.
- **Known problems:** strong GPUs mean long waits behind other users' jobs. Three machines in the 48 GB pool stay
  excluded for GPU memory errors.
- **Confidentiality:** see the grep note in the commit step.

## 2026-12-25 (daily orchestrator): C1c settled (W1 PASS, W2 FAIL, W3 PASS): the shared corpus belongs in the coder's weights; C1d (shared-corpus size from 5k to 2M) launched as the C1 line's last follow-up; both strong slots used

Start state: compute reachable. C1c had run for 2 h 27 min and then failed. No other lab job was running. Others'
jobs were left alone.

### Results and verdicts
- **C1c: W1 PASS, W2 FAIL, W3 PASS.** Report `reports/2026-12-25-c1c-llm-corpus-weights`, one figure.
  - The run finished every fine-tune and every 0.5B, 1.5B and 7B arm. It then ran out of GPU memory while scoring the
    descriptive 14B tuned coder: the logits of many short sequences packed into one batch. No criterion needs 14B, so
    W1 to W3 were settled from the experiment's own collect step on the complete arms. The 14B arm was resumed with a
    smaller scoring batch.
  - W1: tuned 7B with the header alone is 2.24 bits cheaper than base 7B with 128 in-context corpus sentences
    (CI [-2.52, -1.97], every seed). The weights win at every size (-2.9 bits on 0.5B, -2.5 on 1.5B).
  - W2: context on top of the tuned coder changes the rate by +0.02 bits on 7B and at most -0.06 on the smaller
    coders.
  - W3: tuning shrinks the 0.5B-7B gap from 3.18 to 2.56 bits (difference -0.62, CI [-0.81, -0.45]).
  - W4 so far: the best epoch is 1 of 3 on 7B and 2 of 3 on the smaller coders in every seed, and the third epoch
    always hurts. Tuning also makes C1's prompt as good as the header. Seeds agree within 0.1 bit.
  - Meaning: an LLM sentence codec should spend its shared corpus on fine-tuning the coder, not on context.
- Housekeeping: the failed run's checkpoint (1.1 GB) was copied into the resumed run and then deleted. The lab uses
  2.2 GB of run storage, plus the cached 7B and 14B weights.

### Explored and launched
- Random-Ideas `2026-12-25-difflogic-sparsity-pareto` (PR #90): a pass-through prior on logic-gate logits gives a
  far better accuracy / live-gate front than narrower networks on MNIST.
  - A CIFAR-10 version would fit the small tier, but prior work is close: trained Top-K sparsity (arXiv 2511.12340)
    and SAT-based pruning (arXiv 2507.02585).
  - Noted under B2 in `HYPOTHESES.md` and not built: a run would need those as baselines to say anything new.
- **C1d (`experiments/c1d_llm_corpus_scaling`), new. Follow-up 3 of 3 on the C1 line, and the only follow-up
  launched today.**
  - Question: how many bits does each tenfold of shared corpus buy a tuned coder, and does more data close the size
    ladder? C1c's dev curves point to the 50k corpus as the limit.
  - Setup: nested corpora of 5k, 50k (C1c's), 500k and all 2.0M usable Tatoeba sentences, after removing every test
    and dev sentence up to case and punctuation. Qwen2.5 0.5B and 7B have 3 seeds each, and 1.5B has 1 seed. C1c's
    recipe is used, with the checkpoint picked over 10 dev checks.
  - Pre-stated, before any C1d run:
    - S1: on 7B, 500k is at least 1 bit cheaper than 50k (CI, every seed).
    - S2: the 0.5B-7B gap is smaller at 500k than at 50k.
    - S3: on 7B, the full corpus is at least 0.5 bit cheaper than 500k (one seed).
    - S4: descriptive.
    - Expected: S1 PASS, S2 FAIL, S3 uncertain.
  - Prior work: arXiv 2402.17193 fits a joint law of fine-tuning data and model size on downstream metrics. No sweep
    of a shared corpus against a codec's rate was found.
  - The tiny run passed in 4.8 min on a small GPU. Even there, the rate fell from 512 to 2048 training sentences
    (36.8 to 34.7 bits).
- **Strong GPUs: both slots used.**
  - Slot 1, the C1c resume, qualifies under rule (a): it scores a LoRA-tuned 14B LLM (30 GB of weights). It needs
    about 20 minutes.
  - Slot 2, C1d, qualifies under rule (a), since it fine-tunes Qwen2.5-7B, and under rule (b): an estimated 8 to 12 h
    on one 48 GB GPU, with 4M training sentences on 7B alone.
  - Both were waiting for a GPU at the end of the session.
- **Small tier: empty**, for the fifth day. No open line has a small-model question worth a run, and the logic-gate
  idea needs stronger baselines first.

### Handoff for the next session
- **Running/queued** (ids in `QUEUE.md`): strong = 2 (the C1c 14B resume and C1d, both waiting at session end);
  small = 0.
- **Check next:**
  1. C1c resume: sync the final `summary.json`. Add the tuned 14B row to the report (W4) and rerun
     `make_figures.py` on the final summary. Then delete `ckpt/` and the 14B weights. Keep the 7B weights for C1d.
  2. C1d: when done, read `summary.json`, settle S1 to S3, describe S4 (bits per tenfold per model), and write
     `reports/<date>-c1d-llm-corpus-scaling` with a figure of rate against log corpus size.
     - If it hits the 24 h limit or is preempted past its retry: submit the same command, and copy the old `ckpt/`
       into the new run dir while the new job is still waiting. The run dir is per job.
     - Then delete the adapters and the 0.5B, 1.5B and 7B weights.
  3. After C1d the C1 line is closed (4 experiments). Add it to "Needs the owner" with the case for continuing.
- **Needs the owner:**
  - **A direction for the strong GPUs after C1d.** It is the last experiment the C1 line allows. F1 is still the only
    proposal at the 1 B scale.
  - **F1:** is it a new line, or part of the closed weak-label line?
  - Closed lines, with the case for continuing given in the 2026-12-22 entry: D1, weak-label T-F E1 to E13, the TF-SED
    short paper and the DESED audio for E11, and the A1 listening test.
- **Known problems:** scoring long-vocabulary logits for many short sequences at once can exhaust a 48 GB GPU; later
  runs set a smaller scoring batch. Strong GPUs mean long waits behind other users' jobs. Three machines in the
  48 GB pool stay excluded for GPU memory errors.
- **Confidentiality:** grep clean apart from the known dataset-filename false positives.

## 2026-12-24 (daily orchestrator): C1b settled (X1 PASS, X2 FAIL, X3 FAIL): a shared corpus helps an LLM coder only as free context; C1c (the corpus in the weights against in the context) launched on one strong GPU

Start state: compute reachable. The resubmitted C1b run had started overnight and completed in 1 h 51 min. No other
lab job was running. Others' jobs were left alone.

### Results and verdicts
- **C1b: X1 PASS, X2 FAIL, X3 FAIL, as expected before the run.** Report `reports/2026-12-24-c1b-llm-context-codec`,
  one figure.
  - X1: Qwen2.5-0.5B with 128 corpus sentences in its context codes a sentence in 44.0 bits, 4.2 bits below 7B with
    C1's prompt (CI [-4.7, -3.7]). Free context saves 7.4 to 9.5 bits on every coder. That is more than going from
    0.5B to 14B under the prompt (1.9 bits).
  - X2: sending the index of a similar corpus sentence costs +5.8, +7.9 and +9.0 bits on 7B (codebooks of 256, 4096
    and 50k). With the index not charged, the neighbour saves 2.2 to 6.6 bits, which is 27 to 42 % of what the index
    costs. A per-sentence fallback with a flag bit still loses 0.5 bits. Same on all four coders.
  - X3: decoder-side prefix retrieval saves 0.2 bits (CI below 0, but a fifth of the 1-bit bar). Hit rates were 87 %
    and 60 %, so the test was not starved of matches.
  - X4: under 128 in context the rate falls 44.0 -> 42.1 -> 40.7 -> 40.3 bits from 0.5B to 14B. Under the bare prompt
    14B is 1.5 bits worse than 7B.
  - Meaning: the gist codec's central move, spending bits on an index into a shared corpus, has no value once an LLM
    does the coding. The corpus is worth a lot only as free context.
- Housekeeping: deleted the C1b checkpoints and the 7B / 14B weights (43 GB). Both were then downloaded again for
  C1c; delete them once C1c is collected.

### Explored and launched
- Random-Ideas `2026-12-24-horn-split-rule-companding` (PR #89): split two-constraint thresholds and a companded
  reference for the horn background matcher. CPU signal processing with small gradient-boosted models, so not a GPU
  candidate.
- **C1c (`experiments/c1c_llm_corpus_weights`), new. Follow-up 2 of 3 on the C1 line, and the only follow-up launched
  today.**
  - Question: put the same shared corpus into the coder's weights (a LoRA fine-tune, shared in advance like the corpus
    itself) instead of its context. Is that better, do the two add up, and does tuning flatten the size ladder?
  - Arms: Qwen2.5 0.5B / 1.5B / 7B with 3 fine-tuning seeds each, and 14B with 1 seed. Base and tuned coders are
    scored under C1's prompt, the header alone, and 32 and 128 in-context corpus sentences. The epoch is picked on a
    disjoint dev slice.
  - Pre-stated, before any C1c run:
    - W1: on 7B, tuned + header beats base + 128 in context (CI below 0, every seed).
    - W2: tuned + 128 in context beats the better of those two by at least 1 bit.
    - W3: tuning shrinks the 0.5B-7B gap.
    - W4: descriptive.
    - Expected: W1 PASS, W2 FAIL, W3 uncertain.
  - Prior work (searched today): FineZip (arXiv 2409.17141) tunes on the very data it compresses, and domain LoRA
    coders (arXiv 2604.02343) fit adapters to a domain. No head-to-head of one shared corpus in the weights against in
    the context, across model sizes, was found.
  - The tiny run (0.5B, 2048 training sentences, 1 epoch, 24 test sentences) passed in 3.4 min on a small GPU. One
    epoch on that slice already matched 32 in-context examples. The collect step was also checked on synthetic inputs
    for the 7B criteria. LoRA is written by hand; no extra package is needed.
- **Strong GPUs: one slot used, one left empty.**
  - C1c qualifies under rule (a): it fine-tunes 7B and 14B LLMs, whose frozen weights alone take 15 and 30 GB of GPU
    memory. It is short (an estimated 3 to 5 h), and this is said plainly: it qualifies by model size, not by length.
  - The second slot stays empty on purpose. No other qualifying experiment is ready, and F1 still waits on the owner.
- **Small tier: empty**, for the fourth day. No small-model follow-up on an open line has an open question worth a
  run (see the 2026-12-23 entry).

### Handoff for the next session
- **Running/queued** (ids in `QUEUE.md`): strong = 1 (C1c, waiting for a GPU at the end of this session); small = 0.
- **Check next:**
  1. C1c: read `summary.json`, settle W1 to W3, report W4 (selected epochs, adapter sizes, the prompt arm under
     tuning), and write `reports/<date>-c1c-llm-corpus-weights` with a figure. Then delete the adapters in `ckpt/`
     and the 7B and 14B weights. If the 14B fine-tune runs out of memory, resubmit with `C1C_BATCH=4` (it resumes).
     If it hits a hardware fault, resubmit with that machine excluded.
  2. The C1 line has one follow-up left after C1c. Pick it from the C1c result. Candidates: a longer or harder
     corpus where a neighbour might carry more, or a lossy arm on top of the tuned coder.
  3. If the owner approves F1, build it and tiny-test it at 0.5B on a small GPU first.
- **Needs the owner:**
  - **A direction for the strong GPUs.** C1 is the only open line that needs them, and it has one follow-up left
    after C1c. F1 is the standing proposal; the backlog has nothing else at the 1 B scale.
  - **F1:** is it a new line, or part of the closed weak-label line?
  - Closed lines, with the case for continuing given in the 2026-12-22 entry: D1 (one run at IPC 50 with a second
    kernel family), weak-label T-F E1 to E13 (E13 is the one missing control; two strong GPUs for about 10 h), the
    TF-SED short paper and the DESED audio for E11, and the A1 listening test.
- **Known problems:** importing `peft` on the cluster hung, so C1c avoids it. Strong GPUs still mean long waits
  behind other users' jobs. Three machines in the 48 GB pool stay excluded for GPU memory errors.
- **Confidentiality:** grep clean apart from the known dataset-filename false positives.

## 2026-12-23 (daily orchestrator): no verdicts; C1b lost to a hardware fault and resubmitted; F1 (LLM analogue of the anchor result) proposed to the owner; one strong slot used, one empty

Start state: compute reachable. No lab job was running. Others' jobs were left alone.

### Results and verdicts
- **None today.** The C1b run queued yesterday started overnight and died after 4 minutes on an uncorrectable GPU
  memory error, a hardware fault on the machine it landed on and not a bug in C1b. Only the test-sentence file had
  been written, so no arm had results.
- Resubmitted with the faulty machines excluded. It has been waiting for a GPU behind other users' work for the whole
  session. A second copy on another 48 GB GPU type was tried so it could start sooner, then cancelled: it was also
  waiting, and two copies left running overnight could both start and waste a strong GPU.

### Explored and launched
- Random-Ideas `2026-12-23-nnb-multiseed-labels` (PR #88): averaged, significance-gated rollout labels for the
  network-growth controller limit the damage but never beat the warm start. CPU-scale with a tiny MLP, and its
  large-scale version is B5, which is deprioritised for prior work. Not a GPU candidate.
- **F1 (new candidate, not built, needs the owner).** Does fine-tuning a 1.5B or 7B LLM on document labels erase its
  token-level evidence localisation (scored against human evidence spans), and does a mild L2-SP anchor keep it? It
  is the text counterpart of the E3 / E9 / E12 result and would qualify for the strong GPUs by model size.
  - Prior work searched today: arXiv 2601.11625 tracks explanation drift during fine-tuning; ER-Test
    (arXiv 2205.12542) and arXiv 2407.16693 test explanation-regularised training. No test of a plain parameter
    anchor as a way to keep attributions was found.
  - Not built, because it carries a result from the closed weak-label line into a new modality. Whether that counts
    as a new line is the owner's call. Added to `HYPOTHESES.md`.
- No follow-up was launched on any line. C1's next step waits on the C1b result. B4, B8 and A3 have follow-ups left,
  but their reports name no open question worth a run: B8 found no headroom over a single class mean, and A3's
  remaining direction is covered by published negative results for open-weight models.
- **Strong GPUs:** one slot holds C1b, which is still waiting to start. It qualifies under rule (a): the 7B and 14B
  coders need about 15 and 30 GB for their weights alone. The second slot is empty on purpose, because no other
  qualifying experiment is ready.
- **Small tier: empty**, for the third day.

### Handoff for the next session
- **Running/queued** (ids in `QUEUE.md`): strong = 1 (C1b, waiting for a GPU); small = 0.
- **Check next:**
  1. C1b: if it has finished, settle X1 to X3, describe X4, write `reports/<date>-c1b-llm-context-codec` with a
     figure, then delete the checkpoints and the 7B and 14B weights. If it failed again on a hardware error, resubmit
     with that machine excluded as well. If the 14B coder runs out of memory, use the smaller token budget noted in
     `QUEUE.md`.
  2. Decide the next C1 follow-up (two left) from the C1b result.
  3. If the owner approves F1, build it and tiny-test it at 0.5B on a small GPU first.
- **Needs the owner:**
  - **A direction for the strong GPUs.** F1 is today's proposal. Apart from it, the backlog has no item that needs a
    model of about 1 B parameters, and the daily Random-Ideas runs are CPU-scale by design.
  - **F1:** is it a new line, or part of the closed weak-label line?
  - Closed lines, with the case for continuing given in the 2026-12-22 entry: D1 (one run at IPC 50 with a second
    kernel family), weak-label T-F E1 to E13 (E13 is the one missing control; two strong GPUs for about 10 h), the
    TF-SED short paper and the DESED audio for E11, and the A1 listening test.
- **Known problems:** a third machine in the 48 GB pool now throws GPU memory errors. Long waits for strong GPUs
  behind other users' jobs.
- **Confidentiality:** grep clean apart from the known dataset-filename false positives.

## 2026-12-22 (daily orchestrator): D1d settled (S1 PASS on CIFAR-10, FAIL on CIFAR-100; S2 FAIL): label size is a partial mediator, D1 line closed; C1b (corpus as context for an LLM coder, 0.5B to 14B) launched on one strong GPU

Start state: compute reachable. No lab jobs were running. Both D1d runs had completed (3.1 h and 8.5 h). Others'
jobs were left alone.

### Results and verdicts
- **D1d: S1 PASS on CIFAR-10, FAIL on CIFAR-100; S2 FAIL on both. The "noise helps by keeping the labels small"
  reading is not supported as stated.** Report `reports/2026-12-22-d1d-krr-size`, one figure.
  - S1, CIFAR-10 (2 of 3 pass): holding the 8-net labels at the 2-net size during learning gives back 53 % of the
    2-net − 8-net gap on the ConvNet (+0.61 pt, 10/10) and 70 % on the MLP (+1.31 pt, 9/10). The ViT gap is 0.5 pt
    and nothing is recovered.
  - S1, CIFAR-100 (0 of 3 pass): size control helps the ViT by +1.7 pt (10/10) and the MLP by +0.8 pt (9/10), but
    that is 35 % and 25 % of gaps of 4.8 and 3.3 pt.
  - S2: a rescale after learning recovers a fifth of the gap at best (0 of 3 on both datasets). The constraint has
    to act while the labels are learned.
  - CIFAR-100 ConvNet-128, where 8 nets beat 2: every size control removes most of the advantage (34.5 → 32.5 to
    33.1, against 32.7 for 2 nets).
  - Diagnostic: on CIFAR-100 the 8-net KRR predictor is less accurate than the 2-net one (0.295 against 0.329), and
    the size cap closes half of that (0.312). Part of the 8-net loss is in the label learning itself.
  - Meaning: label size is a real but partial mediator, and it carries the own-architecture against transfer trade
    in both directions.
- **The D1 line is closed** (D1, D1b, D1c, D1d). Nothing more is built on it without the owner.
- Housekeeping: deleted the checkpoints of both D1d runs and of today's tiny runs.

### Explored and launched
- Random-Ideas `2026-12-22-trig-prewhiten-track` (PR #87): AR prewhitening and a Kalman tracker for the per-partial
  octave effect in pink noise. CPU signal processing with no learned model, so not a GPU candidate.
- **C1b (`experiments/c1b_llm_context_codec`), new. Follow-up 1 of 3 on the C1 line, and the only follow-up launched
  today.**
  - Question: C1 coded sentences under an LLM with a one-line prompt and threw the gist codec's 50k-sentence corpus
    away. Do the two codebooks add up?
  - Arms, lossless bits per sentence on C1's 1012 test sentences, Qwen2.5 0.5B / 1.5B / 7B / 14B:
    - C1's prompt;
    - 8, 32 or 128 random corpus sentences in the context (free, 3 draws);
    - a sent index of a similar corpus sentence from a codebook of 256, 4096 or all 50k sentences (charged 8, 12 or
      15.6 bits; the encoder tries the 4 nearest);
    - decoder-side retrieval of corpus sentences that start with the first 2 or 3 decoded tokens (free).
  - Pre-stated, before any C1b run:
    - X1: 0.5B with 128 in-context sentences costs no more than 7B with the bare prompt.
    - X2: on 7B a charged index is cheaper than the same context without it, for at least one codebook size.
    - X3: on 7B decoder-side retrieval gains at least 1 bit.
    - X4 (descriptive): the rate along the ladder to 14B, under context and under the prompt.
    - Expected: X1 PASS, X2 FAIL, X3 uncertain. X2 failing would say that the gist codec's central move, spending
      bits on a corpus index, has no value once an LLM does the coding.
  - Prior work (searched today): LLMZip (arXiv 2306.04050), "Language Modeling Is Compression" (arXiv 2309.10668),
    domain LoRA coders (arXiv 2604.02343), Nacrith (arXiv 2602.19626), kNN-LM. No test was found of a charged
    retrieval index against free in-context corpus samples for single short sentences.
  - The tiny run (0.5B coder, 24 sentences) passed in about 2 minutes on a small GPU and computed every arm and
    criterion. A first tiny run failed on a missing package; the retriever now uses plain `transformers`.
- **Strong GPUs: one slot used, one left empty.**
  - C1b qualifies under rule (a): the 7B and 14B language models need 15 and 30 GB of GPU memory for the weights
    alone, so they cannot run on an 11 GB GPU. The run is short (an estimated 3 to 5 h), and this is said plainly: it
    qualifies by model size, not by length.
  - The second strong slot stays empty. No other qualifying experiment is ready.
- **Small tier: empty.** No small-model experiment was ready on an open line, and none was built today; the session
  went to the D1d verdict and to building C1b.

### Handoff for the next session
- **Running/queued** (ids in `QUEUE.md`):
  - Strong = 1: C1b full run, queued at the end of this session (not yet started). It saves every arm of every
    model as it finishes; resubmitting the same command resumes it.
  - Small = 0.
- **Check next:**
  1. C1b: read `summary.json`, settle X1 to X3 on the 1012-sentence set, report X4 and the core-92 numbers, write
     `reports/<date>-c1b-llm-context-codec` with a figure. Check that the decoder-side retrieval hit rate
     (`pref_hit`) is high enough for X3 to be a fair test. Then delete the checkpoints and the 7B and 14B weights.
  2. If the 14B coder runs out of memory, resubmit with a smaller token budget (see `QUEUE.md`).
  3. The C1 line has two follow-ups left after C1b. Decide the next one only after reading the C1b result.
  4. Open lines with follow-ups left: B4, B8 and A3 have three each; B1 has one. The small tier has nothing queued.
- **Needs the owner:**
  - **A direction for the strong GPUs.** C1b is the first qualifying run since 2026-12-17, and it is short. The
    backlog has no other large-model hypothesis, and the daily Random-Ideas runs are CPU-scale by design. A topic or
    two that truly needs an LLM or another large model would keep the strong slots in real use.
  - **D1 line (closed today).** The case for continuing: D1b to D1d give a consistent mechanism (redraw the kernel;
    the number of nets trades own-architecture fit against transfer; label size carries part of it) at IPC 10 with
    one kernel family. One run at IPC 50 with a second kernel family and a longer 8-net schedule would be needed
    before writing it up.
  - **Weak-label T-F line (E1-E13, closed).** The case for continuing: E13 (AST from ImageNet DeiT, built and
    smoke-tested) is the one missing control for the "anchor helps unless the grid is already label-fine-tuned"
    claim. It needs two strong GPUs for about 10 h and qualifies by run length.
  - The TF-SED short-paper decision, and whether to fetch the DESED audio for E11.
  - **A1 watermark line (closed).** The listening test.
- **Known problems:** the tiny check of C1b needed a second submission (missing package). Queue checks worked.
- **Confidentiality:** grep clean apart from the known dataset-filename false positives.

## 2026-12-21 (daily orchestrator): D1b final (R1 PASS, R2 PASS on both datasets); D1c settled (N2 FAIL: kernel noise is not a ridge); D1d (label size) launched; strong GPUs left empty

Start state: compute reachable. No lab jobs were running. D1b on CIFAR-100 (35 h) and both D1c runs (3.6 h and
10.4 h) had completed. Others' jobs were left alone.

### Results and verdicts
- **D1b final: R1 PASS, R2 PASS on CIFAR-10 and CIFAR-100.** Report `reports/2026-12-20-d1b-krr-redraw` (extended).
  - CIFAR-100, R1: a fresh pair of random nets per step beats one fixed pair by +2.4 (ConvNet), +3.5 (ResNet-18),
    +8.6 (ViT) and +4.3 pt (MLP), all 10/10. Four of four students pass.
  - CIFAR-100, R2: the student mean rises 18.9 → 22.4 → 23.6 → 23.6 along 1 fixed pair → 4 → 32 → fresh. Four pairs
    are not enough for the ViT and MLP here; 32 pairs match a fresh pair per step.
  - R3 (descriptive): 8 fresh nets per step lose to 2 on ResNet-18, ViT and MLP (−0.5, −4.8, −3.3 pt, 10/10) but
    **win on the ConvNet-128 student (+1.8 pt, 10/10)**, the architecture of the kernel's own nets.
  - The single fixed pair overfits its kernel by 7 pt of KRR validation accuracy on CIFAR-100 (1.2 pt on CIFAR-10).
- **D1c: N1 PASS on CIFAR-10, FAIL on CIFAR-100; N2 FAIL on both. The "noise acts as a ridge" reading is refuted.**
  Report `reports/2026-12-21-d1c-krr-noise`, one figure.
  - N2: a 10× larger ridge leaves the 8-net labels unchanged or worse (0.0 to −1.3 pt), and 100× costs another 1 to
    3 pt. Zero of three students recover any of the gap, on both datasets.
  - N1, CIFAR-10: student mean 33.7 → 33.2 → 32.1 for 1 → 2 → 8 nets. One net beats 8 by 1.5 pt (ConvNet) and 3.0 pt
    (MLP), 10/10.
  - N1, CIFAR-100: the order breaks. Two nets (24.1) beat one (23.2), and the ConvNet-128 student prefers more nets
    at every step (30.3 → 32.7 → 34.5). The ViT and MLP still prefer few nets (1 net beats 8 by 3.3 and 4.7 pt).
  - Diagnostics: label size grows with the nets per kernel and again with the ridge (the labels grow to undo the
    shrinkage of the solve). Label size tracks the loss on the ViT and MLP in every arm.
  - Meaning: the noise level trades fit to the kernel's own architecture against transfer to other architectures.
    An explicit ridge is not a substitute for the noise.
- Housekeeping: deleted the checkpoints of the three finished runs and of today's tiny run. Lab storage is 1.2 GB.

### Explored and launched
- Random-Ideas `2026-12-21-moe-embed-atoms` (PR #86): a load cap, SimCLR atoms and conflict colouring all fail to
  beat the earlier pixel-atom router on the 6-domain image mix. CPU-scale, and its large-scale version is B3, which is
  dropped for prior work (DEMix, c-BTM). Not a GPU candidate.
- **D1d (`experiments/d1d_krr_size`), new. Follow-up 3 of 3 on the D1 line, and the only follow-up launched today.**
  - Question: does the kernel noise help because it keeps the labels small?
  - Arms, all redrawing the nets each step at ridge 1e-3: 2 nets; 8 nets; 8 nets rescaled after learning to the
    2-net label size; 8 nets with the mean label size capped at the 2-net size during learning; 8 nets with every
    label row clipped to that size during learning. CIFAR-10/100, IPC 10, ConvNet / ViT / MLP students, 10 paired runs
    per cell.
  - Pre-stated, before any D1d run:
    - S1: the size-controlled arm picked on the selection set recovers at least half of the fresh2 − fresh8 gap on
      ≥ 2 of 3 students, per dataset.
    - S2 (descriptive): the same for the plain rescale after learning.
  - Prior work: Label Solve (arXiv 2011.00050) and "supervision complexity" (arXiv 2301.12245) are the closest. No
    test of a label-size constraint during KRR label learning was found.
  - The tiny run passed in 2.5 minutes and computed both criteria. Full runs: one small GPU per dataset.
- **Strong GPUs: left empty on purpose, fourth day.**
  - The backlog still has no `todo` item that needs a model of about 1 B parameters or a long single run.
  - Candidate examined today and rejected: a C1 follow-up that sends a keyword skeleton and lets a 7B model rebuild
    the sentence (the decode-time repair idea of Random-Ideas PR #82). C1 already showed the lossy floor is set by
    the short test sentences (39 bits against 44 lossless), and lossy LLM text compression is covered by the papers
    listed in the C1 report. It would be a small increment in a covered area. It was rejected on that reasoning; no
    new literature search was run for it today.
  - D1d is small models only, so it runs on the small tier.

### Handoff for the next session
- **Running/queued** (ids in `QUEUE.md`):
  - Strong = 0.
  - Small = 2: D1d CIFAR-10 (about 4 h) and CIFAR-100 (about 10 h). One small slot is free.
- **Check next:**
  1. D1d: read each `summary.json`, settle S1 per dataset, report S2 and the CIFAR-100 ConvNet cell, write
     `reports/<date>-d1d-krr-size`, delete the checkpoints.
  2. **The D1 line is closed after D1d** (4 experiments). Build nothing more on it without the owner.
  3. Open lines with follow-ups left: B4, B8, C1 and A3 have three each; B1 has one.
  4. Strong GPUs: still no qualifying experiment. See "Needs the owner".
- **Needs the owner:**
  - **A direction for the strong GPUs.** Empty since 2026-12-18. The backlog has no large-model hypothesis left and
    the daily Random-Ideas runs are CPU-scale by design. A topic or two that truly needs an LLM or another large
    model would unblock them.
  - **D1 line (closed once D1d ends).** The case for continuing: D1b to D1d give a consistent mechanism story
    (redraw the kernel; the noise level trades own-architecture fit against transfer) at IPC 10 only. One more run
    at IPC 50 and a second kernel family would be needed before writing it up.
  - **Weak-label T-F line (E1-E13, closed).** The case for continuing: E13 (AST from ImageNet DeiT, built and
    smoke-tested) is the one missing control for the "anchor helps unless the grid is already label-fine-tuned"
    claim. It needs two strong GPUs for about 10 h and qualifies by run length.
  - The TF-SED short-paper decision, and whether to fetch the DESED audio for E11.
  - **A1 watermark line (closed).** The listening test.
- **Known problems:** none today. Queue checks with narrow, time-limited queries worked.
- **Confidentiality:** grep clean apart from the known dataset-filename false positives.

## 2026-12-20 (daily orchestrator): D1b on CIFAR-10: R1 PASS, R2 PASS, but a less noisy kernel hurts; D1c (kernel noise against ridge) launched; strong GPUs left empty

Start state: compute reachable. D1b on CIFAR-10 had completed (15 h). D1b on CIFAR-100 was still running at 24 h, with
210 of 240 final runs done (only three ResNet-18 arms left). Others' jobs were left alone.

### Results and verdicts
- **D1b, CIFAR-10 (interim): R1 PASS, R2 PASS.** Report `reports/2026-12-20-d1b-krr-redraw`, two figures.
  - R1: a fresh pair of random nets per step beats one fixed pair by +2.1 (ConvNet), +1.4 (ResNet-18), +1.0 (ViT) and
    +1.7 pt (MLP), 9 to 10 wins out of 10. Three of four students clear the 1 pt bar; the ViT is at +0.99.
  - R2: the student mean rises 31.1 → 32.3 → 32.5 → 32.7 along 1 fixed pair → 4 → 32 → fresh. Four distinct pairs
    already give most of the gain.
  - R3 (descriptive) goes against the simple reading: 8 fresh nets per step is **worse** than 2 fresh nets on every
    student (−0.5 to −1.9 pt, 8 to 10 losses out of 10). On ResNet-18 and the MLP it is no better than one fixed pair.
  - Diagnostics: the fixed pair overfits its kernel (1.2 pt better under its own pair than under new ones). The
    8-net arm does not overfit and its own KRR predictor is as accurate as the 2-net arm's, but its labels are the
    largest (row norm 0.90 against 0.74).
  - Meaning: there are two effects. Labels overfit a single fixed kernel, and a few distinct kernels cure that.
    Separately, a kernel averaged over more nets gives larger labels that transfer worse, as in Random-Ideas PR #84.
  - The full verdict needs CIFAR-100. No verdict is claimed for it yet.
- Housekeeping: deleted the checkpoints of the finished CIFAR-10 run and of today's tiny runs. Lab storage is 1.2 GB.

### Explored and launched
- Random-Ideas `2026-12-20-cqt-fp-consistent-calib` (PR #85): three attempts to stop the CQT fingerprint's decay with
  corpus size all fail (strict "found" rule, calibrated local score, cap 32). CPU-scale retrieval with no learned
  model, so not a GPU candidate.
- **D1c (`experiments/d1c_krr_noise`), new. Follow-up 2 of 3 on the D1 line, and the only follow-up launched today.**
  - Question: is the estimation noise of a two-net kernel acting like extra ridge on the KRR solve?
  - Arms, all redrawing the nets each step: 1, 2 or 8 nets per kernel at ridge 1e-3; 8 nets at ridge 1e-2 and 1e-1;
    2 nets at ridge 1e-2 (descriptive). CIFAR-10/100, IPC 10, ConvNet / ViT / MLP students, 10 paired runs per cell.
    ResNet-18 is left out to fit the compute.
  - Pre-stated, before any D1c run and before D1b's CIFAR-100 result:
    - N1: student mean ordered fresh1 ≥ fresh2 ≥ fresh8, and fresh1 beats fresh8 by ≥ 1 pt (≥ 8/10 wins) on ≥ 2 of 3
      students.
    - N2: the ridge variant of fresh8 picked on the selection set recovers at least half of the fresh2 − fresh8 gap
      on ≥ 2 of 3 students.
  - Prior work: the implicit ridge of random-feature models is known for regression itself (arXiv 2002.08404). RFAD
    (arXiv 2210.12067) treats the finite-width error as a cost. No test was found for labels learned through the kernel.
  - Two tiny runs passed (2 to 3 min); the second one exercised both criteria. Full runs: one small GPU per dataset.
- **Strong GPUs: left empty on purpose, second day.**
  - The backlog still has no `todo` item that needs a model of about 1 B parameters or a long single run (B2, B3, B5
    are covered by prior work; B6 is manual; E13 and E11 are on a closed line).
  - One large-model candidate was examined and rejected: open-weight LLMs writing network weights directly
    ("weight-space programming", a follow-up on the A3 line). The area filled up in November. WeightBench (arXiv
    2611.18553) scores its one open-weight model at 0.000 on the write track against 0.83 for the best closed model.
    A replication (arXiv 2611.21449) has a 27B open model averaging under 5 on three MinAtar games against about 450.
    A local 7B to 32B ladder would repeat a known floor. Recorded in `HYPOTHESES.md` under A3.
  - D1c is small models only, so it runs on the small tier.

### Handoff for the next session
- **Running/queued** (ids in `QUEUE.md`):
  - Strong = 0.
  - Small = 3: D1b CIFAR-100 (about 11 h left), D1c CIFAR-10 (about 12 to 15 h), D1c CIFAR-100 (about 20 to 30 h).
- **Check next:**
  1. D1b CIFAR-100: read `summary.json`, settle R1 and R2, rerun `make_figures.py` with both summaries, and turn the
     interim report into the final one (verdict line, CIFAR-100 tables, caveats). Delete the checkpoints.
  2. D1c: settle N1 and N2 per dataset as each job ends; write `reports/<date>-d1c-krr-noise`.
  3. The D1 line has one follow-up left after D1c. Do not spend it before both D1b and D1c are complete.
  4. Strong GPUs: still no qualifying experiment. See "Needs the owner".
- **Needs the owner:**
  - **A direction for the strong GPUs.** The backlog has had no large-model hypothesis since C1 and A3 were settled,
    and the daily Random-Ideas runs are CPU-scale by design. Two strong slots have been empty since 2026-12-18. A
    topic or two that truly needs an LLM or another large model would unblock them.
  - **Weak-label T-F line (E1-E13, closed).** The case for continuing: E13 (AST from ImageNet DeiT, built and
    smoke-tested) is the one missing control for the "anchor helps unless the grid is already label-fine-tuned"
    claim. It needs two strong GPUs for about 10 h and qualifies by run length.
  - The TF-SED short-paper decision, and whether to fetch the DESED audio for E11.
  - **A1 watermark line (closed).** The listening test.
  - Weight-space programming with open-weight models: not built (see above). Say so if it is wanted anyway.
- **Known problems:** the first queue check of the session hung for over two minutes (a wide job-history query);
  narrower queries with time limits worked. Nothing else.
- **Confidentiality:** grep clean apart from the known dataset-filename false positives.

## 2026-12-19 (daily orchestrator): E12 closed (K1 PASS, K2 PASS): the mild anchor helps on the self-supervised AudioMAE; D1b (kernel redraw in KRR label learning) launched; strong GPUs left empty

Start state: the compute side was reachable again. No lab jobs were running. All six E12 jobs had completed. Others'
jobs were left alone.

### Results and verdicts
- **E12 closed: K1 PASS, K2 PASS.** Report `reports/2026-12-19-e12-tfsed-mae-ssl`, with a dose figure that puts the
  self-supervised AudioMAE next to E10 and the two AST checkpoints.
  - The selected α = 0.03 (picked on set 0, +0.010) beats frozen by **+0.012** weak IoU on set 100 (5/5 seeds).
  - It beats unanchored fine-tuning by **+0.063** (5/5).
  - Every α from 1 to 0.01 beats frozen on both sets. Unanchored fine-tuning loses 0.051.
  - Against movement, the curve lies on the AST curves (about +0.01 between 2e-4 and 1.3e-3). The label-fine-tuned
    AudioMAE of E10 stays below zero over the same range.
  - Limit: the best anchored self-supervised model (0.227) still trails the *frozen* label-fine-tuned AudioMAE (0.245).
  - Meaning: the post-hoc reading of E10 holds. The anchor helps unless the grid has already been shaped by label
    fine-tuning on this architecture. The method claim is "depends on the pretraining stage", not "AST only".
- Housekeeping: deleted the E12 checkpoints. Also deleted the per-config checkpoint folders of E10 (37 GB) and E9.
  The 12-17 clean-up had missed them because it removed only the top-level checkpoint folders. Lab storage is 1.2 GB.

### Explored and launched
- Random-Ideas `2026-12-19-dd-krr-kernel` (PR #84), MNIST: MLP-family kernels do not make better labels for the MLP
  student. An exact, noise-free MLP-NNGP kernel makes *worse* labels than its random-feature version (−2.1 to −2.7 pt
  on all students), even though its own KRR predictor is more accurate. The run read this as regularisation from
  redrawing the random features, but did not test it.
- **D1b (`experiments/d1b_krr_redraw`), new. It is the first follow-up on the D1 line, the only follow-up launched today.**
  - It tests that reading on CIFAR-10/100 at IPC 10, using D1's images, students and training. Only the kernel sampling
    during label learning changes:
    - fresh 2 nets per step (the D1 recipe)
    - 32, 4 or 1 fixed pairs, cycled
    - fresh 8 nets per step (lower per-step noise)
  - It also logs a KRR self-check under the label set's own kernels against new kernels.
  - Pre-stated criteria:
    - R1: fresh2 beats fixed1 by ≥ 1 pt (≥ 8/10 wins) on ≥ 3 of 4 students, on both datasets.
    - R2: the student-mean accuracy does not decrease from fixed1 to pool4 to pool32 to fresh2.
  - Prior work: RFAD (arXiv 2210.12067) and FRePo (arXiv 2206.00719, a model pool against memorising one network).
    Neither isolates the number of distinct kernels in label-only learning, or its effect on transfer across students.
  - The tiny run passed in under 2 minutes. Full runs: one small GPU per dataset, about 12 to 15 h.
- **Strong GPUs: left empty on purpose.**
  - No `todo` hypothesis or open-line follow-up needs a model of about 1 B parameters or more, or a run above 11 GB or
    6 h. Each open line was checked:
    - B2, B3 and B5 are covered by prior work.
    - A3 is a clean negative, and a larger generator did not help.
    - C1 is settled, and a larger coder buys one or two bits.
    - D1b, B1, B4 and B8 use small models.
  - The only ready experiment that would qualify (by run length) is E13, which is on a closed line.
- E13 was not submitted (weak-label line closed by the owner rule of 2026-12-18).

### Handoff for the next session
- **Running/queued** (ids in `QUEUE.md`):
  - Strong = 0.
  - Small = 2: D1b CIFAR-10 and CIFAR-100, running, about 12 to 15 h each.
- **Check next:**
  1. When D1b finishes, read each job's `summary.json`, settle R1 and R2 per dataset, and report R3 (fresh8) and the
     KRR self-check. Write `reports/<date>-d1b-krr-redraw` and delete the checkpoints.
  2. Strong-GPU candidates: look for a new direction that truly needs a large model. Leave the slots empty until one
     is designed and tiny-tested.
  3. One small slot is free. Allowed: one follow-up per open line per day (B1 has one left; B4, B8, C1 and A3 have three each).
- **Needs the owner:**
  - **Weak-label T-F line (E1-E13, closed).** The case for continuing: E12 turned the method claim from "AST only" into
    "the anchor helps unless the grid is already label-fine-tuned". E13 (AST from ImageNet DeiT, built and
    smoke-tested) is the one missing control. It needs two strong GPUs for about 10 h, and a short paper could then
    report the fragility result and the conditional anchor result together.
  - The TF-SED short-paper decision.
  - Whether to fetch the DESED audio for E11.
  - **A1 watermark line (closed).** The listening test.
- **Known problems:** none new. Compute access worked all session today.
- **Confidentiality:** grep clean apart from the known dataset-filename false positives.

## 2026-12-18 (daily orchestrator): compute unreachable again; no verdicts, no launches; E13 (AST from ImageNet DeiT, no audio training) built and smoke-tested

Start state: unknown. The compute side timed out on every try (five over the session), while the rest of the network
worked. No job state was checked, no results were synced and nothing was submitted. Expected state, per 2026-12-17: the
five E12 jobs have most likely finished.

### Results and verdicts
- None today: the E12 results could not be fetched.

### Explored and built
- Random-Ideas `2026-12-18-beep-gate-hysteresis` (PR #83): a hysteresis gate removes about three quarters of the
  gating loss on real alarms (−1.07 → −0.25 dB). Calibrating on real-world negatives gives 6.1 % test FPR at a 5 %
  target. A negative result: one pass over 30 s streams raises FPR from 0.06 to 0.16. This is a CPU-scale detector,
  so not a GPU candidate.
- **E13 built (`experiments/e13_tfsed_ast_deit`).** It is the AST counterpart of E12: the exact E9 AST architecture,
  initialised from ImageNet DeiT-B/16-384 by the AST paper's recipe, with no audio training.
  - Question: does E9's anchor gain need AST's AudioSet-trained grid?
  - The bench gained `E2_AST_INIT=deit`. The patch kernel is summed over RGB. The 24 × 24 position grid is interpolated
    in time and centre-cropped in frequency.
  - Pre-stated, as in E12 (best α picked on set 0, tested on set 100):
    - J1: the selected α beats frozen by ≥ +0.01 weak IoU (> 0 on ≥ 4/5 seeds).
    - J2: it beats unanchored ft by the same bar.
  - The criteria were written before the E12 result was seen.
  - Conversion checked against the AudioSet AST (which started from the same conversion):
    - All 199 tensors map.
    - Position grid cosine 0.85.
    - Patch kernel cosine 0.999 at matching scale.
  - A tiny run (sp1, 2 seeds, synthetic ESC-50 stand-in) passed end to end on the workstation CPU. Movement is measured
    from the DeiT weights.
  - Prior work: ImageNet initialisation is crucial for AST tagging (arXiv 2104.01778) and falls short of in-domain
    pretraining (arXiv 2211.13189). No localisation or anchoring study from an image-only initialisation was found.

### Handoff for the next session
- **Running/queued:** unverified. Expected per 2026-12-17: E12 A, B (strong, about 9 h, finished) and E12 C, D, E
  (small, likely finished or close).
- **Check next:**
  1. Restore access, check the queue and sync.
  2. E12: run `e12_report.py` (command in `QUEUE.md`), settle K1 and K2, write `reports/<date>-e12-tfsed-mae-ssl`, and
     delete the checkpoints.
  3. E13: copy the staged DeiT weights to the data folder (command in `QUEUE.md`). Run the tiny job on a small GPU,
     then submit A and B on the two strong GPUs and C to E on the small tier. Submit as soon as the E12 slots are
     free; E13 does not depend on the E12 verdict.
- **Needs the owner:**
  - Compute access was down again today (as on 12-15 and 12-16). Please check the network path from the workstation.
  - The TF-SED short-paper decision.
  - Whether to fetch the DESED audio for E11.
  - A1: the listening test.
- **Known problems:**
  - On the workstation, Python's model-hub client fails TLS certificate checks (self-signed certificate in the
    chain), while command-line downloads work. Fetch weights from the command line.
  - Local smoke tests use a conda env with a newer transformers (5.1) than the compute side (4.48). The cluster tiny
    run is still needed.
- **Confidentiality:** grep clean apart from the known dataset-filename false positives.

## 2026-12-17 (daily orchestrator): compute back; E10 closed (R0 PASS, R1 FAIL, R2 FAIL): the mild-anchor gain does not replicate on AudioMAE; E12 (self-supervised AudioMAE) launched

Start state: the compute side was reachable again after two days down. No lab jobs were running. The E9 seed re-run and
all four E10 jobs had completed. Others' jobs were left alone.

### Results and verdicts
- **E9 completed (W1 still PASS).** The re-run seed 4 of α = 0.1 on set 300 gives +0.016, so set 300 is +0.014 with
  5/5 seeds. α = 0.1 now beats frozen on 40/40 seed × scene-set pairs on AST. Report and figure updated.
- **E10 closed: R0 PASS, R1 FAIL, R2 FAIL.** Report `reports/2026-12-17-e10-tfsed-mae-anchor`, with a dose figure next
  to the AST curves.
  - R0: unanchored fine-tuning loses 0.069 weak IoU on AudioMAE, as on AST.
  - R1: α = 0.1 − frozen = −0.003 / −0.002 on sets 0 / 100. R2: the selected α = 1 gives −0.001.
  - No anchor strength beats the frozen AudioMAE. Weak IoU falls steadily as the anchor loosens, even at movements
    where AST gains (−0.009 at 6.9e-4 movement, where AST 10-10 gains +0.015). Clip mAP still rises (0.80 → 0.81).
  - Meaning: the positive anchor result is specific to the AST recipe. The fragility under fine-tuning and the
    movement-dose relation hold on three backbones from two recipes.

### Explored and launched
- Random-Ideas `2026-12-17-gist-infill-decoder` (PR #82): a masked-LM repair step at decode time lets the gist codec
  drop its encoder guard (+0.14 usable share). CPU-scale codec with small judges, so not a GPU candidate.
- **E12 (`experiments/e12_tfsed_mae_ssl`), new.** It tests the post-hoc reading of E10 (a label-trained grid leaves
  nothing for the anchor to add) on the same AudioMAE before any label training. The bench gained
  `E2_MAE_VARIANT=pt`. Pre-stated criteria:
  - K1: the best α (selected on set 0) beats frozen by ≥ +0.01 on set 100.
  - K2: it also beats unanchored fine-tuning by ≥ +0.01.
  - Prior work: frozen MAE-style audio encoders are known to trail fine-tuning (arXiv 2504.12880). No anchoring or
    localisation study was found.
  - The tiny run passed (10.5 min). Full runs: two 48 GB GPUs (sets 0 and 100: frozen, ft, α = 1, 0.3, 0.1) and three
    11 GB GPUs (α = 0.03 and 0.01 on both sets, plus a descriptive set 200).
- Housekeeping: deleted the checkpoints of the E9 re-run and all E10 jobs. Lab storage is 41 GB.

### Handoff for the next session
- **Running/queued** (ids in `QUEUE.md`): strong = 2 (E12 A, B, queued at session end, about 9 h each). Small = 3
  (E12 C, D running; E pending).
- **Check next:**
  1. When E12 finishes, run `e12_report.py` (command in `QUEUE.md`) and settle K1 and K2. Add the curve to the E10
     figure and write `reports/<date>-e12-tfsed-mae-ssl`.
  2. Delete each finished config's checkpoints right away.
  3. If K1 and K2 pass, the TF-SED story is "the anchor helps when the grid is not yet label-shaped". A natural next
     test is AST from its ImageNet DeiT initialisation, before AudioSet training. If K1 fails, the gain is particular to
     AST, and the write-up should lead with the fragility result.
- **Needs the owner:**
  - The TF-SED short-paper decision. E10 narrows the method claim to AST, and the general result is the fragility.
  - Whether to fetch the DESED audio (from its original web sources, partly unavailable). E11 is still blocked on it.
  - A1: the listening test.
- **Known problems:** none new. Compute access dropped for two days (12-15, 12-16) and came back without any change on
  this side.
- **Confidentiality:** grep clean apart from the known dataset-filename false positives.

## 2026-12-16 (daily orchestrator): compute unreachable for a second day; no verdicts, no launches; E11 bench built and smoke-tested

Start state: unknown. The compute side timed out all session (three tries), so no job state was checked, no results
were synced and nothing was submitted. The last known state (2026-12-14) is still the working assumption.

### Results and verdicts
- None today: no new results could be fetched.

### Explored and built
- Random-Ideas `2026-12-16-horn-telephone-znorm` (PR #81): a telephone-like reference for the horn matcher's
  descriptor Z-norm gives +1.8 / +4.0 points of held-out recall (only the second model on 3/3 seeds), and the
  channel-aware same-horn constraint is a negative result. CPU-only threshold calibration, so no GPU candidate.
- **E11 built (`experiments/e11_tfsed_desed`).** `e11_bench.py` reuses the E2 model, head, loss, optimiser and L2-SP
  anchor unchanged and swaps in DESED data (10 s clips), plus time-only scoring.
  - Scoring rules fixed before any result: the gated mask's maximum over frequency, median-filtered over 0.43 s, is the
    frame score. PSDS1 uses `psds_eval` with 50 thresholds. Collar event F1 uses per-class thresholds chosen from clip
    tags only, on a fixed 20 % weak split. Clip mAP and F1 are also reported.
  - Validated end to end at tiny scale on a synthetic stand-in with the DESED file layout (`make_fake_desed.py`) and a
    2-layer random AST on CPU. On ground-truth scores the metric code gives PSDS1 = 1.0 and event F1 = 1.0.
  - Features are cached once and shared by all modes. Each seed resumes from its per-epoch checkpoint, and the
    checkpoint is deleted when the seed's result is written.

### Handoff for the next session
- **Running/queued:** unverified for the second day. Expected per 2026-12-14: strong = 2 (E10 A, B) and small = 3
  (E9 seed re-run, E10 C, D). All of them have most likely finished by now.
- **Check next:**
  1. Restore access. Check the queue and sync results.
  2. E9 seed re-run: re-run `e9_report.py` and update the W1 numbers.
  3. E10: run `e10_report.py`, settle R0 to R2, write the report, and delete the finished checkpoints.
  4. E11, once the DESED audio is on disk:
     - Run the tiny job on a small GPU with the full AST (check memory at batch 16 with 10 s inputs).
     - Submit `E11_MODES="frozen ft sp1"` first, then the remaining α values.
     - Add the weak-only CRNN baseline.
- **Needs the owner:**
  - Compute access has been down for two days. Please check the VPN or network path from the workstation.
  - Whether to fetch the DESED audio. It comes from its original web sources, and some files are no longer
    available. E11 is blocked on it.
  - The TF-SED short-paper decision.
  - A1: the listening test.
- **Known problems:**
  - The GPUs have been unsupervised for two days, so nothing that failed has been resubmitted.
  - On the workstation, `sed_scores_eval` needs a C compiler, so E11 uses the pure-Python `psds_eval` and its own
    collar F1.
- **Confidentiality:** grep clean apart from the known dataset-filename false positives.

## 2026-12-15 (daily orchestrator): compute unreachable all session; no verdicts, no launches; E11 (real recordings) drafted

Start state: unknown. The compute side could not be reached for the whole session, so no job state was checked, no
results were synced, and nothing was submitted. The last known state (2026-12-14) is still the working assumption:
E10 A and B on the strong tier, and the E9 seed re-run plus E10 C and D on the small tier.

### Results and verdicts
- None today: no new results could be fetched.

### Explored
- Random-Ideas `2026-12-15-memory-balanced-swap` (PR #80): a class-balanced swap selector still loses to k-center.
  Facility location beats k-center by +0.013 (5/5 seeds) at 20 per class on a small EMNIST encoder. Not a GPU candidate:
  B8 already showed that with a foundation encoder a single class mean beats every real-exemplar memory. Noted under B8
  in `HYPOTHESES.md`.
- **E11 design draft (`experiments/e11_tfsed_desed`).** It tests the E9 mild-anchor result on real recordings with
  human labels. Training uses the DESED weak set (clip tags only). Evaluation uses time stamps on the DESED real
  validation set: PSDS1 and event F1 from the weak head's mask summed over frequency. Draft criteria:
  - T0: frozen − ft ≥ +0.03 PSDS1.
  - T1: α = 0.1 − frozen ≥ +0.02 PSDS1, and > 0 on ≥ 4/5 seeds.
  - Prior work: DESED systems with pretrained transformers use strong or synthetic labels with staged training or
    adapters (arXiv 2309.08153; DCASE 2023 Li et al.). No weight-anchor study on weak-label SED was found.

### Handoff for the next session
- **Running/queued:** unverified. Expected, per 2026-12-14: strong = 2 (E10 A, B), small = 3 (E9 seed re-run, E10 C,
  D). The E10 jobs were estimated at 8 to 12 h each, so they have likely finished.
- **Check next:**
  1. Restore access first. Then check the queue and sync.
  2. E9 seed re-run: re-run `e9_report.py` with the new summary and update the W1 numbers.
  3. E10: run `e10_report.py`, settle R0, R1 and R2, and write `reports/<date>-e10-tfsed-mae-anchor`.
  4. Delete the checkpoints of finished configs right away.
  5. E11: add a clip-length parameter and time-only scoring (`psds_eval`, `sed_eval`) to the bench, fetch the DESED
     weak and validation audio on the workstation, validate at tiny scale, and submit on the two strong GPUs.
- **Needs the owner:**
  - Access to the compute side was down all day. Please check the network or VPN path from the workstation.
  - The TF-SED short-paper decision.
  - Whether to fetch the DESED audio, which comes from its original web source and is partly unavailable.
  - A1: the listening test.
- **Known problems:** GPUs sat unsupervised for a day. If anything failed overnight, it was not resubmitted.
- **Confidentiality:** grep clean apart from the known dataset-filename false positives.

## 2026-12-14 (daily orchestrator): E9 closed (W1 PASS, W2 PASS): a mild L2-SP anchor improves weak-label T-F localisation on two AST checkpoints; E10 (AudioMAE replication) launched

Start state: no lab jobs running. Four E9 jobs had completed. The E9 confirm + dose job ended FAILED after 21.7 h: a
checkpoint write failed because the lab's run storage was full. Seven of its eight configs were complete; α = 0.1 on
set 300 had 4 of 5 seeds. Others' jobs were left alone.

### Results and verdicts
- **E9 closed: W1 PASS, W2 PASS.** Report `reports/2026-12-14-e9-tfsed-mild-anchor`, with the dose figure and table.
  Weak head IoU, α = 0.1 − frozen, paired by seed:
  - W1 (AST 10-10, new scene sets): +0.014 on set 300 (4/4 seeds; seed 4 is re-running) and +0.013 on set 400 (5/5).
  - W2 (AST 16-16): +0.010 on set 0 (5/5, exactly at the +0.01 bar) and +0.011 on set 100 (5/5). +0.012 on set 200
    (descriptive).
  - Over E8 and E9, α = 0.1 beats frozen on 39/39 seed × scene-set pairs across both checkpoints. The smallest gain is
    +0.0035.
- **P (dose curve):** the same shape on both checkpoints. It is flat and positive for α = 0.1 to 1 (peak +0.015 at
  α = 0.1 on 10-10, +0.012 at α = 0.3 on 16-16). There is a cliff between α = 0.03 and 0.01, at a relative movement of
  about 2 to 3e-3. Unanchored fine-tuning loses about 0.06. The mask mass on the target drops at α = 0.03 before the IoU
  does. The strong-label gain stays at or below +0.015 at every safe α, so the result is about weak labels only.

### Launched
- **E10 (`experiments/e10_tfsed_mae_anchor`), new.** It replicates on a non-AST transformer: AudioMAE ViT-B/16
  (masked-autoencoder pretraining on AudioSet with no ImageNet initialisation, fine-tuned on AudioSet-20k). The bench
  gained `E2_BACKBONE=audiomae` (8 × 25 token grid, same filterbank and scaling as AST). Pre-stated criteria:
  - R0: unanchored fine-tuning damages it (frozen − ft ≥ 0.03).
  - R1: α = 0.1 beats frozen by ≥ +0.01 on sets 0 and 100.
  - R2: the best α in {1, 0.3, 0.1} chosen on set 0 passes the same bar on set 100.
  - P: the dose curve, descriptive.
  The tiny run passed (7 min). Full runs: two 48 GB GPUs and two small-GPU descriptive jobs.
- The missing E9 seed (α = 0.1, set 300) is re-running on a small GPU. It resumes from the saved checkpoint.
- Prior work: no study of weight anchoring and weak-label T-F localisation for AudioMAE was found. Fine-tuning for SED
  (arXiv 2309.08153, 2408.00791) uses frame labels and staged training.
- Random-Ideas `2026-12-14-trig-cadzow-esprit` is CPU-only DSP (denoising ESPRIT pole tracks), so it adds no GPU
  candidate.
- Housekeeping: deleted the checkpoints of all completed E9 configs (run storage 61 GB → 7.5 GB).

### Handoff for the next session
- **Running/queued** (ids in `QUEUE.md`):
  - Strong = 2: E10 A and B, queued at session end, roughly 8 to 12 h each.
  - Small = 3: the E9 seed re-run (running) and E10 C and D (queued).
- **Check next:**
  1. When the E9 re-run finishes, re-run `e9_report.py` with the new sp1@300 summary and update the W1 numbers in the
     E9 report (the verdict only changes if that seed is below −0.006).
  2. When E10 finishes, run `e10_report.py` (command in `QUEUE.md`) and settle R0, R1 and R2. Add AudioMAE to the E9
     dose figure and write `reports/<date>-e10-tfsed-mae-anchor`.
  3. Delete each finished config's checkpoints right away. Each holds about 2.5 GB, and a full disk killed the E9 job.
  4. If E10 replicates, the TF-SED paper has a method result on three backbones from two recipes. What is still missing
     is a real recording set with event labels (time-only localisation needs a bench change) and a label-free way to
     pick α (the movement at the cliff is a candidate).
- **Needs the owner:**
  - The TF-SED short-paper decision. E9 makes the positive result solid on AST, and E10 tests generality.
  - Strong budget: still read as "2 running or queued".
  - A1: the listening test.
- **Known problems:**
  - Disk: run storage fills quickly with 3 workers × several configs. Keep under 60 GB.
  - Small GPUs are shared with the owner's long jobs.
  - Two strong-tier machines with GPU memory faults stay excluded.
- **Confidentiality:** grep clean apart from the known dataset-filename false positives.

## 2026-12-13 (daily orchestrator): E7 and E8 closed (no anchored mode is safe and useful); a mild L2-SP anchor beats frozen on weak labels; E9 launched to confirm it

Start state: no lab jobs running. The E7 re-run and all four E8 jobs had finished. Others' jobs were left alone.

### Results and verdicts
- **E8 closed: A FAIL, M FAIL, F descriptive (the weight anchor beats the feature anchor).** Report
  `reports/2026-12-13-e8-tfsed-anchor`, one figure. Paired by seed against frozen AST, weak head, E2 scenes / fresh set 1:
  - L2-SP α = 1: −0.008 / −0.004, strong gain +0.002. α = 0.1: −0.017 / −0.014, strong gain +0.008.
  - L2-SP α = 0.01: +0.032 / +0.037, strong +0.015. α = 0.001: +0.055 / +0.062, strong +0.032.
  - Distillation β = 10: +0.023 / +0.026, β = 1: +0.057 / +0.061. Strong gain ≤ 0 for both.
  - Movement is monotone in α (1.1e-4 → 9.9e-3) but the weak IoU is not: α = 0.1 > α = 1, so M fails as stated.
  - Distillation moves the weights more than L2-SP α = 0.01 yet damages less: movement size predicts damage within a
    method, not across methods.
- **Unexpected (post hoc): L2-SP α = 0.1 beats frozen on all 15 seed × scene-set pairs** (+0.017, +0.014, +0.016 on three
  scene sets), clip mAP +0.03, mask mass on target unchanged (0.73). E9 tests this with pre-stated criteria.
- **E7 closed: D1 FAIL.** BitFit at lr 1e-2 stays safe (+0.008 / +0.011) but its strong gain is +0.014 (3e-3: +0.016).
  D2 was settled on 2026-12-12 (damage tracks movement).

### Launched
- **E9 (`experiments/e9_tfsed_mild_anchor`), new.** The bench gained L2-SP modes `sp3e1` (α 0.3) and `sp3e2` (α 0.03).
  - W1 PASS if L2-SP α = 0.1 beats frozen by ≥ +0.01 (mean, and > 0 on ≥ 4/5 seeds) on two new scene sets (300, 400).
  - W2 PASS if the same holds on a second AST checkpoint (16 × 16 patch stride) on scene sets 0 and 100.
  - P: the dose curve α ∈ {1, 0.3, 0.1, 0.03, 0.01, 0.001} on both checkpoints, descriptive.
  - Tiny run on the second checkpoint passed (9.5 min). Full: two 48 GB GPUs (about 5 to 6 h each) and three small-GPU
    jobs (frozen anchors for W1, descriptive third-set runs).
- Prior work: L2-SP is evaluated on classification; SED fine-tuning of audio transformers (arXiv 2309.08153,
  2408.00791) trains with frame labels. Nothing found on a weight anchor improving localisation from clip labels.
- Random-Ideas `2026-12-13-ff-selfsup-contrastive`: label-free Forward-Forward on MNIST with a many-negatives softmax,
  CPU-scale. B1 already covered Forward-Forward at scale, so it is not a GPU candidate.
- Housekeeping: checkpoints of all finished runs deleted (the lab's run storage was over budget).

### Handoff for the next session
- **Running/queued** (ids in `QUEUE.md`): strong = 2 (E9 confirm+dose and E9 replication, both waiting in the queue at
  session end). small = 3 (E9 frozen anchors for W1, and two descriptive runs).
- **Check next:**
  1. When the E9 jobs finish, run `e9_report.py` (the command is in `QUEUE.md`), settle W1 and W2, and write
     `reports/<date>-e9-tfsed-mild-anchor` with the dose curve for both checkpoints (weak IoU and strong IoU vs α and
     vs movement).
  2. If W1 and W2 pass, the short paper has a positive method: "anchored fine-tuning on clip tags improves weak-label
     T-F localisation; unanchored fine-tuning destroys it". Next steps would be a real annotated SED set and a
     non-AST transformer.
  3. If W1 fails, the E8 α = 0.1 gain was a property of those scene sets; report it as such.
- **Needs the owner:**
  - The TF-SED short-paper decision is still open. A real strongly labelled SED set (e.g. DESED) is the missing piece.
  - Strong budget: still read as "2 running or queued"; the E9 strong jobs are about 6 h, so the strong GPUs will
    likely sit idle for part of the night.
  - A1: the listening test.
- **Known problems:**
  - Small GPUs are shared and can be partly occupied (E7 OOM on 2026-12-12). Three E9 small jobs share one machine.
  - Two strong-tier machines with GPU memory faults stay excluded.
- **Confidentiality:** grep clean apart from the known dataset-filename false positives.

## 2026-12-12 (daily orchestrator): E6 closed (no adaptation is both safe and useful); E7 D2: LoRA damage tracks movement; E8 (anchored fine-tuning) launched

Start state: no lab jobs running. All E6 jobs had finished. The E7 job ended FAILED after 18.8 h. Others' jobs were left alone.

### Results and verdicts
- **E6 closed: S1 PASS for `ln` and `bias`, S1 FAIL for `lora` and `lpft`, S2 FAIL for the safe modes.**
  Report `reports/2026-12-12-e6-tfsed-peft`. Paired by seed against frozen AST (weak head, E2 scenes / fresh set):
  - `ln`: −0.002 / +0.002, strong gain +0.013.
  - `bias`: −0.001 / +0.005, strong gain +0.015.
  - `lora`: +0.051 / +0.056.
  - `lpft`: +0.057 / +0.062. It ends where full fine-tuning ends.

  On the second fresh set (descriptive), `ln` and `bias` are slightly above frozen (0.244 vs 0.240). No mode reaches
  the safe-and-useful corner.
- **E7 D2 settled: the damage tracks movement.** The same LoRA at lr 5e-5 is safe: frozen − lora5e5 = −0.002 (4/5
  seeds ≤ 0), strong gain +0.012. BitFit at 3e-3 is safe on both sets (+0.005 / +0.013), strong gain +0.016.
- **E7 D1 still pending.** The `bias1e2@0` config hit out-of-memory at its first step because another process held
  most of the shared 11 GB GPU. The other four configs completed, and `bias1e2@100` is safe (+0.011) with a strong
  gain of +0.014 over frozen@100, so D1 will very likely FAIL on S2. The config is being re-run.

### Launched
- **E8 (`experiments/e8_tfsed_anchor`), new.** Full fine-tuning with an explicit anchor: L2-SP towards the
  pretrained weights (α = 1e-3, 1e-2, 1e-1, 1) or distillation to the frozen backbone's token grid (β = 1, 10).
  Both scene sets, 5 seeds. The bench now records backbone movement ‖w − w0‖/‖w0‖ for every run.
  Pre-stated criteria:
  - A PASS if any mode is safe (S1) and useful (S2).
  - M PASS if L2-SP orders weak IoU sp0 ≥ sp1 ≥ sp2 ≥ sp3 ≥ ft and movement the other way.

  The tiny run passed. The α = 1e-3 arm was added after the tiny run and before any full result, to widen the dose
  range. Full runs: two 48 GB GPUs (about 15 h and 11 h), plus two small-GPU descriptive runs on the second fresh
  set (sp1, sp2, fd1, fd10).
- E7 `bias1e2@0` re-run on one small GPU (about 5 h).
- Prior work: L2-SP (arXiv 1802.01483) and feature distillation during fine-tuning (arXiv 2205.14141). Neither
  measures weak-label localisation.
- Random-Ideas `2026-12-12-watermark-reliability`: host-adaptive per-chunk watermark strength. The result is
  negative and was run on CPU, so it adds no GPU candidate. It notes that ESC-50 hosts are the hard case for over-the-air
  decoding (0.43 vs 0.96 for speech), which A1 could check later.

### Handoff for the next session
- **Running/queued** (ids in `QUEUE.md`): strong = 2 (E8 L2-SP and E8 distillation, both waiting in the queue at
  session end). small = 3 (E7 re-run, E8 offset-200 ×2).
- **Check next:**
  1. When the E7 re-run finishes, run `e7_report.py` with the four good summaries of the failed job plus the
     re-run's `bias1e2_s0`, settle D1, and write `reports/<date>-e7-tfsed-peft-dose` (a short report, or fold it into
     E8's).
  2. When E8 finishes, run `e8_report.py` (the command is in `QUEUE.md`). Plot weak-head loss against strong gain
     with `move` on a colour scale, including the E6/E7 points.
  3. If an E8 mode is safe and useful, it is the method for the short paper. Replicate it on a second transformer
     backbone. If none is, the paper's message is "freeze; any movement that helps strong labels breaks weak
     locality", and the movement curve is the evidence.
- **Needs the owner:**
  - The TF-SED short-paper decision is still open. A real strongly labelled SED set (e.g. DESED) is the missing piece.
  - Strong budget: still read as "2 running or queued", so nothing is chained behind E8.
  - A1: the listening test.
- **Known problems:**
  - Shared small GPUs can be partly occupied by other processes. One E7 config died of out-of-memory at start.
  - Two strong-tier machines with GPU memory faults stay excluded.
- **Confidentiality:** grep clean apart from the known dataset-filename false positives.

## 2026-12-11 (session 2): E6 interim (BitFit safe but too small, LoRA and LP-FT not safe); E7 (learning-rate dose) launched

Start state: all four E6 runs were running (two strong, two small). Six of the eight strong-GPU configs had finished.
Others' jobs were left alone.

### Interim E6 numbers (not a verdict; LayerNorm-only and lora@100 are still running)
5 seeds each, `gwrp995_gate` IoU, paired by seed against frozen AST:
- **BitFit (`bias`, lr 1e-3):** frozen − bias = −0.001 (offset 0) and +0.005 (offset 100). Every seed is within 0.007,
  so S1 is met on both sets. The strong-label gain is +0.015 (S2 needs +0.02). Clip mAP rises 0.759 → 0.774. Mask
  mass in GT 0.73 → 0.66.
- **LoRA (r=8 q/v, lr 5e-4):** frozen − lora = +0.051 (5/5 above 0.044). Not safe. Strong +0.024, mass in GT 0.37.
- **LP-FT:** frozen − lpft = +0.057 / +0.062. Not safe. Strong +0.047, about the same as full fine-tuning (lpft − ft weak
  head +0.007).
- Offset 200 (small GPU, descriptive): ln 0.245 to 0.246 and bias 0.244 to 0.245 per seed, against frozen@200 0.240.
  lpft 0.175 to 0.187.
- Reading so far: the number of trainable weights does not decide safety. LoRA trains 3x more weights than BitFit
  and breaks locality as badly as full fine-tuning.

### Launched this session
- **E7 (`experiments/e7_tfsed_peft_dose`), new.** Two learning-rate doses: BitFit at 3e-3 and 1e-2 (does it become
  useful while staying safe?), and E6's LoRA at 5e-5 (is LoRA's damage from movement size or from changing q/v?).
  Pre-stated: D1 PASS if a higher-lr BitFit meets E6's S1 and S2. D2: frozen − lora5e5 ≤ 0.02 means the damage tracks
  movement; ≥ 0.04 means q/v adaptation damages locality even at a small lr. The bench gained modes `bias3e3`,
  `bias1e2`, `lora5e5`. The tiny run passed. The full run is one small-GPU job with five configs, about 23 h.
- Prior work: no BitFit-vs-LoRA lr comparison for feature distortion or localisation was found. A CLIP forgetting
  study (arXiv 2402.09613) reports BitFit forgetting more than LoRA, the opposite ordering to E6.

### Handoff for the next session
- **Running/queued** (ids in `QUEUE.md`): strong = 2 (E6 ln@0/ln@100 and lora@100, probably done within a few hours);
  small = 3 (E6 offset 200 ×2, nearly done; E7, about 23 h).
- **Check next:**
  1. Sync and run `e6_report.py` with all eight summaries (the command is in `QUEUE.md`). Write
     `reports/<date>-e6-tfsed-peft` with a figure (weak IoU vs strong IoU per mode, both sets). Expected so far:
     bias S1 PASS / S2 FAIL, lora and lpft S1 FAIL, ln pending.
  2. If `ln` meets S1 and S2, it is the safe adaptation. Replicate it on a second backbone and a real annotated set.
  3. When E7 finishes: run `e7_report.py` (command in `QUEUE.md`) and settle D1/D2.
  4. The strong GPUs will sit idle once E6 ends. Queue the next strong work then. If ln is safe, the candidate is a
     replication on a real strongly labelled SED set. Otherwise, a LoRA-on-MLP-only arm would separate "attention
     projections" from "any weight".
- **Needs the owner:**
  - The TF-SED short-paper decision is still open. A real annotated SED set (e.g. DESED) is the missing piece.
  - The strong budget is read strictly as "2 running or queued". So no dependent job is queued behind E6, and the
    strong GPUs will be idle from when E6 ends until the next session. Say if dependency-chained jobs may count
    separately.
  - A1: the listening test.
- **Known problems:** two strong-tier machines with GPU memory faults stay excluded.
- **Confidentiality:** grep clean apart from the known dataset-filename false positives.

## 2026-12-11 (daily orchestrator): E5 closed (M1-M3 FAIL): any fine-tuned sublayer breaks AST locality; E6 (small adaptations) launched

Start state: none of my jobs were running or queued. The three E5 runs had finished on 2026-12-10 (4.1, 4.4 and
10.3 h). There was no session on 2026-12-10. Others' jobs were left alone.

### Verdicts settled this session
- **E5 attention-only vs MLP-only fine-tuning of AST: M1 FAIL, M2 FAIL, M3 FAIL (both modes low).** Report
  `reports/2026-12-11-e5-tfsed-sublayer` with one figure. 5 seeds per configuration, three scene sets.
  - M1: mlp − ft = −0.005 (2/5). M2: mlp − attn = −0.008 (0/5). M3 (fresh set): −0.013 (0/5).
  - Frozen − attn = +0.060 / +0.062 and frozen − mlp = +0.069 / +0.075, 5/5 seeds on every set. Mask mass in GT
    falls 0.73 → 0.35 in every trained mode. The third scene set (descriptive) agrees: attn 0.177, mlp 0.170,
    frozen 0.240.
  - Reading (pre-stated branch "both low"): the simple token-mixing explanation is wrong. Moving the residual stream
    through either sublayer breaks weak-label locality. Every trained mode helps the strong-label head (+0.03 to
    +0.05) and lowers clip mAP.

### Reviewed, not pursued
- **Random-Ideas `2026-12-10-cqt-fp-adaptive-local`:** CQT fingerprint shortlist and rerank costs, run on CPU.
  Not a GPU candidate.
- **Random-Ideas `2026-12-11-nca-reverse-reseed`:** a re-seed ramp of 2 → 8 for persistent MNIST NCA replicates on 3
  seeds. This is B4 territory, which is done, and the experiment is a CPU-scale model. Not pursued.

### Launched this session
- **E6 (`experiments/e6_tfsed_peft`), new.** Does any small adaptation keep frozen AST's locality? The bench gained
  four modes: `ln` (LayerNorm only, lr 1e-3), `bias` (BitFit, lr 1e-3), `lora` (r=8 on q/v, lr 5e-4), and `lpft`
  (15 epochs frozen, then 15 epochs full fine-tuning on its own warm-up + cosine).
  - Pre-stated per mode: S1 safe = frozen − mode ≤ 0.02 (mean, and on ≥ 4/5 seeds) on both scene sets. S2 useful =
    strong-label IoU − frozen ≥ +0.02. Headline: any mode meeting S1 and S2 is a safe adaptation.
  - Runs: `lpft@0 lpft@100 ln@0 ln@100` and `bias@0 bias@100 lora@0 lora@100` (one strong GPU each, ~8 to 10 h). Also
    descriptive `lpft@200` and `ln@200 bias@200` on the small tier. Tiny runs passed for all four modes. The LP
    epochs run fast and the FT epochs slow, as expected.
  - Prior work: LP-FT (arXiv 2202.10054) on feature distortion. Frozen-then-fine-tune SED recipes (arXiv
    2309.08153, 2408.00791). No PEFT comparison for weak-label T-F localisation was found.

### Handoff for the next session
- **Running/queued** (ids in `QUEUE.md`): strong = 2 (E6 lpft+ln and bias+lora, both waiting for a GPU at session
  end); small = 2 (E6 offset 200 runs, running, probably 7 to 12 h). One small slot is free.
- **Check next:**
  1. The first epoch lines of the two strong runs, if they started. Sync, then run `e6_report.py` (the command is in
     `QUEUE.md`). Score S1/S2 per mode and write `reports/<date>-e6-tfsed-peft`.
  2. If a mode passes S1 + S2: replicate it on a second backbone (BEATs or another SSL transformer) and a real
     strongly labelled set. If only S1 passes (nothing moved): try a mid lr. If none is safe: the TF-SED line ends
     with "freeze the transformer". Write a combined E2-E6 summary.
- **Needs the owner:**
  - The TF-SED line (E3 positive, E4 contrast, E5 mechanism negative, E6 pending) is close to a short-paper story.
    Decide whether to aim it at one. If yes, the next runs should add a real annotated SED dataset (for example
    DESED) rather than more mechanism probes.
  - A1: the listening test.
- **Known problems:** two strong-tier machines with GPU memory faults stay excluded.
- **Confidentiality:** grep clean apart from the known dataset-filename false positives.

## 2026-12-09 (daily orchestrator): E4 closed (C1-C3 FAIL): the fine-tuning damage is transformer-specific; E5 launched

Start state: none of my jobs were running or queued. The three E4 runs had finished overnight (3.7 to 4.8 h each).
The A1 room session's short scoring jobs and the owner's jobs were left alone.

### Verdicts settled this session
- **E4 CNN14 backbone for the weak-label T-F bench: C1 FAIL, C2 FAIL, C3 FAIL.** Report
  `reports/2026-12-09-e4-tfsed-cnn` with one figure. 5 seeds per configuration.
  - C1: frozen CNN14 beats the energy mask by only +0.013 IoU (5/5 positive, below the +0.03 bar).
  - C2/C3: frozen − fine-tuned = −0.006 on both scene sets, 0/5 seeds. Fine-tuning slightly *helps* the CNN, while it
    costs AST −0.064. By the pre-stated reading (C1 failed), this is descriptive, but the sign is consistent on every
    seed.
  - Reading: the E3 damage is specific to the transformer. This fits the token-mixing explanation. CNN14's frozen
    features localise worse than AST's (0.201 against 0.234), so frozen AST stays the best weak-label mask.
  - CNN mask mass in GT also drops when fine-tuned (0.64 → 0.55), but IoU does not fall; for AST it drops 0.73 → 0.35.

### Reviewed, not pursued
- **Random-Ideas `2026-12-09-difflogic-soft-st-anneal`:** soft → straight-through anneal for logic-gate nets on
  MNIST (+0.5 pts at depth 4, −0.6 at depth 12). It belongs to B2, which the prior-work check found crowded. Not a
  strong-GPU candidate.

### Launched this session
- **E5 (`experiments/e5_tfsed_sublayer`), new.** Which AST sublayer carries the damage? The bench gained the modes
  `E2_MODE=attn` (only self-attention + its pre-norm train in all 12 blocks) and `mlp` (only the MLP + its
  pre-norm).
  - Pre-stated: M1 mlp − ft ≥ +0.03 (≥ 4/5) on the E2 scenes; M2 mlp − attn ≥ +0.03 (≥ 4/5); M3 = M2 on the fresh
    set. Note that `mlp` moves twice as many weights as `attn`, which works against the hypothesis.
  - Runs: `attn@0 attn@100` and `mlp@0 mlp@100` (one strong GPU each). A descriptive `attn@200 mlp@200` runs on the
    small tier. Tiny runs passed for both modes.
  - Prior work: attention-only fine-tuning is known to suffice for ViT classification (arXiv 2203.09795), and attention transfer
    (arXiv 2411.09702) is related. No attention-vs-MLP comparison for weakly supervised localisation was found.

### Handoff for the next session
- **Running/queued** (ids in `QUEUE.md`): strong = 2 (E5 attn, E5 mlp; both waiting for a GPU at session end);
  small = 1 (E5 offset 200, running, probably 10+ h on the small GPU).
- **Check next:**
  1. Sync, then run `e5_report.py` with the four AST anchors (the command is in `QUEUE.md`). Score M1-M3 and write
     `reports/<date>-e5-tfsed-sublayer`.
  2. If M2 passes: a natural next probe is attention distance / attention-map entropy over fine-tuning epochs, or
     fine-tuning attention under a locality constraint. If M2 fails with both low: test a norm-only / bias-only
     fine-tune (smallest possible movement) to find a safe adaptation.
- **Needs the owner:**
  - The TF-SED line now has E3 (positive) + E4 (contrast across architectures). Decide whether to aim it at a short
    paper. If yes, the next runs should add a second dataset (real annotated scenes, e.g. a strongly labelled
    SED set) rather than more mechanism probes.
  - A1: the listening test.
- **Known problems:** two strong-tier machines with GPU memory faults stay excluded.
- **Confidentiality:** grep clean apart from the known dataset-filename false positives.

## 2026-12-09: A1 two-loudspeaker delay: the commanded delay is not the arrival gap; failure follows the measured gap

### Verdicts settled this session
- **A1 delay repeat, T1 FAIL** (pre-stated 2026-12-07): the two new +30 ms runs sit +0.000 [-0.069, +0.069] from
  phone-alone and +0 ms on the laptop microphone. T2: +20 ms fine, +40 and +60 ms collapse (0.04 to 0.21).
- Exploratory, with sweep markers at the start and end of each phone's copy (`phone_lab/chirp_offsets.py`): phone
  start jitter spans at least -230 to +130 ms, so commanded delays mean little. Measured gaps of -44 / -78 ms decode
  at 0.25 / 0.06 (laptop), gaps of +5 / -179 ms at 0.51 / 0.39; paired -0.30 [-0.38, -0.22]. Drift ~6 ms per run.
- The earlier write-ups called the second computer's browser microphone a third phone; corrected.

### Launched this session
- Room: one phone plays the cut set premixed with its own copy at exact gaps (0 to 180 ms) plus the plain set, four
  shuffled rounds (~11 h), each run scored as it ends. The second Samsung and the second computer were silent as
  loudspeakers in 2.5-minute checks, and phone 1 left, so two-loudspeaker runs are paused.
- GPU: 6 small jobs scoring two real single-phone recordings added at 25 gaps (-90 to +300 ms), and each recording
  added to itself (`real_ota.py score --mix_with --mix_delays_ms`, new options).

### Results overnight (exploratory)
- Offline mixes reproduce the collapse only with phone 2's copy 30 to 120 ms ahead of phone 1's (0.03 to 0.08 at -45
  to -75 ms), in both role assignments; phone 2 later costs less (0.29 to 0.46 on the laptop); a recording added to itself dips
  symmetrically to 0.21 to 0.28 around 50 to 60 ms, like the room echo sets (0.24 at 60 ms).
- Window shifts (`real_ota.py score --shift_ms`, new) change nothing: the decoder finds sync itself. The guess that the
  scorer locked onto the wrong phone is ruled out.
- Room, 00:03 to 20:22 (stopped by request in round 3 of 4; 55 runs, four disturbed ones from 10:56 to 12:40 left
  out): phone 2 + a louder third phone, phone 2 ahead by 43 to 80 ms: 0.20 / 0.13 against 0.56 / 0.50 at 134 to 317 ms
  (paired -0.36 [-0.44, -0.27], laptop) and 0.60 / 0.47 with the third phone ahead by 67 to 152 ms. One phone with a
  premixed exact echo of 20 to 180 ms: 0.23 to 0.31 at every delay, against 0.50 at 0 ms. Open: whether the cause is
  phone 2 or a weaker early copy (here they coincide).

## 2026-12-08: E3 closed (P1-P4 PASS): freeze the backbone for weak-label T-F masks; E4 (CNN backbone) launched

Start state: no lab jobs were running or queued. The three E3 runs had finished overnight. Others' jobs were left
alone.

### Verdicts settled this session
- **E3 fine-tuning vs T-F locality on AST: P1 PASS, P2 PASS, P3 PASS, P4 PASS.** Report
  `reports/2026-12-08-e3-tfsed-locality` with one figure. 5 seeds per configuration.
  - P1: on a fresh scene set the frozen weak head beats the class-blind energy mask by +0.047 IoU (5/5 seeds).
  - P2: frozen − fine-tuned = +0.071 on the fresh set (5/5).
  - P3: 0.234 (frozen) > 0.185 (last 2 blocks) > 0.176 (last 4) > 0.170 (all 12). The curve is a cliff: training 2
    blocks already removes most of the gain.
  - P4: all blocks at lr/10 give 0.187, between the two ends.
  - A second fresh set (descriptive) gives the same frozen numbers (0.240 vs energy 0.198).
  - Fine-tuning still helps strong labels (+0.045). It lowers clip mAP (0.76 → 0.70-0.71), but lr/10 keeps
    mAP at 0.74 and still loses locality (mass in GT 0.38 vs 0.73), so overfitting is not the whole story.

### Reviewed, not pursued
- **Random-Ideas `2026-12-08-beep-two-stage-detector`:** a frozen no-tonal enhancer plus a separate 12 k-parameter
  detector CNN for beeps. Tiny-CNN work with no strong-GPU angle.

### Launched this session
- **E4 (`experiments/e4_tfsed_cnn`), new.** Is the fine-tuning damage specific to transformers? The E3 protocol
  on PANNs CNN14 (16 kHz AudioSet checkpoint). The bench gained an `E2_BACKBONE=cnn14` option: CNN14's own log-mel
  front end, block-4 and block-6 features, and the same decoder and heads.
  - Pre-stated in the README: C1 frozen CNN beats energy by ≥ +0.03 (≥ 4/5 positive). C2 frozen − fine-tuned
    ≥ +0.03 on the E2 scenes. C3 the same on E3's fresh set.
  - Three runs: `ft@0 ft@100` and `top2@0 top2@100` (one strong GPU each), `frozen@0 frozen@100` (small tier).
  - Tiny runs passed for ft, top2 and frozen@100.
  - Prior work: two-stage frozen-then-fine-tune SED recipes cite overfitting. No frozen-vs-fine-tuned weak-label
    T-F comparison across CNN and transformer backbones was found.
- Housekeeping: scene and feature caches of the finished E1-E3 runs were deleted. Lab run storage is down to about
  1 GB.

### Handoff for the next session
- **Running/queued** (ids in `QUEUE.md`): strong = 2 (E4 `ft@0+ft@100`, E4 `top2@0+top2@100`); small = 1 (E4
  frozen). All were waiting for a GPU at the end of the session.
- **Check next:**
  1. The first epoch lines in the E4 logs. Per-step time on the tiny runs looked slow (about 10 s per 2-step
     epoch against about 2.5 s for AST). If a full epoch takes more than about 5 minutes, profile it (BN at fp16?
     data loading?) before spending the slot.
  2. Sync, then run `e4_report.py` on the six summaries with the AST anchors. Score C1-C3 and write
     `reports/<date>-e4-tfsed-cnn`.
  3. If C2/C3 pass on the CNN: the rule holds across architectures. Next would be a self-supervised backbone
     (no tag pretraining) and a larger event set. If C2 fails: the damage is transformer-specific, and attention
     maps over training would be the next probe.
- **Needs the owner:**
  - The TF-SED line now has a clean positive (E3). Decide whether to aim it at a short paper. If yes, the next runs
    should add a second dataset.
  - A1: the listening test.
- **Known problems:** two strong-tier machines with GPU memory faults stay excluded.
- **Confidentiality:** grep clean apart from the known dataset-filename false positives.

## 2026-12-07 (evening): E2 closed (Q1 FAIL, Q2 FAIL, Q3 PASS at the bar); frozen backbone beats the energy mask; E3 launched

Start state: no lab jobs were running or queued. The three E2 runs had all finished on 2026-12-06, while the compute
could not be reached. The A1 room session ran in parallel today; its files were left alone. Others' jobs were left
alone.

### Verdicts settled this session
- **E2 weak-label T-F segmentation on a pretrained audio transformer: Q1 FAIL, Q2 FAIL, Q3 PASS (at the bar).**
  Report `reports/2026-12-07-e2-tfsed-pretrained` with one figure. 5 arms × 5 seeds per backbone mode.
  - Pretraining works as a tagger: clip mAP 0.71 fine-tuned against 0.36 from random init (E1: 0.56).
  - Q1: the fine-tuned weak head (`gwrp995_gate`, 0.170) still loses to its class-blind energy control (0.185),
    −0.015 on 0/5 seeds.
  - Q2: the gap to strong labels is 0.229 against a 0.105 bar.
  - Q3: fine-tuned − random init = +0.031 against a +0.03 bar (4/5 seeds at the bar, 5/5 positive).
  - By the pre-stated reading this is the stronger negative: a good tagger fine-tuned on clip tags still does not
    localise better than "where it is loud".
  - **Descriptive, not pre-stated:** the *frozen* backbone gives 0.234 against 0.195 for energy (+0.039, 5/5 seeds),
    and +0.064 over the fine-tuned head (5/5). Fine-tuning helps the strong-label arm (+0.045). Mask mass inside the
    ground truth: 0.73 frozen against 0.35 fine-tuned. This needs a pre-stated replication (E3).

### Reviewed, not pursued
- **Random-Ideas `2026-12-07-nnb-rollout-expert-iter` (PR #72):** rollout-labelled expert iteration for the
  network-growth controller. 10 of 10 fits end worse than the warm start, because one decision's effect (~0.02 J)
  is below the noise of a single rollout (~0.1 J). The suggested next step (averaging 8 to 16 rollouts per state)
  is tiny-MLP work and gains little from a strong GPU. B5 stays covered by prior work.

### Launched this session
- **E3 (`experiments/e3_tfsed_locality`), new.** Does fine-tuning on clip tags destroy the backbone's T-F
  localisation? It reuses the E2 bench, which gained three backbone modes (`top2`, `top4`: only the last 2 / 4 of
  12 blocks fine-tuned; `lr5e6`: all blocks at a 10× lower lr), an arm filter, and a scene-seed offset for fresh
  scene sets (default unchanged).
  - Pre-stated in the README: P1 frozen beats energy by ≥ +0.03 on a fresh scene set (≥ 4/5 seeds); P2 frozen beats
    fine-tuned by ≥ +0.03 on the fresh set; P3 IoU strictly decreasing frozen > top2 > top4 > ft; P4 `lr5e6`
    between ft and frozen.
  - Three runs: `ft@100 + lr5e6@0` and `top2@0 + top4@0` (one strong GPU each), `frozen@100 + frozen@200` (small
    tier; the second fresh set is descriptive). Arms `gwrp995_gate` (+ energy) and `strong`, 5 seeds.
  - Tiny runs passed for all new modes and for the scene offset. The scorer `e3_report.py` was checked on the tiny
    output.
  - Prior work: frozen backbones with a light head are standard in weakly-supervised object localisation and common
    as a first stage in sound event detection. No controlled frozen-vs-fine-tuned or trainable-depth comparison for
    weak-label T-F masks was found.

### Handoff for the next session
- **Running/queued** (ids in `QUEUE.md`): strong = 2 (E3 `ft@100+lr5e6@0`, E3 `top2@0+top4@0`; both waiting for a
  GPU at the end of the session); small = 1 (E3 frozen). Expected run time 4-6 h each once started.
- **Check next:**
  1. Sync, then run `e3_report.py` on the six `summary_*.json` files with the E2 ft and frozen summaries as anchors.
     Score P1-P4. Write `reports/<date>-e3-tfsed-locality`.
  2. If P1 and P2 pass: build the second-backbone check (a CNN tagger, or an SSL audio model) to see whether the
     effect is specific to self-attention. If P1 fails: the E2 frozen result was a property of the scene set; close
     the TF-SED line as a negative.
  3. A1 (room session): the +30 ms delay repeat was pre-stated today; its scoring jobs finished at 20:05.
- **Needs the owner:**
  - The backlog still has no strong-GPU work beyond E3. A new direction would help.
  - A1: the listening test.
- **Known problems:** two strong-tier machines with GPU memory faults stay excluded. Inside a quoted remote script,
  an escaped `$HF_HOME` path is passed literally (one pair of tiny jobs was cancelled and resubmitted for this).
- **Confidentiality:** grep clean apart from the known dataset-filename false positives.

## 2026-12-07: A1 delay between two phone loudspeakers (room, exploratory): +30 ms breaks decoding, other delays +0.05

### Verdicts settled this session
- No pre-stated test. Exploratory room sweep: two phones playing the same audio with an extra start delay of 0, 10,
  30, 100 or 300 ms, against each phone alone (20-minute cut set, 72 marked clips per run, laptop raw microphone
  and a second computer's browser microphone recording; first logged as a third phone). +30 ms drops pooled
  success to 0.125 (laptop) / 0.208 (second computer) from 0.43 to 0.50
  alone (paired: -0.34 [-0.44, -0.24], -0.22 [-0.31, -0.12]); the other four delays average +0.05 over single
  phones. One run per delay; the dip needs a repeat. Details: A1 README and report, 2026-12-07 sections.
- Phone microphones with the fixed page (direct track capture) now score like the laptop microphone.

### Launched this session
- 7 room runs (A1 phone lab) and 16 small scoring jobs, all finished; results under `results/a1_ota_watermark/`
  (1383922 to 1385079).

### Handoff for the next session
- **Running/queued:** nothing of this session.
- **Check next:** repeat +30 ms and fill 20 to 60 ms in the room (same layout if possible) before reading the dip
  as a property of the mark; three-microphone pooling is now possible with the fixed phone capture.

## 2026-12-06: compute unreachable all session; no verdicts, no launches

Start state unknown: the compute could not be reached for the whole session (connections timed out; the same
fault as on 2026-12-03). The three E2 runs (fine-tuned, random-init, frozen) were queued or running at the end of the
last session and may have finished; their results could not be read.

### Verdicts settled this session
- None. E2 Q1-Q3 are still open.

### Reviewed, not pursued
- **Random-Ideas `2026-12-06-horn-channel-thresholds` (PR #71):** a CPU-scale study of the horn background
  matcher's deployed thresholds. Channel-aware calibration removes the earlier score shift, and with it the recall
  gain of random-channel training. Its follow-ups (full-scale re-run of a gradient-boosted matcher, narrower
  calibration channels) are CPU work and need no strong GPU.
- **A1 follow-up candidate, robustness to neural-codec resynthesis:** prior-work search found it crowded (five
  2025-26 preprints; references added under A1 in `HYPOTHESES.md`). Not built.

### Launched this session
- Nothing (no access).

### Handoff for the next session
- **Running/queued** (as of the last session; not verified today): strong = 2 (E2 fine-tuned, E2 random-init);
  small = 1 (E2 frozen).
- **Check next:** everything in the 2026-12-05 handoff still applies.
  1. Confirm the three E2 jobs finished; resubmit any that failed or were preempted (they resume from their
     checkpoints only if the run directory is reused).
  2. Read the three E2 summaries: Q1 and Q2 from the fine-tuned run, Q3 paired by seed between fine-tuned and
     random-init. Check the fine-tuned clip mAP first. Write `reports/<date>-e2-tfsed-pretrained`.
  3. Then decide on the TF-SED line (larger event set if Q1 passes; close it if Q1 fails and Q3 passes).
- **Needs the owner:**
  - The compute could not be reached on two of the last four days. If access needs a manual step, the daily
    session cannot do it on its own.
  - After E2 the backlog still has no strong-GPU work (B2, B3, B5 and the neural-codec A1 follow-up are covered by
    prior work). A new direction from the owner would help.
  - A1: the listening test, and reloading the phone page for clean capture.
- **Known problems:** compute unreachable today; two strong-tier machines with GPU memory faults are excluded.
- **Confidentiality:** grep run before push.

## 2026-12-05 (evening): E1 closed (R1 FAIL, R2 FAIL, R3 not robust), E2 launched in three backbone modes

Start state: no lab jobs were running or queued. Both E1 runs (U-Net width 32 and width 64) had finished. The A1
several-devices work from last night was already reported (entry below). Others' jobs were left alone.

### Verdicts settled this session
- **E1 weak-label T-F segmentation on real recordings: R1 FAIL, R2 FAIL, R3 not robust.** Report
  `reports/2026-12-05-e1-tfsed-real` with two figures. 9 arms × 5 seeds at each width.
  - R1: the level gate gains +0.025 / +0.024 IoU (5/5 seeds at both widths) against a +0.05 bar, and lowers the
    discriminative AUC by 0.03. On synthetic scenes the gain was +0.26.
  - R2: the class-blind energy mask scores 0.155 / 0.157. The gated head scores 0.099 / 0.102 and the best weak head
    (GWRP 0.995 + gate) 0.113 / 0.118. The control wins on every seed.
  - R3: decay 0.99 beats 0.9 by +0.048 (width 32, fail) and +0.052 (width 64, pass). Not robust by the stated rule.
  - Strong labels reach 0.329 / 0.328. Width changes nothing.
  - The weak models barely learn the classes: clip mAP 0.52-0.59, discriminative T-F AUC near chance. The training
    folds have 24 source recordings per class. So E1 cannot tell "weak T-F supervision does not localise" from "the
    tagger was too weak".
  - The gate is not fragile to level: a ±12 dB gain shift costs under 0.01 IoU.

### Launched this session
- **E2 (`experiments/e2_tfsed_pretrained`), new.** The E1 scenes, heads, losses and metrics on AST base (AudioSet
  checkpoint) with a light decoder at the mask resolution. It separates E1's two explanations.
  - Three runs: fine-tuned and random-init (one strong GPU each), frozen backbone (small tier). 5 arms × 5 seeds
    each, with a class-blind energy control per gated arm.
  - Pre-stated in the README: Q1 `gwrp995_gate` beats its energy control by ≥ +0.03 IoU on ≥ 4/5 seeds; Q2 the gap
    to strong labels is ≤ 0.105 (half of E1's); Q3 fine-tuned beats random init by ≥ +0.03 on ≥ 4/5 seeds.
  - The E1 scene builder got an optional waveform output (same scenes, same random draws), needed for the
    backbone's own filterbank.
  - Tiny runs passed in all three modes. Two fine-tuning processes do not fit on one 11 GB card, so the small
    tier runs one process.
  - Prior work: nothing found that scores weak-label T-F masks from a pretrained audio transformer against exact
    ground truth or an energy mask (details in the README).

### Reviewed, not pursued
- **Random-Ideas `2026-12-05-moe-label-em` (PR #70):** a CPU-scale MoE routing study. Class-balanced label EM fails;
  prototype-merged atoms gain +2.5 pt, mostly from the label-free over-clustering. B3 was dropped as covered
  (DEMix, c-BTM, online k-means routing), and this run adds no angle that needs large compute.

### Handoff for the next session
- **Running/queued** (ids in `QUEUE.md`): strong = 2 (E2 fine-tuned, E2 random-init; both were waiting for a GPU at
  the end of the session); small = 1 (E2 frozen).
- **Check next:**
  1. The three E2 `out/summary.json`. Q1 and Q2 come from the fine-tuned run. Q3 pairs `gwrp995_gate` by seed
     between the fine-tuned and random-init summaries (`per_seed`). Write `reports/<date>-e2-tfsed-pretrained`.
  2. First look at clip mAP in the fine-tuned run. If it is not well above E1's 0.56, the backbone input or the
     learning rates are off, and Q1 means nothing until that is fixed.
  3. If Q1 passes: a larger and more varied event set (FSD50K-style) is the next strong-GPU job. If Q3 passes and
     Q1 fails: write it up as the negative; the TF-SED line closes.
- **Needs the owner:**
  - A1: the listening test for the post-hoc reallocation curve, and reloading the phone page for clean capture.
  - After E2 the backlog has no strong-GPU work. B2, B3 and B5 are covered by prior work. A new direction would
    help.
- **Known problems:** a second strong-tier machine showed the same hardware GPU fault today; it killed the first
  fine-tuned run after 8 minutes. Both machines are now excluded and both strong runs were resubmitted. Two
  small-tier slots are idle.
- **Confidentiality:** grep clean apart from the known dataset-filename false positives.

## 2026-12-05: A1 several devices in one room (M1 PASS, M2 wrong, M3 mixed, M4 PASS, R1 PASS, S1/S2 FAIL, S3 PASS)

Start state: the room was free overnight with three phones on the local network and the laptop. The phone lab page
existed but had only been tested with simulated phones.

### Built
- Phone lab (`experiments/a1_ota_watermark/phone_lab`): several loudspeakers at once with an optional delay each,
  each with its own playlist; a native sound-card client for the computer; a remote page reload.
- A capture fault, found on a 2.5-minute check before the long runs: the phone page routed the microphone through
  the audio graph, and the phone browsers dropped 10 to 40 ms buffers (0.2 to 0.6 % of the audio). The page now
  reads the microphone track directly. The phones still had the old page that night, so only the laptop microphone
  was clean. `phone_lab/retime.py` repairs such recordings from the playlist (works for the phone with rare 40 ms
  drops, not for the two with frequent 10 ms drops); not used for any reported number.
- Scorer: `real_ota.py score --also` pools several microphones' windows of a clip as one longer recording.
  `multidev_report.py` builds the tables. Simulated conditions `ota2_<ms>`, `otax_<dB>`, `ota#k` in `wmx.py`.

### Verdicts (section added to `reports/2026-11-24-a1-ota-watermark`)
- **M1 PASS.** On phone loudspeakers `eqwf` at PESQ 4.5 scores 0.80 against 0.41 for the plain mark; reversed 0.02.
- **M2: prediction wrong.** Two phones of one model playing the same audio score 0.613 against 0.517 and 0.507
  alone (paired +0.097, interval +0.057 to +0.140). They started 8 ms apart and stayed together.
- **M4 PASS.** A third phone, about 100 ms late, lowers it to 0.470.
- **M3 mixed.** A second marked programme takes correct decodes from 155 to 93 of 300, and its own payload is
  accepted on 11 of 50 unmarked clips, so the false-alarm rule then rejects nearly everything.
- **Simulation.** A second loudspeaker within 10 ms helps (+0.06 to +0.08), 100 ms late costs 0.25 (S1 FAIL only
  because 30 ms cost 0.048, not 0.05). An interferer at −12 dB still costs 0.28 (S2 FAIL). Best of three
  independent microphones gains 0.29 in noise (S3 PASS).
- **R1 PASS on the point estimate.** On four earlier two-microphone sets (1,200 clips) pooling both microphones
  scores 0.849 against 0.792 for the better one (+0.057, interval +0.042 to +0.072); picking between the two
  decodes gives 0.817, a perfect picker 0.830.

### Open
- The phones need the page reloaded once to get clean capture; then the speaker-by-microphone matrix and
  three-microphone pooling can be run.
- A delay sweep in the room (the lab can delay each phone) to see where two loudspeakers stop helping.

## 2026-12-04: A1 ratematch closed (R1/R2 FAIL), A1 realloc closed (P1 FAIL), E1 launched at two widths

Start state: one lab job was running, the A1 reallocation `wfl` arm. The three A1 ratematch jobs and the `base`,
`nolsd` and `wf` reallocation arms had finished. The compute was reachable again. Others' jobs were left alone.

### Verdicts settled this session
- **A1 rate-matched link code: R1 FAIL, R2 FAIL.** Section added to `reports/2026-11-24-a1-ota-watermark`.
  - At PESQ 4.0, all three codes score 0.997-1.000 on `ota`, `ota_mit`, `ota_mp3` and `reverb` (5 seeds), so there
    is no headroom for a better code.
  - On `ota_noisy`, K=9 r=1/4 scores +0.004 at 16 s and −0.003 at 8 s. 14 vs 18 recordings were decoded by only one
    code. Failures are whole bad recordings, as PR #67 warned.
  - The repeated K=7 code stays.
- **A1 spectral reallocation in training: P1 FAIL.** Same report, with a figure.
  - `wf` as pre-stated collapses at matched PESQ (0.18 / 0.21 at PESQ 4.5). Without the LSD bound, the mark grows to
    LSD 6.6 dB and must be scaled down too far. `nolsd` collapses the same way.
  - `wfl` keeps the bound. It reaches 0.79 / 0.80, against 0.93 / 0.94 for the post-hoc curve on the untouched
    model.
  - Against fine-tuned `base`, `wfl` is +0.13 to +0.16 on both seeds. But the `base` fine-tune itself drops from
    0.76 to 0.64, so `wfl` only ends about where the untouched model started.
  - The post-hoc curve stays. No extra seeds were queued, since they would not change the decision.

### Launched this session
- **E1 (`experiments/e1_tfsed_real`): full run, plus a width-64 capacity check.** Each is 9 arms × 5 seeds plus the
  energy control, one strong GPU each.
  - The width-64 check was pre-stated in the README before any full result. R1-R3 are scored per width, and a
    finding counts as robust only if it holds at both.
  - Tiny runs passed at widths 8 and 64.
  - Two fixes were needed:
    - ESC-50 download: the mirror download stalls on the compute side, so it is now read from a pre-fetched copy
      (`E1_ESC50_PARQUET`).
    - Per-class AUC: it is now NaN, instead of an error, when a small split lacks a class.
  - Two full-run attempts hit a hardware GPU fault on the same machine; it is now excluded.

### Reviewed, not pursued
- **Random-Ideas `2026-12-04-trig-snr-rank`:** a CPU-scale DSP study of ESPRIT rank under noise. Estimation noise
  limits it, not rank, and constant-Q stays far ahead. There is no GPU angle.
- **Prior-work check for an E1 scale-up** (weak T-F segmentation with a pretrained audio backbone, exact T-F ground
  truth): we found nothing beyond Kong et al. 2019 and weak-label separation work. The direction looks open if R1/R2
  hold.

### Handoff for the next session
- **Running/queued** (ids in `QUEUE.md`): strong = 2 (E1 width 32 and width 64); small = 0.
- **Check next:**
  1. E1 `out/summary.json` for both runs. Score R1, R2 and R3 per width. Write
     `reports/<date>-e1-tfsed-real` with the gain-shift and per-class tables. If a run was preempted, resubmit it
     with the same env (`QUEUE.md`).
  2. If R1/R2 hold at both widths, build the E1 scale-up: a pretrained audio backbone (PANNs-style CNN or an audio
     transformer) under the same heads and metrics. That would be the next strong-GPU job.
- **Needs the owner:**
  - A1's post-hoc reallocation curve wins on decoding at equal PESQ, but the masking model rates it slightly more
    audible. Only a listening test can settle that.
  - Apart from E1 there is no strong-GPU work in the backlog. A new direction would help.
- **Known problems:** one strong-tier machine has a faulty GPU and is now excluded. HF downloads on the compute
  side are very slow.
- **Confidentiality:** grep clean apart from the known dataset-filename false positives.

## 2026-12-03: compute unreachable all session; E1 (TF-SED on real recordings) built, not launched

Start state: unknown. The compute could not be reached during the whole session, so the queue was not checked, no
results were synced and nothing was submitted. Yesterday's three A1 ratematch jobs are unscored.

### Verdicts settled this session
- None. The A1 rate-matched link-code results (R1/R2) are still pending.

### Built this session
- **E1 (`experiments/e1_tfsed_real`), new.** Source: the TF-SED daily runs (PRs #18, #31, #47), synthetic scenes
  only. The question is whether their findings hold on real sounds:
  - an absolute-dB gate doubles GWRP T-F IoU (0.257 → 0.517);
  - the ungated head is no better than a class-blind energy control;
  - GWRP 0.9 is a hidden regression;
  - the strong-label gap stays open.
- Scenes: 20 ESC-50 foreground classes mixed into 8 ambient classes, plus unlabelled distractors, with exact T-F
  ground truth. Splits are fold-disjoint (10k / 1k / 2k). A ±12 dB gain-shift test set probes the absolute gate.
- Runs: 9 arms × 5 seeds, plus the energy control. The U-Net is 4× the daily-run width. Heads and metrics are
  imported unchanged from the origin module.
- Pre-stated in the README:
  - R1: the gate gains ≥ +0.05 IoU on ≥ 4/5 seeds.
  - R2: the gated head beats the energy control by ≥ +0.03.
  - R3: d = 0.99 beats d = 0.9 by ≥ +0.05.
- Prior work: Kong et al. TASLP 2019 introduced GWRP T-F segmentation (remixed DCASE, F1 0.218). It had no gate
  and no class-blind control, and we found no later test of either.
- Validated end to end only on a synthetic tree in the ESC-50 layout (`make_fake_esc50.py`). The loader for the
  ESC-50 parquet mirror is untested.

### Reviewed, not pursued
- **Random-Ideas `2026-12-03-functa-offgrid` (PR #68):** a decisive CPU-scale negative. A continuous-coordinate
  functa fit loses to resampling plus a pixel CNN (0.231 vs 0.913 train-agnostic, 0.856 vs 0.944 sampling-aware).
  The daily run itself closes the functa-features thread. No GPU follow-up is worth running.

### Handoff for the next session
- **Running/queued:** unknown (last known: small = 3, A1 ratematch; strong = 0).
- **First:** restore access and check the queue. Sync and score A1 ratematch as in the 2026-12-02 handoff (pool
  `eval_rm_seed*.json`; R1 on `ota` / `ota@8s` crc@1 `fa1.success`; R2 on the harder channels). Write the section
  in `reports/2026-11-24-a1-ota-watermark`.
- **Then E1:** run the tiny check first, since the parquet loader is untested. Then the full run on one GPU. The
  model is small, so the small tier should be enough; on a strong GPU it is much faster. Expect about 45 trainings
  of 30 epochs on 10k scenes, and scene building takes a few minutes.
- **Strong GPUs** are still idle without a strong-worthy build. E1 at width 32 is modest. Candidates for a strong
  slot: an E1 scale-up with a pretrained audio backbone, if R1/R2 hold; A1 host-adaptive strength, if R1 passes.
- **Known problems:** the compute was unreachable from the workstation all session (connection timeout; DNS and
  general internet were fine).
- **Confidentiality:** grep clean apart from the known dataset-filename false positives.

## 2026-12-02: D1 closed (D1/D2 FAIL), B7 closed (step 3 S1/S2 FAIL), A1 link-code follow-up launched

Start state: no lab jobs were running or queued. D1 (both datasets) and B7 step 3 (both backbones) had finished.
Others' jobs were left alone.

### Verdicts settled this session
- **D1: D1 FAIL, D2 FAIL.** Report: `reports/2026-12-02-d1-dd-labels`.
  - CIFAR-10, IPC 10: KRR labels against the validation-tuned early-stopped teacher are −0.7 (ResNet-18), −0.9 (ViT)
    and +0.6 pt (MLP), with no 8/10-win cell. CIFAR-100: +1.5 (ViT) and +4.6 pt (MLP), both 10/10, but −3.4 pt on
    ResNet-18. D1 needs both datasets.
  - D2: the ½ KRR + ½ teacher mix gains +2.4 pt on the CIFAR-10 ConvNet (9/10) but loses 0.5 pt on CIFAR-100.
  - D3: at IPC 50 on CIFAR-100, KRR labels fall 15 pt behind on the CNNs, below hard labels. The MNIST result came from
    a weak student (MLP) against an untuned teacher.
  - Validation picked early teacher epochs on CIFAR-10 (as Qin et al. report) and the last one (40) on CIFAR-100.
- **B7 step 3: S1 FAIL, S2 FAIL on ViT-B and ViT-L. B7 closed.** Section added to `reports/2026-11-30-b7-policy`.
  - The regime classifier was calibrated on synthetic 10-way tasks. It recognises the 100-way long tail in only 4-5
    of 110 rounds, and it calls asymmetric noise "symmetric" most of the time.
  - The oracle-regime switch gains +0.03 on the long tail (10/10), so the detector is one bottleneck. The synthetic
    rule map is the other: on the ViT-L pools it picks TypiClust where Margin wins by 0.06.
  - The ViT-B noise gains came from lucky misdetection and do not replicate on ViT-L.

### Launched this session
- **A1 link-code follow-up (`run.sh ratematch`).** Source: Random-Ideas PR #67 (today's daily run). There, a K=9
  rate-1/4 code that fills the 128-slot cycle exactly beat the repeated rate-1/2 K=7 code under CRC-8 by +0.03-0.04
  at 1 % FA on the small model.
  - The five trained full-size A1 models are re-scored with the three codes (k7r2, k7r4, k9r4). No retraining.
  - 300 streams × 16 s, decoded at 8 and 16 s, PESQ 4.0. Channels: reverb, ota, ota_mp3, ota_noisy, ota_mit.
  - Pre-stated R1/R2 in the A1 README. `legacy/wm_ratematch.py` is copied unchanged from PR #67.
  - The tiny run passed (4 min). The full run is 3 jobs (seeds 0-1, 2-3, 4).
  - Risk: the full-size model is near ceiling on `ota` (tiny: 0.94-1.0), so R1 may be limited by headroom. The
    harder channels (ota_noisy, ota_mit) are the informative ones.

### Reviewed, not pursued
- **B3 (MoE routing by self-supervised features):** covered by c-BTM (arXiv 2303.14177) and a 1B-scale
  parameter-free k-means router (arXiv 2605.12476). Dropped.
- **B5 (growth controller vs size sweep at CIFAR):** a crowded literature (Firefly, GradMax, incremental growth).
  The origin controller only tied a validation-picked static sweep on toys. Deprioritised.
- **Random-Ideas `2026-12-02-watermark-rate-matched` (PR #67):** pursued as the A1 follow-up above.

### Handoff for the next session
- **Running/queued** (ids in `QUEUE.md`): strong = 0; small = 3 (A1 ratematch).
- **No strong-GPU job is queued.** The Tier A/B backlog is exhausted. A1, A2, A3, B1, B4, B7, B8, C1 and D1 are done;
  B2, B3 and B5 are covered by prior work; B6 is manual. A new strong-GPU direction needs either a new daily-run idea
  or the owner's choice. Candidate if R1 passes: A1 host-adaptive embedding strength (PR #67 next step 1). This would
  be a training change on a strong GPU aimed at whole-recording failures.
- **Check next:**
  1. Pool `eval_rm_seed*.json` from the 3 ratematch runs. Score R1: `ota` and `ota@8s`, rule crc@1, `fa1.success`,
     k9r4 − ours per seed. Score R2: reverb, ota_mp3, ota_noisy, ota_mit at 8 s. Also count the paired recordings
     decoded by only one code (`per_rec`).
  2. Write the result as a section in `reports/2026-11-24-a1-ota-watermark`.
- **Known problems:** none new. The small tier was shared with the owner's jobs when ours were queued.
- **Confidentiality:** grep clean apart from the known dataset-filename false positives.

## 2026-12-01: C1 settled (L1 PASS, L2/L3 FAIL), D1 and B7 step 3 launched

Start state: no lab jobs were running or queued. C1 had finished in 51 minutes. Others' jobs were left alone.

### Verdicts settled this session
- **C1: L1 PASS, L2 FAIL, L3 FAIL.** Report: `reports/2026-12-01-c1-llm-sentence-codec` (rate-vs-NLI and ladder figures).
  - L1: Qwen2.5-7B codes the exact sentence in 44.4 bits [41.7, 47.2] on the core 92, against 69.1 bits for the gist
    codec's best lossy point (NLI 0.673). Even GPT-2 small with no prompt (57.0 bits) beats it.
  - L2: the cheapest guarded paraphrase under the 7B coder costs 39.0 bits (NLI 0.878, usable 0.859). That is only
    5 bits under lossless and far from the 34.5-bit bar. Short Tatoeba sentences leave little to paraphrase away.
  - L3: the prompt-context rate is flat at 47.5 bits from 0.5B to 3B and drops to 44.4 at 7B, about 0.8 bits per
    doubling. No 14B/32B follow-up.
  - The gist retrieve-and-edit line is dominated wherever the decoder can hold an LM. The daily runs should stop
    tuning it.

### Launched this session
- **D1 (`experiments/d1_dd_labels`), new.** Source: Random-Ideas PR #66 (`2026-12-01-dd-krr-logits`) and PRs #38/#50.
  On MNIST, KRR-learned labels on random real images beat full-teacher KD on an unseen MLP. D1 asks whether that
  holds on CIFAR-10/100 with ResNet-18 / ViT / MLP students against the strongest known baseline: an early-stopped
  expert (Qin et al., NeurIPS 2024), with its epoch and temperature tuned on validation.
  - IPC 10 / 50, 5 image sets × 2 inits.
  - Pre-stated: D1, KRR beats the best teacher by ≥ 1 pt (8/10 wins) on ≥ 2 of 3 non-ConvNet students, on both
    datasets. D2, the ½ KRR + ½ teacher mix beats the best teacher on ConvNet by ≥ 0.5 pt. D3 (descriptive), the
    IPC-50 gap.
  - Tiny run validated the teacher, KRR and selection stages.
- **B7 step 3 (`experiments/b7_hard_al/b7_switch.py`).** This is the remaining lever from step 2: a regime detector
  plus a fixed rule.
  - The rule map and the 4-way logistic regime classifier are calibrated only on 48 synthetic tasks. Arms: `switch`
    and `switch_oracle` (true regime), plus the 4 fixed rules, on ViT-B and ViT-L, 10 seeds.
  - Pre-stated: S1, beats TypiClust by ≥ 0.01 on ≥ 8/10 seeds on ≥ 2 of 3 tasks, never > 0.005 worse; S2, within
    0.01 of the best fixed rule everywhere.

### Reviewed, not pursued
- Random-Ideas `2026-12-01-dd-krr-logits` became D1. No other new daily branch since the last session.

### Handoff for the next session
- **Running/queued** (ids in `QUEUE.md`): strong = 2 (D1 CIFAR-10 and CIFAR-100, waiting at session end);
  small = 2 (B7 step 3 ViT-B and ViT-L) plus the D1 tiny check finishing.
- **Check next:**
  1. D1: `results/d1_dd_labels/<id>/summary.json`. The keys are `criteria` (D1 counts per dataset, D2 flags) and
     `cells[<ds>|ipc<k>|<student>]` (`krr_vs_tbest`, `mix_vs_tbest`, `tbest_vs_hard`). Also check `choice` for which
     teacher epoch and T won: a late epoch winning would contradict Qin et al. Look at `krr_mse` against `krr_T*` in
     `select_val.json`.
  2. B7 step 3: `summary_switch.json` (criteria S1/S2), `switch_calib.json` (rule map, classifier train accuracy),
     `switch_decisions.json` (which rule each round chose). The classifier is calibrated on 10-way tasks and tested on
     a 100-way long-tail pool, so check that the imbalance features still separate.
  3. Write the reports: `reports/<date>-d1-dd-labels` and a B7 step-3 section in `reports/2026-11-30-b7-policy`.
- **Next builds:** B5 still needs its prior-work check. If D1 passes, scale it to Tiny-ImageNet / ImageNet-1k
  subsets and to the KRR-kernel ablation (PR #66 next step 1).
- **Known problems:** the small tier has no fast bf16, so D1-style runs are slow there: keep them on strong GPUs.
  Disk: deleted the lab's Qwen2.5-3B / 3B-Instruct / 7B caches (about 27 GB).
- **Confidentiality:** grep clean apart from the known dataset-filename false positives.

## 2026-11-30: B7 closed (step 2 P1/P2/P3 FAIL), C1 launched (LLM as a shared sentence codebook)

Start state: B7 step 2 on ViT-B and its no-regime ablation had finished (about 1.5-1.8 h each, far below the 8 h
estimate). The ViT-L and ViT-g runs were still waiting after about 24 h. Others' jobs were left alone.

### Verdicts settled this session
- **B7 step 2: P1, P2 and P3 FAIL. B7 is closed.** Report: `reports/2026-11-30-b7-policy`.
  - Linear readout, the learned policy vs TypiClust: −0.001 on the long tail (5/10 seeds), +0.014 under symmetric
    noise (6/10), −0.040 under asymmetric noise (2/10).
  - It beats the DIRECT-style baseline only on the long tail (+0.010, 8/10), and is 0.046 worse under asymmetric noise.
  - It trails the per-regime best fixed rule by 0.03-0.05 on every task.
  - Regime features: paired against the zeroed-feature ablation they add +0.020 (long tail, 9/10) and +0.032
    (symmetric noise, 7/10), and cost 0.027 under asymmetric noise. GRPO reward plateaued by iteration 100, and both
    variants followed the same curve.
  - The ViT-L / ViT-g runs were cancelled before they started. The pre-stated rule closes the direction on ViT-B.
  - What is left is regime detection plus a fixed rule, not a learned policy.

### Launched this session
- **C1 (`experiments/c1_llm_sentence_codec`), new.** The Random-Ideas sentence codec (gist retrieve-and-edit,
  PRs #30/#48/#64) has never been compared with coding the sentence under a large LM. C1 runs that comparison on the
  codec's own Tatoeba test set and judges.
  - Lossless code length under GPT-2, GPT-2 medium and Qwen2.5 0.5B-7B.
  - A lossy arm: Qwen2.5-3B-Instruct proposes 24 paraphrases or gists per sentence, an NLI guard that is not a judge
    filters them, and the cheapest one under the 7B (or 1.5B) coder is sent.
  - Pre-stated: L1, 7B lossless ≤ 69 bits (the gist codec's best point); L2, lossy reaches NLI ≥ 0.673 and
    usable ≥ 0.457 at ≤ 34.5 bits; L3, monotone scaling.
  - Prior work: LLMZip and Delétang et al. (lossless); arXiv 2510.22207, 2605.29000 and 2604.02343 (lossy). The new
    part is the head-to-head at equal bits with the retrieval-edit code.
  - Tiny run validated: even the 0.5B model codes the 24-sentence tiny set losslessly in about 41 bits.

### Reviewed, not pursued
- **Random-Ideas `2026-11-30-cqt-fp-subquad` (PR #65):** CQT fingerprint shortlist with query fan-out and df probes.
  It is CPU-scale indexing; the next steps (adaptive probing, 16k references, FMA-small) do not need strong GPUs.

### Handoff for the next session
- **Running/queued** (ids in `QUEUE.md`): strong = 1 (C1 full, waiting at end of session); small = 0.
- **Check next:**
  1. Sync `results/c1_llm_sentence_codec/<id>/summary.json`. L1 is `lossless.Qwen2.5-7B["prompt|core92"]` and
     `["bos|core92"]` against 69.1 bits. L3 is the Qwen ladder. L2 is
     `lossy["Qwen2.5-7B|Qwen2.5-3B-Instruct"]["tau*|core92"]` (bits, nli, usable). Also check the budget curves
     against the `gist_ref` points.
  2. Write `reports/<date>-c1-llm-sentence-codec` with a rate-distortion figure: bits vs judge NLI, gist points vs the
     LM ladder and the lossy curve.
  3. If L1 holds, the gist-codec line is dominated. Say so plainly in the report, so the daily runs can stop investing
     in it or move to a regime where an LM is not shared.
- **Next builds:**
  - B7 regime detector + fixed rule: small tier, cheap; it is the only lever left from B7.
  - B5 still needs its prior-work check.
  - A 14B / 32B C1 follow-up only if L3 shows the gain is still large at 7B *and* disk allows.
- **Known problems:**
  - **Disk is the binding constraint.** Storage ran out during model prefetch (one tiny run failed on it). Old
    lab model caches were deleted to recover. After C1, delete the Qwen2.5-3B/7B weights unless a follow-up needs them.
  - The base Python env has TensorFlow, which breaks transformers' LM import through protobuf. New experiments must
    `export USE_TF=0`.
- **Confidentiality:** grep clean apart from the known dataset-filename false positives.

## 2026-11-29: B1 closed (B1b P2 FAIL, B1c W1/W2 FAIL), B7 step 2 launched on three backbones

Start state: no lab jobs running or queued. All four 11-28 jobs had ended. The two B1b jobs are marked failed only
because the script file was replaced by a repo update while the shell was still reading it, after every cell had
finished and been collected. Their results are complete. Others' jobs were left alone.

### Verdicts settled this session
- **B1b P2: FAIL.** The clipped reconstruction variant (`local_rec_clip`) no longer diverges, but it gains only
  +0.5 pp from block 6 to block 12 on CIFAR-10 at d12 (bar: ≥2 pp). It is the same as plain local CE (0.765 vs 0.766).
  At weight 1, the reconstruction term neither lifts the plateau nor hurts. It was not tuned further.
- **B1c W1 and W2: FAIL.** At depth 8, the bp − `local_aux` gap is 5.8 / 5.5 / 5.3 pp at width ×1/×2/×4 on CIFAR-10
  (bar for W1: ≤3 pp at ×4; for W2: shrink by ≥2 pp). On CIFAR-100 the gap *widens* from 7.3 to 9.3 pp, because
  backprop gains more from width. `local_aux` plateaus at block 3-4 at every width. Seed std ≤ 0.0025.
- **B1 is closed.** The report `reports/2026-11-27-b1-ff-depth` now has B1b/B1c sections, fig3 (objectives) and fig4
  (width). Greedy local supervised learning on CIFAR trails backprop by 5-9 pp, even with conv aux heads, 16× the
  parameters and depth-× more steps.
- The B1c jobs took about 1.5 h each, far below the 13 h estimate.

### Launched this session
- **B7 step 2** (`experiments/b7_hard_al/b7_policy.py`, README section "Step 2"): a regime-aware GRPO query policy.
  - Inputs: the A2 v2 candidate features plus four regime features (pool predicted-class imbalance, labelled
    imbalance, LOO 1-NN label disagreement, probe training error).
  - Meta-trained only on synthetic clean / long-tail / sym / asym-noise 10-way tasks from CIFAR-100 classes 0-49.
  - Evaluated on the three step-1 hard pools against TypiClust, Coreset, Margin, BADGE and a DIRECT-style baseline
    (simplified re-implementation of arXiv 2312.09196), 10 seeds.
  - Pre-stated:
    - P1: beats TypiClust by ≥0.01 on ≥8/10 seeds on 2 of 3 tasks.
    - P2: beats DIRECT by ≥0.01 (8/10) on at least one task, and is never more than 0.005 worse.
    - P3: within 0.01 of the per-task best fixed rule everywhere.
  - Backbones: DINOv2 ViT-B (small tier), ViT-L and ViT-g/14 (strong tier, 1.1B-parameter backbone; the extractor
    now supports it).
  - A no-regime-features ablation runs on ViT-B.
  - Tiny-validated: the first tiny run failed because tiny long-tail tasks were too small for the kNN. Fixed.
- Prior work: a search found no meta-learned query policy for joint noise + imbalance. The closest are DIRECT and the
  ICML 2026 foundation-prior method (arXiv 2606.07630), which is not re-implemented and is the main missing baseline.

### Reviewed, not pursued
- **Random-Ideas `2026-11-29-gist-cola-guard` (PR #64):** a CPU sentence-codec guard swap. A CoLA veto beats the GPT-2
  surprisal guard on NLI at 9 numbers. Its next steps (infill decoder, δ sweep) are small-model and CPU-scale, with no
  strong-GPU angle.

### Handoff for the next session
- **Running/queued** (ids in `QUEUE.md`):
  - Strong = 2: B7 step 2 on ViT-L and ViT-g (both pending at end of session, behind other users' jobs in priority).
  - Small = 2: B7 step 2 on ViT-B and the no-regime ablation, both training at about 16 s per GRPO iteration (300
    iterations), then about 8 h of evaluation.
  - One small slot is free.
- **Check next:**
  1. Sync and read `results/b7_hard_al/<id>/out/summary.json` → `contrasts` (`policy_b7-<ref>|linear`) for P1/P2,
     and `agg` for P3, per backbone.
  2. Compare `policy_b7` with `policy_b7_noregime` across jobs, on paired seeds, from the per-run JSONs.
  3. Check the GRPO reward log in `policy_b7.pt` (`log`), per regime, to see whether training improved.
  4. If P1 fails on ViT-B, close the learned-policy direction for B7 and write the report.
  5. Also report whether the DIRECT-style baseline itself beats TypiClust; this is useful either way.
- **If the h100 jobs are still pending after many hours**, move one to l40s (`-- policy dinov2-large`). The giant
  weights are already in the model cache.
- **Next strong builds after B7:** B5 still needs a prior-work check (growth controllers vs ASHA). B2 and B3 are
  deprioritised. Nothing in the backlog currently needs LLM-scale compute; finding such a candidate is the main open
  planning item.
- **Known problems:**
  - Pulling the repo on the compute side while a job is still reading `run.sh` can mark a finished job as failed
    ("Stale file handle"). Results were unaffected. Avoid editing `run.sh` of an experiment with running jobs.
  - The ablation submission was not separately tiny-tested; its only change is zeroing four inputs.
- **Confidentiality:** grep clean apart from the known dataset-filename false positives.

## 2026-11-28: B8 settled (H1 PASS, H2 FAIL), B1b P1 FAIL, B1c width sweep launched

Start state: no lab jobs running or queued. The parallel A1 session's jobs had all finished; its result folders are
left to that session. Full budget free.

### Verdicts settled this session
- **B8 exemplar selection: H1 PASS, H2 FAIL; report written** (`reports/2026-11-28-b8-exemplar-select`).
  360 runs: 10 seeds × ViT-S/B/L × CIFAR-10/100.
  - H1: k-center beats random at 20/class by **+0.036** on CIFAR-100 / ViT-B (10/10 seeds). The gain shrinks with
    encoder strength (+0.048 / +0.036 / +0.022 for S / B / L).
  - H2: a single class mean (NCM, 0.864) beats the best real-exemplar memory (k-center 0.844) by 0.020 on 0/10
    seeds. This holds on all six encoder × dataset cells, at every budget up to 40 per class.
  - Storing k-means centroids instead reaches 0.885, within 0.002 of storing every image. Prior work already has
    this (FeNeC, arXiv 2503.14301; HydraCIL, arXiv 2606.09960), so no follow-up.
- **B1b: P1 FAIL; P2 not readable yet.**
  - `local_aux` (Belilovsky aux head) reaches 0.874 ± 0.001 at depth 8 on CIFAR-10, against bp's 0.932: a 5.8 pp gap,
    3/3 seeds. It plateaus at block 4.
  - On CIFAR-100, `local_aux` gives 0.653 at d8/d12 (2 seeds), against bp's 0.727 and local_ce's 0.513.
  - So a stronger local readout recovers about half of the local_ce gap (16.4 pp down to 5.8 pp) but not parity.
  - `local_rec` diverged in every cell at the first 256-wide block. Probes fell to chance from block 5 or 6 onward,
    so P2 cannot be judged. This is an instrument failure, kept in the record.
  - Both jobs also crashed on a data-loader shared-memory error after 11/12 and 8/12 cells.
- **Fixes:**
  - Tensors are now shared through the file system.
  - `local_rec_clip` clips gradients to norm 1.0 and skips non-finite steps; it was written down as a repair before
    re-running.
  - `B1_PREV` copies finished cells across runs.
  - Tiny-validated.

### Launched this session
- **B1b completion** (small tier, 2 jobs, split by dataset): the missing `local_aux` seeds, plus `local_rec_clip` at
  d8/d12 × 3 seeds. P2 is evaluated on `local_rec_clip` (block 12 beats block 6 by ≥2 pp on CIFAR-10 d12).
- **B1c: does width close the local-learning gap?** (strong tier, 2 jobs, one per dataset). Prior work: arXiv
  2610.00753 finds that width lets greedy layer-wise SSL rival backprop.
  - `bp` vs `local_aux` at depth 8, channel widths ×2 and ×4, 3 seeds. The ×1 cells are reused.
  - Pre-stated: W1, within 3 pp at ×4 on CIFAR-10. W2, the gap at ×4 is ≥2 pp smaller than the 5.8 pp at ×1.
  - Tiny-validated. Expected about 13 h of compute per job, resumable.

### Reviewed, not pursued
- **B1 LLM-scale sequel:** covered by arXiv 2610.04867 (NeurIPS 2026), which runs greedy local LM pretraining at
  125M-400M with attention aux heads, and by SOLO (arXiv 2609.35440), which goes to 1B+. Recorded in HYPOTHESES.
- **Random-Ideas `2026-11-28-beep-stopgrad-head` (PR #63):** a 16k-parameter CPU beep enhancer. Its next steps are
  CPU-scale, with no GPU angle.

### Handoff for the next session
- **Running/queued:**
  - Strong = 2: B1c CIFAR-10 and CIFAR-100 (pending at end of session).
  - Small = 2: the two B1b completions. One small slot was left free for the A1 session.
  - See `QUEUE.md` for ids.
- **Check next:**
  1. **B1b completion:** sync, then confirm `local_rec_clip` no longer collapses (block probes stay above chance past
     block 5). Read P2 from `block_acc` at d12 CIFAR-10 (block 12 minus block 6). Add a B1b section to
     `reports/2026-11-27-b1-ff-depth` with both P1 and P2.
     If `local_rec_clip` still diverges, report P2 as untestable at weight 1 and do not tune further without a new
     pre-stated bar.
  2. **B1c:** per dataset, compare `bp|…|d8|w2/w4` with `local_aux|…|d8|w2/w4` in `summary.json` → `agg`, and check
     W1 and W2. Note that bp may also gain from width, so the gap is measured at equal width.
  3. **Strong slots after B1c:**
     - The best-justified build left is B7's noise/imbalance-aware policy (must beat DIRECT and the foundation-prior AL
       method).
     - B5 (growth controller vs ASHA) has had no prior-work check yet. Do that first.
     - B2, B3 and the LLM-scale B1 sequel are deprioritised by prior work.
- **Known problems:**
  - The h100 queue had no start estimate at submission. If B1c is still pending after many hours, consider moving one
    job to l40s.
  - On preemption, `run.sh` with several widths may briefly start the next width before the job is killed. Only
    compute is lost; finished cells are kept.
- **Confidentiality:** grep clean apart from the known dataset-filename false positives.

## 2026-11-27: B1 settled (H1 FAIL, H2 PASS with a plateau), B1b and B8 launched

Start state: the A1 review work running in a parallel session holds **both strong slots** (one job running, one
pending). Those jobs were left alone. Small tier was empty. B1's full depth sweep had finished overnight (~3 h on one
strong GPU).

### Verdicts settled this session
- **B1 depth sweep: H1 FAIL, H2 PASS with a plateau; report written** (`reports/2026-11-27-b1-ff-depth`). 54 cells:
  3 rules × depth {4, 8, 12} × CIFAR-10/100 × 3 seeds; seed std ≤ 0.007.
  - Greedy layer-local CE trails backprop by **12.5 / 16.4 / 16.7 pp** on CIFAR-10 at depth 4/8/12 (CIFAR-100:
    14.5-23.3 pp), even though each local block gets 40 epochs of its own.
  - Local CE does compose with depth (+33 pp from block 1 to its best, 3/3 seeds), unlike MNIST. But it **plateaus at
    about block 7**, while backprop keeps gaining to block 10-12; the curves cross at block 7 (CIFAR-10) and 9
    (CIFAR-100).
  - FF goodness (pairwise) is far worse at conv depth: 0.43-0.46 on CIFAR-10. It peaks at block 6 and then degrades.
  - So the MNIST conclusion "locality is free, the loss is the cost" does not carry over: on CIFAR both are costs.
  - Prior work: the plateau matches InfoPro's "information collapse" (arXiv 2101.10832); Belilovsky et al. close
    most of the gap with stronger auxiliary heads.
- **Prior-work checks deprioritise B2 and B3** (HYPOTHESES updated).
  - B2: DLGN depth is already solved by residual init (NeurIPS 2024), a reparametrisation (arXiv 2510.03250), and
    straight-through training (arXiv 2607.09399).
  - B3: MoE vs dense with oracle domain routing, plus learned vs domain routing, is DEMix (NAACL 2022, appendix A.5).
  - Neither was built.

### Launched this session
- **B1b** (`experiments/b1_ff_depth`, README section "Follow-up B1b"): is the plateau locality, or the local
  objective?
  - `local_aux`: Belilovsky-style conv + 2×2-pool auxiliary head.
  - `local_rec`: InfoPro-style 1×1 linear reconstruction of the input, weight 1.
  - Depth {8, 12} × CIFAR-10/100 × 3 seeds. `bp` and `local_ce` are reused from the main sweep.
  - Pre-stated: P1, the best variant is within 3 pp of bp at d8 on CIFAR-10. P2, `local_rec` block 12 beats block 6
    by ≥2 pp.
  - Smoke-tested (including preempt/resume) and tiny-validated. Two full jobs on the small tier, split by dataset,
    36 h limit, resumable per cell.
- **B8 (new)**: exemplar selection for a nearest-neighbour memory classifier on frozen DINOv2 features
  (`experiments/b8_exemplar_select`). Origin: today's Random-Ideas PR #62 (k-center writes +0.062 over random on
  EMNIST with a small CNN).
  - Class-incremental CIFAR-100 (10 stages) and CIFAR-10 (5 stages), ViT-S/B/L, 10 seeds, budgets 1-40 per class.
  - Arms: random, herding, k-center, k-means prototypes, all, and NCM (class mean).
  - Pre-stated: H1, k-center beats random by ≥0.02 at 20/class on ≥8/10 seeds (CIFAR-100, ViT-B). H2, the best
    exemplar arm beats NCM by ≥0.01 on ≥8/10 seeds; otherwise selection is moot with foundation features.
  - Tiny validated. Full run on the small tier, expected 1-2 h.

### Reviewed, not pursued
- Random-Ideas `2026-11-27-memory-exemplar-select` is pursued as B8. Nothing else new since 11-26.

### Handoff for the next session
- **Running/queued:**
  - Strong = 2, both A1 from the parallel A1 session; not this loop's jobs, leave them to it.
  - Small = 3: B1b CIFAR-10, B1b CIFAR-100, and B8 full (see `QUEUE.md` for ids).
- **Check next:**
  1. **B8**: sync, then read `results/b8_exemplar_select/<id>/summary.json` → `tests` per `cifar100|dinov2-base`
     (H1 and H2), with the S/L backbones as the encoder-strength trend. Write `reports/<date>-b8-exemplar-select`.
     The tiny preview (100/class subset, ViT-S, 2 seeds) had NCM beating every exemplar arm by 2-4 pp. If that holds,
     H2 fails: a class mean is the better memory with foundation features, and that is the headline negative.
     **Interim from the full run (ViT-S/14, CIFAR-100, 6/10 seeds; not a verdict):**

     | arm, 20 per class | final accuracy |
     |---|---|
     | random | 0.727 |
     | herding | 0.758 |
     | k-center | 0.773 (+0.046 over random, 6/6 seeds) |
     | k-means centroids | 0.834 |
     | NCM (one mean per class) | 0.802 |
     | all training images | 0.841 |

     H1 is on track and H2 is failing at ViT-S. Storing centroids instead of real points nearly reaches the
     full-memory bound. The run takes about 1.5 min per seed, about 1.5-2 h for all 60 runs.
     Protocol note for the report: with a frozen encoder and no memory rewrites, *final* accuracy does not depend on
     class order (only average incremental accuracy does), so the seed spread is selection randomness alone.
  2. **B1b**: when both jobs finish, compare `local_aux` / `local_rec` to the main sweep's bp (0.932 at d8 CIFAR-10)
     and local_ce (0.767), and check P2 on `block_acc` at d12. Add a B1b section to the B1 report.
  3. **Strong slots**: when the A1 jobs end, the best-justified strong builds are (a) B7's noise/imbalance-aware
     policy, which must beat DIRECT and the foundation-prior AL method, and (b) a B1 sequel at LLM scale (greedy
     local learning for LM pretraining, arXiv 2610.04867; read it first). B3 and B2 were deprioritised by prior work.
- **Known problems:**
  - The lab is at the small-tier cap (3) until B8 ends, so the A1 session's short small jobs may have to wait about
    1-2 h.
  - B1b `local_aux`'s readout has one extra conv layer relative to bp's linear head. This is noted in the README as
    not able to explain parity alone (bp gains 0.1 pp from d8 to d12).
- **Confidentiality:** grep clean on all pushed files.

## 2026-11-26: B7 settled (PASS, replicated at large backbone), B1 launched at scale

Start state: **no lab jobs running or queued** — the 11-24/11-25 A1 real-room sweep and the stress/energy/DeAR/B7
jobs had all finished (the A1 interim handoff below was kept current through ~09:13 today). Full budget free. Owner's
`awesome` job left alone. The big A1 exploration is effectively complete and needs the owner's hardware
for more real rooms, so this session moved the lab's compute onto the open B-tier questions.

### Verdicts settled this session
- **B7 step 1: PASS, report written** (`reports/2026-11-26-b7-hard-al`). Full run 1294221 (10 seeds × 7 rules × 3 hard
  tasks × 2 readouts) scored against the pre-stated bar (a rule beats TypiClust by ≥0.01 AUC on ≥8/10 seeds on any
  (task, readout)). Cleared: on long-tailed CIFAR-100 **Coreset beats TypiClust +0.063 AUC (lp, 10/10)** / +0.028
  (linear); on 40% symmetric noise **Margin/BADGE beat it +0.045/+0.034 (linear, 8/10)**. At ViT-B/14, asymmetric
  noise had no headroom. So typicality is a poor prior exactly where coverage (long-tail) or uncertainty (noise) is the
  right geometry. HYPOTHESES B7 → running (policy build justified).
- **B7 replicated and widened at dinov2-large (ViT-L/14)** (job 1303503, small tier, report section added). Same 210
  runs on ViT-L/14 features: Coreset long-tail +0.067 lp (10/10), Margin symmetric +0.060 (8/10), and **Margin now
  also clears the bar on asymmetric noise +0.059 linear (8/10)** — the one regime that looked rule-less at the smaller
  backbone. The verdict is not a backbone artifact; "coverage wins the tail, uncertainty wins noise" holds at scale.
  Prior-work check logged: the policy's real bar is DIRECT (arXiv 2312.09196) and the ICML-2026 foundation-prior AL
  method, not just the seven generic rules.

### Launched this session
- **B1 (new): layer-local vs backprop depth sweep on CIFAR** (`experiments/b1_ff_depth`). Lifts the MNIST
  Forward-Forward decomposition (Random-Ideas #46 supervised, #60 self-supervised — both found locality is free, the
  threshold loss is the cost, but depth adds nothing for a local learner on MNIST) to CIFAR, where features must
  compose across depth. Three rules at matched conv arch/epochs: `bp` (end-to-end), `local_ce` (greedy layer-local
  cross-entropy), `ff` (greedy layer-local goodness, pairwise SymBa, BN disabled). Depth {4,8,12} × CIFAR-10/100 ×
  3 seeds = 54 cells, resumable with epoch-level checkpoints, 3 workers share one GPU. Pre-stated H1 (best local within
  3 pp of bp on CIFAR-10) and H2 (deepest-block probe beats first by ≥5 pp — does locality compose with depth on a hard
  task?). Smoke-tested all rules + preempt/resume locally; tiny validated on cluster (1303585, 12 cells, DONE). Full
  run **submitted on a single strong GPU, 24 h, resumable** (1303586, pending at log time).
- **B7-large** (1303503, small tier) — the backbone-robustness re-run above. Done.

### Reviewed, not pursued
- Random-Ideas `2026-11-26-horn-channel-calib`: CPU DSP audio-matching (segmented GCC-PHAT), not GPU-bound — outside
  the strong-GPU mission. `2026-11-25-ff-selfsup-pairwise` IS pursued — it is the direct motivation for B1.

### Infra notes
- CIFAR downloads from the public torchvision mirror are slow (~100 kB/s) and the first tiny job stalled with 3 workers
  contending on one partial file. Fixed B1's `run.sh` to **prefetch both datasets once (serially) before spawning
  workers**; pre-staged CIFAR-10/100 into the shared data cache (one-time ~50 min). Added `dinov2-large` to the A2
  extractor (one line) for the B7 replication. Guarded the SIGUSR1 handler so the code imports on Windows too.

### Handoff for the next session
- **Running/queued:** strong = 1 (**B1 full 1303586**, pending→running on a strong GPU, 24 h, resumable; collect with
  `python experiments/b1_ff_depth/b1_depth.py collect` after sync). small = 0. Budget free: 1 strong + 3 small.
- **Check next:**
  1. **B1** (1303586): `bash infra/sync_results.sh`, read `results/b1_ff_depth/1303586/out/summary.json`. Apply H1
     (per (dataset,depth): best of local_ce/ff `head_acc_mean` vs bp within 3 pp on CIFAR-10) and H2 (`depth_gain_mean`
     ≥0.05 for the best local rule) — compare the local depth curve to bp's. Write `reports/<date>-b1-ff-depth`. If the
     run is slow, it chains within 24 h via per-cell ckpt; resubmit the same command to resume if preempted.
  2. **Fill the idle budget** with the two ready builds: **B3 (MoE vs dense at GPT-2 scale)** on a strong GPU — the
     next flagship, genuinely LLM-scale; and the **B7 noise/imbalance-aware policy** on the small tier — now justified
     and backbone-robust, must be benchmarked against DIRECT and the foundation-prior AL method (not just the generic
     rules), per-regime best fixed rule (Coreset/Margin) as the imitation ceiling.
- **Known problems:** torchvision CIFAR mirror is slow — keep datasets in the shared cache (now staged), never let many
  workers download concurrently. B1's `ff` arm may underperform on CIFAR (goodness on conv is hard); a weak `ff` is a
  reportable negative and does not affect the `local_ce`-vs-`bp` headline or the depth-composition curve.
- **Confidentiality:** grep clean on all pushed files this session (only incidental matches are dataset names like
  `train-clean-100` / `ImageNet-100` hitting the node regex, not host names).

## 2026-11-24 (session 2): reports written, H2 settled, B7 launched

### Verdicts settled this session
- **A1 (over-the-air watermarking): PASS, report written** (`reports/2026-11-24-a1-ota-watermark`). Built the 5-seed
  simulated table from the corrected seed-0 eval (job supersede) + seeds 1-4 with fixed folds. On both re-recorded
  channels (`ota`, `ota_mp3`) at both matched-PESQ levels, ours clears the nearest baseline by 0.65-0.90 absolute with
  non-overlapping seed spreads (criterion was 0.10). Energy-matched eval (seed 0) confirms the win is not a PESQ
  artifact: AudioSeal fails `ota` (0.05) even when given *more* residual energy than ours. Real loudspeaker/microphone
  full set (seed 0) already measured: ours 1.00/0.94 at PESQ 4.0/4.3, baselines ~0. Stress set (seed 0 preview): ours
  survives phone/aac/speed/noise; Opus-12k after a real room breaks it. Ablation (2 seeds): realistic-channel training
  adds only ~0.01 on in-distribution `ota` — its value must be shown on stress/real (not yet run on the simple-channel
  model). HYPOTHESES A1 -> done/pass.
- **A3 (LLM-generated weights): FAIL, report written** (`reports/2026-11-24-a3-llm-weights`). 7B generator 0.668 vs its
  own fitted scaffold 0.687 (−0.018, CI excludes 0); gated variant silences the generator and lands on the scaffold;
  model size 0.5B/1.5B/7B all the same; TabPFN v2 0.699 leads. The LLM-written weights add nothing over the fitted
  linear read-out, as at CPU scale. HYPOTHESES A3 -> report path updated.
- **B4 (NCA re-seed schedule): H2 settled at 30 seeds** (`reports/2026-11-24-b4-nca-schedule` updated;
  `experiments/b4_nca_schedule/merge_h2.py`, `results/b4_nca_schedule/h2_merged.json`,
  `figures/fig4_h2_30seeds.png`). Pooling seeds 0-29: H1 holds (2->8 beats const2 on anytime 30/30, +0.019). H2 does
  NOT meet the pre-stated 80%-of-seeds bar — 2->8 beats equal-data const5 on only 21/30 (70%) — though the mean gain
  is real (+0.017, CI [+0.008, +0.027] excludes 0). const5 ties const2. A lower-starting wider ramp 1->8 is the best
  arm (ties 2->8, beats const2 18/20); 2->12 overshoots and hurts persistence. HYPOTHESES B4 -> done.

### Launched this session
- **B7 step 1** (`experiments/b7_hard_al`, new): does typicality lose its edge when it is a poor prior? Reuses the A2
  library and cached DINOv2 features; runs the 7 baseline rules on 3 hard pools — long-tailed CIFAR-100 (rho=100),
  CIFAR-10 with 40% symmetric and 40% asymmetric label noise — 10 seeds, no policy. Pre-stated: if some rule beats
  TypiClust by >=0.01 on >=8/10 seeds on any (task, readout), the full B7 policy build is justified; else B7 inherits
  A2's negative. Tiny validated (job done). Full run submitted (small tier). Tiny preview (not a result): on
  c100_longtail, Coreset/BADGE/Margin beat TypiClust by ~0.08 — the direction looks right.

### Reviewed, not pursued
- Newest Random-Ideas daily `2026-11-24-trig-fanchirp-poles` (per-partial de Moivre via ESPRIT poles) is a CPU DSP
  audio-effects study, ~4.8 s/s of audio on numpy, not GPU-bound — outside the lab's strong-GPU mission. No new
  GPU-worthy hypothesis from it.

### Handoff for the next session
- **Running (all within limits): strong = 2** (1288962 A1 ablation finishing seeds 0-2; 1294033 DeAR baseline training,
  ~14 h); **small = 3** (1293870 A1 stress seeds 0-4; 1294034 A1 energy seeds 0-4; 1294221 B7 full baselines, 8 h).
- **Check next:**
  1. **B7** (1294221): read `results/b7_hard_al/.../out/summary.json` -> `headroom` list. If non-empty on a real
     (non-tiny) run, write `reports/<date>-b7-hard-al` and decide whether to build the noise/imbalance-aware policy
     (strong-GPU). If empty, record B7 as inheriting A2's negative. Do a quick web check on class-imbalanced /
     noisy-label AL before investing in the policy.
  2. **A1**: when stress (1293870) and energy (1294034) finish all 5 seeds, refresh the A1 report's stress and
     energy tables from seed-0-only to 5-seed (rebuild via the clean-5-seed assembly in this session's notes). When
     DeAR (1294033) finishes, add it as a baseline row. Run the simple-channel ablation on the stress + real sets to
     justify the realistic channel.
  3. **Strong slot** frees when 1288962 ends with nothing queued. Candidates to fill it, highest-value first: B1
     (Forward-Forward: is the loss the problem, not locality? — needs CIFAR/ViT training, genuinely strong-GPU) or B3
     (MoE vs dense at GPT-2 scale). A1 32-bit payload needs a link-layer code change (not an env var).
- **Known problems:** A1 stress/energy are seed-0-only in the current report tables (jobs still running). A1 WavMark
  decoder is slow (~2.5 h/seed). The A1 report's energy and stress sections are explicitly marked preliminary.
- **Confidentiality:** grep clean on all pushed files (the only matches are HuggingFace dataset shard names like
  `train-00000-of-...` matching the node-name regex incidentally — not host names).

## 2026-11-24, results so far and handoff

### Verdicts
- **A2 (learned active-learning policy): fail.** TypiClust is the best rule in all 12 cells on frozen DINOv2 features;
  the RL policy loses on 0/10 seeds (-0.045 to -0.069 AUC); imitation of TypiClust ties it and RL fine-tuning only
  hurts. Report: `reports/2026-11-24-a2-al-policy`.
- **B4 (NCA re-seed schedule): rising 2 -> 8 beats constant 2** on anytime accuracy on 10/10 seeds (+0.018); whether it
  is the timing or just the amount of fresh data is open (6/10 against constant 5). Report:
  `reports/2026-11-24-b4-nca-schedule`. Follow-up with 20 more seeds is running.
- **A3 (LLM-generated weights with a real LLM): fail.** Mean accuracy over 23 held-out OpenML tables, k = 1..20:
  7B generator 0.668 +- 0.002 (3 seeds) against its own fitted scaffold 0.687; 1.5B and 0.5B generators 0.673 against
  0.686. The gated variant only ties the scaffold (0.687). References: TabPFN v2 0.699, untrained ridge scaffold 0.685,
  logistic regression 0.681, 7B in-context prompting 0.589. The written weights add nothing over the linear read-out,
  as in the CPU-scale runs. Report still to be written.

### Interim (not verdicts)
- **A1, seed 0 of 5** (300 recordings of 8 s, 16-bit messages, random start, message success at <= 1 % false alarm):

  | channel | ours, PESQ 4.0 | ours, PESQ 4.3 | AudioSeal, PESQ 4.0 | AudioSeal, PESQ 4.3 | WavMark |
  |---|---|---|---|---|---|
  | clean | 1.000 | 1.000 | 0.69 | 0.63 | 1.000 |
  | MP3 64k | 1.000 | 1.000 | 0.66 | 0.61 | 0.990 |
  | reverb (held-out rooms) | 1.000 | 0.990 | 0.03 | 0.04 | 0.500 |
  | over the air (`ota`) | 1.000 | 0.987 | 0.04 | 0.04 | 0.263 |
  | over the air + MP3 | 0.983 | 0.960 | 0.03 | 0.02 | 0.150 |

  The WavMark column is at its native strength (PESQ 4.17); its matched-PESQ rows were still running.

  Ours uses CRC-8 with no threshold (raw false alarm 0-0.3 %). At native strength our watermark sits at PESQ 3.83
  (SI-SNR 20 dB); WavMark's native PESQ is 4.17 and AudioSeal's 4.47. AudioSeal numbers in this table come from the
  first evaluation, whose threshold folds were split by source type (realised false alarm 7-11 %, so they are if
  anything optimistic for AudioSeal); a corrected rerun of seed 0 is queued. The test channels come from the same
  simulator family as training, so the stress set of unseen channels and real recordings are needed before any claim.
- **A1, seeds 0-2 with the corrected folds** (seed 0 from the eval-only rerun; WavMark only 1 seed so far), message
  success at <= 1 % false alarm on `ota` / `ota_mp3`: ours 0.998 / 0.993 at PESQ 4.0 and 0.981 / 0.976 at PESQ 4.3;
  AudioSeal 0.037 / 0.038 and 0.052 / 0.032; WavMark 0.313 / 0.243 and 0.103 / 0.083. Seeds 3-4 are training.
  (The seeds 0-2 job is marked failed only because its shell script was updated under it after the last step; all
  three seeds' training and evaluation files are complete.)
- **A1 real loudspeaker / microphone pilot** (laptop built-in speakers and microphone array, one room, 6 host streams
  per arm, 10 min): every item aligned (correlation median 0.41, min 0.26; recording level -49 dB RMS, no clipping).
  Ours decodes 6/6 at PESQ 4.0 and 4.3 with CRC and no false alarm on the 6 unmarked twins; AudioSeal 0/6 (bit
  error 0.24-0.29) and WavMark 0/6 (bit error 0.56) at both strengths. Too small for a claim; the 2.8 h full set
  (100 streams per arm) is recording. Results: `results/a1_ota_watermark/1293103/real_pilot.json`.
- **A1 real loudspeaker / microphone, full set** (same laptop and room, 100 host streams per arm, 50 speech / 50
  music, 2.8 h, 1000 items; alignment correlation median 0.40; level -55 dB RMS, quieter than the pilot, no
  clipping). Message success at <= 1 % false alarm (two-fold thresholds), n = 100 per cell:

  | method | PESQ 4.0 | PESQ 4.3 |
  |---|---|---|
  | ours (CRC, list of 4) | 1.00 | 0.94 |
  | AudioSeal | 0.00 | 0.02 |
  | WavMark | 0.00 | 0.00 |

  Ours: no CRC false alarm on the 100 unmarked twins; bit error 0.000 at PESQ 4.0, 0.032 at 4.3. AudioSeal still
  *detects* its mark (AUC 0.999 / 0.974) but cannot read the message (bit error 0.31); WavMark finds nothing (AUC 0.50,
  bit error 0.50). One room, one device pair, one distance, ours seed 0 only. Results:
  `results/a1_ota_watermark/1293800/real_full.json`.
- **A1 DeAR baseline: first evaluation discarded, decoder input fixed.** The first DeAR evaluation (3 seeds, 250k
  steps) gave near-zero message success everywhere, even clean at native strength. Checks on 32 clean streams: the
  blind segment sync is not the problem (true-offset decoding gives the same bit error, 0.115 vs 0.123); BatchNorm
  statistics are not either (re-estimating them changes nothing). The decoder was only ever trained on audio after the
  distortion layer's 1-4 kHz band filter, and applying that fixed filter before decoding brings clean bit error at
  native strength from 0.115 to 0.008 (message 0.97) and at PESQ 4.0 from 0.30 to 0.11 (message 0.31). The filter is
  now part of DeAR's decoder. DeAR's native strength is speech PESQ 2.3; reaching PESQ 4.0 takes -11.6 dB (ours:
  -2.1 dB). Re-evaluation, 3 seeds, message success at <= 1 % false alarm:

  | DeAR at | clean | reverb | ota | ota_mp3 |
  |---|---|---|---|---|
  | native (PESQ 2.3) | 0.830 +- 0.196 | 0.689 | 0.478 +- 0.094 | 0.432 |
  | PESQ 4.0 | 0.054 | 0.001 | 0.000 | 0.000 |
  | PESQ 4.3 | 0.000 | 0.000 | 0.000 | 0.000 |

  The reimplementation does carry its message over the simulated air at its own (clearly audible) strength, but at the
  audibility of the comparison (PESQ 4.0 / 4.3) it decodes nothing over the air (ours: 0.998 / 0.981). Caveats:
  reimplementation with guessed details (module docstring), no CRC / detection head (it has to rely on its score to
  hold false alarm). Results: `results/a1_ota_watermark/1295468`.
- **A1 new directions, part 2: what the room-calibration gain is, 64 s in the room, decoder and AudioSeal controls.**
  - Calibration curves in the simulator (2 seeds x 300, the external-speaker room's curves applied to ours' residual,
    PESQ re-matched), PESQ 4.3 / 4.5, simulated air | measured rooms: plain 0.982 / 0.758 | 0.983 / 0.820; water-filling
    `wf` 0.998 / 0.930 | 0.990 / 0.938; inverse `inv` 0.970 / 0.670 | 0.980 / 0.755; `wf` reversed (`neg`) 0.833 / 0.277 |
    0.898 / 0.363. The same curve helps in simulated and measured rooms the room was never measured in, and its reverse
    hurts badly: the gain is mostly a better spectral allocation of the mark under the PESQ constraint (more energy
    above 2 kHz, less below 1 kHz) that our training objective (an LSD bound) did not find, rather than adaptation to
    this particular room. Whether a room-specific curve adds beyond that needs the set-B run (this room's curve vs the
    other room's vs reversed), played on 2026-11-29 (below). Results:
    `results/a1_ota_watermark/1307346`, `1307349`.
  - Calibration set replayed in the room (same streams, laptop / phone): PESQ 4.5 plain 0.52 / 0.74, `wf` 0.84 / 0.90,
    `inv` 0.40 / 0.52; PESQ 4.3 plain 0.98 / 0.98, `wf` 0.98 / 1.00. Repeats the first play (0.46 / 0.72 -> 0.88 / 0.94).
    Results: `results/a1_ota_watermark/1308521` (laptop), `1308524` (phone).
  - Real room, 64 s window (30 per cell, laptop / phone mic): PESQ 4.5 1.00 [0.89, 1.00] / 1.00, PESQ 4.6 0.50 / 0.67, no
    false alarm. Results: `results/a1_ota_watermark/1308523` (laptop), `1308567` (phone).
  - Set B, played 2026-11-29 on the external speakers (50 per cell, 8 s window, laptop mic / a second phone, a
    different model from the one whose recordings made the curves), PESQ 4.5: plain 0.48 / 0.80; `wf` from this
    speaker setup 0.86 [0.74, 0.93] / 0.94; `wf2` from the other setup (built-in speakers) 0.88 [0.76, 0.94] / 0.90;
    reversed `neg` 0.06 / 0.12. Plain at PESQ 4.4 0.90 / 0.94, `wf` at PESQ 4.6 0.18 / 0.40. No false alarm on 50
    unmarked. The curve measured on other speakers gives the same gain as this setup's own, also on a microphone that
    was never measured: the gain is a general reallocation of the mark's spectrum, worth about 0.1 PESQ (`wf` at 4.5
    matches plain at 4.4), not a room-specific calibration. Results: `results/a1_ota_watermark/1310290` (laptop),
    `1310291` (phone).
  - Retrained decoders at batch 32 with a clean warm-up (20k steps): WavLM-base-plus decoder reached training bit error
    0.35 and decodes 0.10 clean / 0.03 over the air at PESQ 4.0; the control (our architecture, same recipe) stayed at
    0.50. A decoder trained from scratch on the frozen embedder does not reach the jointly trained one (0.004 on the same
    batches) in this budget; the foundation-model features learn faster than our trunk from scratch but the direction
    is not competitive yet. Results: `results/a1_ota_watermark/1307339`, `1307340`.
  - AudioSeal fine-tuned on our channel, fourth attempt (output high-passed and held at its native level): training bit
    error 0.03, evaluation still 0.49-0.50 (also clean and on the known grid). An unresolved train / evaluation mismatch
    in our wrapper; this control remains open. Results: `results/a1_ota_watermark/1307360`.
- **A1 new directions, part 1: full fair baseline table, stealth vs listening time, room calibration, attacks after
  the air, receiver adaptation, foundation-model decoder** (rule for ours `crc@1` throughout; Wilson 95 % intervals).
  - Fair baselines, 3 seeds x 300, message success at <= 1 % false alarm, PESQ 4.0 / 4.3, simulated air | measured rooms
    (MIT IR Survey, never seen in training): ours 1.000 / 0.981 | 0.998 / 0.982 (CRC false alarm 0.3-0.8 %); WavMark
    with soft combining 0.514 / 0.248 | 0.802 / 0.618; WavMark 0.368 / 0.137 | 0.724 / 0.492; AWARE (entry below)
    0.439 / 0.201 | 0.699 / 0.448; AudioSeal 0.044 / 0.053 | 0.080 / 0.101 (with the genie shift, an upper bound that
    ignores false alarms: 0.121 / 0.117 | 0.234 / 0.270; clean 0.90); DeAR-style 0.000 | 0.001. Measured rooms are
    easier than our simulated air for every method; the ranking does not change. Results:
    `results/a1_ota_watermark/1305484`.
  - Stealth vs listening time, fine sweep (seed 0, the same 150 streams of 32 s decoded with 8 / 16 / 32 s windows, PESQ
    4.3-4.6 in 0.05 steps): the watermark gain at which 90 % of messages decode is -8.9 / -10.7 / -12.3 dB over the
    simulated air and -8.8 / -10.7 / -12.5 dB over measured rooms, i.e. 1.7-1.8 dB per doubling of the window (ideal
    combining of repeats: 3 dB), PESQ about 4.45 / 4.51 / 4.55 at that point. Results: `results/a1_ota_watermark/1307155`.
  - Room calibration (transmit side): the channel response and noise of the current external-speaker room were
    estimated from two earlier playlists' recordings (`room_channel.py`, both mics); a water-filling equaliser (`wf`,
    +-6 dB: about +5-6 dB above 2 kHz, -2 dB below 1 kHz, where the room noise is highest) and an inverse-channel one
    (`inv`) were applied to ours' residual, audibility re-matched by PESQ. New streams, 50 per cell, laptop / phone mic:
    PESQ 4.5 plain 0.46 / 0.72, `wf` 0.88 / 0.94, `inv` 0.38 / 0.64; PESQ 4.3 plain 0.96 / 1.00, `wf` 0.98 / 1.00, `inv`
    0.92 / 1.00. Measured information rate at PESQ 4.5: plain 4.3 / 5.4, `wf` 6.6 / 8.1 bit/s. A single run; a repeat with
    controls (the other room's curve, the curve reversed, and the same curves in the simulator) is under way.
    Results: `results/a1_ota_watermark/1307333` (laptop), `1307334` (phone).
  - Removal by re-synthesis after the room (150-stream set, both mics): EnCodec at 6 and 3 kbps takes ours to 0.00
    at PESQ 4.0 and 4.3; Opus 12k after the room 0.09-0.12 at 4.0, about 0 at 4.3 (plain 0.87-0.89 / 0.63-0.64). A
    neural codec after the air removes the mark. Results: `results/a1_ota_watermark/1307057`, `1307129`.
  - Receiver-side adaptation (LLR recalibration or decoder-head fine-tuning on another playlist recorded in the same
    room with the same mic; the target playlist unused): recalibration +0.00 at PESQ 4.0 and +0.02 to +0.10 at 4.3 over
    4 cases; head fine-tuning -0.10 to +0.10 (overfits). Small effect. Results: `results/a1_ota_watermark/1307083`,
    `1307096`, `1307118`, `1307124`, `1307136`, `1307142`, `1307146`, `1307149`.
  - Room seeds, replays: seed 1 0.93 / 0.92 at PESQ 4.0 (first play 0.72 / 0.72), 0.57 / 0.57 at 4.3 (0.62 / 0.57); seed 2
    1.00 everywhere (first play 1.00 / 1.00, 0.88 / 0.98). Session-to-session variation is up to 0.2 at 4.0; seed 1 is
    weaker at 4.3. Results: `results/a1_ota_watermark/1306292`, `1306293`, `1307285`, `1307286`.
  - Foundation-model decoder (frozen WavLM-base-plus + head on the frozen embedder) and its control (our decoder
    architecture retrained by the same recipe): neither learned at batch 8 (training bit error 0.50 after 10k steps,
    and in a 600-step fp32 check), although the original decoder reads the same training batches at bit error 0.004;
    the recipe, not the backbone, failed. Retrying both at batch 32 with a clean-channel warm-up. Results:
    `results/a1_ota_watermark/1307061`, `1307024`.
  - AudioSeal fine-tuned on our channel, third attempt (grid-aligned crops): learned in training (bit error 0.01) but
    decodes nothing at evaluation (bit error 0.49, even clean); a train / evaluation mismatch in our wrapper, still to
    find. Not yet a valid control. Results: `results/a1_ota_watermark/1306105`.
- **A1 review fixes, part 2: AWARE baseline, room false alarms, room seeds, decision rule.**
  - AWARE (arXiv 2510.17512, code pinned at commit 402041a, imported from its source; 16 info + 4 zero bits of its
    20), 3 seeds x 300, message success at <= 1 % false alarm with Wilson 95 % intervals, PESQ 4.0 / 4.3: clean 0.973
    [0.96, 0.98] / 0.836; simulated air 0.439 [0.41, 0.47] / 0.201; measured rooms 0.699 [0.67, 0.73] / 0.448; measured
    rooms + MP3 0.662 / 0.404. The strongest baseline so far (AudioSeal and WavMark are near 0 over the simulated air),
    but well below ours at equal PESQ. Results: `results/a1_ota_watermark/1305700`, `1305701`, `1305702`.
  - Room false alarms (external speakers at the 6 dB lower level, 150 unmarked clips and 150 per marked cell, both
    mics): with the list of 4 (`crc@4`) the CRC passed on 4/150 (laptop) and 5/150 (phone) unmarked clips, about 3 %,
    above the 1 % claimed; with the CRC on the best candidate only (`crc@1`) 1/150 and 0/150 (1 in 300, 95 % upper bound
    1.9 %), at almost the same success: PESQ 4.0 0.89 [0.83, 0.93] / 0.87 [0.81, 0.92], PESQ 4.3 0.64 / 0.63 (laptop /
    phone, at <= 1 % false alarm). The pre-registered rule for ours is now `crc@1` everywhere (code, tables, figures);
    the earlier room tables above used `crc@4` and their false-alarm claim is withdrawn. This set (new streams, quieter
    playback, phone moved) reads lower than the earlier ones at PESQ 4.3. Results: `results/a1_ota_watermark/1306098`
    (laptop), `1306103` (phone).
  - Room, model seeds 1 and 2 (same setup, 60 per cell, `crc@1`, laptop / phone): seed 1 PESQ 4.0 0.72 / 0.72, 4.3
    0.62 / 0.57; seed 2 1.00 / 1.00, 0.88 / 0.98; no false alarm (0/60). Seed 0 in comparable sets: 0.87-0.98 at 4.0.
    The spread across model seeds in the room is larger than in the simulator (3 seeds within 0.01 there), so real-room
    numbers need several seeds. Results: `results/a1_ota_watermark/1306102`, `1306104` (seed 1), `1306094`, `1306099`
    (seed 2).
  - AWARE in the real room (external speakers, both mics, 40 per cell, new streams): 0.025 at PESQ 4.0 and 0.00 at 4.3
    on both mics; ours in the same playlist 0.88 / 0.90 at 4.0 and 0.55 / 0.80 at 4.3 (laptop / phone, `crc@1`, no
    false alarm). Its simulated-room advantage over AudioSeal and WavMark does not carry over to the real room.
    Results: `results/a1_ota_watermark/1306214` (laptop), `1306216` (phone).
  - AudioSeal fine-tuned on our channel, second attempt (lr 1e-4, 20k steps): again no learning (training bit error
    0.39) and 0 decoding after fine-tuning. Cause found: our channel shifts the audio by up to 1600 samples and the
    public 16-bit decoder only reads its message on a 320-sample grid, so the message loss saw unaligned audio from
    the first step. Third attempt decodes a grid-aligned crop. Results: `results/a1_ota_watermark/1305598`.
- **A1 review fixes, part 1** (code: one pre-registered decision rule per method, `crc@4` for ours and its payload
  variants, `top` for baselines, used by `summary()`, `make_figures.py` and the new `tables.py`, which adds Wilson 95 %
  intervals; AudioSeal oracle-grid and genie-shift upper bounds; WavMark soft combining; a held-out channel `ota_mit` /
  `ota_mit_mp3` with 270 measured rooms from the MIT IR Survey instead of simulated ones; PESQ always the mean over 8 s
  sub-windows; paired decoding windows on the same streams; `audibility.py`; AudioSeal fine-tuned on our channel).
  - Paired listening windows (seed 0, 150 streams of 32 s, the first 8 / 16 / 32 s decoded; PESQ over 8 s sub-windows),
    ours, message success at <= 1 % false alarm, PESQ 4.3 / 4.5 / 4.6: simulated air 8 s 0.993 / 0.780 / 0.120, 16 s
    1.000 / 0.933 / 0.293, 32 s 1.000 / 0.973 / 0.520; measured rooms (`ota_mit`) 8 s 0.987 / 0.860 / 0.187, 16 s
    0.993 / 0.920 / 0.320, 32 s 1.000 / 0.973 / 0.540. The long-window gain holds on identical streams and on measured
    rooms. Results: `results/a1_ota_watermark/1305476`.
  - Audibility beyond PESQ (seed 0, 40 fresh streams, at the PESQ-matched gains; PEAQ-style noise-to-mask ratio without
    an absolute hearing threshold, share of Bark band-frames where the mark exceeds the host's masking threshold),
    speech / music, at PESQ 4.0 / 4.3 / 4.5: ours 4.7 / 4.7 %, 2.9 / 3.0 %, 1.5 / 1.5 %; AudioSeal 14.2 / 11.1 %,
    11.5 / 9.0 %, 7.4 / 5.4 %; WavMark 31.2 / 18.7 %, 24.1 / 12.8 %, 15.7 / 7.3 %; DeAR 23.0 / 15.6 %, 15.3 / 9.5 %,
    8.7 / 4.8 %. Ours' mark follows the host (it is zero where the host is silent), the others add energy in quiet
    passages, where the masking threshold is low; without an absolute threshold this measure may overstate how audible
    very quiet additions are. The SQUIM predicted MOS does not separate the methods (4.52-4.55 for speech, host 4.55),
    so it is not informative here. STOI >= 0.99 for all. A listening-test kit (hosts and marked versions at every
    target for 3 speech and 3 music hosts, with an ABX page) is in the results folder; no listening test has been run.
    Results: `results/a1_ota_watermark/1305485`.
  - AudioSeal fine-tuned on our training channel, first attempt (8k steps, lr 1e-5): did not learn (training bit error
    0.42 -> 0.36) and lost its clean decoding (0.00 after fine-tuning); not a valid control. Retrying at lr 1e-4, 20k
    steps. Results: `results/a1_ota_watermark/1305475`.
  - Smoke test (16 recordings, PESQ 4.0, measured rooms): AudioSeal with the genie shift (best of 80 grid shifts by the
    true message) 0.13 over the air (clean 0.94), so its failure is not a synchronisation artefact; WavMark with soft
    combining 0.75 against 0.63 with its own decoder; ours 0.88. The full 3-seed run is going.
- **A1, playback level test, real room.** Set B replayed on the external speakers 6 dB quieter than its first two
  plays (same laptop mic position; the phone had been moved closer when re-attached), 40 per cell, laptop / phone mic,
  PESQ 4.0 / 4.3 / 4.4 / 4.5: ours 0.98 / 0.90 / 0.73 / 0.40 and 0.98 / 0.98 / 0.95 / 0.68 (first plays at the original
  level, laptop mic: 0.93 / 0.80 / 0.63-0.65 / 0.18-0.28); 4 bit/s at 4.0 0.93 / 0.95, 6 bit/s at 4.0 0.90 / 0.98; DeAR
  native 0.10 / 0.25, 0 at PESQ 4.0 and 4.3. The quieter level did not hurt on the unmoved laptop mic (if anything
  slightly better, possibly less loudspeaker distortion), so the lower 32 s scores of the previous entry are not
  explained by the playback level alone. Results: `results/a1_ota_watermark/1305315` (laptop), `1305316` (phone).
- **A1 review (fairness audit and prior-art check, before any paper).** Fair: same PESQ calibration for all methods on
  separate streams, blind timing for every method, leakage-free two-fold thresholds, one shuffled playlist and global
  gain in the room, disjoint host audio. To fix: (1) the simulated `ota` / `reverb` conditions are drawn from the same
  channel generator and parameter ranges as training (only the rooms are new), so they are in-distribution for ours;
  claims of unseen-channel robustness rest on the stress set and the real rooms; (2) AudioSeal reads 0.69 even clean,
  so an oracle-aligned AudioSeal decode is needed as an upper bound; WavMark should get soft combining across the
  window; (3) the DeAR reimplementation is far weaker than the paper (bit error 0.12 clean at native strength against
  ~1 %), so it is "DeAR-style" until it reproduces a paper number; (4) decision rules differ between tables (`crc@1` in
  the simulated summary, `crc@4` in the room tables) and `summary()` scores `ours_k*` with `top`; (5) audibility rests
  on speech PESQ only; (6) "<= 1 % false alarm" in the room rests on ~20 unmarked items per fold; (7) the capacity
  figure is a genie-timed, condition-calibrated soft-slot information rate, not an achievable blind rate; (8) PESQ over
  32 s windows is not comparable to PESQ over 8 s; (9) no confidence intervals. Closest prior work: DeAR (AAAI 2023,
  real speaker/mic, bit accuracy only), AWARE (arXiv 2510.17512, simulated replay, AudioSeal / WavMark fail), the SoK
  2503.19176 (small real re-recording test), Tai & Mansour (ICASSP 2019, classical over-the-air with sync), DRAW (TIFS
  2024, not read in full). SilentCipher makes no over-the-air claim. Plausibly new: message-level comparison at matched
  audibility on real hardware against several learned methods; learned embedding with blind sync, CRC and list decoding
  end to end over the air; stealth as a function of listening time; measured information rate against delivered rate.
- **A1, is the long-window gain fair to the baselines? Rate at equal bit rate; punctured code on 3 seeds.**
  - Baselines with a 32 s window, simulated (seed 0, 60 recordings, PESQ 4.0, message success at <= 1 % false alarm):
    WavMark clean 1.000, over the air 0.650 (8 s window: 0.31); AudioSeal 0.567 / 0.000; DeAR 0.067 / 0.000. So
    WavMark also gains from listening longer; ours at 32 s holds 0.991 over the air at PESQ 4.5, a stricter
    audibility than the baselines' 4.0. Real room, 32 s window, external speakers (now 6 dB quieter than in the
    earlier sets), phone / laptop mic, 40 per cell: AudioSeal, WavMark and DeAR at PESQ 4.0 all 0.00 (bit error
    0.40-0.51); ours 0.5 bit/s at PESQ 4.5 0.78 / 0.55, 1 bit/s (32-bit message over 32 s) at 4.5 0.63 / 0.35. Ours is
    lower than in the earlier 32 s plays (0.95-1.00 / 0.63-1.00) at the quieter playback level. Results:
    `results/a1_ota_watermark/1304722` (simulated), `1304945` (phone), `1304944` (laptop).
  - Equal bit rate, longer codeword: a 32-bit message over 16 s (2 bit/s) reads 0.977 over the air at PESQ 4.3 and
    0.703 at 4.5, against 0.983 / 0.783 for the 16-bit message over 8 s; a 64-bit message over 16 s (4 bit/s) 0.887 at
    4.3, against 0.923 for 32 bits over 8 s (seed 0). With this code a longer listening window helps only as
    repetition of a short message, not through longer codewords. Results: `results/a1_ota_watermark/1304437`.
  - Punctured code, 3 seeds, over the air, PESQ 4.0 / 4.3 / 4.4: 8 bit/s 0.947 / 0.620 / 0.337, 10 bit/s 0.854 /
    0.433 / 0.179. Results: `results/a1_ota_watermark/1301069`, `1301070`, `1304436`.
- **A1, overnight: longer windows on 3 seeds; a third real setup (the laptop's built-in speakers) with both mics.**
  - Listening window, simulated, 3 seeds (300 recordings for 8 s / 16 s, 150 for 32 s), message success at <= 1 %
    false alarm, PESQ 4.3 / 4.5 / 4.6:

    | window (rate) | over the air | over the air + MP3 | clean |
    |---|---|---|---|
    | 8 s (2 bit/s) | 0.987 / 0.840 / 0.222 | 0.980 / 0.760 / 0.148 | 1.000 / 0.987 / 0.462 |
    | 16 s (1 bit/s) | 0.998 / 0.939 / 0.424 | 0.996 / 0.896 / 0.291 | 1.000 / 0.996 / 0.806 |
    | 32 s (0.5 bit/s) | 1.000 / 0.991 / 0.673 | 1.000 / 0.969 / 0.480 | 1.000 / 1.000 / 0.951 |

    Results: `results/a1_ota_watermark/1301155`, `1303628`, `1303629` (16 s), `1301156`, `1301454`, `1303627` (32 s).
  - Real room, external speakers, played 6 dB quieter than before from minute 69 of the 32 s replay on (owner's
    request), 40 per cell, phone / laptop mic: 32 s window, PESQ 4.5 1.00 / 1.00, PESQ 4.6 0.50 / 0.28 (first play:
    0.95 / 0.63 and 0.28 / 0.00); 16 s window, PESQ 4.4 0.97 / 0.95, 4.5 0.82 / 0.70, 4.6 0.15 / 0.00, and 2 bit/s
    over 16 s at PESQ 4.3 0.95 / 0.93 (first play: 0.93 / 0.78, 0.78 / 0.40, 0.13 / 0.00, 0.90 / 0.58). The phone was
    re-attached before this replay and recorded 10-12 dB louder than before (closer to the speakers). Results:
    `results/a1_ota_watermark/1304452`, `1304459` (32 s), `1304479`, `1304496` (16 s).
  - Real room, the laptop's built-in speakers at 6 dB below their earlier level, same phone and laptop mic, the same
    playlists as before (phone / laptop mic, 40 per cell):
    - set A: ours 0.97 / 0.97 at PESQ 4.0, 0.93 / 0.65 at 4.3; AudioSeal and WavMark 0.00-0.03.
    - set B: ours 1.00 / 0.95, 0.93 / 0.78, 0.85 / 0.48, 0.45 / 0.15 at PESQ 4.0 / 4.3 / 4.4 / 4.5; 4 bit/s 0.95 / 0.80 at
      4.0; 6 bit/s 0.93 / 0.65 at 4.0; DeAR 0.08 / 0.00 at native, 0 at 4.0 and 4.3.
    - set C: 8 bit/s at 4.0 0.62 / 0.20, 10 bit/s at 4.0 0.45 / 0.03, 2 bit/s at 4.4 0.60 / 0.25 (this playlist was also
      the weakest on the external speakers).
    - 32 s window: PESQ 4.5 0.97 / 0.77, PESQ 4.6 0.28 / 0.07.
    Results: `results/a1_ota_watermark/1304450`, `1304495` (set A), `1304478`, `1304487` (set B), `1304460`, `1304486`
    (set C), `1304451`, `1304505` (32 s).
  - Summary of the real room over three speaker setups and two microphones: at PESQ 4.0 ours carries 2 bit/s at
    0.93-1.00 and 6 bit/s at 0.65-0.93; with a 32 s window it carries 0.5 bit/s at PESQ 4.5 at 0.77-1.00. AudioSeal,
    WavMark and DeAR read nothing at PESQ >= 4.0 in any setup.
- **A1, listening longer for more stealth** (`A1_REC_S`: the receiver window is 16 s or 32 s instead of 8 s, so the
  same 16-bit message, repeated every 8 s, is combined over 2 or 4 cycles: 1 or 0.5 bit/s instead of 2; same model, PESQ
  measured over the whole window). Simulated, seed 0, message success at <= 1 % false alarm, over the air:

  | window | PESQ 4.3 | 4.5 | 4.6 |
  |---|---|---|---|
  | 8 s (2 bit/s) | 0.983 | 0.783 | 0.170 |
  | 16 s (1 bit/s) | 0.997 | 0.913 | 0.293 |
  | 32 s (0.5 bit/s, 150 recordings) | 1.000 | 0.973 | 0.520 |

  Over the air + MP3, 32 s: 1.000 / 0.987 / 0.533; clean, 32 s: 1.000 / 1.000 / 0.907. The 32 s job ran out of GPU
  memory in its 4 bit/s part, after the rows above. Real room, 16 s window (jack speakers, 40 per cell, phone / laptop
  mic): PESQ 4.4 0.93 / 0.78 (8 s window, sets B and C: 0.80-0.88 / 0.33-0.65), PESQ 4.5 0.78 / 0.40 (8 s:
  0.70-0.73 / 0.18-0.28), PESQ 4.6 0.13 / 0.00; 2 bit/s over 16 s (32-bit message) at PESQ 4.3 0.90 / 0.58. So the
  stealth limit moves with listening time, about +0.1 PESQ per doubling of the window in the simulator. Results:
  `results/a1_ota_watermark/1301155` (16 s), `1301156` (32 s), `1301382`, `1301383` (room, 16 s).
  Real room, 32 s window (same setup, 40 per cell, phone / laptop mic): PESQ 4.5 0.95 / 0.63, PESQ 4.6 0.28 / 0.00.
  A loud event near the phone around minute 65 of 77 (one minute 35 dB above the rest) is inside this recording.
  Results: `results/a1_ota_watermark/1301452`, `1301453`.
- **A1, more payload with a punctured code; retraining for stealth; room set C.**
  - Punctured convolutional code (`make_layout`): the same model and 128 slots per 8 s, the rate-1/2 code punctured to
    rate 2/3 for 64 info bits (8 bit/s, `ours_k64`) and to 3/4 for 80 bits (10 bit/s, `ours_k80`); CRC-8, list of 4.
    Simulated, 2 seeds x 300, message success at <= 1 % false alarm, PESQ 4.0 / 4.3 / 4.4: over the air 8 bit/s
    0.955 / 0.633 / 0.347, 10 bit/s 0.858 / 0.428 / 0.177; clean 8 bit/s 1.000 / 0.977 / 0.868. With the 2-6 bit/s
    rows above: at PESQ 4.0 the simulated air carries 8 bit/s at 0.95 (measured information rate there 13.6 bit/s).
    Results: `results/a1_ota_watermark/1301069`, `1301070`.
  - Retraining for stealth (seed 0, sweep as above, compared with the original seed 0): (a) trained from scratch at a
    6 dB lower watermark level: did not learn (bit error 0.50 after 20k steps), discarded; (b) the original model
    fine-tuned 8k steps at that level: same success at equal PESQ (over the air 0.977 vs 0.983 at 4.3, 0.787 vs 0.783
    at 4.5), with 5 dB less watermark energy at equal PESQ (SI-SNR 31.1 vs 25.8 dB at 4.3); (c) trained with a 3x
    weight and half the target on the log-spectral-distance loss: LSD 0.37 vs 0.58 dB at PESQ 4.3, success slightly
    lower (over the air 0.957 vs 0.983 at 4.3). So retraining moves the mark to less energy or a flatter spectral
    footprint at the same PESQ, but does not buy robustness at a given PESQ; the scaled-down original model stays the
    best trade-off. Results: `results/a1_ota_watermark/1300907` (b), `1300294` (c).
  - Room set B replayed (same playlist, same placement): phone mic 0.98 / 0.90 / 0.88 / 0.70 at PESQ 4.0 / 4.3 / 4.4 /
    4.5 (first play 0.98 / 0.90 / 0.88 / 0.73), laptop mic 0.93 / 0.80 / 0.63 / 0.18 (0.93 / 0.80 / 0.65 / 0.28); 4 bit/s
    at 4.0 0.95 / 0.85 (phone / laptop), 6 bit/s at 4.0 0.93 / 0.80; DeAR 0.15 / 0.08 at native, 0 at PESQ 4.0 and 4.3.
    Results: `results/a1_ota_watermark/1301067`, `1301068`.
  - Room set C (same setup, new streams, 40 per cell; phone / laptop mic): 8 bit/s at PESQ 4.0 0.83 / 0.23, at 4.3
    0.20 / 0.00; 10 bit/s at 4.0 0.48 / 0.08; 2 bit/s at 4.4 0.80 / 0.33; 4 bit/s at 4.4 0.33 / 0.03; 6 bit/s at 4.3
    0.58 / 0.08. The recording level on the phone was 4 dB lower than in set B (-56 vs -52 dB RMS) and the 2 bit/s PESQ
    4.4 cell, also in set B, fell from 0.88 to 0.80, so this run's channel was somewhat worse. Measured information rate
    on the phone mic at PESQ 4.0: 10.5 bit/s. Best real-room operating points so far on the phone mic: 2 bit/s at
    PESQ 4.4 (0.80-0.88), 6 bit/s at PESQ 4.0 (0.93), 8 bit/s at PESQ 4.0 (0.83). Results:
    `results/a1_ota_watermark/1301117` (phone), `1301118` (laptop).
- **A1 stress set, 5 seeds** (channels never used in training; message success at <= 1 % false alarm, ours / best
  baseline, PESQ 4.0 | 4.3): AAC 32k 1.00 / 0.99 (WavMark) | 1.00 / 0.92; Opus 12k 0.98 / 0.61 (AudioSeal) | 0.68 / 0.56;
  telephone band 1.00 / 0.64 | 0.96 / 0.59; noisy room 0.94 / 0.21 | 0.83 / 0.07; 1 % speed change 1.00 / 0.00 |
  1.00 / 0.00. Results: `results/a1_ota_watermark/1293870`.
- **A1 stealth x payload sweep, simulated** (3 seeds x 300 recordings; same trained models, the mark only scaled down;
  `ours_k32` / `ours_k48` carry 32 / 48 info bits instead of 16 in the same 8 s cycle and 128 slots, i.e. 4 / 6
  instead of 2 bit/s, CRC-8, list of 4). Message success at <= 1 % false alarm, over the air (`ota`):

  | | PESQ 4.0 | 4.3 | 4.4 | 4.5 | 4.6 |
  |---|---|---|---|---|---|
  | ours, 2 bit/s | 1.000 | 0.987 | 0.967 | 0.840 | 0.222 |
  | ours, 4 bit/s | 0.998 | 0.936 | 0.807 | 0.439 | 0.028 |
  | ours, 6 bit/s | 0.992 | 0.866 | 0.672 | 0.286 | 0.006 |
  | DeAR | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
  | SI-SNR of the mark (ours) | 22.5 dB | 26.1 | 27.8 | 30.2 | 35.1 |

  Clean, 2 bit/s: 1.000 up to PESQ 4.4, 0.987 at 4.5, 0.46 at 4.6. Over the air + MP3, 2 bit/s: 0.999 / 0.980 /
  0.946 / 0.760 / 0.148. DeAR needs -10.8 dB (PESQ 4.0) to -25.9 dB (4.6) of gain, ours -2.3 to -15.0 dB.
  Physical-layer information rate (soft-decision rate of the 16 slots/s at the true timing, LLRs refit per condition,
  two folds), over the air: 13.7 bit/s at PESQ 4.0, 10.6 at 4.3, 8.5 at 4.4, 5.7 at 4.5, 1.9 at 4.6 (slot bit error
  0.04 / 0.10 / 0.14 / 0.21 / 0.33). The rate-1/2 convolutional code with CRC uses 2-6 bit/s of that, so the
  remaining limit on payload is the code, not the channel: at PESQ 4.0 a stronger code could carry several times more.
  Results: `results/a1_ota_watermark/1300133`, `1300134`, `1300181`.
- **A1 real room, second setup: external speakers on the audio jack**, same laptop and room, two microphones (the
  laptop's own array, and a phone's microphone captured over USB, placed elsewhere in the room). 40 host streams per
  cell; message success at <= 1 % false alarm (two-fold thresholds), ours with CRC and a list of 4:

  | playlist / mic | ours 2 bit/s, PESQ 4.0 | 4.3 | 4.4 | 4.5 | 4 bit/s, 4.0 | 4.3 | 6 bit/s, 4.0 | DeAR native / 4.0 / 4.3 | AudioSeal / WavMark |
  |---|---|---|---|---|---|---|---|---|---|
  | set A, laptop mic, run 1 | 0.78 | 0.43 | - | - | - | - | - | - | 0.00 / 0.00 |
  | set A, laptop mic, run 2 | 0.95 | 0.60 | - | - | - | - | - | - | 0.00 / 0.00 |
  | set A, phone mic, run 2 | 0.98 | 0.93 | - | - | - | - | - | - | 0.00 / 0.00 |
  | set B, laptop mic | 0.93 | 0.80 | 0.65 | 0.28 | 0.83 | 0.48 | 0.73 | 0.10 / 0.00 / 0.00 | - |
  | set B, phone mic | 0.98 | 0.90 | 0.88 | 0.73 | 0.95 | 0.85 | 0.93 | 0.18 / 0.00 / 0.00 | - |

  The external speakers through the laptop mic are the hardest real channel so far (alignment correlation 0.20-0.29
  against 0.37-0.41 with the built-in speakers); the repeat of set A on the same mic moved 0.78 -> 0.95 at PESQ 4.0, so
  that mic position is also sensitive to room noise (a loud event was logged during run 1). On the phone mic ours
  carries 2 bit/s at PESQ 4.4 (0.88) and 6 bit/s at PESQ 4.0 (0.93); measured information rate on that mic 11.0 bit/s
  at PESQ 4.0 and 6.6 at 4.4. DeAR reads 10-18 % of messages at its own audible strength (PESQ 2.3) and nothing at
  PESQ 4.0 or 4.3. AudioSeal and WavMark read nothing (bit error 0.39-0.51). Caveat: the CRC-only false alarm on the
  phone mic was 2-5 % (1-2 of 40 unmarked); the reported numbers hold false alarm at 1 % with a score threshold.
  Results: `results/a1_ota_watermark/1299968`, `1300639`, `1300644` (set A), `1300891`, `1300892` (set B).
- **A1 real loudspeaker / microphone, set 3: DeAR in the room** (same laptop and room, 100 host streams per arm,
  2.8 h, 700 items, new host streams; alignment correlation median 0.37). DeAR decoded with the fixed band-filtered
  decoder (seed 0); ours seed 0 for a repeat. Message success at <= 1 % false alarm, n = 100 per cell:

  | method | PESQ 4.0 | PESQ 4.3 | SNR 22 dB | SNR 26 dB |
  |---|---|---|---|---|
  | ours (CRC, list of 4) | 0.98 | 0.81 | - | - |
  | DeAR | 0.00 (bit error 0.43) | 0.00 (0.46) | 0.00 (0.30) | 0.00 (0.38) |

  Ours repeats the full-set result on new host streams (1.00 / 0.94 there; PESQ 4.3 is the weaker point, bit error
  0.09-0.12, CRC false alarm 0-1 % on 100 unmarked twins). DeAR reads nothing in the real room even when given the same
  residual energy as ours (SNR 22 / 26 dB), consistent with the simulated table above. Results:
  `results/a1_ota_watermark/1296502/real_set3.json`.
- **A1 simulated channels at matched energy** (seeds 0-2, 300 recordings each; every method scaled to the same
  host-to-watermark SNR; message success at <= 1 % false alarm, mean of 3 seeds):

  | SNR | method | clean | ota | ota_mp3 | ota_noisy |
  |---|---|---|---|---|---|
  | 22 dB | ours | 1.000 | 1.000 | 0.999 | 0.961 |
  | 22 dB | AudioSeal | 0.640 | 0.053 | 0.042 | 0.027 |
  | 22 dB | WavMark | 0.810 | 0.309 | 0.221 | 0.189 |
  | 26 dB | ours | 1.000 | 0.986 | 0.978 | 0.859 |
  | 26 dB | AudioSeal | 0.600 | 0.018 | 0.021 | 0.009 |
  | 26 dB | WavMark | 0.991 | 0.458 | 0.336 | 0.288 |

  At equal watermark energy the gap stays large. WavMark is *worse* at the louder 22 dB than at 26 dB (even on
  clean audio), so pushing it beyond its native strength does not help it; its best over-the-air number anywhere is
  0.46.
- **A1 Opus in the training channel: mixed, not adopted.** Ours retrained (3 seeds, 20k steps, same settings) with a
  straight-through Opus 8-24 kbit/s stage on half the batches, against the main-run models (seeds 0-2), simulated
  test channels, PESQ 4.0:

  | model | ota | ota_mp3 | ota_opus12 |
  |---|---|---|---|
  | main run | 0.998 | 0.993 | 0.778 +- 0.022 |
  | with Opus stage | 0.933 +- 0.059 | 0.920 | 0.603 +- 0.249 |

  Seed-dependent: seed 1 with the Opus stage reaches 1.000 on `ota` and 0.933 on `ota_opus12`, seeds 0 and 2 are
  worse than the main run on both. Training ends at bit error 0.08 against 0.03, so the harder channel probably
  needs more steps. AudioSeal and WavMark on `ota_opus12`: 0.019 / 0.003. Results: `results/a1_ota_watermark/1294596`.
- **A1 real full set, 6 dB quieter playback** (same 1000 items, laptop and room as the full set, playlist scaled by
  -6 dB; alignment correlation median 0.37). Message success at <= 1 % false alarm, n = 100:

  | method | PESQ 4.0 | PESQ 4.3 |
  |---|---|---|
  | ours (CRC, list of 4) | 0.94 (full level: 1.00) | 0.76 (0.94) |
  | AudioSeal | 0.02 | 0.00 |
  | WavMark | 0.00 | 0.00 |

  No CRC false alarm on the unmarked twins. Ours degrades gracefully with less acoustic level; the baselines were
  already at chance. Results: `results/a1_ota_watermark/1294730/real_full_m6.json`.
- **A1 training-channel ablation** (ours trained on the original simple channel only, 3 seeds, simulated test
  channels, message success at <= 1 % false alarm): `ota` 0.982 +- 0.010 / 0.853 +- 0.067 at PESQ 4.0 / 4.3 (full
  channel: 0.998 / 0.981), `ota_mp3` 0.970 / 0.817 (full: 0.993 / 0.976), held-out reverb 0.996 / 0.943. The
  realistic loudspeaker / room / microphone training channel matters mostly at the quieter strength.
- **A1 real set 2: baselines at matched energy** (same laptop and room, 2.8 h, 100 streams per arm; ours seed 1 at
  PESQ 4.0 / 4.3; AudioSeal and WavMark scaled to host-to-watermark SNR 22 and 26 dB, i.e. the energy ours carries at
  PESQ 4.0 / about 4.3; WavMark is +12.7 dB louder than at matched PESQ). Message success at <= 1 % false alarm:

  | method | PESQ 4.0 / SNR 22 | PESQ 4.3 / SNR 26 |
  |---|---|---|
  | ours, seed 1 (CRC, list of 4) | 1.00 | 0.85 |
  | AudioSeal | 0.00 (bit error 0.32) | 0.00 (0.40) |
  | WavMark | 0.00 (0.48) | 0.00 (0.49) |

  Giving the baselines our energy does not help them in the room, so the gap is not just a loudness difference.
  Ours seed 1 shows a raw CRC false alarm of 5 % on the unmarked twins (seed 0: 0 %); the table uses the thresholded
  score, which holds false alarm at <= 1 %. Results: `results/a1_ota_watermark/1294317/real_set2.json`.
- **A1 real recording, then a codec** (the same 2.8 h full-set recording, re-encoded after the room; CRC, list of 4,
  message success at <= 1 % false alarm, n = 100 per cell):

  | after the room | ours, PESQ 4.0 | ours, PESQ 4.3 | AudioSeal 4.0 / 4.3 | WavMark 4.0 / 4.3 |
  |---|---|---|---|---|
  | none | 1.00 | 0.94 | 0.00 / 0.02 | 0 / 0 |
  | MP3 64k | 0.98 | 0.82 | 0.00 / 0.00 | 0 / 0 |
  | AAC 32k | 0.99 | 0.82 | 0.01 / 0.02 | 0 / 0 |
  | telephone band (300-3400 Hz + mu-law) | 0.97 | 0.47 | 0.03 / 0.01 | 0 / 0 |
  | Opus 12k | 0.40 | 0.04 | 0.00 / 0.00 | 0 / 0 |

  Ours keeps working through MP3 / AAC after a real room and mostly through a phone band at PESQ 4.0; low-rate Opus
  (12 kbit/s, never seen in training) breaks it. CRC false alarm stays at 0-2 % on the unmarked twins. The baselines
  were already at chance before the codec. Results: `results/a1_ota_watermark/1293888/real_full_post.json`.
- **A1 audibility caveat and a first blind listening check.** Matching is on speech PESQ only, and at PESQ 4.0 ours
  carries about 11 dB more residual energy than WavMark (SI-SNR 22 vs 33.5 dB; AudioSeal 18 dB), so a PESQ blind spot
  is possible (the mask is host-shaped, i.e. EQ-like, which PESQ partly compensates). One listener, headphones not
  controlled, 10 blind sets (5 speech, 5 music), each the same clip with the three marks at PESQ 4.0 in shuffled
  order, "which sounds best": WavMark 4, ours 2, AudioSeal 1, no difference 3. No method stands out as clearly
  worse; far too small to separate them. Still needed: ABX against the unmarked original, a second metric (ViSQOL
  audio mode), and the baselines at matched energy.
- **A1 prior art (literature check).** Learned over-the-air watermarking is not new: DeAR (AAAI 2023, arXiv
  2212.02339) trains an encoder/decoder through a re-recording distortion layer and reports about 98.5 % bit accuracy
  at 20 cm on real re-recordings (SNR 25.9 dB). The SoK of arXiv 2503.19176 already reports that current watermarks,
  AudioSeal included, fail physical-level distortion, so "AudioSeal/WavMark break over the air" is not new either. What
  A1 adds: blind decoding (unknown timing and phase) with message-level success at a fixed false-alarm rate, a
  matched-audibility comparison with the modern baselines, and a real-room test. For a paper it needs DeAR as a
  baseline, energy-matched baselines, several rooms / distances / devices, and a formal listening test.

### Handoff for the next session
- **Running / queued:**
  - A1 main run: seeds 0-2 (training + evaluation, about 3.5 h per seed), then seeds 3-4 in a chained job, then the
    training-channel ablation (3 seeds, ours only), all on one 80 GB GPU in sequence.
  - A1 corrected re-evaluation of seed 0: done. The stress-set evaluation of all 5 seeds is queued (all seeds trained;
    the seed 0-2 and 3-4 jobs show as failed only because run.sh was updated under them after their last step).
  - B4 follow-up: seeds 10-29 of constant 2, constant 5, 2 -> 8 and the ramp end-points 2 -> 12, 1 -> 8 (two jobs,
    finished; results not merged yet).
  - A1 real loudspeaker / microphone check (`real_ota.py`, `real_play.py`): playlists built for a 10 min pilot
    (6 streams per arm) and a 2.8 h full set (100 streams per arm; ours seed 0, AudioSeal, WavMark at PESQ 4.0 and 4.3,
    plus unmarked twins, shuffled). Playback on a laptop's built-in speakers and microphone array:
    pilot and full set done (results above).
  - A1 DeAR baseline (`dear.py`, reimplemented from the paper; no public code): 3 seeds x 250k steps training on
    one 80 GB GPU, then the standard evaluation with `--tag _dear` in the same job. Deviations from the paper are in
    the module docstring. Training stalled at chance with the paper's loss weights from step 0, so the fidelity terms
    are warm-started (after that the objective is the paper's); body convolutions are dilated. The blind segment sync
    has not yet been checked against the true offsets. 4000-step tiny test: training bit error 0.20 and still falling
    (not a result).
  - A1 energy-matched simulated evaluation (seeds 0-2; AudioSeal / WavMark at host-to-watermark SNR 22 and 26 dB)
    and real set 2 (ours seed 1, baselines at matched SNR) are running.
- **Check next:**
  1. A1: use the corrected seed-0 rerun and seeds 1-4 (fixed folds; per-recording scores saved). Build the table with
     `python experiments/a1_ota_watermark/make_figures.py results/a1_ota_watermark <out>`; apply the pre-stated
     criterion on `ota` / `ota_mp3`; read the stress set and ablation; write `reports/<date>-a1-ota-watermark`.
  2. A3: write the report from `results/a3_llm_weights/1288777/summary.json` (verdict above).
  3. B4: merge seeds 0-29 for the H2 test (constant 5 vs 2 -> 8) and the ramp end-points.
- **Known problems:**
  - A1's WavMark decoder is slow (about 0.65 s per 8 s recording); each seed's evaluation takes about 2.5 h.
  - AudioSeal's clean success stays below 1 even with the grid search (music is weaker: 0.4-0.6 vs 0.7-0.8 speech).
    Check whether a finer search or decoding on 1 s segments with voting helps it before the final comparison.
  - The A1 in-distribution channels are near ceiling for ours; the stress set and a real loudspeaker / microphone
    recording set are the real test.
  - A2: CIFAR-10N labels were not downloaded; ProbCover is approximate.

## 2026-11-24 (first strong-GPU session)

Launched the four experiments that the daily runs could not do on their hardware. Each was validated at tiny
scale before its full run.

- **A1, over-the-air watermarking vs AudioSeal / WavMark** (`experiments/a1_ota_watermark`). New physical layer
  (about 1 M parameter encoder, 2 M decoder), trained on 15 h LibriSpeech + 8.8 h FMA music through a simulated
  loudspeaker -> room (image-source RIRs, disjoint test rooms) -> microphone chain with real background sounds;
  the original link layer (conv code, CRC-8, list Viterbi, joint timing search) is reused unchanged. Baselines are the
  public AudioSeal 16-bit and WavMark checkpoints at matched PESQ (4.0, 4.3) and at native strength. Full run:
  5 seeds x 20k steps, split into two chained jobs on one 48 GB GPU. Pass/fail is in the README.
  - Finding while validating: the public AudioSeal 16-bit decoder only recovers the message when the recording is
    aligned to a 320-sample grid (a 10-sample shift drops it to chance), although detection itself is
    shift-tolerant. Our benchmark gives AudioSeal a grid search (4-sample steps + 1-sample refinement on a 2 s probe)
    so the comparison is not decided by this. WavMark's own pattern search is shift-robust (unchanged at shifts of
    7 to 5000 samples).
  - Throughput: 0.62 s per step at batch 32 three-chunk streams after loading the corpora into RAM (memory-mapped
    random reads were the first bottleneck).
- **A3, LLM-generated weights with a real LLM** (`experiments/a3_llm_weights`). A pretrained Qwen2.5 LLM (LoRA) reads
  k labelled rows per class plus column names and writes deltas on a d-128-C MLP whose second layer is a ridge
  read-out refitted per episode (the fitted scaffold). Meta-trained on SCM-prior synthetic tasks only; evaluated on
  23 held-out OpenML tables, 2300 frozen episodes, k = 1..20. Baselines: silenced scaffold, logistic regression,
  TabPFN v2, k-NN, and in-context prompting of the same 7B LLM. Arms: 7B x 3 seeds, 1.5B x 3, 0.5B x 3, a
  random-init 0.5B control. Full run on one 80 GB GPU. PASS = 7B generator beats both its scaffold and 7B in-context
  prompting (95 % bootstrap CI over tables above 0).
- **A2, learned active-learning policy** (`experiments/a2_al_policy`). Frozen DINOv2 ViT-B/14 features for
  CIFAR-10/100; Random, Entropy, Margin, Coreset, TypiClust, ProbCover and BADGE with a linear probe and label
  propagation, budgets 10-1000, 10 seeds; a group-relative-RL MLP policy meta-trained on 10-way CIFAR-100 tasks
  (classes 0-49) and tested on CIFAR-10, held-out CIFAR-100 classes 50-99 and full CIFAR-100. Running on 11 GB GPUs.
- **B4, NCA re-seed schedule** (`experiments/b4_nca_schedule`). 6 schedules x 10 seeds of the persistent
  self-classifying NCA (constant 2/5/8, linear 8->2, linear 2->8, step 2->8 at 50 %), with the original
  evaluation protocol. Running on 11 GB GPUs.

## 2026-11-23
- Repository created.
- Backlog seeded in `HYPOTHESES.md` from the Random-Ideas daily experiments.
