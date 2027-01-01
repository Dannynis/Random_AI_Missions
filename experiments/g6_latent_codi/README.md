# G6: latent reasoning as the token floor (line G, follow-up 5)

## Hypothesis and question
G1 to G5 found a wall. Every *text* format that cuts GSM8K reasoning below about 60 tokens loses 10 to 17 points at
3B and 7B: prompted notations, gold equations, self-distilled equations, verified equations and model-written
shorthand alike. The best such points sit at about 30 to 36 tokens (7B: 75 to 78 %, against 91 % for words). G6 asks
whether reasoning in a few **continuous thought vectors**, with no text at all, crosses that wall, or lands on or
below it.

## Method (CODI, re-implemented)
CODI (Shen et al. 2025, arXiv 2502.21074) trains one shared model in two roles:
- the **teacher** writes an equation CoT, then "The answer is:" and the answer;
- the **student** gets `<bot>`, then K continuous thoughts, then `<eot>` "The answer is:" and the answer.

A continuous thought is the last-layer hidden state passed through a small trainable MLP and fed back as the next
input embedding. The student's hidden states at the last token of "The answer is:" are pulled toward the teacher's
(detached) at every layer. The loss is L1, normalised by the teacher's standard deviation:
loss = CE(teacher) + CE(student answer) + 20 × distillation. K = 6 thoughts, as in the paper.

Differences from the paper:
- LoRA (rank 64) on Qwen2.5-Instruct 1.5B / 3B / 7B, not full fine-tuning of GPT-2 / LLaMA-3.2-1B;
- 40k training items, one epoch (the paper used all 385k for 10 or more epochs);
- existing unused special tokens serve as `<bot>` and `<eot>`.

## Protocol
- Data: GSM8k-Aug (the equation-CoT training set used by CODI and Coconut). 40k items, subsampled once with a fixed
  seed; the same items in every arm.
- Arms, 3 seeds per size:
  - `codi`: 6 latent thoughts;
  - `eqs`: teacher only, i.e. explicit equation-CoT SFT on the same items;
  - `direct`: answer-only SFT on the same items.
- Evaluation: greedy on the full GSM8K test set (1319 items); the first number after "The answer is:" is scored.
  Reasoning length is 6 latent vectors for `codi`, median reasoning tokens for `eqs`, and 0 for `direct`.

## Baselines
- In-experiment, same data: `eqs` and `direct`.
- From the line, on the same test set:
  - G1 prompted CoT and concise;
  - the best text format at ≤ 40 reasoning tokens from G2 to G5: 51.9 / 66.6 / 78.1 at 1.5B / 3B / 7B (G5 `sh40`).
    It was trained on 7k GSM8K items, not GSM8k-Aug.

## Pre-stated criteria (written before any run)
Accuracy is the mean over 3 seeds.
- **L1 (latents match explicit equations on the same data):** at 2 or more of the 3 sizes, `codi` is within 3.0 points
  of `eqs`.
- **L2 (the latents compute):** at all 3 sizes, `codi` beats `direct` by at least 10.0 points.
- **L3 (latents cross the text wall):** at 2 or more sizes, `codi` is at least as accurate as the best G2 to G5 text
  format at ≤ 40 reasoning tokens (51.9 / 66.6 / 78.1).
- Reported either way: loss curves per term, and `eqs` and `direct` against the G2 arms (the effect of the larger
  augmented data set).

## Expected
L2 PASS. L1 uncertain: CODI is reported 6 points under CoT-SFT at 1B (55.6 against 61.6), and closer at GPT-2 scale.
L3 uncertain: the larger training set also lifts `eqs`, so L1 is the fairer test.

## Prior work (checked 2027-01-01)
- The line's survey (`reports/2026-12-27-g0-reasoning-compression-survey`) covers Coconut, CODI, CCoT, implicit CoT
  and SoftCoT. Latent methods reach below 10 % of CoT tokens, at costs of 6 to 13 points or more on GSM8K, at GPT-2 to
  1B scale.
- A search found no CODI result on Qwen2.5-Instruct or above about 1B. G6's contribution is placing latent reasoning
  on the same frontier, test set and model family as the lab's text formats, at 1.5B to 7B.

## Run
`run.sh tiny 1.5B` for the pipeline check (512 items, 48 test items); `run.sh 1.5B 3B 7B` for the full run on one
48 GB GPU. 7B LoRA training with 7 sequential forwards per item needs more than 11 GB.
