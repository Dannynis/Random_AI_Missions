# G2: fine-tuning on notation traces (line G, follow-up 1)

## Hypothesis
G1 showed that prompting alone does not give a compact reasoning language on GSM8K: notations at about a fifth of the
chain-of-thought tokens cost 10 to 27 points (Qwen2.5-Instruct 1.5B to 14B). G2 asks whether *training* on reasoning
written in a notation closes that gap: the same training items, written either in words or as equations only, and the
same fine-tuning budget.

## Prior work (from `reports/2026-12-27-g0-reasoning-compression-survey`, rechecked 2026-12-28)
- TokenSkip (2502.12067) fine-tunes Qwen2.5 3B to 14B on CoT with low-importance tokens pruned. At half the tokens it
  costs 9.3 points at 3B and 1.7 at 14B. Its output is broken English, not a designed notation.
- Chain of Draft (2502.18600) suggests fine-tuning on draft-style traces but does not try it.
- Implicit-CoT work (iCoT, Stepwise Internalization, Coconut, CODI) uses GSM8K-Aug, whose "CoT" is already equations
  only, on GPT-2 or 1B models trained for the task. Nobody compares words against equations at equal data on the same
  instruction-tuned models across sizes, or reports bits.

## Protocol
- **Data:** GSM8K train, the items whose gold solution has at least one calculator annotation (the same items in every
  arm). Arms differ only in the assistant target:
  - `nl`: the gold rationale in words, calculator annotations removed, then `Answer: N`.
  - `eqs`: only the gold calculator equations (`48/2=24`), one per line, then `Answer: N`.
  - `direct`: `Answer: N` only (no reasoning).
- **Models:** Qwen2.5-Instruct 1.5B, 3B, 7B, 14B, bf16.
- **Training:** LoRA rank 16, alpha 32, on every attention and MLP projection; 2 epochs, batch 16, learning rate 2e-4
  with 5 % warm-up and cosine decay; loss on the assistant tokens only; no model selection (the last step is
  evaluated). Seeds 0, 1, 2 (LoRA initialisation and data order).
- **Evaluation:** GSM8K test (1319), greedy, the same neutral system prompt for every arm, no exemplar. Reasoning tokens
  (before the `Answer:` line), reasoning bits (sum of −log2 p under the tuned model, one teacher-forced pass), format
  compliance, truncation. G1's parser and bits code are reused.
- **Baselines:** `nl` SFT (the CoT reference at equal data), `direct` SFT (no reasoning, equal data), and G1's
  prompted arms on the same base models (plain CoT, `eqs`, `domain`).

## Pre-stated criteria (written before any full run)
Accuracy is the mean over the 3 seeds; a size counts when every arm has 3 seeds.
- **T1 (trained notation is nearly free):** at 2 or more of the 4 sizes, `eqs` SFT is within 3.0 points of `nl` SFT,
  with median reasoning tokens at most 40 % of `nl`'s.
- **T2 (training beats prompting for notation):** at every size, `eqs` SFT beats G1's best prompted compressed point
  (`eqs`, `domain` or `budget`, greedy) by at least 5 points.
- **T3 (size dependence):** the `nl` − `eqs` gap at 1.5B is at least 3 points larger than at 14B.
- **Reported either way:** both SFT arms against G1's prompted CoT on the base model (fine-tuning on GSM8K's short gold
  rationales can lower an instruction-tuned model's accuracy); `direct` SFT; tokens and bits ratios; per-seed spread;
  training loss curves.

## Expected
T1 PASS at 7B and 14B (the gold equations carry every intermediate value), T2 PASS, T3 uncertain.

## Compute
1.5B, 3B and 7B in one job and 14B in another, each on one 48 GB GPU (strong tier: fine-tuning of 1.5B to 14B LLMs).
About 12 to 20 hours each. Checkpoints every 100 steps; evaluation shards resume by item.
