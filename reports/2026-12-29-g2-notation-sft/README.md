# G2: fine-tuning on notation traces (2026-12-29; final with 14B on 2026-12-30)

Line G (compressed reasoning language), follow-up 1. Code: `experiments/g2_notation_sft`. Previous step:
`reports/2026-12-28-g1-prompted-notations`.

## Question
G1 showed that prompting a model to reason in equations cuts reasoning to about a fifth of chain-of-thought (CoT)
tokens but costs 10 to 28 points on GSM8K. Does *training* on reasoning written as equations close that gap?

## Setup
Qwen2.5-Instruct 1.5B, 3B, 7B and 14B, LoRA rank 16 on every attention and MLP projection, 2 epochs over
the 7378 GSM8K training items that have at least one calculator annotation. Three arms with the same items and the
same budget, differing only in the target: `nl` (the gold rationale in words), `eqs` (only the gold calculator
equations, one per line) and `direct` (the answer only). Seeds 0, 1, 2. Evaluation on the 1319 GSM8K test items,
greedy, with the same neutral system prompt for every arm and no exemplar. One 48 GB GPU.

## Results (mean over 3 seeds; seed spread in brackets)

| size | `nl` SFT acc | tokens | `eqs` SFT acc | tokens (ratio) | `eqs` − `nl` | `direct` SFT | prompted CoT (G1) | best prompted notation (G1) |
|---|---|---|---|---|---|---|---|---|
| 1.5B | 50.5 [49.8–51.4] | 76 | 51.0 [50.6–51.5] | 28 (0.37) | +0.6 | 12.9 | 71.2 (133 tok) | 43.8 (`eqs`, 35 tok) |
| 3B | 65.0 [64.1–65.8] | 79 | 65.7 [65.1–66.2] | 28 (0.35) | +0.8 | 19.0 | 84.2 (217 tok) | 56.6 (`eqs`, 35 tok) |
| 7B | 74.2 [72.8–75.2] | 79 | 75.2 [73.7–77.0] | 28 (0.35) | +1.0 | 20.0 | 91.7 (169 tok) | 66.7 (`domain`, 41 tok) |
| 14B | 82.9 [82.3–83.5] | 76 | 83.1 [82.9–83.3] | 28 (0.37) | +0.2 | 35.4 | 93.9 (197 tok) | 83.8 (`domain`, 44 tok) |

Format compliance is 1.00 and truncation at most 0.2 % in every run.

![SFT against prompting](fig1_sft_vs_prompted.png)

## Verdicts (criteria pre-stated in the experiment README)
- **T1 (trained notation is nearly free, at ≥ 2 of 4 sizes): PASS.** At every size, equation-only training is as
  accurate as training on words (0.2 to 1.0 points *higher*, within seed spread), with 35 to 37 % of the reasoning
  tokens.
- **T2 (training beats prompting for the notation by ≥ 5 points at every size): FAIL.** The margin is +7.2 at 1.5B,
  +9.1 at 3B and +8.5 at 7B, but at 14B trained equations (83.1) are 0.7 points *below* the best prompted notation
  (`domain`, 83.8), far from the 88.8 bar. A 14B model already writes a good compact notation when asked, and
  fine-tuning on gold data does not add to it.
- **T3 (the `nl` − `eqs` gap shrinks by ≥ 3 points from 1.5B to 14B): FAIL.** There is no gap at any size
  (−0.6 at 1.5B, −0.2 at 14B), so there is nothing for scale to close.

## The important caveat
Both fine-tuned arms are far below the *base* model prompted with CoT: by 21 points at 1.5B, 19 at 3B, 18 at 7B and
11 at 14B.
Fine-tuning an instruction-tuned model on GSM8K's short human rationales makes it worse at GSM8K, whatever the format.
So T1 says that **equations carry everything the words in these gold rationales carry**, not yet that a compact
language costs nothing against the model's own best reasoning. Prompted "be concise" (G1) still dominates the
fine-tuned arms at 7B: 83.5 % at 62 tokens.

Two more readouts:
- Answer-only training is *worse* than answer-only prompting (20.0 against 23.7 at 7B), so the loss of accuracy is
  not caused by the reasoning format; it comes from fitting this training set.
- Bits fall further than tokens: at 7B, `eqs` SFT reasoning costs 2.9 bits per answer against 20.2 for `nl` SFT
  (14 %), because the tuned model finds its own equations very predictable.

## Meaning and next step
The notation itself is not the bottleneck: at equal data, writing the reasoning as bare equations loses nothing and
saves about two thirds of the tokens. The bottleneck is the data: the gold rationales are worse than what the model
already does. The next test (G3, `reports/2026-12-30-g3-selfdistill-notation`) is to fine-tune on the model's **own** correct CoT samples, rewritten into
equations, against the same samples kept in words. If `eqs` then stays within a few points of prompted CoT, a trained
compact reasoning language is close to free at these sizes.

## Limits
One model family, one task, one LoRA recipe without tuning, no model selection.
