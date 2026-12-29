# G1: prompted reasoning notations, rate-accuracy across model size (2026-12-28)

Line G (compressed reasoning language), first experiment. Code: `experiments/g1_prompted_notations`.
Survey that placed it: `reports/2026-12-27-g0-reasoning-compression-survey`.

## Question
Can an instruction-tuned LLM be prompted to reason in a compact notation (symbols only, a task notation, or a notation
under a token budget) at a small accuracy cost, and does the cost shrink with model size?

## Setup
Qwen2.5-Instruct 1.5B, 3B, 7B and 14B (3B added 2026-12-29). GSM8K test (1319),
ProntoQA (500), StrategyQA (687). Seven arms, one worked exemplar each: `direct`, `cot`, `concise` ("be concise"),
`cod` (Chain of Draft), `eqs` (symbols only), `domain` (task notation), `budget` (`eqs` within 25 % of that model's
median CoT length). Greedy on every item, plus 3 sampled runs (T = 0.7) on 300 items for `cot`, `concise`, `eqs`,
`domain`. Reasoning bits = sum of −log2 p(token) under the generating model, from one teacher-forced pass. 14B and 7B
ran in bf16 on one 48 GB GPU, 3B in bf16 on a 24 GB GPU, 1.5B in fp16 on an 11 GB GPU.

## Verdicts (criteria pre-stated in the experiment README)
- **N1 (a notation compresses at little cost on GSM8K, at ≥ 2 sizes): FAIL.** No compressed point (≤ 40 % of CoT
  tokens) is within 2 points of CoT at any size. Best compressed point per size
  (greedy, Δ vs CoT [95 % CI]):

  | size | CoT acc | best notation | its tokens / CoT | Δ acc | sampled mean Δ (3 seeds) |
  |---|---|---|---|---|---|
  | 1.5B | 71.2 | `eqs` | 0.26 | −27.4 [−30.3, −24.3] | −20.3 |
  | 3B | 84.2 | `eqs` | 0.16 | −27.7 [−30.5, −24.7] | −23.8 |
  | 7B | 91.7 | `domain` | 0.24 | −24.9 [−27.5, −22.5] | −27.4 |
  | 14B | 93.9 | `domain` | 0.22 | −10.1 [−12.1, −8.3] | −13.1 |

- **N2 (notation beats brevity): not applicable** (N1 failed). Brevity does better: `concise` keeps 14B at
  93.8 (−0.1 [−1.1, +1.0]) with 47 % of CoT's tokens, but costs 8.2 points at 7B, 13.4 at 3B and 11.3 at 1.5B.
- **N3 (the notation's cost shrinks with size by ≥ 5 points from 1.5B to 14B): PASS.** The gap is 27.4 points at
  1.5B and 10.1 at 14B (17 points smaller). The 3B (27.7) and 7B (24.9) gaps are close to 1.5B's, so the drop happens late, between 7B and 14B.

## Other readouts
- **Logic does not compress better under prompting.** On ProntoQA, `eqs` and `domain` cost 10 to 28 points at 7B and
  14B, and at 1.5B the task notation broke down (26.2 %, below `direct`'s 52.4 %, with 52 % format compliance and
  longer outputs than CoT).
- **StrategyQA is the exception.** The triple-chain notation beats CoT at 7B (+6.8 [+3.3, +10.3]) and 14B
  (+3.2 [+0.1, +6.1]) at about a quarter to a half of the tokens. CoT barely beats `direct` on this task (and at 1.5B
  it is below `direct`, with 23 % truncated or unformatted outputs), so this is mostly a task where long reasoning
  does not help. 3B shows the same pattern (`domain` +3.2 [−0.7, +7.3] at 20 % of the tokens).
- **Bits fall faster than tokens.** At 14B on GSM8K, `eqs` uses 16 % of CoT's tokens but 4 % of its bits: notation
  tokens are far more predictable to the model than prose. The bits ratio is below the tokens ratio for every
  compressed arm at 7B and 14B. At 1.5B the two ratios are similar (`eqs` 0.26 tokens, 0.35 bits).
- **Format compliance** is ≥ 0.98 at 7B and 14B on GSM8K; at 1.5B it is 0.87 to 0.90 for the notation arms.

![rate-accuracy](fig1_rate_accuracy.png)

## Meaning
Prompting alone does not give a compact reasoning language on maths at these sizes: the notations cut reasoning to a
fifth of CoT's tokens but cost 10 to 27 points, much more than Sketch-of-Thought reports at 7B and up. Plain "be
concise" is the strongest cheap baseline at 14B. The pre-stated next step applies: G2 fine-tunes models on reasoning
written in a notation, to see whether training closes the gap that prompting leaves.

## Limits
One model family. The exemplar for each arm was written once. Small sizes ran in fp16 and large ones in bf16, which
shifts the bits readout slightly.
