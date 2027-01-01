# G5: budgeted model-written shorthand of verified own CoT (line G, follow-up 4)

Experiment: `experiments/g5_budget_shorthand`. Status: **final**. **S1 FAIL, S2 FAIL, S3 FAIL.**

## Setup (from the experiment README)
- **Source traces:** each size's verified own CoT from G4. Every equation is true, and the last one equals the answer.
- **Rewriter:** Qwen2.5-7B-Instruct rewrites each trace into a shorthand under a hard character budget: 40 % (`sh40`)
  or 20 % (`sh20`) of the original. A rewrite is accepted only if it fits the budget, ends at the answer and keeps every
  intermediate result. The greedy rewrite is preferred, with up to 5 samples as a fallback.
- **Arms on the same items:** trace unchanged (`s_nl`), `sh40`, `sh20`.
- **Training:** G2's recipe. LoRA rank 16, 2 epochs, on Qwen2.5-Instruct 1.5B / 3B / 7B, 3 seeds each. Scored on the
  full GSM8K test set (1319 items), greedy.

## What the rewriter produced
| size | verified traces | kept (valid at both budgets) | mean characters `s_nl` / `sh40` / `sh20` | `sh40` identical to `sh20` |
|---|---|---|---|---|
| 1.5B | 2911 | 2555 | 386 / 52 / 47 | 57.6 % |
| 3B | 3147 | 2759 | 692 / 59 / 55 | 59.5 % |
| 7B | 4548 | 4060 | 571 / 59 / 55 | 60.8 % |

The rewriter did not use the room the 40 % budget gave it. Both budgets came out at about 8 to 13 % of the
characters, and for most items the two texts are the same. The rewriter's "natural" shorthand is a list of equations,
often with a short label (`24/6=4`, `4*7=28`); 62 to 68 % of the `sh40` texts contain at least one word. So the two
arms test one compression level, about 35 tokens, not two. Rejections at 7B: 335 (`sh40`) and 417 (`sh20`) dropped an
intermediate result, and 13 went over the 20 % budget.

## Results (mean over 3 seeds; median reasoning tokens)
| size | `s_nl` | `sh40` | `sh20` | G4 `v_eqs` | G2 gold `eqs` | G1 prompted concise | G1 prompted CoT |
|---|---|---|---|---|---|---|---|
| 1.5B | 54.4, 116 tok | 51.9, 36 | 49.6, 33 | 44.2, 25 | 51.0, 28 | 59.9, 67 | 71.2, 133 |
| 3B | 84.0, 226 | 66.6, 36 | 65.2, 35 | 61.5, 28 | 65.7, 28 | 70.8, 62 | 84.2, 217 |
| 7B | 90.8, 186 | 78.1, 36 | 75.8, 34 | 75.1, 29 | 75.2, 28 | 83.5, 62 | 91.7, 169 |

The seed range is at most 3.1 points (1.5B `sh40`) and at most 1.8 points elsewhere. Format compliance is 0.97 or
higher; truncation is at most 3.5 %.

![Frontier G1 to G5](fig1_frontier.png)

## Verdicts (criteria pre-stated in the experiment README)
- **S1 (`sh40` within 3 points of `s_nl` at ≤ 50 % of its tokens, at 2 of 3 sizes): FAIL.** It passes only at 1.5B
  (−2.5 points at 31 % of the tokens), where `s_nl` is itself weak. At 3B and 7B, `sh40` is 17.4 and 12.7 points below.
- **S2 (`sh20` beats G4 `v_eqs` by ≥ 5 points at ≤ 2× its tokens, at 2 of 3 sizes): FAIL.** It gains +5.4 points at
  1.5B, +3.7 at 3B and +0.7 at 7B.
- **S3 (`sh40` or `sh20` at least as accurate as prompted concise with no more tokens, at 3B and 7B): FAIL.** The
  shorthand uses fewer tokens (36 against 62), but is 4.2 points lower at 3B and 5.4 points lower at 7B.

## What it says
- **Left to itself under a budget, a 7B model compresses its reasoning into equations with labels.** The result
  lands on the same point of the frontier as G2's gold equations and G4's verified equations: 28 to 36 tokens, about
  75 % at 7B. Short labels add at most 3 points over bare equations at 7B.
- **Across G1 to G5 there is a wall at about 30 to 60 tokens.** Every text format that cuts reasoning below about
  60 tokens costs 10 to 17 points at 3B and 7B, however the format was produced: prompted, gold, self-distilled,
  verified or model-written. Prompted "be concise" at about 60 tokens stays the best cheap point on the frontier.
- **Text compression of GSM8K reasoning seems to be used up.** The pre-stated next step for this outcome applies:
  line G moves to latent reasoning (a CODI-style distillation of CoT into continuous thought) as the token floor. It
  asks whether hidden-state reasoning crosses the wall that every text format hits.

## Limits
- The 40 % budget was not tested as intended, because the rewriter wrote much shorter text. A budget enforced from
  below (a minimum length) would be needed to test a point between 36 and 186 tokens.
- One rewriter (7B), one task (GSM8K), one model family.
- Accepted items are those the rewriter could shorten without dropping a result; all three arms use the same items.
