# H1: input compression scored by behaviour equivalence (2026-12-28)

Line H (input compression at equal effect), first experiment. Code: `experiments/h1_input_equivalence`.
Survey that placed it: `reports/2026-12-27-h0-input-compression-survey`.

## Question
At matched token savings, which compressor changes a model's behaviour least, measured as "same answer as on the
original input" and as KL between the output distributions (over the model's own reference response), and not only as
accuracy?

## Setup
Targets: Qwen2.5-Instruct 1.5B, 7B, 14B (bf16, one 48 GB GPU). Inputs: 400 GSM8K and 300 ProntoQA items. Methods:
random word deletion (`randdel`), LLMLingua-2 (`lingua2`), and a 7B rewriter told to compress under a budget
(`rewrite`), each at 10 / 20 / 35 % targets; tokenizer-aware synonym substitution (`tokswap`); and a same-length
paraphrase by the same rewriter (`null`, the noise floor for meaning-preserving edits). Rewrites that dropped the
question were retried and, failing that, fell back to the original text: 49 to 53 of 700 items per rewrite target and
2 of 700 for `null`.

## Verdicts (criteria pre-stated in the experiment README)
- **Q1 (rewrite at the 20 % target saves ≥ 15 %, keeps ≥ 95 % same answers, and has ≤ half of `lingua2`'s KL, at 7B and
  14B): FAIL.** It saves 38 %, but keeps the answer on 76.2 % [72.2, 80.5] (7B) and 79.0 % [75.0, 83.0] (14B) of items,
  and its KL (0.227 and 0.210) is six to eight times `lingua2`'s (0.035 and 0.027).
- **Q2 (`tokswap` saves ≥ 3 % with lower KL than `null`, all sizes, both tasks): FAIL.** It saves 1.0 % on GSM8K and
  0.0 % on ProntoQA. Its KL is near zero (0.0004 on GSM8K), so it is the smallest perturbation, but there is almost
  nothing to save on short plain English with this tokenizer.
- **Q3 (KL order `rewrite` < `lingua2` < `randdel` at the 20 % target on GSM8K, all sizes): FAIL.** The order is
  `lingua2` < `randdel` < `rewrite` at every size.

| GSM8K, 20 % target | saving | same answer 7B | KL 7B | same answer 14B | KL 14B |
|---|---|---|---|---|---|
| `randdel` | 20.0 % | 31.2 | 0.139 | 30.2 | 0.138 |
| `lingua2` | 19.0 % | 80.0 | 0.035 | 88.5 | 0.027 |
| `rewrite` | 38.3 % | 76.2 | 0.227 | 79.0 | 0.210 |
| `null` (paraphrase, no target) | 7.6 % | 85.5 | 0.139 | 89.2 | 0.119 |
| `tokswap` | 1.0 % | 96.8 | 0.0004 | 98.5 | 0.0004 |

## What the run shows
- **The rewriter ignores the budget.** Savings are 37.5 / 38.3 / 41.1 % for targets of 10 / 20 / 35 % on GSM8K.
- **A paraphrase with no savings already costs 10 to 15 % of answers** at 7B and 14B, and has a KL as high as random
  deletion of a fifth of the words. Any rewriting arm sits on this floor before it saves a token.
- **Token-level KL and same-answer disagree.** Random deletion at 10 % has a low KL (0.06 to 0.07) but changes the
  answer on 42 to 46 % of GSM8K items. Rewriting at 38 % savings has three times that KL but keeps more answers (76 to
  81 %) than LLMLingua-2 does at 33 % (61 to 70 %). KL over the reference response is dominated by wording, while
  deletion breaks numbers and relations that decide the answer. Neither readout alone ranks compressors.
- **Small targets are fragile.** At 1.5B, even the paraphrase floor keeps only 46 % of GSM8K answers, so 1.5B cannot
  separate the methods.
- **Accuracy hides divergence.** At 14B, `lingua2` at 10 % drops accuracy by 3 points but changes 6 % of answers;
  `null` changes 11 % of answers for a 5.6-point accuracy drop.

![savings against fidelity](fig1_savings_fidelity.png)

## Meaning
On short inputs, extractive compression (LLMLingua-2) is the best of these at 10 to 20 % savings, and nothing here
reaches 95 % same answers at 20 % savings even at 14B. Free-form rewriting saves more but pays the paraphrase cost.
The main lesson for the line is about measurement: the field's habit of scoring compressors by accuracy, and our own
plan of scoring them by token-level KL, both miss which edits change the answer. The follow-up (H2) uses an answer-level
divergence and adds long inputs, where compressors are normally used.

## Limits
Short inputs only. The rewriter (7B) is also a target. One sample of each rewrite. KL is measured over the greedy
reference response, which favours edits that keep wording.
