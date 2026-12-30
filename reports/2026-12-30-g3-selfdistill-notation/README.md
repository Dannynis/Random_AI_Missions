# G3: self-distilled notation (2026-12-30)

Line G (compressed reasoning language), follow-up 2. Code: `experiments/g3_selfdistill_notation`. Previous step:
`reports/2026-12-29-g2-notation-sft`.

## Question
G2 found two things:
- at equal data, fine-tuning on bare equations is as accurate as fine-tuning on word rationales;
- both arms end 11 to 21 points below the same model prompted with chain of thought (CoT), because GSM8K's gold
  rationales are worse than what the model already writes.

G3 trains each model on its **own** correct CoT, kept in words (`own_nl`) or reduced to the equations found in it
(`own_eqs`). If the data caused G2's drop, `own_nl` should keep prompted accuracy. The open question is whether
`own_eqs` keeps it too.

## Setup
- **Models:** Qwen2.5-Instruct 1.5B, 3B and 7B.
- **Training data:**
  - Each base model answered the 7378 GSM8K training questions once, greedy, with G1's CoT prompt.
  - Kept: its correct answers from which at least one equation could be extracted.
  - Both arms train on the same kept items.
- **Recipe:** G2's, unchanged: LoRA rank 16 on all projections, 2 epochs, batch 16.
- **Evaluation:** the 1319 test items, greedy, neutral system prompt, no exemplar.
- Seeds 0, 1, 2. One 48 GB GPU, 10 h 11 min for all three sizes.

| size | own CoT accuracy on train | items kept | equations per item | last equation = answer |
|---|---|---|---|---|
| 1.5B | 71.8 % | 4409 | 2.5 | 77 % |
| 3B | 90.5 % | 5478 | 2.7 | 68 % |
| 7B | 94.6 % | 6267 | 3.0 | 80 % |

## Results (mean over 3 seeds; seed range in brackets)

| size | prompted CoT (G1) | `own_nl` SFT | tokens | `own_eqs` SFT | tokens (ratio to `own_nl`) | gold `eqs` SFT (G2) | prompted `eqs` (G1) |
|---|---|---|---|---|---|---|---|
| 1.5B | 71.2 (133 tok) | 57.3 [56.9–57.6] | 129 | 40.8 [40.0–42.2] | 19 (0.15) | 51.0 | 43.8 |
| 3B | 84.2 (217 tok) | 82.9 [82.3–83.8] | 227 | 57.2 [56.5–58.0] | 24 (0.11) | 65.7 | 56.6 |
| 7B | 91.7 (169 tok) | 90.6 [90.4–91.0] | 185 | 73.0 [72.4–73.5] | 27 (0.15) | 75.2 | 65.3 |

Format compliance is 0.96 or higher, and truncation is at most 4.5 % (3B `own_nl`).

![own vs gold](fig1_own_vs_gold.png)

## Verdicts (criteria pre-stated in the experiment README)
- **U1 (the data caused G2's drop): PASS.** Training on the model's own CoT keeps prompted accuracy at 3B (−1.3) and
  7B (−1.1). 1.5B loses 13.9 points: its own traces are wrong on 28 % of training items, so fewer and easier items
  are kept, and it no longer sees the worked exemplar used in G1's prompt.
- **U2 (a self-distilled notation is nearly free): FAIL.** `own_eqs` is 30.4, 27.0 and 18.7 points below prompted CoT,
  using 11 to 15 % of its tokens.
- **U3 (own beats gold for the notation by ≥ 5 points at every size): FAIL, reversed.** The model's own equations are
  *worse* than the gold equations: −10.2, −8.5 and −2.2 points. At 1.5B and 3B they are no better than simply
  prompting for equations.

## Why the model's own equations do worse
The equations are cut out of free text by rules, and the cut is lossy. Checked on the 7B training targets:
- **Noise.** 94.4 % of the extracted equations are arithmetically true; 4.7 % are false and 0.9 % cannot be
  evaluated. Only 86 % of items have every equation true.
- **Gaps.** In 20 % of items the last equation is not the answer: a step done in words ("half of that is 6") is lost.
- **Comparison.** Gold equations come from calculator annotations: they are true and complete by construction.
- **Length.** The own equations are also shorter than the gold ones (19 to 27 tokens against 28), so steps are missing.
- **Words.** More importantly, both equation sources sit 16 to 20 points under CoT at 7B. Even complete,
  correct equations lose what the words carry: which quantity is being computed and why.

G4 (`experiments/g4_verified_steps`) separates the two causes. It trains only on verified traces (all equations true,
last equation equal to the answer) and adds a middle format: the sentences that contain an equation, each with the
sentence before it.

## Meaning for line G
- The rate-accuracy frontier for GSM8K at 3B and 7B now has two solid ends:
  - the model's own CoT, self-distilled, at about 190 to 230 tokens, with no loss;
  - bare equations, at 25 to 28 tokens, about 16 to 27 points lower.
- Nothing trained so far sits between them.
- Prompted "be concise" (G1, 83.5 % at 62 tokens at 7B) is still the best middle point.

## Limits
- One model family, one task, one LoRA recipe without tuning.
- The equation extractor is rule-based; its error rates are measured above.
- 1.5B's `own_nl` has a smaller, easier training set than the larger sizes.
