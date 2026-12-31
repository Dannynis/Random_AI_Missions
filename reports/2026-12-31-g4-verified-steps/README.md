# G4: verified own steps (line G, follow-up 3)

Experiment: `experiments/g4_verified_steps`. Status: **final** (W1 FAIL, W2 FAIL, W3 PASS).

## Question
G3 fine-tuned each model on its own correct chain of thought (CoT). In words it kept prompted accuracy; cut to its
equations it lost 18 to 30 points, and did worse than gold equations. Was that loss caused by noisy extraction (false
equations, missing last step), or do the words around the equations carry part of the computation?

G4 keeps only **verified** traces: every extracted equation is true and the last equation equals the answer. It then
trains on three views of the same items: full words (`v_nl`), the equation-bearing sentences, each with the sentence
before it (`v_lines`), and bare equations (`v_eqs`). Recipe as G2/G3: LoRA rank 16, 2 epochs, Qwen2.5-Instruct 1.5B, 3B
and 7B, 3 seeds, greedy decoding on the 1319 GSM8K test items.

## Data kept
| size | traces generated | correct and clean | kept (all equations true, last = answer) | mean characters `v_nl` / `v_lines` / `v_eqs` |
|---|---|---|---|---|
| 1.5B | 7378 | 5151 | 2911 | 383 / 283 / 37 |
| 3B | 7378 | 6607 | 3147 | 702 / 369 / 42 |
| 7B | 7378 | 6937 | 4548 | 579 / 391 / 43 |

Reasons items were dropped (7B): 670 had no equation, 867 held a false equation, 852 did not end at the answer.

## Results (mean over 3 seeds, seed range in brackets; median reasoning tokens)
| size | `v_nl` | `v_lines` | `v_eqs` | G3 `own_nl` | G3 `own_eqs` | G2 gold `eqs` | G1 prompted CoT | G1 prompted concise |
|---|---|---|---|---|---|---|---|---|
| 1.5B | 55.2 [54.7–56.0], 118 tok | 49.2 [48.7–49.9], 99 | 44.2 [43.4–44.7], 25 | 57.3, 129 | 40.8, 19 | 51.0, 28 | 71.2, 133 | 59.9, 67 |
| 3B | 84.0 [83.6–84.8], 227 | 73.1 [72.6–73.5], 127 | 61.5 [60.9–61.9], 28 | 82.9, 227 | 57.2, 24 | 65.7, 28 | 84.2, 217 | 70.8, 62 |
| 7B | 91.0 [90.4–91.4], 185 | 84.6 [84.1–85.1], 139 | 75.1 [74.2–76.0], 29 | 90.6, 185 | 73.0, 27 | 75.2, 28 | 91.7, 169 | 83.5, 62 |

Format compliance is 0.96 or higher; truncation is at most 4.5 % (3B `v_nl`).

![frontier](fig1_frontier.png)

## Verdicts (criteria pre-stated in the experiment README)
- **W1 (extraction noise explains part of G3's drop, ≥ 5 points at 2 of 3 sizes): FAIL.** Verified equations beat
  G3's unfiltered equations by only +3.4, +4.3 and +2.1 points. At 7B they reach the gold equations (75.1 against
  75.2), so the noise is real but small: it explains about 2 to 4 of the 18 to 30 points lost.
- **W2 (equation sentences within 3 points of words at ≤ 70 % of the tokens, at 2 of 3 sizes): FAIL.** `v_lines` is
  6.0, 10.9 and 6.4 points under `v_nl`, at 84 %, 56 % and 75 % of its tokens. The 3B point meets the token bar but not
  the accuracy bar.
- **W3 (the verification filter does not hurt, within 3 points of G3 `own_nl` at every size): PASS.** −2.1, +1.1,
  +0.4 points, although the filter removes 34 to 57 % of the training items.

## What this means for line G
- Accuracy falls almost linearly as text is cut away: words ≈ 185 tokens → equation sentences ≈ 139 → equations ≈ 29
  at 7B gives 91.0 → 84.6 → 75.1. Removing sentences that hold no equation costs about 6 points. Removing the
  remaining words costs about 10 more.
- So the words are not just padding around the arithmetic. They carry computation, or at least the model uses them
  as working space. This fits the "filler tokens" and latent-reasoning literature summarised in the G0 survey.
- **None of the trained text formats beats prompting "be concise".** At 3B and 7B, prompted concise CoT (G1) uses
  fewer tokens than `v_lines` (62 against 127 to 139) and is about as accurate or more. After G1 to G4, the best
  known points on the GSM8K frontier for these models are still: prompted CoT, prompted concise, and trained
  equations at about 29 tokens. Text formats built by rules do not fill the gap between 29 and 62 tokens.
- Next on line G: a learned, not rule-built, compressed language. Two options, in order:
  1. a model-written shorthand. The 7B model rewrites its own verified CoT into a shorthand under a hard
     character budget. Answer-checked rewrites become training targets. This tests whether a *chosen* compact text
     keeps more than equations do;
  2. latent reasoning (a CODI-style self-distillation of CoT into continuous thoughts), as the lower bound on
     tokens.

## Limits
- One model family, one task (GSM8K), one untuned LoRA recipe.
- `v_lines` is one heuristic (equation sentence plus the sentence before it). Other cut rules could do better.
- The filter keeps easier items. `v_nl` matches G3 even so, but the three G4 arms are compared on the same items only.
