# G4: verified own steps (line G, follow-up 3)

## Hypothesis
G3 fine-tuned each model on its own correct chain of thought (CoT). Kept in words (`own_nl`), it stayed within 1.3
points of prompted CoT at 3B and 7B. Reduced to the equations found in it (`own_eqs`), it lost 18 to 30 points, and
did worse than G2's gold equations. There are two explanations:
- (a) the extraction is noisy: 14 % of the 7B targets hold a false equation, and about 20 % do not end at the answer;
- (b) the words carry computation the equations do not: which quantity is being computed, units, the plan.

G4 separates the two. All arms are built only from **verified** traces: every extracted equation is arithmetically
true and the last one equals the answer. A middle format then tests (b) directly.

## Prior work (checked 2026-12-30)
- Step pruning with self-training is well covered. DRP (2505.13975), SGP-CoT, STOP and the step-importance score of
  2510.24941 all drop low-value steps from a model's own or a teacher's traces and fine-tune on the rest. They keep
  accuracy with 30 to 66 % fewer tokens. Greedy likelihood-based token pruning (2601.03066) works at the token level.
- These papers score steps with a model. None compares a fixed, rule-based notation (equations only) with
  equation-bearing sentences and full words on the same verified traces, across sizes. G4 is that ablation. It is
  narrow, and it is meant to explain G3, not to beat the pruning methods.

## Protocol
- **Data:** G3's greedy base-model CoT on the 7378 GSM8K training questions (reused, same prompt). An item is kept if
  it is correct, formatted and not truncated, has at least one equation, all its equations are true, and its last
  equation equals the answer.
- **Arms on the same kept items:**
  - `v_nl`: the model's own reasoning, unchanged;
  - `v_lines`: only the sentences that contain an equation, each with the sentence before it. Measured on the 7B
    training targets before any run, it keeps 67 % of `v_nl`'s characters;
  - `v_eqs`: only the equations, one per line.
- **Training and evaluation:** G2's code and recipe, unchanged:
  - LoRA rank 16 on all projections, 2 epochs, batch 16, lr 2e-4 cosine;
  - greedy decoding on the 1319 test items, neutral system prompt, no exemplar;
  - reasoning tokens and bits recorded;
  - Qwen2.5-Instruct 1.5B, 3B and 7B; seeds 0, 1, 2.
- **Baselines:** G3 `own_nl` and `own_eqs`, G2 gold `eqs`, and G1 prompted CoT (71.2 / 84.2 / 91.7).

## Pre-stated criteria (written before any run)
Accuracy is the mean over 3 seeds.
- **W1 (noise explains part of G3's drop):** at 2 or more of the 3 sizes, `v_eqs` beats G3 `own_eqs` by at least
  5.0 points.
- **W2 (the words that matter sit next to the equations):** at 2 or more sizes, `v_lines` is within 3.0 points of
  `v_nl`, with median reasoning tokens at most 70 % of `v_nl`'s.
- **W3 (the filter does not hurt):** at every size, `v_nl` is within 3.0 points of G3 `own_nl` (57.3 / 82.9 / 90.6).
- Reported either way:
  - accuracy against tokens and bits for all arms, with G1 to G3, on one frontier;
  - kept-item counts and the reasons items were dropped.

## Expected
- W3 PASS.
- W1 uncertain: verification removes a quarter of the items, and the false equations may be too few to matter.
- W2 likely PASS at 3B and 7B. That would place the cost of compression in the words around each equation, not in
  the arithmetic.

## Compute
One 48 GB GPU, 27 LoRA runs (1.5B to 7B) with evaluation; the generations are reused. About 10 to 14 hours. It runs
on the strong tier because it fine-tunes 1.5B to 7B LLMs and runs for more than 6 hours.
