# G5: budgeted model-written shorthand (line G, follow-up 4)

## Hypothesis
G4 trained each model on its own verified chain of thought (CoT) in three rule-built views. At 7B: full words 91.0 %
at 185 tokens, equation sentences 84.6 % at 139, bare equations 75.1 % at 29. Prompting the base model to "be
concise" (G1) gives 83.5 % at 62 tokens and beats every rule-built view. G5 asks whether a compact text that a
**model chooses** under a hard budget keeps more than a rule-built cut at the same length, and so fills the gap between
29 and 62 tokens.

## Prior work (checked 2026-12-31)
- C3oT (Kang et al., 2412.11664): a GPT-4 compressor condenses CoT, and the student is trained on both the long and
  the compressed versions. It halves CoT length on GSM8K with little loss.
- TokenSkip (2502.12067): controllable token-level pruning by importance. About 40 % fewer tokens on GSM8K, under
  0.4 points lost.
- CoT-Valve (2502.09601): one model tunable along a length direction.
- CtrlCoT (2601.20467): a budget-controlled reasoner. 55.7 % fewer tokens at 14B with negligible loss.
- Extra-CoT (2602.08324): moderate compression (50 to 60 % of tokens kept) works; extreme compression degrades
  sharply.
- G5 is not a new compression method. It is a controlled comparison inside line G's frontier: on the same verified
  items, at 3 sizes, a model-written shorthand at 40 % and 20 % of the characters (the extreme regime) is compared with
  G4's rule-built cuts, G2's gold equations and G1's prompting, in tokens and bits.

## Protocol
- **Sources:** G4's verified own traces for each size: correct, every extracted equation true, and the last equation
  equal to the answer. There are 2911 / 3147 / 4548 items at 1.5B / 3B / 7B.
- **Rewriter:** Qwen2.5-7B-Instruct, the same for all sizes. One worked example, at temperature 0.7.
  - For each trace and budget (40 % and 20 % of the reasoning's characters, at least 24), it writes a greedy
    shorthand plus 4 samples.
  - A candidate is accepted if it fits the budget, its last number equals the answer, it has no answer line, and it
    contains every intermediate result (the right-hand side of every verified equation) of the source trace.
  - The greedy rewrite is kept if accepted, else the first accepted sample. Items are kept only if both budgets have
    an accepted rewrite.
  - Design change after the first tiny test, before any full run: picking the *shortest* answer-correct candidate,
    without the intermediate-result check, collapsed both budgets to near answer-only text (about 10 % of the
    characters, steps dropped). The check and the greedy preference fix that.
- **Arms on the same kept items:**
  - `s_nl`: the trace unchanged;
  - `sh40`: the shorthand at no more than 40 % of the characters;
  - `sh20`: the shorthand at no more than 20 % of the characters.
- **Training and evaluation:** G2's code and recipe, unchanged.
  - LoRA rank 16, 2 epochs, batch 16, lr 2e-4 cosine.
  - Greedy decoding on the 1319 GSM8K test items, neutral system prompt, no exemplar.
  - Qwen2.5-Instruct 1.5B, 3B and 7B; seeds 0, 1, 2.
- **Baselines:**
  - G4 `v_nl` / `v_lines` / `v_eqs`: 55.2 / 49.2 / 44.2 at 1.5B, 84.0 / 73.1 / 61.5 at 3B, 91.0 / 84.6 / 75.1 at 7B;
  - G1 prompted concise: 59.9 / 70.8 / 83.5 at 67 / 62 / 62 tokens;
  - G1 prompted CoT: 71.2 / 84.2 / 91.7.

## Pre-stated criteria (written before any run)
Accuracy is the mean over 3 seeds. Tokens are median reasoning tokens.
- **S1 (a moderate shorthand is nearly free):** at 2 or more of the 3 sizes, `sh40` is within 3.0 points of `s_nl`,
  with median tokens at most 50 % of `s_nl`'s.
- **S2 (a chosen extreme shorthand beats a rule-built one):** at 2 or more sizes, `sh20` beats G4 `v_eqs` by at least
  5.0 points, with median tokens at most twice `v_eqs`'s.
- **S3 (training beats prompting on the frontier):** at both 3B and 7B, `sh40` or `sh20` is at least as accurate as G1
  prompted concise, with no more median tokens.
- Reported either way:
  - acceptance rates per budget (greedy and best of 5) and why candidates were rejected;
  - one frontier figure with G1 to G5.

## Expected
- S1 likely PASS at 3B and 7B, as C3oT and TokenSkip report at about 50 %.
- S2 and S3 are uncertain. Extra-CoT reports sharp degradation at extreme ratios.

## Compute
- One 48 GB GPU.
- About 21k rewrites with a 7B LLM, then 27 LoRA runs of 1.5B to 7B LLMs with evaluation.
- Total about 12 to 16 hours.
- It qualifies for the strong tier: it runs and fine-tunes 1.5B to 7B LLMs, for more than 6 hours.
