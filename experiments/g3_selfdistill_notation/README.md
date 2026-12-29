# G3: self-distilled notation (line G, follow-up 2)

## Hypothesis
G2 showed that, at equal data, fine-tuning on bare equations is as accurate as fine-tuning on word rationales and
uses about 36 % of the reasoning tokens. But both arms ended 18 to 21 points below the same base model prompted with
chain of thought (CoT), because GSM8K's short human rationales are worse than what the model already writes. G3 swaps
the gold data for the model's **own** correct CoT. If the drop came from the data, training on the model's own CoT
should keep its prompted accuracy, and the equation-only version of the same traces should then be a compact
reasoning language at little cost against the model's own best reasoning.

## Prior work (checked 2026-12-29)
- Self-Training Elicits Concise Reasoning (Munkhbat et al., 2502.20122, Findings of ACL 2025): fine-tunes on the
  model's own shortest correct samples (best-of-N plus few-shot conditioning), about 30 % shorter outputs at roughly
  equal accuracy on GSM8K and MATH. The output stays in words; no notation.
- C3oT (2412.11664): a stronger model compresses CoT, then the student is trained on long and short versions.
  Compressed prose, not a notation.
- TokenSkip (2502.12067): prunes low-importance tokens from the model's own CoT; 9.3 points lost at 3B at half the
  tokens.
- Rejection-sampling fine-tuning (RFT, STaR) trains on the model's own correct samples to improve accuracy, without
  compression.
- Nobody reduces the model's own correct CoT to its arithmetic skeleton and compares it with the same traces in words,
  across sizes, with bits.

## Protocol
- **Data:** the 7378 GSM8K training questions of G2. Each base model (Qwen2.5-Instruct 1.5B, 3B, 7B) answers every
  question once, greedy, with G1's CoT prompt (one worked exemplar), up to 400 new tokens. Kept: correct, formatted, not
  truncated, and at least one arithmetic equation extracted. Arms on the same kept items:
  - `own_nl`: the model's own reasoning text, then `Answer: N`.
  - `own_eqs`: only the equations `lhs=value` found in that text (LaTeX and units stripped, in order, de-duplicated),
    one per line, then `Answer: N`.
- **Training and evaluation:** G2's code and recipe unchanged (LoRA rank 16 on all projections, 2 epochs, batch 16,
  lr 2e-4 cosine; greedy on the 1319 test items with a neutral system prompt and no exemplar; reasoning tokens and
  bits). Seeds 0, 1, 2.
- **Baselines:** G1 prompted CoT and prompted notations on the same base models (greedy); G2 `nl`, `eqs` and `direct`
  SFT on gold data.
- **Data diagnostics reported:** generation accuracy, items kept, equations per item, how often the last equation's
  value is the answer.

## Pre-stated criteria (written before any full run)
Accuracy is the mean over 3 seeds. Sizes: 1.5B, 3B, 7B.
- **U1 (the data caused G2's drop):** at 2 or more sizes, `own_nl` SFT is within 3.0 points of prompted CoT (G1, greedy).
- **U2 (a self-distilled notation is nearly free):** at 2 or more sizes, `own_eqs` SFT is within 3.0 points of
  prompted CoT, with median reasoning tokens at most 40 % of prompted CoT's.
- **U3 (own beats gold for the notation):** at every size, `own_eqs` beats G2's gold `eqs` SFT by at least 5 points.
- Reported either way: `own_eqs` − `own_nl`, tokens and bits ratios, the per-seed spread, data diagnostics.

## Expected
U1 PASS at 3B and 7B (self-distillation should roughly keep accuracy), U3 PASS, U2 uncertain: the model's own CoT may
carry checks and restatements that matter more than G2's gold words did.

## Compute
One 48 GB GPU, 1.5B to 7B in one job: three greedy passes over 7378 questions, then 18 LoRA runs with evaluation.
About 10 to 14 hours (G2's 27 runs took 9.4 h). Strong tier because it fine-tunes 1.5B to 7B LLMs and runs over 6 hours.
