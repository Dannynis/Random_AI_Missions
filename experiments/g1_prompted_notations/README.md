# G1: prompted reasoning notations, rate-accuracy frontier across model size

First experiment of line G (compressed reasoning language). Prior work and the gap are in
`reports/2026-12-27-g0-reasoning-compression-survey`.

## Question
With prompting only, how far down the reasoning-token axis can open instruction models go on maths, logic and
multi-hop questions before accuracy drops, and how does the best attainable point move with model size? Does a
notation (symbols, a domain language) do better than simply asking for brevity?

## Protocol
- **Models:** Qwen2.5-Instruct 1.5B, 3B, 7B, 14B (bf16). Qwen3 is left for a later run: the installed model library
  predates it.
- **Data:** GSM8K test (1,319), ProntoQA (the 5-hop dev set used by Logic-LM, 500), StrategyQA (the test split of the
  public copy with answers). StrategyQA is closed-book, so it mixes recall with multi-hop composition; it is reported
  but carries no criterion.
- **Arms** (one worked exemplar per task, the same problem in every arm, rewritten in that arm's style):
  - `direct`: answer only, no reasoning.
  - `cot`: step-by-step explanation.
  - `concise`: "be concise" chain of thought.
  - `cod`: Chain of Draft, at most 5 words per step.
  - `eqs`: symbols only (variables, numbers, operators, logical symbols, arrows), no words.
  - `domain`: a task notation: `name = expression = value` lines for maths, `premises ⊢ conclusion` first-order
    logic for ProntoQA, `(entity, relation, value) →` triple chains for StrategyQA.
  - `budget`: `eqs` with an explicit reasoning budget of 25 % of that model's median CoT length on that task.
- **Decoding:** greedy on every item, plus 3 sampled runs (T = 0.7, seeds 0 to 2) on a fixed 300-item subset per task
  for `cot`, `concise`, `eqs` and `domain`.
- **Measurements per item:** correct or not; reasoning tokens (generated tokens before the `Answer:` line); reasoning
  bits, the sum of −log2 p(token) over the reasoning tokens under the generating model's raw distribution (a
  teacher-forced pass); whether the answer line was produced.
- **Statistics:** accuracy with a 95 % bootstrap CI over items; paired item-level accuracy difference against `cot`
  with a bootstrap CI; the sampled seeds give the run-to-run spread.

## Pre-stated criteria (written before any full run)
Let a *compressed point* be a notation arm (`eqs`, `domain`, `budget`) whose median reasoning tokens are at most 40 % of
`cot`'s on the same model and task.
- **N1 (notation compresses at little cost):** on GSM8K, for at least 2 of the 4 sizes, some compressed point has
  greedy accuracy ≥ `cot` − 2.0 points (point estimate), and its mean over the 3 sampled seeds is also within 2.0
  points of `cot`'s sampled mean.
- **N2 (notation beats brevity):** at each size where N1 holds, that compressed point uses fewer median reasoning
  tokens than `concise` and is not less accurate beyond the paired CI (the CI of its accuracy minus `concise`'s
  accuracy includes or exceeds 0). If N1 holds but N2 fails, the gain is brevity, not notation.
- **N3 (size dependence):** at 40 % of CoT tokens, the best notation's GSM8K accuracy gap to `cot` is smaller at 14B than
  at 1.5B by at least 5 points.
- **Reported either way:** the same readouts on ProntoQA (where the survey predicts that logic compresses well) and
  StrategyQA; the bits-saved to tokens-saved ratio of every arm (a ratio below 1 means denser tokens rather than
  less information); format compliance and truncation rates.
- **If N1 fails at every size,** prompted notation is dropped as an arm and G2 (fine-tuning on notation-rewritten
  traces) is built next, starting at the smallest size.

## Expected (from the survey)
N1 PASS at 7B and 14B and FAIL at 1.5B (Sketch-of-Thought keeps 14B within about 1 point at 40 % of the tokens; Chain of
Draft loses 8 to 18 points at 1.5 to 3B). N2 uncertain. N3 likely PASS.

## Tiny test (2026-12-27, 6 items per task, 1.5B, output capped at 160 tokens)
Every arm ran end to end, including answer parsing, reasoning-token counts, bits and collection. Answer parsing was
right on all three tasks, and every arm except `cot` produced its answer line. The 160-token cap of the tiny test
truncated `cot` on ProntoQA. The full run allows 640 tokens. Each model is now loaded once per job (a `sweep`
subcommand runs every shard in one process), and finished shards are still skipped on resume.

## Compute
Inference only. 14B, then 7B, in bf16 on one 48 GB GPU (qualifies for the strong GPUs by model size). 1.5B and 3B on
two 11 GB GPUs, which do not support bf16, so they run in fp16. The item order is fixed by seed, so the three jobs
cover the same items, and their shards are merged for the report.

## Files
- `g1_bench.py`: data, generation with bits, collection.
- `run.sh [tiny] [sizes]`: resumable driver. Output: `out/metrics.json`, `out/summary.md`.
