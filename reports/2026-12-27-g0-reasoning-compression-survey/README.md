# G0: How far can LLM reasoning be compressed? A literature survey

Date: 2026-12-27
Research line: G (compressed reasoning language)

## 0. Scope and method

The question: if a language model reasons in its own notation (symbolic or logical notation, a trained shorthand, a learned discrete code, or continuous vectors) instead of natural-language chain of thought (CoT), how many reasoning tokens (and bits) can it drop before accuracy falls, and how does that depend on model size?

This survey covers 2023 to December 2026, plus Program-of-Thoughts (2022) as a baseline reference. Every paper listed was checked by opening its arXiv abstract page. Where the numbers below come from the full text (arXiv HTML), this is marked **[full text]**. All other numbers come from the abstract. Many abstracts give no numbers, and in those cases the tables say "not in abstract" rather than guess. All seed papers were found and verified. No seed paper had to be dropped.

Terms used:
- **Token ratio** = reasoning tokens of the method divided by the reasoning tokens of the CoT baseline in the same paper (lower means more compression).
- **Δacc** = accuracy of the method minus CoT accuracy, in percentage points (pp), unless the paper reports a relative change. Relative changes are marked "rel."
- "Latent" or "continuous" token = one forward step whose output is a vector fed back to the model rather than a sampled vocabulary token.

Verified papers: 57 (listed in Section 9).

---

## 1. Prompted compression: concise styles and notations (no training)

| Paper | Method | Models | Compression vs CoT | Accuracy cost | Open |
|---|---|---|---|---|---|
| Renze & Guven, *Benefits of a Concise CoT* (2024, [2401.05618](https://arxiv.org/abs/2401.05618)) | "Be concise" CoT prompt | GPT-3.5, GPT-4 | −48.7% response length | Negligible overall. On maths, GPT-3.5 lost 27.69% | MCQA only, two closed models, no size sweep |
| Xu et al., *Chain of Draft* (2025, [2502.18600](https://arxiv.org/abs/2502.18600)) | Few-shot "draft" notes of ≤5 words per step | GPT-4o, Claude 3.5 Sonnet, Qwen2.5-1.5B/3B, Llama3.2-3B, Zoom-SLM-2.3B | GSM8K few-shot: GPT-4o 205→44 tokens (21%) **[full text]** | GPT-4o 95.4→91.1. Zero-shot Claude 90.4→65.5. Qwen2.5-3B 59.1→43.1 **[full text]** | Degrades badly zero-shot and on small models. The authors suggest fine-tuning on CoD data but do not try it |
| Aytes et al., *Sketch-of-Thought* (2025, [2503.05179](https://arxiv.org/abs/2503.05179)) | Three sketch styles (Conceptual Chaining, Chunked Symbolism, Expert Lexicons), routed per query by a 67M DistilBERT router | Qwen2.5-7B/14B/32B, Llama3.1-8B, Llama3.2-11B, GPT-4o, Claude 3.5 | Up to −84% over 18 datasets. GSM8K Qwen2.5-14B: 215→87 tokens (40%) **[full text]** | GSM8K 14B: 93.56→92.89. 7B: 87.11→84.22. 32B: 94.89→95.78 **[full text]** | Nothing below 7B. Tokens only, no bits. Gains on multi-hop are claimed in the abstract |
| Han et al., *Token-Budget-Aware LLM Reasoning* (TALE, 2024, [2412.18547](https://arxiv.org/abs/2412.18547)) | Token budget in the prompt, estimated per problem | Not in abstract | Not in abstract | "Slight" drop | How much compression a budget buys depends strongly on the chosen budget |
| Lee, Che & Peng, *Token Complexity* (2025, [2503.01141](https://arxiv.org/abs/2503.01141)) | Many compression prompts ("use 10 words or less", "remove punctuation"). Defines per-question *token complexity* and derives limits on the accuracy-compression trade-off | Not in abstract | Varies by prompt | One universal length-accuracy curve with sharp per-question thresholds | Prompted methods are "far from" the derived limits. The closest prior framing to this lab's rate-accuracy frontier |
| *Dual-Density Inference* (Denser, 2025, [2512.15358](https://arxiv.org/abs/2512.15358)) | Dense, symbol-heavy reasoning, then a readable answer | Not in abstract | Up to −62% | Preserved or improved (abstract) | Models and sizes not in abstract |
| *CROP* (2026, [2604.14214](https://arxiv.org/abs/2604.14214)) | Automatic prompt optimisation with a length penalty | Not in abstract | −80.6% (GSM8K, LogiQA, BBH) | "Nominal" decline | Searches over prompt space. Does not ask what notation emerges |
| *CLSR / LLM-developed languages* (2026, [2606.29354](https://arxiv.org/abs/2606.29354)) | Agents evolve compact symbolic protocols ("Language Symbolism Frameworks"), selected by a router | Not in abstract | 3–6× fewer generated tokens | Maintained (abstract) | Gives an information-theoretic lower bound on token cost. Multi-agent setting |
| *Activation-Steered Compression* (2025, [2507.04742](https://arxiv.org/abs/2507.04742)) | Steering vector built from 100 verbose/concise pairs. Inference time only | 7B, 8B, 32B | Up to −67.43% (MATH500, GSM8K) | Maintained (abstract) | Not a prompt but also training-free. No small models |

The pattern: prompted brevity works well on large models with few-shot examples and fails on small models or zero-shot. The Chain of Draft paper shows this most clearly. Its Qwen2.5-1.5B/3B and Llama3.2-3B results lose 8–18 pp at 17–53% of CoT tokens. On GSM8K at 7–32B, Sketch-of-Thought's "Chunked Symbolism" (equations and variables, no prose) keeps accuracy within about 3 pp at roughly 40% of CoT tokens, while CoD prompts in the same paper lose 25–28 pp. So the choice of notation matters, not only its length.

## 2. Symbolic and formal reasoning formats

These papers aim at faithfulness or accuracy, not compression. They matter here because a formal notation (Python, first-order logic, a solver language) is the most obvious "own reasoning language". None of them reports token counts against CoT.

| Paper | Method | Models | Compression | Accuracy | Open |
|---|---|---|---|---|---|
| Chen et al., *Program of Thoughts* (2022/TMLR 2023, [2211.12588](https://arxiv.org/abs/2211.12588)) | Reasoning written as a program, executed externally | Mainly Codex | Not reported | About +12% average over CoT on maths and finance QA | Offloads computation to an interpreter, so it does not compare like for like with in-model reasoning |
| Lyu et al., *Faithful CoT* (2023, [2301.13379](https://arxiv.org/abs/2301.13379)) | Natural language translated to a symbolic chain, then a deterministic solver | Codex, GPT-4 | Not reported | Beats CoT on 9 of 10 benchmarks. Relative gains: maths +6.3%, planning +3.4%, multi-hop QA +5.5%, relational inference +21.4% | Covers maths, multi-hop and logic in one paper but measures no lengths |
| Pan et al., *Logic-LM* (2023, [2305.12295](https://arxiv.org/abs/2305.12295)) | LLM formalises, symbolic solver infers, solver errors drive self-refinement | Not in abstract | Not reported | +39.2% over standard prompting and +18.4% over CoT on average (ProofWriter, PrOntoQA, FOLIO, LogicalDeduction, AR-LSAT) | External solver |
| Xu et al., *SymbCoT* (2024, [2405.18357](https://arxiv.org/abs/2405.18357)) | Fully in-LLM: translate to FOL or constraint form, plan, verify | Not in abstract | Not reported | Consistently above CoT on 5 datasets | No length data. Shows that a symbolic language can be used inside the model without a solver |
| Sprague et al., *To CoT or not to CoT?* (2024, [2409.12183](https://arxiv.org/abs/2409.12183)) | Meta-analysis of 100+ papers and evaluation of 14 models on 20 datasets | 14 models | n/a | CoT helps mainly on maths and symbolic tasks. On MMLU it helps only when an "=" is present | Suggests that the useful part of CoT is symbolic execution, which a notation could carry more cheaply |

## 3. Trained compression of text reasoning (SFT on shortened traces, token skipping, vocabulary)

| Paper | Method | Models | Compression vs CoT | Accuracy cost | Open |
|---|---|---|---|---|---|
| Xia et al., *TokenSkip* (2025, [2502.12067](https://arxiv.org/abs/2502.12067)) | SFT on CoT with low-importance tokens removed, at a controllable ratio | Qwen2.5-3B/7B/14B, Llama3.1-8B | GSM8K ratio 0.5: about 50% of tokens **[full text]** | At 0.5: 3B −9.3, 7B −5.4, 14B −1.7, Llama-8B −8.0 pp **[full text]** | The clearest size trend in the literature: larger models tolerate compression better. The output is broken English, not a designed notation |
| Munkhbat et al., *Self-Training Elicits Concise Reasoning* (2025, [2502.20122](https://arxiv.org/abs/2502.20122)) | SFT on the model's own shortest correct traces (best-of-N, few-shot) | 5 model families | About −30% (GSM8K, MATH) | Average accuracy kept | Stays close to natural language |
| Ma et al., *CoT-Valve* (2025, [2502.09601](https://arxiv.org/abs/2502.09601)) | A parameter-space direction controls CoT length, with progressive compression | QwQ-32B-Preview | GSM8K 741→225 (30%). AIME 6827→4629 | GSM8K 95.07→94.92. AIME one more wrong answer | One large model only |
| *TokenSqueeze* (2025, [2511.13223](https://arxiv.org/abs/2511.13223)) | Self-generated data matched to difficulty, then distribution-aligned rewriting | R1-Distill-Qwen-7B | −50% (MATH500) | Preserved (abstract) | Long-CoT models only |
| *Step entropy* (2025, [2508.03346](https://arxiv.org/abs/2508.03346)) | Prune low-entropy steps, insert [SKIP] tokens, SFT then GRPO | R1-Distill 7B/14B, Qwen3-8B | 80% of low-entropy steps prunable | "Minor" | Contested by the next row |
| *Demystifying entropy-based selection* (2026, [2607.28707](https://arxiv.org/abs/2607.28707)) | Re-test of entropy pruning, token-level selection, activation patching | Not in abstract | n/a | Entropy step selection is no better than random. Task information is spread across the whole chain | A warning against heuristic "importance" scores |
| *ConMax* (2026, [2601.04973](https://arxiv.org/abs/2601.04973)) | RL compressor rewarded by a frozen reasoner's answer and thinking confidence | Not in abstract | −43% vs strong baselines | −0.7% | Search snippets claim a size trend (3B–14B), but the abstract does not state it, so it is unverified here |
| *Extra-CoT* (2026, [2602.08324](https://arxiv.org/abs/2602.08324)) | Trained compressor, mixed-ratio SFT, then hierarchical-ratio RL (CHRPO) | Qwen3-1.7B | >73% reduction on MATH-500 | +0.6% | Strong result at a small size, but on long-CoT traces |
| *Shorthand for Thought* (2026, [2604.26355](https://arxiv.org/abs/2604.26355)) | BPE "supertokens" merged from the model's own traces, light SFT | 3 families, up to R1-Distill-Llama-70B | Only −8.1% | Equivalent or inconclusive in 13 of 15 cells. 70B degraded on 2 cells | Saving comes from vocabulary, not from a new way of reasoning. A lower bound for "free" lossless compression |
| *Reasoning in Fewer Tokens* (2026, [2611.27326](https://arxiv.org/abs/2611.27326)) | BPE-learned Private-Use-Area tokens, reversible 1:1 code, self-distillation | Llama-3.1-8B, Qwen2.5-14B/32B | −14.7% total. Up to −27.1% of reasoning | −1.6 pp average | Lossless re-encoding gives about 15–27%. Bigger gains need a lossy notation |
| Feng et al., *LightThinker* (2025, [2502.15589](https://arxiv.org/abs/2502.15589)) | Learn to compress finished thought steps into gist tokens, then drop the text from the KV cache | 2 models (not in abstract) | Reduces context and memory rather than generated tokens | "Competitive" | Saves memory, not decoding length |

C3oT, Kimi k1.5 "long2short", DAST and AdaptThink were not opened during this survey and are not cited for any claim.

## 4. RL with length penalties (efficient long reasoning)

These methods mostly start from long-CoT reasoning models (R1-distills, QwQ). The baseline is thousands of tokens, so percentages are not comparable to GSM8K CoT of about 200 tokens.

| Paper | Method | Models | Compression | Accuracy cost | Open |
|---|---|---|---|---|---|
| Aggarwal & Welleck, *L1 / LCPO* (2025, [2503.04697](https://arxiv.org/abs/2503.04697)) | RL toward a length given in the prompt plus correctness | 1.5B ("L1") | User-controlled. "Short reasoning models" reach non-reasoning lengths | 1.5B L1 beats GPT-4o at equal length (abstract) | Length is controlled, the language is not |
| Luo et al., *O1-Pruner* (2025, [2501.12570](https://arxiv.org/abs/2501.12570)) | Pre-sample a baseline, then RL toward shorter outputs under an accuracy constraint | Not in abstract | Not in abstract | Accuracy higher (abstract) | |
| Arora & Zanette, *Training LMs to Reason Efficiently* (2025, [2502.04463](https://arxiv.org/abs/2502.04463)) | RL with a length term controlled by one coefficient, giving a family of models | 2 open reasoning models | Not in abstract | "Most of the accuracy" kept | |
| Hou et al., *ThinkPrune* (2025, [2504.01296](https://arxiv.org/abs/2504.01296)) | RL with a hard token cap, tightened over rounds | R1-Distill-Qwen-1.5B | AIME24: about half the length | −2% | |
| Yi et al., *ShorterBetter* (2025, [2504.21370](https://arxiv.org/abs/2504.21370)) | Reward toward the shortest correct sample ("sample optimal length") | R1-Distill-Qwen-1.5B/7B | −50% to −80% | Maintained | |
| Fatemi et al., *Concise Reasoning via RL* (2025, [2504.05185](https://arxiv.org/abs/2504.05185)) | Second short RL phase on a few solvable problems | Not in abstract | "Significant" | Preserved or improved | Argues that PPO/GRPO lengthen outputs on wrong answers |
| *SWAP stepwise penalisation* (2026, [2603.00296](https://arxiv.org/abs/2603.00296)) | Per-step penalty weighted by on-policy importance | Not in abstract | −56.3% average length | +4.2% rel. | |

Surveys: Sui et al., *Stop Overthinking* (2025, [2503.16419](https://arxiv.org/abs/2503.16419)), and Feng et al., *Efficient Reasoning Models: A Survey* (2025, [2504.10903](https://arxiv.org/abs/2504.10903)). Both group methods into model-based (shorter or smaller), output-based, and prompt-based approaches. Neither frames the problem as a notation or language, and neither measures bits.

Length-penalty RL gives 50–80% savings on long-CoT models at a few points of accuracy or less. But the savings come mostly from removing redundant self-verification ("overthinking"), not from a denser language. The output stays English. Whether a length penalty on a short, already-efficient CoT (about 200 tokens on GSM8K) drives the model toward a new notation is untested. Section 7 suggests it may instead drive it toward illegible text.

## 5. Latent and continuous reasoning (the token lower bound)

| Paper | Method | Models | Compression | Accuracy | Open |
|---|---|---|---|---|---|
| Deng et al., *Implicit CoT via Knowledge Distillation* (2023, [2311.01460](https://arxiv.org/abs/2311.01460)) | Teacher's CoT hidden states distilled into the student's layers ("vertical" reasoning) | Not in abstract | 0 reasoning tokens | Solves multi-digit multiplication and grade-school maths that no-CoT could not | |
| Deng, Choi & Shieber, *Stepwise Internalization* (2024, [2405.14838](https://arxiv.org/abs/2405.14838)) | Remove CoT tokens step by step during fine-tuning | GPT-2 Small, Mistral-7B | 0 reasoning tokens | 9×9 multiplication 99% (GPT-2). GSM8K >50% (Mistral-7B) | Below CoT on GSM8K |
| Goyal et al., *Pause tokens* (2023, [2310.02226](https://arxiv.org/abs/2310.02226)) | Learnable pause tokens. Needs pretraining and fine-tuning with delays | 130M, 1B | n/a (adds compute without content) | 1B: SQuAD +18 EM, CSQA +8, GSM8K +1 | Content-free tokens help little on maths |
| Pfau, Merrill & Bowman, *Let's Think Dot by Dot* (2024, [2404.15758](https://arxiv.org/abs/2404.15758)) | Filler tokens replace CoT | Small transformers | Content-free | Solve two algorithmic tasks unsolvable without intermediate tokens, but only with dense, specific supervision | Theory (quantifier depth) on when filler is enough. Flags hidden computation |
| Zelikman et al., *Quiet-STaR* (2024, [2403.09629](https://arxiv.org/abs/2403.09629)) | Learned per-token rationales during continued pretraining | Not in abstract | Adds tokens | Zero-shot GSM8K 5.9→10.9, CSQA 36.3→47.2 | Internal thought, not compression |
| Hao et al., *Coconut* (2024, [2412.06769](https://arxiv.org/abs/2412.06769)) | Last hidden state fed back as the next input. Curriculum replaces CoT steps with continuous thoughts | GPT-2 (Llama 3.2-3B and Llama 3-8B in the appendix) | GSM8K 25.0→8.2 tokens (33%) **[full text]** | GSM8K 42.9→34.1. ProsQA 77.5→97.0 (beats CoT on search-heavy logic) **[full text]** | Below CoT on arithmetic. Small base model |
| Zhu et al., *Reasoning by Superposition* (2025, [2505.12514](https://arxiv.org/abs/2505.12514)) | Theory: a 2-layer transformer with D continuous steps solves graph reachability, versus O(n²) discrete steps | Theory plus small experiments | D steps vs O(n²) | n/a | Explains the gains on search tasks, not on arithmetic |
| Cheng & Van Durme, *Compressed CoT* (2024, [2412.13171](https://arxiv.org/abs/2412.13171)) | Variable-length continuous "contemplation tokens" that compress the gold chain | Llama2-7B-chat + LoRA | 10× (r=0.10) and 20× (r=0.05) | GSM8K: CoT 31.5, CCoT-10× 17.9, CCoT-20× 15.1, none 8.9 **[full text]** | Large accuracy loss at high compression on a weak base |
| Shen et al., *CODI* (2025, [2502.21074](https://arxiv.org/abs/2502.21074)) | Self-distillation: the student's continuous CoT matches the teacher's hidden state at one token | GPT-2, Llama-3.2-1B | 3.1× (6 latents vs 20.3-token equation CoT). 8.2× vs NL CoT | GPT-2: 43.7 (99% of CoT-SFT). Llama-1B: 51.9 (90% of CoT-SFT) **[full text]** | GSM8K-Aug equation-style CoT only |
| Xu et al., *SoftCoT* (2025, [2502.12134](https://arxiv.org/abs/2502.12134)) | A frozen assistant model emits soft thoughts that are projected into a frozen LLM | Not in abstract | Not in abstract | Better on 5 benchmarks | |
| Zhang et al., *Soft Thinking* (2025, [2505.15778](https://arxiv.org/abs/2505.15778)) | Training-free: probability-weighted embedding mixtures as inputs | Not in abstract | Up to −22.4% | Up to +2.48 pass@1 | Modest compression |
| Shen et al., *Heima* (2025, [2501.19201](https://arxiv.org/abs/2501.19201)) | Each CoT stage condensed into one "thinking token". Separate interpreter decodes it back | Multimodal LLMs | Not in abstract | Maintained or improved | Contains an information-theoretic analysis of the loss |
| Tan et al., *CoLaR* (2025, [2505.16552](https://arxiv.org/abs/2505.16552)) | Predict merged embeddings of k consecutive tokens (k chosen at inference), then RL | Not in abstract | −53.3% (and −82.8% after RL on harder tasks) | −4.8% vs CoT. +14.1% vs latent baselines at equal compression | Compression factor is a knob, so it gives a frontier directly |
| *Selective Latent Thinking* (2026, [2605.25745](https://arxiv.org/abs/2605.25745)) | Gate decides which spans go latent and which stay explicit. RL | Qwen3-4B, Llama-3.2-1B | Llama-1B: −58.4% explicit length | −2.8 pp vs CoT. Compressing arbitrary spans: 54.7→17.3 on GSM-Hard. Keeping numbers explicit: 51.8 | Numbers are the incompressible part |
| *Latent reasoning under weak vs strong supervision* (2026, [2602.22441](https://arxiv.org/abs/2602.22441)) | Analysis | Not in abstract | n/a | "Pervasive shortcut behaviour". No faithful BFS | Accuracy claims for latent methods need shortcut controls |
| Dilgren & Wiegreffe, *Are Latent Reasoning Models Easily Interpretable?* (2026, [2604.04902](https://arxiv.org/abs/2604.04902)) | Ablate and decode latent tokens | 2 latent reasoning models (LRMs), logic data | n/a | Latents often unnecessary on logic sets. When needed, gold traces decodable for 65–93% of correct cases | Same caution as the previous row |

### 5b. Learned discrete codes (between text and continuous)

| Paper | Method | Models | Compression | Accuracy | Open |
|---|---|---|---|---|---|
| Su et al., *Token Assorted* (2025, [2502.03275](https://arxiv.org/abs/2502.03275)) | VQ-VAE turns each 16-token chunk of early CoT into 1 code (codebook 1024 for maths). Random text/latent mixing during SFT | Llama-3.2-1B/3B, Llama-3.1-8B. GPT-2 for logic | GSM8K response: 190→181 (1B), 210→194 (8B). Only the prefix is coded **[full text]** | GSM8K +6.0 (1B), +4.0 (8B). ProsQA 77.5→96.2 at 49→11 tokens **[full text]** | Large compression on synthetic logic, small on maths. No length penalty |
| *Latent-R1* (Dec 2026, [2612.31836](https://arxiv.org/abs/2612.31836)) | Free switching between text and discrete latent codes. RL with one cost term counting text and latent tokens equally | 3 scales (not in abstract) | Not in abstract | "Consistent improvements in cost-effectiveness" | The closest existing work to the lab's "learned discrete code + length penalty" arm. Too new to judge, numbers not in abstract |

Latent methods reach the smallest token counts (0–8 tokens on GSM8K-Aug). On arithmetic, every method except CODI stays well below CoT, and CODI is shown only on short equation-style CoT at 1B or smaller. On graph or search-style logic (ProsQA), latent and coded reasoning beat CoT at a fraction of the tokens. Two 2026 analyses warn that some of these gains are shortcuts. Per-token information is not comparable: one continuous thought is a d-dimensional float vector, not log2(|V|) bits. A token count alone therefore understates how much the latent channel carries.

## 6. Bits rather than tokens

No paper found reports the information content of reasoning (for example, the summed −log2 p of reasoning tokens under the model, or under a fixed reference model) alongside accuracy for several notations. The nearest work:
- *Token Complexity* ([2503.01141](https://arxiv.org/abs/2503.01141)) uses a rate-distortion-style bound but counts tokens.
- *CLSR* ([2606.29354](https://arxiv.org/abs/2606.29354)) gives an information-theoretic lower bound on token cost.
- *Heima* ([2501.19201](https://arxiv.org/abs/2501.19201)) analyses the information lost in compression.
- Roger & Greenblatt ([2310.18512](https://arxiv.org/abs/2310.18512)) measure encoded-reasoning capacity in bits per KB of text after paraphrasing (≤3 bits/KB).
- The step-entropy papers ([2508.03346](https://arxiv.org/abs/2508.03346), [2607.28707](https://arxiv.org/abs/2607.28707)) use entropy to choose what to prune, not to measure the rate.

This matters because a notation can cut tokens while raising per-token surprisal. Supertoken and BPE-code papers make this point implicitly: a lossless re-encoding saves 8–27% of tokens with no change in information.

## 7. Encoded, steganographic and illegible reasoning; monitorability

| Paper | Finding | Relevance |
|---|---|---|
| Roger & Greenblatt, *Preventing LMs from Hiding Their Reasoning* (2023, [2310.18512](https://arxiv.org/abs/2310.18512)) | Models can be trained to use encoded reasoning. Paraphrasing limits even strong schemes to ≤3 bits/KB | Method for measuring a hidden channel in bits |
| Skaf et al., *Steganographic CoT under process supervision* (2025, [2506.01926](https://arxiv.org/abs/2506.01926)) | Penalising strings in CoT makes models substitute other strings and generalise an encoding to held-out strings | Penalties on CoT surface form produce encodings |
| Jose, *Reasoning Models Sometimes Output Illegible CoTs* (2025, [2510.27338](https://arxiv.org/abs/2510.27338)) | 14 RL-trained models (except Claude) produce illegible CoT. Keeping only the legible part costs 53% accuracy. Illegibility rises with question difficulty | Outcome RL alone already produces non-English reasoning. A length penalty may speed this up |
| Schulz, Fülle & Fruengel, *Learning Steganography Is Easy, Steganographic Reasoning Is Hard* (2026, [2609.39838](https://arxiv.org/abs/2609.39838)) | Encoded (illegible, unconcealed) reasoning is learned under RL, in-context learning and SFT. Concealed steganographic reasoning needs at least 6.4× more SFT and is often not learned | Encoded reasoning, the category a compressed notation falls into, is easy to learn |
| Korbak et al., *CoT Monitorability* (2025, [2507.11473](https://arxiv.org/abs/2507.11473)) | Monitoring natural-language CoT is a useful but fragile safety opportunity. Developers should consider how their choices affect it | Compressed languages trade monitorability for rate. That should be measured, not assumed |
| Dilgren & Wiegreffe (2026, [2604.04902](https://arxiv.org/abs/2604.04902)) | Latent traces often decodable to gold steps | Compression need not mean opacity |

For this lab: any arm that learns its own code (G-arms 3–4) should report a legibility or decodability measure next to the rate. One option is whether a fixed reader model can reconstruct the steps or answer from the trace. Without it, a "compressed language" and an "illegible encoding" cannot be told apart.

---

## 8. Comparability and an approximate rate-accuracy picture

### 8.1 What is comparable

1. **GSM8K with natural-language CoT (prompted or SFT on NL traces).** CoT of about 140–280 tokens. Includes Chain of Draft, Sketch-of-Thought, TokenSkip, Token Assorted and CoT-Valve. These numbers can be placed on one plot as (token ratio, Δacc), with the caveat that tokenizers differ.
2. **GSM8K-Aug (equation-only CoT, about 20–25 tokens, models trained from scratch or fine-tuned for the task).** Includes iCoT, Stepwise Internalization, Coconut, CODI and CCoT (CCoT uses its own setting). Absolute accuracies (GPT-2 at about 40%) cannot be compared with group 1. Even "CoT" here is already a compressed notation, about 8× shorter than NL CoT according to CODI's own GSM8k-Aug-NL comparison.
3. **Long-CoT reasoning models (AIME, MATH500).** L1, ThinkPrune, ShorterBetter, TokenSqueeze, Extra-CoT, SWAP and CoT-Valve on AIME. Baselines run to thousands of tokens, and the redundancy being removed is a different kind.
4. **Synthetic logic (ProntoQA, ProsQA).** Coconut and Token Assorted, both with GPT-2. Comparable with each other.

No paper puts multi-hop QA lengths next to maths lengths in one controlled setup. Sketch-of-Thought includes multi-hop sets, and Faithful CoT reports multi-hop accuracy without lengths.

### 8.2 GSM8K points from the literature (group 1 unless marked)

| Source | Model | Method | Token ratio vs CoT | Δacc (pp) |
|---|---|---|---|---|
| CoD | GPT-4o | CoD few-shot | 0.21 | −4.3 |
| CoD | GPT-4o | CoD zero-shot | 0.27 | −10.4 |
| CoD | Claude 3.5 Sonnet | CoD zero-shot | 0.30 | −24.9 |
| CoD | Qwen2.5-1.5B | CoD few-shot | 0.53 | −8.3 |
| CoD | Qwen2.5-3B | CoD few-shot | 0.17 | −16.0 |
| CoD | Llama3.2-3B | CoD few-shot | 0.50 | −18.2 |
| SoT | Qwen2.5-7B | SoT | 0.37 | −2.9 |
| SoT | Qwen2.5-14B | SoT | 0.40 | −0.7 |
| SoT | Qwen2.5-32B | SoT | 0.39 | +0.9 |
| SoT | Qwen2.5-7B / 14B / 32B | CoD | 0.31 / 0.33 / 0.22 | −27.6 / −28.7 / −27.1 |
| TokenSkip | Qwen2.5-3B / 7B / 14B | SFT, ratio 0.5 | 0.54 / 0.51 / 0.50 | −9.3 / −5.4 / −1.7 |
| CoT-Valve | QwQ-32B | Length-tuned | 0.30 | −0.15 |
| Token Assorted | Llama-3.2-1B / 3.1-8B | VQ codes (prefix) | 0.95 / 0.93 | +6.0 / +4.0 (vs their CoT SFT) |
| Coconut (group 2) | GPT-2 | Continuous | 0.33 | −8.8 |
| CODI (group 2) | GPT-2 / Llama-1B | Continuous | about 0.30 | about −0.4 / about 10% rel. below |
| CCoT (own setting) | Llama2-7B | Continuous, 10× / 20× | 0.10 / 0.05 | −13.6 / −16.4 |
| No reasoning (CoD paper) | GPT-4o / Qwen2.5-1.5B | Direct answer | ~0.005 | −42.1 / −26.8 |

Approximate shape, read across these points:

- **Zone A (token ratio about 0.5–1.0).** Nearly free at 7B and above with trained compression (TokenSkip 14B −1.7 at 0.5). At 3B it already costs 5–10 pp.
- **Zone B (token ratio about 0.2–0.4).** Reachable with almost no loss only by (i) well-chosen symbolic sketches at ≥7B (SoT), (ii) length-tuned large models (CoT-Valve 32B), or (iii) continuous thoughts distilled from short equation CoT (CODI, ≤1B, group 2). Generic "draft" prompting in this zone costs 4–28 pp, and more on small models and zero-shot.
- **Zone C (token ratio ≤0.1).** Only continuous or implicit methods get here. On GSM8K they lose 13–16 pp (CCoT, Llama2-7B) or reach about half of CoT accuracy with zero tokens (Stepwise Internalization, Mistral-7B, >50%). No reasoning at all costs 27–42 pp.
- **Size.** Every source that varies model size within one family (CoD, SoT, TokenSkip) shows the same thing: the accuracy cost of a given compression ratio shrinks with size. No source fits this as a curve, and none goes below 1.5B with prompted notations or above 1B with CODI-style latents on the same data.
- **Domain.** On search-like logic (ProsQA), compressed and latent forms are better than CoT at 0.2–0.3 of its tokens. On arithmetic, explicit numbers resist compression (Selective Latent Thinking). The frontier is therefore task-dependent. Multi-hop QA has no length data.

These are reported numbers from different prompts, tokenizers and training data. They should be read as qualitative zones, not as one frontier.

---

## 9. Verified paper list (57)

2022–2023: 2211.12588 (PoT), 2301.13379 (Faithful CoT), 2305.12295 (Logic-LM), 2310.02226 (Pause tokens), 2310.18512 (Hidden reasoning), 2311.01460 (Implicit CoT via KD).
2024: 2401.05618 (Concise CoT), 2403.09629 (Quiet-STaR), 2404.15758 (Dot by dot), 2405.14838 (Stepwise Internalization), 2405.18357 (SymbCoT), 2409.12183 (To CoT or not), 2412.06769 (Coconut), 2412.13171 (CCoT), 2412.18547 (TALE).
2025: 2501.12570 (O1-Pruner), 2501.19201 (Heima), 2502.03275 (Token Assorted), 2502.04463 (Arora & Zanette), 2502.09601 (CoT-Valve), 2502.12067 (TokenSkip), 2502.12134 (SoftCoT), 2502.15589 (LightThinker), 2502.18600 (Chain of Draft), 2502.20122 (Self-training concise), 2502.21074 (CODI), 2503.01141 (Token complexity), 2503.04697 (L1/LCPO), 2503.05179 (Sketch-of-Thought), 2503.16419 (Stop Overthinking survey), 2504.01296 (ThinkPrune), 2504.05185 (Concise RL), 2504.10903 (Efficient reasoning survey), 2504.21370 (ShorterBetter), 2505.12514 (Superposition theory), 2505.15778 (Soft Thinking), 2505.16552 (CoLaR), 2506.01926 (Steganographic CoT), 2507.04742 (Activation steering), 2507.11473 (CoT monitorability), 2508.03346 (Step entropy), 2510.27338 (Illegible CoT), 2511.13223 (TokenSqueeze), 2512.15358 (Denser).
2026: 2601.04973 (ConMax), 2602.08324 (Extra-CoT), 2602.22441 (Latent supervision), 2603.00296 (SWAP), 2604.04902 (Latent interpretability), 2604.14214 (CROP), 2604.26355 (Shorthand for Thought), 2605.25745 (Selective Latent Thinking), 2606.29354 (CLSR), 2607.28707 (Entropy selection re-test), 2609.39838 (Steganographic reasoning is hard), 2611.27326 (Reversible reasoning codes), 2612.31836 (Latent-R1).

Mentioned but not opened, and so not cited for any claim: C3oT, Kimi k1.5 long2short, DAST, AdaptThink.

---

## 10. Gap the lab will test

What has not been done, as far as this survey found:

1. **No single controlled frontier.** No paper compares prompted notations, notation fine-tuning, learned discrete codes and continuous latents on the same base models, data and tokenizer. Each family is evaluated against its own CoT baseline in its own setting (NL CoT, GSM8K-Aug, or long CoT).
2. **No size sweep with a fitted size dependence.** Size effects are visible (CoD, SoT, TokenSkip) but only as two or three points per paper. Nobody runs 1B→14B with the same arms and asks how the frontier moves.
3. **No bits.** Every paper measures tokens (or wall-clock time). None reports the information rate of the reasoning, for example Σ −log2 p(token) under the generating model and under a fixed reference model. So a lossless re-encoding cannot be told apart from a lossy notation, and continuous thoughts cannot be put on the same axis as text.
4. **No cross-domain frontier.** Maths (GSM8K), logic (ProntoQA, ProsQA, FOLIO) and multi-hop QA are never measured with the same arms. The literature hints that the frontier is task-dependent: numbers resist compression, while search-like logic compresses well.
5. **Learned codes with a length penalty are almost untested.** Token Assorted has no length penalty, and Latent-R1 (December 2026) has no numbers in its abstract yet. Whether such codes stay decodable (Section 7) is not reported next to their rate.
6. **Notation design is not separated from length.** CoD vs SoT on the same models (−28 vs −1 pp at similar ratios) shows that the content of the notation matters, but no study varies the notation while holding the token budget fixed.

### Proposed first experiment: G1 (prompted notations across sizes)

**Question.** With prompting only, how far down the token axis can open models go on GSM8K, a logic set and a multi-hop set, and how does the best attainable point move with model size?

**Models.** Qwen2.5-Instruct 1.5B, 3B, 7B and 14B. Qwen3 1.7B, 4B, 8B and 14B in non-thinking mode as a second family. Greedy decoding, plus 3 sampled runs at T=0.7 for variance on a 300-item subset.

**Data.**
- Maths: GSM8K test (1,319).
- Logic: ProntoQA (5-hop) or ProofWriter depth-5, 500 items. FOLIO validation as a harder, small set.
- Multi-hop: MuSiQue-Ans or 2WikiMultiHopQA with gold plus distractor paragraphs given in context, 500 items, so the test is reasoning rather than recall.

**Arms (all few-shot with the same 4 exemplars, rewritten per arm).**
- A0: direct answer (no reasoning).
- A1: CoT.
- A2: "be concise" CoT.
- A3: Chain of Draft (≤5 words per step).
- A4: equations-only / chunked-symbolism notation (variables, operators, no prose).
- A5: a domain notation: arithmetic expressions for maths, FOL-style `A→B, A ⊢ B` lines for logic, triple chains `(e1, r, e2) → e2` for multi-hop.
- A6: A4 or A5 under an explicit token budget (B ∈ {0.5, 0.25, 0.1} × median CoT length) to trace each notation's own curve.

**Measurements.**
- Accuracy with 95% bootstrap CI.
- Reasoning tokens (model tokenizer, and also one fixed reference tokenizer).
- Reasoning bits = Σ −log2 p(token) under the generating model, and under one fixed reference model (for example Qwen2.5-7B) to separate "short" from "dense".
- Format-compliance rate.
- Per model and task, the Pareto frontier over (tokens, accuracy) and (bits, accuracy).

**Pre-stated pass/fail criterion (decided before running).**
- **Pass**, so prompted notations stay as a candidate arm, if both hold:
  1. On GSM8K, for at least 2 of the 4 Qwen2.5 sizes, some notation arm (A4–A6) uses ≤40% of A1's median reasoning tokens while staying within 2.0 pp of A1's accuracy (CI-overlapping is not enough: the point estimate must be ≥ A1 − 2.0).
  2. At those sizes, that notation point strictly dominates A2 ("be concise"). That means it uses fewer tokens and is not less accurate beyond the CI. Otherwise the gain is just brevity, not notation.
- **Size hypothesis (reported either way).** At a matched budget of 40% of CoT tokens, the best notation's accuracy gap to CoT shrinks monotonically from 1.5B to 14B in both families.
- **Fail.** If no notation point beats A2 on the frontier at any size, prompted notation is dropped as an arm, and G2 (fine-tuning on notation-rewritten traces) goes first, starting at the smallest size where G1 failed.
- **Secondary readout (no pass/fail).** The ratio of bits saved to tokens saved for each notation. A ratio well below 1 means the notation is denser per token rather than carrying less information, and it is the target for the learned-code arm.

Cost is small: 8 models × 7 arms × about 2,300 items, plus budget variants. This is a few million generated tokens in total, and it produces the shared baseline frontier that the later arms (notation SFT, learned discrete code with a length penalty, continuous latents in CODI/CoLaR style) will be plotted against.
