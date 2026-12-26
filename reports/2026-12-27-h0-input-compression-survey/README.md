# H0: Input compression at equal effect: literature survey

Date: 2026-12-27
Research line: H, input compression at equal effect.

## 1. Question and scope

Given a text input x for a language model M, find x' such that `tokens_M(x') < tokens_M(x)` and M behaves the same on x' as on x. Any transformation counts: deletion, reordering, paraphrase, abbreviation, format changes, tokenizer-aware word substitution, soft embeddings, or rendering text as an image. The lab plans to measure two things:

- **Rate**: tokens saved, counted with the target model's own tokenizer.
- **Fidelity**: (a) whether the answer is the same, and (b) the divergence between M's output distributions on x and x' (for example KL of next-token or answer-token distributions). Task accuracy is reported, but it is not the main fidelity measure.

The owner expects that most of this has already been done. This survey checks that expectation, covering 2022 to December 2026.

**Verification rule.** Every paper listed below was checked by opening its arXiv abstract page (or HTML full text where noted) during this survey. Numbers come from those pages. Where a detail comes from the paper body and could not be confirmed from the opened page, the text says so. Count: **53 papers verified**. The seed items were all found and verified. "Prompt-compression surveys" resolved to two papers (2410.12388, 2407.08892). For "tokenizer-aware or token-budget rewriting" there is no single seed paper; the related work is collected in Section 3.6.

Abbreviations: CR = compression ratio (original tokens / compressed tokens). BB = black-box (needs only text in and text out from the target). WB = white-box (needs weights, logits or embeddings of the target, or fine-tuning of it). QA-aware = the compressor sees the query; QA-agnostic = it does not.

## 2. Taxonomy

1. **Hard deletion (extractive)**: drop tokens, phrases or sentences, scored by a small LM's self-information or perplexity, a trained classifier, or a reranker. The output is a subsequence of the input. Usually BB with respect to the target.
2. **Abstractive rewrite**: an LLM (prompted or trained) writes a shorter text. The output is natural language but not a subsequence. BB.
3. **Soft / embedding compression**: the input is encoded into a few continuous vectors (gist tokens, memory slots, single-token projections) that the target reads instead of tokens. Needs WB access, and usually training per target model.
4. **Optical compression**: render the text as an image and feed it to a VLM; vision tokens replace text tokens.
5. **Lexical / format / tokenizer-level**: remove formatting, use a dictionary of meta-tokens, choose a language or grammar that tokenizes shorter, or change the tokenizer itself.
6. **Rate bounds**: lossless LLM-based compression, as an information-theoretic reference.
7. **Evaluation and fidelity**: work on how to measure whether compression changes behaviour.

## 3. Prior work by category

### 3.1 Hard deletion (token, phrase, sentence)

| Paper | Year, id | Method | Target models / compressor | Reported CR | Fidelity measure | BB/WB, query | Left open |
|---|---|---|---|---|---|---|---|
| Selective Context: "Compressing Context to Enhance Inference Efficiency of LLMs" (Li et al.) | 2023, [2310.06201](https://arxiv.org/abs/2310.06201) | Delete low self-information lexical units, scored by a small LM | Not named in abstract | ~2x (50% context cost) | BERTScore drop 0.023, faithfulness drop 0.038 | BB, query-agnostic | Fidelity is a similarity to reference output, not output distribution |
| LLMLingua (Jiang et al.) | 2023, [2310.05736](https://arxiv.org/abs/2310.05736) | Budgeted coarse-to-fine token deletion scored by a small LM | GSM8K, BBH, ShareGPT, Arxiv-March23 | up to 20x | Task metrics ("little performance loss") | BB target, small-LM scorer, query-agnostic | Behaviour equivalence untested; compressed text is often ungrammatical |
| LongLLMLingua (Jiang et al.) | 2023, [2310.06839](https://arxiv.org/abs/2310.06839) | Query-aware LLMLingua with document reordering | GPT-3.5-Turbo; NaturalQuestions, LooGLE | ~4x (2x-6x on ~10k-token prompts) | Accuracy (+21.4% on NQ, so the output changes) | BB, query-aware | The "gain" shows the output differs from the original, which is not equivalence |
| LLMLingua-2 (Pan et al.) | 2024, [2403.12968](https://arxiv.org/abs/2403.12968) | Token classification (keep/drop) by XLM-RoBERTa-large / mBERT, trained on GPT-4-distilled compression data | MeetingBank, LongBench, ZeroSCROLLS, GSM8K, BBH | 2x-5x | Task metrics | BB, query-agnostic | De facto baseline. No distributional fidelity |
| PCRL (Jung & Kim) | 2023, [2308.08758](https://arxiv.org/abs/2308.08758) | RL policy deletes tokens from instruction prompts; no gradient access to the LM | Decoder-only and encoder-decoder; policy transfers to larger LMs | 24.6% fewer tokens on average | Reward = task performance | BB, query-agnostic | Shows cross-model transfer of a text-level compressor |
| TACO-RL (Shandilya et al.) | 2024, [2409.13035](https://arxiv.org/abs/2409.13035) | REINFORCE fine-tuning of an encoder token classifier with task reward | Summarisation, QA, code summarisation | Matched to baselines | Task metric, +8% to +189% over prior at same CR | BB, task-aware | Reward is task score, not output-distribution match |
| DCP: "Dynamic Compressing Prompts" (Hu et al.) | 2025, [2504.11004](https://arxiv.org/abs/2504.11004) | MDP; agent removes tokens sequentially; reward balances CR, output quality, key-information retention; curriculum | Not named in abstract | Better at high CR (no number in abstract) | Composite reward. A search summary says the reward includes an output-distribution KL term computed on a distribution-aligned small model; not confirmed from the abstract | BB target, query-agnostic | Closest to a distributional objective among deletion methods, but on a proxy model |
| Cross-Family Speculative Prefill (Upasani et al.) | 2026, [2603.02631](https://arxiv.org/abs/2603.02631) | Attention-based token importance from a small draft model selects tokens for a target from a different family | Qwen, LLaMA, DeepSeek draft/target pairs | Long-context | 90-100% of full-prompt task performance; lower TTFT | Draft is WB, target BB, query-aware | Direct evidence that importance transfers across tokenizers; fidelity is still task score |
| Spectral-LSH (Mahdavi et al.) | 2026, [2607.19368](https://arxiv.org/abs/2607.19368) | Training-free: Krylov/random-feature approximation of attention, SimHash merges similar tokens into macro-tokens | Mistral-7B-Instruct-v0.3, Qwen2.5-7B/14B-Instruct | 4x, 8x, 16x | **KL(P_orig ‖ P_comp) over a 64-token continuation, logit cosine, top-1 / top-10 agreement, ΔNLL, PPL ratio** (from HTML full text) | WB, query-agnostic | One of very few to report distributional fidelity. At 16x the PPL ratio is still very large (Qwen2.5-7B: 197), so the fidelity is poor at that rate |
| PC-SubMax (Zhang et al.) | 2026, [2609.32474](https://arxiv.org/abs/2609.32474) | Regularised submodular maximisation under a knapsack budget on encoder features; 1/2-approximation | 7 benchmarks | Budgeted | Task metrics | BB | Budget is a hard constraint: a useful baseline design |
| EffComp (Tungsununtham et al.) | 2026, [2611.02766](https://arxiv.org/abs/2611.02766) | Hybrid RL + SFT, sentence-level extractive selection for RAG QA | BERT-style reranker and selector | Not given in abstract | Accuracy | BB, query-aware | RAG-specific |

### 3.2 Compressors for retrieved context (RAG)

| Paper | Year, id | Method | Models | CR | Fidelity | Access, query | Left open |
|---|---|---|---|---|---|---|---|
| RECOMP (Xu et al.) | 2023, [2310.04408](https://arxiv.org/abs/2310.04408) | Extractive and abstractive compressors trained for the end task; can return the empty string | LM and open-domain QA | to ~6% of length (~16x) | Task metric | BB, query-aware | Selective augmentation: deliberately changes the output |
| CompAct (Yoon et al.) | 2024, [2407.09014](https://arxiv.org/abs/2407.09014) | Active, iterative abstractive compression of documents for multi-hop QA | Multi-hop QA | up to 47x | QA accuracy | BB, query-aware | — |
| Provence (Chirkova et al.) | 2025, [2501.16214](https://arxiv.org/abs/2501.16214) | Context pruning as sequence labelling, combined with reranking | QA | Adaptive | "Negligible to no" drop | BB, query-aware | — |
| PISCO (Louis et al.) | 2025, [2501.16075](https://arxiv.org/abs/2501.16075) | Soft document compression via sequence-level distillation | 7-10B decoder | 16x | 0-3% accuracy loss | WB | Distillation from the uncompressed teacher is close to a behaviour-matching objective, but scored by accuracy |
| xRAG (Cheng et al.) | 2024, [2405.13792](https://arxiv.org/abs/2405.13792) | Project a retriever embedding into one token | 7B dense to 8x7B MoE | one token per document | +10% over baselines; 3.53x fewer FLOPs | WB | Extreme rate, task-level fidelity only |
| REFRAG (Lin et al.) | 2025, [2509.01092](https://arxiv.org/abs/2509.01092) | Compress/sense/expand chunk embeddings during decoding | RAG | 16x larger context | No loss in perplexity; 30.85x TTFT speedup | WB | — |

### 3.3 Abstractive rewrite and natural-language compressors

| Paper | Year, id | Method | Models | CR | Fidelity | Access | Left open |
|---|---|---|---|---|---|---|---|
| Semantic Compression with LLMs (Gilbert et al.) | 2023, [2304.12512](https://arxiv.org/abs/2304.12512) | Ask GPT-3.5/GPT-4 to compress text/code and reconstruct it | GPT-3.5, GPT-4 | ~5x effective | Exact and semantic reconstruction effectiveness (ERE, SRE) | BB | Measures reconstruction, not behaviour on downstream use |
| Nano-Capsulator (Chuang et al.) | 2024, [2402.18700](https://arxiv.org/abs/2402.18700) | Trained LLM writes a natural-language "Capsule Prompt" with an explicit length constraint and semantic-preservation reward | Transfers across LLMs and datasets | 81.4% shorter (~5x) | Task metrics, cost | BB at inference | Natural-language output enables cross-model transfer |
| Cmprsr (Zakazov et al.) | 2025, [2511.12281](https://arxiv.org/abs/2511.12281) | Abstractive, question-agnostic compressor. Benchmarks 25 LLMs as compressors, optimises a gpt-4.1-mini meta-prompt with TextGrad, post-trains Qwen3-4B with SFT then GRPO | Black-box targets | Requested CR | Task quality; adherence to the requested rate | BB | **Prompted LLMs do not follow a requested compression rate well**; RL training fixes this. Directly relevant to the lab's "LLM rewrite under a token budget" arm |
| Characterizing Prompt Compression Methods (Jha et al.) | 2024, [2407.08892](https://arxiv.org/abs/2407.08892) | Comparison: extractive vs token pruning vs abstractive | Long-context QA | up to 10x | Accuracy | — | Extractive (sentence) selection often beats token pruning; abstractive summarisation gives only marginal gains |
| An Empirical Study on Prompt Compression (Zhang et al.) | 2025, [2505.00019](https://arxiv.org/abs/2505.00019) | Six methods, 13 datasets | Black-box API models (per search summary) | Various | Accuracy, hallucination | BB | Compression hurts more in long contexts; moderate compression can improve LongBench |
| Info preservation in prompt compression (Łajewska et al.) | 2025, [2503.19114](https://arxiv.org/abs/2503.19114) | Evaluation framework: downstream performance, grounding, information (entity) preservation | Several hard and soft methods | — | BERTScore grounding, entity preservation | — | Shows methods drop key details even when accuracy holds |

### 3.4 Soft / embedding compression (white-box)

| Paper | Year, id | Method | Models | CR | Fidelity | Left open |
|---|---|---|---|---|---|---|
| Prompt compression and contrastive conditioning (Wingate et al.) | 2022, [2210.03162](https://arxiv.org/abs/2210.03162) | Learn a short soft prompt that reproduces the behaviour of a long hard prompt | GPT-2 family | Variable | The abstract does not name a metric. A search summary of the paper body reports **KL between the original-prompt and soft-prompt output distributions**, falling as the soft prompt gets longer, similar across 124M-1.5B. I could not read the PDF text, so this detail is unconfirmed | Earliest framing of compression as distribution matching; soft only, small models |
| Learning by Distilling Context (Snell et al.) | 2022, [2209.15189](https://arxiv.org/abs/2209.15189) | Fine-tune the model to produce, without the context, what it produced with it | T5 / text-to-SQL | Context removed entirely | Accuracy (+9% on SPIDER) | Changes weights; a limit case of "compression" |
| Gist tokens (Mu et al.) | 2023, [2304.08467](https://arxiv.org/abs/2304.08467) | Modified attention masks train the model to compress instructions into gist tokens | LLaMA-7B, FLAN-T5-XXL | up to 26x | ROUGE, human/LLM preference vs. uncompressed | Fine-tunes the target |
| AutoCompressors (Chevalier et al.) | 2023, [2305.14788](https://arxiv.org/abs/2305.14788) | Recursive summary vectors | OPT, Llama-2 (up to 30,720 tokens) | — | Perplexity, ICL accuracy | Fine-tunes the target |
| ICAE (Ge et al.) | 2023, [2307.06945](https://arxiv.org/abs/2307.06945) | LoRA encoder produces memory slots for a frozen decoder | Llama | 4x | Reconstruction, latency, memory | ~1% extra parameters |
| 500xCompressor (Li et al.) | 2024, [2408.03094](https://arxiv.org/abs/2408.03094) | KV values of compressed tokens | — | 6x-480x | 62-73% of the uncompressed capability on QA | Large loss at extreme rates |
| ARC-Encoder (Pilchen et al.) | 2025, [2510.20535](https://arxiv.org/abs/2510.20535) | Encoder outputs continuous inputs to a frozen decoder; one encoder adapts to several decoders | Base and instruct decoders | 4x or 8x | Task metrics | Cross-decoder transfer for soft methods |
| Behaviour-Equivalent token (Dong et al.) | 2025 (v2 2026), [2511.23271](https://arxiv.org/abs/2511.23271) | One learned token replaces a long system prompt: reconstruction, then distillation of downstream behaviour | Not named in abstract | up to 3000x | ~98% of original downstream performance | Explicitly targets "behaviour equivalence", but scores it by task performance |
| Activation aggregation (Ardoin et al.) | 2026, [2607.08399](https://arxiv.org/abs/2607.08399) | Weighted sum of mid-layer activations injected at an early layer replaces the prompt | "target LLM" | Prompt to one vector | <2% accuracy drop | WB |

### 3.5 Optical (text as image)

| Paper | Year, id | Method | CR | Fidelity | Left open |
|---|---|---|---|---|---|
| DeepSeek-OCR (Wei et al.) | 2025, [2510.18234](https://arxiv.org/abs/2510.18234) | Vision encoder compresses rendered text to vision tokens | <10x: ~97% OCR precision; 20x: ~60% | OCR precision | Measures text recovery, not downstream behaviour |
| Glyph (Cheng et al.) | 2025, [2510.17800](https://arxiv.org/abs/2510.17800) | Render long text, process with a VLM; rendering configuration searched | 3-4x | Long-context benchmark accuracy comparable to Qwen3-8B; ~4x faster prefill/decoding | Needs a VLM; not the same model as the text LLM |
| Text or Pixels? It Takes Half (Li et al.) | 2025, [2510.18279](https://arxiv.org/abs/2510.18279) | Render passages into one image for off-the-shelf multimodal LLMs | ~2x | RULER, CNN/DailyMail | — |
| Optical Context Compression Is Just (Bad) Autoencoding (Lee et al.) | 2025 (rev. 2026), [2512.03643](https://arxiv.org/abs/2512.03643) | Controlled comparison with mean pooling and learned hierarchical encoders | Matched | Reconstruction, LM loss, factual recall | **For language modelling, vision compression is about equal to truncation** at matched budgets. A strong reason to always include truncation as a baseline |
| VIST2 (Jiao et al.) | 2026, [2601.10378](https://arxiv.org/abs/2601.10378) | Interleave text chunks with visual encodings of earlier chunks | 4x; ~3x faster first token | Task metrics (0.6B-8B) | Needs pretraining of the interleaved model |

### 3.6 Lexical, format and tokenizer-level reduction

This is the category closest to "swap words for token-cheaper ones". No paper found does synonym-level substitution chosen by the target tokenizer's token count, with meaning held fixed. The related work is:

| Paper | Year, id | What it does | Savings | Fidelity | Relevance |
|---|---|---|---|---|---|
| Tokenizers introduce unfairness between languages (Petrov et al.) | 2023, [2305.15425](https://arxiv.org/abs/2305.15425) | Measures tokenized length of parallel text | Up to 15x length gap across languages | — | The same meaning can cost very different numbers of tokens, so surface form matters a lot |
| AI-oriented grammar / SimPy (Sun et al.) | 2024, [2404.16333](https://arxiv.org/abs/2404.16333) | Python variant with token-saving grammar, same AST | 13.5% (CodeLlama), 10.4% (GPT-4) | Code task performance maintained | Meaning-preserving surface rewrite for a domain |
| Hidden cost of readability (Pan et al.) | 2025, [2508.13666](https://arxiv.org/abs/2508.13666) | Remove code formatting | 24.5% average input-token reduction across 10 LLMs | Task performance | Whitespace/format normalisation is a strong, cheap, "equal-effect" baseline |
| EfficientXLang (Ahuja et al.) | 2025, [2507.00246](https://arxiv.org/abs/2507.00246) | Reason in a non-English language | Fewer reasoning tokens | Accuracy preserved | Output side; shows language choice changes token cost |
| SuperBPE (Liu et al.) | 2025, [2503.13423](https://arxiv.org/abs/2503.13423) | Tokenizer with cross-word superword tokens | up to 33% fewer tokens | Pretrained new models | Changes the tokenizer, not the input. Not usable for existing models |
| zip2zip (Geng et al.) | 2025, [2506.01084](https://arxiv.org/abs/2506.01084) | LZW hypertokens at inference, with uptraining | 15-40% fewer input and output tokens | Needs PEFT | WB |
| Lossless dictionary-encoding prompt compression (de Campos et al.) | 2026, [2604.13066](https://arxiv.org/abs/2604.13066) | Replace frequent subsequences with meta-tokens; dictionary in system prompt; token-savings criterion | up to 80% on repetitive logs | Exact match >0.99 (templated), Levenshtein >0.91 | Uses a **token-savings criterion** measured with the tokenizer. Works only on repetitive data. Claude 3.7 Sonnet only |
| TSCG tool-schema compilation (Sakizli) | 2026, [2605.04107](https://arxiv.org/abs/2605.04107) | Deterministic compiler from JSON tool schemas to compact text | 52-57% | BFCL accuracy-retained 108-181% | Format change *improves* small-model accuracy, so behaviour changes, which is not equivalence. A search summary says it discusses BPE-aligned surface forms; the abstract does not |
| Local-Splitter (Owusu Agyemang) | 2026, [2604.12301](https://arxiv.org/abs/2604.12301) | Measurement of 7 token-reduction tactics on coding-agent workloads | 45-79% of cloud tokens | Task outcome | Systems view; compression is one tactic among routing and caching |
| Token-Budget-Aware LLM Reasoning (Han et al.) | 2024, [2412.18547](https://arxiv.org/abs/2412.18547) | Token budget in the prompt shortens chain-of-thought | Output tokens | Slight accuracy drop | Output side; listed because "token budget" is often confused with input compression |
| Lost in Compression (Lukauskas) | 2026, [2608.26175](https://arxiv.org/abs/2608.26175) | Cross-lingual audit of 4 learned (incl. LLMLingua-2) and 4 deterministic compressors, budgets matched **per tokenizer**, 10 languages, 11 models | Budget-matched | Task utility | English-trained compressors lose much utility in other languages; translate-then-compress often matches native compression at about half the token cost |

### 3.7 Rate bounds: lossless LLM compression

| Paper | Year, id | Content | Use for H |
|---|---|---|---|
| LLMZip (Valmeekam et al.) | 2023, [2306.04050](https://arxiv.org/abs/2306.04050) | LLaMA-7B next-token prediction plus arithmetic coding; new upper bound on English entropy; beats BSC, ZPAQ, paq8h | Gives the bits a model actually needs for a text. The token count of the text is far above this bound, so there is redundancy, but it lives in the model's predictable tokens, which deletion methods already target (LLMLingua's self-information scoring is the same quantity) |
| Language Modeling Is Compression (Delétang et al.) | 2023, [2309.10668](https://arxiv.org/abs/2309.10668) | Prediction equals compression; Chinchilla 70B compresses ImageNet patches to 43.4% and LibriSpeech to 16.4% | Theoretical framing |
| Fundamental Limits of Prompt Compression (Nagle et al.) | 2024, [2407.15504](https://arxiv.org/abs/2407.15504) | Distortion-rate function for black-box hard-prompt compression as a linear program; Adaptive QuerySelect | **The closest prior framing to H**: rate vs distortion of the black-box output. Finds current methods far from optimal and query-awareness essential. Distortion measure not stated in the abstract; small synthetic and natural-language datasets only |

### 3.8 Fidelity measurement outside prompt compression

| Paper | Year, id | Content | Use for H |
|---|---|---|---|
| Accuracy is Not All You Need (Dutta et al.) | 2024, [2407.09141](https://arxiv.org/abs/2407.09141) | For model compression (quantisation, pruning), accuracy hides "flips"; proposes KL divergence and flip rate, which correlate | Gives the measurement protocol the lab wants, but it was developed for compressing weights, not inputs |

### 3.9 Surveys

| Paper | Year, id | Content |
|---|---|---|
| Prompt Compression for LLMs: A Survey (Li et al.) | 2024, [2410.12388](https://arxiv.org/abs/2410.12388) | Hard vs soft taxonomy; attention optimisation, PEFT, modality integration |
| Characterizing Prompt Compression Methods (Jha et al.) | 2024, [2407.08892](https://arxiv.org/abs/2407.08892) | Also an empirical comparison (Section 3.3) |

Search results that were not opened and are not counted: Perception Compressor (2409.19272), CORE (2606.20571), RAGOCR (2608.00765), MemPrism (2608.06745).

## 4. Specific assessments

### 4.1 Has anyone measured behavioural equivalence via output-distribution divergence?

Rarely, and never as the main yardstick across method families.

- Spectral-LSH (2026) reports KL(P_orig ‖ P_comp) over a 64-token continuation, plus logit cosine and top-1/top-10 agreement. It does this only for its own white-box token-merging method and a few baselines, on 7-14B models, at 4-16x. At those rates the reported distortion is large.
- Wingate et al. (2022) frame soft-prompt compression as matching the original prompt's output distribution. According to a search summary they report KL on GPT-2-scale models; I could not confirm this from the opened abstract.
- DCP (2025) is reported to use a KL term in its RL reward, computed on a proxy small model, not on the target. Not confirmed from the abstract.
- The behaviour-equivalent token (2025/26), PISCO and gist tokens use distillation from the uncompressed teacher, which is distribution matching during training. They still evaluate with task scores.
- Nagle et al. (2024) give a rate-distortion formulation for black-box targets, but on small datasets and without a public standard distortion measure across methods.
- Outside input compression, Dutta et al. (2024) show for weight compression that accuracy hides answer flips and that KL tracks flips.

No study found compares hard deletion, abstractive rewrite, format/lexical rewriting and truncation at **matched token savings**, using **KL and answer agreement against the uncompressed model's own output** (not gold labels), across several model sizes. Most papers report accuracy against gold. Under that measure a compression that changes many answers can still score well, and several papers report accuracy *gains*, which shows that behaviour changed.

### 4.2 Has anyone done tokenizer-aware lexical substitution?

Not in the sense the lab means: same meaning, word or phrase swaps chosen to minimise the token count of a specific tokenizer, evaluated for behavioural equivalence. The closest work:

- Dictionary/meta-token encoding with a token-savings criterion (2604.13066). This is lossless and only useful on repetitive data.
- Grammar or format rewrites for code (SimPy 2404.16333; formatting removal 2508.13666; TSCG 2605.04107). These are domain-specific and deterministic.
- Evidence that surface form drives token cost: cross-language disparities up to 15x (2305.15425), and translate-then-compress halving token cost (2608.26175).
- Tokenizer redesign (SuperBPE, zip2zip). These change the model side and are out of scope for fixed models.
- Practitioner advice ("use common words, abbreviations") exists but has no measurements behind it.

The expected ceiling is low. Common English words are mostly single tokens in modern 100k-200k vocabularies, so synonym swaps can only save tokens on rare words, numbers, names, formatting, and long multi-word phrases. The likely gain is in the single-digit percent range for prose, and larger for formatted or structured text. Nobody has measured this. Measuring it, and its fidelity cost, is cheap and new, even if the answer is "small".

### 4.3 Transfer across model families and sizes

- Text-level compressors transfer by construction: PCRL reports transfer to larger LMs; Nano-Capsulator and Cmprsr target black-box models; LLMLingua uses a different small model than the target.
- Cross-Family Speculative Prefill (2026) shows token importance from a small draft model transfers across Qwen/LLaMA/DeepSeek despite different tokenizers (90-100% of task performance).
- Soft methods are tied to one model. ARC-Encoder adapts one encoder to several decoders, but that still requires training per decoder.
- Token savings themselves do not transfer one-to-one. A deletion or substitution that saves tokens under one tokenizer can save fewer under another. Lost in Compression shows the per-tokenizer budget matters across languages.
- No study found measures how *behavioural divergence* (KL) induced by the same compressed text varies with model size within a family, for example whether larger models are more robust to telegraphic input. Wingate et al. reportedly found similar KL across GPT-2 sizes (unconfirmed, see above).

## 5. Where the lab's possible contribution sits

What has been done (do not redo):
- Compression methods across all families, at 2x-500x, scored by task accuracy. Many strong baselines exist, LLMLingua-2 being the default.
- RL-trained compressors (PCRL, TACO-RL, DCP, Cmprsr, EffComp).
- Query-aware vs query-agnostic: query-aware wins, both in theory (Nagle et al.) and in practice (LongLLMLingua, RAG compressors).
- Optical compression, plus a controlled finding that it is about equal to truncation for language modelling.
- KL as a fidelity metric for *weight* compression.

What is open:
1. A **behavioural-equivalence benchmark** for input compression: answer agreement with the uncompressed model's own output, plus KL on next-token and teacher-forced answer distributions, at **matched target-tokenizer savings**, across method families including truncation and format normalisation. This targets the low-compression regime (5-50% savings), where "equal effect" is plausible and where practical cost savings matter. Most prior work tests high rates (4x-20x+).
2. **Tokenizer-aware lexical substitution** as a method: its achievable savings and its fidelity cost. Not measured anywhere found.
3. **Scaling of divergence with model size and family** for the same compressed text, and whether savings and fidelity survive a tokenizer change.
4. A **noise floor**: how much KL and answer disagreement arise from meaning-null perturbations (whitespace, punctuation, reordering of independent sentences). Without it, "equal effect" has no reference scale. No paper found reports one for input compression.

The contribution is therefore mainly a measurement one, plus one cheap new method (tokenizer-aware substitution). It is not a new high-ratio compressor.

## 6. Gap the lab will test

**Claim to test.** At low to moderate savings (10-30% of target-tokenizer tokens), meaning-preserving rewrites (tokenizer-aware substitution plus format normalisation, and LLM rewrite under a token budget) preserve the target model's behaviour better than deletion (LLMLingua-2) and truncation, as measured by divergence from the original output distribution and not only by accuracy.

### H1: first experiment

**Models (open weights, white-box for logits):** Qwen2.5-Instruct 1.5B, 7B, 14B; Llama-3.2-3B-Instruct and Llama-3.1-8B-Instruct (second family, different tokenizer).

**Data (about 500 items each):**
- QA with context: SQuAD v2 or HotpotQA (distractor setting); the context paragraphs are compressed and the question is kept verbatim.
- Maths: GSM8K; the problem statement is compressed.
- Instructions: IFEval or an Alpaca-style set; the instruction is compressed.

**Compression arms, each run at target savings s in {10%, 20%, 30%} measured with the evaluated model's tokenizer (accept outputs within ±2 points of s):**
1. Truncation: head-keep, tail-keep, and random token deletion (floor baselines).
2. LLMLingua-2 at the rate that yields s.
3. LLM rewrite under a token budget: Qwen2.5-7B-Instruct prompted with the exact token target; retry up to k=4 times; outputs outside the budget band are dropped (report the drop rate). Optional: a Cmprsr-style RL-trained rewriter if one is available.
4. Tokenizer-aware substitution: (a) format normalisation (whitespace, punctuation, numerals); (b) a candidate lexicon of synonyms and short paraphrases from WordNet and an LLM, applied greedily by tokens saved per edit under the target tokenizer, keeping an edit only if an NLI model judges bidirectional entailment. Report the maximum achievable s; if it is below a target level, report the arm only at the levels it reaches.
5. Null perturbations (noise floor): meaning-null edits with 0% savings (whitespace jitter, swapping two independent sentences).

**Metrics, always original vs compressed on the same model:**
- Answer agreement: greedy outputs normalised (QA: exact match / F1 ≥ 0.8 to the original output; GSM8K: same final number; IFEval: same instruction-following verdicts per item).
- KL_ans: mean per-token KL(P_orig ‖ P_comp), teacher-forced along the original model's greedy answer (all positions, full vocabulary).
- KL_1: KL at the first answer token.
- Top-1 agreement along the teacher-forced answer.
- Gold accuracy, reported but secondary.
- Transfer: compress with Qwen's tokenizer, evaluate on Llama (and the reverse); report realised savings and fidelity on the other model.

**Pre-stated pass/fail criteria for H1:**
- **Pass** if, at matched savings s = 20%, at least one meaning-preserving arm (3 or 4) achieves both (i) answer agreement ≥ 95% and (ii) median KL_ans at most half that of LLMLingua-2, on at least 2 of the 3 task families and at least 2 of the 3 Qwen sizes, with 95% bootstrap CIs not overlapping LLMLingua-2's.
- **Fail** if no meaning-preserving arm beats LLMLingua-2 on KL_ans by that margin, or if no arm except null perturbations stays at ≥ 95% agreement at s = 20%. In that case the "equal effect" framing is not supported at that rate, and the line should move to lower rates or to accuracy-only claims (which prior work already covers).
- **Separate decision for tokenizer-aware substitution:** if its maximum achievable savings on prose (QA contexts, GSM8K) is below 5% at agreement ≥ 95%, the arm is closed as a standalone method and kept only as an add-on to format normalisation.
- **Noise-floor check (validity condition, not pass/fail):** if null perturbations already produce agreement below 97% or a KL_ans comparable to the compression arms, the thresholds above are recalibrated relative to the noise floor before any claims are made. This calibration is reported first.

**Cost and scale:** about 1,500 items × 5 models × (3 rates × 5 arms + nulls) of forward passes with short generations, plus teacher-forced scoring. All at ≤14B and under 2k-token inputs. The rewrite arm adds one 7B generation per item and rate.

## 7. References (all verified by opening the arXiv page)

1. 2210.03162 Wingate et al., Prompt Compression and Contrastive Conditioning, 2022
2. 2209.15189 Snell et al., Learning by Distilling Context, 2022
3. 2304.08467 Mu et al., Learning to Compress Prompts with Gist Tokens, 2023
4. 2304.12512 Gilbert et al., Semantic Compression With Large Language Models, 2023
5. 2305.14788 Chevalier et al., Adapting Language Models to Compress Contexts, 2023
6. 2305.15425 Petrov et al., Language Model Tokenizers Introduce Unfairness Between Languages, 2023
7. 2306.04050 Valmeekam et al., LLMZip, 2023
8. 2307.06945 Ge et al., In-context Autoencoder (ICAE), 2023
9. 2308.08758 Jung & Kim, Discrete Prompt Compression with RL (PCRL), 2023
10. 2309.10668 Delétang et al., Language Modeling Is Compression, 2023
11. 2310.04408 Xu et al., RECOMP, 2023
12. 2310.05736 Jiang et al., LLMLingua, 2023
13. 2310.06201 Li et al., Compressing Context to Enhance Inference Efficiency (Selective Context), 2023
14. 2310.06839 Jiang et al., LongLLMLingua, 2023
15. 2402.18700 Chuang et al., Learning to Compress Prompt in Natural Language Formats (Nano-Capsulator), 2024
16. 2403.12968 Pan et al., LLMLingua-2, 2024
17. 2404.16333 Sun et al., AI Coders Are Among Us (SimPy), 2024
18. 2405.13792 Cheng et al., xRAG, 2024
19. 2407.08892 Jha et al., Characterizing Prompt Compression Methods for Long Context Inference, 2024
20. 2407.09014 Yoon et al., CompAct, 2024
21. 2407.09141 Dutta et al., Accuracy is Not All You Need, 2024
22. 2407.15504 Nagle et al., Fundamental Limits of Prompt Compression, 2024
23. 2408.03094 Li et al., 500xCompressor, 2024
24. 2409.13035 Shandilya et al., TACO-RL, 2024
25. 2410.12388 Li et al., Prompt Compression for LLMs: A Survey, 2024
26. 2412.18547 Han et al., Token-Budget-Aware LLM Reasoning, 2024
27. 2501.16075 Louis et al., PISCO, 2025
28. 2501.16214 Chirkova et al., Provence, 2025
29. 2503.13423 Liu et al., SuperBPE, 2025
30. 2503.19114 Łajewska et al., Information Preservation in Prompt Compression, 2025
31. 2504.11004 Hu et al., Dynamic Compressing Prompts (DCP), 2025
32. 2505.00019 Zhang et al., An Empirical Study on Prompt Compression, 2025
33. 2506.01084 Geng et al., zip2zip, 2025
34. 2507.00246 Ahuja et al., EfficientXLang, 2025
35. 2508.13666 Pan et al., The Hidden Cost of Readability, 2025
36. 2509.01092 Lin et al., REFRAG, 2025
37. 2510.17800 Cheng et al., Glyph, 2025
38. 2510.18234 Wei et al., DeepSeek-OCR, 2025
39. 2510.18279 Li et al., Text or Pixels? It Takes Half, 2025
40. 2510.20535 Pilchen et al., ARC-Encoder, 2025
41. 2511.12281 Zakazov et al., Cmprsr, 2025
42. 2511.23271 Dong et al., Learning a Single Token to Replace Long System Prompts, 2025
43. 2512.03643 Lee et al., Optical Context Compression Is Just (Bad) Autoencoding, 2025
44. 2601.10378 Jiao et al., VIST2: Global Context Compression with Interleaved Vision-Text Transformation, 2026
45. 2603.02631 Upasani et al., Cross-Family Speculative Prefill, 2026
46. 2604.12301 Owusu Agyemang, Local-Splitter, 2026
47. 2604.13066 de Campos et al., Lossless Prompt Compression via Dictionary-Encoding, 2026
48. 2605.04107 Sakizli, TSCG: Deterministic Tool-Schema Compilation, 2026
49. 2607.08399 Ardoin et al., Prompt Compression via Activation Aggregation, 2026
50. 2607.19368 Mahdavi et al., Spectral-LSH, 2026
51. 2608.26175 Lukauskas, Lost in Compression, 2026
52. 2609.32474 Zhang et al., PC-SubMax, 2026
53. 2611.02766 Tungsununtham et al., EffComp, 2026
