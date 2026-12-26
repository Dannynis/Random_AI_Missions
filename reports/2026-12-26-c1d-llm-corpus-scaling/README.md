# C1d: each tenfold of shared corpus buys a tuned LLM coder about 1.2 bits per sentence, with no sign of saturation at 2M sentences, and does not close the size ladder

**2026-12-26** · experiment `experiments/c1d_llm_corpus_scaling` · origin: C1c (`reports/2026-12-25-c1c-llm-corpus-weights`) ·
C1 line, follow-up 3 of 3 (the line's last experiment)

## Question

C1c found that a shared corpus is best spent on a LoRA fine-tune of the LLM coder: on Qwen2.5-7B the tuned coder with
a one-line header beats 128 in-context corpus sentences by 2.2 bits, and context adds nothing on top. Its dev curves
stopped improving after one or two epochs on the 50k-sentence corpus. So the corpus size, not the schedule, looked
like the limit. C1d asks how fast the rate falls as the shared corpus grows, whether more data lets a small coder
catch up with a large one, and whether the curve is still falling at the full corpus.

- Corpora: nested prefixes of one fixed shuffle of filtered English Tatoeba: 5k, 50k (exactly C1c's), 500k and the
  full 1,996,203 sentences. Any sentence equal to a test or dev sentence, or to an earlier corpus sentence, after
  lowercasing and removing punctuation, was dropped.
- Coders: Qwen2.5 base 0.5B and 7B with 3 fine-tuning seeds, 1.5B with 1 seed. On the full corpus 7B has 1 seed.
- Recipe: C1c's LoRA (rank 16 on all projections, header plus 32 sentences per sequence, lr 2e-4, batch 8).
  Training length is min(3N, max(N, 500k)) sentences: 3 epochs for 5k and 50k, 1 epoch for 500k and the full corpus.
  The checkpoint is picked among 10 dev checks on C1c's 1000 disjoint dev sentences.
- Scoring: C1's 1012 test sentences under the header context. Lossless bits per sentence including 2 bits of coder
  overhead. Tuned rates are averaged over seeds per sentence, and CIs are paired bootstrap over sentences.

## Pre-stated criteria (from the experiment README, written before the run)

- **S1:** on 7B, tuned + header at N = 500k is at least 1 bit cheaper than at N = 50k (CI below 0, every 500k seed
  below the 50k mean).
- **S2:** the 0.5B − 7B gap under tuned + header is smaller at N = 500k than at N = 50k (CI below 0).
- **S3:** on 7B, the full corpus is at least 0.5 bit cheaper than N = 500k (CI below 0; one seed).
- **S4 (descriptive):** rate against log N per model, bits per tenfold, the selected checkpoints, the base references.
- Expected before the run: S1 PASS, S2 FAIL, S3 uncertain.

## Verdict: S1 PASS (just over the bar), S2 FAIL, S3 PASS

![C1d](fig1_corpus_scaling.png)

Lossless bits per sentence, tuned coder with the header, 1012 test sentences:

| Coder | N = 5k | 50k | 500k | full (2.0M) | bits per tenfold (fit) | base + 128 in context |
|---|---|---|---|---|---|---|
| 0.5B (3 seeds) | 42.81 | 41.14 | 39.99 | 39.16 | −1.38 | 43.95 |
| 1.5B (1 seed) | 41.19 | 39.73 | 38.71 | 37.88 | −1.25 | 42.13 |
| 7B (3 seeds; 1 on the full corpus) | 39.97 | 38.59 | 37.50 | 36.76 | −1.22 | 40.77 |

- **S1 PASS.** On 7B, 500k is 1.08 bits cheaper than 50k (CI [−1.21, −0.95]). All three 500k seeds (37.48 to
  37.51) are below the 50k mean (38.59). The CI reaches above −1, so the effect clears the 1-bit bar on its mean,
  not with margin.
- **S2 FAIL.** The 0.5B − 7B gap is 2.56 bits at 50k and 2.49 at 500k. The difference, −0.07 bits, has a CI of
  [−0.18, +0.06]. More shared data helps every size by about the same amount. It does not let the small coder catch
  up.
- **S3 PASS.** On 7B the full corpus is 0.74 bits cheaper than 500k (CI [−0.87, −0.62]), one fine-tuning seed. That
  is 0.6 of a tenfold, so about 1.2 bits per tenfold, the same slope as below 500k.
- **S4:**
  - The curve is close to a straight line in log N for every model: 1.2 to 1.4 bits per tenfold. On 7B the steps are
    1.38 (5k to 50k), 1.08 (50k to 500k) and 0.74 (500k to 2M, 0.6 of a tenfold).
  - The selected checkpoint is the last one in every 500k and full-corpus run (one epoch, still falling). At 5k and
    50k the best checkpoint is 30 to 90 % of the way through, and later checks are worse (panel b). The small corpora
    overfit, the large ones were not trained to convergence.
  - A tuned 0.5B coder on the full corpus (39.16) is 1.6 bits cheaper than base 7B with 128 in-context corpus
    sentences (40.77), and 0.6 bits behind tuned 7B on the 50k corpus (38.59).
  - From C1's one-line prompt on base 7B (48.2 bits) to the tuned 7B on the full corpus (36.8 bits) the codec saves
    11.4 bits per sentence, about 24 %.
  - Seeds agree to within 0.1 bit in every cell.

## What it means

- For an LLM sentence codec, a shared corpus keeps paying as it grows: about 1.2 bits per sentence per tenfold from
  5k to 2M sentences, with no flattening yet. The limit C1c hit was the corpus size.
- More data is not a substitute for a bigger coder. The size gap stays at about 2.5 bits at every corpus size, so
  data and model size add up rather than trade off. This agrees with the joint fine-tuning laws of arXiv 2402.17193,
  measured here in bits.
- To reach tuned 7B at 2M (36.8 bits), the 0.5B coder would need about 2.4 / 1.38 ≈ 1.7 more tenfolds of shared
  text, about 100M sentences, if the line held. That is an extrapolation, not a measurement.

## Caveats

- One distribution: the corpus, dev and test sentences all come from Tatoeba. A shared corpus from another source would
  likely buy less per tenfold.
- Corpus size and training length move together above 500k (one epoch, so more data also means more steps). The
  dev curves at 5k and 50k show that more steps on a small corpus do not help, so the gain is the data. Training the
  500k and full runs for longer was not tried, and might add more.
- The 1.5B row and the 7B full-corpus point have one fine-tuning seed. Seeds differed by under 0.1 bit everywhere
  else.
- One LoRA recipe (rank 16, lr 2e-4). A larger rank might hold more of the 2M corpus.
- As in C1b and C1c, the shared codebook (an adapter of 8.8 M to 40 M parameters) is not charged per sentence.

## Reproduce

`experiments/c1d_llm_corpus_scaling/run.sh` with `RUN_DIR` and `HF_HOME` set (about 10 h on one 48 GB GPU). The figure:
`python make_figures.py ../../results/c1d_llm_corpus_scaling 1555303` from this folder.
