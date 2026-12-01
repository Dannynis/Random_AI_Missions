# B7 (step 1): does typicality lose its edge when it is a poor prior?

Origin: A2 (`reports/2026-11-24-a2-al-policy`). On clean CIFAR with frozen DINOv2 features, TypiClust is the best
cold-start active-learning rule in all 12 cells and no learned policy beats it — it leaves ~0.001 AUC of headroom.
A2's report proposed B7: typicality should be a *poor* prior where "typical" points are the wrong thing to label —
long-tailed pools (typical points over-represent head classes) and heavy label noise (typical points can be
confidently mislabeled). This experiment is the precondition test: **before** spending strong-GPU time meta-training a
noise/imbalance-aware policy, check whether any existing rule already beats TypiClust on these hard pools. If none does,
B7 inherits A2's negative and the policy build is not pursued.

## Hypothesis
On at least one hard regime, a label-/geometry-aware existing rule beats TypiClust on test-accuracy label-efficiency
AUC, opening headroom that a learned policy could exploit.

## Setup
Reuses the A2 pipeline unchanged (`experiments/a2_al_policy/al_lib.py`, same frozen DINOv2 ViT-B/14 features from the
shared cache, same learners and budget schedule, same paired-seed protocol). Only the pool construction changes.
This driver (`b7_bench.py`) trains **no policy**; it runs the seven A2 baseline rules (Random, Entropy, Margin,
Coreset, TypiClust, ProbCover, BADGE) on three hard eval tasks.

- **`c100_longtail`** — CIFAR-100 pool subsampled to exponential class imbalance (largest/smallest = 100; the head/tail
  class order is reshuffled per seed). Test set left balanced, so overall test accuracy is a tail-sensitive metric.
- **`c10_sym40`** — CIFAR-10 pool with 40 % symmetric label noise (flip to a uniformly random different class). Test
  labels are clean. The learner is trained on the noisy queried labels.
- **`c10_asym40`** — CIFAR-10 pool with 40 % asymmetric noise (c -> (c+1) mod 10, a fixed confusable mapping).

Budgets 10..1000 labels; two learners (linear probe `linear`, label propagation `lp`); 10 seeds per (task, rule),
paired (same seed = same pool subsample and draws for every rule).

## Pass / fail (stated before the run)
**Headroom (pass):** some existing rule beats TypiClust by >= 0.01 absolute AUC on >= 8/10 paired seeds, on at least one
(task, readout). Then B7's policy build is justified.
**No headroom (fail):** TypiClust is within 0.01 of the best rule on every hard task and readout. Then B7 inherits A2's
negative result and the learned-policy build is dropped. Either outcome is reported.

## Prior work
TypiClust (Hacohen et al., ICML 2022) and ProbCover (Yehuda et al., 2022) are the low-budget density/coverage rules.
Active learning under class imbalance and under label noise are each studied (e.g. class-balanced and
robust-acquisition variants), but the specific question here — whether the *clean-data-best* density rule keeps its
edge on DINOv2 features under long tails and heavy noise, as the bar a learned policy must clear — follows directly
from A2 and is cheap to settle first. A quick literature check is logged with the verdict.

## Outputs
`$RUN_DIR/out/summary.json`: per-(task, rule, readout) mean/std AUC over seeds, each rule's paired contrast vs
TypiClust (mean, win fraction), and the list of headroom cells. `run.sh tiny` is a 2-seed pipeline check on
small features.

## Step 2 (2026-11-29): regime-aware learned policy vs DIRECT and the best fixed rule

Step 1 passed: TypiClust is beaten on every hard pool, but by a *different* rule in each regime (Coreset on the long
tail, Margin/BADGE under symmetric noise, Margin under asymmetric noise at ViT-L). Step 2 asks whether one learned
policy can match the per-regime winner everywhere without being told the regime, and whether it beats a method built
for this setting.

**Hypothesis.** A query policy that sees per-candidate features (A2 v2: uncertainty, distance to labels, density,
cluster coverage, TypiClust indicators) plus four *regime features* computed from the current round (imbalance of the
probe's predicted class histogram, imbalance of the labelled histogram, leave-one-out 1-NN label disagreement among
labelled points, the probe's training error), meta-trained with GRPO only on synthetic hard 10-way tasks, transfers to
the step-1 evaluation pools.

**Protocol** (`b7_policy.py`, `run.sh policy <feat>`):
- Meta-training stream: random 10-way tasks from CIFAR-100 classes 0-49, each with a random regime (clean, long tail
  ρ ∈ [10, 100], symmetric noise 20-50 %, asymmetric noise 20-45 %). Clean, balanced test labels give the reward
  (linear-probe AUC over 10-320 labels). 300 GRPO iterations × 8 episodes, trained from scratch (no behaviour cloning,
  so it is not anchored to TypiClust). The eval pools are never seen in training. The long-tail eval pool does share
  images of classes 0-49 with the training stream, but with a different class set, label task and imbalance.
- Evaluation: the three step-1 tasks (`c100_longtail`, `c10_sym40`, `c10_asym40`), 10 paired seeds, budgets 10-1000,
  linear and label-propagation readouts. TypiClust, Coreset, Margin and BADGE are re-run in the same job so every
  contrast is paired.
- **DIRECT baseline** (arXiv 2312.09196), simplified re-implementation: each round, classes are visited
  fewest-labels-first; for class c the pool is ordered by the probe's p(c|x), the class-balanced optimal separation
  threshold is found from the labelled points, and the unlabelled point nearest to it is queried. This keeps
  DIRECT's two ideas (1-D optimal-separation search and minority-first budget) but not its agnostic-AL noise-robust
  search or exact batch schedule, so it is a lower bound on DIRECT.
- Run on three backbones: DINOv2 ViT-B/14, ViT-L/14 and ViT-g/14 (1.1B parameters; the giant backbone needs a 48 GB GPU
  for feature extraction). Step 1 baselines on ViT-g are produced by the same job (fixed rules are re-run).

- **Ablation** `policy_b7_noregime` (`B7_NOREGIME=1`, ViT-B only): the same training with the four regime features held
  at zero, evaluated with `B7_ARMS=policy_b7`. If `policy_b7` beats it by <0.01 on every task, any gain is not
  due to regime awareness.

**Pre-stated criteria** (linear readout, the one the policy is trained on; lp is reported too):
- **P1 (beats the clean-data prior):** `policy_b7` beats TypiClust by ≥0.01 AUC on ≥8/10 seeds on at least 2 of the 3
  tasks.
- **P2 (beats the specialised baseline):** `policy_b7` beats `direct` by ≥0.01 AUC on ≥8/10 seeds on at least 1 task
  and is not worse than it by more than 0.005 on any task.
- **P3 (no regime selection needed):** on every task, `policy_b7` is within 0.01 AUC of the best fixed rule for that
  task.
- If P1 fails, the learned-policy direction is closed for B7 (the A2 negative extends to hard pools).

**Prior work.** DIRECT (arXiv 2312.09196) and the ICML 2026 foundation-model-prior method (Zhang et al., arXiv
2606.07630), which coordinates a foundation model and a small model under imbalance and noise. A search found no
meta-learned query policy for joint noise + imbalance. The foundation-prior method is not re-implemented here; it is
the main missing baseline and is named in any report.

## Step 3: detect the regime, then apply a fixed rule (`b7_switch.py`, `run.sh switch`)

Step 2 closed the learned-policy direction. Its regime features did carry signal, though, and the per-regime best
fixed rule beat everything. Step 3 tests the plain alternative: classify the regime, then hand the round to a fixed rule.

- **Calibration (synthetic tasks only).** 12 tasks per regime (clean / long tail / symmetric / asymmetric noise), made
  by the step-2 generator from CIFAR-100 classes 0-49. For each regime, the best of TypiClust / Coreset / Margin /
  BADGE by mean AUC fixes the rule map. A 4-way logistic regime classifier is trained on the four step-2 regime
  features plus log budget, recorded along TypiClust episodes. The evaluation pools are never used.
- **Arms.** `switch`: TypiClust in round 1, then classifier → rule map, decided again every round. `switch_oracle`:
  the true regime → rule map, an upper bound for the detector. The four fixed rules are run on the same seeds.
- **Pre-stated (linear readout, 10 seeds, ViT-B features):**
  - **S1:** `switch` beats TypiClust by ≥ 0.01 AUC on ≥ 8/10 seeds on at least 2 of the 3 hard tasks, and is never
    more than 0.005 worse on any task.
  - **S2:** `switch` is within 0.01 of the best fixed rule on every task.
  - If S1 fails while `switch_oracle` passes, the detector is the bottleneck. If both fail, the synthetic rule map
    does not transfer.
- **Prior work.** Strategy selection for active learning: bandits over strategies (ALBL, Hsu & Lin, AAAI 2015) and
  budget-regime selection (SelectAL, Hacohen & Weinshall, 2024; TCM). Neither selects on label-noise or imbalance
  signals measured from the labelled set.
