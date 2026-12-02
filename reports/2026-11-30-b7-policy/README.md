# B7 (step 2): a regime-aware learned query policy does not beat the fixed rules on hard pools

**2026-11-30** · experiment `experiments/b7_hard_al` (README section "Step 2") · step 1: `reports/2026-11-26-b7-hard-al`

## Question

Step 1 showed that TypiClust is beatable on hard pools, but by a different rule in each regime: Coreset wins the long
tail, Margin/BADGE win symmetric noise. Step 2 asks two things:
- Can one learned policy match the per-regime winner everywhere without being told the regime?
- Does it beat a method built for this setting (a DIRECT-style baseline)?

The policy sees the A2 v2 per-candidate features plus four regime features: predicted-class imbalance, labelled
imbalance, leave-one-out 1-NN label disagreement and probe training error. It is meta-trained with GRPO (300 iterations
× 8 episodes, from scratch) only on synthetic hard 10-way tasks from CIFAR-100 classes 0-49. It is evaluated on the
three step-1 pools with DINOv2 ViT-B/14 features, 10 paired seeds, budgets 10-1000, linear and label-propagation
readouts.

## Pre-stated criteria (linear readout)

- **P1:** beats TypiClust by ≥0.01 AUC on ≥8/10 seeds on at least 2 of the 3 tasks.
- **P2:** beats DIRECT by ≥0.01 on ≥8/10 seeds on at least one task, and is never more than 0.005 worse.
- **P3:** within 0.01 of the best fixed rule on every task.
- If P1 fails, the learned-policy direction is closed for B7.

## Verdict: P1 FAIL, P2 FAIL, P3 FAIL — direction closed

Paired contrasts of the learned policy against each reference, linear readout (mean AUC difference, seeds where the
policy is ahead, out of 10):

| Task | vs TypiClust | vs DIRECT-style | vs best fixed rule |
|---|---|---|---|
| CIFAR-100 long tail | −0.001 (5/10) | **+0.010 (8/10)** | −0.029 vs Coreset (0/10) |
| CIFAR-10, 40 % symmetric noise | +0.014 (6/10) | −0.012 (6/10) | −0.031 vs Margin (3/10) |
| CIFAR-10, 40 % asymmetric noise | −0.040 (2/10) | −0.046 (5/10) | −0.047 vs Margin (2/10) |

- **P1** is met on no task. The +0.014 on symmetric noise clears the size bar but only on 6/10 seeds.
- **P2:** the policy beats DIRECT on the long tail (8/10), but is 0.046 worse under asymmetric noise.
- **P3:** the policy is 0.03-0.05 below the best fixed rule on every task.
- With the label-propagation readout, which the policy was not trained on, it does better on symmetric noise
  (+0.024 vs TypiClust, 8/10; +0.072 vs Coreset, 9/10). That is still one task, so P1 would fail there too.

**The regime features do something, but not enough.** Against the same policy trained with the four regime inputs held
at zero (paired seeds, linear readout):
- long tail +0.020 (9/10);
- symmetric noise +0.032 (7/10);
- asymmetric noise −0.027 (5/10).

So regime awareness helps where step 1 found headroom, and hurts in the one regime where TypiClust already holds.
Without the regime features the policy is worse than TypiClust on long tail and symmetric noise.

**Training signal.** The GRPO reward (mixed regimes) rose from 0.718 (iterations 0-49) to about 0.76-0.78 from
iteration 100 on, then stayed flat. The no-regime ablation followed the same curve. Most of what was learned is
regime-agnostic.

**The DIRECT-style baseline** (a simplified re-implementation, a lower bound on DIRECT) is not a strong reference
either. It ties TypiClust on asymmetric noise, is +0.026 ahead on symmetric noise, and is 0.012 behind on the long
tail, where Coreset is far ahead.

## What this means

- The A2 negative (a learned policy does not beat the strongest simple rule on clean pools) extends to hard pools. The
  per-regime best fixed rule (Coreset for the long tail, Margin for noise) beats every adaptive method tested here,
  learned or hand-designed, by 0.03-0.05 AUC.
- The cheaper path to the headroom step 1 found is regime *detection* plus a fixed rule, not a learned acquisition
  function. The step-1 data already says which rule to pick per regime.
- The ViT-L/14 and ViT-g/14 replications of step 2 were cancelled before they started. The pre-stated rule closes the
  direction on the ViT-B result, and the larger backbones make TypiClust stronger, not weaker.
- Missing baseline: the ICML 2026 foundation-model-prior method (arXiv 2606.07630) was not re-implemented. With the
  learned policy failing against simple rules, that comparison is no longer needed for this verdict.

## Caveats

- One backbone (ViT-B/14), one meta-training recipe (300 GRPO iterations, no behaviour cloning, no hyper-parameter
  search). A better-tuned policy might do better. The pre-stated bar did not allow tuning on the evaluation pools.
- Under asymmetric noise the seed spread is large (std 0.04-0.07 AUC), so contrasts there are noisy.
- The DIRECT-style arm keeps DIRECT's two main ideas but not its noise-robust agnostic-AL search.

## Figures

### 1. AUC by method, linear readout
The learned policy (dark green) is never the best bar. Coreset owns the long tail; Margin owns both noise regimes.

![AUC linear](fig1_auc_linear.png)

### 2. AUC by method, label-propagation readout

![AUC lp](fig2_auc_lp.png)

## Step 3 (2026-12-02): detect the regime, then apply a fixed rule — S1 FAIL, S2 FAIL, B7 closed

Step 2 left one lever, which was not a learned policy: classify the regime from the labelled set, then hand the
round to the fixed rule that wins in that regime. `b7_switch.py` calibrates both the rule map and a 4-way logistic
regime classifier only on 48 synthetic tasks built from CIFAR-100 classes 0-49. It then runs on the same three pools,
with 10 seeds, on ViT-B/14 and ViT-L/14 features. `switch_oracle` gets the true regime, which separates detector
errors from rule-map errors.

Pre-stated (linear readout): **S1**, `switch` beats TypiClust by ≥ 0.01 on ≥ 8/10 seeds on ≥ 2 of 3 tasks and is
never > 0.005 worse; **S2**, it is within 0.01 of the best fixed rule on every task.

| Backbone | Task | switch − TypiClust (wins) | oracle − TypiClust (wins) | switch − best fixed rule |
|---|---|---|---|---|
| ViT-B | long tail | −0.010 (0/10) | +0.028 (10/10) | −0.038 (vs Coreset) |
| ViT-B | sym 40 % | +0.066 (9/10) | +0.034 (8/10) | +0.021 (vs Margin) |
| ViT-B | asym 40 % | +0.022 (6/10) | −0.000 (2/10) | +0.015 (vs Margin) |
| ViT-L | long tail | +0.000 (2/10) | +0.033 (10/10) | −0.033 (vs Coreset) |
| ViT-L | sym 40 % | −0.000 (0/10) | −0.000 (0/10) | −0.060 (vs Margin) |
| ViT-L | asym 40 % | −0.003 (2/10) | 0.000 (0/10) | −0.062 (vs Margin) |

- **S1 FAIL on both backbones** (1 and 0 task hits). **S2 FAIL**: the switch is 0.03-0.06 below the best fixed rule
  on the long tail on both backbones, and on both noise tasks on ViT-L.
- **Two separate failures.**
  - *The detector.* The 4-way classifier reaches only 74-76 % accuracy on its own synthetic training tasks. On the
    100-way long-tail pool it says "long tail" in only 5/110 (ViT-B) and 4/110 (ViT-L) rounds. Every other round it
    calls noise. The imbalance features were learned on 10-way tasks and do not carry to 100 classes. It also mixes
    up the two noise types: it calls the asymmetric pool "symmetric" in 78/110 and 99/110 rounds.
    With the true regime, the same rule map would have gained +0.028 / +0.033 on the long tail, 10/10 seeds.
  - *The rule map.* On ViT-L the synthetic tasks pick TypiClust for symmetric noise, but on the real pool Margin is
    better by 0.06. Under asymmetric noise the synthetic tasks pick TypiClust on both backbones, while Margin wins on
    the ViT-L pool. So even the oracle passes S1 only on ViT-B (long tail and sym), and it fails S2 everywhere except
    the long tail.
- The ViT-B noise gains are luck, not detection. On the symmetric pool the switch runs TypiClust in round 1, then
  BADGE, and that sequence beats both pure rules (+0.066). On the asymmetric pool its gain (+0.022, 6/10) comes from
  *mis*-detecting symmetric noise and running BADGE. Neither gain replicates on ViT-L, where the rule map sends
  both noise regimes to TypiClust.

**Decision.** B7 is closed. In this setup, picking an active-learning rule from cheap labelled-set statistics does not
beat TypiClust reliably. The fixed rules' strengths are real (Coreset on long tails, Margin under noise), but neither
a learned policy (step 2) nor a calibrated switch (step 3) finds them without peeking at the evaluation pools.

![switch](fig3_switch.png)
