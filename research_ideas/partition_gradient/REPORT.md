# Partition-and-merge and gradient-guided compression: what held up

2026-12-23. Small CPU experiments on this Mac (synthetic tasks and sklearn's bundled 8x8 digits), no
GPU, no downloads, **no internet** (all prior work is cited from memory in `THEORY.md` and marked
unverified). Every hypothesis and its pass/kill marks were written down before the run (`SPEC.md`,
`SPEC_E6.md`); every experiment group was re-run and checked by an independent reviewer agent.
Verdict words: **WORKS** (gain >= 0.5 points with the 95% CI above 0), **FAILS** (a 0.5-point gain is
ruled out), **UNCLEAR** (neither). Accuracies are test accuracy over 10 seeds unless stated.

## 1. Bottom line

**Idea 1 (probe a weak model, cut data and weights into chunks, train the chunks on n nodes, merge back).**
1. Merging the chunks back into one model of the same size **did not beat ordinary data-parallel training
   at equal compute** (E1: with a probe split, FAILS in 5 of 6 settings and UNCLEAR in 1; the only win,
   +1.5 points on a tiny over-fitted net, used a *random* split and comes from weight averaging acting
   as a regulariser).
2. The probes (k-means, decision tree, RBF-SVM, kernel clustering of neurons, co-clustering, gradient
   kernel) **do find real structure**: on the task with 4 planted sub-populations they recover them
   exactly. But **finding the true structure made merging worse**, not better (planted: -6.6 points vs
   data-parallel), because every node also moves the parameters all chunks share.
3. Keeping the chunks apart as routed specialists (a mixture of experts) helps only when the data really
   has separate sub-populations and the model is short of capacity. At 4 x the parameters it beat
   data-parallel in 2 of 6 settings. One dense model given the same 4 x parameters (and somewhat more
   compute) beat routing clearly in 2 of 3 settings (by 3.1 and 12.7 points; on planted -4.0 [-10.5, +0.3],
   UNCLEAR; E1y, exploratory). At equal parameters, routed experts won on the planted task only (+2.3,
   confirmed on fresh seeds: +2.9; E6e) and lost elsewhere (-3.6 to -14.8).
4. Feeding intermediate results or region ids back in as inputs **did not beat a plain model with the
   same number of parameters** (E2: 1 WORKS, 7 FAILS, 7 UNCLEAR; the one win rests on 2 seeds and vanishes
   once the extra base model is counted; several FAILS are fragile to the choice of baseline width).
   Feeding a net's own scalar output back for an odd number of passes cannot change its decision while
   the ReLU pattern stays fixed or the feedback is monotone (proof in E2 section 6); outside those cases it
   can (the reviewer built a counterexample), but in 30 trained nets it changed 0% of decisions.
5. Theory that did hold exactly: merging is a solved problem for quadratic losses. Weighting each chunk by
   its curvature (Gram / Hessian) recovers the full-data answer to 1e-14 for any partition (E0a), while a
   plain average does not. To first order, any merge equals data-parallel training with some step size,
   so a merge can save communication but cannot beat joint training of the same model.

**Idea 2 (record per-layer gradients, find the "useful" layers, compress accordingly).**
6. Per-layer usefulness is measurable (loss-change allocation) and ranks layers consistently, but it
   **mostly re-discovers layer depth and size**: it did not predict compressibility better than those
   (E3, H3.1 FAILS in 7 of 8 pre-registered cells).
7. **The direction is the opposite of the guess**: the layers whose updates helped most are the *least*
   compressible (6 of 8 cells), and budgets that compress them *less* win (E4, 7 of 8 pooled cells).
   This is largely depth and size again: within a layer, across seeds, usefulness says almost nothing.
   Usefulness-proportional budgets beat a uniform split often; against the standard single global
   threshold they FAIL for pruning, and for low rank one variant (Taylor saliency) WORKS at 25% kept while
   the loss-change variant is UNCLEAR (H4 WORKS in 2 of 16 single cells).
8. Using usefulness while training (gate layer learning rates, move neurons between layers, freeze
   layers) gave **no accuracy gain** (E5: every arm FAILS or UNCLEAR). Holding out 20% of the data to
   measure usefulness cost 1.2-2.1 points, more than any mechanism recovered. Freezing saved about 90% of
   the backward work at -0.3 to -0.4 points (UNCLEAR), but on planted the *order* explains it: a fixed
   top-down schedule (output layer first), with no gradient signal at all, did as well (exploratory, post
   hoc).
9. **Where recorded gradients do pay: as a metric inside each layer, not as one score per layer.**
   Compressing each layer in the metric of its recorded input and output-gradient statistics
   (Kronecker / K-FAC metric) beat plain SVD (E6c: WORKS on 2 of 3 tasks). Two new ideas worked strongly:
   **store the random start as a seed plus a low-rank copy of what training added** (E6a: at 10% rank,
   85% vs 13% on digits10, 68% vs 57% planted, 77% vs 73% global), and combine it with that metric
   (E6d `kfac-greedy`: about 19% of the weight values, level with the uncompressed net on 2 of 3 tasks).
10. Honest limit: on these small tasks, **a small net trained from scratch at the same storage beats every
    post-hoc compression** (E6f, FAILS 3/3). The compression results tell which post-hoc method keeps
    most when retraining small is not an option (a large pretrained model); they do not show that
    compressing beats training small.

## 2. Everything that was tested

| id | question | result (primary verdict) | report |
|---|---|---|---|
| E0a | Gram-weighted merge = full ridge solution for any split? | WORKS, error <= 9e-15 in 40 cases | `RESULT_E0.md` |
| E0b | Hessian-weighted merge for logistic regression | closer than plain average in 14/15; plain average + Newton step diverges on clustered splits | `RESULT_E0.md` |
| E0c | first-order cross-shard interference formula | WORKS (slope 1.00, error 0.3% at eta 1e-3) | `RESULT_E0.md` |
| E1 H1.1 | best probe split + merge beats data-parallel | FAILS 5/6; 6th: random split WORKS, probe split UNCLEAR | `RESULT_E1.md` |
| E1 H1.2 | probe split beats random split | FAILS 6/6 | `RESULT_E1.md` |
| E1 H1.3 | routing (4 x params) beats data-parallel | WORKS 2/6, UNCLEAR 1/6, FAILS 3/6 | `RESULT_E1.md` |
| E1 H1.4 | gradient alignment says when to sum vs average | not supported (average picked 402/460, sum 2/460) | `RESULT_E1.md` |
| E2 | region id / stacking / self-feedback as inputs | 1 WORKS, 7 FAILS, 7 UNCLEAR | `RESULT_E2.md` |
| E3 H3.1 | gradient score predicts compressibility better than depth/size | FAILS 7/8 | `RESULT_E34.md` |
| E3 H3.2 | useful layers are the more compressible ones | opposite sign in 6/8 | `RESULT_E34.md` |
| E4 | budget by usefulness beats uniform and global threshold | WORKS 2/16 cells; pooled: pruning FAILS, low rank mixed | `RESULT_E34.md` |
| E5 | usefulness while training (gate, move, freeze) | no accuracy gain (FAILS / UNCLEAR); freezing saves compute, order explains it | `RESULT_E5.md` |
| E6a | seed + low-rank update vs low-rank weights | WORKS 3/3 (rho 0.1) | `RESULT_E6.md` |
| E6b/E6e | 4 routed experts at equal parameters | planted: UNCLEAR, then WORKS with collapse restarts; others FAILS | `RESULT_E6.md` |
| E6c | compress in the recorded-gradient (K-FAC) metric | WORKS 2/3, UNCLEAR 1/3 | `RESULT_E6.md` |
| E6d | rank budget by gradient energy | FAILS / UNCLEAR / WORKS; metric-greedy best mean 6/6, clearly ahead of the runner-up 3/6 | `RESULT_E6.md` |
| E6f | best post-hoc compression vs small net from scratch | FAILS 3/3 | `RESULT_E6.md` |

Figures: `figures/e1_summary.png` (idea 1 in one picture), `figures/e6_compression.png` (compression),
`figures/e1_c_vs_merge.png` (H1.4). Each has its data beside it.

## 3. Idea 1 in detail

**Setup.** A small MLP trained to 80% validation accuracy on a 1:1 binary task ("weak base"), or a
capacity-starved small net ("small net"). K = 4 nodes, 500 local steps each, merged once or every 100
steps. Eight ways to cut: random, k-means on inputs, k-means on hidden activations, a decision tree that
predicts the base model's mistakes, an RBF-SVM difficulty score, spectral clustering of layer-1 neurons
by an RBF kernel on their weights (the "kernel trick on the weight space"), co-clustering of examples and
neurons, and spectral clustering of the network's own gradient kernel. Merges: average, sum, a tuned
scale, Fisher-weighted, disjoint neuron blocks, routing, input-conditioned weight mixing. Baseline:
data-parallel training with the same total number of training examples.

**Why merging loses even with the right cut** (E1 section 6.2). With the planted task cut exactly along
its 4 sub-populations, each node's gradient is orthogonal to the others at the start (alignment about 0),
which by the first-order argument makes "sum" the right merge. In practice "sum" was far worse than
"average" in every partition, because after 500 local steps every node has also moved the shared output
layer, biases and shared hidden units far outside the first-order regime. Summing overshoots them;
averaging keeps only a quarter of each node's specific progress. Giving each node its own block of
neurons does not escape it: the blocks still add up in the next layer. **This is the same obstacle the
owner's X11 "coupled weight groups" plan faces**: coupling runs through shared parameters, so it must be
measured on them (THEORY section 1.4 links the two through the per-example Jacobian).

**A prediction that held.** Before E1 ran, `THEORY.md` predicted that clustering by *loss* gradients
would cut the data by label (the residual's sign flips with the label). E1 found 219 of 240 such shards
nearly single-class; the label-free *output*-gradient kernel recovered the sub-populations instead.

**What the probe is good for.** Telling routing where to send inputs, when sub-populations are real. It
adds no information the network lacks (it sees the same inputs), and as an extra input (E2a) it did not
help.

## 4. Idea 2 in detail

### 4.1 Usefulness versus compressibility (E3, E4)
Scores recorded during training: gradient norms, loss-change allocation on train and validation
batches (the most direct form of "pushed the model in the right direction"), gradient signal-to-noise,
Taylor and Fisher saliency. Truth: the accuracy drop when one layer alone is truncated in rank or pruned.
Result: on the binary tasks almost every score falls with depth, and so does the damage of compressing
the layer, so scores and depth rank layers identically; the 10-class nets and the CNN do not change the
picture (E3 section 4). Removing depth (within-layer, across-seed correlation) leaves almost no signal.
The loss-change allocation itself is coarse: on digits the whole of it is earned in the first 10% of
training, and on the binary tasks the 10-step windowed integral does not add up to the real change of the
validation loss (E3 section 4.2).

### 4.2 Recorded gradients as a metric (E6)
The useful object is not one number per layer but the two second-moment matrices per layer: of its
inputs (forward pass) and of its output gradients (backprop). They define the metric in which a weight
change hurts the loss. Truncating in that metric, and storing the random start as a seed plus a
low-rank update, gave the best post-hoc compression of all arms tried (see `figures/e6_compression.png`).
The reviewer's caveats (in `RESULT_E6.md`): which side of the metric matters depends on the task; part of
digits10's huge gap comes from its 10-class output layer being cut to rank 1 in every arm (the primary gap
stays +73.9 with that layer kept whole); and the gradient energy per layer is almost a function of depth
here, so "more gradient, more rank needed" is not separable from "earlier layer".

### 4.3 Usefulness while training (E5)
Data-poor regime (digits10 with 300 examples, planted with 500), 20% held out as a "guide" for measuring
usefulness. After review (`RESULT_E5.md` v2), usefulness is an exact line integral whose per-layer parts
add up to the measured guide-loss change.
- Gating or scaling each layer's learning rate by train/guide gradient agreement: no gain (the one
  borderline planted result, +0.46 [+0.01, +0.87], vanished on 20 fresh seeds: +0.05 [-0.31, +0.41]).
- Moving neurons from the least to the most useful layer: no gain over a fixed net or random moves; it
  beats moving them the opposite way on digits10 (+0.92 [+0.11, +1.81]) but not clearly on planted
  (+0.51 [-0.07, +1.06]).
- Freezing a layer once its usefulness drops: about 90% of weight-gradient work saved at -0.36 / -0.30
  points (compute mark UNCLEAR). Measuring usefulness to the accuracy used here cost about 23
  guide-gradient evaluations per 10 steps on planted, leaving a net saving of only 3.5% (a cheaper,
  less exact rule would cost less). A fixed top-down schedule needs none of this and did at least as well
  (exploratory and post hoc, on test splits already read: top-down minus bottom-up +3.9 [+2.9, +4.8] on
  planted).
- A measurement lesson that also touches E3/E4: early in training on planted, "which layer was most
  useful" is not well defined. The total is right, but splitting it between layers along the straight
  10-step chord or along the actual SGD path gives different answers (first decisions agree in 1 of 10
  seeds). E3's windowed score `lca_va` (used by E4's `prop_U` arm) has the same weakness, which E3's
  builder measured (section 4.2 of `RESULT_E34.md`); the Taylor, Fisher and gradient-norm scores do not.

## 5. What links the two ideas
Both ideas run on the same two per-layer matrices (input second moment S_h, output-gradient second
moment S_g) and the per-example Jacobian. Merging K copies of a layer (idea 1) and compressing one copy
(idea 2) are the same weighted least-squares problem in the metric S_g (x) S_h; the experiments say that
this metric, not the partition and not a per-layer score, is where the value is. Details and worked
examples: `THEORY.md`.

## 6. New ideas from this session
| idea | status |
|---|---|
| Seed + low-rank update instead of low-rank weights | tested, strong post-hoc win (E6a); loses to a small net trained from scratch on easy tasks (E6f) |
| Compress in the recorded-gradient (K-FAC) metric, greedy across layers | tested, best post-hoc arm (E6c, E6d) |
| Gradient-kernel partition, label-free version | tested: finds sub-populations, but merging them still loses (E1 `ntk-f`) |
| Equal-parameter routed experts with collapse restarts | tested: works only with real sub-populations (E6e) |
| Average vs sum chosen by measured gradient alignment | not supported beyond tiny steps (E1 H1.4, E1x) |
| Jacobian co-clustering to cut data and parameters together (bridge to X11) | proxy only (`coclust` + `disjoint`), which lost |
| Closed-form per-layer merge weights from S_g, S_h; a weight-space reader that predicts merge success | not tested |

## 7. What I would do next
1. **The one result worth scaling**: seed + low-rank update, truncated in the K-FAC metric, on a real
   fine-tuned model, against LoRA-style training of the same rank and against standard activation-aware
   compression. This needs a literature check first (I could not search: parts of it may be known, e.g.
   Fisher-weighted SVD and LoRA) and a GPU plan the owner approves; nothing was run on a GPU here.
2. If the goal of idea 1 is **faster parallel training**, test it in the form theory supports: random
   (IID) shards, curvature-weighted merges (Fisher / RegMean), and count communication rounds to reach
   data-parallel accuracy. Probe-based shards are counterproductive for merging.
3. If the goal is **a better model**, the evidence points to jointly trained routing (a mixture of experts
   with a learned gate) on data with real sub-populations, compared at equal parameters and equal compute
   against a dense model, not to post-hoc probes.
4. Fold the held-out "guide" data back into training (E5 lost 1-2 points just by holding it out).

## 8. Limits
Toy scale (MLPs of a few thousand to 20,000 weights, one small CNN), easy tasks, CPU only, 10 seeds;
"layers" means 4 to 6 per net, so the layer-level correlations rest on 4 architectures. Results at this
scale do not establish anything about large models; they rule out some mechanisms and point to others.
The planted task is a constructed positive control (k-means on inputs finds its groups exactly).

## 9. Files
`SPEC.md`, `SPEC_E6.md` (pre-registrations) · `THEORY.md` (math, worked examples, prior work from memory) ·
`RESULT_E0.md` ... `RESULT_E6.md` (per-experiment reports with commands, code identities, deviations) ·
`verify/` (independent reviews and reproductions) · `code/` (all scripts; shared test bed `common.py`) ·
`results/` (append-only JSONL records) · `figures/` · `logs/`.

## 10. Addendum 2026-12-24: literature check and follow-up
- A separate chat with web access checked sections 4.2, 6 and 7 against the sources
  (`LITERATURE_CHECK.md`). Both "new ideas" in section 6 that worked are **previously published**:
  seed + low-rank update (Schuessler et al., NeurIPS 2020; ERE 2023) and truncation in the K-FAC metric
  with greedy allocation (GFWSVD 2025, KFAC-SVD ICML 2026, Zhang et al. 2016). Only their combination was
  not found; its value, if any, is empirical. Section 7's guess at the closest prior work ("Fisher-weighted
  SVD and LoRA") should read GFWSVD / KFAC-SVD and Schuessler et al. / ERE. Citation fixes: `THEORY.md`
  section 5.
- Follow-up experiments on this line: `SPEC_E7.md` (pre-registered 2026-12-24) and `RESULT_E7*.md`.
- The owner's idea 2 as they meant it (feed a later layer's output back into an earlier layer) is a
  separate study: `../backward_threading/`.

## 11. Addendum 2026-12-24: results of E7 (seed + low-rank update, continued)

Three pre-registered groups (`SPEC_E7.md`). Each was built by one agent and checked by an independent
reviewer. The reviewer recomputed every number and reran samples of the runs with independent code. E7b and
E7c each had a second review round after a repair. No pre-registered verdict changed in any review. What
changed were stated explanations, listed in each RESULT's review sections. Test accuracy, final seeds 0-9;
differences are in accuracy points as mean [95% CI] over seeds.

**E7a: when does keeping the seed pay?** (`RESULT_E7a.md`) This is a sweep over training steps, learning
rate, weight decay and width (13 configurations per task). Adv is seed + K-FAC-truncated update minus
K-FAC-truncated W, both with greedy allocation, at 10% of the values.
- The primary guess, that the advantage shrinks as W moves further from W_0, is **not supported**.
  Spearman(Adv, R) is -0.28 / +0.06 / +0.61 on digits10 / planted / global. The pre-registered word is
  "contradicted", but that call is fragile; see the review notes in section 9 of the RESULT.
- **Weight decay reverses the advantage.** On digits10 at decay 3e-2: kfac-W 0.952, seed+kfac-dW 0.527,
  Adv -42.5 [-47.1, -38.2]. Decay makes W low rank (relative 90%-energy rank 0.57 -> 0.14) and Delta W
  nearly full rank (0.28 -> 0.57).
- Without decay the advantage held under long training: at 8 x steps, +22.9 on digits10 and +2.3 on planted.
  It vanished where compressing W is already lossless: wide nets, and planted and global at the E6 recipe.
- Against greedy kfac-W, E6a's large gains on planted and global (+11.2, +3.2 against uniform plain SVD)
  shrink to +0.7 and -0.2. Most of E6a's gain there came from a weak baseline.

**E7b: equal stored bytes** (`RESULT_E7b.md`) All arms get the same weight bytes; the primary budget is 5% of
the dense net.
- Keeping the seed beats compressing W in the same metric: +23.9 (digits10), +5.7 (planted), +4.8 UNCLEAR
  (global).
- The K-FAC metric beats input-side-only whitening (+7 to +10) and the plain spectrum of Delta W (+7 to +8)
  on all three tasks.
- The loss-greedy allocator (LEMS-like) adds nothing over sigma^2-greedy: UNCLEAR on all three tasks.
- **Quantising the factors pays most.** int8 factors carry about 3.7 x the rank in the same bytes: +47.5,
  +27.3 and +21.6 points over fp32 factors.
- Against a small dense net trained from scratch at the same bytes (HB6): WORKS on digits10 (+4.0), UNCLEAR
  on planted, FAILS on global. On digits10 the win comes from the int4 post-hoc arm itself; recovery tuning
  adds +0.0. On planted, a small net trained longer than the SPEC's grid allowed beats the tuned arm by
  1.6 points (review round 2). Biases are not counted in the budget; the post-hoc arm's extra bias bytes
  equal 26-29% of the budget.

**E7c: choose the low-rank part with gradients before training** (`RESULT_E7c.md`) The seed is kept, and
only low-rank factors are trained.
- The primary test (gradient-chosen ranks and directions vs a standard LoRA start) WORKS on all three tasks.
  A control that only spends the whole budget, with random directions, explains all of the gain on global
  and most of it on planted.
- At equal spend, gradient-chosen ranks add nothing. Gradient-chosen directions add about +1 point on
  digits10 (pooled over 20 seeds) and nothing on planted or global.
- No gradient-chosen arm beats a small dense net of equal size on digits10 or planted. On global, warm-proj
  wins (+0.7 [+0.3, +1.1]), but the win is UNCLEAR on fresh seeds and its recipe sits next to divergence.
  The SPEC said that any HC2 WORKS marks the setting worth a GPU plan. By that rule this setting qualifies,
  but the evidence is weak. Nothing was run on a GPU. It is the owner's call.

**Overall, for the owner's direction** (compress a trained net as seed + a low-rank update chosen with
gradient information):
- In these small MLPs the K-FAC-chosen update is clearly the best way to pick the low-rank part, and int8 or
  int4 storage of the factors matters more than any allocator.
- The seed pays only when the trained W is not itself compressible, and weight decay removes it.
- At equal bytes, it beats a small net trained from scratch only on one task (digits10).
- Both parts are published methods (section 10). The combination has now been measured under fair controls,
  and its value here is task-dependent.
- The natural next test is a real model trained without weight decay, where an equal-bytes comparison to
  a small model matters. That needs a GPU and the owner's approval.

## 12. Addendum 2026-12-24: E8 (the seed's share under weight decay; precision per layer)

Pre-registered in `SPEC_E8.md` before any run. The two ideas came from reasoning about E7's results, with no
literature search. Each group was built by one agent and checked by an independent reviewer; E8a had a second
review round. No verdict changed in review. Test accuracy, final seeds 0-9, mean [95% CI] over seeds.

**E8a: the seed under weight decay** (`RESULT_E8a.md`)
- Theory (exact): with SGD, momentum mu and coupled L2 decay lambda, the trained weights are
  W_T = a_T W_0 + R_T, where a_T follows a scalar recurrence fixed by (lr, mu, lambda, steps) and R_T is a
  weighted sum of data gradients. For AdamW, a_T = (1 - lr lambda)^T. At E7a's decays 1e-2 and 3e-2,
  a_T is 4e-6 and 6e-18: the net no longer contains W_0, which is why E7a's seed arm collapsed.
- **Subtracting a_T W_0 instead of W_0 (`seedA`) removes the collapse** (HE1, primary, supported on all three
  tasks). On digits10 at decay 3e-2: `seed` 0.527, `seedA` 0.952, compressing W directly 0.952. At the primary
  setting (SGD, 10% of the values) `seedA` is never clearly worse than compressing W. Its gain shrinks with a_T:
  on digits10 +23.5 at a_T 1, +6.3 at 0.30, +1.1 at 0.03, and nothing once a_T < 1e-3.
- **My theory was incomplete** (HE2 and HE3 not supported). In the plain (Frobenius) metric W keeps about
  a_T x W_0, as predicted. In the K-FAC metric it keeps about 1 x W_0 even when a_T is tiny (median projection
  1.02 at a_T 6e-18 on digits10). On digits10 at a_T 0.5-0.7, subtracting the full W_0 beats subtracting
  a_T W_0 by about 4.5 points. Hypothesis (untested): decay shrinks all of W_0, but the gradients rebuild the
  directions of W_0 that the loss depends on.
- **Practical result**: on digits10 the best choice picked on val is strong decay (3e-2) with W compressed
  directly and no seed: +5.7 [+4.1, +7.3] over E7's default (no decay, keep the seed). So E7's large digits10
  advantage for the seed depended on training without decay.
- Under Adam (no decay) the seed pays about as much as under SGD on digits10 (+20.7 vs +23.5); the Adam lr
  picks sit at the grid edge, so this is tentative.
- Outside the primary setting some cells go the other way (for example global at 5% of the values); they are
  listed in the RESULT.

**E8b: the bit width of each layer chosen by the K-FAC model** (`RESULT_E8b.md`)
- Choosing (rank, bits) per layer by exact dynamic programming on the K-FAC predicted loss adds nothing over the
  best single bit width at 5% of the bytes (HE6: +0.0 / -0.1 / -0.3; FAILS, or UNCLEAR on digits10 depending on
  an exact val tie), although it cuts the predicted loss by 4-41%. The K-FAC model tracks the real training
  loss, but test accuracy does not follow.
- Refitting one factor after quantising the other helps at 2 bits (+7.3 digits10, +7.1 global) but 2-bit storage
  stays poor; at 3 bits it helps only on global; at 8 bits not at all.
- Against a small dense net trained from scratch at equal weight bytes: digits10 +2.5 [+1.8, +3.1] at 5% and
  +8.4 at 3.1%; planted -1.7 and global -2.7 (worse). With biases counted the digits10 win is +0.9 to +1.0 at 5%
  and turns into -8.8 at 3.1%. Against a small net stored in int8 it is a tie (+0.2).

**What E8 means for the owner's direction**
- The seed works as a base only for the part of W_0 that the trained net still contains. With decay that part is
  known in one metric (a_T) but not in the metric that matters for the loss.
- On these tasks the strongest single lever was the training recipe (decay), not the seed. The comparisons so far
  also gave the small dense rival no decay and left biases out of the byte count. E9 (`SPEC_E9.md`, running)
  repeats the equal-bytes comparison with every pipeline's decay tuned and every byte counted.

## 13. Addendum 2026-12-24: E9, equal bytes with every method's weight decay tuned

Pre-registered in `SPEC_E9.md` after E8. One builder, one independent reviewer (no blocking issues; 2,011 rows
rerun bit for bit; I recomputed the three primary numbers). Every byte counted (biases in fp32, seed, scales,
one rank byte per layer), 5% of the dense weight bytes, weight decay searched for every pipeline and for the
small rivals, every choice on val with tuning seeds.

| comparison | digits10 | planted | global |
|---|---|---|---|
| HE9 (primary): best compression - best small net trained from scratch | +0.2 [-0.5, +0.9] UNCLEAR | -5.2 [-6.6, -3.8] HURTS | -1.2 [-2.3, -0.3] HURTS |
| HE10: best seed-using pipeline - best pipeline without the seed | -0.0 FAILS | +1.2 UNCLEAR | -1.6 HURTS |
| HE11: small rival with the decay search - without it | +1.6 [+0.8, +2.1] WORKS | 0.0 (same pick) | 0.0 (same pick) |

- The best compressed digits10 net is W itself, trained with decay 1e-2 and compressed in the K-FAC metric at
  4 bits, with no seed. It ties a 20-wide small net stored in int8 that was also trained with decay.
- Over all 18 (accounting, budget, task) cells, compression loses on planted and global in every cell. Its one
  WORKS (digits10, 10% budget) comes from the val-picked rival collapsing on 4 of 10 seeds.
- Once decay is tuned, keeping the seed does not pay: HE10 FAILS in 14 of 18 cells.
- The reviewer checked the obvious ways this could be unfair to compression and found none that changes a
  verdict: the rival is not under-tuned, a finer decay grid gives the same marks, and counting no biases on
  either side gives the same mark words.

**What this closes.** By E9's own rule, the small test bed has no case left for the seed method: at equal bytes,
with decay tuned for everyone, a small net trained from scratch is at least as good as every post-hoc
compression of the 5 x 64 net, and the seed adds nothing once decay is tuned. What survives from E6-E9 is
method knowledge: the K-FAC metric is the right way to choose a low-rank part, quantising the factors matters
more than any allocator, a recipe-derived scale on the seed prevents its collapse under decay, and choosing bit
widths per layer from the K-FAC model does not help. The next stage needs a real network
(`PLAN_NEXT.md`, for the owner's decision).

## 14. Addendum 2026-12-24: E8c, is "the trained W keeps about one W_0 in the K-FAC metric" real?

Pre-registered in `SPEC_E8c.md` as an artifact check, at the team lead's suggestion. Two review rounds; no
pre-registered verdict changed; I recomputed the primary digits10 number (+1.003 [+0.908, +1.101] 10/10).

**What was measured.** For each hidden layer, the projection c of the trained W on its own init W_0, in a metric M:
c = <W, W_0>_M / <W_0, W_0>_M. A null reference is the same projection on an unrelated init W_0' of the same
distribution. At weight decay 3e-2 the recipe leaves a_T = 6e-18 of W_0 in W.

**Result (a toy-scale observation, 5 x 64 MLPs only):**
- On digits10, W projects about 1.0 onto its own init in the K-FAC metric (1.05), the exact true Fisher (1.09) and
  the exact empirical Fisher (0.96), against 0.01-0.05 for an unrelated init, at every damping from 0 to 0.1 and in
  both moment windows. In the plain metric it is 0.05, close to a_T as the recurrence says. Centring the moments,
  adding the bias, dropping the top 10% of examples, or permuting W_0 do not explain it (permuted W_0 gives about 0).
- Scope: the effect lives in a small subspace. On digits10, 16 of the 4,096 K-FAC directions carry 88% of the
  metric weight of W_0 and 64 carry 99.5%; there c(W_0) is about 1, and beyond the top 64 it is about 0.
- Planted is weaker evidence. There the trained net's metric is nearly rank 1 (one direction per layer carries
  about 99%), so c(W_0) is the ratio of two coordinates along one direction. It is stable at about 1.2 across nets
  (sd 0.24), and the pre-registered marks are REAL, but they depend on how the null is drawn: with 40 independent
  nulls the planted mark is REAL in only 7 of 40, and a null rescaled to W_0's metric norm tests little more than
  c(W_0) > 0 there. Global collapsed at this decay (no measurement).
- Caveats: only 5 x 64 MLPs on three small tasks; at decay 0 the K-FAC and exact-Fisher values disagree
  (global 2.04 vs 0.38), so "about one W_0" depends on the metric there; the input layer keeps less.

**Reading (hypothesis, not tested):** weight decay shrinks all of W_0, but the gradients rebuild the few directions
of W_0 that the loss depends on, so the trained net keeps its random start exactly where it matters and nowhere
else. A curve over training (3 nets) fits the first prediction of this hypothesis (c_KFAC about 0.9 already at 10%
of training) but not the second (c_plain stays at 0.05 rather than following a_t). No further experiment is
planned unless the owner asks.

## 15. Closing answer for this line (2026-12-24)
The owner's direction was: store a trained network as its random seed plus a low-rank update chosen with gradient
information.
- **As a compression method, on these small networks, it does not beat the simple alternatives.** With every byte
  counted and weight decay tuned for everyone (E9), a small net trained from scratch is at least as good on all
  three tasks, and keeping the seed adds nothing once decay is tuned.
- **What holds and transfers as method knowledge:** the K-FAC metric is the right way to choose a low-rank part
  (E7b); storing the factors at 4-8 bits matters more than any rank allocator (E7b); a recipe-derived scale a_T
  stops the seed from failing under weight decay (E8a); choosing bit widths per layer from the K-FAC model does not
  help (E8b).
- **One unexpected observation:** in the metric that matters for the loss, a decayed net keeps its random start
  almost exactly in a few dozen directions (E8c), with the caveats above.
- **Next stage** (`PLAN_NEXT.md`, the owner's decision): one test on a ResNet trained from a recorded seed, with
  about 15% odds of a positive result; closing the line now is also reasonable.

**Owner decision, 2026-12-24: the compression line is closed.** The owner chose to close it; the ResNet test in
`PLAN_NEXT.md` was not run. Reopen only if the owner asks.
