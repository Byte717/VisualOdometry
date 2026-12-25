# Partition-and-merge (idea 1) and gradient-importance compression (idea 2): pre-registered tests

Written 2026-12-23, before any experiment below was run (only `code/calibrate.py` ran, to size the tests).
Owner's request, verbatim summary: explore (1) probing a weak (~80%, 1:1 binary) model with a tiny
SVM / decision tree / kernel method to cut its weight space and its data into unique chunks, train the
chunks in parallel on n nodes, put the weights back together, and possibly feed weights / intermediate
results back in as inputs; (2) record per-layer gradients during backprop, find the layers whose updates
help most, and use that to compress the model while keeping or improving accuracy; plus any other idea.
**No internet in this session**: prior work is cited from memory and marked unverified.

## 0. Ground rules for every experiment
- Data: synthetic (`planted`, `global`) or sklearn's bundled 8x8 digits (`digits2` = {0..4} vs {5..9},
  `digits10`). No downloads. Splits from `code/common.py`. Tuning and all analysis on **val**; **test is
  read once per (method, seed)** in the final runs. Tuning seeds 100-102, final seeds 0-9 unless stated.
- `planted`: 4 hidden sub-populations, each with its own linear rule (a positive control: structure
  that partitioning *should* find). `global`: one curved rule, no sub-populations (negative control).
  The true sub-population id `g` may be used for diagnostics only, never for training or routing.
- Compute: CPU, 1 thread, `nice -n 15`, at most 2 processes per experiment at once, at most about 40 min
  of wall-clock per experiment. Record runtime. Python: `/Users/<owner>/.venvs/orin/bin/python`
  (read-only use; nothing installed).
- Every number in a report names its task, regime, seeds, split and whether it is raw or tuned.
- Verdict words: **WORKS** / **FAILS** / **UNCLEAR**, by the marks below. A failed idea is a result.
- Statistics: paired per-seed differences against the named baseline, mean with a 95% bootstrap CI over
  seeds (`common.paired_ci`). Default marks: WORKS if mean >= +0.5 accuracy points and CI lower > 0;
  FAILS if CI upper < +0.5 (a 0.5-point gain is ruled out); UNCLEAR otherwise.

## E0. Exact checks of the theory (no learning noise)
- E0a. Least squares / ridge split over K shards (random and clustered). Merge by plain average vs
  Gram-weighted average W = (sum_j X_j^T X_j + lam I)^-1 sum_j (X_j^T X_j + lam I/K) W_j ("RegMean").
  Claim: Gram-weighted merge equals the full-data solution to float precision for ANY partition; plain
  average does not (gap grows with shard heterogeneity).
- E0b. Logistic regression: shard optima merged by plain and Hessian-weighted averaging; distance to the
  full-data optimum, and how much one full-data Newton step from the merge recovers.
- E0c. First-order interference: from the base MLP, one small SGD step on shard j changes the mean loss
  on shard k by approximately -eta * gbar_k . gbar_j (gbar = mean loss gradient of a shard). Check the
  prediction against the measured change for eta -> 0 and report relative error.

## E1. Split, train in parallel, merge (idea 1 core)
- Tasks: planted, global, digits2. Regimes: **under** (MLP [32,32]; [16] on digits2; base = first
  checkpoint with val acc >= 0.80) and **cap** (smallest width in {2,3,4,6,8} whose converged val acc on
  the tuning seeds is closest to 0.82; base = converged).
- K = 4 nodes. Local budget T = 500 SGD(momentum 0.9) steps of batch 64 per node. Rounds R in {1, 5}
  (R = 5: merge every 100 steps, restart all nodes from the merge).
- Partitions of the TRAIN set, built from the base model and train data only:
  `random` (IID); `kmeans-x` (inputs); `kmeans-h` (base hidden activations); `tree-err` (decision tree,
  max K leaves, min leaf 5%, on hidden activations predicting base correctness); `svm-diff` (RBF-SVM
  predicting base correctness; K quantile bins of its decision value = difficulty strata);
  `weightclust` (spectral clustering with an RBF kernel of layer-1 neurons' incoming weights; data to the
  neuron group with the highest normalised mean activation); `coclust` (spectral co-clustering of the
  sample x layer-1-neuron activation matrix: data blocks and neuron blocks); `ntk` (spectral clustering
  of the cosine similarity of per-example loss gradients of the base model, affinity max(cos,0); the
  owner's "kernel trick" in its most literal form: the neural tangent kernel).
- Merges: `avg`; `sum` (task arithmetic, lambda = 1); `lam` (one scalar lambda in {1/K, 0.5, 0.75, 1,
  1.5} picked on val); `fisher` (diagonal-Fisher-weighted average); `disjoint` (weightclust and coclust
  only: node j updates only its layer-1 neuron rows and their layer-2 columns, merge = concatenation);
  `route` (keep the K specialists, a decision tree on x picks one per input; K x parameters, flagged);
  `softmix` (input-conditioned weights theta(x) = theta0 + sum_j a_j(x) Delta_j, a = router probabilities).
- Baselines at equal total examples (K*T*64): `dp` data-parallel (T steps, batch K*64, comm every step);
  `serial` (K*T steps, batch 64, one node); `localsgd` (= random + avg with R = 5).
- LR grid {0.01, 0.03, 0.1, 0.3} per (task, regime, method), chosen on val with the tuning seeds.
- **H1.1** (the owner's main claim): some probe partition + merge (one model, same size) beats `dp`.
  Marks as in section 0, per task and regime; the best of the many arms is chosen on val with the tuning
  seeds, then confirmed once on the final seeds (no picking on test).
- **H1.2** structure matters: best probe partition beats `random` with the same merge and R.
- **H1.3** routing (`route`, `softmix`) beats `dp`. Expected WORKS on planted; reported with its K x params.
- **H1.4** the first-order cross-shard gradient alignment c = sum_{j!=k} gbar_j.gbar_k / sum_j |gbar_j|^2
  (from E0c) predicts the best merge: avg when c is near 1 (IID shards), sum when c is near 0
  (orthogonal shards). Reported as Spearman of c with the val-picked lambda and with merged accuracy.
- Prior expectation, written before running: H1.1 FAILS on global and digits2 (merging cannot beat
  equal-compute joint training unless joint training suffers gradient conflict); H1.2 possibly WORKS for
  `ntk`/`disjoint`; H1.3 WORKS on planted-cap.

## E2. Feeding weights / intermediate results back as inputs (idea 1.2)
- Tasks planted, global, digits2; regimes cap and mid (width 8, trained to convergence). Fixed steps,
  LR tuned on val.
- E2a region id as an extra input: model([x, onehot(r(x))]), r = k-means on a base model's hidden layer
  (fit on train). Controls: same input with the region ids shuffled; plain model widened to equal params.
- E2b stacking: the base model's out-of-fold logit fed as an extra input (cross-fitted on train).
- E2c self-feedback: weight-tied recurrence h_t = relu(W1 x + U s_{t-1} + b), s_t = W2 h_t, 3 passes,
  loss on the last pass; vs 1 pass with equal params (U unused); vs an untied 3-layer net of equal params.
- **H2.x** each arm vs its equal-param plain baseline, marks as in section 0.

## E3. Does gradient "usefulness" find the compressible layers? (idea 2 core)
- Nets: MLP 5 x [64] on digits10, planted, global; CNN (3 conv 3x3 layers 16/32/32 ch + linear) on
  digits10 as 1x8x8 images. 10 seeds each. Fixed steps and LR (picked on val with tuning seeds).
- Per-layer scores recorded **during training**: `gn` mean |g_l|^2 (raw and per weight); `lca_tr` sum of
  g_l(t).dtheta_l(t) (loss-change allocation on the train batch); `lca_va` the same with a val-batch
  gradient every 10 steps against the 10-step parameter change ("pushes toward lower val loss");
  `gsnr` gradient signal-to-noise (mean^2/var over 8 minibatches, late training); at the end `taylor`
  sum |w g| on val and `fisher` sum g^2 on val.
- Non-gradient baselines: layer index, #params, |W|_F, stable rank |W|_F^2/|W|_2^2, effective rank of the
  layer's output activations.
- Truth per layer (val): mean accuracy drop when that layer alone is SVD-truncated to rank fractions
  {0.05, 0.1, 0.25, 0.5} (`G_rank`) or magnitude-pruned to {50,75,90,95}% sparsity (`G_prune`); conv
  kernels reshaped to (out, in*k*k).
- **H3.1** a gradient score predicts G better than the best non-gradient baseline: paired difference of
  per-seed Spearman correlations, WORKS if mean >= 0.2 and CI lower > 0, FAILS if CI upper < 0.2.
- **H3.2** the owner's direction: high-usefulness layers (or their neighbours, l +- 1) are the MORE
  compressible ones (negative Spearman of usefulness with G). Reported as the sign and CI of the mean
  Spearman, for the layer itself and for its neighbours. Prior expectation: the opposite sign for the
  layer itself.

## E4. Spend a compression budget by gradient usefulness (idea 2 applied)
- E3's trained nets. Keep 25% and 10% of hidden weight parameters by low-rank factorisation (rank r of
  an m x n layer costs r(m+n)) and by unstructured pruning.
- Allocations: uniform; global magnitude / global normalised singular-value threshold; proportional to
  usefulness (`lca_va` and `taylor`); inverse; 10 random allocations (control); greedy oracle on val
  (reference only). Test accuracy with no fine-tuning and after 300 fine-tuning steps (same for all).
- **H4** usefulness-proportional beats both uniform and global-magnitude at the same budget (marks of
  section 0 against each).

## E5. Using gradient usefulness while training ("teach the model better")
- Small-data regime where overfitting exists: digits10 with 300 train examples; planted with 500.
  20% of the train set is held out as a **guide** split for usefulness; val stays for selection only.
  Baselines: plain training on train-minus-guide AND on full train (equal data).
- E5a usefulness-gated layer LR: every 10 steps cos(g_train,l, g_guide,l); `gate` lr x 1[cos > 0],
  `scale` lr x (1 + cos); control: random gating with the same gated fraction.
- E5b capacity reallocation: MLP 4 x [48]; every 300 steps move 4 neurons from the lowest- to the
  highest-usefulness layer (new neurons: zero outgoing weights, function-preserving). Controls: fixed
  net, random moves, inverse moves. Report final params.
- E5c gradient-guided freezing: freeze a layer once its usefulness falls below 10% of its peak; report
  backward compute saved and accuracy; control: freezing in a fixed bottom-up schedule with equal saving.
- **H5** an arm gains >= 0.5 points over its matching baseline (marks of section 0), or (E5c) saves >= 20%
  of backward compute at <= 0.3 points loss (CI on the loss below 0.3).

## Outputs
Per experiment: `code/eN_*.py`, `results/eN_*.jsonl` (append-only, flushed), `RESULT_EN.md` (question,
exact commands, code identity, config, seeds, runtime, tables with CIs, verdicts by these marks,
deviations from this spec, surprises). Final synthesis: `REPORT.md`.
