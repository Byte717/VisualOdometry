# E6: two extra ideas from the lead (pre-registered 2026-12-23, before running)

Same ground rules, marks and statistics as `SPEC.md` section 0.

## E6a. Compress what the gradients wrote, not the weights
Idea: training adds Delta W = W_T - W_0 to a random start W_0. W_0 can be regenerated from its seed at
no storage cost, and accumulated gradient updates are often close to low rank. So store
seed + a rank-r factorisation of Delta W instead of a rank-r factorisation of W itself.
- Nets: MLP 5 x [64] on digits10, planted, global; 10 final seeds; SGD momentum 0.9, batch 64; steps in
  {2000, 4000} and lr in {0.01, 0.03, 0.1} picked on val with tuning seeds 100-102.
- All layers compressed at once with the same rank fraction rho in {0.05, 0.1, 0.2, 0.3} of each
  layer's full rank (at least 1). Stored values per layer: r(m+n) (+ the seed for the Delta arm);
  biases are kept in full in every arm.
- Arms: `lr-W` (truncated SVD of W); `seed+lr-dW` (W_0 + truncated SVD of Delta W); `prune-W` and
  `seed+prune-dW` (magnitude pruning keeping the same number of stored values; index storage ignored,
  which favours the pruning arms).
- Descriptive: per layer, the energy rank (singular values needed for 90% of squared Frobenius norm)
  of W and of Delta W, and its Spearman with the layer's accumulated gradient energy.
- **H6a** `seed+lr-dW` beats `lr-W` at equal stored values: marks of SPEC section 0, per task, at
  rho = 0.1 (primary) and the other rhos (secondary). Prior expectation: WORKS.

## E6b. Split the capacity instead of the data only: equal-parameter routed experts
Idea: the owner's partition, but with the parameter budget split too: K = 4 small experts, each 1/4
of the width of one single net, each trained only on its own region, a decision tree routes.
- Tasks planted, global, digits2. Single net: 1 hidden layer of width 16. Experts: 4 nets of width 4
  (about equal parameters; exact counts reported). Regions: k-means (K = 4) on the inputs of the
  train set; router: decision tree (max depth 6) on x trained to predict the region.
  Also a reference with 4 experts of width 16 (4 x parameters).
- Every net trained from scratch for 4000 steps (experts: 4000 steps each on their own shard, in
  parallel), lr from {0.01, 0.03, 0.1} picked on val with tuning seeds.
- **H6b** equal-parameter routed experts beat the single net (marks of section 0), per task.
  Prior expectation: WORKS on planted, FAILS on global and digits2.

## E6c. Compress each layer in the metric of its recorded gradients (added 2026-12-23, before running)
Idea (the owner's idea 2 in its sharpest form): during the last 30% of training, record for every linear
layer the second moment of its inputs, S_h = mean h h^T (forward pass), and of the loss gradients at its
outputs, S_g = mean delta delta^T (backward pass; delta = per-example gradient of the loss with respect
to the layer's pre-activation). The output error of replacing W by W' is, to second order,
sum over examples of delta^T (W - W') h, whose expected square is bounded via
|| S_g^{1/2} (W - W') S_h^{1/2} ||_F^2 (the Kronecker-factored Fisher). So keep the top-r directions in
that metric instead of the plain one.
- Same nets and recipes as E6a (retrained deterministically from the E6a tuning record), 10 final seeds.
- Arms at equal stored values r(m+n) per layer, all layers at once, rho in {0.05, 0.1, 0.2}:
  `svd` (plain); `act` W' = [W A]_r A^-1 with A = S_h^{1/2}; `grad` W' = B^-1 [B W]_r with B = S_g^{1/2};
  `kfac` W' = B^-1 [B W A]_r A^-1; and `seed+kfac-dW` (W_0 + the kfac truncation of Delta W).
  Damping: each S gets + 0.01 * mean eigenvalue * I before the square root.
- **H6c** `kfac` beats `svd` at equal stored values (marks of SPEC section 0; rho = 0.1 primary).
  Also reported: `grad` vs `svd` (the gradient side alone, i.e. the owner's recorded gradients alone).
  Prior expectation: WORKS for kfac and act; grad alone smaller.

## E6d. Spend the update's rank budget by recorded gradient energy (added 2026-12-23, after E6a's
## result was seen and before this test ran)
Why: E6a showed (a) seed + low-rank Delta W is far better than low-rank W at equal storage, and
(b) layers with more accumulated gradient energy have higher-rank updates. So the owner's idea 2 in
allocation form: give each layer rank in proportion to its recorded gradient energy.
- Same nets and recipes as E6a/E6c (retrained deterministically), 10 final seeds; all layers at once;
  total stored values equal to E6a's uniform budget at rho in {0.05, 0.1}.
- Arms (all store W_0's seed + per-layer rank-r_l factors of Delta W, sum_l r_l (m_l + n_l) <= budget):
  `uniform` (E6a's seed+lr-dW); `grad` (target r_l proportional to G_l / (m_l + n_l), where
  G_l = sum over steps of |g_l|^2; rounded greedily, at least 1 per layer); `inverse` (proportional to
  1 / G_l); `greedy` (take singular components of Delta W across all layers in order of
  sigma^2 / (m_l + n_l), no gradients used); `kfac-greedy` (the same in the metric of E6c, components of
  S_g^{1/2} Delta W S_h^{1/2}, truncated in that metric).
- **H6d** `grad` beats `uniform` (marks of SPEC section 0; rho = 0.05 primary, 0.1 secondary).
  Also reported: `grad` vs `greedy` and `kfac-greedy` (do recorded gradients add anything over the
  spectrum of Delta W itself?). Prior expectation: grad > uniform; greedy and kfac-greedy >= grad.

## E6e. E6b with restarts of collapsed experts (added 2026-12-23 after reading E6b, before running)
Why: in E6b on planted, 5 of 10 seeds lost about 10 points, matching one of the four width-4 experts
collapsing to a constant output (dead ReLU units); the other 5 seeds beat the single net.
- Same as E6b, except: after training, any net (expert or single net) whose accuracy on its OWN training
  shard is below 0.6 is retrained from a new seed (seed + 1000 * attempt), up to 3 attempts; restarts are
  counted and reported. Only training data is used for the rule. LRs: re-picked on val, tuning seeds.
- **H6e** equal-parameter experts with restarts beat the single net (marks of SPEC section 0), per task.
  Prior expectation: WORKS on planted only. E6b's verdicts stand as measured; E6e is a separate test.

## E6f. Is post-hoc compression worth it? Train small from the start (added 2026-12-23, before running)
Why: E6a-E6d compress a trained net after the fact. The honest alternative is to train a model that is
small from the start, with the same number of stored values.
- Budget per task: E6a's uniform budget at rho = 0.1 (sum over layers of min(r(m + n), m n)).
- Arms, each with its recipe picked on val (tuning seeds; lr {0.01, 0.03, 0.1} x steps {2000, 4000}):
  `small-dense`: MLP with 5 hidden layers of equal width w, the largest w whose weight count fits the
  budget; `lora-scratch`: the 5 x [64] net with W = W_0 (frozen, from the seed) + U V (rank r_l as in
  E6a's uniform allocation at rho = 0.1; a layer whose factors would not save values is trained in full),
  U, V and biases trained from the start (V = 0 at start).
- Compared on final seeds with the post-hoc arms of E6a (`seed+lr-dW`) and E6d (`kfac-greedy`) at
  rho = 0.1. Descriptive: paired differences with CIs; no WORKS/FAILS word except
  **H6f: kfac-greedy beats small-dense** (marks of section 0). Prior expectation: FAILS on these small
  tasks (a small net trained directly is hard to beat when the task is easy).
