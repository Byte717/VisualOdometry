# SPEC E8c: is "the trained W keeps about one W_0 in the K-FAC metric" an artifact?

Pre-registered 2026-12-24, before any E8c run. E8a (HE3) found that the K-FAC projection of a trained weight
matrix on its initialisation stays near 1 even when weight decay has scaled W_0 down to a_T ~ 0 (median c_l 1.02
at a_T 6e-18 on digits10), while the plain projection follows a_T. Before this is stated as a finding, E8c checks
whether it comes from the measurement. No literature was searched; no novelty claim.

## 0. Rules
As `SPEC_E8.md` section 0 (CPU only, frozen `common.py`, 5 x 64 MLPs, recipes). This is a measurement, not a
method comparison: no choice is made, so only final seeds 0-9 are used and no test accuracy is needed beyond
recording each net's.

## 1. Nets
E8a's SGD nets, retrained deterministically with `e7a_sweep.train_record_wd` at decays {0, 1e-3, 1e-2, 3e-2}
(a_T = 1, about 0.30 (0.13 on global), about 1e-6 or less, about 1e-17 or less) for digits10, planted and global,
seeds 0-9. Built-in check: test accuracy and the recorded trajectory moments equal E8a's rows; c_KFAC at
E8a's damping equals E8a's recorded c_l. Collapsed nets (train accuracy below chance + 5 points) are flagged and
reported separately; global at 3e-2 (all collapsed in E8a) is reported but not marked.

## 2. Quantities, per hidden-to-hidden layer l = 1..4 (64 x 64; the first and output layers reported apart)
For a reference matrix V (V = W_0 or a null matrix W_0'), with S_h, S_g the layer's input and output-gradient
second moments:
- c_plain(V) = <W, V> / |V|^2.
- c_KFAC(V; delta, window) = tr(S_g W S_h V^T) / tr(S_g V S_h V^T), with S_h, S_g damped by
  delta x mean diagonal, delta in {0, 1e-3, 1e-2, 1e-1}; window `traj30` = E8a's moments over the last 30% of
  training, `final` = moments at the final weights over the whole training set.
- c_EF(V) (exact empirical Fisher, no Kronecker factorisation), at the final weights over the training set:
  sum_i (d_i^T W h_i)(d_i^T V h_i) / sum_i (d_i^T V h_i)^2, with h_i the layer input and d_i the gradient of
  example i's loss (true label) with respect to the layer's pre-activation.
- c_TF(V) (true Fisher): the same with labels drawn from the model's own predictive distribution, 8 draws per
  example, generator seed 120000 + seed.
- **Null reference** W_0' = the same layer of an independent init, `common.MLP(..., seed=50000 + s)`. A real
  share of W_0 gives c(W_0) well above c(W_0'); an artifact of the metric gives both about the same.

## 3. Hypotheses (per task, decay 3e-2 unless stated; per net, average over the 4 hidden layers;
paired over seeds with `common.paired_ci`, in units of c, not points)
- **HE12 (primary, null control)**: d = c_KFAC(W_0; 0.01, traj30) - c_KFAC(W_0'; 0.01, traj30).
  Mark **REAL** if mean >= 0.5 and CI lower > 0; **ARTIFACT** if CI upper < 0.2; **UNCLEAR** otherwise.
  Prediction: REAL on digits10 and planted.
- **HE13 (robustness)**: HE12's d is REAL at every delta in {1e-3, 1e-2, 1e-1} and in both windows, and
  delta = 0 is reported (it may be unstable). Prediction: holds on digits10 and planted.
- **HE14 (exact Fisher)**: the same d with c_EF and with c_TF. Prediction: REAL for c_TF on digits10 and planted;
  no prediction for c_EF (near-zero training loss can leave a few examples dominating it).
- Also at decays 0 and 1e-3: the same d for c_KFAC and c_TF (descriptive), and c_plain(W_0) - c_plain(W_0')
  (expected to track a_T).

## 4. Exploratory (labelled; after the primary items)
- Along training, digits10 at decay 3e-2, seeds 0-2: c_plain(W_0) and c_KFAC(W_0) of the weights at every 10% of
  the steps, all measured in the final net's metric (traj30). The rebuild hypothesis (decay shrinks W_0, the
  gradients put back the directions of W_0 the loss depends on) predicts c_KFAC near 1 throughout while c_plain
  falls like a_t.

## 5. How the result is used
- REAL under HE12-HE14: E8a's HE3 finding stands as a measured fact; the rebuild explanation stays a hypothesis
  unless the exploratory curve supports it.
- ARTIFACT or UNCLEAR: the REPORT states it as an unconfirmed observation and names the failing check.
