# E016 — Do sparse corrections to a frozen teacher carry shape information?

**Training-target screen.** On the frozen S12 ARKit development and exposed S11 Middlebury predictions, simulate missing labels; compare imputed training targets to held-out dense labels. No training, deployment correction, or candidate scores on prospective data. Restrict to common model/label support and withhold every pixel used as an anchor from scoring. Evaluate exact 25% Bernoulli selections (without replacement on eligible support) and every 16th scanline with fixed phase. Use the same masks for all arms; nominal density refers to distinct valid coordinates before scoring. Use a deterministic per-scene seed from the frozen ID and global seed 11117. Keep the E009 sampling grids.

The solve uses all valid model-overlap pixels, independent of withheld GT validity. Use the common model/label mask only to define eligible anchors and evaluate. Random masks have a fixed sample count (uniform sampling without replacement), not independent per-pixel Bernoulli draws. The scanline mask uses one deterministic phase per ID.

**Mechanism.** Let `r_i = log(z_GT,i / z_frozen,i)` on visible anchors. First estimate a single shared scale from their median `g`, then clip the remaining training residual `r_i-g` to ±.25. Estimate a correction `u` on prediction support by minimizing:

`sum_anchors (u_i - clip(r_i-g))² + sum_valid_links w_ij (u_i-u_j)² + .02 sum_i u_i²`.

For a teacher-guided barrier set `w_ij = max(.02, exp[-(difference_in_teacher_log_depth / .10)²])`; use `w_ij = 1` for isotropic interpolation. This can carry a residual along surfaces, but will also preserve a mistaken edge if the barrier is misplaced. All other terms, anchors and boundary conditions match. Predict the *diagnostic target* `z_frozen * exp(g+u)`. Controls are frozen teacher, ordinary adapted model, scalar-only anchor fit and isotropic imputation. Scalar fitting and local imputation use held-out-scene labels as partial training-target inputs solely for this diagnostic; these are not RGB-only method results.

**Decision:** inspect held-out AbsRel, aligned shape, boundary precision/recall/F1, jump MAE, normals and wide ratios on the same unobserved support; report observed/withheld mask densities and pair eligibility. The guided targets need better held-out metric and geometry than the global and isotropic controls on both masks to justify training on imputed labels. Exposed Middlebury is diagnostic only. No model training, no new data, one CPU thread and a three-minute cap.
