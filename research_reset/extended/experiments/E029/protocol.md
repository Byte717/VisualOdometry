# E029 — Anchored regional log-depth graph: analytic falsification

Predict two quantities from RGB: an absolute log-axial-depth hypothesis `a_i` for each of 16 regional tokens, and a signed pair difference `d_ij` in log metres (`log(Z_i/Z_j)`). Regional context can borrow metric evidence from a distant visible part of the image. Use positive anchor precision `c_i`, symmetric nonnegative edge weights `w_ij`, and antisymmetric differences. Estimate `z` by minimizing

`sum_i c_i (z_i-a_i)^2 + sum_{i<j} w_ij (z_i-z_j-d_ij)^2`.

The system has matrix `A = diag(c)+diag(sum_j w_ij)-W` and right side `c*a+sum_j w_ij d_ij`. With all `c_i ≥ .25`, it is positive definite regardless of connectivity. Jacobi starting from `a` has an infinity-norm contraction factor at most `.65/(.25+.65)` because weighted degree is at most `.65`. Differentiating through 16 rounds is supported by ordinary tensor math. Pixel-level depth will come from this regional field and a separate RGB skip; no frozen depth map, intrinsics or ground-truth gauge enters the model.

Before training, compare to a dense float64 solve on 64 random 16-node graphs, seeded `89231`. Check the measured infinity-norm error against the contraction bound per graph, the residual, shift and node-permutation equivariance, and double-precision autograd in anchor, affinity, confidence and edge channels. An equal-weight directed cycle has zero divergence and must leave the solution unchanged; include a single biased edge that has a nonzero divergence and must move the solution. Adding the same `log(s)` to every input anchor must multiply all reconstructed depths by `s`. The architecture cannot measure absolute scale from `d` alone, cannot fix a common anchor bias, and can spread a wrong high-confidence local anchor.

Weighted least-squares graph integration and learned spatial propagation already exist (for example [NLSPN](https://arxiv.org/abs/2007.10042) in depth completion). The planned RGB-only contrast isolates global signed ratios and explicit anchoring versus an ordinary learned pair-context decoder, not a priority claim. A toy graph pass is only correctness evidence.
