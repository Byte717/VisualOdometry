# SEQ: error-propagation-aware (sequential) compression for the VO-Depth trunk

Line SEQ, 2026-12-25. Diagnostic only: the exposed families are ARKitScenes, Argoverse2 and Taskonomy, and every
number here uses train-role frames (RGB only, no labels). No dev_select frame was read. Labels used throughout:
**MEASURED** (with its source), **DERIVED** (algebra or arithmetic on measured numbers), **PREDICTED** (a forecast with
its reasoning). Scripts and raw outputs are in `/private/tmp/claude-502/s/825626827942/scratchpad/alg2/seq/`
(`seq_w.py` W-SEQ, `seq_t.py` + `ps_worker.py` T-SEQ, `seq_tb.py` bias absorption, `seq_common.py`, `compare.py`, `drift_summary.py`, `out/`). No repository file was edited.

## 0. Result in one paragraph

**The sequential idea works only with the residual-absorbing objective (O3), and only for width compensation so far.**
All results below come from the MoGe-2 ViT-L trunk, using the harness tap proxy on 48 held-out train-role fidelity frames
(28 groups, 90% group bootstrap). They were built on CPU, and none is a real-metric (U) number.
* **W-SEQ, O3 (absorb).** The construction refits fc2 so that it cancels the accumulated drift, with a static-solution prior and
  eps chosen on validation. Against W-ridge it lowers fid rel_mean by **100 ln = -13.04 [-14.06, -12.06]** (MEASURED). It is better on all four
  taps and in all three families, and costs zero bytes.
* **W-SEQ, O2 (the task's cross-moment form `W C_tc C_cc^-1`).** It is **worse**: +16.26 [15.53, 17.02] with the W_K prior and
  +2.87 [2.39, 3.39] with the static prior (MEASURED). This holds even though O2 lowers the per-block held-out error against
  its own target by 9% (MEASURED). So O2 is the wrong objective here: it removes the teacher MLP's own corrective
  response to drift.
* **Bias-only O3.** A mean-drift absorption that changes only the fc2 biases gives just -0.95 [-1.32, -0.57] on W
  (MEASURED). Almost all of the O3 gain comes from the ridge-shrunk weight refit.
* **Tie, O2 (`W~` per application, then PS).** With eps_W = 1e-2 the result is catastrophic: +197.6 ln on rel_mean, a 7.2-fold
  increase (MEASURED), because the full-matrix `W~` over-fits low-variance directions. With eps_W = 1, the value the W validation chose, it is still **+157.5
  [154.7, 160.4]** (MEASURED). At pairs 17-18 the targets move 20-27% (whitened 0.17-0.60), because the tied trunk's input
  drift is 3-4 times W-ridge's and O2 touches all four matrices. This is the same mechanism as the W O2 failure, made
  larger, not only an estimation artefact.
* **Zero-byte tie fixes (MEASURED, against the in-house static T-ps+wf build).**
  * O3 refit of the untied tail B19-B23: rel4 -10.94 [-13.07, -8.59], rel_mean -0.55.
  * Sequential bias absorption on all 24 blocks: rel_mean -3.42 [-3.71, -3.12].
* **PREDICTED in U log-points.**
  * W-SEQ-O3 against W-ridge: **-1.7 (range -1.2 to -2.2)**. This sits below the resolution of the real metric. The
    calibration is two width points and is weak.
  * Tie zero-byte fixes: -0.0 to -0.7.
  * O2 variants: +0.3 to +3.6, i.e. worse.


---------------------------------------------------------------------------------------------------------------------

## 1. Variables, units, conventions

* Trunk: residual stream `h_k in R^{N x d}` at the input of block `k` (0-based, k = 0..23), d = 1024, N tokens
  (about 1201 for the 1200-token grid; CLS first). Units: raw activation units ("act").
* Teacher (T) path: `h^t_{k+1} = f_k(h^t_k)` (unpruned MoGe-2 ViT-L trunk). Compressed (C) path:
  `h^c_{k+1} = fhat_k(h^c_k)`, with `h^c_0 = h^t_0` (patch embedding unchanged).
* Drift `e_k = h^c_k - h^t_k` (act). Local injection `iota_k = fhat_k(h^t_k) - f_k(h^t_k)`: the error a compressed block
  makes when given the teacher's own input.
* One linear map inside block k: `W in R^{p x q}` (out x in, as nn.Linear), bias `b in R^p`. Inputs: `x^t` (T path),
  `x^c` (C path), per token. Second moments (per-token averages over the statistics tokens, units act^2):
  `C_tt = E[x^t x^t^T]`, `C_cc = E[x^c x^c^T]`, `C_tc = E[x^t x^c^T]` (q x q, uncentred).
  Centred versions: `S_cc = C_cc - mu_c mu_c^T`, `S_yc = E[(y - mu_y)(x^c - mu_c)^T]`, and so on.
* MLP of block k: hidden `a = GELU(fc1(LN2(.)))` in R^m, m = 4096. Width pruning keeps the set `K_k`
  (`kappa_k = |K_k|`) and drops `P_k`. W-ridge (E018) keeps 512..3403 units per block (24 x 2,401 = 57,624 in total).
* Layer scale `gamma_2 in R^d` multiplies the MLP branch: `h <- y1 + gamma_2 * (W a + b)`, `y1 = h + gamma_1 * attn(LN1 h)`.
* Tap proxy (harness `plan` fidelity): rel_i = ||LN(t_i) - LN(r_i)||^2 / ||LN(r_i)||^2 over patch tokens after blocks
  6/12/18/24 (1-based). r is the unpruned teacher and LN is the parameter-free LayerNorm with eps 1e-6.
  `fid rel_mean` = the mean over the four taps and over the 48 E018 fidelity frames (train role, disjoint from the
  48 statistics frames). Paired comparisons give 100 ln(ratio of frame means), with a group bootstrap: 10k draws,
  groups resampled within family, 5th to 95th percentile.

## 2. Three per-matrix objectives and the reduction lemma

For one matrix W, the candidate `What` is constrained to a structure (kept columns plus a refit, or a shared matrix
plus a rank-r LoRA). Its candidate objectives (units output^2 per token) are:

| name | objective | metric / target | used by |
|---|---|---|---|
| O0 static | `E||W x^t - What x^t||^2` | `C_tt`, target W | E014-E020 (all current constructions) |
| O1 local-sequential | `E||W x^c - What x^c||^2` | `C_cc`, target W | GPTQ / OBC "sequential" mode |
| O2 teacher-target (asymmetric) | `E||W x^t - What x^c||^2` | `C_cc`, target `Wtilde` | the task's cross-moment form |
| O3 residual-absorbing (branch-final maps only) | `E||(h^t_{k+1} - y1^c) - gamma*(What a^c + bhat)||^2` | as O2 with an augmented target | new here |

**Lemma (reduction of O2 to a static problem). DERIVED.** Expand O2:
`J(What) = tr(W C_tt W^T) - 2 tr(W C_tc What^T) + tr(What C_cc What^T)`. Setting the gradient to zero,
`-2 W C_tc + 2 What C_cc = 0`, gives the unconstrained optimum `Wtilde = W C_tc C_cc^{-1}`. Completing the square:

    J(What) = || (What - Wtilde) C_cc^{1/2} ||_F^2  +  J_irr,      J_irr = tr( W (C_tt - C_tc C_cc^{-1} C_ct) W^T ) >= 0.

`J_irr` is the Schur complement: the part of the teacher output that no linear map of the compressed-path input can
recover (information already lost upstream). The `What`-dependent part has exactly the static form with
`(W, C) -> (Wtilde, C_cc)`. **Consequence:** every existing structured solver (ridge/OBS width refit, PS/PSc tie,
whitened SVD, MCKP water-filling) is reused verbatim on the substituted pair. The only new work is estimating
`C_cc` and `C_tc`.

**Ridge toward a prior (used throughout). DERIVED.** Minimising `J + lam ||What - W0||_F^2` gives
`What = W0 + (W C_tc - W0 C_cc)(C_cc + lam I)^{-1}`. With `W0 = W` this is `Wtilde_lam = W + W (C_tc - C_cc)(C_cc + lam I)^{-1}`,
which equals W exactly when there is no drift (`C_tc = C_cc`). The prior matters a great deal in practice (section 9).

O1 is the O2 lemma with `C_tc -> C_cc`, so `Wtilde = W`. It only re-weights the metric. O3 replaces the target `W x^t + b`
by `W a^t + b + gamma^{-1} * (y1^t - y1^c)` for the last map of a residual branch. The branch then tries to put the
stream back onto the teacher. In regression form, O2 and O3 differ only in the cross-moment `S_yc`.

## 3. (a) Sequential ridge width compensation

Static W-ridge (E018, `widthprune.ridge_solve`), centred:
`fc2' = W_K + A`, `A = W_P S_PK (S_KK + lam I)^{-1}`, `b' = b + W_P mu_P - A mu_K`, `lam = eps * mean diag(S_KK)`, where
S is the teacher-path covariance of `a`. Eps is chosen on the E018 fit/val split (35 / 13 frames, by group) over
{1e-6, ..., 1e-1, 1, inf}.

Sequential versions, using inputs `a^c_K` (the kept hidden units computed on the C path) and target `y` (d-dim):

    What = W0 + (S_{y,cK} - W0 S^cc_KK) (S^cc_KK + lam I)^{-1},      bhat = mu_y - What mu^c_K,

* O1: `y = W a^c + b` (all m units on the C path); O2: `y = W a^t + b`; O3: `y = W a^t + b + gamma_2^{-1}(y1^t - y1^c)`.
* The cross-moment needed is only `S_{y,cK}` (d x kappa), not the m x kappa `C_tc`, because the target is d-dimensional.
* **Consistency check. DERIVED:** with no drift, `a^c = a^t` gives `S_{y,cK} = W_K S_KK + W_P S_PK`. With `W0 = W_K` the
  solution is exactly static `W_K + W_P S_PK (S_KK + lam I)^{-1}`, so static is the drift-free special case.
* Prior `W0`. `W0 = W_K` (shrink toward "uncompensated", as the static code does) or `W0 = fc2'_static` ("_sp": shrink
  toward the static solution). With `_sp`, `eps = inf` returns the static weights with only the bias re-centred on the
  drifted means (`bhat = mu_y - fc2'_static mu^c_K`), a pure sequential bias correction. A finite eps blends in the
  drift correction.
* **Exact objective (per block). DERIVED:** `J_k(What, bhat) = E_tok ||y - What a^c_K - bhat||^2` in fc2-output units.
  The residual-stream contribution is `gamma_2 *` that. The trunk-level objective the greedy procedure approximates is
  `E||T(h_0) - That(h_0)||^2` at the taps. Layer-wise O2 is greedy and does not minimise it jointly (section 5).
* Algorithm (implemented in `seq_w.py`): cache the residual streams of the 48 statistics frames for both paths (fp16
  storage, fp32 compute). For k = 0..23: (1) pass both paths through block k, accumulating Chan-merged moments of
  `(a^c_K, y)` per fit/val split; (2) choose eps on val with the closed-form error; (3) refit on all 48 frames; (4) advance
  the T path with the teacher block and the C path with the new fc2. That is 2 block evaluations per block per frame,
  plus one MLP re-evaluation.

## 4. (b) Sequential PS tie (and PSc)

Static PS (tying.ps_tie) for a pair (a, b) and one matrix: applications `What_u = W_s + Delta_u`, `rank Delta_u <= r`,
`J = sum_u tr(E_u C_u E_u^T)`, `E_u = W_u - W_s - Delta_u`, `C_u = C^tt_u` (ridged). The solution is
`P = C_a (C_a + C_b)^{-1} C_b`, `G = Delta_a - Delta_b = trunc_2r(D P^{1/2}) P^{-1/2}`, `D = W_a - W_b`, and
`W_s = [(W_a - Delta_a) C_a + (W_b - Delta_b) C_b](C_a + C_b)^{-1}`, giving `J_PS = sum_{i>2r} sigma_i^2(D P^{1/2})`.

**Sequential O2 PS. DERIVED (by the lemma, applied per application u):**

    J^seq = sum_u || (W_s + Delta_u - Wtilde_u) (C^cc_u)^{1/2} ||^2  +  sum_u J_irr,u
    Wtilde_u = W_u C^tc_u (C^cc_u)^{-1}     (ridged toward W_u: W_u + W_u (C^tc_u - C^cc_u)(C^cc_u + lam I)^{-1})
    P^cc = C^cc_a (C^cc_a + C^cc_b)^{-1} C^cc_b,   Dtilde = Wtilde_a - Wtilde_b
    G = trunc_2r(Dtilde (P^cc)^{1/2}) (P^cc)^{-1/2},   W_s = [(Wtilde_a - Delta_a) C^cc_a + (Wtilde_b - Delta_b) C^cc_b](C^cc_a + C^cc_b)^{-1}
    J^seq_min = sum_{i>2r} sigma_i^2( Dtilde (P^cc)^{1/2} ) + J_irr,a + J_irr,b

* **Byte accounting of the drift correction. DERIVED.** Write `Wtilde_u = W_u + R_u`, with `R_u = W_u (C^tc_u - C^cc_u)(C^cc_u)^{-1}`.
  Then `Dtilde = D + (R_a - R_b)`. The common part `(R_a + R_b)/2` is absorbed by the shared `W_s` at zero bytes. Only
  the differential part `R_a - R_b` competes for the LoRA rank. An untied matrix (rank map 'untie', e.g. proj in
  pairs 13-14 and 15-16) takes `Wtilde_u` in full.
* **PSc analogue. DERIVED.** Replace every moment by its centred version (`S^cc_u`, `S^{yc}_u = W_u S^tc_u`) and refit the
  private bias `b_u' = W_u mu^t_u + b_u - (W_s + Delta_u) mu^c_u`. The output mean on the C path then equals the teacher's
  mean on the T path exactly, and psc stays the joint optimum over `(W_s, Delta_u, b_u')`.
* **In-pair circularity.** Block b's C-path input depends on application a, and application a depends on block b's
  statistics. There are three options: (i) pair-input sequential: the C-path statistics come from the drifted pair
  input run through the teacher blocks a and b, so drift from earlier pairs is captured and in-pair drift is ignored, as
  in static (implemented; one pass per pair); (ii) one fixed-point iteration: rebuild with `x^c_b` taken from the built
  application a; (iii) matrix order qkv -> proj -> fc1 -> fc2, GPTQ-style. Option (i) costs 2 extra block evaluations
  per pair per frame; (ii) doubles that.
* **Water-filling interaction.** The MCKP gains become the spectra `sigma_i^2(Dtilde (P^cc)^{1/2})`, which depend on the
  earlier pairs' constructions. The clean test keeps the static rank map (identical bytes) and changes only the
  constructions; a joint re-allocation needs two passes (static wf, then seq spectra, then MCKP, then rebuild).
* **Untied blocks are free targets. DERIVED.** B0 and B19-B23 of F9 are exact teacher copies (63.0M params). Under drift,
  an O2/O3 refit of their matrices (full rank, ridge toward W) changes no bytes. The same holds for the attention
  matrices of W-ridge, which width pruning leaves untouched. See experiment 3.

## 5. When does it help? Drift growth with depth

Linearised propagation (DERIVED): `e_{k+1} = (I + B_k) e_k + iota_k + O(|e|^2)`, where `B_k` is the Jacobian of block k's
residual branches. Static compression minimises `|iota_k|` on teacher inputs; drift enters through the products
`prod (I + B_j)`. Define the amplification `A_k = E||e_k||^2 / sum_{j<k} E||iota_j||^2`: A = 1 means errors add,
A > 1 means downstream blocks amplify upstream errors. The per-block effects of the objectives, with only the MLP
refit, are:

* static: `e_{k+1} ~ (I + B^attn + B^mlp) e_k + iota_k(drifted input)`;
* O1: the refit reproduces the teacher MLP on the drifted input, which keeps the teacher's response `B^mlp e_k`;
* O2: the refit cancels `B^mlp e_k` (the MLP's response to drift) and its own local error, leaving `(I + B^attn) e_k`;
* O3: the refit also cancels `e_k + B^attn e_k`, as far as it is linearly predictable from `a^c_K`.

So O2 helps only if the teacher MLP's response to drift amplifies the error. If the MLP is partly self-correcting
(contracting the drift), O2 removes that correction. O3 attacks the drift itself but has the largest estimation
variance.

**MEASURED (static W-ridge, 48 fidelity frames, raw stream, patch tokens; `drift_static.csv`):**

| block (1-based output) | 1 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 17 | 18 | 19 | 20 | 22 | 24 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| inj / ||h^t||^2 | 2.1e-4 | 3.2e-3 | 1.2e-3 | 6.0e-4 | 3.0e-3 | 2.6e-3 | 3.0e-3 | 4.0e-3 | 7.5e-3 | 7.2e-3 | 1.1e-2 | 8.3e-3 | 7.1e-3 | 1.3e-2 | 2.4e-3 |
| acc / ||h^t||^2 | 2.1e-4 | 4.1e-3 | 4.8e-3 | 1.1e-2 | 2.1e-2 | 2.4e-2 | 2.9e-2 | 3.5e-2 | 4.2e-2 | 4.4e-2 | 0.105 | 0.172 | 0.208 | 0.117 | 0.018 |
| A_k | 1.00 | 1.09 | 0.92 | 0.93 | 1.24 | 1.58 | 2.20 | 2.59 | 2.45 | 2.47 | 5.45 | 9.13 | 12.6 | 4.89 | 3.44 |

Reading:
* Blocks 1-7 are additive (A ~ 1). Drift is amplified from block 8 onward (A ~ 1.2 to 2.6 through block 17), with a
  sharp burst at blocks 18-20 (A up to 12.6; the raw-energy spike probably comes from DINOv2-L's high-norm tokens and is
  partly removed again by block 24). The final amplification is A_24 = 3.44.
* Tap proxy (LN): rel after blocks 6/12/18/24 = 0.0104 / 0.0294 / 0.0521 / 0.0224 (MEASURED; reproduces E018 fidelity.csv
  0.028568 to 6 digits on CPU, which validates the CPU pipeline).
* Input drift on the statistics frames under the sequential prefix (MEASURED, `fit_teacher.csv`): about 1.6e-4 at block 1,
  1e-2 by block 5, 2.2e-2 at block 10, 3.9e-2 at block 17, 0.17-0.19 at blocks 19-20.

DERIVED upper bound: a correction that removed all amplification (A -> 1) would cut the final drift energy by at most
1 - 1/3.44 = 71%. That bound ignores estimation variance, nonlinearity and the attention branch. The conditions for a
gain are: (1) late blocks (A > 1); (2) drift that is linearly predictable from the refit inputs; (3) enough effective
samples. With ~1,200 strongly correlated tokens per image and 48 images, the effective sample size is far below the
58,048 token count, while kappa_k reaches 3,403 and q reaches 4,096. Condition (3) is the binding one (section 9).

## 6. Worked numerical examples (DERIVED)

**(a) One-input width refit.** Teacher `y = x_1 + x_2` (W = [1, 1]), `C_tt = diag(1, 0.25)`, keep K = {1}. The upstream
compressor shrinks the features and adds noise: `x^c = 0.8 x^t + n`, n ~ N(0, 0.01 I).
* Static refit: `What_K = 1` (x_1 and x_2 uncorrelated). On drifted inputs the error is
  `E(0.2 x_1 + x_2 - n_1)^2 = 0.04 + 0.25 + 0.01 = 0.300`.
* O1 (target `W x^c`): `Cov(W x^c, x^c_1)/Var(x^c_1) = 0.65/0.65 = 1`, the same as static, so 0.300 against the teacher.
* O2: `What = Cov(x_1 + x_2, 0.8 x_1 + n_1)/Var(0.8 x_1 + n_1) = 0.8/0.65 = 1.2308`, error `1.25 - 0.64/0.65 = 0.2654` (-11.5%).
  Check against the lemma: `J_irr = 0.2654`, and `(1 - 1.2308)^2 x 0.65 = 0.0346`; `0.2654 + 0.0346 = 0.300`.

**(b) Scalar PS tie.** `W_a = 0.5`, `W_b = 1.0`, `C_a = C_b = 1` (teacher). Pair a has no drift; block b's input is
`x^c_b = 0.8 x^t_b + n` (`C^cc_b = 0.65`, `C^tc_b = 0.8`).
* r = 0 (shared only). Static: `W_s = 0.75`. On drifted inputs `J = 0.0625 + (1 - 1.2 + 0.365625) = 0.2281`.
  O2: `Wtilde_b = 1.2308`, `W_s = (0.5 + 1.2308 x 0.65)/1.65 = 0.7879`, `P^cc = 0.65/1.65 = 0.3939`,
  `J = 0.3939 x 0.7308^2 + J_irr = 0.2104 + 0.0154 = 0.2258` (-1.0%).
* r >= 1 (enough rank to reproduce both). Static reproduces `W_a`, `W_b`: J on drift `= E(x_b - x^c_b)^2 = 1 - 1.6 + 0.65 = 0.05`.
  O2 reaches `J_irr = 0.0154` (-69%).
* Lesson: O2 pays off only where the structure has spare capacity (high late-pair ranks, untied matrices, refits of
  untouched matrices). Under tight rank, the drift correction competes with the pair difference.

## 7. Exact parameter accounting

* W-SEQ (any objective): the same masks and the same shapes. fc2' is `1024 x kappa_k` and the bias 1024 per block. The trunk is
  304,368,640 - 24 x 2,049 x 1,695 = **221,015,320** (MEASURED: E018 plan, built = predicted). Change from SEQ: **0**.
  The headroom to the cap of 221,021,839 is 6,519.
* T-SEQ (O1/O2, pair-input): the same rank map (VOD-E020_wf_ps/rank_map.json), the same factor shapes, LoRA 29,786,112.
  Untied proj copies in pairs 13-14 and 15-16 are unchanged in count. Trunk = 77,599,744 (embedding 2,008,064 + norm
  2,048 + 6 untied x 12,598,272) + the unique parameters of the 18 tied applications. In-house build, MEASURED by
  counting unique parameter storages: **143,308,800 + 77,599,744 = 220,908,544**, which equals the T2 trunk. Change from SEQ: **0**.
* PSc-SEQ: the private biases already exist (refit in place), so the change is 0. Untied-tail or attention refits are
  also 0 (in-place values).
* Statistics memory (not parameters): W-SEQ keeps two fp16 stream caches, 2 x 58,048 tokens x 1024 x 2 B = 238 MB, plus
  per-block fp64 moments of at most 2 x 3403^2 x 8 B = 185 MB. T-SEQ holds one pair at a time: fp32 cc + tc moments of
  2 blocks x (3 x 1024^2 + 4096^2) x 4 B x 2 = 318 MB (static holds all 18 blocks at once: 1.43 GB).

## 8. Cost on the Mac (M5 10-core, 34 GB unified)

MEASURED on CPU only (OMP 2 threads, Accelerate). During the runs, two other agents' CPU jobs were running (load
average ~7.7), so timings are pessimistic:
* Teacher-path ViT-L forward of one 1,201-token frame: 1.24 s (idle). Matmul throughput: fp32 1.4-1.9 TFLOP/s, fp64
  0.5 TFLOP/s; `eigh(4096)` fp64 8.5 s; `cholesky(3403)` 0.08 s.
* W-SEQ fit (48 frames, 24 blocks, 8-point eps grid): 10.0 min (CPU, contended). Fidelity evaluation (48 frames x 3
  block passes): 3.1 min idle, 4-6 min contended. Peak RSS was at most 2.62 GB for fits and at most 2.37 GB for W
  evaluations, achieved by materialising one block at a time from an mmap and keeping fp16 stream caches.
* T-SEQ fit (9 pairs): Pairs are processed one per process, resumable. The float64 solver runs in a short-lived
  worker process. The reason: the macOS allocator keeps freed eigh/SVD pages, and an earlier in-process attempt reached
  RSS 3.50 GB, so it was stopped at pair 11-12 and none of its outputs were used. Measured costs:
  * static tie: 14.2 min wall for 9 pairs (66-100 s per pair).
  * seqT (adds the tc moments): 15.0 min.
  * zero-byte tail refits: 12-37 s per block.
  * sequential bias absorption: 5.0 min for 24 blocks.
  * tie evaluation: 3.3-9.3 min (contended).
  Peak RSS: pair process 2.43 GB, solver worker 2.34 GB, any evaluation 2.89 GB, any W fit 2.62 GB (all MEASURED).
* Statistics passes. Static: 1 teacher pass gives all 24 blocks. Naive sequential: block k needs a pass through the
  compressed prefix, `sum_k (k+1) = 300` block evaluations per frame (12.5 passes). **Block-streamed (as implemented):
  about 3 block evaluations per block per frame (T, C, and a C-path MLP re-evaluation after the fit), i.e. about 3
  passes in total**, plus the stream caches.
* MPS estimate (PREDICTED). MEASURED reference: E018 plan.log shows the teacher second-moment pass (48 frames, 24 blocks,
  float64, 6.44 GB) took 41 s on MPS.
  SEQ needs about 3x those forwards plus kappa^2 Grams (MPS fp32, CPU fp64 merge) plus the CPU fp64 solves. That is
  about 3-5 min for W-SEQ and about 5-8 min for T-SEQ, dominated by the CPU float64 `eigh(4096)` per fc2 pair (9 x ~9 s)
  and the alignment cache. This fits easily alongside E017 (one MPS job); the CPU part should run at reduced threads.

## 9. Measurements on the proxy (MEASURED; 48 held-out train fidelity frames, 28 groups)

All rows below are MEASURED and come from my own CPU runs in `seq/out/` (`fid_<label>.csv`, `compare.py`).
Protocol: tap-fidelity proxy, LN taps after blocks 6/12/18/24, patch tokens, 48 train-role fidelity frames, held out from
the 48 statistics frames. There is no ground truth and no dev_select. The intrinsics question does not arise
(trunk-only). Δ is 100 ln(subject/control) of the frame-mean, with a 90% group bootstrap (10k draws, 28 groups).

**W family. Control: W-ridge = E018 Wobs-global+ridge.** The CPU reproduction of its rel_mean, 0.0285678, matches E018's
MPS fidelity.csv to 6 digits. Masks are identical in every row and the trunk is 221,015,320 parameters in every row.

| row | objective / prior / eps | rel1 | rel2 | rel3 | rel4 | rel_mean | Δ rel_mean vs W-ridge | Δ rel4 |
|---|---|---|---|---|---|---|---|---|
| W-ridge (control) | O0 static, E018 eps | 0.01037 | 0.02936 | 0.05214 | 0.02240 | 0.02857 | 0 | 0 |
| W-SEQ-teacher | O2, prior W_K, val eps (1 in blocks 11-22) | 0.01095 | 0.03204 | 0.06315 | 0.02830 | 0.03361 | **+16.26 [15.53, 17.02]** | +23.37 |
| W-SEQ-teacher_sp | O2, prior static, val eps (inf at 6 blocks) | 0.01029 | 0.02945 | 0.05504 | 0.02282 | 0.02940 | +2.87 [2.39, 3.39] | +1.84 [0.17, 3.72] |
| W-SEQ-absorb | O3, prior W_K, val eps | 0.00799 | 0.02428 | 0.04894 | 0.01991 | 0.02528 | **-12.24 [-13.46, -11.09]** | -11.80 [-16.34, -7.22] |
| W-SEQ-absorb_sp | O3, prior static, val eps (inf at 12 blocks, 1 at 12) | 0.00811 | 0.02461 | 0.04716 | 0.02042 | **0.02508** | **-13.04 [-14.06, -12.06]** | -9.26 [-11.30, -6.89] |
| W-SEQ-absorbbias_sp | O3, prior static, eps = inf (bias only) | 0.01016 | 0.02951 | 0.05193 | 0.02159 | 0.02830 | -0.95 [-1.32, -0.57] | -3.68 [-4.76, -2.47] |

* absorb_sp against absorb: -0.80 [-1.47, +0.02]. The two priors are equivalent within noise. absorb_sp against
  absorbbias_sp: -12.09 [-13.05, -11.22], so the weight refit carries the gain.
* Families, Δ rel_mean for absorb_sp: ARKitScenes -12.6, Argoverse2 -13.0, Taskonomy -13.5. For teacher: +18.1 / +14.4 / +17.0.
* Per-block held-out validation (13 statistics frames, about 15.7k tokens, the block's own drifted target; static
  weights on the same inputs = 1). Summed over blocks:
  * teacher, prior W_K: in-sample 0.834, held-out 1.014. This is the over-fitting signature.
  * teacher_sp: 0.909.
  * absorb, prior W_K: 1.072.
  * absorb_sp: 0.994.
  These per-block numbers do not predict the end-to-end sign. O2 improves its local held-out target yet worsens the
  taps, and O3 barely changes its local error yet improves the taps by 13%.
* Raw-stream drift (acc / ||h^t||^2, fidelity frames), W-ridge -> absorb_sp:
  * block 12: 2.88e-2 -> 2.43e-2.
  * block 18: 1.05e-1 -> 9.80e-2.
  * block 24: 1.80e-2 -> 1.63e-2.
  The final amplification A_24 falls from 3.44 to 2.88 (absorb, prior W_K: 1.86). For teacher, A_24 = 3.07, but the
  injections are larger.

**Tie family. Control: the in-house static T-ps+wf build** (`seq_t.py static`). It uses the same rank map, I3 split,
PS_EPS 1e-4 and 220,908,544 parameters. Its statistics are the E018 statistics frames with all tokens, not E020's heal
statistics. Per-(pair, matrix) residual fractions J/J_total match E020's waterfill.csv rho/rho0 closely: e.g. 0.7438 vs
0.7372 (1-2 fc2), 0.0766 vs 0.0765 (1-2 qkv), 0.1291 vs 0.1286 (17-18 fc1). Absolute J_total runs 1.0-1.7 times higher
because the statistics differ.

| row | change (bytes) | rel1 | rel2 | rel3 | rel4 | rel_mean | Δ rel_mean vs static tie | Δ rel4 |
|---|---|---|---|---|---|---|---|---|
| T-static (control) | none | 0.02975 | 0.11807 | 0.14800 | 0.01659 | 0.07810 | 0 | 0 |
| T-staticTail | O3 fc2 refit of untied B19-B23, prior W, val eps (1 at B19 and B23, inf otherwise), 0 B | = | = | = | 0.01487 | 0.07767 | -0.55 [-0.72, -0.40] | **-10.94 [-13.07, -8.59]** |
| T-staticB | sequential bias absorption, all 24 fc2 biases, 0 B | 0.02774 | 0.11247 | 0.14522 | 0.01650 | 0.07548 | **-3.42 [-3.71, -3.12]** | -0.53 [-1.83, +0.84] |
| T-seqT, eps_W 1e-2 | O2 W~ per application, then PS (same ranks), 0 B | 0.03811 | 0.51554 | 1.18909 | 0.51047 | 0.56330 | **+197.6 [194.8, 200.4]** | very large |
| T-seqT, eps_W 1 | as above with 100x ridge, 0 B | 0.03337 | 0.36112 | 0.69567 | 0.41901 | 0.37729 | **+157.5 [154.7, 160.4]** | +322.9 [309.2, 335.4] |
| T-seqT+tail, eps_W 1e-2 | seqT then tail O3 refit, 0 B | 0.03811 | 0.51554 | 1.18909 | 0.14412 | 0.47171 | +179.8 [177.2, 182.5] | +216.2 (tail cut rel4 0.510 -> 0.144) |

* The seqT failure is mechanical. The `W~` targets move far from W even under small drift:
  * pair 3-4 (input drift 6.8e-3): rel_change ||W~ - W||/||W|| = 0.13-0.32.
  * pair 17-18: rel_change 1.1-1.7, whitened change 0.25-0.90.
  The PS objective J against those targets falls (e.g. 17-18 fc1 17.0 vs 75.8), but the targets themselves are wrong
  off-sample. The cause is a full q x q regression `W C_tc (C_cc + lam I)^-1` from about 58k strongly correlated tokens,
  with q up to 4096 (`tieinfo_tie_seqT_e0.01.csv`).
* **Cross-family proxy warning (MEASURED, 3 points).**

  | row | rel_mean | rel4 | U lp |
  |---|---|---|---|
  | W-bc | 0.1199 | 0.0925 | +70.19 |
  | W-ridge | 0.0286 | 0.0224 | +13.79 |
  | in-house T-ps+wf | 0.0781 | 0.0166 | +6.18 |

  rel_mean ranks the tie worse than W-ridge, but U ranks it better. rel4 orders all three the same way as U. Either
  rel_mean is not comparable across families (consistent with the E013 warning about the P1d probe), or the in-house tie
  differs from the harness build (different statistics). This is not resolved here. **Tie predictions therefore use
  within-family proportional rules only.**

## 10. Predictions in log-points (U raw AbsRel vs unpruned L; PREDICTED)

Calibration (DERIVED, width family only, two points, weak). E014 W2401 FLAP-uniform+bc has fid rel_mean 0.11986 and
+70.19 lp. E018 W-ridge has 0.028568 and +13.79 lp, on the same 48 fidelity frames and the same taps. The slope through
the origin is 483-585 lp per unit of rel_mean; the secant slope is 618. **Use s_W ~ 480-620 lp per unit rel_mean.** For
the tied family there is no measured tap/lp pair on the MoGe trunk. E013 showed proxies do not rank across families,
so tied predictions use a within-family proportional rule, `lp_new ~ lp_static x (rel_new / rel_static)` (one point,
through the origin, weak).

| change | proxy Δ (100 ln) rel_mean / rel4 | rule | PREDICTED Δ U lp (paired, vs control) |
|---|---|---|---|
| W-SEQ-absorb_sp vs W-ridge | -13.04 / -9.26 | s_W x Δrel_mean = 483-618 x (-0.00349) = -1.69 to -2.16; rel4-proportional: 13.79 x (0.02042/0.02240 - 1) = -1.22 | **-1.7, range -1.2 to -2.2**; point estimate +12.1 lp vs L |
| W-SEQ-absorb vs W-ridge | -12.24 / -11.80 | -1.59 to -2.03; rel4: -1.53 | -1.5 to -2.0 |
| W-SEQ-absorbbias_sp vs W-ridge | -0.95 / -3.68 | -0.13 to -0.17; rel4: -0.50 | -0.1 to -0.5 |
| W-SEQ-teacher_sp vs W-ridge | +2.87 / +1.84 | +0.40 to +0.51; rel4: +0.26 | +0.3 to +0.5 (worse) |
| W-SEQ-teacher vs W-ridge | +16.26 / +23.37 | +2.44 to +3.12; rel4: +3.63 | +2.4 to +3.6 (worse) |
| T-staticTail vs T-ps+wf | -0.55 / -10.94 | 6.18 x (ratio - 1): rel_mean -0.03, rel4 -0.64 | -0.0 to -0.7 |
| T-staticB vs T-ps+wf | -3.42 / -0.53 | rel_mean -0.21, rel4 -0.03 | -0.0 to -0.2 |
| T-seqT (eps_W 1e-2) vs T-ps+wf | +197.6 / +341 | not mappable (far outside the calibration range) | strongly worse (tens of lp); do not run |
| T-seqT (eps_W 1) vs T-ps+wf | +157.5 / +322.9 | not mappable | strongly worse; do not run |

Reasoning chain for the headline prediction:
1. Within the width family, the U lp vs L tracks rel_mean roughly proportionally: two MEASURED points, slope 483-618.
2. absorb_sp changes rel_mean by -12.2% with a tight CI, so lp should fall by about 12% of 13.79, i.e. -1.7.
3. rel4 alone gives a smaller value, -1.2. The range covers both rules.
4. Main risks:
   * The calibration has 2 points from a 4-fold larger change.
   * The proxy and the real metric disagree across families (section 9).
   * Paired U CIs for same-mask variants are not measured. E018's cross-family paired half-width is about 9 lp. The
     same-mask paired half-width is unknown (PREDICTED 2-4 lp), so a -1.7 lp effect is probably not resolvable on the
     104 dev_select frames.

**Why O3 helps and O2 hurts (interpretation; the hypothesis is consistent with all four W rows).**
* Linearising, O2 removes `B^mlp e_k`, the MLP branch's own response to the incoming drift. The O2 row is worse with
  either prior, while its local held-out error is lower, so the teacher MLP's response to drift is on balance corrective
  in this trunk. Removing it lets drift through.
* O3 keeps a ridge-shrunk version of that response, since the static prior or W_K is kept for eps -> inf. It adds a
  correction toward `h^t_{k+1}`, which acts on the drift that is linearly visible in the kept hidden units.
* The bias-only control shows that the mean drift is a small part. The useful part is the low-rank, high-variance
  directions that a strongly ridged (eps = 1) weight update can capture.
* Untested alternative explanation: O3's gain depends on the γ_2^2 row weighting used in eps selection.

## 11. Registrable experiments

All three are zero-byte. Each is built from train-role statistics only (the 48 E018 statistics frames, RGB, no
labels), and each reads U on the 104 dev_select frames once, as a registered read. Each requires a harness path
that accepts the built weights (W: a `comp_*.npz` fc2/bias override; T: application files or a SEQ build option).
That path does not exist yet and is a code change for the owning session. The constructions here are scratch
prototypes, not registered code.

**SEQ-1: W-ridge-SEQ3 (O3 sequential width compensation).**
* Hypothesis: replacing W-ridge's fc2/bias by the O3 sequential refit (static prior, eps from {1e-6..1, inf} on the
  E018 35/13 fit/val split, γ_2^2-weighted) lowers U raw AbsRel. PREDICTED -1.7 lp (range -1.2 to -2.2).
* Rows:
  * W-ridge (control, E018 row re-read in the same run);
  * W-ridge-SEQ3 (`seq/out/comp_absorb_sp.npz`, rebuilt by `seq_w.py absorb_sp fit`);
  * W-ridge-SEQ2-teacher, as a proxy-direction control. PREDICTED +2.4 to +3.6, i.e. worse; it checks that the
    tap proxy's direction transfers to U within the W family.
* Controls: the teacher L row reproduces E003; masks are bit-identical; the parameter count is 221,015,320 in all rows;
  the CPU-built static reproduces E018 fidelity (0.0285678).
* Criterion, paired lp vs W-ridge with a 90% group bootstrap. Adopt if Δ <= -1.0 and the CI upper bound is < +0.5
  (non-inferior, zero cost). Reject if Δ >= 0. Otherwise the result is inconclusive and W-ridge stays.
* Use: if it is adopted, W-ridge-SEQ3 replaces W-ridge as the initialisation of the W arm in heals after E017 (not
  E017 itself) and as the W-family zero-shot row. It is never used to rank W against T: the proxy is not valid across
  families.

**SEQ-2: T-ps+wf + zero-byte drift absorption (tail O3 refit + sequential bias absorption).**
* Hypothesis: on the T-ps+wf build, (a) the O3 refit of the untied B19-B23 fc2 and (b) mean-drift absorption into all
  24 fc2 biases lower U raw AbsRel. PREDICTED (a) -0.0 to -0.7 lp, (b) -0.0 to -0.2 lp, and the combination about
  -0.2 to -0.8 lp. The combination is not measured, and additivity is assumed.
* Rows:
  * T-ps+wf (control);
  * T-ps+wf+tail;
  * T-ps+wf+tail+B. B is applied after tail, sequentially, and its proxy is to be measured before the read.
* Controls: the parameter count stays 220,908,544; tied shared tensors are bit-identical to the control; only the
  B19-B23 fc2 weights/biases and the 18 private fc2 biases change.
* Criterion: adopt if the paired Δ is <= -0.5 with the CI upper bound < +0.5.
* Use: this is a free post-processing step for the T arm and for any later tied build. It is registrable only after the
  harness T-ps+wf build reproduces these proxy deltas with the E020 statistics: the gate is |proxy Δ difference|
  <= 2 ln on rel4.

**SEQ-3 (diagnostic first, not yet registrable): T-ps+wf-SEQ3, the O3 target inside the PS tie, plus the well-regularised O2 check.**
* Hypothesis: replacing `W~ = W C_tc C_cc^-1` with the O3 target for fc2, i.e. the γ_2^-1(y1^t - y1^c)-augmented
  cross-moment, ridge-shrunk toward W_u with eps chosen on the 35/13 split, and then the same PS/rank map, lowers the
  tied trunk's tap error as it did for W. O2 inside the tie is already ruled out on the proxy: +197.6 at eps_W 1e-2 and +157.5 at eps_W 1
  (MEASURED). O3 inside the tie is not yet built or measured.
* Gate before registration (proxy, train-role only): rel_mean Δ <= -5 ln with the CI upper bound < 0 vs the static tie,
  and rel4 not worse.
* Rows if it passes: T-ps+wf, T-ps+wf-SEQ3.
* Criterion as in SEQ-2.
* Use: it decides whether the sequential construction generalises to the tied family. If it fails, SEQ stays a
  W-family-only tool.

## 12. Caveats

* The proxy is the harness tap fidelity, not the metric. The lp mapping comes from 2 width-family points, and the
  real-metric CI half-widths are about 9-10 lp (E018), larger than most predicted SEQ effects.
* Memory: one early in-process tie fit reached RSS 3.50 GB, above the 3 GB cap. It was stopped and none of its outputs
  were used. The largest accepted run peaked at 2.97 GB (T-seqT+tail evaluation).
* Retained candidate artefacts (scratch, can be rebuilt with the scripts):
  * `seq/out/comp_absorb_sp.npz` and `comp_absorb.npz`: W-SEQ3 fc2 weights and biases.
  * `comp_teacher.npz`: the SEQ-1 control row.
  * `apps_tie_static`, `apps_tie_staticTail`, `apps_tie_staticB`: the in-house tied applications.
  Stream states and rejected seqT applications were deleted.
* Statistics: one set of 48 frames (26-28 groups), 13 validation frames for eps (about 4 groups per family). The bootstrap
  CI on the proxy covers frame and group resampling only, not refitting variance (one fit per variant, deterministic, no
  seed dependence).
* CPU fp32 versus MPS fp32: the static control reproduced the MPS fidelity to 6 digits. Stream caches are fp16 (rounding
  energy about 1e-7 relative, below the 1.6e-4 smallest drift).
* T-SEQ was built in-house (`seq_t.py`, reusing tying.ps_tie, compute_alignment, aligned_params, align_stats and
  tied_application unchanged). Its static control is the in-house reproduction of T-ps+wf on these 48 frames. It was not
  bit-checked against the harness build, because no tap fidelity of the E018 T-ps+wf row exists.
* Nothing here used dev_select, ground truth or labels. The literature analogues (GPTQ/OBC sequential mode; asymmetric
  "teacher-input" calibration of the GPTAQ type; Nagel-style bias correction) are cited qualitatively only, with no
  numbers quoted.
