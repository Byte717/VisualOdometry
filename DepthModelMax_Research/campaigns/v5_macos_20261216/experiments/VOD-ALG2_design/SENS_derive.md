# SENS: head-sensitivity-weighted local objectives and the scale/shape split

VO-Depth Mac campaign, line SENS, 2026-12-25. Unregistered derivation note: no code was edited, nothing was run on MPS,
and nothing was downloaded. Every number carries one of these labels:

* **MEASURED**: read from a registered artifact, with its path given.
* **MEASURED-pilot**: measured here on CPU from the teacher's own outputs on 3 TRAIN frames, RGB only, no GT (§3.5).
* **DERIVED**: computed here from measured data. When it uses the existing registered dev_select rows (per_image.csv and
  sketch.jsonl), it is a diagnostic of rows that were already read. No new GT was accessed.
* **PREDICTED**: a forecast, with a range and a reasoning chain.

Scripts and outputs are under `/private/tmp/claude-502/s/825626827942/scratchpad/alg2/` (listed in the Appendix).

---------------------------------------------------------------------------------------------------------------------

## 0. Results in one page

1. **Most of the raw AbsRel loss is in the scale channel, and the scale-head path carries it.** DERIVED from the
   E018 rows. Replace only the compressed model's metric scale `log s` with the teacher's (the "swap" counterfactual)
   and the U raw AbsRel log-ratios change as follows:
   * W-ridge: +13.8 -> **+1.9** lp
   * T-ps+wf: +6.2 -> **+1.1** lp
   * T-ps: +18.0 -> +4.0 lp
   * W-bc: +70.2 -> +32.6 lp

   In K they are: W-ridge +20.8 -> +5.3, T-ps+wf +12.4 -> +7.2. Removing only 25 % of W-ridge's per-frame scale-head
   error already gives +7.7 lp (U).
2. **The "W-ridge loses scale, T-ps+wf loses shape" split is real in absolute units.** DERIVED. The pooled family
   differences in absolute AbsRel (U) are:

   | | oracle AbsRel (shape) | raw AbsRel |
   |---|---|---|
   | W-ridge | +0.0039 | +0.0116 |
   | T-ps+wf | +0.0071 | +0.0038 |

   The scale-head output error `Δlog s` (teacher-relative, GT-free; U, dev) is bias +3.54 / sd 4.96 / rms 6.09 lp for
   W-ridge, against +0.56 / 3.35 / 3.40 lp for T-ps+wf. The mechanism has three parts:
   * MoGe-2's scale head reads only the CLS token at tap 24.
   * MEASURED-pilot: per token, the scale-head gradient energy on the CLS is 143× (state 1) to 1.3e5× (state 23) that
     on a patch token. The CLS holds 86-99 % of all scale-gradient energy from state 18 on. In the GN-weighted fc2
     objective of blocks 18-24, one CLS token outweighs all 1200 patch tokens together by 4-120×.
   * W-ridge's GLOBAL allocation pruned blocks 21-24 hardest (keep 2183, 2075, 1648, 1026 of 4096; MEASURED). Its
     statistics weight the CLS at 1/1209 per token. The CLS cosine at tap 24 dropped from 0.976 (uniform) to 0.952
     while patch-tap error improved (rel_mean 0.042 -> 0.029; MEASURED, E018_wridge_plan/fidelity.csv). T-ps+wf ties
     only blocks 1-18 and leaves blocks 19-24 exact. Its error enters early, so taps 6/12/18 carry it as shape, and the
     CLS sees it only after attention-averaging.
3. **The GT-free surrogate is plain teacher-relative log-MSE, with no extra scale weight (λ_s = 1).** DERIVED from the
   teacher's own error field (sketches). The raw-AbsRel curvature is the same per unit squared log error for a
   frame-global offset and for i.i.d. per-pixel noise:
   * U: 0.47-0.66 vs 0.50-0.58 lp/lp²
   * K: 0.76-1.09 vs 0.79-1.09 lp/lp²

   So the large damage from small tap errors comes from the head's Jacobian, not from the metric.
4. **Closed forms.** The Gauss-Newton matrix G_j of L = mean_p (ℓ_p − ℓ^T_p)² (U readout, teacher outputs, train
   frames) enters the compressors as follows:
   * **Ridge:** the fc2 compensation is invariant to any output-side metric (Theorem 1). G changes only the token
     weights (C -> C^ω, CLS weighted by ω_b), the weighted Schur saliency, and the cross-block currency.
   * **PS-tie:** P -> P_w = μ_aC_a(μ_aC_a+μ_bC_b)^{-1}μ_bC_b. Water-filling weights w_i ∝ μ_i N_i.

   Worked example on real statistics (DINOv2-L pair 17-18 qkv, r = 101): at sensitivity ratio κ = μ_a/μ_b = 2 or 4,
   P_w lowers the held-out weighted objective by 10.4 % or 34.5 % relative to P.
5. **Negative result that constrains the post-hoc scale fix.** MEASURED. E016's CLS re-alignment (TRA) halved the
   train-held-out CLS error (rel 0.641 -> 0.181/0.199), but on dev it did not reduce the per-frame scale-head error:
   Δlog s rms went 12.48 -> 12.86 (identity prior) and 15.34 (zero prior). Only the bias moved (4.62 -> 1.70/1.48).
   Teacher+TRA with the zero prior added 5.61 lp rms of scale error by itself. Post-hoc linear CLS fixes are therefore
   a bias fix until shown otherwise. Protect the scale path inside the compressor (§7), not after it.
6. **Three registrable experiments (§11):**
   * SENS-A: GN-currency + CLS-weighted W-ridge allocation, same budget. PREDICTED −3 to −9 lp vs W-ridge (U).
   * SENS-B: PS_w + GN water-filling for the tied arm at the same bytes. PREDICTED −1 to −5 lp vs T-ps+wf.
   * SENS-C: scale-path bias/low-rank fix with GT-free augmentation, zero parameters. PREDICTED −3 to −7 lp on
     W-ridge and 0 to −2 lp on T-ps+wf. Teacher null control exact by construction.

   None of them changes a parameter count.

---------------------------------------------------------------------------------------------------------------------

## 1. Notation and units

* x: one image. Ω(x): the teacher-valid pixels of the U readout. |Ω|: their count.
* Trunk residual states h_j ∈ R^{N×d}, j = 0..24 (after j blocks). Token t = 0 is the CLS; t = 1..N_p are patches.
  N_p ≈ 1200, N = N_p + 1, d = 1024.
* Taps: z_l = LN_final(h_l) for l ∈ {6, 12, 18, 24} (1-based states; MoGe-2 `intermediate_layers` [5, 11, 17, 23]).
  The neck reads the PATCH tokens of all four taps. The scale head reads ONLY the CLS of z_24:
  log s = MLP_{1024→1024→1024→1}(z_24,cls) with ReLU (MEASURED: pinned moge/model/modules/mlp.py and checkpoint config).
* U readout: D_p = s·(z_p + t), where (focal, t) are recovered from the affine-invariant point map
  (research_reset/models/moge_adapter.py).
* Log-depth ℓ_p = log D_p (natural log of metres). Teacher: ℓ^T_p. Student error δ_p = ℓ_p − ℓ^T_p.
* **lp** (log-points) = 100 × natural-log units. A metric log ratio of +x lp is a ratio of e^{x/100}.
* **Distillation loss** (GT-free; teacher outputs only):

      L(x) = (1/|Ω|) Σ_{p∈Ω} δ_p²  =  δ̄²  +  (1/|Ω|) Σ_p (δ_p − δ̄)²
             [global channel]   [shape channel]

  Here δ̄ = mean_p δ_p. In U, δ̄ = Δlog s + (global change from the focal/shift recovery). The units are lp² when
  δ is in lp.
* Layer scales: ls1_b, ls2_b ∈ R^d of block b. Block b writes h_b = h_{b-1} + ls1 ⊙ attn(·) + ls2 ⊙ mlp(·).
* Matrices m ∈ {qkv, proj, fc1, fc2}, stored out × in. Input second moments: C_u = E_t[x x^T] over all tokens (CLS
  included, weight 1/N per token) of block u.

---------------------------------------------------------------------------------------------------------------------

## 2. Diagnosis: where the raw-AbsRel loss sits

### 2.1 Counterfactual decomposition (DERIVED from the registered E018 rows; U and K; 104 frames, 26 groups)

Sources: `experiments/VOD-E018_ladder_eval/*_dev/{per_image.csv, sketch.jsonl}` and
`VOD-E018_wbc_eval/*_dev/...`. The sketch reproduces raw AbsRel to ≤ 0.001 (check in `a1_scale_shape.py`). Pooling
is the registered one: the per-family log of the mean ratio, then the equal-weight mean over the three families.

**Δlog s** = log_metric_scale(model) − log_metric_scale(L) on the same frame. It is GT-free because only the two
models' outputs are compared.

**swap** = the model's own shape with the teacher's metric scale (r → r·e^{−Δlog s}). Because D = s·(z+t) is exactly
linear in s, this is exact, not approximate.

**scale-only** = the teacher's shape with the model's scale.

| row (U) | raw lp (MEASURED) | oracle lp (MEASURED) | Δlog s mean / sd / rms (lp) | swap lp | scale-only lp |
|---|---|---|---|---|---|
| W-bc (W2401) | +70.19 | +46.29 | +4.62 / 11.59 / 12.48 | +32.62 | +41.38 |
| W-ridge | +13.79 | +9.21 | +3.54 / 4.96 / 6.09 | **+1.86** | +11.39 |
| T-meanC | +37.79 | +35.12 | +0.09 / 6.18 / 6.18 | +25.51 | +20.98 |
| T-ps | +17.96 | +24.52 | +0.67 / 4.25 / 4.30 | +4.03 | +16.13 |
| T-psc | +16.55 | +24.21 | −0.23 / 4.22 / 4.22 | +4.14 | +16.85 |
| T-ps+wf | +6.18 | +14.08 | +0.56 / 3.35 / 3.40 | **+1.13** | +8.28 |
| ViT-B | +13.70 | +11.93 | −8.61 / 6.76 / 10.95 | +22.10 | +43.22 |

In K: W-ridge raw +20.79 / swap +5.33 / scale-only +21.62. T-ps+wf raw +12.37 / swap +7.22 / scale-only +10.47.

**Partial repair** (the scale is moved a fraction α of the way to the teacher's on every frame; DERIVED):

| | α = 0 | 0.25 | 0.5 | 0.75 | 1 |
|---|---|---|---|---|---|
| U W-ridge | 13.78 | 7.69 | 3.44 | 1.25 | 1.86 |
| U T-ps+wf | 6.16 | 4.18 | 2.67 | 1.66 | 1.13 |
| K W-ridge | 20.79 | 12.31 | 6.85 | 4.30 | 5.33 |
| K T-ps+wf | 12.36 | 8.94 | 7.03 | 6.67 | 7.22 |

**Realistic scalar repairs** (leave-one-group-out on the dev rows; diagnostic of what a TRAIN-estimated constant could
do):

| | constant LOGO (U / K) | affine LOGO (U / K) |
|---|---|---|
| W-ridge | 13.8 -> 8.60 / 20.8 -> 11.57 | 8.16 / 12.25 |
| T-ps+wf | 6.81 / 12.38 (no gain: bias only 0.56) | 6.88 / 12.63 |

ViT-B is the reverse case. Its scale head is worse (bias −8.6), so the swap makes it look worse against L's shape
(+22.1). The swap is a scale-path diagnostic, not a ranking.

**Absolute AbsRel** (pooled family differences vs L, U; DERIVED). Teacher: raw 0.1023, oracle 0.0636.

| | raw | oracle |
|---|---|---|
| W-ridge | +0.0116 | +0.0039 |
| T-ps+wf | +0.0038 | +0.0071 |

The oracle log-ratio (+9.2 vs +14.1) and the raw log-ratio (+13.8 vs +6.2) have different denominators (0.0636 vs
0.1023). In absolute units, T-ps+wf adds 1.8× W-ridge's shape error, and W-ridge adds 3.1× T-ps+wf's raw error. **The
split is genuine.**

### 2.2 How the metric turns log errors into lp, and why λ_s = 1 (DERIVED from the teacher rows)

Notation for this subsection:
* r_p = D_p/D^gt_p for the teacher.
* b_x = E_p[r_p·sgn(r_p − 1)]: the first-order slope of a frame's AbsRel in a global log offset ε.
* f(0): the density of log r at 0.

**Global channel.** A uniform per-frame offset ε ~ N(b, σ²) applied to the teacher's own sketches gives a pooled raw
lp. U: σ = 2 / 3 / 5 lp -> +2.64 / +5.20 / +11.69 lp. K: +4.35 / +8.71 / +19.06 lp.

The deterministic curve is asymmetric because the teacher is biased near in Argoverse2 (+6.3 lp) and Taskonomy
(+3.6 lp), measured as the mean s_i in U. U: ε = −2 lp -> +6.68, ε = +2 lp -> −2.44, minimum near +2 lp. The
second-order coefficient is κ_U ≈ 0.47-0.66 lp per lp² and κ_K ≈ 0.76-1.09.

**Shape channel.** I.i.d. per-pixel log noise τ applied to the same sketches gives U: τ = 2 / 5 lp -> +2.32 / +12.38 lp
(0.58 / 0.50 lp/lp²), and K: +4.35 / +19.84 (1.09 / 0.79). f(0) ≈ 5.1 (U) and 7.6 (K) per unit log r.

**Consequence.** To second order (with the first-order term averaged over the unknown sign of the teacher's error,
which is GT-dependent and cannot be used), E[raw lp] ≈ κ·E[L] with the SAME κ for δ̄² and for the shape term. The
GN-consistent, GT-free objective is therefore L with λ_s = 1: plain teacher-relative log-MSE. Squared error in the
log scale needs no extra weight.

**What amplifies small tap errors into large lp is the head Jacobian.** One CLS direction moves every pixel's δ by the
same amount, so a CLS error at relative size 0.3 (W-ridge, cos 0.952) moves L by Δlog s² ≈ 37 lp². A patch error at
relative size 0.02-0.05 is spread through the neck. Check: κ_U·E[Δlog s²] for W-ridge with b removed gives
0.5 × 4.96² ≈ 12.3 lp, against the scale-only counterfactual of +11.4 lp (DERIVED).

### 2.3 Where each method puts its error (mechanism; the evidence is listed)

**(a) The scale path is the CLS stream through the last blocks.** MEASURED-pilot (§3.5): exact ∂log s/∂h_j on 3 train
frames. The CLS share of the total scale-gradient energy is 0.11 at state 1, 0.23 at state 6, 0.60 at 12, 0.86 at 18,
0.93 at 20, and 0.99 at 23. Per token, the CLS-to-patch energy ratio is 143 at state 1, 350 at 6, 1.9e3 at 12, 7.7e3
at 18, 4.8e4 at 22, and 1.3e5 at 23.

**(b) The last blocks dominate the final residual.** MEASURED from the weights and the pilot:
* ls2² (MoGe-2 trunk) rises from 0.009-0.06 in blocks 1-12 to 3.2, 6.9, 16.6, 43.1, 82.1, 99.2 in blocks 19-24.
* The patch residual RMS goes 0.05 (states 2-11) -> 0.39 (18) -> 1.87 (23) -> 5.44 (24). The CLS RMS reaches 2.94 at
  24.
* Per unit of fc2-output error on the CLS, the scale-channel GN weight ls2²·||∂log s/∂h_cls||² is about 0.42, 0.45 and
  0.33 for blocks 24, 23 and 22. It is 0.0033 for block 12 and 0.00085 for block 6, a range of 100-500×.

**(c) W-ridge.** The registered global OBS currency is "increment / block output fluctuation energy", a relative
error. The docstring says it has "no downstream sensitivity weight". It cut blocks 21-24 to 2183/2075/1648/1026
(MEASURED, block_keep.csv). The token statistics weight the CLS at 1/1209 (MEASURED: 58,048 tokens / 48 frames). The
selection rule ranks plans by mean PATCH-tap rel error. Global beat uniform there (0.029 vs 0.042), while the CLS
cosine fell from 0.976 to 0.952 (MEASURED, fidelity.csv). Result: Δlog s bias +3.54 and sd 4.96, versus T-ps+wf's
+0.56 and 3.35. **W-ridge buys patch-tap fidelity with CLS fidelity, and the frozen scale head turns that into ~12 of
its 13.8 lp.**

**(d) T-ps+wf.** F9 ties blocks 1-18 only, so blocks 19-24, where the scale path lives, are exact. Its error is
injected at states ≤ 18. Taps 6/12/18 read it directly as SHAPE: oracle +14.1, shape-path global change rms 4.6 lp.
The CLS receives it only through attention in blocks 19-24, as an average over about 1200 patch tokens, which shrinks
token-independent error. Water-filling moved rank to the late tied pairs (MEASURED, rank_map.json: qkv 15 -> 163,
fc1 3 -> 206). This lowered the residual scale error: Δlog s rms was 4.30 for T-ps and 3.40 for T-ps+wf.

**(e) The fix that combines their strengths.** Keep W-ridge's per-token ridge compensation, which gives the best
oracle/shape of any row (+9.2). Stop paying for it with the CLS. That means a sensitivity-weighted allocation that
protects blocks 19-24 and the CLS (§4, SENS-A). The structural control "W-ridge-L6" copies T-ps+wf's exact last six
blocks (§8). For the tied arm, the remaining scale error is small and mostly variance, so the gain must come from
shape-side GN weighting (§5, SENS-B).

### 2.4 Why the post-hoc CLS re-alignment (TRA) failed on dev (MEASURED + DERIVED)

MEASURED (E016 rows vs L, U, dev, Δlog s):

| row | bias | rms |
|---|---|---|
| W-bc | +4.62 | 12.48 |
| W-bc+TRA (zero prior) | +1.48 | 15.34 |
| W-bc+TRAi (identity prior) | +1.70 | 12.86 |
| teacher+TRA (zero prior) | +0.64 | 5.61 |
| teacher+TRAi | 0 | 0 (exact) |

DERIVED worked example on the same TRAIN moments (§6) with a Gaussian surrogate of the CLS distribution. TRAi cuts the
scale-head error on the 48 train "selection" frames from 17.6 to 9.6 lp rms. On dev, it removed the bias but not the
variance.

Explanation:
1. The fit has n = 48 frames against d = 1024 inputs.
2. The fit and selection train frames share groups (heal.py / alloc.py docstrings record this overlap), so the
   train-held-out gain is optimistic.
3. The zero prior additionally projects dev CLS components outside the 47-dim training span toward the mean. That is
   the 5.61 lp teacher damage.

Conclusion: a post-hoc linear scale fix is a bias fix unless n ≫ (number of fitted parameters) and the fit is
group-disjoint. §6 builds a 64-parameter version and a GT-free way to raise n.

---------------------------------------------------------------------------------------------------------------------

## 3. The head-sensitivity metric (Gauss-Newton / Fisher of the distillation loss)

### 3.1 Definition

Linearize the frozen teacher readout around the teacher's own state h_j (train frame x): δ ≈ J_j e for a
perturbation e of state j, where J_j = ∂δ/∂h_j ∈ R^{|Ω|×Nd}. Then

    L ≈ e^T G_j e,      G_j = (1/|Ω|) E_x[ J_j^T J_j ]          (units: lp² per unit² of residual)

This is the Gauss-Newton matrix of L at the teacher. It equals the Fisher matrix of the Gaussian model
ℓ ~ N(ℓ^T, σ²I) up to 1/σ². It needs only the teacher's outputs (no GT) and is estimated on TRAIN frames.

### 3.2 Token-class block-diagonal form

If per-token errors are zero-mean and uncorrelated across tokens (or across the patch/CLS classes), the cross-token
blocks drop out in expectation:

    E[L] ≈ Σ_t e_t^T G_{j,t} e_t,      G_{j,t} = (1/|Ω|) E[J_{j,t}^T J_{j,t}]  (d × d)

Stationarity over patch positions gives two classes: G_j^{p} (per patch token) and G_j^{c} (the CLS). Define

    ω_j = tr G_j^{c} / tr G_j^{p}      (per-token CLS weight at state j)

Every current statistic weights the CLS by 1 relative to a patch token (1/N of the total). GN says ω_j.

### 3.3 Per-matrix weights

* **proj and fc2** write ls ⊙ (E x_t) into h_b. Their local GN loss is Σ_t (E x_t)^T diag(ls) G_{b,t} diag(ls) (E x_t).
* **Scalar form** (the first closed form): replace diag(ls) G diag(ls) by μ_{b,c} I with

      μ_{b,c} = (1/d) Σ_i ls_i² (G_b^{c})_ii.

  Then

      J^GN_{b,m} = μ_{b,p} · tr(E C^ω_b E^T),   C^ω_b = (1/T)[Σ_{patch} x x^T + ω_b Σ_{CLS} x x^T]

  with T = tokens + (ω_b − 1)·frames (normalization keeps tr C^ω comparable).
* **qkv and fc1** (internal outputs): use the K-FAC output factor Γ_{b,m} = E_t[g_t g_t^T], with g the gradient of a
  probe loss at the matrix output (Hutchinson, below). First-order fallback: the block's μ with ls1 (qkv) or ls2
  (fc1).

### 3.4 Estimators and cost (TRAIN frames, teacher only)

* **Scale channel (exact).** One VJP of log s through the trunk, block by block (one block's graph in memory), gives
  ∂log s/∂h_{j,t} for all j and t.
* **Shape and global channels.** Hutchinson VJP: for Rademacher v over pixels, mean-removed for shape,
  E[(J^T v)(J^T v)^T] = J^T J. The forward variant is finite differences: Rademacher token perturbations σ·ξ with
  ||Δδ||²/σ² ≈ ξ^T J^T J ξ.
* **K-FAC Γ** comes from hooks during the same VJP passes.
* **Cost on MPS** at 1200 tokens (teacher forward ≈ 0.4 s; MEASURED E018 forward_s ≈ 0.42 s for a compressed row):
  1 scale VJP + 4 shape VJPs ≈ 6-10 s per frame, so 48 frames ≈ 5-8 min.

Storage:
* scalar μ and ω: KB
* scale-head M_cls: 8 MB
* full Γ for all 96 matrices: ≈ 2.7 GB fp32 (optional; only the two-sided variant needs it)

### 3.5 Pilot measurements (MEASURED-pilot; CPU fp32, 2 threads, ≤ 2.95 GB RSS)

* Frames: 3 TRAIN frames, one per family: ARKitScenes 219cfda16170a0e1, Argoverse2 510da26c3ef349d0, Taskonomy
  74f21e283fcc9647.
* Inputs: RGB only, max area 400k, 1200 tokens.
* Scripts: `a5_gn_pilot.py` (exact scale VJP; raw records in `a5_gn_pilot.jsonl`) and `a5b_gn_fd.py` (finite
  differences).
* The block-wise forward reproduces `moge_adapter.encode_layers` exactly (feature and CLS max |diff| 0.0).
* Sanity checks:
  * At state 24, a patch perturbation leaves log s unchanged and a CLS perturbation leaves shape unchanged (2e-15).
  * At state 24 the finite-difference CLS estimate (0.0044) matches the exact VJP (0.0036) within χ²₁ noise.

Exact scale-channel profile (geometric mean over the 3 frames; per token, units of (log s)² per unit² of residual
perturbation):

| state j | patch RMS | CLS RMS | patch GN | CLS GN | CLS/patch | CLS share of total |
|---|---|---|---|---|---|---|
| 1 | 0.111 | 0.075 | 4.5e-4 | 6.5e-2 | 143 | 0.11 |
| 6 | 0.056 | 0.076 | 2.0e-4 | 6.9e-2 | 350 | 0.23 |
| 12 | 0.098 | 0.132 | 2.8e-5 | 5.2e-2 | 1864 | 0.60 |
| 18 | 0.388 | 0.406 | 2.6e-6 | 2.0e-2 | 7672 | 0.86 |
| 20 | 0.743 | 0.598 | 6.6e-7 | 1.1e-2 | 1.6e4 | 0.93 |
| 22 | 1.236 | 1.079 | 1.6e-7 | 7.7e-3 | 4.8e4 | 0.97 |
| 23 | 1.865 | 1.551 | 4.1e-8 | 5.5e-3 | 1.3e5 | 0.99 |
| 24 | 5.438 | 2.938 | 0 (exact) | 4.2e-3 | ∞ | 1.00 |

Total U-readout loss L, from finite differences: `a5b_gn_fd.py`, Rademacher token perturbations of 0.1 × patch RMS or
0.3 × CLS RMS, 2 probes per (state, class), geometric mean over 3 frames. Columns:
* "shape" and "glob": per patch token, the two channels of L.
* "scale VJP": the exact per-patch-token scale-head energy, for comparison.
* "CLS total": the CLS token, both channels.
* ω_U: the per-token CLS/patch ratio.
* last column: μ_fc2(CLS) / (1200 × μ_fc2(patch)), i.e. how much one CLS token weighs against ALL patch tokens in block
  j's GN-weighted fc2 objective (ls2² included).

| state j | patch shape | patch glob | patch scale VJP | CLS total | CLS scale VJP | ω_U | CLS vs all patches |
|---|---|---|---|---|---|---|---|
| 1 | 1.3e-03 | 6.6e-03 | 4.5e-04 | 3.7e-01 | 6.5e-02 | 43 | 0.04 |
| 3 | 1.0e-03 | 3.2e-03 | 3.8e-04 | 8.3e-02 | 6.8e-02 | 15 | 0.01 |
| 6 | 3.2e-04 | 1.2e-03 | 2.0e-04 | 5.7e-01 | 6.9e-02 | 276 | 0.23 |
| 9 | 1.6e-04 | 1.3e-04 | 8.5e-05 | 3.4e-01 | 7.7e-02 | 672 | 0.56 |
| 12 | 4.0e-05 | 9.1e-05 | 2.8e-05 | 6.9e-02 | 5.2e-02 | 230 | 0.19 |
| 15 | 7.8e-06 | 1.6e-05 | 9.9e-06 | 2.8e-02 | 2.9e-02 | 645 | 0.54 |
| 18 | 3.7e-06 | 4.7e-07 | 2.6e-06 | 2.4e-02 | 2.0e-02 | 4.4e3 | 3.7 |
| 20 | 3.9e-07 | 6.4e-08 | 6.6e-07 | 2.2e-02 | 1.1e-02 | 3.8e4 | 32 |
| 22 | 1.9e-07 | 2.3e-07 | 1.6e-07 | 5.2e-03 | 7.7e-03 | 8.9e3 | 7.4 |
| 23 | 8.3e-08 | 2.5e-08 | 4.1e-08 | 7.2e-03 | 5.5e-03 | 4.7e4 | 39 |
| 24 | 3.4e-08 | 8.5e-09 | 0 | 6.4e-03 | 4.2e-03 | 1.4e5 | 120 |

Readings (MEASURED-pilot; order-of-magnitude):
1. **In blocks 18-24, one CLS token outweighs all 1200 patch tokens together in the GN-weighted fc2 objective: 4× at
   block 18, 30-40× at 20 and 23, 120× at 24.** In blocks ≤ 17 the patches dominate (CLS/all ≤ 0.6). The registered
   statistics give the CLS 1/1209 of the weight everywhere.
2. Per unit of ABSOLUTE fc2-output error on patch tokens, μ_fc2(patch) = ls2²·G^p is roughly flat across blocks, at
   0.4-10 × 10^-5. The ~10^4 rise in ls2² is cancelled by the ~10^4 fall in G^p, because the taps are LayerNorm'd and
   the residual grows. Relative-error currencies are therefore not GN-neutral.
3. Per-token ω varies 3-100× between frames (ranges in `a8_pilot_summary.json`).
4. The finite-difference linearity checks (expected ratio 4 at 2× ε) scatter between 1.6 and 27. Single-scalar χ²
   noise and nonlinearity at ε = 0.1 both contribute. The registered statistics should use VJPs (exact for the scale
   channel, Hutchinson for shape) on ≥ 48 frames.

Within-pair sensitivity ratios κ = μ_a/μ_b from the pilot (ls² × G at the pair's two states; DERIVED, noisy):

| | (1,2) | (3,4) | (5,6) | (7,8) | (9,10) | (11,12) | (13,14) | (15,16) | (17,18) |
|---|---|---|---|---|---|---|---|---|---|
| fc1/fc2 | 2.05 | 10.2 | 0.77 | 2.19 | 1.74 | 0.73 | 1.79 | 0.57 | 3.65 |
| qkv/proj | 0.99 | 4.29 | 1.21 | 2.65 | 1.12 | 0.67 | 2.17 | 0.44 | 3.15 |

---------------------------------------------------------------------------------------------------------------------

## 4. Entry into ridge (W-ridge)

### 4.1 Theorem 1 (the compensation is invariant to the output metric)

Block b's fc2 keeps hidden units K and prunes P. The compensation B (d × |K|) is added to W_K. Write e_t = W_P a_{P,t}
− B a_{K,t}. For ANY positive-definite output metric M shared by the tokens,

    argmin_B  E_t[e_t^T M e_t] + λ tr(M B B^T)  =  W_P C_PK (C_KK + λI)^{-1}

Proof: stationarity gives M[B(C_KK + λI) − W_P C_PK] = 0, and M is invertible. ∎

The GN output weighting therefore does not change the registered ridge solve for a given keep set. It enters only
through three things:
1. **Token weights.** If M depends on the token class (M^{p} = μ_p I, M^{c} = μ_c I), the solution becomes

       B_ω = W_P C^ω_PK (C^ω_KK + λI)^{-1}

   with C^ω = C^{patch} + ω_b C^{CLS} (per-token weights, §3.3). The CLS is fitted ω_b times harder.
2. **Selection.** This is the weighted Schur saliency. Removing P with compensation leaves

       J^GN(P) = μ_{b,p} tr( W_P^T diag(ls2²) W_P · S_ω(P) ),
       S_ω = C^ω_PP − C^ω_PK (C^ω_KK + λI)^{-1} C^ω_KP

   The greedy OBS path runs unchanged with V = diag(ls2) W (the existing `--fold-ls`) and H = C^ω.
3. **Allocation currency.** J^GN is in absolute downstream units (lp²), so increments are directly comparable across
   blocks. Replace "increment / block output energy" with "increment × μ_{b,p}".

   Exact for the class-split metric: the joint greedy over blocks merges the per-block paths by the GN increment.
   This is `obs_global_mask` with norm[b] = 1/μ_{b,p}, on paths recomputed with C^ω. The CLS term enters through ω_b
   in H.

### 4.2 The bias compensation must be CLS-aware

The registered +bc/+ridge bias uses token-weighted means. The CLS's own pruned contribution
W_P(a_{P,cls} − ā_P) − B(a_{K,cls} − ā_K) is a near-constant vector across frames: it is atypical but stable. That
predicts the scale BIAS seen (+3.5 lp), not just variance. With C^ω and ω-weighted means, the fitted bias b' moves
toward the CLS's value as ω grows. This is free.

### 4.3 What the GN currency does to the allocation (DERIVED; same budget, 40,680 units pruned)

Reconstruction from `neuron_stats.npz` score_obs (paths are monotone in all 24 blocks) reproduces the registered
global keep to ±2 units per block. Re-merging under other currencies at the same budget:

| currency | keep per block 1..24 |
|---|---|
| relative (registered) | 512 924 1493 1943 1786 2641 2389 3087 3282 3161 3403 3356 3090 3297 3027 2868 2890 2429 2594 2518 2183 2075 1649 1027 |
| absolute × ls2² (G uniform) | 512×7, 920 1177 1045 2057 2418 2766 3512 3663 3797 4015 4094 4096×6 |
| L6 control (blocks 19-24 exact) | 512 696 1104 1345 1254 2116 1661 2211 2303 2195 2462 2418 2222 2439 2178 2106 2192 1634 4096×6 |

Using the pilot's GN weights (3 frames), the currency is increment × ls2² × G^p_b. "+CLS" multiplies by
(1 + ω_b/1200), assuming the CLS's per-unit error equals the patch mean in the increments. Paths are recomputed with
C^ω in SENS-A; this re-merge only illustrates the direction.

| currency | keep per block 1..24 |
|---|---|
| GN, patch tokens only | 702 1777 2506 1637 1939 2734 2679 3088 3421 2115 3667 3780 3510 3235 3034 3239 3353 2152 2640 973 2027 1840 1064 **512** |
| **GN, patch + CLS** | 512 1319 2077 1088 1259 2188 2028 1956 2668 1546 2933 2980 2760 2487 2375 2770 2980 2841 **3243 3390 2280 3070 3789 3085** |

The patch-only GN currency reproduces the registered shape, and even sends block 24 to the floor. **The registered
global allocation is essentially the patch-only answer.** Counting the CLS reverses blocks 19-24. Their total keep
goes from 12,046 (registered) to 18,857, paid for mainly by blocks 4-15.

All four plans have the identical trunk of 221,015,320 parameters (§8).

---------------------------------------------------------------------------------------------------------------------

## 5. Entry into PS-tie

### 5.1 Scalar sensitivities: P -> P_w (closed form)

For pair (a, b) and one matrix type, the GN local objective is

    J^GN = Σ_{u∈{a,b}} μ_u tr(E_u C^ω_u E_u^T),   E_u = W_u − W_s − Δ_u

Set C̃_u = μ_u C^ω_u + ε tr(μ_u C^ω_u)/d_in I (same ridge rule as ps). Everything in tying.py's ps then holds with
C -> C̃:

    W_s = [(W_a − Δ_a) C̃_a + (W_b − Δ_b) C̃_b] (C̃_a + C̃_b)^{-1}
    P_w = C̃_a (C̃_a + C̃_b)^{-1} C̃_b = (C̃_a^{-1} + C̃_b^{-1})^{-1}
    G   = Δ_a − Δ_b = trunc_2r(D P_w^{1/2}) P_w^{-1/2},    J^GN_min(r) = Σ_{i>2r} σ_i²(D P_w^{1/2})

The 2r split of G into Δ_a and Δ_b is unchanged. Limits:
* μ_a = μ_b gives P_w = μP, which is ps exactly.
* μ_a ≫ μ_b gives W_s -> W_a − Δ_a and P_w -> C̃_b. The shared matrix follows the more sensitive block, and the
  residual is charged at the less sensitive block's metric.

### 5.2 Common non-scalar output metric (two-sided)

If M_a ∝ M_b = M̄, for example M̄ = (Γ_a/μ_a + Γ_b/μ_b)/2, then W_s is unchanged (M̄ cancels from the stationarity
condition), and

    G = M̄^{-1/2} trunc_2r(M̄^{1/2} D P_w^{1/2}) P_w^{-1/2}

The extra cost is one out × out eigendecomposition per item. If the M_u are diagonal and differ (per-row LayerScale),
the rows decouple: one P_w per row, then the scalar approximation for the truncation.

### 5.3 Water-filling

The knapsack minimizes Σ_i J^GN_i(r_i) subject to the bytes. The units are absolute, so there is no per-item
normalization. In the existing `alloc.py waterfill`, gain = w(ρ0 − ρ) with ρ = J/N, so pass w_i = μ_i N_i (or
recompute the spectra under P_w and use w = 1). This is the GT-free, closed-form replacement for the measured
"exchange rates" (`--rates`).

### 5.4 Worked examples

**(i) 2 × 2** (tying.py's example), C_a = diag(1, 0.01), C_b = diag(0.01, 1), D = I, r = 0:

| | W_s diag | P_w diag | weighted J |
|---|---|---|---|
| μ_a = μ_b = 1 | (0.9901, 0.0099) | (0.0099, 0.0099) | 0.0198 |
| μ_a = 4 | (0.9975, 0.0385) | (0.00998, 0.03846) | **0.04844** |
| unweighted-PS solution, scored at μ_a = 4 | | | 0.0495 (+2.2 %) |

**(ii) Real statistics** (DERIVED, `a4_psw.py`): DINOv2-L pair (17, 18) qkv, unaligned, r = 101. C from VOD-E020 in48
(fit) and ho48 (held-out) TRAIN frames. Result: held-out N-relative errors and the held-out weighted-objective gain of
P_w over P, both scored in the weighted objective.

| κ = μ_a/μ_b | rel_a (P_w) | rel_b (P_w) | gain (held-out) | gain (in-sample) |
|---|---|---|---|---|
| 1 | 0.0313 | 0.0346 | 0 | 0 |
| 0.5 | 0.0544 | 0.0177 | 10.6 % | 10.1 % |
| 2 | 0.0152 | 0.0566 | 10.4 % | 10.1 % |
| 4 | 0.0062 | 0.0797 | 34.5 % | 33.6 % |
| 16 | 0.0007 | 0.1138 | 76.7 % | 75.9 % |

The held-out gain equals the in-sample gain, so the reweighting transfers across frames.

### 5.5 Which κ to expect (DERIVED from the weights + MEASURED-pilot)

The LayerScale factor alone is MEASURED (MoGe-2 trunk; DINOv2-L agrees within 1-3 %, so the factor transfers from
the DINOv2 statistics to the MoGe trunk). Within-pair ratios ls_a²/ls_b² for pairs (1,2)…(17,18):

| | (1,2) | (3,4) | (5,6) | (7,8) | (9,10) | (11,12) | (13,14) | (15,16) | (17,18) |
|---|---|---|---|---|---|---|---|---|---|
| ls1 (qkv, proj) | 0.31 | 0.67 | 1.74 | 1.13 | 0.49 | 0.65 | 0.77 | 0.40 | 0.58 |
| ls2 (fc1, fc2) | 0.64 | 1.60 | 1.11 | 0.94 | 0.77 | 0.71 | 0.64 | 0.51 | 0.67 |

These combine with the residual GN ratio G_a/G_b. The pilot's combined κ (§3.5) is 0.44-10:
* ≥ 2 for pairs (1,2), (3,4), (7,8), (13,14), (17,18), where the §5.4(ii) worked example gives 10-35 % local gains.
* ≈ 0.7-1.7 elsewhere.

Across pairs, the ls² factor spans about 100× (blocks 1-2 ≈ 0.01-0.03, blocks 17-18 ≈ 0.5-1.7). μ_fc2(patch) is
roughly flat (§3.5 reading 2), so most of the water-filling change comes from dropping the 1/N_i normalization and
from the ω-weighted CLS rows in late pairs.

---------------------------------------------------------------------------------------------------------------------

## 6. Scale-path repair, closed form, zero parameters (and why to be careful)

### 6.1 Construction

**Scale-head sensitivity.** g(c) = ∂log s/∂c at the post-norm CLS. M_cls = E_x[g g^T] (TRAIN frames, teacher), with
eigenvectors V (descending).

**Two-sided GN fit.** Correct only V_k^T (what the head reads), from an m-dim projection z = U_m^T(s − μ_s) of the
student CLS. U_m is the top-m eigenvectors of the student CLS scatter.

    V_k^T t  ≈  V_k^T s + B z + c_r          (prior: no correction; ridge λ = ρ tr(C_zz)/m on B)
    B = (C_rz)(C_zz + λI)^{-1},  r = V_k^T (t − s)

**Fold** into scale_head[0]:

    A = I + V_k B U_m^T,  c = V_k (c_r − B U_m^T μ_s),  W1' = W1 A,  b1' = b1 + W1 c

There are 0 new parameters, and there are k·m fitted numbers.

**The teacher is a fixed point.** If s = t, then r ≡ 0, so B = 0 and c = 0: the null control is exact by construction.
(The registered TRA zero prior is not a fixed point: it caused 5.61 lp rms of damage.)

### 6.2 Worked example (DERIVED, `a3_cls_gn.py`)

Inputs:
* E016 CLS moments of W-bc and of the teacher on the same 48 fit + 48 selection TRAIN frames (t1 identical; tr(TT)
  equals the stored tt).
* The MoGe-2 ViT-L scale head.
* Exact quadratic forms from the moments, plus a Gaussian surrogate (4000 draws) for the nonlinear head.

Checks:
* My re-implementation of TRA reproduces E016's held-out CLS rel (0.199 zero prior, 0.181 identity prior).
* Teacher log s sd across train frames: 80 lp (surrogate) and 104 lp (linear), vs MEASURED 101 lp across dev frames.

M_cls: effective rank (tr²/||·||_F²) = **1.32**. The top-1, 4 and 16 eigenvectors hold 86.5 %, 97.4 % and 99.1 % of
the trace. ||g|| = 0.118 per unit at the mean CLS (||c̄|| = 20.9).

**The scale head reads about one direction of the CLS.** An isotropic CLS loss puts about 1/1024 of its weight
there. This applies to the E017 L_heal CLS term, 1 − cos. (A PREDICTION follows in §10.)

W-bc on the selection frames (scale-head error, lp; Gaussian surrogate):

| fix | fitted numbers | bias | rms |
|---|---|---|---|
| none | 0 | +10.7 | 17.6 |
| TRA zero, ρ 0.1 | 1024² | −0.2 | 10.1 |
| TRA identity, ρ 0.1 | 1024² | 0.0 | 9.56 |
| GN k = 16 (all inputs) | 16·1024 | +0.3 | 9.61 |
| **GN two-sided k = 16, m = 4** | **64** | +1.5 | **9.96** |
| GN two-sided k = 16, m = 16 | 256 | +0.6 | 9.22 |
| bias only along V_16 | 16 | −0.2 | 12.2 |
| output affine (a, b) | 2 | +1.3 | 13.5 |

For comparison, the dev-MEASURED values for W-bc are +4.62 / 12.48 with no fix, and for TRAi +1.70 / 12.86.

**Reading.** The predictable part of the per-frame scale error lives in about 4 input directions. A 64-number fit
matches the 1M-number TRA on train-held-out frames. TRAi's train-held-out gain did NOT reach dev (§2.4). The
low-variance two-sided fit is the only version with a credible chance of transferring the variance part, and only if
the fit uses many more, group-disjoint, samples.

**GT-free way to raise n.** CLS tokens of augmented TRAIN frames: flips, crops and scale jitter, with the teacher
target computed on each augmented input. 132 train frames × 8 augmentations ≈ 1056 samples ≫ 64 numbers. This needs
no label.

---------------------------------------------------------------------------------------------------------------------

## 7. The combined fix ("protect the scale path, keep ridge's shape")

* **SP-alloc (for W-ridge; SENS-A).** GN currency + C^ω + CLS-aware bias (§4). It moves pruning out of blocks 19-24
  and into the mid blocks, where ls² ≤ 0.12, the scale path is mostly patch-mediated, and taps 6/12 see the error
  through a large GN but ridge compensates it well (W-ridge's oracle is the best of all rows). PREDICTED to cut the
  scale-head error from rms 6.1 to ≈ 3-4.5 lp, about T-ps+wf's level, at a shape cost of +0 to +4 lp.
* **SP-tie (for T-ps+wf; SENS-B).** P_w with ω-weighted C plus GN water-filling. Its scale path is already protected,
  so the remaining gain is shape-side (taps 6/12/18).
* **SP-post (for any trunk; SENS-C).** Bias plus the two-sided low-rank CLS fix (§6), zero parameters, fitted with
  GT-free augmentation.
* **Hybrid.** The counterfactuals show "W-ridge shape + teacher scale" = +1.9 lp and "T-ps+wf shape + teacher scale"
  = +1.1 lp (U). A width trunk whose scale path is as intact as T-ps+wf's would land between those and T-ps+wf's
  +6.2. W-ridge-L6 is the blunt structural version.

---------------------------------------------------------------------------------------------------------------------

## 8. Parameter accounting (exact; DERIVED from the stated block arithmetic)

* Block = 12,598,272 (attention 4,198,400 = qkv 3,148,800 + proj 1,049,600; MLP 8,393,728 = fc1 4,198,400 + fc2
  4,195,328; norms 4,096; LayerScale 2,048).
* Embed = 2,008,064. Final norm = 2,048. MLP at width m: 2049m + 1024.
* **Every W allocation above** (Σ keep = 57,624 = 24 × 2401):

      trunk = 2,008,064 + 2,048 + Σ_b [12,598,272 − 8,393,728 + 2049 m_b + 1024] = 221,015,320

  That is −27.39 % vs 304,368,640. Total = 221,015,320 + 27,154,319 = **248,169,639**, which is ≤ the cap
  248,176,158 (margin 6,519) and −25.0 % vs MoGe-2 ViT-L (330,901,544).
* **T-ps+wf:**

      304,368,640 − 9 × 12,582,912 (shared qkv/proj/fc1/fc2 weights; biases, norms and LayerScale private) + 29,786,112 (LoRA + untie bytes) = 220,908,544

  Total = 248,062,863 (margin 113,295). This is DERIVED. Confirm with tying.spec_trunk_params, which counts the
  untied proj copies inside the 29,786,112.
* **SENS changes:**
  * ω/μ weighting, P_w, GN water-filling at the same bytes and the GN allocation at the same Σ keep: 0 parameters.
  * SP-post folds into the existing scale_head[0] (1024 × 1024 + 1024): 0 parameters; the non-trunk stays 27,154,319.

---------------------------------------------------------------------------------------------------------------------

## 9. Cost on the Mac (M5 10-core, 34 GB unified; one MPS job alongside E017)

* **Statistics:** μ_b, ω_b and the scale VJP on 48 train frames at 1200 tokens; Hutchinson 4 probes plus 1 exact scale
  VJP per frame. MPS ≈ 6-10 s/frame ≈ 5-8 min. Peak memory ≈ 4-6 GB (one block's graph + the neck/head backward at
  16× resolution; the head backward is the largest term). CPU fallback: the pilot measured about 3 min/frame for the
  scale VJP + 54 finite-difference probes at ≤ 2.95 GB RSS.
* **SENS-A:** C^ω moments (MPS ≈ 1 min, as E018's 40 s) + OBS paths with C^ω (CPU ≈ 6 min; docstring: 12 s/block +
  25 %) + ridge (≈ 1 min) + 3 harness rows (≈ 1.5 min each, MEASURED E018 eval) ≈ **20 min** in total.
* **SENS-B:** μ per (pair, matrix) from the statistics run + PS_w spectra (CPU ≈ 11 min, like E020 psgate) +
  water-filling (ms) + 2-3 tied builds and rows (≈ 1.5 + 1.5 min each) ≈ **25 min**.
* **SENS-C:** augmented CLS moments for 3 models (≈ 1056 forwards each, about 0.4 s on MPS ≈ 7 min per model ≈ 21
  min) + CPU fits (seconds) + 4 rows ≈ **30 min**.
* **Disk:** < 50 MB (scalars, M_cls 8 MB, CLS moments 3 × 2 × 8 MB). Optional full Γ: 2.7 GB in campaign scratch
  (ledger). **No downloads.**

---------------------------------------------------------------------------------------------------------------------

## 10. Predictions (PREDICTED; U raw AbsRel log-ratio vs L unless stated)

**P-A (SENS-A, W-ridge-GN vs W-ridge): −3 to −9 lp, point −6.** Reasoning:
1. W-ridge's scale channel carries about 12 of its 13.8 lp (swap). The pilot GN re-merge with the CLS raises
   blocks 19-24 from 12,046 to about 18,900 kept units (§4.3). The patch-only GN currency reproduces the registered
   plan, which identifies the missing CLS term as the cause.
2. T-ps+wf, whose blocks 19-24 are exact, has a scale-head error of rms 3.4 lp. The GN allocation protects 19-24
   similarly, so expect rms ≈ 3-4.5 (from 6.1) and bias ≤ 1.5 (from 3.5).
3. Partial-repair table: α ≈ 0.3-0.5 corresponds to −6 to −10 lp.
4. The shape cost of moving ≈ 10-12k pruned units into blocks 7-18 is +0 to +4 lp. W-ridge's ridge compensation and
   its oracle (+9.2) are the best of the ladder, and L6's per-block keep stays ≥ 512.

Secondary predictions: the GT-free Δlog s rms on dev falls ≥ 30 %; oracle AbsRel changes −2 to +5 lp; K improves more
than U (K raw is more scale-dominated: 20.8 vs swap 5.3). **W-ridge-L6 (structural control):** −2 to −8 lp, with more
shape loss than W-ridge-GN.

**P-B (SENS-B, T-psw+wfGN vs T-ps+wf): −1 to −5 lp, point −2.5; 20 % probability of ≥ 0.** Reasoning:
1. In the worked example, κ = 2 gives a 10 % objective gain. Within-pair ls ratios are 0.3-1.7, so the in-pair κ is
   probably ≤ 2-3, a 5-20 % local gain.
2. Across pairs, GN weights span ~100× versus the current N-normalization. The PS -> PS+wf reallocation (−28 % local)
   was worth −11.8 lp, so a further 5-15 % lowering of a better-aligned objective is worth −1 to −5 lp.
3. Risk: μ is measured on the MoGe trunk but C and the plan are fitted on DINOv2-L statistics; that mismatch caps the
   gain.

**P-C (SENS-C, scale-path fix):**
* W-ridge: −3 to −7 lp (point −5). The bias transfers (MEASURED for W-bc: 4.6 -> 1.7 under TRAi); the constant-LOGO
  diagnostic gives −5.2. The variance part is uncertain, at 0 to −3 extra.
* T-ps+wf: 0 to −2 lp (bias is only 0.56; the variance part is uncertain).
* teacher+SP: exactly 0 by construction.
* With the TRAIN group-disjoint selection frames, the two-sided fit lowers the held-out scale-head error by 20-45 %.
  The dev Δlog s sd changes by 0 to −30 % (wide, because TRAi's variance gain did not transfer).

**P-D (free read once E017 finishes; no new compute).** At u250, the swap counterfactual still removes ≥ 50 % of each
arm's U raw lp. Reason: L_heal's CLS term is an isotropic 1 − cos, and M_cls has effective rank 1.3. If this holds,
the next heal should add the exact scale term (log s_student − log s_teacher)², which is GT-free, or the full L of §1
through the frozen heads.

---------------------------------------------------------------------------------------------------------------------

## 11. Registrable experiments

All are zero-shot, use the harness on dev_select (registered reads only), and draw statistics from TRAIN frames only
with no label read. Pooled paired U raw AbsRel log-ratio, group bootstrap 10k; LB/UB = 5th/95th percentiles.

### SENS-A: sensitivity-weighted width allocation (W-ridge-GN)

* **Hypothesis H-A:** using the GN currency with CLS-weighted statistics in the W-ridge global OBS allocation lowers
  U raw AbsRel at the same trunk (221,015,320).
* **Construction (closed form, train only):**
  * μ_{b,p} and ω_b from the GN statistics of §3, on 48 train frames, group-disjoint from the E018 plan's fidelity
    frames.
  * C^ω_b for the fc2 inputs.
  * OBS paths with H = C^ω, V = diag(ls2)W.
  * Merge with norm[b] = 1/μ_{b,p}; min_keep 512.
  * Ridge B_ω with λ selected as in E018 on the held-out train split; ω-weighted bias.
* **Rows:**
  1. W-ridge-GN (new)
  2. W-ridge-L6 (structural control: blocks 19-24 at 4096, relative currency over blocks 1-18; keep vector in §4.3)
  3. W-ridge (E018, re-run for code identity)
  4. L and B (reference)
* **Criterion:** supported if the paired UB of log(W-ridge-GN / W-ridge) < 0 in U. Refuted if the paired LB > 0.
  Otherwise inconclusive.
* **Secondary (descriptive):** K and Kc; oracle; Δlog s rms (GT-free); CLS cosine at tap 24 on train fidelity frames.
* **Controls:** L6 separates "where" from "how much". The GN allocation without ω (ω = 1) isolates the CLS term, if
  budget allows a fourth row.
* **Use:** if supported, W-ridge-GN replaces W-ridge as the width arm for heal and E021. If L6 ≤ W-ridge-GN by point
  estimate, adopt the simpler structural rule and record GN as unhelpful.

### SENS-B: sensitivity-weighted tying (T-psw+wfGN)

* **Hypothesis H-B:** P_w (scalar μ per block and matrix, ω-weighted C) plus GN water-filling at T2's exact bytes
  (29,786,112) lowers U raw AbsRel vs T-ps+wf.
* **Rows:**
  1. T-psw+wfGN (new)
  2. T-ps+wfGN (control: P unchanged, only the knapsack weights w_i = μ_i N_i; separates allocation from metric)
  3. T-ps+wf (E018 rank map, re-run)
* **Criterion:** supported if the paired UB of log(T-psw+wfGN / T-ps+wf) < 0. Refuted if LB > 0.
* **Pre-check (CPU, free):** on ho48, the GN-weighted local objective of T-psw+wfGN ≤ 0.9 × that of T-ps+wf. If it
  fails, do not spend the rows.
* **Use:** if supported, it becomes the tied arm's initialization for the next heal. If not, keep T-ps+wf and record
  that LayerScale/GN weighting does not transfer across the trunk.

### SENS-C: scale-path protection after compression (SP-post)

* **Hypothesis H-C:** a zero-parameter two-sided GN fix (k = 16, m = 4, ρ = 0.1, all fixed in advance) lowers U raw
  AbsRel for W-ridge.
  * Fit: on CLS tokens of ≥ 1000 GT-free augmented TRAIN inputs (132 train frames × 8 fixed augmentations). Choose
    nothing on dev.
  * Fold: into scale_head[0].
* **Rows:**
  1. W-ridge+SP
  2. T-ps+wf+SP
  3. teacher+SP (null: must be bit-identical to L by construction)
  4. W-ridge+SPbias (bias along V_16 only; separates bias from variance)
* **Criterion:** supported if the paired UB of log(W-ridge+SP / W-ridge) < 0 in U. Also report T-ps+wf+SP vs T-ps+wf
  (descriptive) and the teacher null (|Δ| must be 0).
* **Use:** if supported, SP is applied to every later candidate as a final zero-parameter step, including the E017
  u250 checkpoints and the E021 output. If only SPbias helps, use the 16-number bias fix and drop the low-rank part.

---------------------------------------------------------------------------------------------------------------------

## 12. Caveats and unknowns

* The 2.1-2.4 decompositions use GT-based ratios on already-read dev rows (diagnostic). No proposed statistic,
  selection or initialization uses GT or dev.
* Families are exposed (ARKitScenes, Argoverse2, Taskonomy).
* The pilot is 3 frames: an order-of-magnitude profile, not a calibrated G. The scalar-μ / K-FAC / class-block
  approximations ignore cross-token error correlation, which is real for coherent errors such as the bias.
* The Gaussian surrogate for the CLS distribution in §6 is an approximation. The dev transfer of the variance part is
  doubtful (§2.4).
* GN is a second-order local model around the teacher. Large errors (W-bc) leave its range.
* Unknown / not measured: G for qkv/fc1 internal outputs (K-FAC Γ); the GN ratio between the DINOv2-L statistics
  trunk and the MoGe trunk beyond LayerScale; the per-unit CLS saliency of W-ridge's pruned units.

## Appendix: files (all under `/private/tmp/claude-502/s/825626827942/scratchpad/alg2/`)

* `a1_scale_shape.py/.json`: swap, scale-only and Δlog s decomposition
* `a2_scale_cost.py/.json`: teacher cost curves, LOGO repairs
* `a7_partial.py/.json`: partial repair
* `a3_cls_gn.py/.json`: CLS GN worked example
* `scale_head.pt`: extracted head weights
* `a4_psw.py/.json`: PS_w on real statistics
* `a6_realloc.py/.json`: allocation reconstruction and re-merge
* `ls_rows.json`: LayerScale gains
* `pilot_common.py`, `a5_gn_pilot.py/.jsonl/.log`, `a5b_gn_fd.py/.jsonl/.log`, `a8_pilot_analysis.py`: pilot
