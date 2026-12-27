# HYB — unified hybrid allocation: one byte budget over tie ranks, MLP widths, heads, untie and drop

Line HYB, 2026-12-25. Status: derivation + CPU-only diagnostic numerics. Nothing here is registered; no dev_select
frame, no GT and no MPS were used. Every number is tagged **[M]** MEASURED (source given), **[D]** DERIVED here
(computed from measured inputs by the scripts listed in §10), or **[P]** PREDICTED.

---------------------------------------------------------------------------------------------------------------------

## 0. Results in brief

1. **The two operations compose exactly on the output side.** For a tied pair whose MLP is width-pruned to a common
   keep set K, the fc2 objective splits into two parts that add (a Pythagoras identity): the ridge/Schur
   residual of pruning each application, plus the PS-tie error of the two ridge-compensated targets in the metric
   Σ_KK. So the jointly optimal closed-form start is ridge first, then PS (Theorem 1). A real pair (B17–B18) checks
   it to 4 digits [D]. On the input side (fc1, qkv), removing rows can only shrink the PS-tie error, by singular-value
   interlacing (Theorem 2). The fc1 r101 tail falls 160.4 → 111.2 → 68.2 at κ = 4096 → 3072 → 2048 [D].
2. **Within a pair, width is a much cheaper byte source than tie rank is a byte sink.** At the T-ps+wf operating point,
   errors are in MLP-output units on held-out train statistics. One parameter of fc2 rank buys 1.1–1.5e-6
   of error, while one parameter freed by pruning costs 1.2–2.3e-7 [D]. That is a 5–9× gap.
3. **At equal or lower pair-MLP bytes, the best composed option cuts the pair's MLP error by 56–66% in all three
   measured pairs** [D]. That option keeps fc1 shared (PS), makes fc2 private (ridge) and prunes the width to
   κ = 2560–3072. Re-splitting rank between fc1 and fc2 at full width gains only 5–10%.
   - B5–B6: 1.943 → 0.654.
   - B11–B12: 3.153 → 1.391.
   - B17–B18: 3.809 → 1.507.

   This is a *dominance* result: both options act on the same block and the same output, so it holds for any
   downstream sensitivity.
4. **Common currency (§4).** For a small perturbation δ of log depth, a second-order expansion of AbsRel splits the
   effect into two terms:
   - a first-order term in the per-image scale shift, whose sign is set by the teacher's own error and so cannot be
     known without GT;
   - a second-order energy term f_e(0)·E[δ²].

   So the currency is Φ = Σ_i s_i·J̃_i. Here J̃_i is the item's local output error and s_i is a GT-free,
   teacher-referenced sensitivity, measured once per item by knock-in. Within an item, s_i cancels. LayerScale γ2²
   grows from 0.012 (B0) to 100 (B23) [D], so absolute local errors cannot be compared across depth. The existing
   relative-to-module-energy currencies (waterfill ρ, obs-global) are a proxy, not a measurement.
5. **Solver.** The move set is a multiple-choice knapsack. Groups are: per pair, an attention group and a composed
   MLP group (κ, r1, r2, untie flags); per untied block, a width group and a heads group; drop options. The problem
   is solved by Lagrangian bisection with a dual bound, then the existing exact DP `alloc.solve_mckp` on 1024-param
   units. On the three measured pair-MLP groups at their combined T-ps+wf bytes (32,210,944), the DP reduces the
   summed error 8.905 → 3.234 [D]; the Lagrangian dual bound is 3.167.
6. **Predictions (zero-shot, U raw, log-points vs L).**

   | Plan | Trunk | U raw | Oracle |
   |---|---|---|---|
   | HYB-dom (T-ps+wf attention + composed MLP per pair) | ≤ 220.9M | +3.5, 80% [−3, +10] | +8 [4, 13] |
   | HYB-194 (every pair MLP at κ 2048) | 194.8M (−36%) | +5 [−2, +14] | +12 [7, 19] |

   HYB-194 is predicted at roughly the T-ps+wf zero-shot quality, at 26M fewer parameters (§7).

---------------------------------------------------------------------------------------------------------------------

## 1. Setting, variables, units

- **Trunk.** The trunk is the MoGe-2 ViT-L backbone (DINOv2-L shape): blocks B0..B23 (0-based), width d = 1024, MLP
  hidden m = 4096, H = 16 heads of size h = 64. F9 pair labels in the tooling ("1-2" … "17-18") are 0-based block
  indices: B1–B2 … B17–B18 are tied, and B0 and B19–B23 are untied (`tying.py` docstring). Pair a–b, with b I3-aligned
  to a: hidden unit j of b corresponds to unit j of a after the exact permutation.
- **Block computation.**
  - u = h + γ1 ⊙ proj(Attn(qkv(LN1 h))).
  - h' = u + γ2 ⊙ fc2(GELU(fc1(LN2 u))).
  - Units: h is in residual (activation) units. γ1 and γ2 are the LayerScale vectors (dimensionless).
- **Matrix inputs x** of qkv / proj / fc1 / fc2, over all tokens (CLS included) of the stats frames:
  - C = E_t[x xᵀ], μ = E_t[x], Σ = C − μμᵀ. Units: activation².
  - Stats frames: in48 (fit) and ho48 (held-out); both are 48 *train* frames, ARKitScenes / Argoverse2 / Taskonomy
    ([M] `VOD-E020_alloc_stats_{in48,ho48}/input_stats.pt`, DINOv2-L, 1200 tokens).
- **Local error of an item** (a matrix or a composed group): J̃ = Σ_u E_t‖y_u − ŷ_u‖² in that output's units², summed
  over the applications u ∈ {a, b}. "Output units" for MLP groups means fc2-output units², before γ2.
- **Outcome.** lp = 100·ln(AbsRel_variant / AbsRel_L), the pooled paired log ratio over dev_select (104 frames, 26
  groups). Readouts are U, K and Kc. "Oracle" means per-image scale-aligned AbsRel ([M] E018 report).
- **Budget.** The trunk must be ≤ 221,021,839 = 248,176,158 cap − 27,154,319 non-trunk. The teacher trunk is
  304,368,640, so 83,346,801 parameters must be removed.

## 2. Move menu and exact parameter accounting [D]

**Untied block** with MLP width κ and H' heads:

  N_blk(κ, H') = 8d + H'h(4d + 3) + κ(2d + 1)

The 8d term is norm1 and norm2 (4d), ls1 and ls2 (2d), the proj bias (d) and the fc2 bias (d). Full block:
8,192 + 4,197,376 + 8,392,704 = 12,598,272 ✓.

**Tied pair** with common κ and H', each matrix x ∈ {qkv, proj, fc1, fc2} either shared at rank r_x (2r split) or
untied:

  N_pair = 2(8d + 3H'h + κ) + Σ_x [ untie_x ? 2·o_x·i_x : o_x·i_x + (r_a + r_b)(o_x + i_x) ]

- Shapes (o, i): qkv (3H'h, d), proj (d, H'h), fc1 (κ, d), fc2 (d, κ).
- Ranks: r_a = min(r, min(o, i)) and r_b = min(2r, min(o, i)) − r_a, as in `tying.application_ranks`.
- Break-even rank r* = ⌊o·i / (2(o + i))⌋. For fc1/fc2 it is 409 at κ = 4096, 384 at 3072, 341 at 2048.

**Trunk** = 2,010,112 (patch embed, CLS, position, mask token, final norm) + Σ untied blocks + Σ pairs.
Checks run by `hyb_account.py`, asserting equality with the repository's own counters:

| Plan | Trunk |
|---|---|
| L | 304,368,640 ✓ |
| F9 at rank 0 | 191,122,432 |
| T-ps+wf (my formula = `tying.spec_trunk_params`) | 220,908,544 ✓ |
| W-ridge (keeps from `VOD-E018_wridge_plan/block_keep.csv`) | 221,015,320 ✓ |

**Byte value of single moves:**
- **Prune one neuron of an untied block:** −(2d + 1) = −2,049.
- **Prune one shared neuron of a tied pair:** −(2d + 2 + (r1a + r1b) + (r2a + r2b)).
  - At the B17–B18 wf ranks (r1 = 206, r2 = 101) this is −2,664.
  - With fc2 untied it is −(3d + 2 + 2r1): the shared fc1 row, two fc1 biases, the fc1 LoRA rows, and the private fc2
    column of each application.
- **One rank unit (2r split, both applications):** 2(o + i). For fc2 at κ = 4096 this is 10,240.
- **Untie matrix x:** + o·i minus its LoRA.
- **One head of an untied block:** −262,336.
- **Drop a block:** −12,598,272.

**Example plans** (attention ranks exactly as in T-ps+wf; every pair MLP = (κ, fc1 shared at r1, fc2 untied); B0 and
B19–B23 untied at full width):

| Plan | Trunk | Total | Vs cap | Trunk vs L | Total vs MoGe-2 L |
|---|---|---|---|---|---|
| HYB-dom (3 measured pairs swapped, rest = wf) | 220,672,000 | 247,826,319 | +349,839 | | |
| (3072, 206, untie) on every pair | 226,960,384 | | *over* by 5,938,545 | | |
| HYB-203 (2560, 206, untie) | 210,896,896 | 238,051,215 | | −30.7% | −28.1% |
| HYB-194 (2048, 206, untie) | 194,833,408 | 221,987,727 | | −36.0% | −32.9% |
| HYB-184 (1536, 206, untie) | 178,769,920 | 205,924,239 | | −41.3% | −37.8% |
| (2048, 150, untie) + B0 kept at 512 | 184,393,216 | | | −39.4% | |

The uniform (3072, 206, untie) plan runs over the cap because the early pairs carry little MLP LoRA in wf. This is why
HYB-dom is defined per pair at ≤ that pair's wf bytes.

## 3. The composed operator and its closed-form initialisation

**Composed MLP of a tied pair** (keep set K, |K| = κ, pruned set P; application u ∈ {a, b}):

  ẑ_u = (W1_s + Δ1_u) x_u + b1_u[K]                  (κ; shared rows K, private bias)
  ŷ_u = (W2_s + Δ2_u) GELU(ẑ_u) + b̂2_u               (shared fc2)   or   ŷ_u = Ŵ2_u GELU(ẑ_u) + b̂2_u (private fc2)

To first order the error splits as y_u − ŷ_u = e2_u + e1_u:
- e2_u is the fc2 error at the exact hidden activations h_u = GELU(z_u).
- e1_u = W2eff_u(g′(z_u) ⊙ E1_u x_u) is the fc1 error propagated through GELU and fc2, with E1_u = W1_u[K] − W1_s − Δ1_u.

**Theorem 1 (output side: ridge then PS is jointly optimal).** Fix K and the rank budget. Use centred statistics Σ^u
of the fc2 input and private biases.

1. Let Ŵ_u = W2_u[:,K] + W2_u[:,P] Σ^u_PK (Σ^u_KK)⁻¹. These are the ridge (Schur) targets at λ → 0.
2. The normal equations give E[(W2_u(h−μ) − Ŵ_u(h_K − μ_K))(h_K − μ_K)ᵀ] = 0. So for any W_eff (d × κ):

     E‖W2_u(h − μ) − W_eff(h_K − μ_K)‖² = S_u(K) + tr((Ŵ_u − W_eff) Σ^u_KK (Ŵ_u − W_eff)ᵀ),
     S_u(K) = tr(W2_u[:,P] (Σ^u_PP − Σ^u_PK Σ^u_KK⁻¹ Σ^u_KP) W2_u[:,P]ᵀ).

3. Summed over u, the second term is exactly the centred PS-tie problem for the targets (Ŵ_a, Ŵ_b) in the metrics
   Σ^a_KK, Σ^b_KK. Its closed form:
   - P = Σ^a_KK (Σ^a_KK + Σ^b_KK)⁻¹ Σ^b_KK and D̂ = Ŵ_a − Ŵ_b.
   - G = Π_2r D̂, where Π_n projects onto the top-n eigenvectors of D̂ P D̂ᵀ (d × d). This equals
     trunc_2r(D̂ P^½) P^−½, without forming P^½.
   - Split as Δ2_a = Π_{1..r} D̂ and Δ2_b = −Π_{r+1..2r} D̂.
   - W2_s = (Ŵ_a − Δ2_a + Ŵ_b − Δ2_b)/2 + F (Σ^a_KK − Σ^b_KK)(Σ^a_KK + Σ^b_KK)⁻¹/2, with F = D̂ − G.
   - Bias b̂2_u = b2_u + W2_u μ_u − (W2_s + Δ2_u) μ_{u,K}.
4. The minimum is Σ_u S_u(K) + Σ_{i>2r} λ_i(D̂ P D̂ᵀ). Untying fc2 removes the second term at a cost of +dκ.
5. With ridge λ > 0 in the targets, a cross term 2λ·tr((Ŵ^λ − W_eff) Aᵀ) appears.
6. The same theorem holds for proj (its input is the attention output) with head-grouped columns. ∎

- **Check 1 [D] (B17–B18, κ = 3584, r = 101, in48).** S_a + S_b = 0.1696 and the tie part is 1.9873. Their sum,
  2.1569, equals the directly computed total 2.1569. With ridge ε = 0.1 the cross term is 0.018 of 2.17 (0.8%).
- **Check 2 [D] (hand example; d_out = 1, m = 2, keep unit 1).**
  - Inputs: Σ^a = [[1, .8], [.8, 1]], Σ^b = [[1, .5], [.5, 1]], W2_a = [1, 2], W2_b = [1.5, 1].
  - Ridge targets and Schur residuals: Ŵ_a = 1 + 2·0.8 = 2.6 with S_a = 4(1 − 0.64) = 1.44; Ŵ_b = 1.5 + 0.5 = 2.0
    with S_b = 0.75.
  - PS at r = 0: P = 0.5, D̂ = 0.6, tie part 0.18, W2_s = 2.3. Total 2.37.
  - Direct check: application a is 1.69 + 4 − 4.16 = 1.53 and b is 0.64 + 1 − 0.8 = 0.84, sum 2.37 ✓.
  - For comparison, the full-width PS tie (2 shared parameters) has error 0.263. In this toy the pruned unit is
    informative; the decomposition is exact either way.

**Theorem 2 (input side: pruning shrinks the tie).**
1. For the PS tie of the kept rows of fc1 (or of a head-pruned qkv), J1(K, n) = Σ_{i>n} σ_i²(D1[K,:] P1^½).
2. σ_i of a row submatrix is ≤ σ_i of the full matrix (interlacing), so J1(K, n) ≤ J1(all, n) for every n.
3. Pruned rows need no fc1 compensation: their effect is absorbed into fc2's S_u. ∎

Data [D] (B17–B18, in48): fc1 tail at r101 is 160.4 / 134.7 / 111.2 / 89.3 / 68.2 / 47.7 for κ = 4096 / 3584 /
3072 / 2560 / 2048 / 1536.

**fc1 in output units (DERIVED approximation).** With K-FAC independence of g′(z) from x and from the error direction:

  E‖e1_u‖² ≈ tr(Q_u E1_u C1_u E1_uᵀ),   Q_u = (W2_{u,K}ᵀ W2_{u,K}) ∘ (g1 g1ᵀ + diag(g2 − g1²)),

where g1 = E[g′(z_j)] and g2 = E[g′(z_j)²] for a per-unit Gaussian z_j. Its mean m_j = W1_j μ_x + b1_j and variance
s_j² = W1_j Σ_x W1_jᵀ are exact.

Check [D]: the predicted E[GELU(z_j)] and the measured fc2-input mean correlate at 0.981–0.995 across the 6 blocks.
The mean-square correlation is 0.91–0.98, except for B17 at 0.37 and B18 at 0.67, so the transfer is least reliable
in the late pair. E[g′] averages 0.02–0.08, so most hidden units are rarely active and fc1 errors are strongly
attenuated. If Q_a = Q_b = Q, the output-weighted fc1 optimum is two-sided:
G1 = Q^−½ trunc_n(Q^½ D1 P1^½) P1^−½, with W1_s unchanged because Q cancels in its normal equation ("PS-Q").
It is not implemented.

**Closed-form initialisation recipe (ordered):**
1. I3-align b to a (exact).
2. Choose K by joint OBS on the fc2 input. Each step removes argmin_j Σ_u ‖V_u[:, j]‖² / Hinv_u[j, j], using the
   per-application states of `widthprune.obs_path` updated in lockstep.
3. Ridge targets Ŵ_u, with ε picked on a fit/val split of the stats frames as in E018.
4. fc2: PSc tie of (Ŵ_a, Ŵ_b) with bias refit, or untie (the private Ŵ_u themselves).
5. fc1: PS of rows K (uncentred, ridge 1e-4), with private b1_u[K].
6. Optional: re-collect the fc2-input statistics with the tied fc1 in place (one forward pass) and redo steps 3–4.
   This removes the first-order fc1 → fc2 interaction, sequentially as in GPTQ.

## 4. A common error currency

### 4.1 What the outcome measures [D]

Let q = ẑ_L / z be the teacher's ratio, e = q − 1, and let the variant predict ẑ_L e^δ.

1. For small δ, |e + qδ| − |e| = sgn(e)·qδ + (a kink term near e = 0). For a smooth density f_e of e,
   E[|e + a| − |e| − sgn(e)a] ≈ f_e(0)·a². So

     ΔAbsRel ≈ E[sgn(e)·q·δ] + f_e(0)·E[q²δ²].

2. Write δ_ip = b_i + η_ip (per-image mean plus shape residual). A GT-blind compression error has E[sgn(e)·η] ≈ 0,
   so

     lp ≈ (100 / AbsRel_L)·{ E_i[b_i κ_i] + f_e(0)·(E[η²] + E[b_i²]) },   κ_i = E_p[sgn(e_ip)·q_ip].

3. The first term is first order and its sign is set by the teacher's own over- or under-estimation on each image,
   which cannot be known without GT. The second term is second order and always ≥ 0.

Consequences:
- An energy currency can only predict the second-order part.
- The pattern in E018 fits this: raw lp is below oracle lp for the tie variants and above it for width.
  - T-ps: raw +17.96 vs oracle +24.52; T-ps+wf: raw +6.18 vs oracle +14.08.
  - W-ridge: raw +13.79 vs oracle +9.21 [M].
  - Hypothesis: on these exposed families the tie variants' scale shift happens to offset the teacher's bias
    (κ·b < 0). The raw-U advantage of T-ps+wf over W-ridge (−7.62) may therefore be partly scale and not structure.
- The design target is GT-free: Φ = E_i E_p η_ip² + w_s·E_i b_i², measured against the teacher's own outputs on
  train frames.
- The mean shift b̄ can be removed by a teacher-referenced constant. That is distillation, not GT.
- Prediction [P]: after the E021 head re-fit, which distils to teacher outputs, rankings will move towards the oracle
  ordering, so W-ridge will close on T-ps+wf.

### 4.2 From local errors to Φ

To first order, δ ≈ Σ_i J_{k(i)} ε_i. Here ε_i = Γ_i T_i e_i is the residual-stream error injected by item i, and
T_i is its local transfer:
- the identity for proj and fc2;
- g′ ⊙ then W2 for fc1;
- attention then proj for qkv.

If the errors of different items are uncorrelated, Φ ≈ Σ_i E[ε_iᵀ G_k ε_i], with G_k = E[J_kᵀ J_k] the Gauss–Newton
pull-back. Define the item sensitivity as a Rayleigh quotient, s_i = E[ε_iᵀ G ε_i] / J̃_i. It depends only on the
error *direction*, which is stable across the options of one item, so

  **Φ_i(o) = s_i · J̃_i(o)**   (local error × downstream sensitivity; s_i in Φ-units per local-unit²).

- **Dominance:** within one group (same block, same output), options compare by J̃ alone, because s_i cancels. The
  pair-MLP frontiers in §6 are therefore valid for any s ≥ 0.
- **Across depth, s matters.** The mean of γ2² is 0.012 at B0, 0.019 at B1 … 0.065 at B11, 1.70 at B17, 3.25 at B18,
  7.0 at B19 and 100.2 at B23. γ1² runs 0.0085 → 60.4 [D, DINOv2-L weights]. Absolute local errors are not
  comparable across depth.
- **Current proxies** take s_i ∝ 1/N_i: waterfill ρ = J/N, and obs-global, which normalises increments by the
  block's output fluctuation energy. A residual-relative proxy, s_k ∝ γ_k² / E‖h_{k+1} − h̄‖², needs residual
  energies, which are not on disk. One forward pass collects them.
- **Measurement (knock-in, GT-free).** For each item i at a reference option o_ref:
  1. Build the variant with only item i compressed.
  2. Measure Φ_i on 24 train frames against the teacher's log-depth: the shape and scale parts separately.
  3. Set s_i = Φ_i / J̃_i(o_ref).
  4. Run a second option on a subset of items to test linearity.
  5. Closure: Φ(full plan) vs Σ_i Φ_i.

## 5. Solver: MCKP with Lagrangian bisection and exact DP

**Groups (F9 base; extensible to more pairs):**
- G_att(p), 9 groups: (r_qkv, r_proj, H'), each rank in 0..r* or untie. Error: the qkv/proj spectra
  (`alloc.item_spectrum`) scaled by s.
- G_mlp(p), 9 groups: (κ, r1, r2) with untie flags, from the §3 constructions. Untying both fc1 and fc2 is the
  "pair MLP untied" option. Error: s_p (e2 + e1), held-out.
- G_w(k), for the untied blocks (B0, B19–B23): κ by OBS plus ridge. G_h(k): H'.
- Drop: κ = 0, H' = 0, with the norms removed. The layout emerges: a pair with every group untied is an untied pair.

**Problem:** min Σ_g Φ_g(o_g) subject to Σ_g c_g(o_g) ≤ B.

- **Lagrangian:** o_g(λ) = argmin_o Φ_go + λ c_go, with bisection on λ. The dual bound is
  L(λ) = Σ_g min_o(Φ + λc) − λB ≤ OPT.
- **Exact:** `alloc.solve_mckp` on costs rounded up to 1024-parameter units, which keeps every solution feasible
  and loses ≤ #groups × 1024 params. Certificates come from `alloc.greedy_and_bound`.
- **Practice:** only per-group Pareto points are needed. With about 40 groups × ≤ 200 points × about 81k units, the
  DP takes seconds.

**Worked solver example [D]** (`hyb_account.py`). The groups are the three measured pair MLPs at their summed wf bytes,
B = 32,210,944.

| Currency | wf | Lagrangian (λ = 3.23e-7) | Dual bound | Exact DP | DP picks |
|---|---|---|---|---|---|
| s = 1 | 8.905 | primal 3.461 | 3.167 | **3.234** (cost 32,208,896) | 17-18 (3072, untie, untie); 11-12 (3072, 250, untie); 5-6 (2560, 101, 300) |
| s = 1/E_mlp (relative) | 0.264 | — | 0.0989 | 0.102 | similar options |

## 6. Worked numerical example: three real pairs [D]

Setup: DINOv2-L weights and statistics; fit on in48, errors on held-out ho48 (fit means in the bias); centred fc2;
ridge ε = 0.1; PS ε = 1e-4; units are fc2-output² summed over both applications. MLP output energy E_mlp (ho, a+b)
is 44.76 (B17–18), 32.90 (B11–12) and 23.42 (B5–6). Source: `hyb_pair.py`, `hyb_pair_q.py`, `hyb_frontier.py`.

| Pair | wf option (κ, r1, r2) | wf bytes | wf error e2 + e1 | Best ≤ bytes | Error | Δ | Best, both tied | Best, full width |
|---|---|---|---|---|---|---|---|---|
| B17–18 | (4096, 206, 101) | 11,542,528 | 2.950 + 0.858 = **3.809** | (3072, 250, untie) | **1.507** | **−60.4%** | (3072, 300, 300) 2.036, −46.5% | (4096, 101, 200) 3.434, −9.8% |
| B11–12 | (4096, 189, 86) | 11,214,848 | 2.528 + 0.626 = **3.153** | (3072, 206, untie) | **1.391** | **−55.9%** | (3072, 300, 300) 1.623, −48.5% | (4096, 75, 200) 2.997, −4.9% |
| B5–6 | (4096, 88, 15) | 9,453,568 | 1.550 + 0.393 = **1.943** | (2560, 206, untie) | **0.654** | **−66.3%** | (2560, 250, 300) 0.775, −60.1% | (4096, 50, 50) 1.796, −7.6% |

**Exchange rates at the wf point** (error per parameter, held-out):

| Pair | fc2 rank | fc1 rank | Pruning (4096 → 3584 at wf ranks), cost per param saved |
|---|---|---|---|
| B17–18 | 1.49e-6 | 5.2e-7 | 1.68e-7 |
| B11–12 | 1.41e-6 | 4.6e-7 | 2.26e-7 |
| B5–6 | 1.07e-6 | 3.7e-7 | 1.24e-7 |

**Other measured quantities:**
- **Untie-fc2 Schur S_a + S_b (ho)** at κ = 3584 / 3072 / 2560 / 2048 / 1536:
  - B17–18: 0.319 / 0.993 / 1.921 / 3.170 / 4.836.
  - B11–12: 0.316 / 0.943 / 1.800 / 2.932 / 4.477.
  - B5–6: 0.045 / 0.242 / 0.586 / 1.112 / 1.922.
- **Overfit of 48-frame constructions:** the fc2 PS error at κ 4096, r101 is 1.15 / 1.26 / 1.55× in-sample on ho48
  (B5–6 / B11–12 / B17–18).
- **Frontier at reduced pair-MLP bytes.** Error as a fraction of the wf error at the wf bytes minus Δ:

  | Pair | −1M | −2M | −3M | −4M | −5M |
  |---|---|---|---|---|---|
  | B17–18 | 0.50 | 0.67 | 0.83 | 1.05 | 1.27 |
  | B11–12 | 0.62 | 0.78 | 0.97 | 1.23 | 1.47 |
  | B5–6 | 0.50 | 0.63 | 0.82 | 1.08 | 1.35 |

  The −2M options are, for example, (2560, 206, untie) for B17–18 and (2048, 150, untie) for B5–6.

**Robustness.** If the fc1 transfer Q were underestimated 3×, the B17–18 best would still be 2.53 against a wf of 5.53
(−54%). At 10× the best option shifts, but every option at ≤ the wf bytes beats wf. The structural finding is that
adjacent blocks share their up-projections well but not their read-outs. Sharing fc1 and keeping fc2 private does not
depend on the exact transfer.

## 7. Predictions with reasoning chains [P]

Shared inputs:
- **MLP share of the T-ps+wf tie error:** by ρ it is (0.189 + 0.252)/0.595 = 74% [D from `waterfill.csv`]. In
  output units the attention share is unknown, so I use 50–85%.
- **Map from currency to lp:** proportional on the oracle (second-order) part. The raw part adds the scale term, which
  is sign-indefinite, so I widen raw intervals by ±5 lp.
- **Transfer:** DINOv2-L statistics → MoGe trunk. The wf allocation transferred well (ps+wf vs ps was −11.79 [M]),
  but I recommend recomputing on MoGe-backbone statistics.

1. **HYB-dom @ ≤ 220.9M.** Every pair's MLP takes the best composed option at ≤ its wf bytes; attention and untied
   blocks stay as in wf.
   - Measured MLP reduction: 56–66% (3/3 pairs). Total currency: 0.74 × 0.60 ≈ −44%, range −25% to −56%.
   - U oracle: 14.08 × 0.56 ≈ **+8 [4, 13]**. U raw: 6.18 × 0.56 ≈ **+3.5 [−3, +10]**. K: **+7 [2, 12]**.
   - Paired vs T-ps+wf: U raw **−2.7 [−9, +4]**; oracle **−6 [−10, −1]**.
   - Paired vs W-ridge: U raw −10 [−19, −1]; oracle −1 [−5, +4], so the oracle difference is *not* expected to be
     detectable.
   - Probability that the U raw point is below T-ps+wf: about 0.7.
2. **HYB-opt @ 221M** (full MCKP with measured s). Both T-ps+wf and W-ridge are feasible points, so it is ≤ both in Φ
   by construction. U raw **+3 [−3, +9]**; oracle **+6.5 [3, 11]**, provided Φ ranks the ladder (E-HYB-1 A2).
3. **Smaller trunks** (attention as wf, every pair MLP cut along the frontier):

   | Trunk | Per-pair MLP cut | MLP ratio | Currency | U raw | Oracle |
   |---|---|---|---|---|---|
   | 203M | −2M | 0.63–0.78 | 0.26 + 0.74 × 0.70 ≈ 0.78 | +5 [−2, +13] | +11 [6, 17] |
   | **194–195M (−36% trunk, −33% total)** | −3M | 0.82–0.97 | ≈ 0.90 | **+5.5 [−2, +15]** | **+12.7 [7, 20]** |
   | 185M | −4M | 1.05–1.23 | ≈ 1.10 | +7 [−1, +17] | +15 [9, 24] |

   - At 194–195M this is about T-ps+wf's own 221M zero-shot level.
   - At 185M, also pruning B0 to 512 adds −7.3M, at near-zero relative cost under obs-global (0.0034 [M from E018
     ridge_blocks / obs_blocks]).
   - Pure strategies at about 203M are much worse:
     - Tie-only (wf LoRA about 12M): Σρ ≈ 1.2, which is 2.0× the wf value [D, wf curve]. Oracle ≥ +28.
     - Width-only (about 49.5K neurons; OBS increments ∝ n^1.6 [D B17–18 path]): about 1.37× W-ridge, giving oracle
       +12.6 and U raw +19 [12, 30].
4. **Healing.** Heal and head re-fit numbers are out of scope; the zero-shot ordering is the claim. Prediction: the
   oracle-side gain is what survives the E021 head re-fit.

## 8. Registrable experiments (1–3)

**E-HYB-1: currency, frontiers, closure** (no dev reads; train frames only)
- **Rows:**
  1. MoGe-backbone statistics, in48 and ho48: all-block fc2 moments, blocks 1–18 qkv/proj/fc1 moments, means, and
     residual energies E‖h_k − h̄‖².
  2. Composed pair-MLP frontiers for all 9 pairs, plus OBS-ridge width curves for B0 and B19–B23.
  3. Block-local verification: cached block inputs of 8 frames, actual GELU and attention.
  4. Knock-in s_i for 9×2 attention/MLP groups plus 6 untied MLPs (24 frames).
  5. Φ_shape and Φ_scale of the 7 existing E018/E014/E016 variants (24 train frames, teacher-referenced).
- **Hypotheses:**
  - A1: the block-local measured composed-MLP error is within ±25% of the predicted e1 + e2 for ≥ 80% of the
    (pair, option) points tested.
  - A2: Spearman(Φ_shape, registered oracle U lp) ≥ 0.8 over the 6 compressed variants (already-registered dev
    numbers; no new dev reads).
  - A3: closure |Φ(plan) − Σ_i Φ_i| / Φ(plan) ≤ 0.3 for T-ps+wf and W-ridge.
- **Controls:** the unpruned teacher (Φ = 0); a random-K composed option (shows that OBS selection matters).
- **Use:**
  - If A1–A3 pass, Φ with the measured s becomes the MCKP currency for HYB-opt.
  - If A1 fails, fc1 stays at the wf rank (the fc2-only dominance still holds).
  - If A2 fails, the allocation falls back to dominance-only plans (HYB-dom).

**E-HYB-2: zero-shot hybrid at the 221M cap** (registered harness rows)
- **Rows:** HYB-dom-221 (MoGe statistics; per-pair MLP choice by ho48 error at ≤ the pair's wf bytes, so trunk
  ≤ 220,908,544) and HYB-opt-221 (only if E-HYB-1 passes).
- **Controls:** T-ps+wf and W-ridge, using the existing E018 per_image rows with the same settings, paired.
- **H2a:** U raw, HYB-dom − T-ps+wf: point ≤ −2.0 lp *and* one-sided 95% UB ≤ +3.0.
- **H2b:** oracle U, HYB-dom − T-ps+wf: UB < 0.
- **H2c:** HYB-opt − W-ridge, U raw: UB < 0.
- Also report K, Kc, δ1 and the 104/104 valid-frame counts.
- **Use:**
  - If H2a and H2b pass, HYB becomes the zero-shot initialisation for the matched heal (E017 protocol) and the head
    re-fit (E021).
  - If only H2b passes (shape better, raw not), first register a head-re-fit comparison of HYB-dom vs T-ps+wf.
  - If neither passes, reject the composition and record the negative result.

**E-HYB-3: size ladder** (registered harness rows, after E-HYB-2)
- **Rows:** HYB-203, HYB-194, HYB-185 (every pair MLP at about −2/−3/−4M on its frontier; attention as wf).
  Byte-matched controls at 194M: W-194 (obs-global ridge at a 194.8M target) and T-194 (wf at a reduced LoRA budget).
- **H3:**
  - U raw, HYB-194 − T-ps+wf@221: point ≤ +3 and UB ≤ +9.
  - HYB-194 − W-194: UB < 0.
  - HYB-194 − T-194: UB < 0.
- **Use:** sets the trunk-size target for healing. If H3 passes, a −33%-total candidate (222.0M total) goes forward
  instead of the −25% one.

## 9. Cost on the Mac (M5 10-core, 34 GB unified memory) [D from these runs, P for scaled]

**CPU (2 threads):**
- One pair's fc2 composition grid (6 κ × 2 ε × 7 r) took 181 s alone and 222–296 s under contention.
- The fc1 transfer grid took 120–140 s.
- Peak RSS was 2.47 GB. Float64 throughout; fp32 for the held-out moments.
- All 9 pairs ≈ 45–65 min. The solver takes < 1 s per solve.

**MPS** (one job, after or beside E017 as permitted):
- Statistics pass on the MoGe backbone: ≈ 2–4 min. E018's 24-block pass was 41 s for 48 frames [M].
- Knock-ins: 24 frames × about 30 variants × 0.22 s ≈ 3 min, plus builds. 0.22 s is the median teacher forward
  from E018's bench [M].
- Harness rows: about 50 s eval plus 1–2 min build each [M, E018 eval_ladder.log]. E-HYB-2 ≈ 4–6 min;
  E-HYB-3 ≈ 10–15 min.

**Storage:** MoGe-backbone fc2 moments at fp32 are 67 MB per block per split, about 1.9 GB per split with the
qkv/proj/fc1 moments, so ≈ 4 GB for in48 + ho48. This counts toward the 30 GB cap; delete after the frontiers are
saved.

## 10. Risks, open points, files

**Risks:**
- The fc1 transfer is a Gaussian / K-FAC approximation; it is weakest in B17–18 (mean-square correlation
  0.37 / 0.67). A1 tests it.
- fc1 and fc2 errors are assumed additive; A3 tests a version of this.
- Overfit: the tie and ridge constructions are 1.15–1.6× worse on held-out frames.
- Statistics transfer from DINOv2-L to the MoGe trunk.
- Exposed families only. dev_select is a diagnostic split, so no claim of generalisation is made.
- The raw-U scale term (§4.1) can swamp shape gains of the size predicted here (2–6 lp). The CIs of paired rows on
  104 frames / 26 groups are about ±5–9 lp [M].

**Not done:** head pruning numerics (the menu and formulas are in §2–§3); pairs other than the three measured;
qkv/proj in output units; the PS-Q fc1 refinement.

**Files** (all under /private/tmp/claude-502/s/825626827942/scratchpad/alg2/):

| Script | What it does |
|---|---|
| hyb_pair.py | fc2: joint OBS, ridge targets, PS; Pythagoras check; in48/ho48 errors; fc1 tails |
| hyb_pair_q.py | fc1 in output units via Q; GELU Gaussian check; saves the OBS order |
| hyb_frontier.py | per-pair option frontier, exact costs, exchange rates |
| hyb_account.py | exact parameter accounting, checked against tying/widthprune counts; Lagrangian + DP demo |
| hyb_wf_curve.py | water-fill re-solved at 0–75M LoRA (Σρ: 3.186 / 1.374 / 0.876 / 0.595 / 0.402 / 0.171 at 0 / 10 / 20 / 29.8 / 40 / 60M); LayerScale table |

Outputs are in out/: pair_{5_6,11_12,17_18}.json, pairq_*.json, hyb_frontier.json, hyb_account.json, wf_curve.json,
and the matching .log files.
