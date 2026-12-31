# NOVEL line: closed-form layer-architecture alternatives to T-ps+wf at equal trunk bytes

Line NOVEL, 2026-12-25. Diagnostic derivations plus CPU local-objective checks on DINOv2-L train statistics. Nothing
here is registered. No ground truth and no dev_select frame was read. Labels: MEASURED (source given), DERIVED
(arithmetic on measured or exact quantities), PREDICTED (forecast).

Scripts: `/private/tmp/claude-502/s/825626827942/scratchpad/alg2/` (`common.py`, `s1_marginal.py`, `s2_curves.py`,
`s3_loops.py`, `s4_mckp_sparse.py`, `s5a_chain.py`, `s5b_sharedbasis.py`, `s5c_mckp_basis.py`, `s6_pairspec.py`,
`s7_mckp_layouts.py`, `s8_heldout.py`); outputs and logs in `.../alg2/out/`. CPU float64, OMP_NUM_THREADS=2, no
MPS, no downloads, repository code imported read-only (tying, alloc), no repository file written.
Resource deviation (MEASURED): two held-out runs exceeded the 3 GB RSS limit: `s8_F9` peaked at 5.28 GB (memory-mapped
statistics pages of both files kept mapped) and `s8_L6R` at 3.42 GB (all 18 blocks' weights held); both were fixed
(per-block re-mapping, per-matrix weights) before the later runs, which stayed <= 2.92 GB. Results are unaffected.

## 0. Verdicts at a glance

Phi = local objective of section 1.3 (lower is better). T-ps+wf: Phi_in = 0.5947 (MEASURED E020; reproduced exactly).
Every row has the T-ps+wf trunk, 220,908,544 parameters, exactly (section 1.2).

| idea | variant | Phi in48 (DP) | vs T-ps+wf | Phi ho48 | vs T-ps+wf | verdict |
|---|---|---|---|---|---|---|
| (b) looped blocks | loop(1-6): one block run 6x, per-iteration LoRA, PS init + BCD refit; PS pairs 7-8..17-18 | 0.3988 | -32.9% | 0.5106 | -34.2% | KEEP: primary (E-NOV1) |
| (b) | loop(1-4) refit; PS pairs 5-6..17-18 | 0.4523 | -23.9% | 0.5829 | -24.9% | KEEP: second row |
| (b) | same loops before the refit (W_s from a uniform-rank BCD) | 0.4786 / 0.4704 | -19.5% / -20.9% | - | - | superseded |
| (b) | two triples (1-3),(4-6), no refit | 0.4966 | -16.5% | - | - | dominated |
| (b) | two quads (1-4),(5-8), no refit | 0.5240 | -11.9% | - | - | dominated |
| (b) 3-cycles | period-3 ties (1,4),(2,5),(3,6) | 0.5697 | -4.2% | - | - | weak |
| (b) 3-cycles | period-3 ties (13,16),(14,17),(15,18) | 0.5966 | +0.3% | - | - | reject |
| (a) full bank | 9 full bases mixed per block | (weight space) | rank-0 residual -2..-12% | - | - | reject |
| (a') shared LoRA bases | one basis per matrix type shared by the 9 pair differences | 0.5947 | 0.0% (never chosen) | - | - | reject |
| (c) attention map / KV sharing | borrower drops W_q,W_k (or W_k,W_v) | not measurable | <= 2.1M per borrower | - | - | reject as a bytes idea |
| (d)+(e) | PS low-rank + Schur-compensated neuron/head columns | 0.5693 | -4.3% | - | - | optional add-on |

Held-out Phi_ho of T-ps+wf = 0.7757 (MEASURED `out/s8_F9.json`; in-sample unridged 0.5918). Held-out frames: 48 train
frames disjoint from in48 (VOD-E020 ho48), never used for construction or selection.

## 1. Setting, variables, units, accounting

### 1.1 Notation
- ViT-L trunk, d = 1024, h = 4096, H = 16 heads, head width 64. Blocks are 0-based DINOv2 indices. F9 ties adjacent
  pairs (1,2),...,(17,18); blocks 0 and 19..23 stay untied (tying.f9_pairs).
- m in {qkv, proj, fc1, fc2}; (out, in) = (3072,1024), (1024,1024), (4096,1024), (1024,4096).
- W_{k,m}: weight of block k (out x in) in a common I3 frame (heads permuted and rotated, MLP units permuted; exactly
  function-preserving, tying.compute_alignment). Pairs: b -> a; loops and shared bases: chain frame (block k aligned
  to aligned block k-1; `s5a_chain.py`). The pair problems are invariant under the frame (checked: chain-frame PS
  spectra equal E020's to 1e-13 relative, `out/s5b_*.json` sig_check).
- C_{k,m} = E[x x^T] (in x in, activation^2) of matrix m's input in block k over every token of 48 train frames at
  1200 tokens (in48, VOD-E020 alloc stats, file sha256 b0e7d6f6...); ho48 = 48 other train frames (be2496b8...);
  DINOv2-L weights sha256 d5383ea8... C' = C + eps tr(C)/in I, eps = 1e-4.
- Application u computes (W_s + Delta_u) x + b_u; E_u = W_u - W_s - Delta_u; J_u = tr(E_u C'_u E_u^T) (output^2).
- Nbar_{p,m} = (tr(W_a C_a W_a^T) + tr(W_b C_b W_b^T))/2 for F9 pair p = (a,b) (output^2; MEASURED E020).

### 1.2 Exact parameter accounting (DERIVED; equals tying.spec_trunk_params for F9)
- Embedding + final norm E = 3*14*14*1024 + 1024 + 1370*1024 + 1024 + 1024 + 2*1024 = 2,010,112.
- Untied block B = 12 d^2 + 15 d = 12,598,272; private per application pi = 11 d + h = 15,360 (two norms, two
  LayerScales, four biases); one shared matrix set S = 3d^2 + d^2 + 2dh = 12,582,912.
- Trunk = F + n_s S + Lambda, F = E + 6B + 18 pi = 77,876,224; n_s = shared sets; Lambda = LoRA + untie parameters.
- Cap 221,021,839 -> Lambda_max = 143,145,615 - n_s S (n_s = 9: 29,899,407; 8: 42,482,319; 7: 55,065,231).
- LoRA rank r on one application costs r(out+in): qkv 4096 r, proj 2048 r, fc1 and fc2 5120 r. A PS pair at rank r
  stores 2r split components (cost 2r(out+in)). Untying one matrix of one application costs out*in.
- T-ps+wf: n_s = 9, Lambda = 29,786,112, trunk 220,908,544 (MEASURED E020) = -27.42% of 304,368,640; model
  248,062,863 = -25.03% of 330,901,544 (DERIVED).
- All rows here keep trunk = 220,908,544: Lambda = 29,786,112 + (9 - n_s) S. Loop(1-4): n_s = 8, Lambda =
  42,369,024. Loop(1-6): n_s = 7, Lambda = 54,951,936. The exact DP spends the whole Lambda (slack 0, MEASURED).

### 1.3 The local objective and its calibration
Phi = sum_{u,m} J_{u,m} / Nbar_{pair(u),m}, pair(u) = the F9 pair containing block u. For F9 this is exactly E020's
water-filling objective sum rho (rho = (J_a + J_b)/Nbar), so all layouts use identical per-application weights.
Phi is a per-matrix proxy: no propagation through later blocks, nonlinearities or heads. E013 showed a different proxy
(P1d probe) mis-ranked rows; Phi must be validated by the harness.

| row (MEASURED) | Phi in48 | Phi ho48 | U raw AbsRel, lp vs L (E018) |
|---|---|---|---|
| T-meanC r101 | 1.5558 | 1.6921 | +37.79 |
| T-ps r101 | 0.8275 | 1.0917 | +17.96 |
| T-psc r101 | 0.8252 | 1.0897 | +16.55 |
| T-ps+wf | 0.5947 (0.5918 unridged) | 0.7757 | +6.18 |
Sources: E020 psgate.csv and waterfill (r101 rows), `out/s8_F9.json` (ps+wf held-out).

DERIVED: lp change per unit ln Phi_in: meanC -> ps 19.83 / ln(1.5558/0.8275) = 31.4; ps -> ps+wf 11.79 /
ln(0.8275/0.5947) = 35.7 (per unit Phi they disagree: 27 vs 51). Working calibration kappa = 31..36 lp per unit
ln Phi. It is fitted on three rows of one family (pairwise ties) and cannot hold to arbitrarily small Phi (a compressed
copy of L cannot be far better than L), so it saturates near parity.

### 1.4 Price of trunk bytes at the T-ps+wf optimum (MEASURED `out/s1_marginal.json`, exact DP on E020 spectra)

| Lambda | Phi* (F9 pairs, water-filled) |
|---|---|
| 23,494,656 | 0.7603 |
| 26,640,384 | 0.6716 |
| 29,786,112 (T-ps+wf) | 0.5947 |
| 30,834,688 | 0.5713 |
| 32,931,840 | 0.5272 |
| 36,077,568 | 0.4669 |
| 42,369,024 (+S) | 0.3663 |
| 54,951,936 (+2S) | 0.2182 |
| 67,534,848 (+3S) | 0.1104 |

DERIVED: marginal price lambda* ~ 0.0223 Phi per million parameters; one freed shared set is worth -0.228, the second
-0.148, the third -0.108 (convex). Exchange criterion: a structural change that frees B parameters while raising the
objective of the blocks it touches by c is a net win iff c < Phi*(Lambda) - Phi*(Lambda + B) (exact, since the DP is
exact). Every idea below is judged by this inequality.

## 2. Idea (b): looped blocks with per-iteration LoRA and PS initialisation

### 2.1 Construction and closed forms
A loop G = (k_1..k_K) of consecutive blocks stores one W_s per matrix type and per-iteration LoRA Delta_u (rank
r_{u,m}) plus each iteration's private norms, LayerScales and biases (pi unchanged). K = 2 is the F9 pair.
Bytes: S + sum_{u,m} r_{u,m}(out+in) (+ out*in per untied iteration). FLOPs are those of the untied blocks plus LoRA.

Per matrix: J(W_s, Delta) = sum_{u in G} tr((W_u - W_s - Delta_u) C'_u (.)^T).
1. Fixed Delta (exact): dJ/dW_s = 0 gives W_s = [sum_u (W_u - Delta_u) C'_u][sum_u C'_u]^-1, and then
   J(Delta) = sum_u tr(F_u C'_u F_u^T) - tr(R C_Sigma^-1 R^T), F_u = W_u - Delta_u, R = sum_u F_u C'_u,
   C_Sigma = sum_u C'_u. With equal metrics C'_u = C: J = sum_u ||(F_u - Fbar) C^1/2||_F^2, so only Delta_u - Deltabar
   matters (a common part is absorbed by W_s). K = 2 gives J = tr(F P F^T), F = F_a - F_b, P = C_a (C_a + C_b)^-1 C_b:
   the parallel-sum (PS) metric of ALG-2.
2. Fixed W_s (exact): Delta_u = trunc_{r_u}((W_u - W_s) S_u) S_u^-1, S_u = C'_u^1/2; J_u(r) = sum_{i > r}
   sigma_i^2((W_u - W_s) S_u).
3. BCD alternates 1 and 2 (first sweep Jacobi, then Gauss-Seidel over u, 12 sweeps); every step is an exact minimiser,
   so J never increases. PS init: W_s = the 2r-split PS shared matrix of the loop's central adjacent pair (tying.ps_tie
   maths). For K = 2 this is the global optimum and a fixed point.
   Validation (MEASURED `out/s3_val12_r16_split.json`, `out/s3_val12b_r16_split.json`): pair (1,2), r = 16: BCD gives
   qkv 0.0011573, proj 0.0001427, fc1 0.0017898, fc2 0.0083727 = the E020 split optimum (tail_32 / Nbar) to 1e-9
   relative. From the symmetric init (C-weighted mean) BCD stalls 6-42% above it (`out/s3_val12_r16.json`): the
   vanilla saddle, so PS init is required.
4. Ranks: at the final W_s each iteration's whole curve J_u(r) is known (one eigendecomposition), so per-iteration ranks
   enter the same exact multiple-choice knapsack as the pairs (`s7_mckp_layouts.py`). Fixed-W_s curves are achievable
   upper bounds. Refit ("R"): rerun BCD at the DP's per-iteration ranks, recompute curves, re-solve the DP; this is
   monotone and lowered the loop(1-6) objective from 0.2035 to 0.1270 (MEASURED).

### 2.2 Why loops beat PS+wf: the argument
- Exchange criterion (1.4). Merging pairs (1,2),(3,4),(5,6) into one loop frees 2S = 25,165,824 parameters, worth up to
  0.377 Phi on the existing pairs; the loop must cost less than that.
- Early blocks are near-duplicates in the PS metric (MEASURED E020 rank-0 rho, summed over m): 1-2 0.0355, 3-4 0.0569,
  5-6 0.1592, against 0.307-0.600 for pairs 7-8..17-18. E020 already gave pairs 1-2 and 3-4 ranks 0-32: their bytes are
  mostly duplicated shared sets.
- Cross-pair similarity in the early region is real: the distance-3 ties (1,4),(2,5),(3,6) have rank-0 rho summing to
  0.186, lower than the adjacent early pairs' 0.251 (MEASURED `out/s6_spec_*.json`; their own Nbar normalisation).
- Late pairs have flat whitened spectra (ranks 130-206, two untied proj in E020), so freed bytes buy most there; the
  price lambda* is set by them.
- Hence c(loop) < value(freed bytes) is expected for loops over blocks 1-6 and not further on: the two-quad layout
  (1-4),(5-8) is worse than one quad (MEASURED below), matching the rank-0 rho jump at pair 7-8.
- Why the per-block cost stays low (MEASURED `out/s8_L6R.json` vs `out/s8_F9.json`): with loop(1-6) the summed Phi of
  blocks 1-6 rises from 0.104 to 0.126 in-sample (0.137 -> 0.161 held-out, +18%), blocks 3-6 are almost unchanged
  (0.0156/0.0205/0.0239/0.0310 -> 0.0193/0.0207/0.0275/0.0314), while blocks 7-18 fall from 0.488 to 0.271 (held-out
  0.639 -> 0.350, -45%).
Assumptions: Phi ranks constructions correctly across a structural change; the E020 per-item weights (all 1) stand
in for unknown downstream sensitivities. E020's own result (rank moved from early to late pairs, i.e. error moved into
early blocks, and the real metric improved by -11.79 lp) is the only evidence that early-block error is not
over-amplified at these magnitudes.

### 2.3 Measured local objective (in48, exact DP, trunk 220,908,544 in every row; `out/s7_layouts.json`)

| layout | n_s | Lambda | Phi in48 | loop part | pair part |
|---|---|---|---|---|---|
| F9 T-ps+wf (E020 reproduced) | 9 | 29,786,112 | 0.59468 | - | 0.59468 |
| loop(1-4), W_s from BCD at r = 32 | 8 | 42,369,024 | 0.47039 | 0.10846 | 0.36193 |
| loop(1-4) refit at plan ranks | 8 | 42,369,024 | 0.45231 | 0.08826 | 0.36405 |
| loop(1-6), W_s from BCD at r = 48 | 7 | 54,951,936 | 0.47864 | 0.20352 | 0.27512 |
| loop(1-6) refit at plan ranks | 7 | 54,951,936 | 0.39884 | 0.12697 | 0.27187 |
| triples (1-3),(4-6), r = 32 | 8 | 42,369,024 | 0.49662 | 0.16964 | 0.32698 |
| quads (1-4),(5-8), r = 32 / 48 | 7 | 54,951,936 | 0.52403 | 0.29142 | 0.23261 |
| period-3 (1,4),(2,5),(3,6) + F9 rest | 9 | 29,786,112 | 0.56973 | - | - |
| F9 + period-3 (13,16),(14,17),(15,18) | 9 | 29,786,112 | 0.59661 | - | - |

Held-out (MEASURED `s8_heldout.py`, unridged J, same weights): T-ps+wf 0.5918 / 0.7757 (in / ho); loop(1-6) refit
0.3976 / 0.5106 (-32.8% / -34.2%); loop(1-4) refit 0.4499 / 0.5829 (-24.0% / -24.9%).

Plan of loop(1-6) refit (MEASURED DP output; per iteration, blocks 1..6): qkv 61/130/205/138/188/177, proj
54/88/67/105/109/125, fc1 110/172/217/110/308/274, fc2 87/108/144/82/226/226; pairs 7-8..17-18 get qkv 92-223, fc1
214-284, fc2 107-221 and proj untied in pairs 9-10..17-18.

### 2.4 Worked numerical example: loop(1-6) refit (DERIVED from MEASURED DP outputs)
- T-ps+wf on blocks 1-6: 3S = 37,748,736 shared + LoRA 2,400,256 (pairs 1-2, 3-4, 5-6) = 40,148,992 parameters,
  Phi = 0.01438 + 0.03684 + 0.05518 = 0.10640.
- Loop(1-6): S = 12,582,912 + LoRA qkv 899 x 4096 = 3,682,304, proj 548 x 2048 = 1,122,304, fc1 1191 x 5120 =
  6,097,920, fc2 873 x 5120 = 4,469,760; total 27,955,200 parameters; Phi = 0.12697 (+0.02057).
- Pairs 7-8..17-18 get 54,951,936 - 15,372,288 = 39,579,648 LoRA/untie parameters instead of 29,786,112 - 2,400,256 =
  27,385,856 (+12,193,792); their Phi falls from 0.48828 to 0.27187 (-0.21641).
- Net: 0.59468 + 0.02057 - 0.21641 = 0.39884 (-32.9%). Exchange check: 12.19M at the +S secant price (0.01815 per M)
  is 0.221, close to the realised 0.216.
- Same arithmetic for loop(1-4) refit: loop LoRA 3,909,632 (qkv 206 x 4096, proj 132 x 2048, fc1 321 x 5120, fc2
  225 x 5120); loop Phi 0.08826 vs 0.05122 for pairs 1-2, 3-4 (+0.03704); pairs 5-6..17-18 gain 9,437,184 parameters
  and fall from 0.54346 to 0.36405; net 0.45231.

### 2.5 "3-block cycles" read literally (a 3-block body repeated: tie block k with k+3)
Same bytes as F9 (MEASURED `out/s6_spec_*.json`, `out/s7_layouts.json`): early cycles 0.5697 (-4.2%), late cycles
0.5966 (+0.3%). Caveat: these pairs use their own Nbar, not the F9 weights. Cycles never free a shared set; where the
blocks are near-duplicates, a contiguous loop exploits it fully. Reject as a separate line.

## 3. Idea (a): cross-layer bases

### 3.1 Full-matrix bank: W_k ~ sum_j alpha_kj B_j (J bases, alpha per block and matrix type)
- Parameters: J S + 72 J (J = 9: 113,246,208 + 648).
- Closed form (common metric): B = top-J principal directions of the 18 x 18 Gram G_kl = <W_k, W_l>; error
  sum_{j > J} lambda_j(G) (Eckart-Young). Pair means are a feasible point, so the bank never loses at equal J.
- Theory (DERIVED): if corr(W_k, W_{k+t}) = rho^t, pair-mean residual = (1 - rho)/2 of the energy; best n/2-dim
  subspace residual = (1/2) mean over w in [pi/2, pi] of f(w) = (1 - rho^2)/(1 - 2 rho cos w + rho^2). rho = 0.3: 0.35
  vs ~0.33, a 5-10% gain.
- MEASURED (`out/s5a_bank_gram.json`, Frobenius, chain-aligned blocks 1..18): correlation at distance 1/2/3/4: qkv
  0.291/0.150/0.085/0.050, proj 0.115/0.016/0.003/0.000, fc1 0.283/0.127/0.059/0.029, fc2 0.024/0.001/0.000/0.000 (fc2
  is nearly uncorrelated even after Hungarian matching). PCA-9 vs pair-mean residual: qkv 0.307 vs 0.351, proj 0.407
  vs 0.444, fc1 0.331 vs 0.363, fc2 0.478 vs 0.487 (2-12% better, as the AR(1) theory says).
- Runtime: mixing costs J matmuls per block or materialised per-block weights in RAM. Reject.

### 3.2 Shared LoRA bases (the cheap form of (a)): one basis per matrix type for all nine pair differences
- G_p = Delta_a - Delta_b = U C_p (output side shared) or C_p V^T (input side shared), plus private PS components.
  Bytes: basis out*k_s or in*k_s once per matrix type; per pair in*k' or out*k'; private 2r(out+in).
- Output side, exact (DERIVED): for orthonormal U, argmin_C ||(D_p - U C) P_p^1/2||^2 = U^T D_p, error
  ||(I - UU^T) X_p||^2 with X_p = D_p P_p^1/2, so U = top-k_s eigenvectors of sum_p X_p X_p^T / Nbar_p. Input side:
  C_p = D_p P_p V (V^T P_p V)^-1 exactly for a given V; V from the generalised eigenproblem (sum_p P_p D_p^T D_p P_p /
  Nbar_p, sum_p P_p / Nbar_p) (exact for one pair, heuristic for nine).
- Promise: per-pair cost per component drops from out+in to in or out (qkv out-side 1024 vs 4096, fc1 out-side 1024
  vs 5120, fc2 in-side 1024 vs 5120). It pays only if the pairs' dominant whitened difference directions coincide.
- MEASURED (`out/s5b_*.json`): energy a shared basis captures relative to each pair's own top-k basis, k = 32/128/512:
  qkv out-side 0.38/0.49/0.71, in-side 0.75/0.79/0.93; proj 0.40/0.53/0.82 and 0.56/0.66/0.88; fc1 out-side
  0.29/0.39/0.59, in-side 0.66/0.73/0.90; fc2 out-side (residual) 0.46/0.55/0.79, in-side (neurons) 0.44/0.47/0.56.
  The cheap (aligned) side shares little across depth; the residual-stream side shares more but saves only 20-25% per
  component.
- Water-filled (MEASURED `out/s5c_basis.json`, Lagrangian scan at lambda = 1.0, 1.5, 2.23, 3.0 e-8 per parameter, then
  exact DP): no matrix type selects a shared basis at any price (all four configurations stay at k_s = 0); Phi stays
  0.59468. The shared directions are mostly inside each pair's own top private subspace, so at the margin they add
  nothing the private PS components do not already hold. Reject.

## 4. Idea (c): shared attention maps / KV sharing across adjacent blocks
- A borrower block reuses the lender's A_a = softmax(q_a k_a^T / 8) (or its keys and values) and drops W_q, W_k and
  their biases: 2d^2 + 2d = 2,099,200 parameters per borrower (KV sharing: same count).
- Byte bound (DERIVED): -27.4% needs 83.35M fewer parameters than the untied trunk; 23 borrowers save 48.3M. (c) cannot
  be the main mechanism. Inside a tied pair it frees at most the q,k part of the qkv LoRA (~3.4M of T-ps+wf's 6.72M),
  worth <= 0.075 Phi at lambda* if the sharing were error-free (upper bound).
- Error: block b's map is computed from x_b = x_a + f_a(x_a); the error depends on the softmax over tokens, not on the
  second moments C, so the available statistics cannot check it. Compute saving: 2 N^2 d = 2.95 GFLOP of ~36 GFLOP per
  block at N = 1200 (~8%).
- Verdict: reject as a bytes idea. As a compute idea it needs activation hooks on ~8 train frames:
  E||(A_a - A_b) V_b W_o^T||^2 / E||A_b V_b W_o^T||^2 per adjacent pair.

## 5. Ideas (d) neuron sharing and (e) low-rank + structured-sparse differences
- Construction (DERIVED, PS metric; J = tr(F P F^T), F = D - (Delta_a - Delta_b), for any Delta): G = L + Z, L of rank
  k (cost k(out+in)), Z on q rows (cost q(in+1), index counted) or q columns (cost q(out+1)). Rows are independent in
  the P metric (error = energy of the other rows of X = D P^1/2, exact). Columns use Schur compensation:
  min_Z ||(D - Z_Q E_Q^T) P^1/2||^2 = ||X||^2 - tr((DP)_Q P_QQ^-1 (DP)_Q^T), low-rank remainder = tail of X(I - Pi_Q)
  (exact for a given Q; Q is greedy, so the curves are upper bounds). An fc1 row is one neuron's input weights, an fc2
  column its output weights; (d) is k = 0.
- The 5:1 byte advantage of a neuron row over a rank-1 component pays only if differences sit on few neurons.
  MEASURED (`out/s2_curves_*.json`): the top 9.4% of fc1 rows hold 14-19% of the whitened difference energy (uniform:
  9.4%), the top 25% hold 33-39%; the top 96 of 1024 singular components hold 50-88%. fc2 columns (Schur): top 9.4% hold
  27-54%, about equal to low-rank per byte.
- Water-filled with all options at T-ps+wf bytes (MEASURED `out/s4_mckp_sparse.json`): Phi 0.56932 (-4.3%); 16 of 36
  items pick fc2/proj column hybrids, none picks rows. Median best-hybrid/low-rank error at 262,144 parameters: qkv 1.14,
  proj 1.11, fc1 1.01, fc2 0.97.
- PREDICTED real effect: 31..36 x ln(0.5693/0.5947) = -1.4 to -1.6 lp, below dev_select resolution. Optional add-on.

## 6. Mac cost estimate (M5 10-core, 34 GB)
- MEASURED: loop BCD on DINOv2-L, CPU float64, 2 threads: K = 4 3.3-3.9 min (peak RSS 2.92 GB), K = 6 3.6-7.9 min
  (2.55-2.88 GB); exact DP < 1 s per layout; held-out evaluation 3.5-6 min per layout.
- Harness (MEASURED E018 log): ~95-100 s per tied row on MPS plus one shared statistics pass; controls once.
- E-NOV1 cost: one CPU BCD pass on the MoGe-2 trunk statistics for each loop (~9 + ~4 min, per-matrix to keep RSS
  < 3 GB) plus three tied rows on MPS (~5 min) plus the statistics pass; no training, no downloads. Run after E017
  (one MPS job at a time).
- Implementation needed (not done; no code edits on this line): a loop layout in TieSpec (groups of K blocks, one
  SharedWeights per group, per-application LoRA and rank map), the BCD of section 2.1 (`s3_loops.py` is a reference),
  and spec_trunk_params for groups (F + n_s S + Lambda, checked to equal 220,908,544).

## 7. Predictions (PREDICTED; reasoning chain)
1. Local, MEASURED already: loop(1-6) refit beats T-ps+wf by -32.9% in-sample and -34.2% held-out; the held-out gain is
   not an in-sample artefact.
2. Real metric (U raw AbsRel, zero-shot, vs T-ps+wf): kappa x Delta ln Phi_in gives -12.5 to -14.3 lp for loop(1-6)
   and -8.6 to -9.8 lp for loop(1-4). Three effects shrink this: (i) saturation near parity with L (T-ps+wf is already
   +6.18 vs L), (ii) transfer of the layout and rank map from DINOv2-L statistics to the MoGe-2 trunk (worked for the
   E020 map, untested for a layout), (iii) Phi has no propagation weights and the loop moves 0.02-0.04 Phi into blocks
   1-6. Point predictions: T-L6 vs T-ps+wf -6 lp (80% interval -11 to +2); T-L4 vs T-ps+wf -5 lp (-10 to +2);
   T-L6 vs L about 0 lp (-5 to +8), i.e. the parity zone; T-L6 vs ViT-B about -14 lp.
3. T-L6 vs T-L4: -2 lp (-7 to +4); dev_select (26 groups) will not separate them.
4. Oracle-scale AbsRel moves in the same direction; size not derived.
5. Probability that H-NOV1's paired UB < 0: ~0.5-0.6 (an E018-sized step of -12 lp had UB -7; a -6 lp step has a CI of
   similar width, about +/-5 lp).

## 8. Registrable experiments

### E-NOV1 (primary): early loops vs T-ps+wf, zero-shot through the harness
- H-NOV1: T-L6 (blocks 1-6 = one shared block run six times, per-iteration LoRA, PS init + BCD refit at the plan ranks;
  pairs 7-8..17-18 PS; ranks water-filled jointly by the exact MCKP at Lambda = 54,951,936; trunk 220,908,544,
  identical to T-ps+wf) has lower U raw AbsRel than T-ps+wf: pooled paired family-mean log ratio, one-sided 90% group
  bootstrap (10k, 26 groups), UB < 0. Predicted point -6 lp (80% interval -11 to +2).
- H-NOV1b (descriptive): T-L6 vs L point <= +3 lp (the parity zone).
- Rows: T-L6 (primary), T-L4 (secondary: loop(1-4) refit, Lambda = 42,369,024), T-ps+wf (control, same code
  identity), vitl and vitb controls. Readouts: U (registered); K, Kc, oracle AbsRel (descriptive).
- Fixed before any dev read: layouts, rank maps (fitted on DINOv2-L in48 train statistics, transferred unchanged as the
  E020 map was), BCD (12 sweeps, PS init at the central pair, first sweep Jacobi), eps 1e-4, chain I3 alignment. No GT
  and no dev frame in any statistic, construction or selection. Record each row's in48/ho48 Phi (a fourth calibration
  point and the first across a structural change).
- Use: if UB < 0, T-L6 replaces F9 as the tied arm for E017-style healing and the E021 head re-fit, and the segment DP
  (section 9) is the next allocation step; if |point| < 3 lp, keep F9 (simpler) and record loops as neutral; if
  LB > 0, reject loops, keep the negative result, and stop using Phi across structural changes.

### E-NOV2 (only after E-NOV1 passes): loop length by segment DP
- H-NOV2: the exact segment DP over contiguous loops of length 1-8 on blocks 1..18 is within 3 lp of T-L6 or better
  (two-sided 90% CI inside [-3, +3] or point lower with UB < 0).
- Rows: T-segDP, T-L6, T-ps+wf. Use: adopt T-segDP only if its point is lower and UB < +3.

### E-NOV3 (optional third row of E-NOV1, descriptive): column-sparse neuron/head differences on top of T-L6
- Hypothesis: point improvement >= 1 lp. PREDICTED -1.5 lp (-3 to +1); unresolvable alone. Use: keep only if the
  point is negative and the held-out Phi improves.

## 9. Segment DP (next closed-form step; not measured)
For every contiguous segment [i, j] of blocks 1..18 (length <= 8, ~100 segments) compute BCD curves (4-15 min each on
CPU, ~10 h; restrict to blocks 1..10 first). At price lambda, v(i,j) = min_ranks [Phi_seg + lambda bytes] + lambda S;
a 1-D DP over boundaries picks the partition; bisection on lambda meets Lambda exactly; then the exact MCKP at that
partition, then a BCD refit.

## 10. Caveats
- All local numbers are on DINOv2-L with 48 + 48 train frames from the three exposed families; the harness compresses
  the MoGe-2 trunk. Held-out frames are disjoint but from the same families and possibly the same groups.
- Phi ignores propagation; loops move error into blocks 1-6. The calibration has three points from one family.
- Loop curves are fixed-W_s upper bounds; one refit round already gave -0.08 Phi on loop(1-6); a better solver could
  lower them further (so loops are, if anything, under-estimated here).
- Period-3 rows use their own Nbar normalisation (small inconsistency, stated).
