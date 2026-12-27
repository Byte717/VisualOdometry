# SMALL line: rate-distortion model for trunks below 221M (T-ps+wf, W-ridge, hybrid, depth drop)

Status: unregistered analysis (VO-Depth Mac campaign, 2026-12-25). Every number is labelled
**[M]** MEASURED (source given), **[D]** DERIVED (closed-form or CPU computation on on-disk files, no GT, no MPS), or
**[P]** PREDICTED (model output; not a measurement). All real-metric quantities are U raw AbsRel log ratios vs the
unpruned MoGe-2 ViT-L teacher, in log-points (lp = 100 ln ratio), common mask, dev_select 104 frames / 26 groups,
families ARKitScenes / Argoverse2 / Taskonomy (all exposed, diagnostic only), zero-shot (no healing, frozen teacher
neck + heads), group bootstrap 10k, one-sided 95% bounds = 5th / 95th percentile.

Scripts and outputs (CPU only, OMP_NUM_THREADS=2, peak RSS < 50 MB, each < 1 min):
`/private/tmp/claude-502/s/825626827942/scratchpad/alg2/small/` = t_route.py (Lambda curves, exact DP), w_route.py
(W curves), predict.py (links, hybrid optimiser, table), configs.py (exact row accounting), t24_proxy.py, their .log
and .json/.csv outputs (t_curve_fine.csv, w_route.json, w_ladder.json, predictions.json, configs.json).
Note: other agents write into alg2/ too; only the files in alg2/small/ and this file are mine.

---------------------------------------------------------------------------------------------------------------------
## 1. Variables and units

| symbol | meaning | units |
|---|---|---|
| P | trunk parameters (DINOv2-L-shaped backbone incl. embedding + final norm) | params |
| P_tot | P + 27,154,319 non-trunk [M: VOD-PREREG] | params |
| RANK0 | F9 trunk at LoRA rank 0 = 304,368,640 - 9 x 12,582,912 = 191,122,432 [D; = E020 summary trunk_rank0] | params |
| B_T | LoRA + untie parameters of the tied pairs beyond the shared matrices (tying.spec_trunk_params accounting) | params |
| rho_pm(c) | J_pm(c) / N_pm: PS-tie residual output energy of (pair p, matrix m) after keeping c = min(2r, k) components of D P^(1/2), over its mean application output energy N_pm (alloc.py notation) | dimensionless |
| Lambda(B_T) | min over rank maps with cost <= B_T of sum_pm rho_pm (exact multiple-choice knapsack, 36 items, gcd 2,048), DINOv2-L in48 statistics | dimensionless |
| N, N_u | MLP hidden units removed (all 24 blocks / only the untied blocks B0, B19..B23; 0-based block ids) | units (2,049 params each) |
| J_k | damped Schur residual of block k's removed set along its OBS path (score_obs increments; widthprune.obs_paths) | output^2 |
| E_k | fc2 output fluctuation energy tr(W Sigma W^T) of block k (obs_blocks.csv) | output^2 |
| D(N) | 0.8857 x sum_k J_k / E_k under the OBS global allocation (0.8857 = measured ridge-in-sample / OBS ratio at N = 40,680) | dimensionless |
| D_u(N_u) | same, allocation restricted to {B0, B19..B23} | dimensionless |
| lp_R(P) | predicted U lp of route R at trunk P | log-points |

Block indexing: 0-based B0..B23 throughout. F9 ties (B1,B2)..(B17,B18); B0 and B19..B23 stay untied (tying.py).
The E006 greedy order 19, 6, 5, 13, 22, 18, 21, 2 is in the same 0-based ids [D: dropping 18 changes only tap 4
(positions 5/11/17/23), which holds only for 0-based ids]. Hence 6, 5, 13, 18, 2 are F9-tied blocks; 19, 22, 21
are untied.

## 2. Exact parameter accounting

* ViT-L block = 12,598,272 = 12,582,912 matrix weights + 9,216 biases + 4,096 norm + 2,048 LayerScale [M: harness backbone_report].
* Tying one pair removes one copy of the four matrices: 12,582,912 [D]. F9 rank 0: 191,122,432 [D, matches E020].
* LoRA at rank r on (p, m): 2r(out + in) (r <= r*: qkv 384, proj 256, fc1/fc2 409); untie: out x in [M: alloc.py].
* One MLP unit = fc1 row + fc1 bias + fc2 column = 2,049; ridge compensation edits kept fc2 columns and fc2 bias, 0 extra params [M: widthprune.py].
* Depth drop of one block: 12,598,272.

| row | construction | trunk | total | vs MoGe-2 L (330,901,544) |
|---|---|---|---|---|
| cap | VOD-PREREG | 221,021,839 | 248,176,158 | -25.00% |
| H200 | F9 PS + wf map at B_T = 34,316,288 (4 proj unties: 11-12, 13-14, 15-16, 17-18) + W-ridge on {B0,B19..B23}, N_u = 12,416 (keeps 512/2999/2658/2574/2084/1333) | 191,122,432 + 34,316,288 - 25,440,384 = 199,998,336 | 227,152,655 | -31.35% |
| T200 | F9 PS + wf map at B = 8,876,032 (0 unties) | 199,998,464 | 227,152,783 | -31.35% |
| W200 | W-ridge OBS-global, N = 50,952 (keep mean 1,973; min 512 at B0; max 2,791) | 304,368,640 - 104,400,648 = 199,967,992 | 227,122,311 | -31.36% |
| H180 | F9 PS + wf at B_T = 26,120,192 (2 unties) + N_u = 18,176 (keeps 512/1631/1393/1265/1001/598) | 180,000,000 | 207,154,319 | -37.40% |
| Wu6 (premise) | teacher + W-ridge on {B0,B19..B23} only, N_u = 12,416 | 278,928,256 | 306,082,575 | -7.50% |
| F9 + drop B19 | rank-0 F9 minus one block | 178,524,160 | - | - |
| T24 rank 0 | 11 pairs on B1..B22 | 165,956,608 | - | - |
| H floor | F9 rank 0, untied MLPs at keep 512 (6 x 3,584 units) | 147,060,736 | - | - |

[All D, from configs.py / arithmetic.] Below 191.12M the F9 tie route alone is infeasible; below 147.06M the
F9 + untied-width hybrid is infeasible (140M needs drops, deeper sharing, or width on tied MLPs).

## 3. Calibration set

| row (trunk ~221.0M) | local distortion | U lp [M] (LB, UB) | oracle lp [M] | tap rel_mean / cls4 cos |
|---|---|---|---|---|
| T-meanC F9 r101 | Lambda 1.5558 [D: meanC spectra] | +37.79 (28.59, 47.11) | +35.12 | - |
| T-ps r101 | Lambda 0.8291 [D] | +17.96 (12.82, 23.09) | +24.52 | - |
| T-ps+wf | Lambda 0.5947 [D; = E020 optimum] | +6.18 (0.49, 11.44) | +14.08 | 0.0809 / 0.9935 [M: E017 u0, MoGe, 104 train frames] |
| W2401 flap-uniform+bc | D_bc 1.8978 [D: ridge_blocks insample_ref / E_k] | +70.19 (53.19, 87.74) | +46.29 | 0.1199 / 0.859 [M: E014 plans.csv] |
| W-ridge obs-global | D 0.4560 (val 0.6267) [D] | +13.79 (4.79, 23.67) | +9.21 | 0.0286 / 0.952 [M: E018 plans.csv] |

U lp sources: E018 ladder report / results.csv. Paired [M]: ridge vs bc -56.40 (-69.11, -42.28); ps vs meanC
-19.83 (-27.53, -12.29); ps+wf vs ps -11.79 (-17.53, -6.99); ps+wf vs W-ridge -7.62 (-16.74, +1.24).

Checks on the currencies (all [D]):
1. My exact DP over spectra.json reproduces E020: Lambda = 0.59468 at 220,908,544 with the identical rank map
   (rank_map.json), and uniform r101 = 0.8291 (ps), 1.5558 (meanC).
2. DINOv2-L -> MoGe transfer of Lambda: the E018 tie_log J values (MoGe statistics) give sum J / N_DINO = 1.061 (ps)
   and 0.786 (ps+wf): ratio to the DINOv2-L values 1.28 and 1.32; per item J_total(MoGe)/J_total(DINO) median 1.25
   (0.97-1.75). A constant factor, absorbed by the link.
3. W local -> tap: across the six MoGe W plans at keep 2401 (4 ridge + 2 bc, two allocations, two criteria)
   tap rel_mean / D = 0.0626, 0.0598, 0.0640, 0.0557, 0.0632, 0.0596 (mean 0.061, CV ~5%): D is a near-sufficient
   statistic for W tap error regardless of compensation. Across budgets (DINOv2-L flap-uniform+bc, E010/E015 keeps
   2401/2048/1536/1024; D_flapdiag 2.05/2.96/4.75/7.39 vs tap rel_mean 0.160/0.237/0.398/0.654 [M]):
   log tap = 1.096 log D - 2.62.
4. Tap rel is NOT a cross-route currency: T-ps+wf has 2.8x W-ridge's tap rel_mean but less than half its U lp
   (its cls4 cos 0.9935 vs 0.952). Every link below is therefore route-specific.
5. OBS global reconstruction from score_obs (path order = ascending increment) reproduces E018's per-block keeps
   within +-2 units; ridge-in-sample / OBS residual = 0.8857 (E_k-normalised; per block 0.28 (B0) to 0.96).

## 4. Distortion curves (rates)

T-route, F9 PS + water-filled ranks, Lambda(B_T) [D, t_curve_fine.csv]:

| trunk | 191.12M | 195.0M | 200.0M | 205.0M | 210.0M | 215.0M | 220.91M | 225.7M (B 34.3M) | 240M (B 49M) |
|---|---|---|---|---|---|---|---|---|---|
| Lambda | 3.186 | 2.015 | 1.459 | 1.138 | 0.917 | 0.749 | 0.595 | 0.500 | 0.28 |

Uniform-rank reference (ps): r16 2.209, r32 1.751, r64 1.203, r101 0.829. Slope -dLambda/dB [D]: 0.115/M at
B in [3.5, 8.9]M, 0.026/M at [23.9, 29.8]M, 0.019/M at [33, 35.8]M. Lambda = 1.556 (the meanC calibration row) is
reached at B = 7.74M, i.e. trunk 198.86M: F9 T-route predictions are Lambda-interpolations only for P >= 198.9M.

W-route, OBS-global + ridge (all 24 blocks), D(N) [D, w_route.json]:

| trunk | 221.0 | 210.0 | 200.0 | 190.0 | 180.0 | 170.0 | 160.0 | 150.0 | 140.0 M |
|---|---|---|---|---|---|---|---|---|---|
| D | 0.456 | 0.638 | 0.843 | 1.090 | 1.392 | 1.762 | 2.220 | 2.801 | 3.569 |
| keep mean / min | 2401/512 | 2177 | 1974 | 1770 | 1567 | 1364 | 1160 | 957 | 754/512 (3 blocks at floor) |

D = D_bc (1.898, the bc calibration row) at N = 67,139 (trunk 166.8M) in-sample; in held-out (val) terms
(D_val = 1.217 D_obs vs D_bc,val 1.790) at trunk 182.8M.

Untied-only width, D_u(N_u) [D]: B0 alone to the floor (7.34M params) costs D_u = 0.0091; N_u = 4,000 / 8,000 /
12,416 / 16,000 / 20,000 / 21,504 (8.2 / 16.4 / 25.4 / 32.8 / 41.0 / 44.1M params) gives D_u = 0.007 / 0.030 / 0.084 /
0.186 / 0.494 / 0.786. In W-ridge at 221M these six blocks already carry 30% of D (B0 at 512, B23 at 1026) [D].

## 5. Links (distortion -> U lp)

W link (two calibration rows, construction-independent by check 3):
  lp_W(D) = 13.79 (D / 0.4560)^beta_W,  beta_W = ln(70.19/13.79) / ln(1.8978/0.4560) = 1.141 [D, in-sample D];
  with held-out D: beta_W = ln(70.19/13.79)/ln(1.7902/0.6267) = 1.550 [D]; linear links (beta 1) through either
  anchor bracket the same data. Prediction band = {beta 1 (both anchors), 1.141, 1.550}; central = 1.141.
  The same construction on oracle AbsRel gives beta = 1.132 (46.29 vs 9.21) [D]: shape and scale scale alike in W.

T link (three rows at equal bytes, different constructions):
  local exponents [D]: ps+wf -> ps 3.211; ps -> meanC 1.182; ps+wf -> meanC 1.883.
  (a) "curve": lp depends on Lambda only (log-log piecewise through the 3 rows; power 1.883 beyond the ends);
  (b) "pow1.88": lp = 6.18 (Lambda/0.5947)^1.883;
  (c) "pow1.18": lp = 6.18 (Lambda/0.5947)^1.182 (the water-filling "allocation bonus" persists multiplicatively:
      at 221M ps+wf sits 0.51x below the ps-meanC line).
  Central = geometric mean of (a) and (c); band = min/max of (a)-(c). Physical constraint lp(0) = 0 is respected.

Why the exponents exceed 1 (hypothesis, not measured): a zero-mean depth perturbation raises AbsRel only at
second order when small, which would give exponents <= 1 in an energy; the measured > 1 is consistent with the
super-additive compounding of block errors through depth already recorded in alloc.py.

## 6. Hybrid H: T on B1..B18 + W-ridge on {B0, B19..B23}

Budget identity: P = RANK0 + B_T - 2,049 N_u, 0 <= N_u <= 21,504.
Prediction: lp_H(P) = min over (B_T, N_u) of C(lp_T(Lambda(B_T)), lp_W(D_u(N_u))), with C = additive or the
l_(1/b) combination (lt^(1/b) + lw^(1/b))^b, b in {1.14, 1.5, 1.88} (b models compounding; additive is the
first-order limit). Grid optimum on N_u (step 64) [P, predict.log].

Optimality (additive C): equal marginal cost per parameter,
  lp_T'(Lambda) |dLambda/dB_T| = lp_W'(D_u) (dD_u/dN_u) / 2049.

Worked example at P = 200,000,000:
* T part: B_T = 34,316,288 -> Lambda = 0.4998 [D]. lp_T = 6.18 (0.4998/0.5947)^1.883 = 6.18 x exp(1.883 x -0.1739)
  = 4.46 lp [P]. Marginal: lp_T' = 1.883 x 4.46 / 0.4998 = 16.8 lp per unit Lambda; x 0.0192 per M = 0.32 lp/M.
* W part: N_u = 12,416 (25,440,384 params) -> D_u = 0.0844 [D]. lp_W = 13.79 (0.0844/0.4560)^1.141
  = 13.79 x exp(1.141 x -1.687) = 2.01 lp [P]. Marginal: 1.141 x 2.01 / 0.0844 = 27.2 lp per unit D; x 0.00912 per M
  = 0.25 lp/M. The two marginals are within 25% (grid optimum).
* Combined: additive 6.5; b = 1.5: (4.46^0.667 + 2.01^0.667)^1.5 = 8.9; b = 1.88: 11.5 [P].
* Contrast at the same bytes: T200 marginal = 1.182 x 35.0/1.459 x 0.115 = 3.3 lp/M; W200 marginal = 1.141 x
  27.8/0.843 x 0.0225 = 0.85 lp/M [D from the curves]. H operates at a 3-10x lower marginal cost: that is the
  rate-distortion reason it is predicted to win.
* T-item example (pair 17-18 fc1, out 4096, in 1024): N = 2,337.4, rho(0) = 0.2332, rho(r101) = 0.0686 at
  1,034,240 params, rho(r206) = 0.0300 at 2,109,440 [D]: 0.0359 per M, above the 0.026/M knapsack multiplier at
  T2's bytes, which is why water-filling raised it to r206.

Oracle (shape) readout, same machinery [P]: at 200M H 12-16, W200 18.5, T200 23-34 lp. H's U advantage over W is
mostly a scale (CLS / scale-head) advantage; a head re-fit (E021) could narrow H vs W to a few lp.

## 7. Depth drop (E006, DINOv2-L, 48 frames, tap 'ln' norm; probe-side only)

[M: E006a greedy.csv] cumulative greedy path (0-based): drop 19 -> rel_mean 0.050 (cls4 0.797); +6 0.117; +5 0.178;
+13 0.258; +22 0.358 (cls4 0.32); +18 0.433; +21 0.502 (cls4 -0.03); +2 0.618. Single drops of the late untied blocks:
B19 0.050 / cls4 0.80, B22 0.110 / 0.49, B21 0.154 / 0.17, B20 0.130 / 0.33.

Per parameter [D]: B19's drop costs 0.0040 tap rel per M (0.0030 after the measured DINO->MoGe tap factor 0.75 =
0.1199/0.1603), versus ~0.0006 per M (0.061 x 0.0091) for untied-block width at N_u ~ 12k and ~0.0001 per M for
B0 width: width on the same blocks is 5-40x cheaper in tap error, and drops collapse cls4 (the scale head's only
input), which the U readout punishes. W-bc on DINOv2-L at -83M has tap 0.160 vs ~0.47 for 6-7 drops at -76/-88M:
drops are ~3x worse than bc-width, ~12x worse than ridge-width at equal bytes.
Bridged lp for one drop (B19) through the W tap link: ~19 lp [P, UNSAFE: tap rel is not a cross-route currency
(check 4) and the cls4 collapse is not in the W calibration; likely an underestimate]. F9 + drop B19 at 180M:
>= 55 lp [P, UNSAFE]. Conclusion: zero-shot depth drops are dominated at every budget here; they cut compute,
not parameter memory, which the owner ranks first. A "drop + closed-form linear replacement" (ridge map per dropped
block, ~1.05M params) is the only depth variant worth a later hypothesis (idea only, not modelled).

## 8. Predictions (U raw AbsRel lp vs L, zero-shot) [P unless marked]

| trunk (total, vs L) | T-ps+wf (F9; T24 proxy below) | W-ridge (global) | Hybrid H | drop |
|---|---|---|---|---|
| 221.02M (248.18M, -25.0%) | +6.18 [M] (0.49, 11.44) | +13.79 [M] (4.79, 23.67) | +3.9 (2.4-5.5); B_T ~44-49M, N_u ~7-9k | n/a |
| 200M (227.15M, -31.4%) | +25 (18-35); Lambda 1.459, interpolation | +28 (25-36); D 0.843, interpolation | **+9.1 (6.4-11.7)** | dominated |
| 180M (207.15M, -37.4%) | F9 infeasible; T24 proxy +36 (23-61) UNSAFE | +49 (42-78); interp in-sample, edge held-out | +22 (14-34) | >= 55 UNSAFE |
| 160M (187.15M, -43.4%) | F9/T24 infeasible; T22 no data, > 60 UNSAFE | +84 (67-161) UNSAFE (mild in-sample extrapolation, beyond held-out) | +52 (30-83) UNSAFE (untied blocks near floor) | - |
| 140M (167.15M, -49.5%) | infeasible without >= 4 drops or deeper sharing: no prediction | +144 (108-335) UNSAFE (keep mean 754, 3 blocks at floor) | infeasible (floor 147.06M) | - |

Reasoning chain for each cell: rate (Lambda, D or D_u from the on-disk statistics at that P) -> route link (section 5)
-> for H, the optimised split and combination (section 6). Ranges are link / combination model spread; they do NOT
include the anchors' own bootstrap uncertainty (T-ps+wf half-width ~5.5 lp, W-ridge ~9.5 lp). Paired contrasts
between routes at equal bytes share frames and are the registrable quantities.
Reference: ViT-B (104.7M) +13.7 [M]; H200 vs B predicted -4.6 (-7.3, -2.0); W200 and T200 predicted worse than B.
Central values: T = geometric mean of links (a) and (c); W = beta_W 1.141; H = b 1.5 combination with the T central
(geometric mean of the (a) and (c) optima). Ranges = min / max over every link and combination variant.

Predicted paired contrasts at 200M [P]: H200 - T200 = -16 (-29, -6); H200 - W200 = -19 (-30, -13);
H200 - T-ps+wf@221 = +2.9 (+0.2, +5.5). By-product at the cap: H221 - T-ps+wf@221 = -2.3 (-3.8, -0.7)
(too small to resolve with ~5 lp paired half-widths; descriptive only).

## 9. Where extrapolation is unsafe

1. T: Lambda > 1.556 (F9 trunk < 198.9M) is beyond every measured T row. Any T layout using pairs among B19..B22
   (T24, T22) has no input statistics (stats cover B1..B18); the T24 numbers copy pair 17-18's curves (x1.0, x1.5)
   and those blocks feed tap 23 and the CLS directly.
2. T link form: the three rows differ in construction; the allocation bonus (ps+wf 0.51x below the ps-meanC line)
   is the largest single uncertainty at 200M (central 25 vs 35 if absent).
3. W: D > 1.898 in-sample (trunk < 166.8M) or > 1.790 held-out (trunk < 182.8M) is beyond the bc row. The ridge /
   OBS ratio 0.886 and the in-sample vs held-out gap (1.37x at 221M) are assumed constant in N. At 140M the per-block
   floor (512) binds and the global greedy no longer chooses.
4. Hybrid: (i) additivity / compounding between T and W errors is unmeasured (b spread covers 6.4-11.7 at 200M);
   (ii) D_u weights late blocks like mid blocks, but W-ridge's scale deficit (U 13.79 vs oracle 9.21) and E006's cls4
   collapse say late blocks may cost more per unit D, and H concentrates its width cut there (B23 keep 1333); (iii)
   the W statistics for H must be collected through the tied trunk (sequential), not the teacher, or the ridge maps
   are fitted on shifted inputs; (iv) B_T > 29.8M extrapolates the T link toward Lambda -> 0 (bounded by lp >= 0).
5. Drop: any lp number (tap bridged across routes; cls4 effect missing).
6. Everything is zero-shot; E017 healing and E021 head re-fit can reorder routes (W's deficit is mostly scale).
   The model is single-cohort (dev_select, exposed families); no generalisation claim.

## 10. Mac cost estimate (M5 10-core, 34 GB; one MPS job at a time, after E017)

From measured timings [M]: E018 W-ridge plan 486 s, RSS 9.9 GB (24 blocks, 4 plans, float64 moments 6.4 GB);
harness eval rows 77-96 s each (+ ~100 s tie build); L/B controls 89/48 s; alloc waterfill 95 s, RSS 5.7 GB (CPU).
[D] estimates:
* E-S1: plan on 6 blocks (moments ~1.6 GB, OBS ~1.5 min) x 2 sets, ~4 min, <= 4 GB RSS; 2 eval rows + controls
  ~6 min; analysis ~2 min. Total ~12-15 min MPS. Disk: ridge npz ~60 MB per plan + row dumps (as E018).
* E-S2: 2 rank maps (CPU, ~3 min, 5.7 GB RSS each, sequential); W200 plan ~8 min, ~10 GB RSS; H200 build ~4 min
  (tie build, untied-block moments through the tied trunk, OBS/ridge on 6 blocks); 3 rows + controls + T-ps+wf@221
  rerun ~9 min; analysis ~2 min. Total ~30-40 min wall, peak ~10 GB RSS.
* E-S3: ~10 min.
Code features needed before E-S1/E-S2 (main agent; I made no edits): (a) `harness plan --blocks` (eligible blocks,
as widthprune already has); (b) harness eval composition: tied rank map on B1..B18 + W plan on {B0,B19..B23}, W
statistics collected sequentially through the tied trunk, count asserted = RANK0 + B_T - 2,049 N_u; (c) a VOD-PREREG
amendment registering the two new rank maps (alloc waterfill --budget 8876032 and 34316288, metric ps, eps 1e-4,
in48 statistics) and the rows below.

## 11. Registrable experiments

**E-S1 (untied-width premise; needs (a)).**
Hypothesis: width-pruning only the untied blocks is cheap in U, as D_u predicts.
Rows: Wu6 = teacher + W-ridge (OBS-global over {B0,B19..B23}, +ridge, eps by held-out split) at N_u = 12,416
(-25,440,384 params; keeps 512/2999/2658/2574/2084/1333); Wu5 = same N_u over {B0,B19..B22} (keeps
512/2291/1957/1849/1455; D_u 0.1426). Controls vitl, vitb. Same 48 stats / 48 fidelity train frames as E018.
Predictions [P]: Wu6 +2.0 (1.0-2.6); Wu5 +3.7 (2.3-4.3).
H-S1a: Wu6 raises U raw AbsRel by <= log 1.05 = 4.88 lp vs L: supported if UB <= 4.88, refuted if LB > 4.88, else
inconclusive. H-S1b (descriptive): paired lp(Wu6) - lp(Wu5), predicted -1.7 (link-consistent -1.8 to -1.3); a positive value
means D under-weights B23 (the scale-sensitive last block), which is exactly what this contrast tests.
Use: H-S1a supported -> run E-S2 with the block set H-S1b favours (Wu5's if lp(Wu6) - lp(Wu5) has LB > 0, i.e. B23 is
under-weighted by D); refuted -> the hybrid premise fails, drop H, and E-S2 compares T200 vs W200 only.

**E-S2 (route comparison at 200M; needs (a)-(c); after E-S1).**
Rows: H200, T200, W200 (section 2 accounting; all trunk <= 200,000,000, total -31.35%), controls vitl, vitb, and the
T-ps+wf@221 row re-run under the same code. Predictions [P]: H200 +9.1 (6.4-11.7), T200 +25 (18-35), W200 +28 (25-36).
H-S2a: lp(H200) - lp(T200) < 0, supported if paired UB < 0 (predicted -16 (-29, -6)).
H-S2b: lp(H200) - lp(W200) < 0, supported if paired UB < 0 (predicted -19 (-30, -13)).
H-S2c (descriptive non-inferiority): lp(H200) - lp(T-ps+wf@221) <= 4.88, read as UB <= 4.88 (predicted +2.9).
Model check (descriptive): each row inside its predicted range; residuals refit (beta_W, T-link form, b).
Use: H-S2a and H-S2b supported -> H is the SMALL compressor; heal H200 under the E017 protocol and read H180 (E-S3);
only H-S2a refuted -> the T link's allocation bonus is larger than modelled, refit before any 180M read; H-S2b refuted
-> T/W compounding defeats additivity at 200M: keep the better pure route from this read and stop H.

**E-S3 (conditional on E-S2 Use = proceed).**
Row: H180 (B_T 26,120,192, 2 unties; N_u 18,176; trunk 180,000,000; total -37.40%), zero-shot then healed.
Prediction [P]: zero-shot +22 (14-34); H180 - H200 = +13 (+7, +23). Descriptive; first registered read only after
healing (Use: decide whether 180M can approach ViT-B parity after training; 160M/140M are not tested zero-shot).

Recommended order: E-S1 (cheapest, decides the hybrid premise) -> E-S2 at 200M (interpolation regime for both pure
routes, -31.35% total) -> E-S3 at 180M. Do not register zero-shot reads at 160M or 140M: every route is predicted
> +30 lp there and the model is extrapolating.
