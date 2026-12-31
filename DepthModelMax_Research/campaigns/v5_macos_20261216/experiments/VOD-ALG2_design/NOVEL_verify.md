# NOVEL line: adversarial verification of NOVEL_derive.md

Verifier, 2026-12-25. Labels: MEASURED (source given), DERIVED (arithmetic on measured or exact quantities),
PREDICTED (forecast). Verdicts: CONFIRMED, WRONG (with the correction), UNSUPPORTED.

What I ran (CPU only, float64, OMP_NUM_THREADS=2, shared env; no MPS, no downloads, no git, no repository writes; repository
code imported read-only only for the I3 alignment maps). Scripts and outputs are in
`/private/tmp/claude-502/s/825626827942/scratchpad/alg2/nverify/`:
- `v1_synthetic.py` -> `v1_out.json`: loop closed forms on random instances, AR(1) bank theory, accounting, FLOPs,
  calibration arithmetic.
- `v2_loop_recheck.py` -> `v2_out_proj_qkv.json`, `v2_out_fc1.json`, `v2_fc2.log`: my own re-evaluation of the
  loop(1-6) refit (L6R) from the saved W_s (own ridge, eigh, SVD truncation and J), in48 and ho48. Also a forward-pass
  check that the chain alignment preserves the function, and one extra exact BCD step (a convergence check).
- `v3_dual.py` -> `v3_out.json`: Lagrangian-dual lower bounds for every knapsack, without the repository solver.
- `v4_basis_lambda.py` -> `v4_out.json`: shared-basis Lagrangian at 9 prices from 1e-9 to 1e-6 per parameter.

Peak RSS 2.08 GB (fc2 re-check, watchdog at 2.9 GB). Every script finished in under 3 min. No GT and no dev_select
frame was read.

## 1. Summary of verdicts

| # | claim (derive.md) | verdict | evidence / correction |
|---|---|---|---|
| 1 | E, B, pi, S, F, Lambda_max; all rows trunk 220,908,544 | CONFIRMED | v1 accounting: E 2,010,112, B 12,598,272, pi 15,360, S 12,582,912, F 77,876,224; F+9S+29,786,112 = F+8S+42,369,024 = F+7S+54,951,936 = 220,908,544; Lambda_max 29,899,407 / 42,482,319 / 55,065,231; matches tying.spec_trunk_params formula (read) |
| 2 | model 248,062,863 = -25.03% | CONFIRMED | DERIVED |
| 3 | loop(1-6) LoRA 15,372,288, total 27,955,200, freed 12,193,792; loop(1-4) 3,909,632, freed 9,437,184 | CONFIRMED | rank sums 899/548/1191/873 and 206/132/321/225 recomputed from s7_layouts.json |
| 4 | exact DP, slack 0 (loops and pairs) | CONFIRMED | s7 cost = budget, exact=True; my dual bounds equal the DP values to <= 1e-7 (L6R 0.398840896 both; L4aR 0.4523119 vs 0.4523120; L6 0.4786447 vs 0.4786447) |
| 4b | "every water-filling result is an exact knapsack DP" | WRONG (minor) | s4 sparse+lowrank DP has exact=false: column costs q(o+1) are not multiples of the 1024 granularity and are rounded up. 0.5693 is feasible and conservative, not the exact optimum. s5c chooses its configuration by a Lagrangian scan, then runs an exact DP |
| 5 | Phi_in(T-ps+wf) 0.5947 reproduces E020 | CONFIRMED | E020 summary objective.optimum 0.5946829 = s7 F9 0.59468 |
| 6 | Phi_ho(T-ps+wf) 0.7757 | CONFIRMED | s8_F9.json 0.77565 (rebuilt with lean_pair; in-sample unridged 0.59175) |
| 7 | calibration Phi rows: meanC 1.5558/1.6921, ps 0.8275/1.0917, psc 0.8252/1.0897 | CONFIRMED | recomputed from psgate.csv / spectra N. These are unridged J, while 0.5947 is ridged (unridged 0.5918): kappa2 moves 35.7 -> 35.2, which is negligible |
| 8 | Phi*(Lambda) price table | CONFIRMED | s1_marginal.json; my dual LB matches every row to <= 5e-7 |
| 9 | lambda* ~ 0.0223 per M | CONFIRMED | forward difference 0.0223; dual multiplier at B0 0.0228 (v3) |
| 10 | freed sets worth -0.228, -0.148, -0.108 | CONFIRMED | DERIVED from s1 |
| 11 | exchange criterion "exact, since the DP is exact" | WRONG (minor) | The criterion is approximate: in a loop layout the freed bytes cannot go to pairs 1-6, but Phi*(Lambda) includes those pairs. The joint DP (s7) is the exact judgment, and it was run. Realised -0.216 vs secant -0.221 |
| 12 | W_s closed form, J(Delta), K=2 -> PS metric P = Ca(Ca+Cb)^-1 Cb, equal-metric form | CONFIRMED | v1: gradient 5e-16; J = tr(F P F^T) to 1e-15; equal-metric identity exact |
| 13 | Delta_u = trunc_r((W_u - W_s)S_u)S_u^-1 (both code branches, incl. left projection for fc2) | CONFIRMED | code read; my independent SVD gives the s3 curve tails to <= 3e-10 relative, every block, all four matrices |
| 14 | BCD never increases J | CONFIRMED | v1 K=2 and K=6 traces monotone; each step is an exact minimiser |
| 15 | PS split init is the K=2 optimum and a fixed point; reproduces E020 to 1e-9 | CONFIRMED | v1: split J = tail_2r exactly. This holds only because the first sweep is Jacobi, as in s3: with a Gauss-Seidel first sweep my run drifted 0.8% above the optimum. Real data: s3_val12*_split vs spectra tails, relative error <= 2.1e-9 |
| 16 | mean init stalls 6-42% above | CONFIRMED (narrow) | pair (1,2), r=16: +42.5/+14.0/+15.5/+6.0% (qkv/proj/fc1/fc2). Measured for one pair at one rank; on random synthetic pairs the median excess was 1.5e-4 and the max 7.4%, so the stall depends on the data |
| 17 | refit "is monotone" | WRONG (as a guarantee) | s3 restarts BCD from the PS split of the central pair at the new ranks; it is not warm-started from the previous W_s, so nothing guarantees monotonicity. The measured fall 0.2035 -> 0.1270 is real. Fix: warm-start |
| 18 | loop curves are achievable upper bounds; "a better solver could lower them" | CONFIRMED | One extra exact W_s+Delta step on L6R lowers J by 0.9% (qkv), 2.3% (proj), 2.6% (fc1) (v2). BCD is not converged after 12 sweeps, so loops are mildly under-credited |
| 19 | L6R Phi_in 0.3988 (-32.9%); loop part 0.12697 | CONFIRMED | independent recomputation of the loop part from the saved W_s: 0.020644 + 0.010831 + 0.025432 + 0.070062 = 0.126970 |
| 20 | L6R Phi_ho 0.5106 (-34.2%) | CONFIRMED | s8_L6R.json 0.51059; my held-out loop part 0.16068 = s8 to <= 6e-10 |
| 21 | L4aR 0.4523 / 0.5829 (-23.9% / -24.9%) | CONFIRMED | s7/s8 files, arithmetic; not re-evaluated independently |
| 22 | loop +0.021 in blocks 1-6; freed bytes -0.216 in 7-18 | CONFIRMED | 0.12697 - 0.10640; 0.48827 - 0.27187 |
| 23 | per-block: 1-6 0.104 -> 0.126 (ho 0.137 -> 0.161); 7-18 0.488 -> 0.271 (ho 0.639 -> 0.350) | CONFIRMED, framing incomplete | "Blocks 3-6 almost unchanged" is true, but blocks 1 and 2 roughly double: 0.0052 -> 0.0102 and 0.0081 -> 0.0169 (ho 0.0072 -> 0.0137, 0.0125 -> 0.0241). These have the deepest propagation and sit upstream of MoGe-2's first tap (residual after 0-based block 5; harness.py). Phi of blocks 1-5 rises +29% in-sample and +23% held-out |
| 24 | triples -16.5%, quads -11.9%, no-refit loops -19.5/-20.9% "dominated" | CONFIRMED (with caveat) | Matched no-refit comparison: quads are dominated; triples lose to L4a at the same n_s=8. T3/L4ab were never refit. Fixed-W_s curves from a uniform-rank BCD pin ranks at >= r_t (T3: ranks 32 everywhere), so no-refit rows are pessimistic |
| 25 | 3-cycles -4.2% / +0.3% | CONFIRMED | arithmetic; own Nbar weights (stated) |
| 26 | rank-0 rho 1-2 0.0355, 3-4 0.0569, 5-6 0.1592 | WRONG (minor) | 0.0352, 0.0568, 0.1592 (waterfill.csv rho0 = spectra); sums 0.251 and distance-3 0.186 are right |
| 27 | bank: J S + 72 J parameters | CONFIRMED | |
| 28 | AR(1): best half-subspace residual "~0.33", gain 5-10% | WRONG (minor) | closed form (pi - 2 arctan((1+rho)/(1-rho)))/pi = 0.3145 at rho=0.3 (finite n=18: 0.319); gain about 9-10%. AR(1) under-predicts proj (rho 0.115 -> 3.5% vs measured 8.3%), so "as the theory says" is only qualitative |
| 29 | measured bank correlations, PCA-9 vs pair-mean residuals | CONFIRMED | s5a_bank_gram.json; gains 12.5/8.3/8.8/1.8% |
| 30 | shared-basis capture ratios | CONFIRMED | Nbar-weighted aggregates reproduce the quoted values (qkv in-side k=512 is 0.92, not 0.93). Per-pair medians are lower (e.g. proj out-side k=32: 0.21) |
| 31 | shared LoRA basis never chosen "at any price" | CONFIRMED for the tested construction; UNSUPPORTED as a general rejection | My scan finds k_s=0 at every price from 1e-9 to 1e-6 per parameter (v4). But U = top eigenvectors of sum X_p X_p^T is optimal only with zero private components. A residual-aware basis (fit after each pair's private top-c) was never tried, and the derivation's own explanation points at exactly this gap |
| 32 | (c) 2,099,200 per borrower, 48.3M total, 83.35M needed; <= 3.4M of 6.72M qkv LoRA, <= 0.075 Phi | CONFIRMED | 6,717,440; 3,358,720 x 0.0223 = 0.075 |
| 33 | (c) compute saving 2N^2 d = 2.95 GFLOP (~8%) | WRONG | Attention-map sharing also drops the q,k projections (4 N d^2 = 5.03 GFLOP), so the saving is 7.98 of 36.1 GFLOP = 22% per borrower. KV sharing saves 14%. The bytes verdict is unaffected |
| 34 | (c) error not measurable from second moments | CONFIRMED | |
| 35 | (d)+(e) Phi 0.5693 (-4.3%), 16/36 column hybrids, no rows; medians 1.14/1.11/1.01/0.97 | CONFIRMED (feasible, not exact; see 4b) | s4_mckp_sparse.json |
| 36 | kappa 31.4 / 35.7; per unit Phi 27 / 51 | CONFIRMED | v1 calibration |
| 37 | kappa x Delta ln Phi_in: L6 -12.5..-14.3, L4 -8.6..-9.8; sparse -1.4..-1.6 lp | CONFIRMED (arithmetic) | With held-out Phi: L6 -13.1..-14.9 (kappa_in), so the direction does not depend on in-sample fitting |
| 38 | point predictions T-L6 -6 lp (80% -11..+2), T-L4 -5, P(UB<0) 0.5-0.6 | UNSUPPORTED (judgment, not derived) | see section 3 |
| 39 | no GT/dev in statistics or construction | CONFIRMED | see section 4 |
| 40 | RSS breach 5.28 / 3.42 GB, later runs <= 2.92 GB | CONFIRMED, incomplete | Logs confirm. Not reported: first attempts of s8_L4aR and s5c exited 1, and s5b_fc2 exited 143 (terminated) before reruns succeeded (out/s4_status.txt). About 0.6 GB of *_Ws.pt remains in out/ |
| 41 | runtimes K=4 3.3-3.9 min, K=6 3.6-7.9 min | CONFIRMED (+-0.2 min) | s3 json: 3.4-4.0 and 3.6-8.1 min |
| 42 | harness MPS timings, E-NOV1/E-NOV2 cost estimates | UNSUPPORTED (not checked) | outside the CPU scope |

## 2. Independent checks that matter most

1. **Function preservation (MEASURED v2).** The chain I3 alignment preserves blocks 2 and 6 to 3e-15 / 8e-15 max-abs
   on random tokens, while the weights themselves change by up to 0.30. The loop frame is legitimate.
2. **Loop objective reproduced (MEASURED v2).** My own code, which re-derives every Delta_u from the saved W_s, gives the
   L6R loop part 0.126970 in-sample and 0.16068 held-out. It agrees with s3 curves and s8 rows per block to <= 6e-10.
3. **DP optimality (MEASURED v3).** Lagrangian duals that do not use alloc.solve_mckp match every F9 price-table entry
   and the L6R / L4aR / L6 optima to <= 5e-7. The headline -32.9% is the true optimum of the stated item set.
4. **Held-out degradation is not loop-specific (DERIVED from s8 rows).** ho/in ratios: F9 1.311, L6R 1.284, L4aR 1.296.
   proj overfits in every layout (early proj ho/in 5.8 in F9, 3.6 in L6R), so it is not a loop artefact.

## 3. Attack on the predictions

- **Not circular.** T-L6 and T-L4 are not among the calibration rows (meanC, ps, ps+wf). But the slope rests on 3 points
  and 2 parameters, all F9 pairwise ties. Leave-one-out: kappa1 predicts ps -> ps+wf at -10.4 lp (measured -11.79);
  kappa2 predicts meanC -> ps at -22.5 (measured -19.83). The rows fit a line in ln Phi well (slope 32.7, intercept 23.6,
  residuals <= 0.6 lp). Extrapolated, that line puts T-L6 at -6.5 lp vs L, i.e. better than the uncompressed teacher.
  It cannot hold there; the derivation says so.
- **The -6 lp point is a discount, not a derivation.** It halves the -12.5..-14.3 extrapolation for three named effects
  (saturation, DINOv2 -> MoGe-2 transfer, no propagation), none of them quantified. The 80% interval -11..+2 comes from
  no error model. P(UB<0) 0.5-0.6 is internally consistent: a N(-6, 5) prior plus sampling SD about 3.75 (from the
  E018 CI width) gives about 0.58. Treat all of these as priors.
- **Evidence for the sign (DERIVED, waterfill.csv rho_uniform vs rho).** E020's validated reallocation raised
  early-pair Phi by x6.9 / x3.4 / x1.7 (pairs 1-2 / 3-4 / 5-6). Late pairs fell to x0.5-0.8, and the real metric improved
  by -11.79 lp. L6R is the same kind of move and smaller on the early side: +0.021 vs +0.061 Phi in blocks 1-6, against
  -0.216 vs -0.295 late. This supports the sign, not the size.
- **Risks not in the derivation.**
  - (i) The loop region contains MoGe-2's first tap (block 5). The error upstream of that tap rises 23-29% (row 23),
    and the tapped features go straight to the neck.
  - (ii) Error doubles in blocks 1-2, which have the longest propagation path. E020 never tested that magnitude:
    blocks 1-2 reach Phi 0.027, which is x13 the uniform-r101 level.
  - (iii) Compute: LoRA MACs per token are 27.69M for T-ps+wf (9.2% of the 302M trunk linear MACs) and 49.71M for T-L6
    (16.5%), so about +7 pp trunk compute (DERIVED). The owner ranks compute second.
  - (iv) The layout has only been checked on DINOv2-L statistics. Whether MoGe-2 trunk blocks 1-6 are equally
    near-duplicate in the PS metric is unmeasured.

## 4. Leakage audit

- in48 and ho48 are role 'train', buckets 0-79; ho48 excludes the in48 frames
  (VOD-E020_alloc_stats_*/summary.json, config.json).
- NOVEL scripts read only DINOv2-L weights, these statistics, E020 spectra and their own outputs; grep finds no dev,
  GT or manifest path.
- E-NOV1 would build from the harness's train STATISTICS frames (harness.py docstring: role train, buckets 0-79).
  dev_select is used only for the registered readout.
- Caveat: dev_select (104 frames, 26 groups) has already been read for E014/E016/E018/E017 rows. Switching the tied arm
  on it is allowed development ranking, but adaptive reuse inflates optimism. Any parity claim needs the confirmation
  cohort.

## 5. Bottom line

- **Loop(1-6) KEEP: supported on the local objective.** Three independent checks agree: the loop part recomputed from
  the saved weights, the DP optimality certificate, and the held-out frames (-34.2%). The estimate is, if anything,
  conservative (BCD not converged, refit not warm-started).
- **Rejections of (a), (c) and the add-on status of (d)+(e): stand.** The shared-basis rejection is narrower than
  stated (one construction).
- **Real-metric prediction: an unverified prior.** The size of -6 lp is unsupported; E-NOV1 is the right test.
  Record Phi_in/Phi_ho of the MoGe-trunk rows as the first calibration point across a structural change.
- **Corrections, all minor.** None changes a verdict:
  - DP exactness for s4 (row 4b).
  - "Exact" exchange criterion (row 11).
  - Refit monotonicity (row 17).
  - rho0 values (row 26).
  - AR(1) value 0.31 (row 28).
  - Attention-sharing compute 22% (row 33).
  - Unreported failed attempts (row 40).
