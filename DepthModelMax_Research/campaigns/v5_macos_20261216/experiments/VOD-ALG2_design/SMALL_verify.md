# SMALL_verify: adversarial check of SMALL_derive.md (VO-Depth Mac campaign, 2026-12-25)

Status: unregistered verification. Labels: **[M]** MEASURED (source given), **[D]** DERIVED (CPU computation on on-disk
files), **[P]** PREDICTED. lp = 100 ln(U raw AbsRel ratio vs the unpruned MoGe-2 ViT-L teacher), common mask, dev_select
104 frames / 26 groups, exposed families (ARKitScenes, Argoverse2, Taskonomy), zero-shot, diagnostic only.

My scripts and outputs: `/private/tmp/claude-502/s/825626827942/scratchpad/alg2/small_verify/`
(v1_t_route.py, v2_w_route.py, v3_transfer.py, v3b_rank0_factor.py, v4_predict.py, v5_late_block.py, v6_power.py
with their .log/.json/.csv). CPU only, OMP_NUM_THREADS=2, peak RSS <= 260 MB, longest script 82 s. No code edits,
no git, no MPS, no downloads. V1 and V4 use the campaign's own `alloc.item_options` / `alloc.solve_mckp`, imported
read-only, not SMALL's dp_simple. V2 uses my own merge code plus the exact E018 keep masks from plan.npz. Ignore
v6_power_raw.log: it uses the per-image mean statistic, which does not reproduce the report.

## 0. Verdict

The arithmetic, parameter accounting, rates and every quoted measurement reproduce exactly. I re-implemented the
prediction table independently and got the same numbers. The faults are in labelling and in how wide the bands are,
not in the numbers:

1. The hybrid bands are too narrow. They use only W beta 1.141, while the W-only bands use beta 1, 1.141 and
   held-out D. Both parts of the hybrid are extrapolated toward small distortion with convex power laws, against
   the derive's own small-perturbation argument (exponent <= 1). Neither hybrid cell carries an UNSAFE or
   extrapolation flag.
2. One measured source is mislabelled. The E017 u0 tap numbers come from 104 dev_select probe frames, not train
   frames.
3. One statement is wrong: "drops cut compute, not parameter memory".
4. Late-block weighting has measurable support: CLS infidelity per unit D varies 3x with the late-block share.
5. E-S1 is underpowered at its own threshold, and its Use rule has no branch for an inconclusive result.

No GT or dev leakage was found in any proposed statistic, selection or initialisation.

## 1. Claim-by-claim

| # | claim (SMALL) | verdict | evidence / correction |
|---|---|---|---|
| 1 | Exact DP reproduces E020: Lambda 0.5947 at 220,908,544, identical rank map | CONFIRMED [D] | v1: alloc.solve_mckp gives Lambda 0.59468 at cost 29,786,112, rank map identical to E020 rank_map.json; E020 summary objective.optimum 0.594683 [M] |
| 2 | Lambda(F9 ps+wf): 3.186 at rank 0, 2.015 at 195M, 1.459 at 200M, 1.138 at 205M, 0.917 at 210M, 0.749 at 215M | CONFIRMED [D] | v1: 3.1858 / 2.0149 / 1.4589 / 1.1375 / 0.9166 / 0.7490 |
| 3 | Uniform r101: 0.8291 (ps), 1.5558 (meanC); r16..r64 ps 2.209/1.751/1.203 | CONFIRMED [D] | v1; E020 summary objective.uniform 0.82908 [M] |
| 4 | Lambda reaches 1.556 at B 7.74M (trunk 198.86M) | CONFIRMED [D] | v1: B ~7,741,044, trunk 198,863,476 |
| 5 | Slopes 0.115 / 0.026 / 0.019 per M | CONFIRMED [D] | v1: 0.1149 / 0.0261 / 0.0192 |
| 6 | H200 T map: B_T 34,316,288, Lambda 0.4998, 4 proj unties (11-12, 13-14, 15-16, 17-18); H180 B_T 26,120,192, 2 unties | CONFIRMED [D] | v1 |
| 7 | Section 4 header "225.7M (B 34.3M)" | WRONG (minor) | trunk = 191,122,432 + 34,316,288 = 225,438,720 (225.44M) |
| 8 | Pair 17-18 fc1: N 2,337.4, rho 0.2332 / 0.0686 (r101) / 0.0300 (r206), 0.0359 per M | CONFIRMED [D] | v1 |
| 9 | OBS-global rebuilt from score_obs matches E018 keeps within +-2 | CONFIRMED [D] | v2: max diff 2. The exact E018 mask gives D_obs 0.5149, the same as the sorted-merge proxy |
| 10 | D_ridge 0.456 (val 0.6267), D_bc 1.8978 (val 1.7902) | CONFIRMED [D] | v2 from ridge_blocks.csv / obs_blocks energy. The E014 bc row and the E018 Wflap-uniform plan have bit-identical keep masks (plan.npz mlp_keep_bits), so D_bc belongs to the evaluated +70.19 row. insample_ref = the A=0 centred (bias-compensation) residual (widthprune.compensate_ridge) |
| 11 | ridge/OBS = 0.8857; per block 0.28 (B0) to 0.96 | CONFIRMED [D] | v2: 0.8857 (exact mask). Untied blocks: B0 0.283, B19 0.871, B20 0.849, B21 0.844, B22 0.845, B23 0.950. Assuming the ratio is constant in N cannot be checked: the moments were not retained |
| 12 | D(N): 0.456 / 0.638 / 0.843 / 1.090 / 1.392 / 1.762 / 2.220 / 2.801 / 3.569 at 221..140M | CONFIRMED [D] | v2: 0.4560 / 0.6381 / 0.8419 / 1.0902 / 1.3924 / 1.7618 / 2.2195 / 2.8005 / 3.5684 |
| 13 | D reaches D_bc at trunk 166.8M (in-sample), 182.8M (held-out) | CONFIRMED [D] | v2: N 67,144 -> 166,790,584; held-out 182,770,735 |
| 14 | D_u: 0.007 / 0.030 / 0.084 / 0.186 / 0.494 / 0.786; B0 to the floor 7.34M for 0.0091 | CONFIRMED [D] | v2. Using B0's own ridge/OBS ratio (0.283), B0 to the floor is 0.0029 (SMALL is conservative there); H200 W part 0.0771 with per-block ratios vs 0.0844 global |
| 15 | Untied blocks carry 30% of D at 221M | CONFIRMED with nuance [D] | 0.300 in OBS units, 0.281 in ridge in-sample units |
| 16 | Check 3: tap rel_mean / D = 0.0626, 0.0598, 0.0640, 0.0557, 0.0632, 0.0596 (CV ~5%) | CONFIRMED for in-sample D [D] | v2: CV 5.1%. With held-out D the CV is 16.8% (0.046-0.067), so "near-sufficient" holds only for in-sample D. Held-out D is also not the deployed model's error: the ridge is refit on all frames. The beta = 1.55 variant therefore rests on the weaker statistic |
| 17 | DINO flap+bc ladder: tap rel_mean 0.160 / 0.237 / 0.398 / 0.654 [M]; log tap = 1.096 log D - 2.62 | CONFIRMED | [M] E010_width_plan / E015 plans.csv (0.16035, 0.23679, 0.39821, 0.65409); the fit is [D] on a diagonal FLAP approximation of D (MoGe: approx 2.076 vs exact 1.898) |
| 18 | Check 2: DINO->MoGe Lambda factor 1.28 (ps), 1.32 (ps+wf); per-item J_total median 1.25 (0.97-1.75) | CONFIRMED for the ps family; UNSUPPORTED for meanC [D] | v3: 1.280 / 1.321 (psc 1.276); v3b: 1.254 at the rank-0 end, so the factor holds across the whole budget range. The meanC row (vitl-F9r101w) has no tie_log, so its MoGe factor is unmeasured, yet the T link's third anchor is meanC. Per-item J ratios reach 2.88 |
| 19 | Check 4: T-ps+wf tap 0.0809 / cls4 0.9935 "[M: E017 u0, MoGe, 104 train frames]"; 2.8x W-ridge's tap, < half its lp | Numbers CONFIRMED; source label WRONG | E017_heal_tied/closure.csv healed_u0000: rel mean 0.08089, cls4 0.99345 [M]. The 104 frames are the dev_select probe frames (probe_protocol roles dev_select, buckets 80-89; all 104 ids equal E018's dev_select ids), not train frames. W-ridge's 0.0286 is on 48 train fidelity frames, and the two rows come from different builds (heal vs harness), so the 2.8x compares across frame sets. The conclusion is probably robust given a 2.8x gap; E010 gives a consistent DINOv2-L example (meanC r101 tap 0.184 vs W-bc 0.160, lp 37.79 vs 70.19) |
| 20 | W link beta = 1.141 (in-sample D), 1.550 (held-out D); oracle beta 1.132 | CONFIRMED [D] | Arithmetic exact. Two points, two parameters: zero residual DOF. The held-out variant is lp = 13.79 (D_val / 0.6267)^1.55, a different D axis, not 13.79 (D / 0.456)^1.55 |
| 21 | T link local exponents 3.211 / 1.182 / 1.883; ps+wf sits 0.51x below the ps-meanC line | CONFIRMED [D] | Three rows, three-parameter curve: zero residual DOF; all anchors at one budget, so how lp scales with budget is assumed, not measured |
| 22 | Calibration and E018 numbers: +13.79 [4.79, 23.67], +6.18 [0.49, 11.44], +17.96, +16.55, +37.79, +70.19, oracle 9.21 / 14.08 / 24.52 / 35.12 / 46.29, K/Kc, vs ViT-B, the paired contrasts (-56.40, -19.83, -21.24, -11.79, -7.62 [-16.74, +1.24]), L vs B -13.70 | CONFIRMED [M] | VOD-E018_ladder_analysis/report.txt. The bound is one-sided 95% (5th / 95th percentile), as SMALL says; the task brief's "one-sided 90% CI" is wrong. My own pooled re-computation from per_image.csv (v6) reproduces every point estimate exactly |
| 23 | Parameter accounting: block 12,598,272; RANK0 191,122,432; H200 199,998,336 / 227,152,655 / -31.35%; T200 199,998,464; W200 N 50,952 -> 199,967,992; H180 exactly 180,000,000 / -37.40%; Wu6 278,928,256 / -7.50%; F9 minus B19 178,524,160; T24 rank 0 165,956,608; H floor 147,060,736; cap 221,021,839 / 248,176,158 = -25.00% | CONFIRMED [D] | Recomputed by hand against tying.spec_trunk_params' formula (embedding + final norm 2,010,112; private 15,360 per application). The keep vectors sum exactly to N_u (12,416; 18,176; Wu5 12,416) |
| 24 | F9 ties 0-based (B1,B2)..(B17,B18); untied B0, B19..B23 | CONFIRMED | tying.f9_pairs = adjacent_pairs(range(1, 19)), docstring "F9 9 pairs on B1..B18; B0 and B19-B23 untied". The task brief's "(1,2)..(17,18) 1-based" is WRONG (they are 0-based) |
| 25 | E006 drop ids are 0-based; 19, 22, 21 are untied | CONFIRMED | tying.variant('S<k>') skips from range(depth). In E006a greedy.csv S18 changes only rel4 and S5 changes rel1, which holds only for 0-based ids |
| 26 | E006a path 19, 6, 5, 13, 22, 18, 21, 2; rel_mean 0.050 ... 0.618; cls4 0.797 ... -0.030 / -0.036; single drops B19 / B22 / B21 / B20 | CONFIRMED [M] | VOD-E006_e006a_greedy/greedy.csv (DINOv2-L, 48 train frames) |
| 27 | cls4 is the only input of the scale head | CONFIRMED | harness.py docstring: "the CLS token of the last tapped layer, the only input of scale_head" |
| 28 | Width on the same blocks is 5-40x cheaper in tap error per parameter | Arithmetic CONFIRMED; evidential weight UNSUPPORTED | 0.0040/M for the B19 drop, x0.75 = 0.0030; 0.0006/M marginal at N_u ~12k; ~0.0001/M for B0. This is a cross-route tap comparison (DINO drop vs MoGe width), which SMALL's own check 4 rules out as a currency. The cls4 argument alone remains valid |
| 29 | "Drops lose at every budget" | UNSUPPORTED as [D]; acceptable as [P] | No MoGe U read of any depth drop exists |
| 30 | Section 7: drops "cut compute, not parameter memory" | WRONG | A drop removes 12,598,272 parameters per block, which is memory. At equal trunk parameters all routes have equal parameter memory. Drops and width additionally cut compute; tying cuts none (tied blocks still run twice, plus LoRA). On the owner's second criterion H and T are the costlier routes, which SMALL never accounts for |
| 31 | Prediction table (central, range) | REPRODUCED exactly [P] | v4, independent: H 3.89 (2.41-5.47) at 221M, 9.16 (6.41-11.68) at 200M, 22.12 (13.79-34.24) at 180M, 52.27 (30.27-83.11) at 160M; T200 25.00 (17.85-35.02); W200 27.8 (25.5-35.7), W180 49.3 (42.1-77.8), W160 83.9 (67.1-160.3), W140 144.2 (107.9-334.8). Minor: H221's optimum spans B_T 39.7-49.1M and N_u 4.8-9.3k, not "~44-49M, 7-9k". Corrections to labels and bands: section 2 below |
| 32 | Hybrid marginal costs ~0.3 lp/M per side vs 3.3 (T200) and 0.85 (W200) | CONFIRMED [D from P links] | Worked example arithmetic exact (16.8 x 0.0192 = 0.32; 27.2 x 0.00912 = 0.25; combinations 6.5 / 8.9 / 11.5). Marginals differ by 29%, not "within 25%" |
| 33 | Contrasts: H200-T200 -16 (-29, -6); H200-W200 -19 (-30, -13); H200-T-ps+wf@221 +2.9; H221-T-ps+wf@221 -2.3; H200 vs B -4.6 (-7.3, -2.0) | Arithmetic CONFIRMED (H200-W200 UB is -13.8, rounds to -14); robustness: section 2 | [P] |
| 34 | E-S1: Wu6 +2.0 (1.0-2.6), Wu5 +3.7 (2.3-4.3), H-S1b -1.7 | Arithmetic CONFIRMED [P]; the design has a gap | Section 3 |
| 35 | T24 proxy at 180M +36 (23-61), UNSAFE | CONFIRMED [P, UNSAFE] | t24_proxy.log. Not reported by SMALL: the same proxy at 200M gives 10.6-23.5 (central ~15-17), below F9 T200 (+25). Also UNSAFE, but it should appear in the table or be explicitly set aside |
| 36 | Unsafe regions: T above Lambda 1.556 (< 198.9M); no statistics for B19-B22; W beyond the bc row | CONFIRMED | E020 statistics blocks = [1..18] [M]. E018 fc2-input moments existed for all 24 blocks but were not saved (moments_meta saved=False) |
| 37 | Section 10 measured costs: plan 486 s, 9.9 GB; moments 6.4 GB; waterfill 95 s, 5.7 GB; eval rows 77-96 s; controls 89/48 s | CONFIRMED (controls approximately) [M] | E018 plan summary 486.0 s, 9.93 GB; moments_meta 6,442,450,944 B; E020 94.8 s, 5.70 GB; E017 row 90.2 s, controls L 87.6 s / B 50.0 s |

## 2. The hybrid prediction: what it really rests on

* **Both components are extrapolated.** At 200M the optimiser puts H's T part at Lambda 0.47-0.65 (B_T 27.6-35.8M).
  That is mostly below the lowest T anchor (0.5947), which is the derive's own unsafe item 9(iv). It puts the W part
  at D_u ~0.085, 5.4x below the lowest W anchor (0.456). At 221M the T part sits at Lambda 0.28-0.41, roughly 2x below
  the anchor. Neither cell is flagged, and +9.1 is bolded as if it were interpolation.
* **The link shapes toward zero contradict the derive's own physics.** Section 5 argues that a small zero-mean
  perturbation raises AbsRel at second order, giving an exponent <= 1 in an energy. A biased (scale) perturbation
  raises it at first order, giving exponent 0.5. Yet every hybrid variant extrapolates toward zero with beta > 1
  (W 1.141; T 1.18 / 1.88). These shapes are convex, so they are optimistic at small distortion. The hybrid band
  also leaves out the beta = 1 and held-out W variants that the W-only cells include.
* **Re-optimised with a wider link set** (v4: W beta in {0.5, 1, 1.141, held-out}; T exponent below the ps+wf anchor
  in {0.5, 1, 1.182, 1.883, 3.211}; combinations add / 1.5 / 1.88) [P]:

  | trunk | SMALL H | wide-set H min / median / max | dominated by |
  |---|---|---|---|
  | 221M | 3.9 (2.4-5.5) | 0.9 / 4.8 / 6.2 | W beta 0.5 gives 3.9-6.2; T exponent 0.5 gives 4.6-6.2 |
  | 200M | 9.1 (6.4-11.7) | 4.1 / 9.4 / 19.8 | W beta 0.5 gives 9.4-19.8; beta 1 gives 5.9-12.9 |
  | 180M | 22 (14-34) | 12.4 / 21.9 / 36.2 | combination rule |

  **Robust:** H200 < W200 in every variant (H max 19.8 < W200 min 25.5). The central value (~9.4) is unchanged.
  **Not robust:**
  - H200 < T200 at the extremes (19.8 vs T200's lower end 17.9).
  - H200 beating ViT-B (-4.6): it becomes +6 at the upper end.
  - H221 beating T-ps+wf@221 (-2.3 (-3.8, -0.7)): the gain becomes 0 to -5.3, and with exponents <= 1 it is -1.6 to 0.
  - H-S2c (H200 - T-ps+wf@221 <= 4.88).
* **The late-block weighting has measurable support** (v5, [D] from [M] plans.csv, train fidelity frames). Across
  the four E018 ridge plans, tap rel_mean / D is constant (0.056-0.064). CLS-tap infidelity per unit D is not:
  (1 - cls4)/D is
  - 0.104 for obs-global (late B19-B23 share of D 0.275; B22+B23 0.114),
  - 0.056 for flap-global (late share 0.227),
  - 0.035-0.038 for the two uniform plans (late share 0.11).

  So D under-weights late-block damage on the CLS path, and CLS is the scale head's only input. H puts ~89% of
  its W distortion in B19-B23 (B0 carries 0.009 of 0.084). Treating W-ridge's scale deficit (U 13.79 minus oracle
  9.21 = 4.6 lp) as mostly late-block gives a rough scenario [P] of Wu6 ~4-5 lp instead of +2.0 (1.0-2.6). That
  pushes H200 to ~11-12. H still beats T200 and W200, but H-S1a (<= 4.88) and H-S2c would fail.
* **Genuine strength.** H200's T part sits close to the measured T-ps+wf anchor, so H200 depends much less on the
  unvalidated T budget link than T200 does. The decisive unknown is the W part on late blocks, which E-S1 measures
  directly. Ranking E-S1 first is right.
* **Within-route budget evidence that SMALL did not use** (E010, DINOv2-L, meanC r64 vs r101, the same 104 dev_select
  probe frames, [M] closure.csv):
  - tap rel_mean 0.2978 vs 0.1845 at Lambda_meanC 2.404 vs 1.556, a within-construction exponent of 1.10 [D]. This
    is the same as W's 1.096 and supports Lambda as a currency that transfers across budgets for tap error.
  - cls4 falls 0.855 -> 0.248 over that step, so the scale path is sharply non-linear past Lambda ~1.5. This backs
    SMALL's UNSAFE line at 1.556 and suggests T200 (Lambda 1.459) sits near a cliff: treat its upper bound of 35 as
    soft.

## 3. Circularity, leakage, design

* **Circularity.** The reasoning is not circular in the narrow sense. The 221M T and W cells are [M], not
  predictions, and every other cell is out of sample in budget. But both links have zero residual degrees of
  freedom (T 3 rows / 3 parameters, W 2 / 2), so they cannot be tested in sample. The stated ranges are model-form
  spreads that exclude the anchors' own bootstrap uncertainty (half-widths ~5 and ~9 lp, as SMALL says). The anchors
  and the proposed E-S2 rows share the same 104 frames, so the E-S2 "model check" is partly self-confirming
  (correlated frame noise).
* **The water-filled anchor's Lambda is an in-sample optimum.** The rank map was chosen to minimise in-sample Lambda
  on in48, so its in-sample Lambda is optimistically biased. The steep 3.21 exponent may partly reflect that. A
  held-out Lambda of the wf map (ho48) was not measured.
* **GT / dev leakage.** None found in the proposed statistics, selections or initialisations:
  - rank maps come from DINOv2-L in48 train statistics;
  - OBS, ridge and eps come from E018 train frames;
  - E-S1 and E-S2 builds use train frames.

  Two notes:
  - E-S1 selects a block set (Wu5 vs Wu6) on dev_select, and E-S2 then reads on the same frames. This is a mild
    winner's curse, acceptable as a development choice but it should be registered.
  - The E017 tap numbers SMALL cites are dev_select-frame feature fidelity. That involves no GT, but it is
    mislabelled as train (claim 19).
* **E-S1 power (v6, [D] from existing registered E018 per-image outputs, no new read).** I scaled T-ps+wf's per-frame
  log ratios toward 0. One-sided 95% UB: ~2.5 at lp 0.8, ~5.5 at lp 2.4, ~10.5 at lp 5.7. At the predicted Wu6 of
  +2.0, the UB of ~4.5-5 sits on the 4.88 threshold, so "inconclusive" is the most likely outcome even if the
  prediction is right. "Refuted" needs LB > 4.88, roughly a true lp >= 9-10. The Use rule has no inconclusive branch;
  add one, for example "inconclusive with point estimate <= 4.88: proceed to E-S2 with the H-S1b block set". H-S2c
  (predicted +2.9, paired half-widths ~5) is likewise expected to be inconclusive.

## 4. Required corrections to SMALL_derive.md

1. Claim 19 / section 3 table: change "[M: E017 u0, MoGe, 104 train frames]" to "104 dev_select probe frames (no GT;
   feature fidelity)". Note that check 4 compares tap rel across different frame sets and builds.
2. Section 7: remove "they cut compute, not parameter memory". Drops cut both. At equal parameter count, memory is
   equal across routes. Tying (T and H) cuts no compute and LoRA adds some; state this as a cost of the SMALL routes
   under the owner's second criterion.
3. Section 8: flag H221 and H200 as extrapolations toward zero distortion (T part below the Lambda 0.5947 anchor; W
   part at D_u 5.4x below the lowest W anchor). Widen the H bands with W beta 1 and held-out D (as the W-only cells
   do), at least beta 1: H200 5.9-12.9. Report the exponent <= 1 stress case: H200 up to ~20, H221 gain ~0. Drop
   "H200 beats ViT-B" and "H221 beats T-ps+wf@221" from the predictions, or mark them not robust.
4. Check 2: the transfer factor is established for ps / psc only (1.25-1.32 across budgets); for meanC (the T link's
   third anchor) it is unmeasured.
5. Check 3: "near-sufficient" holds for in-sample D only (held-out CV 17%). D under-weights late blocks for CLS / scale:
   (1 - cls4)/D varies 3x with late share. Upgrade 9(ii) from a qualitative caveat to this quantified one and widen
   the Wu6 prediction upward (to ~5).
6. Section 4 header: 225.7M -> 225.44M. H221 operating range: B_T 39.7-49.1M, N_u 4.8-9.3k.
7. E-S1: add the inconclusive branch and a power statement; register the dev_select block-set selection.
8. Report the T24 proxy at 200M (10.6-23.5, UNSAFE) next to T200, or say explicitly why it is set aside.
9. Task-brief errata (not SMALL's): F9 pairs are 0-based (B1,B2)..(B17,B18), not 1-based (1,2)..(17,18); E018 bounds
   are one-sided 95% (5th / 95th percentiles), not one-sided 90%.
