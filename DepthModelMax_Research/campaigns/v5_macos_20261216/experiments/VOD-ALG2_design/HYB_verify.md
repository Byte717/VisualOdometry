# HYB verification (adversarial), 2026-12-25

This is a check of `/private/tmp/claude-502/s/825626827942/scratchpad/alg2/HYB_derive.md`. Each claim is marked
**CONFIRMED**, **WRONG** (with the correction) or **UNSUPPORTED**. Numbers carry a tag:
- **[M]**: MEASURED, with its source file.
- **[D]**: DERIVED by my scripts in `/private/tmp/claude-502/s/825626827942/scratchpad/alg2/verify/`.
- **[P]**: PREDICTED.

**How the checks were run.**
- CPU only, 2 threads, no MPS, no downloads, no code edits, no git.
- Inputs: train-frame statistics (in48 / ho48), DINOv2-L and MoGe-2 weights (weights-only, mmap), and registered E018/E020
  outputs.
- No new dev_select evaluation was run. §I re-analyses the registered E018 per-image rows descriptively. That
  analysis feeds no selection.
- **Resource incident:** my first V4 run reached a peak RSS of **3.01 GB**, briefly above the 3 GB cap, before my
  guard stopped it. I then reduced memory use. The later runs peaked at 2.03–2.88 GB. Two of my 2-thread runs also
  overlapped for about 1.5 min.

## Verdict table

| # | HYB claim | Verdict | Key evidence |
|---|---|---|---|
| 1 | Parameter accounting (block 12,598,272; L 304,368,640; F9-r0 191,122,432; T-ps+wf 220,908,544; W-ridge 221,015,320; HYB-dom 220,672,000; HYB-203/194/184; 184,393,216; uniform 3072 over cap by 5,938,545; r* 409/384/341; move values 2,049 / 2,664 / 3,486 / 262,336 / 10,240) | CONFIRMED | v1_account.py: independent formula, cross-checked with `tying.spec_trunk_params` (T-ps+wf and L) [D] |
| 2 | Theorem 1 (Pythagoras split; ridge then PS is jointly optimal for fixed K) | CONFIRMED, with scope | analytic re-derivation; toy; random instance: closed form 47.67296 = numeric optimum 47.67296 [D] |
| 3 | Check 1: 0.1696 + 1.9873 = 2.1569 = direct total; ridge cross term 0.018 (0.8%) | CONFIRMED, but tautological | pair_17_18.json [D] |
| 4 | Check 2 hand example (2.6, 1.44, 2.0, 0.75, 0.18, 2.3, 2.37; full-width 0.263) | CONFIRMED | v2_toy.py [D] |
| 5 | Theorem 2 (row pruning cannot raise the PS tail); fc1 r101 tail 160.4 / 134.7 / 111.2 / 89.3 / 68.2 / 47.7 | CONFIRMED | interlacing; 0 violations in 200 random tests; pair_17_18.log [D] |
| 6 | Gaussian GELU check (mean correlation 0.981–0.995; mean-square correlation 0.91–0.98, except B17 0.37 and B18 0.67; E[g′] 0.02–0.08) | CONFIRMED | pairq_*.log [D] |
| 7 | Exchange rates: fc2 rank 1.07–1.49e-6, pruning 1.24–2.26e-7, "5–9× gap" | CONFIRMED (the gap is actually 6.2–8.9×) | hyb_frontier.json [D] |
| 8 | Pair table: −60.4 / −55.9 / −66.3%; both tied −46.5 / −48.5 / −60.1%; full width −9.8 / −4.9 / −7.6% | CONFIRMED numerically | v4 re-implementation [D] |
| 9 | "Holds whatever the downstream sensitivity, because both options act on the same block" | WRONG as stated; robust in the cases that matter most | v4 / v4b [D] |
| 10 | Robustness sentence (Q ×3 → 2.53 vs 5.53; at 10× "every option at ≤ wf bytes beats wf") | WRONG wording; the substance holds and is stronger | v3 [D] |
| 11 | §4.1 AbsRel expansion | CONFIRMED structurally; quantitatively loose; one second-order term omitted | v7 [D] |
| 12 | E018 raw/oracle numbers | CONFIRMED | VOD-E018_ladder_analysis/report.txt [M] |
| 13 | "Tie variants have raw below oracle, width the reverse"; hypothesis that T-ps+wf's raw lead is partly scale luck | Pattern WRONG as a generalisation; hypothesis contradicted | report.txt [M]; v6 [D] |
| 14 | LayerScale γ2² 0.012 → 100.2 and γ1² 0.0085 → 60.4 | CONFIRMED (the MoGe-2 trunk is within 1.5%) | v5 [D] |
| 15 | Solver: Lagrangian 3.461, dual bound 3.167, DP 3.234 at cost 32,208,896, DP picks; s = 1/E_mlp 0.264 → 0.102 | CONFIRMED | v3 brute force = 3.233782 [D] |
| 16 | HYB-opt ≤ both T-ps+wf and W-ridge in Φ "by construction" | WRONG for W-ridge as the menu is defined | §K below |
| 17 | Predictions (§0.6, §7) | Arithmetic CONFIRMED; magnitudes and intervals UNSUPPORTED | §L below |
| 18 | Registrable experiments: no GT or dev leakage in the proposed statistics | CONFIRMED, with two design weaknesses | §M below |
| 19 | §9 cost figures marked [M] | Partly WRONG (0.22 s is the ViT-B bench) | eval_ladder.log [M] |

## A. Accounting (CONFIRMED)

- **Block and embedding.** I wrote my own block formula from an explicit parameter list:
  - block: norm1, qkv, proj, ls1, norm2, fc1, fc2, ls2;
  - embed: patch 602,112 + bias 1,024 + CLS 1,024 + pos 1,402,880 + mask 1,024 + final norm 2,048 = 2,010,112.

  This reproduces every trunk in the HYB tables exactly [D, v1_account.json]. `tying.spec_trunk_params` gives
  220,908,544 for T-ps+wf and 304,368,640 for L. The T-ps+wf LoRA bytes are 29,786,112, which equals the
  waterfill.csv cost sum [M].
- **Totals and headroom [D].**
  - HYB-dom total 247,826,319, headroom 349,839.
  - HYB-203: −30.71% trunk vs L, −28.06% total vs MoGe-2 L.
  - HYB-194: −35.99% / −32.91%.
  - HYB-184: −41.27% / −37.77%.
- **Swap costs [D]:**
  - B5–6 (2560, 206, untie): 9,348,096 ≤ 9,453,568.
  - B11–12 (3072, 206, untie): 11,132,928 ≤ 11,214,848.
  - B17–18 (3072, 250, untie): 11,493,376 ≤ 11,542,528.
- **Block indices.** F9 pairs are 0-based (1, 2) … (17, 18) (`tying.f9_pairs = adjacent_pairs(range(1, 19))`). The
  task text calls them "1-based". HYB's 0-based block reads (`blocks.17`, `blocks.18`) are correct.

## B. Theorem 1 (CONFIRMED, with scope)

**My re-derivation.** For fixed K, write x = h − μ.
- The error splits as (Ŵ − W_eff) x_K + W_P (x_P − Σ_PK Σ_KK⁻¹ x_K).
- The second factor is uncorrelated with x_K, so the cross term vanishes exactly in-sample.
- For fixed deltas, the optimal shared matrix gives a tie error of tr(F P Fᵀ), because
  Cb S⁻¹ Ca S⁻¹ Cb + Ca S⁻¹ Cb S⁻¹ Ca = P (with S = Ca + Cb).
- So G = Π_2r D̂, and W_s, the bias and the minimum are as stated.

**Numerical checks [D, v2_toy.py].**
- On a random instance (out 5, m 12, keep 7, r = 1), the closed form gives 47.672963. The best of 30 L-BFGS restarts
  gives 47.672963.
- The hand example reproduces exactly, and the full-width PS toy gives 0.262987.

**Scope caveats.**
1. Check 1 only verifies an identity that holds for *any* W_eff. It confirms the code, not optimality.
2. Optimality holds for fixed K, in-sample Σ, λ → 0, private biases, and exact fc2 inputs (fc1 untouched). K is
   chosen by joint OBS, which ignores the tie term, so (K, W_eff) is not jointly optimal.
3. The proj / head-pruning extension holds in principle; no numerics were run for it.

## C–E. Theorem 2, fc1 transfer, exchange rates

**Theorem 2 (CONFIRMED).** σ_i(A_K) ≤ σ_i(A) termwise implies the tail inequality.
- 200 random tests gave 0 violations [D].
- The quoted tails match pair_17_18.log [D].
- The inequality is in fc1 pre-activation units. It is not a statement about output units.

**fc1 transfer Q.** The derive forms Q from the *original* fc2 columns W2_K. The deployed fc2 is the compensated or
tied W_eff. Recomputing Q with W_eff moves the best/wf ratio by +0.002 to +0.017 (0.396 → 0.411, 0.442 → 0.459,
0.337 → 0.339) [D, v4]. This bias is small.

**Exchange-rate ratios** are 8.9, 6.2 and 8.6×. They match the JSON [D].

## F. Pair table: numbers reproduced, no selection bias, held-out caveat

**Independent re-implementation** (v4_weighted.py: own PS and ridge code; exact ranks instead of log-interpolation):

| Pair | wf e2 | wf e1 | best e2 | best e1 | Note |
|---|---|---|---|---|---|
| B17–18 | 2.9503 | 0.8584 | 0.9926 | 0.5146 | identical to HYB |
| B11–12 | 2.5210 (HYB 2.5275, interpolated) | 0.6269 | 0.9426 | 0.4487 | |
| B5–6 | 1.5496 | 0.3927 | 0.5858 | 0.0683 | |

All values are [D].

**Selection bias.** Choosing the best option by *in-sample* (in48) error picks the same option in all three pairs.
So there is no select-and-report bias on ho48 [D, v3].

**Held-out caveat (not stated in HYB).** ho48 is frame-disjoint from in48 but shares 21 of its 28 scene groups; 37 of
the 48 ho frames come from shared groups [M, input_stats.pt meta]. The in → ho inflation (1.15–1.55× for the tie;
Schur 0.61 → 0.99 at B17–18 κ 3072) is therefore a lower bound for unseen scenes.

**Construction mismatch.** HYB's "wf" baseline uses centred PS with a fit-mean bias (PSc-like). The deployed
T-ps+wf used `--tie-metric ps` (uncentred, no bias refit; rank_map.json note [M]). The ratios are internally
consistent, but "wf error" is not the deployed T-ps+wf's MLP error.

## G. "Holds whatever the downstream sensitivity" (WRONG as stated; robust in practice)

A pair is two blocks (a, b) with different LayerScales: γ2² is 1.70 / 3.25 for B17 / B18 and 0.065 / 0.120 for
B11 / B12. The two options also leave errors in different directions (Schur residual vs tie residual). Therefore
s_i does not cancel by construction. My tests [D, v4 / v4b, ho48]:

**1. Best/wf ratio under re-weightings:**

| Pair | Plain | γ2²-weighted | Effective Q + γ2² | App a | App b |
|---|---|---|---|---|---|
| B17–18 | 0.396 | 0.398 | 0.415 | 0.421 | 0.412 |
| B11–12 | 0.442 | 0.424 | 0.440 | 0.526 | 0.394 |
| B5–6 | 0.337 | 0.361 | 0.364 | 0.320 | 0.392 |

So best dominates wf in *each* application separately.

**2. Per-output-channel errors.** I built output-error covariances: fc2 part R Σ_ho Rᵀ plus the fc1 K-FAC part, cross
terms ignored. Under best, 0 of 1024 channels are worse in any of the 6 applications; the worst channel ratio is
0.54–0.92. So dominance holds for **any diagonal (per-channel) sensitivity**.

**3. Loewner order.** It **fails**. λ_max of Σ_wf^-½ Σ_best Σ_wf^-½ is:
- 12.5 / 19.6 (B17 / B18);
- 7.1 / 13.2 (B11 / B12);
- 6.4 / 4.8 (B5 / B6).

Between 204 and 263 of 1024 eigen-directions are worse under best. A rank-1 downstream sensitivity aligned with
those directions would reverse the ranking.

**Correct statement.** The option dominates for any per-application scalar or per-channel sensitivity. It does not
dominate for an arbitrary PSD sensitivity. The knock-in s_i, a single scalar per item, cannot detect this. A1 / A3
(block-local and closure tests) are the right guard.

## H. Robustness sentence (§6)

- **"Q ×3 → 2.53 vs 5.53 (−54%)".** 2.53 is the *fixed* option (3072, 250, untie): 0.9926 + 3 × 0.5146 = 2.536.
  Re-optimised, the best option at ×3 is (2560, untie, untie) at 1.921 vs 5.525, which is −65% [D].
- **"At 10× every option at ≤ wf bytes beats wf".** This is false: 342 of the 472 feasible B17–18 options are worse
  than wf at 10× [D]. The *best* option beats wf at every multiplier: ratio 0.17 at ×10 and 0.07 at ×30. The
  substance therefore holds, and more strongly than stated.

## I. Currency and E018 scale interpretation

**AbsRel expansion (§4.1).**
- The kink term f_e(0)·a² is correct.
- The expansion drops the second-order term E[sgn(e) q δ²/2], which comes from e^δ = 1 + δ + δ²/2.
- On synthetic data with 3–6% log errors, the HYB formula overestimates the exact ΔAbsRel by 7–40% [D, v7]. The
  dropped term makes the overestimate larger, not smaller.
- Use the expansion qualitatively only.

**E018 numbers [M, report.txt]:** all CONFIRMED.
- T-ps +17.96 / +24.52; T-ps+wf +6.18 / +14.08; W-ridge +13.79 / +9.21.
- Also T-meanC +37.79 / +35.12 and W-bc +70.19 / +46.29.

**"Tie variants have raw below oracle": WRONG as a generalisation.** T-meanC is a tie variant with raw above oracle
(+37.79 vs +35.12). There is also a baseline effect. The teacher's pooled raw AbsRel is 0.102 and its oracle AbsRel
is 0.064 [D, v6, registered rows]. Pixels whose error is dominated by the teacher's scale error absorb shape changes.
So raw < oracle is the *expected null* for a shape-only perturbation, not evidence of luck.

**Scale-luck hypothesis: contradicted.** v6 re-analyses the registered per-image s_i (U readout, 104/104 frames,
family-pooled, descriptive):

| Quantity (×100) | W-ridge | T-ps+wf |
|---|---|---|
| First-order alignment E[sgn(s_L)·Δs] | −2.87 | −2.11 |
| Change in \|s\| | +0.62 | −0.81 |
| RMS Δs (scale-shift energy) | 7.51 | 5.21 |

- The alignment term is negative for *every* variant, and is *more* favourable for W-ridge than for T-ps+wf.
- The |s| changes match the registered abs_s_i readout: +0.61 [−0.40, +1.65] vs −0.81 [−1.60, 0.00] [M].
- So T-ps+wf's better scale comes from a smaller **scale-shift energy**. That quantity is GT-free and structural.
  It is not sign luck.
- This *supports* HYB's GT-free design target Φ = E η² + w_s E b². It also supports the E021 prediction that a
  teacher-distilled head re-fit narrows the gap (by removing b), but through energy, not luck.
- HYB did not cite the registered abs_s_i readout, which is the direct evidence here.

## K. Solver (CONFIRMED) and the HYB-opt claim (WRONG for W-ridge)

- **Brute force.** Over the Pareto option sets (50 / 61 / 61 options), exact costs give 3.233782 at
  32,208,896, with the same picks as `alloc.solve_mckp`. The dual bound 3.167 ≤ OPT is valid [D, v3].
- **HYB-opt.** The menu gives each pair MLP one common κ for both applications. W-ridge uses different per-block keeps
  inside every pair (e.g. B17 2429, B18 2595) and per-block OBS keep sets [M, block_keep.csv]. So W-ridge is not a
  feasible point.
  - Fix: let the "both untied" option carry per-application (κ_a, κ_b).
  - Even then, "≤ in Φ" holds only in the modelled currency, not in lp.

## L. Predictions

**Arithmetic: CONFIRMED.** 0.74 × 0.60 = 0.444; 14.08 × 0.56 = 7.9; 6.18 × 0.56 = 3.5; the ladder rows
0.78 / 0.90 / 1.10; the MLP ρ share 0.7414 [D from waterfill.csv]; the reduced-bytes frontier fractions table
[D, v3 re-read].

**Magnitudes and intervals: UNSUPPORTED.**
1. **lp ∝ currency is contradicted by the only calibration pair available.** From T-ps to T-ps+wf, Σρ falls
   0.829 → 0.595 (×0.717) [D, waterfill.csv rho_uniform vs rho]. Oracle lp falls ×0.574 and raw lp ×0.344 [M].
   That is an elasticity of 1.67 (oracle) and 3.2 (raw), not 1. With these elasticities HYB-dom would be oracle
   +5.3, raw +0.9 [P]. One calibration point cannot fix the form, so the HYB intervals are not derived from anything.
2. **Coverage.** The three measured pairs carry 38% of MLP ρ [D]. The rest is extrapolated.
3. **HYB-194 is defined inconsistently.**
   - §2 defines it as uniform (2048, 206, untie). That changes pair-MLP bytes by −0.98M (pair 1-2) to −4.24M
     (pair 13-14) [D].
   - §7 predicts it from a "−3M per pair" frontier. Early-pair frontiers were never measured.
   - The §0 table (+5 [−2, +14] / +12 [7, 19]) disagrees with §7 (+5.5 [−2, +15] / +12.7 [7, 20]).
4. **Width-only at 203M, "OBS increments ∝ n^1.6 → 1.37×".** 1.6 is the *cumulative* exponent at small n (512 → 1024
   removed). The local cumulative exponent near the W-ridge operating point is 1.75–1.90 [D, B17–18 joint path]. With
   49,472 vs 40,680 neurons removed, that gives ≈1.41–1.45×: oracle ≈ +13.0–13.4 and raw ≈ +19.4–20.0 [P], against
   the stated +12.6 / +19.
5. **Tie-only at 203M.** The ~11.9M-LoRA wf curve gives Σρ ≈ 1.26, which is 2.1× wf, against the stated "≈1.2,
   2.0×" [D, wf_curve.json]. This is minor.

## M. Registrable experiments (GT/dev leakage check)

**No GT in any proposed statistic, init or selection.** Statistics, frontiers and knock-ins all use train frames and
teacher-referenced outputs. CONFIRMED.

**Weaknesses:**
1. A2 validates the currency against registered *dev_select oracle* lp. E-HYB-2 then evaluates HYB-opt on the same
   dev_select. The repository rules allow ranking on a dev split, but the currency choice and the evaluation share
   frames, which is optimistic.
2. A2 is a weak test. Spearman ≥ 0.8 on n = 6 needs Σd² ≤ 7, and the ladder is widely spread (oracle 9 → 46), so
   almost any energy proxy passes.
3. Row 5 lists 7 variants; A2 says 6.

## N. §9 cost figures

- **CONFIRMED:**
  - 41 s for the 24-block moments pass [M, VOD-E018_logs/plan.log];
  - CPU timings 181 / 222 / 296 s and 120–140 s, peak 2.47 GB [M, out/*.log];
  - storage 67 MB per block per split [D].
- **WRONG:** "0.22 s median teacher forward". 0.2156 s is the **ViT-B** bench. The ViT-L teacher bench is 0.459 s
  and the tied rows are about 0.51 s [M, VOD-E018_logs/eval_ladder.log]. Knock-ins therefore take about 2.1–2.3× the
  stated 3 min, roughly 6–7 min.
- **Row eval:** about 77–96 s wall per row (the frame loop is about 53 s), plus about 100–120 s to build each row [M].
  HYB's "about 50 s" is low.

## Files

All under `/private/tmp/claude-502/s/825626827942/scratchpad/alg2/verify/`:

| Script | Output |
|---|---|
| v1_account.py | v1_account.json |
| v2_toy.py | (prints) |
| v3_frontier.py | v3_frontier.json |
| v4_weighted.py | v4_{17_18,11_12,5_6}.json and .log |
| v4b_loewner.py | v4b_*.json |
| v5_layerscale.py | v5_layerscale.json |
| v6_scale.py | v6_scale.json |
| v7_misc.py | v7_misc.json |
