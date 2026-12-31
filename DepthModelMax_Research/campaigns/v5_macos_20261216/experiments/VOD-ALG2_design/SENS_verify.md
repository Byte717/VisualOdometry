# SENS_verify: adversarial check of SENS_derive.md

VO-Depth Mac campaign, verifier for design line SENS, 2026-12-25. Unregistered. I made no code edits, used no git and no
MPS, and downloaded nothing. All runs were on CPU with OMP_NUM_THREADS=2, at or below 2.95 GB max RSS, each under
15 min. I read no GT and ran no model on dev frames. My new statistics use TRAIN frames and teacher/student outputs
only. Scripts and outputs are in `/private/tmp/claude-502/s/825626827942/scratchpad/alg2/sensv/`:

* `v1_split.py/.json`: independent recomputation of the scale/shape split, plus per-pixel noise
* `v2_realloc.py/.json`: re-merge and its stability across the 3 pilot frames
* `v3_psw.py/.json`: PS_w and the cost of a wrong κ
* `v4_kappa_frames.json`: pilot κ for each frame
* `v5_coherent.py/.jsonl/_summary.json`: exact VJP, coherent vs incoherent patch sensitivity
* `v6_math.py`: Theorem 1, the class-weighted ridge and the 2×2 example
* `v7_where.py/.json`: where W-ridge's scale error originates, on train frames

Labels:
* **MEASURED (src)**: a registered artifact.
* **MEASURED-verifier**: my new CPU run, GT-free, TRAIN frames only.
* **DERIVED**: computed here from measured data.
* **PREDICTED**: a forecast.

## 0. Verdict summary

| # | Claim (SENS_derive) | Verdict |
|---|---|---|
| 1 | Swap / scale-only / Δlog s / absolute-AbsRel numbers (U and K) | **CONFIRMED** (reproduced independently) |
| 1b | "W-ridge loses scale, T-ps+wf loses shape" | **PARTLY WRONG.** True for oracle shape. In raw U, both arms lose mostly through the scale channel. |
| 2a | MoGe-2 scale head reads only the tap-24 CLS; per-token CLS/patch scale gradient is 143× to 1.3e5×; CLS share 86-99 % from state 18 on | **CONFIRMED** (exact VJP replicated to 1.3e-7) |
| 2b | "In blocks 18-24 one CLS outweighs all 1200 patches by 4-120×" | **WRONG as stated.** Block 21 is 2.4× (omitted). The figure holds only for token-incoherent errors. Coherent patch errors reach 1.3-4.2× the CLS at states 18-22. |
| 2c | W-ridge "pruned blocks 21-24 hardest" | **WRONG wording.** Blocks 1-3 (512/925/1495) were pruned harder. Block 24 (1026) is 3rd. |
| 2d | W-ridge's scale error comes from its late-block pruning | **CONFIRMED by new measurement** (v7). The derivation itself only inferred it. |
| 2e | T-ps+wf error "shows up as shape" | **WRONG for the raw U endpoint.** Swap removes 82 % of its raw lp, and scale-only is +8.3 lp. |
| 3 | λ_s = 1: plain teacher-relative log-MSE is GN-consistent | **CONFIRMED.** It is an identity of any per-pixel-separable metric. The shape-channel numbers are reproduced but unsourced in the derivation. |
| 4a | Theorem 1 (ridge invariant to output metric) | **CONFIRMED**, but only for an M-weighted ridge penalty |
| 4b | C^ω-weighted ridge, P_w closed form, J_min tail energy, w = μN | **CONFIRMED** |
| 4c | SENS-A spec: fold-ls (V = diag(ls2)W) with norm = 1/μ_{b,p} | **WRONG.** It double counts ls2²; correction in §4. |
| 5a | PS_w gain 10.4 % (κ=2) / 34.5 % (κ=4), held-out | **CONFIRMED.** But a wrong κ costs as much (§5). |
| 5b | Pilot κ 0.44-10 | **CONFIRMED** (geometric mean). Per-frame κ is 0.14-24 and crosses 1 for 6/9 fc pairs. |
| 5c | Re-merge: patch-only GN gives the registered plan (block 24 → 512); +CLS raises blocks 19-24 from 12,046 to ~18,900 | **Arithmetic CONFIRMED.** "Reproduces the registered plan / identifies the CLS as cause" is **UNSUPPORTED**. |
| 6 | Parameter counts | **CONFIRMED exactly.** The T-ps+wf count is MEASURED in harness_row.json, not just derived. |
| 7 | All quoted MEASURED values | **CONFIRMED**, with 4 wording or precision errors (§2) |
| P-A | −3 to −9 lp | **Direction SUPPORTED** by v7. **Magnitude UNSUPPORTED**, and the spec has 2 defects. |
| P-B | −1 to −5 lp | **UNSUPPORTED.** The premise contradicts the swap data, κ is too noisy, and the pre-check is circular. |
| P-C | W-ridge −3 to −7 (point −5); T-ps+wf 0 to −2; teacher null exact | Teacher null **CONFIRMED** by construction. W-ridge point is **optimistic**: a TRAIN-estimated constant gives −3.3 (U). |
| P-D | Swap still removes ≥ 50 % at E017 u250 | **Premise CONFIRMED** (heal.py:1237, CLS term = 1 − cos). The prediction is pending. |

## 1. Scale/shape split (§2.1-2.2): recomputed independently (v1_split.py)

**Method.** My own sketch-based pooling: the per-family log of the mean ratio, then the equal-weight mean over
families, over 104 dev_select frames, all `ok`.
* Registered raw and oracle lp are reproduced exactly (MEASURED, report.txt): W-ridge U +13.79 / +9.21, T-ps+wf
  +6.18 / +14.08, W-bc +70.19, and so on.
* Sketch error vs raw AbsRel is ≤ 0.0008.

**Every number in the §2.1 table, the K row, the partial-repair table and the absolute-AbsRel table reproduces to
≤ 0.01** (DERIVED). The ViT-B row also matches.
* U swap: W-ridge 1.8611, T-ps+wf 1.1290.
* K swap: 5.3261 / 7.2227.
* Absolute AbsRel: raw +0.0116 / +0.0038, oracle +0.0039 / +0.0071. Teacher: raw 0.1023, oracle 0.0636.

The swap is exact: `moge_adapter.recover_depth` gives depth = z_rel · exp(log_scale), with `valid` independent of s.

**Correction to the interpretation (claims 1b and 2e).** The swap removes about the same fraction of raw U lp from both
arms (DERIVED):

| arm | raw → swap (U) | fraction removed | scale-only |
|---|---|---|---|
| W-ridge | 13.79 → 1.86 | 86.5 % | +11.4 |
| T-ps+wf | 6.18 → 1.13 | 81.7 % | +8.3 |

* T-ps+wf's shape loss is real in oracle terms (+14.1). In raw U it is masked by the teacher's own scale error (raw
  0.1023 vs oracle 0.0636).
* T-ps+wf's Δlog s (sd 3.35 lp) alone costs +8.3 lp.
* The step PS → PS+wf (−11.8 lp) was mostly scale channel: scale-only 16.1 → 8.3, swap 4.0 → 1.1.

The statements in §2.3(e) and §7 ("for the tied arm ... the gain must come from shape-side GN weighting") therefore
contradict the derivation's own table for the U endpoint. In K the shape share is larger (12.37 → 7.22 swap).

**§2.2 (λ_s = 1).**
* Global channel: MEASURED from a2_scale_cost.json. U +2.64 / +5.20 / +11.69, K +4.35 / +8.71 / +19.06 lp. The
  ε = ±2 lp asymmetry is −2.44 / +6.68. κ_U 0.47-0.66, κ_K 0.76-1.09. All CONFIRMED.
* Shape-channel i.i.d. numbers and f(0): no script in the appendix produces them. My Gauss-Hermite reproduction
  (v1) gives:

  | | U (τ 2 / 5 lp) | K (τ 2 / 5 lp) | f(0) U / K |
  |---|---|---|---|
  | derivation | 2.32 / 12.38 | 4.35 / 19.84 | 5.1 / 7.6 |
  | verifier (v1) | 2.34 / 12.33 | 4.43 / 19.79 | 5.04 / 7.74 |

  CONFIRMED numerically.
* The equality of the global and shape κ is a **mathematical identity, not evidence**. AbsRel is a mean of per-pixel
  terms, so its expectation depends only on each pixel's marginal perturbation. v1 also confirms it numerically: a
  global MC of 2.28 / 5.07 / 11.87 against i.i.d. 2.34 / 5.04 / 12.33 (U).
* Caveat that matters for interpreting bias: the first-order (bias) term is large and GT-dependent on these families.
  Teacher first-order slope (a2): Argoverse2 −2.85, Taskonomy −5.73 lp per lp of upward scale. A positive Δlog s bias
  partly helps raw U. That is why the α table is non-monotone (α = 0.75 beats α = 1 for W-ridge).

## 2. MEASURED claims checked against their sources

| quoted | source | status |
|---|---|---|
| E018 rows (raw/oracle/K/Kc, CIs) | VOD-E018_ladder_analysis/report.txt | ✓ |
| W-ridge keep 21-24 = 2183/2075/1648/1026 | VOD-E018_wridge_plan/block_keep.csv | ✓ ("hardest" wrong: blocks 1-3 keep 512/925/1495) |
| tap-24 CLS cos 0.976 → 0.952, rel_mean 0.042 → 0.029 | fidelity.csv (Wobs-uniform+ridge vs Wobs-global+ridge) | ✓ ("uniform" is the OBS-uniform+ridge plan, which never had a harness row) |
| CLS weight 1/1209 | obs_blocks.csv tokens 58,048 / 48 frames | ✓ |
| selection by patch rel_mean | harness.py:1001-1002, :31 | ✓ |
| registered currency "increment / energy, no downstream weight" | widthprune.py:76, :170; plan run without --fold-ls | ✓ |
| rank_map "qkv 15 → 163, fc1 3 → 206" | VOD-E020_wf_ps/rank_map.json | numbers ✓; the arrow compares pair 1-2 with pair 17-18 (uniform was 101), not before vs after |
| E016 Δlog s: W-bc +4.62/12.48, TRA +1.48/15.34, TRAi +1.70/12.86, teacher+TRA +0.64/5.61, teacher+TRAi 0/0 | E016 per_image.csv (recomputed) | ✓ |
| CLS rel 0.641 → 0.199 / 0.181 | VOD-E016_logs/eval_{z,i}.log | ✓ ("halved" understates: 3.2-3.5× reduction) |
| ls² rows (ls2² 3.2…99.2 in blocks 19-24) | ls_rows.json (from weights) | ✓; DINOv2 agrees within 3.7 % (not "1-3 %") |
| teacher log s sd 101 lp (dev) | a2 (100.9) | ✓ |
| forward_s ≈ 0.42 s | W-ridge per_image.csv mean 0.428 | ✓ |
| M5, 10 cores, 34 GB | sysctl | ✓ |
| pilot frames are TRAIN, RGB only | frames.jsonl role/split = train; pilot_common reads only `rgb` | ✓ |
| pilot RSS ≤ 2.95 GB | a5/a5b logs | ✓ |

**Pilot sanity checks (§3.5).**
* "patch perturbation leaves log s unchanged / CLS leaves shape unchanged at state 24": ✓. Patch Δlog s is exactly 0
  and CLS shape_mse ≤ 7e-15.
* "FD CLS 0.0044 matches exact VJP 0.0036": this is ONE frame (ARKitScenes) of a5. The other two frames give FD
  2e-5 and 0.0126 against exact 0.0064 and 0.0033. As a check it carries no information. The CLS FD column is
  single-direction χ² noise.
* "Per-token ω varies 3-100× between frames": **WRONG (understated).** Max/min over the 3 frames is 3.6-829×
  (median 31; > 100× at 4 states).

## 3. Pilot GN profile (§2.3, §3.5)

**Exact scale channel (claim 2a).**
* My independent VJP code (v5) replicates a5's gs_cls and gs_patch_sum to max rel diff 1.3e-7.
* CLS/patch per token (143 → 1.3e5) and CLS share (0.11 → 0.99) are CONFIRMED. Per frame, the share at state 18 is
  0.79 / 0.92 / 0.86.

**"One CLS outweighs all 1200 patches by 4-120× in blocks 18-24" (claim 2b).** a8 gives ω_U/1200 per state:

| state | 18 | 19 | 20 | 21 | 22 | 23 | 24 |
|---|---|---|---|---|---|---|---|
| ω_U/1200 | 3.7 | 4.0 | 32 | **2.4** | 7.4 | 39 | 115 |

State 21 was dropped from the table, so the true range is 2.4-115×.

More importantly, the class-diagonal GN assumes token-incoherent errors. v5 measured the scale-channel energy of a
COHERENT patch perturbation (the same vector on every patch token):

| state | 9 | 12 | 15 | 18 | 19 | 20 | 21 | 22 | 23 |
|---|---|---|---|---|---|---|---|---|---|
| coherent/incoherent energy | 6.4 | 10.3 | 18.9 | 26.3 | 27.4 | 34.9 | 42.9 | 51.6 | 57.5 |
| coherent all-patches / CLS | 8.6 | 6.7 | 7.8 | **4.2** | **3.1** | **2.6** | **2.0** | **1.3** | 0.52 |

(MEASURED-verifier, 3 train frames, geometric mean.) The maximum possible coherent/incoherent ratio is 1200.

* Along the patch-mean direction the coherent energy is tiny (≤ 0.01 × CLS). Bias compensation removes most of the
  dataset-mean component, but per-frame coherent error remains.
* So ω_b is an upper bound on the CLS's relative weight. The 4-120× figure says nothing about real pruning errors
  until their coherent fraction is measured. The derivation's caveat ("cross-token correlation ignored") is
  quantitatively material in blocks 18-22.

**Where W-ridge's scale error originates (new; v7).** MEASURED-verifier: 24 TRAIN fid frames from 18 groups, the
registered Wobs-global+ridge plan and ridge arrays, CPU.

Build check: plain-LN CLS cos 0.956 here, against the registered fidelity.csv cls4 of 0.952 over all 48 fid frames.

| variant | Δlog s bias / sd / rms (lp) | CLS cos (final norm) |
|---|---|---|
| W = full W-ridge | +5.28 / 6.17 / 8.12 | 0.894 |
| H = blocks 1-18 pruned, 19-24 exact | +0.17 / 1.98 / 1.99 | 0.990 |
| H2 = only blocks 19-24 pruned | +5.07 / 5.71 / 7.64 | 0.910 |

* corr(W, H2) = 0.96. Additivity residual rms 1.2 lp.
* So the late-block pruning causes essentially all of W-ridge's scale-head error. This upgrades §2.3(c) from
  inference to measurement (claim 2d) and supports the direction of SENS-A and of the L6 control.
* H is not budget-matched: it has 12,530 more MLP units than W-ridge.
* Note also: the train bias (+5.3) ≠ dev bias (+3.54).

## 4. Closed forms (§3-5): re-derived and checked numerically (v6, v3)

* **Theorem 1.** The argmin of E[eᵀMe] + λ tr(M B Bᵀ) is W_P C_PK (C_KK + λI)⁻¹: max |diff| 2.6e-14.
  * With the unweighted penalty λ‖B‖² and a non-scalar M, the minimizer changes (max |diff| 0.37). For diagonal M
    it becomes a row-wise λ/m_i.
  * "Invariant to any output metric" therefore holds for the M-weighted penalty only. It still describes the
    registered λ‖A‖² solve, which uses M = I. The held-out ε choice does depend on the validation row weights.
* **Class-weighted ridge** B_ω = W_P C^ω_PK (C^ω_KK + λI)⁻¹: stationary (FD gradient ~3e-6). CONFIRMED.
* **PS_w.**
  * P_w = C̃_a(C̃_a+C̃_b)⁻¹C̃_b = (C̃_a⁻¹+C̃_b⁻¹)⁻¹: CONFIRMED.
  * J_min(r) = Σ_{i>2r} σ_i²(D P_w^{1/2}): rel gap 2e-15 on real stats, ∂J/∂W_s = 0 at 4e-15.
  * The limits in §5.1 are correct. §5.2 (common M̄) is correct when M_a ∝ M_b.
* **2×2 example:** W_s (0.99751, 0.03846), P_w (0.00998, 0.03846), J 0.04844, unweighted scored 0.0495. CONFIRMED.
* **Water-filling w = μN:** CONFIRMED against alloc.py:476-494 (ρ = J/N, gain = w(ρ0 − ρ), N = mean output energy).
* **SPEC ERROR (claim 4c).**
  * §3.3 defines μ_{b,c} = (1/d)Σ ls_i² G_ii, which already contains ls².
  * §4.1(2) writes J = μ tr(W_Pᵀ diag(ls2²) W_P S), and SENS-A builds OBS paths with V = diag(ls2)W (fold-ls) merged
    with norm = 1/μ_{b,p}. Both count ls2² twice (∝ ls⁴; ls2² spans 1e4 across blocks).
  * The §4.3 illustration (a6) used unfolded increments × ls2²·G, which counts it once. The registered plan ran
    without --fold-ls.
  * Fix: either V = W with norm = 1/μ_{b,p}, or V = diag(ls2)W with norm = 1/ḡ_b, where ḡ_b = tr G_b^p/d contains no ls.
  * Also: ω in §4.1 should be μ_{b,c}/μ_{b,p}, not tr G^c / tr G^p. They are equal only if ls or G is isotropic.

## 5. Worked examples and allocations (v2, v3, v4)

**PS_w on pair 17-18 qkv.** Gains reproduced (v3): κ = 0.5 / 2 / 4 → −10.56 / −10.42 / −34.45 %. CONFIRMED.

The rel_a / rel_b columns also match. "Held-out = in-sample" only shows that the C statistics transfer. It does not
validate κ. The cost of a wrong κ, as the held-out weighted objective vs PS (%), DERIVED:

| κ_true \ κ̂ | 0.5 | 1 | 2 | 4 |
|---|---|---|---|---|
| 0.5 | −10.6 | 0 | +27.9 | +65.1 |
| 1 | +9.5 | 0 | +9.0 | +30.7 |
| 2 | +30.2 | 0 | −10.4 | −5.0 |
| 4 | +47.3 | 0 | −26.5 | −34.5 |

* A κ off by 2-4×, or on the wrong side of 1, costs about as much as the correct κ gains.
* Per-frame pilot κ (v4, fc): (11,12) is 4.28 / 0.64 / 0.14, and (1,2) is 1.00 / 1.32 / 6.52. The values cross 1 for
  6 of 9 pairs.
* Within a frame, the ratio of probe 1 to probe 2 has a 10-90 % range of 0.21-4.1.
* **The 3-frame pilot κ cannot be used to set P_w.**
* Minor errors:
  * §5.5's "≥ 2 for (13,14)" is fc 1.79, and (1,2) qkv is 0.99.
  * P-B's "in-pair κ ≤ 2-3" contradicts κ(3,4) = 10.2.
  * The qkv κ (ls1²·G) assumes equal attention/proj Jacobians in the two blocks. UNSUPPORTED.

**Re-merge (v2).**
* Reconstruction is within ±2 of block_keep.csv. All plans sum to 57,624 and give trunk 221,015,320. CONFIRMED.
* Patch-only GN vs registered: Spearman 0.85 (L1 9,446 units). The absolute-unweighted currency, with no GN at all,
  matches better (0.95), so the match is not specific to GN. That μ_fc2(patch) is nearly flat (4e-6 to 1e-4) explains
  it. **"identifies the missing CLS term as the cause" is UNSUPPORTED.** v7 is what now supports the late-block
  mechanism.
* +CLS, blocks 19-24 keep: 18,857 (all 3 frames). Range 14,534-20,206 over leave-one-out and single-frame subsets, so
  the direction is robust.
* Per-block it is not: block 24 ranges 1,190-4,096 and block 4 789-1,931.
* +CLS still prunes 23 % of blocks 19-24, against 0 % in T-ps+wf. "Protects 19-24 similarly" (P-A step 2) is
  overstated.

## 6. Parameter accounting (§8). All CONFIRMED.

* Block 12,598,272 = qkv 3,148,800 + proj 1,049,600 + fc1 4,198,400 + fc2 4,195,328 + norms 4,096 + LayerScale 2,048.
* Embed 2,008,064 = patch 603,136 + CLS 1,024 + pos 1,370×1,024 + mask 1,024.
* 24 × block + embed + 2,048 = 304,368,640.
* MLP(m) = 2049m + 1024.

W allocations:
* 2,010,112 + 24 × 4,205,568 + 2049 × 57,624 = **221,015,320** (MEASURED, harness_row.json).
* Total 248,169,639. Margin 6,519 under the cap 248,176,158, which is exactly 0.75 × 330,901,544.

T-ps+wf:
* 304,368,640 − 9 × 12,582,912 + 29,786,112 = **220,908,544**. This is MEASURED as `trunk_unique_params` in the
  harness_row.json for vitl-F9r101w+ps+rma7b4c1693e. The untie copies sit inside the budget.
* 29,786,112 = 9 × 202 × 16,384 (uniform r = 101).
* Total 248,062,863 (margin 113,295).

SENS changes are 0 parameters: CONFIRMED.
* §6.1 says "k·m fitted numbers". It is k·m + k = 80 for k = 16, m = 4, plus the data-derived bases V_k and U_m.

## 7. GT / dev leakage audit

* No proposed statistic, selection or initialization reads GT or dev:
  * GN on train with teacher outputs
  * ridge λ on the held-out train split
  * the SENS-C fit on augmented train data with teacher targets
  * k, m, ρ fixed from train-surrogate tables
* **Infeasible spec.** SENS-A asks for "48 train frames, group-disjoint from the E018 fid frames". The fid frames
  cover 28 of the 33 train groups. Only 5 groups (20 frames) remain. Amend: accept and record the overlap, or
  re-split.
* **Predictions calibrated on the evaluation rows.** P-A uses the α table and swap, and P-C uses the constant-LOGO
  (−5.2). Both are computed on the same dev rows that will judge SENS-A and SENS-C. This is not leakage, because
  nothing is selected. But the forecasts are not independent, and the hypotheses themselves came from GT-based dev
  diagnostics. Dev results of SENS-A/B/C are development-level and need a confirmation cohort.
* **SENS-C "1056 ≫ 64".** The data are 132 train frames from 33 groups. The 8 augmentations per frame are strongly
  correlated, so n_eff is about 132 frames or 33 groups. There are 80 fitted numbers.
* λ_s = 1 comes from a dev-GT diagnostic, but it is the null default, so it carries no tuning effect.

## 8. Attacks on the predictions

**P-A (SENS-A, −3 to −9, point −6).** Direction SUPPORTED by v7: protecting blocks 19-24 removes the scale error,
with H rms 2.0 against W 8.1 lp on train. Magnitude UNSUPPORTED, because:

* GN+CLS still prunes 5,719 late units.
* The 8,194 extra early units pruned raise both H-type scale error and shape error. The shape cost of "+0 to +4" has
  no anchor.
* ω and μ come from 3 noisy frames.
* ω overweights the CLS against coherent patch error (§3).
* The spec double counts ls2², and its group-disjoint split is infeasible.
* Step 1's "identifies the CLS term as the cause" is not shown by the re-merge.

Recommendation: register **W-ridge-L6 as a co-primary**. It is the clean, parameter-free test of the measured
mechanism. Estimate ω and μ with ≥ 48 frames using exact VJPs, and record the coherent fraction.

**P-B (SENS-B, −1 to −5).** UNSUPPORTED.
1. The premise "remaining gain is shape-side" contradicts the swap. T-ps+wf's raw U loss is 82 % scale channel.
2. κ from the pilot is not even sign-reliable (§5).
3. **The pre-check is circular.** "On ho48, the GN-weighted local objective of T-psw+wfGN ≤ 0.9 × T-ps+wf" scores
   the build with the same μ it optimizes. Held-out C transfers (§5), so it passes almost by construction. A
   non-circular pre-check estimates μ on frame set A and scores with μ from a disjoint frame set B, or scores the
   exact L by VJP/FD on held-out train frames.
4. Step 2 extrapolates linearly from one data point (−28 % local → −11.8 lp), and that gain was itself mostly scale
   channel.

**P-C (SENS-C, W-ridge −3 to −7, point −5).**
* The point is optimistic. It assumes the dev bias is known.
* A constant estimated on TRAIN frames (the v7 W-ridge train bias, +5.28 lp) applied to the registered dev rows gives
  U 13.78 → 10.44 (**−3.3**) and K 20.79 → 13.54 (−7.3). DERIVED diagnostic, GT-based on rows already read. The
  dev-in-sample constant gives 8.27 / 11.03.
* The train-side surrogate for W-bc showed a bias of 10.7 lp, against 4.62 on dev. Train-to-dev bias shift is real.
* The variance part is unsupported: TRAi's train gain did not reach dev.
* Teacher+SP is exactly 0: CONFIRMED. If s = t, then r ≡ 0, so B = 0, c = 0 and A = I exactly.
* For T-ps+wf, "0 to −2" is plausible for the bias. But its sd of 3.35 lp is worth up to ~8 lp (scale-only), so the
  variance part is the larger, untested lever.

**P-D.** The premise is CONFIRMED (L_heal CLS term = 1 − cos at heal.py:1237; M_cls effective rank 1.32 from a3, a
Gaussian surrogate). The prediction is pending.

## 9. Required corrections before registering SENS-A/B/C

1. Fix the ls2² double count (fold-ls with norm = 1/ḡ_b, or no fold with norm = 1/μ). Define ω_b = μ_{b,c}/μ_{b,p}.
2. Make the SENS-A statistics frames feasible: record the group overlap, or re-split.
3. Replace the pilot κ, μ and ω with ≥ 48-frame exact-VJP + Hutchinson estimates and report their per-frame spread.
   Gate P_w on κ being bounded away from 1 by more than its bootstrap CI.
4. Replace SENS-B's circular pre-check with a cross-fitted one.
5. Add the coherent-error term: measure ||Σ_t g_t||² per block, or the coherent fraction of actual pruning errors, so
   ω is not an upper bound.
6. Promote W-ridge-L6 to co-primary for SENS-A. For T-ps+wf, target the scale variance (SENS-C variance part or an
   exact scale term in heal), not shape.
7. Correct wording:
   * "21-24 pruned hardest"
   * "4-120×" (→ 2.4-115×, incoherent only)
   * "ω varies 3-100×" (→ 3.6-829×)
   * "halved" (→ 3.2-3.5×)
   * "DINOv2 within 1-3 %" (→ 3.7 %)
   * the rank_map arrow
   * "k·m fitted numbers" (→ k·m + k)
   * the FD 0.0044 sanity check (one frame)
