# SEQ verification (adversarial), 2026-12-25

Subject: `/private/tmp/claude-502/s/825626827942/scratchpad/alg2/SEQ_derive.md` and its scripts and outputs in `seq/`.
Verification scripts and raw outputs: `/private/tmp/claude-502/s/825626827942/scratchpad/alg2/seqv/`:
* `v_math.py` / `v_math.txt`: algebra, worked examples, parameter counts, calibration arithmetic.
* `v_boot.py` / `v_boot.txt`: an independent group bootstrap of every proxy row (new code, seed 1), split by group overlap.
* `v_overlap.py` / `v_overlap.txt`: in-group vs new-group gain, with a group bootstrap.
* `v_local.py` / `v_local_*.txt`: held-out local error of the retained refits on the 48 fidelity frames, in fc2 units and in stream units.
* `v_wmag.py` / `v_wmag.txt`: weight and bias magnitudes of the O3 refit, and the gamma2 ranges.

Run conditions: CPU only, OMP 2, peak RSS 2.65 GB, about 4 min of compute. No repository edits, no git, no MPS, no downloads.
Only train-role RGB frames were read. No dev_select frames and no labels were read.
Labels: **MEASURED** (my run or a named file), **DERIVED** (arithmetic on measured numbers), **PREDICTED**.
Verdicts: CONFIRMED / WRONG (with correction) / UNSUPPORTED.

## 0. Verdict

The algebra, the parameter counts, the worked examples and every MEASURED proxy number are **CONFIRMED**. I
reproduced them independently, and the CIs agree to within ±0.03 ln.

The headline W-SEQ-O3 proxy gain (-13.04 ln) holds up against three attacks:
* it is identical on fidelity frames from scenes absent from the statistics frames;
* it holds on all 48 frames;
* there is no GT or dev leakage.

There are nine factual errors, all minor except #6 and #7 (section 5). My new measurements support the doc's main
conclusion (O2 is the wrong objective) more strongly than the doc's own evidence does, and they refute its "over-fitting
signature" reading.

The **predictions are the weak part**:
* The -1.7 lp headline uses rel_mean, although the doc's own cross-family evidence favours rel4.
* It assumes proportional transfer from proxy to U. The only measured tap-targeted correction in the W family (E016 TRA)
  transferred at about half that rate.
* The tail-refit gain is inflated by scene overlap.

Revised **PREDICTED** values:
* W-SEQ3 vs W-ridge: about -0.5 to -1.7 lp, centre about -1.0.
* Tail fix: about -0.35 lp.

New risk (MEASURED): the O3 fc2 rows in channels with tiny gamma2 grow 10-100 times. A zero-byte gamma rescale is
recommended before any heal or export.

## 1. Derivations

| # | claim | verdict | evidence |
|---|---|---|---|
| D1 | O2 `E||W x_t - What x_c||^2 = ||(What - Wtilde) C_cc^1/2||^2 + J_irr`, `Wtilde = W C_tc C_cc^-1`, J_irr = Schur complement >= 0 | CONFIRMED | Re-derived by hand. Numerically, the relative difference is 3.0e-15 over 5 random What with 200k samples (`v_math.txt`). |
| D2 | Ridge toward a prior `What = W0 + (W C_tc - W0 C_cc)(C_cc + lam I)^-1`; it equals W when C_tc = C_cc | CONFIRMED | Gradient at the closed form is 6.6e-15. |
| D3 | Static solvers are reused with (W, C) -> (Wtilde, C_cc) | CONFIRMED (exact only for the unridged Wtilde) | The Wtilde-dependent part has the static form. With ridge-shrunk Wtilde (as implemented) the reduction is approximate, which is a modelling choice. |
| D4 | O1 = O2 with C_tc -> C_cc (Wtilde = W). O3 target `W a^t + b + gamma^-1 (y1^t - y1^c)`. O2 and O3 differ only in S_yc | CONFIRMED | Also checked against the code: `seq_w.fit`, absorb target `outt + (y1t - y1c)/gamma`. Rows are independent ridge regressions with a shared lam, so the gamma^2 weights affect only the eps choice. |
| D5 | Static width-ridge is the drift-free special case (`S_y,cK = W_K S_KK + W_P S_PK`) | CONFIRMED | Algebra. |
| D6 | PS: `P = C_a (C_a+C_b)^-1 C_b` (symmetric, equals the parallel sum), optimal W_s, `J = ||(D - G) P^1/2||^2`, `G = trunc_2r(D P^1/2) P^-1/2`, `J_min = sum_{i>2r} sigma_i^2` | CONFIRMED | Identity `C_b S^-1 C_a S^-1 C_b + C_a S^-1 C_b S^-1 C_a = P` derived by hand. Numerically: 3.4e-16. Eckart-Young optimum matched; 200 random rank-2r G never beat it; splitting G into two rank-r deltas attains it. |
| D7 | Sequential O2 PS: same with `Wtilde_u`, `C^cc_u`. The common drift correction goes into W_s at zero bytes; only `R_a - R_b` competes for rank | CONFIRMED | J depends on the targets only through `Dtilde = Wtilde_a - Wtilde_b`. Adding a common R changes J by 8.9e-16. `R_u = W_u (C^tc_u - C^cc_u)(C^cc_u)^-1` is correct. |
| D8 | PSc: the private bias refit `b_u' = W_u mu^t_u + b_u - (W_s + Delta_u) mu^c_u` matches means, and the centred lemma holds | CONFIRMED | Mean match 1e-16. |
| D9 | Cross-moment alignment of block b (`align_stats` applied to C_tc) | CONFIRMED | `tying.align_stats` applies `T C T^T` via einsum (proj) and a two-sided permutation (fc2), which is valid for non-symmetric C_tc. |
| D10 | Linearised effects: O1 keeps the teacher MLP's drift response; O2 cancels `B^mlp e` and leaves `(I + B^attn) e`; O3 also cancels `e + B^attn e` | CONFIRMED (algebra) | Small nit: the propagation Jacobian is that of fhat_k, not f_k. The difference is O(|iota||e|), not O(|e|^2). |
| D11 | `A_k > 1` means "downstream blocks amplify upstream errors" | UNSUPPORTED as stated | `A_k = E||e_k||^2 / sum E||iota_j||^2` also exceeds 1 when injections are positively correlated (coherent accumulation) with no Jacobian gain. Also, `inj` for O2/O3 blocks is measured on the teacher input, which those blocks were not fitted for, so A_k across objectives is not like-for-like. |
| D12 | Section 5 "conditions for a gain: (1) late blocks (A > 1)" | WRONG for O3 | The doc's own data contradict it. absorb_sp's relative tap gains **fall** with depth: rel1 -24.5, rel2 -17.6, rel3 -10.1, rel4 -9.3 ln (DERIVED from `result_*.json`). Its weight refits (eps = 1) sit in blocks 2-8, 12 and 17-20 (`fit_absorb_sp.csv`). Its A_k < 1 in blocks 4-8 (0.64-0.81). **Correction:** O3 cancels accumulated injections in the additive regime as well. Condition (1) applies to O2 only. |

## 2. Parameter counts (all CONFIRMED, `v_math.txt`)

* Block: 3,148,800 + 1,049,600 + 4,198,400 + 4,195,328 + 4,096 + 2,048 = **12,598,272**. Backbone 304,368,640.
* W: the plan keeps 512..3403 per block, sum 57,624 (MEASURED from `plan.npz`). 304,368,640 - 40,680 x 2,049 =
  **221,015,320** (also `summary.json` measured_backbone). Headroom to 221,021,839 = **6,519**.
* T: 2,008,064 + 2,048 + 6 x 12,598,272 = 77,599,744.
* Tied part: 9 x 12,582,912 shared weights + 29,786,112 LoRA (untied proj copies included) + 18 x 15,360 private =
  **143,308,800**. This equals the unique-storage count in `log_t_*_eval.txt`. Total **220,908,544**.
* SEQ adds 0 parameters in every variant. The tail refits replace 5 x 12,598,272 = 62,991,360 in place (logged).
* **WRONG (minor, section 4):** "B0 and B19-B23 ... exact teacher copies (63.0M params)". Six blocks are 75,589,632. The
  62,991,360 figure is B19-B23 only.
* Memory arithmetic: 238 MB / 185 MB / 319 MB / 1.43 GB. CONFIRMED.
* Naive sequential cost: 300 block evaluations per frame = 12.5 passes. CONFIRMED.
* **WRONG framing (task summary only):** "about 3 block passes per block ... against 300 block evaluations" mixes units.
  The streamed cost is about 3 evaluations per block, i.e. about 72 per frame (about 3 passes), against 300 (12.5
  passes). That is about 4 times, not about 100 times. The doc's section 8 states it correctly.
* Task-header note: the header says F9 pairs are "(1,2)..(17,18) 1-based". `tying.py` gives "9 pairs on B1..B18; B0 and
  B19-B23 untied" (0-based). The doc is right; the header's "1-based" is wrong.

## 3. Worked examples (CONFIRMED, `v_math.txt`)

**(a)**
* static 0.3000; O1 coefficient 1.0000; O2 1.2308, error 0.2654 (-11.5%).
* Lemma check 0.0346 + 0.2654 = 0.3000.
* Monte Carlo (2M draws): 0.2997 / 0.2650.

**(b)**
* r = 0: static 0.2281; O2 W_s 0.7879, P^cc 0.3939, J 0.2258 (direct evaluation also 0.2258; -1.0%).
* r >= 1: static 0.0500, O2 0.0154 (-69%).

## 4. MEASURED claims against their sources

### W family

All rows match `seq/out/result_*.json` digit for digit. CIs are from my own vectorised bootstrap (`v_boot.txt`, seed 1).

| row | doc | mine | verdict |
|---|---|---|---|
| W-ridge CPU rel_mean vs E018 MPS `fidelity.csv` (Wobs-global+ridge) | 0.0285678 | 0.028567801 vs 0.028567779; taps agree to 6-7 digits | CONFIRMED |
| teacher (O2, W_K) | +16.26 [15.53, 17.02] | +16.26 [15.54, 17.01] | CONFIRMED |
| teacher_sp | +2.87 [2.39, 3.39] | +2.87 [2.39, 3.40] | CONFIRMED |
| absorb (O3, W_K) | -12.24 [-13.46, -11.09] | -12.24 [-13.46, -11.06] | CONFIRMED |
| **absorb_sp (O3, static prior)** | **-13.04 [-14.06, -12.06]** | **-13.04 [-14.08, -12.06]** | CONFIRMED |
| absorbbias_sp | -0.95 [-1.32, -0.57] | -0.95 [-1.32, -0.58] | CONFIRMED |
| absorb_sp vs absorb; vs absorbbias_sp | -0.80 [-1.47, +0.02]; -12.09 | -0.80 [-1.47, -0.01]; -12.09 [-13.02, -11.23] | CONFIRMED |

Further checks on the W rows:
* Family deltas. absorb_sp: -12.6 / -13.0 / -13.5; teacher: +18.1 / +14.4 / +17.0. CONFIRMED. All four taps improve:
  CONFIRMED. Also, absorb_sp improves rel_mean on **48/48** frames (MEASURED).
* eps choices. teacher: 1 in blocks 11-22. teacher_sp: inf at 6 blocks. absorb_sp: inf at 12 blocks and 1 at 12 blocks.
  All CONFIRMED (`fit_*.csv`).
* Per-block held-out sums. 0.834 / 1.014 (teacher), 0.909, 1.072, 0.994. Arithmetic CONFIRMED. The interpretation is
  attacked in section 6.
* Drift table (inj, acc, A_k for the 15 listed blocks), the W-ridge -> absorb_sp drift numbers, A_24 3.44 -> 2.88 /
  1.86 / 3.07, the tap values 0.0104/0.0294/0.0521/0.0224, and the input drift along the teacher prefix: all CONFIRMED
  (`drift_summary.py` rerun; `fit_teacher.csv`).

### Tie family

| row | doc | mine | verdict |
|---|---|---|---|
| staticTail | rel_mean -0.55 [-0.72, -0.40]; rel4 -10.94 [-13.07, -8.59] | -0.55 [-0.72, -0.40]; -10.94 [-13.08, -8.58] | CONFIRMED (but see section 5) |
| staticB | -3.42 [-3.71, -3.12]; rel4 -0.53 | -3.42 [-3.70, -3.11]; -0.53 [-1.83, +0.82] | CONFIRMED |
| seqT eps 1e-2 | +197.6 [194.8, 200.4]; rel4 "+341" | +197.58 [194.85, 200.38]; rel4 **+342.65** | CONFIRMED; **WRONG (trivial)** rel4 is +342.6 |
| seqT eps 1 | +157.5 [154.7, 160.4]; rel4 +322.9 | +157.50 [154.66, 160.49]; +322.91 | CONFIRMED |
| seqT+tail | +179.8 | +179.83 [177.18, 182.50] | CONFIRMED |

Further checks on the tie rows:
* 7.2-fold: 0.56330/0.07810 = 7.21. CONFIRMED.
* Target shifts (`tieinfo_*.csv`):
  * eps 1e-2: pair 3-4 rel_change 0.13-0.32; pair 17-18 1.07-1.73 (whitened 0.25-0.90).
  * eps 1: pair 17-18 0.20-0.27 (whitened 0.17-0.60).
  * PS J at 17-18 fc1: 17.0 vs 75.8.
  * All CONFIRMED. Pair 1-2 has zero shift (no drift after the untied B0), as expected.
* Residual fractions against E020 `waterfill.csv`:
  * The three quoted pairs are CONFIRMED.
  * Over all 34 (pair, matrix) entries the median |diff| is 0.005. The worst cases are proj matrices: 5-6 proj 0.384
    vs 0.261, and 3-4 proj 0.756 vs 0.668.
  * J_total ratio 0.97-1.75 ("1.0-1.7", CONFIRMED).
* Tie input drift is about 2.6-3.4 times W-ridge's at blocks 9-17. "3-4 times" is roughly right.
* Cross-family table: W-bc 0.11986 / 0.09253 (E014 `fidelity.csv`, Wflap-uniform+bc, same 48 fidelity ids), W-ridge
  and in-house tie: CONFIRMED.
  * Caveat (the doc acknowledges it): the +6.18 lp belongs to the harness build (E020 statistics), not to the in-house
    build whose rel values are listed.
  * One metric of five matching a 3-point order is weak evidence (chance 1/6 per metric).

### Cost and RSS

* Fit and eval timings and RSS: mostly CONFIRMED from the logs.
* **WRONG (minor):**
  * Section 8 says "any evaluation 2.89 GB". The measured maximum is 2.97 GB (`log_t_seqTTail_eval.txt`; section 12 is
    right). That is above the scripts' own 2.9 GB guard (applied only in fit) but below the 3 GB cap.
  * "Tail refits 12-37 s per block": measured 14 s (seqTTail) and 35-48 s (staticTail, contended).
  * "Tie evaluation 3.3-9.3 min": seqT eps 1 took 3.1 min.
* **WRONG (minor, section 12):** "13 validation frames for eps (about 4 groups per family)". `ridge_split.csv` has 7
  validation groups in total (3/2/2), disjoint from the 19 fit groups.

## 5. Leakage audit

* **GT:** none. `harness.rgb_input` reads only the RGB array. Every target is the teacher's own stream.
* **dev_select:** none. E018 `frames.csv` has 96 train-role frames (48 stats + 48 fid). Their 33 groups do not overlap
  the 26 dev_select groups (0 overlap; the 104 dev ids are absent).
* The **eps selection** uses the stats-frame fit/val split (group-disjoint). The fidelity frames are frame-disjoint
  from the stats frames.
* **Scene overlap (not mentioned in the doc).** 37/48 fidelity frames (21/28 groups) come from groups that also supply
  statistics frames. MEASURED effect on the gains (`v_overlap.txt`, group bootstrap):
  * W absorb_sp rel_mean: in-group -13.03, new-group -13.08, difference +0.06 [-1.68, +1.73]. **Robust.**
  * W absorb_sp rel4: -9.38 vs -8.75. Robust.
  * **T staticTail rel4: in-group -12.43, new-group -5.65, difference -6.79 [-14.12, -0.61].** The full-width fc2 refit
    of the untied tail picks up scene-specific drift. dev_select scenes are all new, so the new-group value is the one to
    use.
* **Selection on the reporting frames.** The headline prior (_sp over W_K) was chosen on the same fidelity frames, with
  a difference of -0.80 [-1.47, -0.01]. The optimism is at most about 0.8 ln.
* The bootstrap covers frame and group resampling only, not refit variance (the doc states this).

## 6. New measurements that change interpretations

**6.1 O2's held-out local error (MEASURED, `v_local_teacher.txt`; 48 fidelity frames, held out from the fit).** On
the O2 refit's own drifted prefix, against its own target (teacher fc2 output), the retained O2 refit (W_K prior) beats
the static arrays in both unit systems. Summed over blocks:
* fc2-output units: 0.891;
* residual-stream units (gamma2^2 weights): 0.880;
* every block is <= 1.

So the doc's reading of its 13-frame validation sum (1.014) as an "**over-fitting signature**" is **WRONG**. That
comparison is biased toward static: the E018 static arrays were refitted on all 48 stats frames, including the 13
validation frames (widthprune docstring, plan.log). The SEQ candidate used only the 35 fit frames.

The O2 refit generalises locally (-12% in stream units) and still worsens the taps by +16.3 ln. This rules out the
alternative that the 9% local gain was an artefact of unweighted units. It supports the doc's conclusion that **O2 is
the wrong objective, not a poorly estimated one**, more strongly than the doc's own argument does.

**6.2 O3's local error (MEASURED, `v_local_absorb_sp.txt`).** Held-out stream-unit ratio: sum 0.987, mean 0.962. Most
of the reduction is in blocks 2-8 (0.91-0.93) and block 17 (0.835). This CONFIRMS "O3 barely changes its local error
yet improves the taps".

**6.3 The tie O2 failure as "the same mechanism, not only an estimation artefact": UNSUPPORTED.**
* No held-out / in-sample separation was run.
* The rejected seqT applications were deleted, so it cannot be tested now.
* The near-zero whitened shift alongside a 13-32% raw shift at pair 3-4 points to low-variance-direction estimation
  error. The large whitened shifts at 17-18 point to the objective. Both contribute, and neither has been isolated.

**6.4 Conditioning of the O3 weights (MEASURED, `v_wmag.txt`).**
* The O3 target divides by gamma2, whose minimum is 5.7e-7 to 5.3e-5 in blocks 1-8. In blocks 2-5 of absorb_sp:
  * `||Delta W||/||W_static||` is 6.2-13.7;
  * max |W| is up to 61 (static <= 0.45);
  * fc2 biases reach 158 in block 4, and 84.7 in block 1 (bias only).
* In stream units the changes are small: max |gamma ΔW| <= 0.013.
* This is exact in fp32. It is a real risk for fp16/bf16 inference and for using W-SEQ3 as a heal initialisation (the
  SEQ-1 "Use" clause), because of Adam or weight-decay interactions.
* **Zero-byte fix:** rescale `gamma_c -> gamma_c s_c` and `fc2 row c, b_c -> / s_c`. This is an exact reparametrisation.
  Apply it before any heal or export. The same applies to `seq_tb.py` bias absorption, which also divides by gamma.

## 7. Attack on the predictions

**Circularity.** None in the strict sense:
* no SEQ U value and no dev frame enters any fit;
* the slope uses two MEASURED W rows (E014 W-bc, E018 W-ridge).

However, the "through-origin slope 483" is anchored on the control itself. It reduces to "lp scales with rel_mean", so
it is an assumption, not a calibration. The range -1.2 to -2.2 spreads two rules; it is not an uncertainty interval.

**Arithmetic.** CONFIRMED (`v_math.txt`):
* slopes 585.6 / 482.7 / secant 617.8;
* absorb_sp Δrel -0.00349 -> -1.69 to -2.16;
* rel4 rule -1.22;
* the other rows' arithmetic matches.

**Choice of tap.** The doc's own cross-family evidence says rel4 is the only tap that orders U correctly. Yet the
headline uses rel_mean, whose absorb_sp gain is driven by the early taps (rel1 -24.5 ln vs rel4 -9.3). **Correction:**
rel4 (-1.2) should be the centre.

**Transfer rate (DERIVED from E016 `eval_i.log` and `report.txt`).** TRA is a closed-form correction fitted to match
the teacher at the taps. It cut the post-final-norm tap error by a factor of 0.573 (100 ln -55.7). U moved +70.19 ->
+55.62 = -14.57 lp, against -29.96 lp under the same proportional rule: **a transfer of 0.49** (0.43 on the last tap).
* Caveat: TRA's metric is post-final-norm tap MSE, not the LN proxy.
* Caveat: TRA's ratios were selected on the fidelity frames, which biases its proxy gain upward, i.e. the true transfer
  is lower still.

**Revised PREDICTED values (U lp, paired vs control):**
* **W-SEQ3 vs W-ridge: -0.5 to -1.7, centre about -1.0.** The bounds are the rel4 rule x 0.43-0.49 and the doc's
  rel_mean point.
* W-SEQ2-teacher: +0.3 to +3.6 (doc). I keep it; the direction is supported by section 6.1.
* **T tail fix:**
  * 6.18 x (new-group rel4 ratio - 1) ≈ 6.18 x (-0.055) = **-0.34**;
  * x 0.5 transfer: about -0.2;
  * the doc's -0.64 uses an overlap-inflated proxy.
* T bias absorption: -0.0 to -0.2 (doc). I keep it.

**Resolvability ("same-mask paired half-width 2-4 lp", PREDICTED by the doc): UNSUPPORTED.**
* In the E018 `comparisons.csv` within-family paired reads, the 90% half-widths are 0.24-0.45 x |effect|:
  * ps+wf vs ps: 11.79 ± 5.27;
  * ps vs meanC: 19.83 ± 7.6;
  * ridge vs bc: 56.4 ± 13.4.
* If that scaling extends to small, uniform effects (absorb_sp improves 48/48 proxy frames), then a -1.0 lp effect
  would carry about ±0.3-0.5 lp (PREDICTED). Its sign would be resolvable.
* But at my revised centre it would most likely **fail SEQ-1's adoption threshold (Δ <= -1.0)** and come out
  "inconclusive".
* Consider either lowering the threshold before registration (for example Δ < 0 with UB < 0, since the change is zero
  bytes), or reading SEQ-1 only after a heal (E017-type), where it serves as an initialisation.

## 8. Corrections list (for the owner of SEQ_derive.md)

1. Section 12: there are 7 validation groups in total (3/2/2), not "about 4 groups per family".
2. Section 4: six untied blocks = 75,589,632 parameters. 63.0M is B19-B23 only.
3. Section 8: the evaluation peak RSS is 2.97 GB, not 2.89. Tail refits took 14-48 s, and tie evaluations 3.1-9.3 min.
4. Section 10 table: the seqT eps 1e-2 rel4 Δ is +342.6.
5. Section 9: the "held-out 1.014 = over-fitting signature" reading is wrong. The comparison favours static, and on 48
   held-out frames O2 cuts its local error by 11-12% (section 6.1).
6. Section 5: "conditions for a gain: (1) late blocks (A > 1)" does not hold for O3. Its gains are largest at the
   earliest taps.
7. Section 5: A_k > 1 does not isolate amplification; coherent accumulation also produces it.
8. Add the scene-overlap caveat. The W headline is robust to it; the tail fix is about half as large on new scenes.
9. Section 10 headline: centre the prediction on the rel4 rule and apply a transfer of about 0.5 (E016). The prediction
   becomes about -1.0 (-0.5 to -1.7).
10. Before any heal or export: apply the zero-byte gamma2 rescale to the O3 fc2 rows (section 6.4).
