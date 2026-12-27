### Amendment 26 (2026-12-25 11:53 -0500): E021 R1 re-plan; VOD-E027 (tied heads heal, mask weight capped); VOD-E028 (GT-free scale-head refit); VOD-E029 (R1 decomposition, descriptive). Registered before any E021 R1, E027, E028 or E029 data, and before their code is built.

**Design record.** experiments/VOD-E022_diag/DESIGN_E022_next.md (sha256 72a65d3be4e7edec), with VERIFY.md; both are archived with SHA256SUMS. Where the two differ, VERIFY.md's corrections apply.

1. **Basis** (measured, dev_select; diagnostics only where marked).
   - (a) Diagnostic: swapping in the teacher's per-image scale-head output ℓ gives U +0.9 to +1.2 lp for the zero-shot tied rows T0, TB0 and TB0r (actual +6.2 to +7.3). It does not hold for healed tied rows (b1@u250 +8.1). K stays at +4 to +7 lp.
   - (b) Geometry gains without U gains are supported for b2 (K −11.8 [−19.3, −4.2]) and TB0r − T0 (K −2.5 [−4.9, −0.2]). E022a's K and Kc changes are not supported (CIs include 0).
   - (c) A constant +2 lp shift lowers the teacher's own U by 2.43 lp on dev_select (interference).
   - (d) The heads-loss weights came from a 4-frame all-Taskonomy reference batch (mask KL ≤ 2.3e-7), which set w_mask = 100. The mask term was 68.5 % of b1's summed weighted loss.
     - Representative calibrations still give w_mask ≈ 95–100 on heal epoch-1 terms, or ≈ 60 for R1's reference on the full train set.
     - Only an explicit cap brings it near 1.
   - (e) Disk precondition done:
     - 6.763 GB of campaign-owned files deleted, with sha256 recorded (events, scratch_cleanup).
     - All dumps kept.
     - assets.footprint 16.415 GB against the 25 GB cap: headroom 8.6 GB ≥ the 7.0 GB R1 gate.
2. **Code identity.** R1 runs under the live identity at its start: a793bdb9…, the harness MPS float64 fix logged as code_fix. That fix touches harness.mlp_errors only, so per Amendment 25 §5, R1's guards G1/G2 stand in for an R0 repeat.
   - No vodepth change until R1's last invocation ends.
3. **E021 R1 subjects and order.** This replaces the Amendment 20 §5 list and Amendment 25 §5's ordering.
   - Order: vitl (S_L); S_T = tied T0 (`tied:VOD-E014_harness_plan:ps:map=VOD-E020_wf_ps/rank_map.json`); S_B2 = `heal:VOD-E022_b2_heal_width_heads@u0250`; S_Wr = `width:VOD-E018_wridge_plan`; S_W = `width:VOD-E014_harness_plan`, last.
   - The E017 arms are withdrawn before any data.
   - `--weight-ref SW-Wflap-uniform+bc`. The Amendment 20 §1 weight rule is unchanged (w_mask 100): one change at a time, and the cap is tested in E027.
   - Execution: invocations with `--stop-after-updates 2000`, then `--resume`. This is procedural.
   - Guards:
     - G1: S_L loss is exactly 0 at every update, and `heads_are_teacher` holds.
     - G2: each subject's u0 read equals its reference row in every scored column.
     - A G2 failure makes that subject descriptive. G1 failing, or G2 failing on ≥ 2 subjects, voids R1.
4. **E021 R1 hypotheses.** U raw, paired, UB < 0, one-sided 95 %; u1000 is the registered read.
   - Primary: H21a (gate); **H21b-T** S_T@u1000 < S_T@u0; **H21e** S_B2@u1000 < S_B2@u0. Re-designated from S_W (W-bc), which H18a superseded.
   - Secondary:
     - H21b and H21c on S_W;
     - H21c-T (S_T vs ViT-B);
     - H21b-Wr;
     - H21f: S_B2@u1000 < S_Wr@u1000;
     - H21g: S_T − S_Wr at u1000, reversed iff LB > 0;
     - the K and Kc versions of H21b-T and H21e.
   - Analyses: `headfit analyze --h21 L=…,W=…,T=…,B2=…,Wr=…`. H21f and H21g come from `harness analyze --h17 A@u1000,B@u1000 --h17-early u0250 --h17-zero u0000`.
   - Use lines as in the design record §4.2.
   - S_B2 was selected for its dev K gain; the primaries are read without multiplicity correction. Both facts are stated with the result.
5. **One code merge after R1 ends:**
   - `--mask-weight-max` (heal, headfit); default None = current behaviour bit for bit;
   - `scalefit.py` (E028 run, E029 compose, analyze);
   - `teacherdist.py`, GT-free teacher distances, descriptive;
   - optionally a TB0 subject (block-0 splice) in headfit/scalefit. It is admitted only if its frozen read reproduces the harness E023 TB0 row bit for bit. Then TB0 joins E028 as a secondary subject.
   - The merge must re-read one E023 row and b1@u0 bit-identically and pass the full test suite. A new identity and snapshot are recorded.
6. **VOD-E027.** b1's command with `--mask-weight-max 1` as the only change.
   - Guards:
     - G27a: terms_u0 equal b1's, and the weights equal b1's except mask = 1.
     - G27b: the u0 read equals b1@u0 in every scored column.
     - G27c: the Amendment 24 control-equality gate.
   - **H27a (primary, U):** E027@u250 < b1@u250, UB < 0; refuted iff LB > 0. The CI covers dev sampling only, not optimisation variance; this is stated with any attribution.
   - H27b (U) and H27c (K): E027@u250 < E027@u0.
   - Falsifier of the mask-weight explanation: H27a point ≥ 0 and the dev |Δℓ| change (u250 − u0) LB > 0.
   - Use as in design record §4.1. The Amendment 21 "H22b fails / H22a holds → trust region" branch is suspended only if H27a is supported.
   - E027w (b2 plus the cap; non-inferiority UB ≤ +2.0 lp in U and in K) runs only if H27a is supported, after a disk check.
7. **VOD-E028 (scale-path refit, SPR).** Ridge refit of `scale_head[-1]` toward the teacher's ℓ.
   - Data: the 132 train frames × 8 views (view 0 = the harness input; views 1–7 = heal augmentation via `heal.augment_moge`).
   - Regulariser: λ‖w − w0‖². λ is chosen by leave-one-group-out CV over the 33 train groups.
   - Zero added parameters; no GT; no dev frame in any fit.
   - Control arm SPRb: bias only.
   - Train gate G28: CV rms(SPR) ≤ 0.90 × CV rms(SPRb). If it fails, the row is not read.
   - Pipeline controls (E028 is void if either fails):
     - vitl+SPR ≡ L, with max |Δ raw| ≤ 1e-6 on per_image.csv;
     - U oracle of +SPR equal to the frozen row's within 1e-6 relative on per_image.csv (1e-4 on dump-based analyses).
   - The φ_S check is stated as vitl against E003 L1200_train, and students on dev frames against their frozen reads.
   - Subjects: T0 (primary), b2@u0250, W-ridge u0, and TB0 if admitted under 5.
   - Hypotheses, U raw, UB < 0:
     - **H28a (primary):** T0+SPR < T0.
     - H28b: T0+SPR < T0+SPRb.
     - H28c: on b2.
     - H28d: on W-ridge.
   - Falsifier: G28 passes, but dev rms Δℓ ≥ 0.95 × the frozen row's.
   - Use as in design record §4.3. A parity claim requires the confirmation cohort, read once (Amendment 23 R5).
8. **VOD-E029 (descriptive).** R1's u1000 heads composed scale-only and dense-only for S_T, S_B2 and S_Wr.
   - Δ(x) = lp(x) − lp(X@u0); `encoder.output_projections` counts as dense.
   - "Scale path dominant" iff |Δ(scale)| > |Δ(dense)|. The two need not add up.
9. **Reporting rule.**
   - Every heal or scale-path result reports U together with K, Kc, U oracle and the GT-free teacher distances |Δℓ| and |Δφ|.
   - "Healing toward the teacher" needs a distance change with UB < 0.
   - If U and K disagree, the result is labelled interference-confounded (1c), and no U-only Use line is applied to a route ranking.
10. **Order.** One MPS job at a time; no CPU job above 3 GB during an MPS job.
    - E024 (running) → E024 analysis → E021 R1 (3 invocations) → merge → E027 → E027w (conditional) → E028 → E029.
11. **Deferred.**
    - Spending the remaining 474 MB download budget on more train groups: an amendment follows only if E028 shows G28 passing without dev transfer.
    - HYB221 as an E028 subject, if E024 adopts it: needs a follow-up amendment.
12. **Predictions** (not measured; for calibration only):
    - H27a −2 [−6, +1], P ≈ 0.35; H27c supported.
    - H21b-T inconclusive in U, with K improving; H21e |point| ≤ 5.
    - H28a −2.0 [−3.7, −0.3], P ≈ 0.45; P(|T0+SPR vs L| ≤ 3) ≈ 0.15–0.2.

### Amendment 27 (2026-12-25 12:09 -0500): HYB221 enters the follow-up; E028 adds HYB221; the scope of parity claims. Registered after the E024 analysis and before any HYB221 follow-up code or data.

1. **E024 result.**
   - Registered reading:
     - H24a inconclusive: HYB221 − T0 U −4.38 [−9.85, +1.20].
     - H24b inconclusive: HYBiso − T0 +9.35 [+0.78, +19.08].
     - No registered Use fires; T0 stays the E024 control.
   - Descriptive (dev_select, exposed, home-field; not a parity claim):
     - HYB221 vs L: U +1.80 [−4.20, +7.33], K +1.59 [−3.25, +5.47], Kc +0.71.
     - HYB221 − T0: U oracle −9.33 [−14.04, −4.16], K −10.78 [−15.38, −6.54], Kc −14.04 [−18.30, −10.00].
     - HYB221 total parameters 248,061,327 (−25.03 % vs MoGe-2 ViT-L).
2. **Selection.** HYB221 is designated the lead candidate for follow-up experiments. T0 remains the registered control.
   - Basis: the descriptive evidence in 1. It is selected on dev_select readouts (oracle, K, Kc) that were not its registered primary. This selection is disclosed with every later HYB221 result.
3. **E028 adds HYB221.**
   - Subject: the E024 HYB221 construction (T0 map + composed.json cap plan + the E018 W-ridge block-0 splice), built inside scalefit.
   - Admitted only if its frozen read reproduces the E024 row `vitl-F9r101w+ps+rm1d9abaa5e2+mp4236ae27d8+wb0` bit for bit in every scored column. If it is not admitted, H28e is not run.
   - **H28e (co-primary with H28a):** lp(HYB221+SPR) − lp(HYB221) in U raw, UB < 0.
     - The two primaries are read without multiplicity correction; this is disclosed.
     - Prediction (not measured): point −1 to −3 lp. HYB221's U gap is mostly ARKitScenes (+13.5), and its mean |s_i| (0.051) is below the teacher's (0.061).
   - Same G28 train gate, SPRb control and pipeline controls as in Amendment 26 §7.
4. **Code.** The HYB subject support (and TB0) is built in staging after the current Amendment 26 build. It merges with it after R1 ends.
   - Existing paths must stay bit-identical.
5. **Scope of parity claims.** On this Mac campaign, reading dev-estimate or the confirmation benchmarks is out of scope (§2). So "nominate for confirmation" in Amendments 23 and 26 means: nominate the single adopted candidate for the GPU-side confirmation read (P6), which needs owner approval.
   - No parity or generalisation claim is made from dev_select.
6. **Later.** A heads-objective heal of HYB221 (with the E027 outcome deciding w_mask) is planned as VOD-E030. It is registered by its own amendment after E027 and E028.

### Amendment 28 (2026-12-25 15:32 -0500): E021 R1 result; one merge of the Amendment 26 and 27 code; decisions on the merge manifest; E028 subject list. Registered after the R1 analyses and before any merge, E027 or E028 code run or data.

1. **E021 R1 result.** Identity a793bdb9. 3 invocations, rc 3 / 3 / 0. No deviations.
   - **Guards.**
     - G1 passes: S_L's loss is exactly 0 at all 1,000 updates, and heads_are_teacher holds at u0, u250 and u1000.
     - G2 passes: the u0 reads of S_T, S_B2, S_Wr and S_W are identical to their reference rows in every scored column.
   - **Primaries.**
     - H21a supported (exactly 0).
     - **H21b-T refuted:** S_T u1000 − u0 = U +4.56 [+1.67, +7.01], mostly Argoverse2 (+13.8). K +0.61 [−1.60, +2.52] and Kc −1.05 [−2.91, +0.90], both inconclusive.
     - **H21e supported:** S_B2 u1000 − u0 = U −3.78 [−5.58, −1.59]; K −2.29 [−4.28, −0.16].
   - **Secondaries.**
     - H21b supported: −34.98.
     - H21c refuted: S_W vs B +21.52.
     - H21c-T inconclusive: −2.96 [−14.30, +6.64].
     - H21b-Wr inconclusive in U (−3.15 [−11.76, +6.38]); K −11.23 and Kc −13.20 are supported.
     - H21f inconclusive: −1.40 [−4.51, +1.56].
     - H21g not reversed: T − Wr = +0.10 [−8.22, +6.94].
   - **Uses.**
     - H21b-T is not supported, so joint head distillation does not enter the GPU recipe on this evidence.
     - The registered scale-path use ("H21b-T fails while its K version holds") does not fire as worded, because the K version is inconclusive. E028 and E029 proceed as registered.
     - No H21f or H21g use fires.
   - **Descriptive.** Oracle reads move by ≤ 1.5 lp for S_T, S_B2 and S_Wr. Head re-fit changes scale behaviour, not shape.
2. **One merge.** As Amendment 27 §4 requires, the Amendment 26 build (vodstage4) and the HYB build (vodstage5) are merged together, from vodstage5, as exactly eight files:
   - heal.py, headfit.py, scalefit.py, teacherdist.py;
   - tests/test_heal.py, test_headfit.py, test_scalefit.py, test_teacherdist.py.

   The merge happens before E027. The expected identity is a1671169fff1c23289e5eefbf12420f2b02dd688b78a5c9f931ab354f7569c8f. E027, E027w, E028 and E029 all run under this one identity.
3. **Merge checks.**
   - Live suite, CPU, run with no MPS job running.
   - C1: the E023 W-ridge row is re-read with `--no-controls`.
   - C2: b1@u0 is re-read with `--controls off`, as a separate run before E027.
   - Both must be a1671169fff1c23289e5eefbf12420f2b02dd688b78a5c9f931ab354f7569c8fICAL in every scored column. Otherwise STOP: no Amendment 26–28 run starts.
   - Record names: VOD-A26merge_wridge_reread, VOD-A26merge_b1u0_reread, VOD-A26merge_logs.
   - Each re-read's per_image.csv and records are kept. Its feature dumps (scratch) may be deleted after recording.
4. **E027 guards.**
   - **G27a** fails: stop E027 before its first dev read. Record it. No H27 read; E027w is not run.
   - **G27b or G27c** fails: as registered, H27a is descriptive only.
   - **H27b/H27c:** read from the gated mixed analysis (the Amendment 24 mapping; precedent H22a′).
5. **E028.**
   - **Subjects, in order:**
     1. vitl;
     2. S_T = tied:$X/VOD-E014_harness_plan:ps:map=$X/VOD-E020_wf_ps/rank_map.json;
     3. S_B2 = heal:$X/VOD-E022_b2_heal_width_heads@u0250;
     4. S_Wr = width:$X/VOD-E018_wridge_plan;
     5. TB0 = the S_T spec + wplan=$X/VOD-E018_wridge_plan:wname=Wobs-global+ridge:wblocks=0;
     6. HYB221 = tied:$X/VOD-E018_wridge_plan:ps:mlp=$X/VOD-E024_composed_cap/composed.json:wplan=$X/VOD-E018_wridge_plan:wname=Wobs-global+ridge:wblocks=0.
   - **HYB221's plan directory is VOD-E018_wridge_plan, as E024's `--plan`.** It has the same 48 statistics frames as VOD-E014_harness_plan, and it is the only one that records the hyb split (moments_meta.json).
   - **References** (as in the A27 merge addendum §5):
     - S_T → $X/VOD-E018_wbc_eval/vitl-F9r101w+ps+rma7b4c1693e_dev;
     - S_B2 → b2's u250 heal read;
     - S_Wr → $X/VOD-E018_ladder_eval/vitl-W2401+ridge_dev;
     - TB0 → $X/VOD-E023_eval/vitl-F9r101w+ps+rma7b4c1693e+wb0_dev;
     - HYB221 → $X/VOD-E024_eval/vitl-F9r101w+ps+rm1d9abaa5e2+mp4236ae27d8+wb0_dev.
   - The subject list and references are used from the first invocation.
   - **Admission rules.**
     - Admission is checked first on the backbone sha256, in the fits phase, before any feature extraction.
     - Then the frozen read must be bit-identical to its reference.
     - A subject that is not admitted gets no fit and no reads, and its hypothesis is not run.
   - **Sequence:** `--fits-only` → read `p1_forecast` → `--resume`. If at_risk is true, stop and amend before any dev read.
   - **Consequences now registered** (from the scalefit review):
     - a failed vitl φ check against E003 voids E028;
     - a failed student φ dev check makes that subject descriptive.
   - **H28e** as in Amendment 27 §3. TB0's role stays secondary (H28-TB0).
   - **Admission order for HYB221.** HYB221 is built and admitted in the fits phase before the teacher pass. This is accepted. Runs without HYB keep the old order.
   - **Rebuild-mismatch risk, accepted.** If HYB221 is admitted in the fits phase and its reads-phase rebuild differs, the whole run is refused. T0 and TB0 behave the same way. That refusal voids H28a too, and it is recorded as such; there is no re-run on this identity without an amendment.
   - **MPS determinism.** Whether the fc2-input moment pass repeats exactly on MPS is untested. F1 admission is that test.
6. **E029** subjects: S_T, S_B2 and S_Wr only (Amendment 26 §8).
7. **Teacher distances (teacherdist).**
   - The bootstrap RNG labels are `diag|A|B|family|metric`, and this scheme is recorded.
   - **Registered row set (TD1):** each run's own reads plus its own controls.
   - **Descriptive only:** cross-identity distances (TD2), and any train-split rows. Neither is labelled "mechanics registered".
8. **Mask-weight cap, minor points.** The headfit/heal behaviours left open by the review are kept as built: a cap together with `--loss-weights unit`, no floor below 1/R, and the generic message for a hand-edited cap. None affects E027.
9. **Disk.**
   - Footprint at registration: 19.37 GB of the 25 GB code cap; scratchpad 1.6 GB.
   - Before E027w, and if needed before E029, delete ledger-listed teacher_eval feature dumps of finished, recorded rows. Their per_image.csv records stay in the campaign directory.
   - Each deletion is recorded as a scratch_cleanup event with sha256s.
10. **Order.** Merge (M0–M4) → C1 → C2 → M6 → E027 → E027w (conditional) → E028 → E029. Then a review of E028 and a VOD-E030 registration (a heads-objective heal of HYB221) by its own amendment.
