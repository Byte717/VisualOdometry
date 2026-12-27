# CURRENT STATE — campaign v5_macos_20261216 (session 1 COMPLETE)

Updated 2026-12-16 20:35. Status: all planned experiments D000–D009 executed; report written (`INVESTIGATION_REPORT.md`, rebuilt by `src/make_tables.py && src/build_report.py` from `src/report_template.md`).

## Resume checklist
- Environment: `source /Users/Shared/Code/Globals/globalEnv/bin/activate`; no packages were installed/changed. MoGe/utils3d pinned sources are in `third_party/` (added to sys.path by `depthModelMax/v5/backend.py::add_pinned_moge`).
- Code: commit `ca4328a` = snapshot of code identity 513aec99a38a1095; campaign code in commit 327f17d (code identity now 901f997b10503270 = 513aec99… + 4 additive modules). `DepthModelMax_Research/` is untracked by design.
- Tests: `python -m pytest -p no:cacheprovider depthModelMax/v5/tests` -> 63 pass.
- Data: `.scratch/v5_macos_20261216/cohort/` (645 MB, retained deliberately; 200 images). Archives and source clones deleted. Ledger: 2,437,784,663 bytes downloaded, peak scratch ~3.0 GB.
- No background jobs are running. No checkpoints were created.

## Key results (details in the report)
- V5 ViT-L adaptation leaves geometry unchanged (aligned -0.06 %..0 %); delta_g uncorrelated with oracle (r -0.06/-0.10); raw AbsRel +1.7 %..+6.5 % (unknown), +5.9 %..+10 % (known).
- Oracle per-image scalar: composite AbsRel 0.1186 -> 0.0417. Prior-only corrections recover <= 13 %.
- Focal estimate -> depth scale elasticity 0.74-0.87; DIODE focal biased low 19 %/11 %; camera features unused by the heads.
- LM focal/shift solver fails on large positive shift (synthetic); constrained solver in `depthModelMax/v5/geometry.py` fixes it; no failure on real local checkpoints.
- Tokens: <= 0.6 % mean scale effect, <= 2.3 % shape.
- Loss: relative SmoothL1 optimum is -sigma^2 (Bayes-optimal for AbsRel), not the KITTI regression cause.

## Open
See report §L and NEXT_EXPERIMENTS.md.

## VO-Depth Mac measurement session (2026-12-24/25, in progress; updated 11:55 -0500 )

Registered plan: experiments/VOD-PREREG.md, amendments 1–16 plus the 11-erratum. sha256 values are in events.jsonl. The hand-typed header times of amendments 11–14 run ahead of the clock; the event timestamps are authoritative.
Code: research_reset/vodepth/. Latest snapshot: VOD-code_snapshots/vodepth_20261225T0210.tgz (43e8241c…), which includes the merged ALG tracks A–E, calib.py and harness.py with TRA.

**Probe-level results (P1d ridge probe G, lower is better; L 0.2309, B 0.2385).**
- E010, clean zero-shot at matched trunk size: T1 0.2500, T2 0.2416, T3 0.2434, W1 (MLP 2401) 0.2298, W2 0.2404.
- E015 width ladder: k2048 0.2337 (total 230.8M), k1536 0.2427, k1024 0.2716.
- E013 calibration: C1 null 0.4908, C2 random-init ViT-L 0.4876.
  - Normalised excess: B 3.0%, T2 4.2%, W1 −0.4%, D17 11.2%.
- **The probe compresses the scale. Amendment 11's use says: probe too lenient to rank routes.**

**Real-metric results.** These run through the frozen MoGe-2 ViT-L heads, 104 dev_select frames, U readout, raw AbsRel log ratio vs the unpruned teacher L, in log-points (100·ln ratio; see units_clarification event).
- E014: W2401 zero-shot +70.2 log-points [53, 88], i.e. AbsRel ×2.02; vs ViT-B +56.5 lp (×1.76). H14a refuted; H14b: W worse than B.
- E016 TRA (closed-form tap re-alignment folded into the teacher projections; identity prior): +55.6 lp [33, 75] (×1.74). H16a refuted, H16b worse than B, H16c control exact.
  - The zero-prior TRA damaged the control by +20.7 lp (×1.23). That confirms Amendment 14.
- Controls reproduce E003 exactly.

**E018 (zero-shot, no training, trunk 220.9–221.0M, −27.4%; U raw AbsRel vs L in log-points, then vs ViT-B).**
- T-ps+wf (PS-tie + water-filled ranks): **+6.18 [0.49, 11.44] / −7.52 [−18.07, +1.88]**. Best row.
- W-ridge (OBS-global, ridge/Schur compensation): +13.79 / +0.10.
- T-psc +16.55; T-ps +17.96; T-meanC +37.79; W-bc +70.19.
- Verdicts: H18a supported (ridge −56.4 vs bc), H18b supported (psc −21.2, ps −19.8 vs meanC), H18d supported (wf −11.8 vs ps). H18c inconclusive: T-ps+wf − W-ridge = −7.6 [−16.7, +1.2].
- Controls reproduce E003 exactly (max diff 0.0).
- E017 arms: width = W-ridge (Wobs-global+ridge, VOD-E018_wridge_plan); tied = T-ps+wf.

**E017: paired heal; tap-fidelity L_heal, lr 2e-4, 250 updates, about 28M trainable. It DEGRADED both arms.**
- Tied T-ps+wf (U vs L): u0 +6.18 → u100 +38.54 → u250 +22.96.
- Width W-ridge (r88, 27.77M trainable): u0 +13.79 → u100 +21.43 → u250 +19.32.
- H17a inconclusive (width − tied at u250 = −3.6 [−10.0, +2.5]), so both routes go to a GPU pilot.
- H17b refuted under the Amendment 18 reading (+19.32 > 18.23).
- H17c: tied supported, width inconclusive.
- The S0-budget slope use is void: both arms ended worse than their u0 reads.
- Causes under test in E022: step size (the tied loss rose during warm-up), and objective mismatch (the width arm's tap error improved while AbsRel worsened).

**E022a/a2: same arms at lr 2e-5, tap L_heal** (cross-identity reads; Amendment 24 control-equality gate passed).
- Tied, U: u0 +6.18 → u100 +8.34 → u250 +8.95.
  - H22a supported: −14.0 [−20.5, −7.9] vs E017 tied@u250.
  - H22a′ not supported: +2.8 [−0.3, +6.1] vs its own u0.
  - K and Kc improved (12.4→10.4, 14.8→12.0).
- Width, U: u0 +13.79 → u100 +20.13 → u250 +21.68.
  - H22a2 not supported: +2.4 vs E017.
  - H22a2′ refuted: +7.9 [+0.6, +15.5] worse than its own u0.
- Reading: the step size caused the tied arm's collapse, but tap L_heal never beats the closed form. U (predicted focal) degrades while K/Kc can improve, which implicates the focal/CLS path.

**E022b (heads objective, lr 2e-5; identity c346f9fc).** Registered A1 analysis in VOD-E022_heal_b_analysis.

| Arm | U vs L, u0 → u100 → u250 | Paired u250 vs u0 |
|---|---|---|
| b1, tied | +6.18 → +10.23 → +9.80 | U +3.62 [−1.57, +7.81] |
| b2, width | +13.79 → +9.90 → +13.02 | U −0.78; **K −11.84 [−19.25, −4.18]; Kc −13.24 [−20.10, −6.23]** |

- H22b is not supported. H22c (descriptive): parity is not reached.
- H22d: b1 vs E022a is +0.84 (descriptive).
- b2 vs B in K: −14.49 [−21.3, −8.2].
- Descriptive decomposition: scale-aligned (oracle) U improves for the width trunk (+9.2 → +7.7). Per-image scale error grows (|s_i| 0.067 → 0.072; teacher 0.061).
- Reading: output-level healing works for geometry. U is limited by the metric-scale and focal path.
- Workflow w3dvcf6z3 is diagnosing the scale path and drafting Amendment 26 (read-only, CPU).

**E023 (closed form, zero-shot; identity 12b6fd5d; registered, no deviations).** The C1 check shows T0, W-ridge and the controls bit-identical to E018.

| Row | Trunk | Total vs ViT-L | U vs L | K vs L |
|---|---|---|---|---|
| T0 | 220,908,544 | −25.03% | +6.18 | +12.37 |
| **TB0** | 213,564,928 | **−27.25%** | +6.25 | +12.32 |
| TB0r | 220,907,008 | — | +7.31 | +9.86 |

- **H23a supported:** TB0 − T0 = +0.08 lp [−0.45, +0.57]. Block 0 at keep 512 becomes a standing part of later tied candidates.
- **H23b inconclusive:** +1.13 [−1.31, +3.83]. T0 stays the E024 control.
- **H23c not estimable:** WL2 was removed by gate G23c (rms 4.57 > 4.0 lp).
- TB0r improves shape (oracle +14.1 → +11.2) and K, but loses scale (|s_i| 0.053 → 0.056). The same U-limited-by-scale pattern as E022b.

**E021 R1 (identity a793bdb9; complete, registered, no deviations).** G1 and G2 pass.
- H21a supported.
- **H21b-T REFUTED:** T0 head re-fit, u1000 − u0, U +4.56 [+1.67, +7.01], mostly Argoverse2 (+13.8). K +0.61 is inconclusive.
- **H21e supported:** b2, U −3.78 [−5.58, −1.59]; K −2.29.
- H21b-Wr: U −3.15, inconclusive; K −11.23 and Kc −13.20 supported.
- H21f inconclusive (−1.40). H21g not reversed (T − Wr +0.10).
- Head re-fit: the U-oracle reads change by ≤ 1.5 lp (corrected by Amendment 29: S_T's K oracle moved +2.0, so "scale, not shape" was overbroad). No registered Use fires; joint head distillation is not in the GPU recipe.

**Merge (Amendment 28).** The A26 and A27 code (mask-weight cap, scalefit with TB0/HYB221 subjects and H28e, teacherdist) is live.
- **Identity a1671169…**, snapshot vodepth_20261225T1539.tgz.
- Live suite: 757 passed, plus the heal timing flake, which passes alone.
- C1 (E023 W-ridge) and C2 (b1@u0) re-reads are IDENTICAL.
- **E027 running** (b1 + `--mask-weight-max 1`, with a G27a watchdog). Then E028: 6 subjects incl. TB0 and HYB221; H28a and H28e co-primary.
- Building in staging vodstage6 (workflow): heal support for HYB221/TB0 students (VOD-E030, registered later).

**E024 (closed form, zero-shot; identity a793bdb9; registered under Amendment 25.3).** T0, TB0 and the controls are bit-identical to E023.

| Row | Trunk | Total vs ViT-L | U vs L | K vs L | Kc | U oracle |
|---|---|---|---|---|---|---|
| **HYB221** | 220,907,008 | 248,061,327 (**−25.03 %**) | **+1.80 [−4.20, +7.33]** | **+1.59 [−3.25, +5.47]** | +0.71 | +4.75 |
| HYBiso | 182,998,528 | 210.2M (−36.5 %) | +15.53 | +24.29 | — | — |

- H24a inconclusive: HYB221 − T0 U −4.38 [−9.85, +1.20].
- H24b inconclusive: +9.35 [+0.78, +19.08].
- No registered Use fires.
- Descriptive: HYB221 − T0 oracle −9.3 [−14.0, −4.2], K −10.8 [−15.4, −6.5], Kc −14.0 [−18.3, −10.0]. HYB221 vs B: U −11.9 [−20.2, −4.6].
- HYB221's U gap is mostly ARKitScenes (+13.5; Argoverse2 −7.5; Taskonomy −0.7).
- **Amendment 27:** HYB221 is the lead candidate for follow-up (its selection on dev readouts is disclosed). E028 adds H28e (HYB221+SPR) as co-primary. Parity claims only via the GPU-side confirmation read (P6, owner approval).
- E021 R1: complete (see above).

**Scale-path diagnosis** (workflow w3dvcf6z3; archived in experiments/VOD-E022_diag with VERIFY.md).
- Diagnostic only: with the teacher's per-image scale-head output ℓ swapped in, the zero-shot tied rows reach U +0.9 to +1.2 lp vs L, which is parity.
  - So T0's U gap is one scalar per image.
  - K stays at +4 to +7 (shape and focal).
- The heads-loss weight rule set w_mask = 100 from a degenerate 4-frame reference batch. b1 was mask-dominated (68.5 % of its loss).
- Amendment 26 is registered. It covers R1 subjects T0, b2@u250, W-ridge and S_W (primaries H21b-T, H21e), and three new experiments:
  - E027: the b1 repeat with the mask weight capped at 1;
  - E028: a GT-free ridge refit of the scale head's last layer to the teacher's ℓ on train frames (primary H28a, T0+SPR < T0);
  - E029: R1's heads split into scale-only and dense-only parts.
- Disk: 6.76 GB of campaign files deleted, with hashes recorded. Footprint is 16.4 GB of the 25 GB cap.
- Code for E027–E029 is being built in scratchpad/vodstage4 (workflow wpdcgdnpa). It merges after R1.

**Conclusion so far.** The best compressed trunk is the closed-form one: T-ps+wf at 220.9M, ×1.06 AbsRel vs ViT-L, at or better than ViT-B. Mac healing with L_heal hurts it, so the healing objective must change before any GPU budget is spent on it.

**Running (code identity 2b3dd174, snapshot vodepth_20261225T0640.tgz).**
- E021 R0 smoke (headfit, vitl + W-bc, 20 updates). Then R1, the registered run: subjects vitl, W-bc, W-ridge, T-ps+wf, E017 tied@u250, E017 width@u250.
- E022b1 (T-ps+wf) and E022b2 (W-ridge) with --objective heads at lr 2e-5, running concurrently under identity c346f9fc (snapshot vodepth_20261225T0855.tgz).
- E022b1/b2: complete (resumed sequentially after the guard stops).
- ALG-3 merged at 10:52 as identity 12b6fd5d…, snapshot vodepth_20261225T1052.tgz.
  - Live tests pass, apart from the heal timing flake, which passes when run alone.
- E023: complete.
- E024: complete; see the table above.
  - F1 composed plans were done: cap trunk 220,907,008 with Φ 0.235; iso trunk 182,998,528 (total 210.2M, −36.5 %) with Φ 0.651.
  - The F2 gate failed first on an MPS float64 bug. It was fixed under identity a793bdb9.
  - On the rerun, G24 passed for the cap row at 5/7 pairs, and the iso row was admitted via the cap scope.
  - F3 eval completed and was analysed.
- Running: E021 R1 (3 invocations, identity a793bdb9). Next: → Amendment 26 merge → E027 → E028 → E029.
  - Amendment 25 records its protocol decisions: G24 scope cap; not-estimable H23a blocks TB0r; iso target on `phi`; no E021 R0 repeat.
- Workflow wohxea1wy: ALG-2 design round.

**Next** (order registered in Amendments 22–23):
1. Done: E022a/a2. HO merged.
2. Running: E022b1/b2. Then analyze A1 (H22b, H22c) and A2 (H22d; gate per Amendment 24).
3. ALG-3 merge (workflow w5hrns6rv, staging copy scratchpad/vodstage2), then E023 (TB0, TB0r, WL2) and E024 (HYB221, HYBiso).
   - The design record is experiments/VOD-ALG2_design/ALG2_synthesis.md.
   - Predicted, not measured: TB0r +4.7 lp; HYB221 +2.3 lp; HYBiso ≈183M at ≤ +7 lp.
4. E021 R1 (head re-fit; 6 subjects), under the identity current at its start.
5. REASONED_IDEAS round 18 (draft: scratchpad/r18_draft_v2.md), then the owner go/no-go and GPU recipe.
6. Cleanup. Temporary data was about 17.2 GB at 07:45: campaign scratch 16 GB + session scratchpad 1.2 GB. Never delete the hub DINOv2-B.

## Update 2026-12-25 16:50 -0500

**E027 complete** (identity a1671169; registered). G27a, G27b and G27c passed before any statistic.

| Read (U raw vs L) | u0 | u100 | u250 |
|---|---|---|---|
| E027 (b1 + mask weight capped at 1) | +6.18 | +11.70 | **+16.96** |
| b1 (for reference) | +6.18 | +10.23 | +9.80 |

- **H27a refuted:** E027 − b1 at u250, U = +7.16 [+0.23, +15.62].
- **H27b refuted:** u250 − u0, U = +10.78 [+4.18, +17.31].
- **H27c:** K is inconclusive.
- **Falsifier fires:** TD1 |Δℓ| = +1.03 [+0.47, +1.52] lp. The mask weight was not why b1 failed. E027w is not run.

**Step geometry** (descriptive, train-side only; experiments/VOD-E027_step_geometry).
- Tied heals move the function 4–6× more than the width heal at the same lr 2e-5. Function-space displacement D: b1 3.80, E027 4.42, a 4.90; width b2 0.68, a2 1.36.
- The tied heals' training loss rises after warm-up; b2's falls.
- **Cause:** the closed-form tie-LoRA factors start large (‖B₀A₀‖ 115.8), and Adam's per-element step is multiplied by the other factor's size.

**Registered changes**
- **Amendment 29** (after the external review; experiments/VOD-EXT_opencode_review_20261225):
  - the oracle-wording correction;
  - E024's `registered: False` flag reconciled (Amendment 25 §3);
  - G28 relabelled as a tuning gate, with nested-CV and truncated-ridge descriptives;
  - the HYB221 teacher-scale diagnostic: U +1.80 → −2.74 with the teacher's ℓ;
  - the parity-claim protocol for P6: margin +3 lp, about 220+ groups, per-family guardrail < +8 lp, cap re-count.
- **Amendment 30:** VOD-E031 = b1 at lr 4e-6 (step-matched). Primary H31a: u250 − u0 < 0 in U. Guards G31a–c. Uses decide E030's lr for the tie factors.

**Running now**
- E028 F1 (`--fits-only`; driver experiments/VOD-E028_logs/run_e028.sh). Started 16:43.
- E030 build workflow wbtsn8uxx (staging scratchpad/vodstage6). Merge only after the E028 → E031 → E029 code freeze.

**Next**
1. E028: F2 gates and p1_forecast, then R1 `--resume`, then analyze `--h28` and teacherdist.
2. E031 (driver experiments/VOD-E031_logs/run_e031.sh), then analysis and dwc on E031.
3. E029.
4. E030 amendment (lr rule from E031), merge, run.

**Disk:** E027's input_stats.pt and latest.pt were deleted (1.77 GB; events cleanup). Campaign footprint is about 20.3 GB of 25 GB.

## Update 2026-12-25 18:04 -0500

**E028 complete** (registered, not void; identity a1671169).
- **Admission:** HYB221 was admitted, and its frozen read is IDENTICAL to the E024 row.
- **G28 (train-side tuning gate, threshold ≤ 0.9) passes only W-ridge (0.741).** It fails for T0 (0.973), TB0 (0.971), HYB221 (0.975) and b2 (1.008).
  - So **H28a and H28e are not read.** H28b, H28c and H28-TB0 are not read either.
  - **H28d (W-ridge + scale refit) is inconclusive:** U −5.98 [−13.47, +2.43], K −8.49 [−15.95, −0.09].
- **Descriptive, bias-only correction (SPRb):** HYB221 + SPRb vs HYB221, U −1.31 [−2.49, −0.19]. **HYB221 + SPRb vs ViT-L: U +0.48 [−5.06, +5.45]**, K +2.22. Selection disclosure applies; this is not a parity claim.
- **Reading:** the tied students' last scale-head layer holds no linearly usable per-image scale information beyond a constant. The remaining scale headroom (about 4.5 lp, from the teacher-scale diagnostic) has to come from upstream features. The candidates are an intermediate-tap or CLS scale decoder, or trunk healing with step-matched learning rates.

**E031 running:** heal pid 83801, started 18:03, G31a passed. See HANDOFF_STATUS.md for the handoff state.

## Update 2026-12-25 18:05 -0500 — OpenCode E028 record supplement

The registered E028 analysis and teacher distances are complete. Added the missing H28 outcomes and arm-level U/K/Kc and U-oracle comparisons to `results.csv`; sources: `experiments/VOD-E028_spr/analysis_h28/` and `experiments/VOD-E028_teacherdist/`. The paired results are on dev_select (104 frames, 26 groups), common mask, one-sided 95% group-bootstrap bounds.

G28 shows that the registered ridge missed its train-only tuning threshold on HYB221; it does not establish that the features contain no usable per-image signal. The HYB221 bias-only improvement in U is descriptive, with an opposite-sign K point change (interference-confounded for route ranking). HYB221 was chosen from dev_select oracle, K and Kc readouts; this is not a confirmation result.

## Update 2026-12-25 19:04 -0500 — E031 smaller learning rate

E031 heal exited 0; G31a/G31b/G31c passed and were logged before analysis. Readout protocol: dev_select 104 frames, 26 groups; common mask, 1200 tokens; family-mean paired log ratio, 10000 stratified group bootstrap draws, one-sided 95% bounds; raw AbsRel in lp = 100 × ln ratio, U unknown camera.

- **H31a inconclusive:** u0250 vs u0000 in U -0.6432862401194607 [-3.239358860355989, 1.7065327388298645] lp.
- **H31b supported:** u0250 vs original tied b1 u0250 in U -4.26330968374559 [-7.190243238487685, -0.7270124034336695] lp.
- **H31c supported (train-only):** displacement 0.9117 (qkv/proj/fc1, b1 second moments); mean loss 0.0486546301376074554 early vs 0.0453232817817479372 late. Full bins in `experiments/VOD-E031_logs/h31c.json`.
- **Amendment 30:** Otherwise Use: E030 uses 4e-6 for the tie factors, disclosed as unconfirmed. A smaller step improved the train-side mechanism and beat the original healed model, but did not establish improvement over the frozen tied model.

All teacher baselines (U/K/Kc raw and U oracle) and TD1 are recorded in `results.csv`, `experiments/VOD-E031_analysis/`, and `experiments/VOD-E031_teacherdist/`.

## Update 2026-12-25 19:29 -0500 — E029 head decomposition

E029 compose, H29 and teacher-distance analyses completed. All frozen and final re-reads matched the original R1 rows. No run guard stopped it. The run logged PyTorch disabling unsupported MPS autocast; the MPS reads completed.

Protocol: dev_select 104 frames, 26 groups; common mask, 1200 tokens; paired family-mean; 10000 group bootstrap draws, one-sided 95% bounds; descriptive. The values below are raw U AbsRel (lp = 100 × ln ratio); each arm is compared with its own frozen heads.

| Subject | All refit heads | Scale-only | Dense-only | Scale dominant in U |
|---|---:|---:|---:|---|
| S_T (tied T0) | 4.557777056524496 | -0.23248640735317777 | 4.1935163316587065 | No |
| S_B2 (healed width) | -3.775109836962482 | -2.860676407900784 | -0.7250975596031691 | Yes |
| S_Wr (W-ridge) | -3.1541570691192558 | -7.5854799031613265 | -2.965490468051115 | Yes |

Dense-head changes account for most of the tied control’s U regression, whereas scale-only gives the larger U point change for both width subjects. Components need not add up. HYB221 was not an E029 subject; the result does not justify a recipe change for it by itself.

Full U/K/Kc and U-oracle bounds, W-ridge cross-check, and GT-free teacher-distance changes are in `results.csv`, `experiments/VOD-E029_compose/analysis_h29/` and `experiments/VOD-E029_teacherdist/`. Post-run scratch footprint: `23483577148` bytes.

## Update 2026-12-25 19:30 -0500 — owner report

See `session_reports/OPENCODE_REPORT_20261225.md` for the E028, E031 and E029 findings and the GPU recipe decision. E028 H28e was not run after the tuning gate; E031 H31a was inconclusive, H31c supported, so Amendment 30’s otherwise rule applies. S1/S2 follow as descriptive train-only analysis and a design note.

## Update 2026-12-25 19:36 -0500 — OpenCode handoff complete

E028, E031 (including guarded cleanup), and E029 are closed. See `HANDOFF_STATUS.md` and the owner report at `session_reports/OPENCODE_REPORT_20261225.md`. E030 was not part of the Mac queue; the Amendment 30 otherwise rule is the handoff decision.

**S1 complete, descriptive train-only.** Nested leave-one-group-out on 132 train frames from 33 groups, with 8 views per frame and a separate view-0 fit; pooled held-out teacher log-scale RMS in lp (not depth AbsRel). HYB221 all-view bias-only / ridge / whitened truncated ridge: `2.5526147709503024` / `2.532611874451573` / `2.516922037643691`. W-ridge: `5.480720362464423` / `4.084706394596761` / `3.8384724191529407`. HYB221 was selected from dev_select oracle, K and Kc reads; the S1 comparison used only saved train features. The small training-CV differences do not reopen a gate or change any registered verdict. Per-fold selections and held-out residuals are in `experiments/VOD-E028_post/`.

**S2 complete.** See `experiments/VOD-E027_step_geometry/stepmatch_lr_design/DESIGN_stepmatch_lr.md` for the build-time step-matching calculation, optimizer wiring, and tests.

Final scratch footprint: `23483577148` bytes. The E031 cleanup receipt in `events.jsonl` lists the files removed and milestone checkpoints retained.

## Update 2026-12-25 19:49 -0500 — subgroups for interpreting E030

**Useful readout from existing E031 data:** the small-rate tied heal’s pooled result hides opposing family changes. On `dev_select` (104 frames, 26 groups; common mask, 1200 tokens), these are descriptive within-family paired raw AbsRel point estimates, u0250 relative to u0000, in lp = 100 × ln ratio. The pooled one-sided 95% bounds are in `experiments/VOD-E031_logs/h31_verdicts.json`; the table reports points only and adds no hypothesis test.

| Family | U | K | Kc |
|---|---:|---:|---:|
| ARKitScenes | -9.76942329819877 | -5.491585133464152 | -5.1300380898970585 |
| Argoverse2 | 7.551687531488922 | -0.21462415495673683 | -0.6489285959487992 |
| Taskonomy | 0.28787704635146586 | 0.8440610477748633 | -0.42372008641763815 |

On Argoverse2 the U regression did not persist with known focal length (K or Kc), even though absolute log-focal distance to ViT-L improved by `-3.467633921803064` lp (descriptive teacher-distance point, same cohort and checkpoints). Its **U oracle vs ViT-L** was `7.385710549060666` lp at u0000 and `7.440671710094617` at u0250 (two descriptive reference comparisons, not a paired oracle test). This demonstrates why lower teacher focal error cannot stand in for lower metric depth error. The readouts implicate the interaction with the unknown-camera scale/focal solve; they do not isolate a cause.

For E030, retain the frozen comparison and put the per-family U changes next to K/Kc before considering a recipe change. An apparent aggregate gain can conceal an outdoor regression even when the focal diagnostic improves. This is a diagnostic to carry into the next registration, not a new cutoff applied to E031, a result on HYB221, or a change to Amendment 30. Sources: `experiments/VOD-E031_analysis/comparisons.csv` and `experiments/VOD-E031_teacherdist/comparisons.csv`.

## Update 2026-12-25 21:05 -0500 — E030 export and subgroup review

Read-only review: `session_reports/OPENCODE_E030_EXPORT_REVIEW_20261225.md`. The current tied-heal reader materializes separate dense weights per application; it is not a size-valid deployment method for HYB221. Independent dense storage would take `256,901,120` weights in the linear backbone layers alone (E024 shape accounting), above the complete-model cap. The E024 measured diagnostic harness count and the registered VO-Depth budget use different heads; only a reloaded factorized artifact can establish the actual E030 export size. The planned channel counts match the realized build, but the keep-set hashes do not, so a plan file or trainable-only checkpoint is not sufficient evidence of the exact frozen starting model. The matched fixed-input Mac MPS timing receipts do not show a speedup over ViT-L.

The `session_reports/OPENCODE_GROUP_SENSITIVITY_20261225.json` repeats no inference or fits: on the 36 Argoverse2 dev_select frames (9 groups; 1,200 tokens; common mask), E031’s unknown-camera raw AbsRel rose in 8 groups and remained higher no matter which group was omitted. In Kc it was lower for every omission. E029’s tied dense-only regression remained higher in both Kc and the U oracle under every omission. The omitted-group summaries are descriptive, overlapping sensitivity checks, not confidence bounds.

Carry the deployable factorized `u0` identity and the paired per-family U/K/Kc checks into review of the next E030 registration. No change to the registered experiments or interpretations.

## Update 2026-12-25 21:41 -0500 — factorized HYB221 export verified

The owner-authorized local check passed. The rebuilt frozen model matched the E028 backbone digest. In a fresh process, the tensor-only package reloaded without the teacher checkpoint, preserved `20` shared references, and matched the backbone digest and output bits on a synthetic RGB probe and fixed RGB frame `37735e05ee01fdfe` (Mac MPS FP32; real-image probe at 1,200 tokens; no GT or accuracy scoring). Both phases exited 0.

The complete diagnostic harness model (teacher neck and heads) has `247,439,912` parameters under the `248,176,158` cap; the backbone has `220,907,008`. See `session_reports/hyb221_export_check/README.md` for the package path, hashes, topology, and reload evidence. The package occupies `989,942,965` bytes in campaign scratch; scratch now totals `24,473,520,113` bytes. This does not check a healed E030 model, alternative heads, CUDA or deployment speed.

## Update 2026-12-26 09:38 -0500

- **Code:** live identity is 3f8dde86 (heal layout X). Snapshot: VOD-code_snapshots/vodepth_20261226T0920.tgz.
  - Merge checks: 782 tests passed; C1 (W-ridge re-read) and C2 (b1@u0 rebuilt) IDENTICAL.
  - Merge record: experiments/VOD-A30merge_logs.
- **VOD-E030 is RUNNING on MPS.** HYB221 heal, heads objective, lr 4e-6 (Amendment 31). Driver: experiments/VOD-E030_logs/run_e030.sh.
  - G-A, G-B, G30a and G30b passed; G30c is recorded (events.jsonl gate_result). Mask weight auto-rule = 100.
  - Expect about 1–1.5 h. Do not start another MPS job.
- **--tie-lr (per-group lr):** built and reviewed in staging, not merged.
  - Staging: /private/tmp/claude-502/s/825626827942/scratchpad/vodstage7, heal.py 43753645, tests/test_heal_tielr.py 1fa7016f (17 tests). Notes in scratchpad/a32.
  - 27 of 27 mutants killed; export test added.
  - Merge only after E030 finishes, then run E030b (`run_e030.sh e030b` with E030B_IDENTITY set).
- **Descriptive analysis running (CPU):** experiments/VOD-DESC_hyb221_scale_gap. Question: the ARKitScenes per-image scale gap.
- **Ideas file:** REASONED_IDEAS.md Round 19 written (sha d437ca84).
- **Disk:** footprint about 21.9 GB, plus E030 (about 1.1 GB).

## Update 2026-12-26 11:51 -0500: E030 and E032 complete. MPS idle.

- **Code:** live identity is 56fb92d8 (--tie-lr merged). Snapshot: vodepth_20261226T1040.tgz. Merge record: experiments/VOD-A32merge_logs (556 tests passed; C2 IDENTICAL).
- **E030** (one lr, 4e-6): H30a inconclusive, U +2.66 [−0.10, +5.32].
- **E032** (Amendment 31 arm E030b; folder renamed by Amendment 32): per-group lr, 2e-5 base and 4e-6 tie factors.
  - H30b inconclusive: +1.34 [−1.78, +4.53].
  - **H30c SUPPORTED:** E032 − E030 at u250, U −1.32 [−2.76, −0.08].
- **Uses:** healing HYB221 is not the lead path on this evidence. Per-group lr is the heal recipe. No parity claim.
- **Descriptive:**
  - Healing moves the student closer to ViT-L on every GT-free distance, yet the GT error does not improve. HYB221@u0 had a lucky offset on Argoverse2 (−7.5) that healing removed.
  - The ARKitScenes gap is dominated by one teacher-failure frame, 7c6a12bd (events descriptive_note).
  - The heal exports have 247,439,912 params, within the cap.
- **Disk:** about 21 GB after cleanups; latest.pt and the exports of both runs were deleted (logged).
- **Next candidates:** these need the owner, or are design work.
  1. A fresh, larger confirmation cohort with a robust per-family companion statistic, registered before reading. The download budget is about 474 MB, so it is limited.
  2. A GPU heal on many unlabeled images with per-group lr.
  3. A per-matrix step-matched lr (S2 design).

## Update 2026-12-26 14:05 -0500: owner said "both"; Amendment 33 registered; A33 build in staging

- **Owner:** spend the remaining download budget (474,051,673 B) on a fresh local confirmation cohort AND prepare the GPU-side confirmation (RULES.md, 2026-12-26).
- **Amendment 33 (VOD-E033):** one-shot read of HYB221 (frozen tensor package hyb221.pt, d4700c60…) vs ViT-L and ViT-B on fresh, unexposed, never-fetched vod1 train-bucket groups: ARKitScenes 51 groups × 2 frames, Argoverse2 40 groups × 1 frame. Taskonomy excluded for cost (45–260 MB per building). Gates G33a–d; H33a (two-family U raw, non-inferiority +3 lp), H33b (ARKitScenes guardrail < +8), H33c (Argoverse2 advantage UB < 0), H33d (robust companion, robust.py edb3768e).
- **Planning (dev projection, not a result):** two-family SE ≈ 2.7 lp; H33a power ≈ 0.29 at a true gap of 0. Prediction: H33a inconclusive, H33b fail, H33c supported. Dev note: ARKitScenes per-group median log ratio is +18.1 lp (8 groups), so the indoor gap on dev is broad, not only frame 7c6a12bd.
- **Code:** A33 build (cohort train_unexposed and fetch guards; harness splits='train', control reader, analyze --split) running in staging scratchpad/vodstage8 with a Sonnet builder and reviewer. Live identity still 56fb92d8. No fetch until the merge, snapshot and G33b pass.
- **Disk:** about 20.7 GB; scratchpad vodstage7 deleted (logged), vodstage8 about 70 MB.

- Correction (13:41 -0500): the update above headed "14:05" was written at about 13:36 -0500; Amendment 33 was registered at 13:33:58 -0500.

## Update 2026-12-26 14:32 -0500: VOD-E033 complete (fresh-cohort read of HYB221). MPS idle.

- **Code:** live identity 5191b9f7 (A33 merge: cohort train_unexposed and fetch guards; harness splits='train', read_control, analyze --split). 674 tests passed in 14 files. Snapshot vodepth_20261226T1419.tgz. Records: experiments/VOD-A33merge_logs.
- **Gates:** G33a and G33b passed (package = E024 row, ALL IDENTICAL, 312/312 lines). G33c passed; v1 of the checker wrongly required the plan's family keys and was fixed (event gate_script_fix). G33d passed (142/142 frames, every row).
- **Cohort:** 91 fresh groups (ARKitScenes 51 × 2, Argoverse2 40 × 1), 402,586,660 B. Downloads total 5,328,534,987 B of 5.4e9, so 71,465,013 B remain. Exposure record: manifests/vod_exposure_e033.json.
- **Results** (U raw, lp, S = HYB221 vs ViT-L):
  - H33a inconclusive: +0.18 [−3.90, +4.03].
  - H33b FAIL: ARKitScenes +13.30.
  - H33c supported: Argoverse2 −12.94 [−17.88, −8.07].
  - H33d companion: −4.79 [−8.59, +0.06]. It disagrees with H33a; H33a decides.
  - Descriptive: K +6.59 [+2.91, +10.38]; oracle +3.87; vs ViT-B −19.21 [−25.35, −13.45].
- **Mechanism:**
  - The MoGe-2 teacher under-estimates Argoverse2 focal by about 11 %, and HYB221 does not. With the focal given, Argoverse2 is level.
  - Indoors, HYB221 is worse even with the focal given and in shape.
  - Correction to REASONED_IDEAS 19.11: the indoor gap is broad, not one photo.
- **Records:** results.csv (14 rows), events, REASONED_IDEAS 19.12, GPU_CONFIRMATION.md (P6 plan; powered read ≈ 310 groups across three families; needs an owner ruling on the cohort).
- **Disk:** footprint 21,854,416,880 B. Retained: conf_mac1 frames (~557 MB) and the E033 dumps (~490 MB). They cannot be re-downloaded within the budget, so they stay until closeout.
- **Next (owner):** rule on the GPU confirmation cohort (dev-estimate plus benchmarks now; a ~310-group cohort for a powered parity read), and start the GPU work in GPU_CONFIRMATION.md.

## Update 2026-12-26 17:15 -0500: VOD-E034 registered and ready; HOLD before fetch (owner decision on venue). MPS idle.

- **Owner:** "Use evaluated groups" (RULES.md). Registered as Amendment 34 + Addenda 34.1 and 34.2 (VOD-PREREG.md).
- **Audit** (experiments/VOD-A34_cohort/audit.json): 4 Sonnet auditors, 4 adversarial verifiers and a critic.
  - Evaluated train-bucket pool after exclusions: ARKitScenes 395, Argoverse2 368, Taskonomy 1. So the powered read is two-family (216 + 150 groups), with no Taskonomy arm.
  - HYB221 construction used 33 train groups (11 per family; 96 frames); all are excluded. Selection used dev_select only.
- **Claim rule (34.1):** parity needs H34a supported AND every family point < +8 lp. The expected outcome is "no parity claim", because the ARKitScenes gap is +13.3 in E033. This was stated before the read.
- **Driver:** experiments/VOD-E034_logs/. Built by Sonnet, 3 review rounds, 78 tests; code event recorded; snapshot e034_driver_20261226T1712.tgz.
- **Gates:**
  - G34a passed.
  - G34b passed on MPS: ALL IDENTICAL vs E024, 312/312.
  - Plan frozen: 366 groups equal to the frozen primary list; 0 listing bytes; projected fetch 1.755e9 B.
- **Blocked:** the fetch.
  - Mac: needs the owner to raise the download cap by about 1.9 GB (5.4 → about 7.3 GB, via experiments/VOD-E034_logs/owner_caps.json). It also needs about 1.2 GB of scratch freed to stay under the 25 GB working cap: footprint 21,854,416,880 B plus data and dumps of about 3.5 GB.
  - GPU box: needs the working tree shipped (commit or rsync; vodepth has untracked files), the weights and package, the owner's licence acceptance, and one detached command (README_E034.md).
- **Next:** the owner picks the venue, then `run_e034.sh` resumes at fetch (Mac: about 30 min end to end).

## Update 2026-12-26 17:42 -0500: VOD-E034 complete on the Mac (owner: "Raise it, run here"). MPS idle.

- **Cap:** download cap raised to 7.6e9 for E034 (owner_caps.json). Downloaded 1,625,246,641 B; ledger 6,953,781,628 B.
- **Cleanup:** 1.48 GB of superseded dumps freed first (E018 dev rows, E022 b1/b2 heal reads), each logged.
- **Footprint now:** 24,625,743,403 B, under the 25 GB working cap.
- **Gates:**
  - G34a and G34b (earlier) passed.
  - G34c passed: 366 groups == frozen primary list, 0 replacements; short group ARKitScenes 464754 (1 of 2 frames).
  - G34d passed: 581/581 frames, 0 failed.
- **Verdicts** (U raw, lp, S = HYB221 vs ViT-L, two-family):
  - H34a inconclusive: +1.85 [−1.20, +4.82], SE 1.83.
  - H34b FAIL: ARKitScenes +9.48.
  - H34c supported: Argoverse2 −5.78 [−10.06, −1.48].
  - H34d −0.15 [−3.96, +2.77]: disagrees with H34a; H34a decides.
  - H34e (K) inconclusive: +4.81 [+2.41, +7.21]. Predicted refuted, so this prediction missed.
  - **No parity claim** (the registered expected outcome).
- **Lead check:** points recomputed exactly from per_image.csv; own bootstrap bounds agree to within 0.05 lp.
- **Replicated mechanism:**
  - Outdoors, the teacher under-estimates focal by about 9 % (ViT-L −0.098 log, HYB221 −0.008).
  - Indoors, HYB221 has a stable shape gap: oracle +7.1, versus about +6.6 in E033.
  - The GPU recipe's first item becomes indoor shape (REASONED_IDEAS 19.13 corrects 19.12).
- **Sizing:** E034's per-group spreads are larger than E033's (37/32 vs 27/19 lp). A powered two-family parity test needs about 820 groups, more than the evaluated pool has left.
- **Records:** results.csv (16 rows), events, manifests/vod_exposure_e034.json, REASONED_IDEAS 19.13, GPU_CONFIRMATION.md section 8.
- **Retained:** conf_exp1 frames and the E034 dumps, conf_mac1 and the E033 dumps, until the owner decides the next step or campaign closeout.

## 2026-12-26T18:45:21-0500 — E033/E034 frames deleted (owner: "Delete them")
- Deleted `.scratch/.../vod/data/conf_mac1` (144 files, 583,997,958 B) and `vod/data/conf_exp1` (583 files, 2,312,313,500 B). Both were inside the scratch root and had no symlinks. Both deletions are logged in events.jsonl.
- Before deleting: each `frames.jsonl` was verified byte-identical to the copy under `experiments/VOD-E03x_cohort_fetch/`, and each `frames.plan.json` was copied there.
- Scratch footprint: 21,729,431,945 B. The download ledger is unchanged at 6,953,781,628 / 7,600,000,000 B.
- Kept: the E033/E034 prediction dumps under `vod/cache/teacher_eval/VOD-E03*` (~2.41 GB). Re-reading either cohort now requires a fresh download, which counts against the ledger.

## 2026-12-26T22:39:37-0500 — owner: parallel runs allowed; VOD-E035 running, VOD-E036 paused
- **VOD-E036 (Amendment 36 + 36.1):** longer heal of the width-pruned W-ridge model (248,458,648 complete), 1000 updates.
  - u0250 (dev_select, 104 frames, common mask, paired family log ratio, lp): vs ViT-L U +13.0 [+7.9,+19.3], K +9.0 [+3.8,+14.4]; vs ViT-B U -0.7, K -14.5. u250 - u0: U -0.8 [-8.8,+7.6], K -11.8 [-19.3,-4.1].
  - u0000 and u0250 are identical to E022 b2 (0.00 lp), so nothing new yet. b2's per-pixel dumps were deleted earlier; E036-vs-b2 used per_image (coverage 1.0). Script experiments/VOD-E036_logs/score_e036.py.
  - Paused at update 264 (latest.pt). Resume: `nohup zsh experiments/VOD-E036_logs/run_e036.sh resume` from the repo root, after E035 ends.
- **VOD-E035 (Amendment 35 + 35.1):** driver built (Opus), reviewed (two Opus reviewers), lead-checked, installed in experiments/VOD-E035_logs/, code event recorded. Started 22:39 detached; about 2.5 h. Watch: `monitor_e035.sh --follow 30`; the same `run_e035.sh --detach` command resumes after a stop.

## 2026-12-27T00:49:01-05:00 — VOD-E035 finished (negative); VOD-E036 resumed
- **VOD-E035 (Amendment 35 + 35.1), dev_select 104 frames, common mask, lp = 100 ln, negative = better than H0:**
  - Gate (train, teacher-relative shape variance): P -27.3 lp (variance -24 %), A passed, W failed.
  - H35a (U oracle, P - H0) +2.49 [-0.01, +4.99] inconclusive; H35b (held-out train) -0.32 [-2.77, +1.96] inconclusive. Registered null reading: **no transfer**.
  - Raw, P - H0: U +3.84, K +0.80, Kc +4.94. **H0 = HYB221 stays the lead.**
  - P is closer to ViT-L than H0 (dev shape variance -21 %, focal rms 6.69 -> 2.04 lp) yet no more accurate against GT.
  - Lead check: levels and paired points recomputed from per_image.csv match.
  - Driver resume files for arm A blocks 10-18 were skipped for disk room (no stop occurred, so nothing was repeated). Held-out predictions (578,781,324 B) deleted after the scores were saved.
- **VOD-E036:** resumed from update 264 at 00:46 (driver pid in VOD-E036_logs/driver.pid); about 10 s/update; then score_e036.py with steps 0 250 500 1000.

## 2026-12-27T03:12:11-05:00 — VOD-E036 finished (1000/1000); verified
- **Correction:** the E036 entry above says "248,458,648 complete". That is the training backbone with unmerged low-rank parameters. The deployed model (merged, teacher neck and heads) is **247,548,224** (under the 248,176,158 cap by 627,934). Unmerged it would be 274,991,552.
- **Primary (dev_select, lp, negative = u1000 better):** H36a (K) -0.76 [-2.59, +1.46] inconclusive; H36b (U) -2.63 [-4.77, -0.38] **supported** (marginal: 5 of 26 leave-one-group-out resamples lose it). Both predictions missed. Registered use: longer training is a live lever for width-pruned models (belongs in their GPU recipe).
- **Levels (U / K / U oracle, AbsRel):** u0 .1138/.1025/.0674, u250 .1149/.0932/.0672, u500 .1124/.0917/.0673, u1000 .1123/.0920/.0664; ViT-L .1023/.0863/.0636; ViT-B .1148/.1045/.0699; HYB221 .1020/.0870/.0656.
- **u1000 vs ViT-L** U +10.4, K +8.2, U oracle +6.0; **vs ViT-B** U -3.3 (noise), K -15.3, oracle -5.9; **vs HYB221 (post hoc)** U +8.6 [+2.5, +16.2], K +6.6 [+0.7, +13.9]. HYB221 stays lead.
- **Verification:** independent recompute matches; run audit found nothing invalidating (resume equivalence by code and state; no full-size twin run past u250; one seed).

## 2026-12-27T05:32:06-05:00 — VOD-E037 finished (strongly negative); HYB221 stays the lead; MPS idle
- **What:** HYB221 healed 500 updates on the 132 train frames with teacher targets whose focal and metric scale were corrected by train-frame GT. Gates G37a-c passed; 2000/2000 samples, 0 fallbacks.
- **Primary H37a (dev_select, U raw, u500 - HYB221):** +20.40 lp [+14.09, +26.54], **refuted** (positive = worse). K raw +9.08 [+5.33, +12.49]; U oracle +2.52 [-0.31, +5.40]. H37b (vs uncorrected-target E032 at u250) +10.98, refuted.
- **Levels (family-equal AbsRel, U / K / U oracle):** ViT-L .1023/.0863/.0636; ViT-B .1148/.1045/.0699; HYB221 .1020/.0870/.0656; u250 .1169/.0920/.0666; u500 .1274/.0972/.0671.
- **Verified:** independent recompute matches; audit found nothing invalidating; proposed cause partly survives (see RESEARCH_JOURNAL).
- **Consequence:** this target form is not carried into the GPU recipe unchanged. Mac healing on the 132 train frames ends: HYB221 heals E030, E032 and E037 never beat the untrained model, and the width-pruned heal E036 did not reach it. No job is running.

## 2026-12-27T13:02:30-05:00 — VOD-E038: GPU training code written and checked on the Mac; not started
- **Asked (owner):** "Write the GPU code" (the owner starts it) and a guide for another Claude next to it.
- **What exists:** `research_reset/hyb_gpu/` (outside vodepth; its digest 5191b9f7 is unchanged, snapshot `VOD-code_snapshots/hyb_gpu_20261227T1302.tgz`): arms S (measured depth) and SD (plus ViT-L shape term), a never-trained-on holdout, gates G38a-d, a detached resumable launcher, `bundle.sh`, and the guide `CLAUDE.md`. Uncommitted, like vodepth.
- **Plan:** Amendments 38 and 39 (VOD-PREREG.md).
- **Checked:** tests pass on this Mac; G38a reproduces the recorded dev reads exactly (MPS). **Not checked:** CUDA, Linux, the real `pipeline` package, the dataset servers, step time, memory, disk.
- **Next action is the owner's:** run `bundle.sh user@host:hyb221` on the Mac, then `run.sh start --accept-licences` on the GPU machine. Nothing is running on the Mac.
- **No new model and no new accuracy number.** HYB221 (untrained) stays the lead: dev_select U/K/oracle 0.10205/0.08698/0.06562 against ViT-L 0.10229/0.08630/0.06356 and ViT-B 0.11479/0.10454/0.06988.
