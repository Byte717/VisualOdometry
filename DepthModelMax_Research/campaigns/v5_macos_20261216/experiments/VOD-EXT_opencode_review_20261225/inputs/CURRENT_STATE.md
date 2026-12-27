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
- Head re-fit moves scale, not shape: the oracle reads change by ≤ 1.5 lp. No registered Use fires; joint head distillation is not in the GPU recipe.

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
