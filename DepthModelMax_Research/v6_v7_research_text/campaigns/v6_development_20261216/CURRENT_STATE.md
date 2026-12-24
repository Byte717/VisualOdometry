# CURRENT STATE — V6/V7 CAMPAIGN CONCLUDED BY OWNER INSTRUCTION (2026-12-18, ~12:00 EST)
**Status: CONCLUDED. No project process is running. No training, inference, download or experiment is scheduled. Nothing was deleted. Workspace is ready for cleanup (owner-initiated).** V7 was never implemented. Gate G is unchanged and was not passed by any candidate; no GPU training is authorised.

## Termination record
- At conclusion two jobs were terminated with SIGTERM (PIDs 36532 `fetch_ark_e0_ext.py`, 36807 `s5tri.py`); the exposure audit (PID 36922) had already finished. `ps` afterwards: 0 processes matching `session5/src` or `v6_development`. Unrelated processes were not touched.
- **INCOMPLETE (interrupted, not to be cited as results):**
  - `e0_extension` (the one pre-registered "add frames per visit" step, `session5/src/fetch_ark_e0_ext.py`): 113 of 142 scenes fetched (621 vga views in `e0/ark_views.jsonl`, 626 jpgs in `session5/data/ark_e0`; 5 jpgs belong to scenes interrupted before the manifest write). **No inference, pair fitting or scoring was run on the extension frames, so there is no extended-E0 result.** The pre-registration states that extension was declared; its outcome is: not executed to completion.
  - `s5tri.py` full run (correspondence-based metric triangulation): killed before writing output; its partial keypoint files (`session5/experiments/tri_kp/`, 349 npz) mix the smoke run and the partial run and are not a result. `experiments/tri_pairs.jsonl` is the 41-pair SMOKE run only (`limit=40`), see below.
  - Post-E0 tasks 2 (new cohorts), 3 (additional frontier models), 4 (triangulation study, beyond the smoke test) and 5 (revised pilot criteria) were NOT done. Task 1 (exposure audit) is partially done: a measurement script ran, the literature read was not written up.
  - `V6_CONSENSUS_LABEL_AUDIT.md` was NOT written; the E0 results are recorded here and in `session5/e0/` (`base_run/` is the frozen copy).
- Ledger reconciled: the extension's per-scene bytes were never booked (the batch flush was killed). A reconciliation entry of 371,000,000 B (estimated, deliberately an upper bound; live log showed 331.0 MB after 110 scenes) was appended. **Ledger: 22,833,268,137 B cumulative, 7,166,731,863 B remaining of 30 GB.** E0 booked 1,976,174,112 B (< 2.0e9 authorisation); Session 5 booked 5,551,398,807 B. Recomputed total equals the file total. Real storage not reconciled by disk scan; nothing cleaned (owner: do not delete). The extension jpgs and `tri_kp` are campaign-created scratch and are cleanup candidates.
- Code state: `session5/src/*` untracked research code (campaign dir untracked); `depthModelMax/v6/mv/tests/test_av2_eth3d.py` has an UNCOMMITTED added test (`test_epipolar_matrix_zero_on_true_correspondences`, 20 mv tests pass). No model implementation was modified in this closeout.

## Completed results not previously reported
1. **E0 base run (pre-registered, ARKitScenes train bucket, 142 scenes, committee = geometric mean of ViT-L and FoundationGeo; AbsRel change vs single-view, raw, unknown (U) / known (K) intrinsics):** base AbsRel 0.0866 / 0.0705. All-view consensus label L_all +3.9 % [-0.2,+8.8] / +7.9 %; leave-one-view-out L_loo +8.5 % [+2.9,+15.4] / +16.1 %; shuffled-scene controls X_all +6.3 % / +14.1 %, X_loo +12.2 % / +23.4 % (worse than real labels); metric-pose-derived label +244 % / +287 %. Oracle ceilings (use GT, NOT achievable, excluded from every criterion): O_all -21.7 % / -23.0 %, O_loo -14.0 % / -15.2 %.
   - Coverage: 21.5 % (U) / 20.3 % (K) of scored views have a usable label (< 50 % threshold) -> pre-registered outcome **INCONCLUSIVE (coverage)**, with every point estimate on the failure side (success needed all-view <= -12 %, LOO <= -8 %). Alignment failures (committee U, 7,910 directed pairs): 4,536 no covisible candidate, 1,821 low covisibility, 990 ok, 309 boundary minimum, 244 small baseline/depth, 10 high residual. Labelled-only L_loo +39 % (U) / +82 % (K); corr(L_loo, oracle) 0.29 / 0.36. Scale-invariance audit: exactly 0 difference for translation scale 1e-3, 7, 1e3; labels GT-blind and deterministic. Per-scene tables were not generated (per-view rows in `e0/views_scored_arkitscenes.json`). Results: `session5/e0/e0_results_arkitscenes.json`. Secondary E0 sources (ETH3D, AV2 pair graphs) not run.
   - Interpretation: with n = 7-8 sparse timestamp-chosen views per scene, consensus labels do not recover per-image absolute scale; the metric-pose arm fails because the pair-fit baseline magnitude is poorly determined. This does not show that denser multi-view metric supervision cannot work.
2. **Exposure split probe** (`session5/tables/exposure_split_probe.json`, completed; raw AbsRel, foundation on official TRAIN vs VAL/Validation split of the dataset in our cohort, grouped bootstrap CIs): AV2 U ViT-L 0.1538 (train, 51 groups) vs 0.1298 (val, 15); FoundationGeo 0.1266 vs 0.1069; ViT-B 0.1634 vs 0.1358. ARKit U ViT-L 0.0730 (201 groups) vs 0.0685 (22); FoundationGeo 0.1326 vs 0.1156. In every case val is not worse than train (no leakage signal visible), but CIs overlap for ARKit and the sets differ in scenes, so this neither proves nor excludes pretraining exposure. Literature (not yet written up): MoGe-2 trained on Argoverse2 (7.1 %) and ARKitScenes (8.3 %); FoundationGeo on Argoverse2 (1.5 M frames) and ARKitScenes (441 K) -> AV2/ARKit are NOT foundation-unseen; V6 held-out status is student-held-out only. MoGe-2 lists ETH3D among its EVALUATION benchmarks, not training sets (read from arXiv 2507.02546 HTML; FoundationGeo ETH3D status not established).
3. **Triangulation smoke test (41 pairs, `experiments/tri_pairs.jsonl`; SMOKE ONLY, not a protocol-compliant experiment):** an epipolar-matrix sign bug (skew matrix transposed) was found and fixed (regression test added); after the fix, SIFT + known-pose metric triangulation on 29 AV2 and 12 ETH3D pairs gave median |log(z_tri/GT)| 0.011 (AV2) and 0.0075 (ETH3D) with 24/29 AV2 and 5/12 ETH3D pairs having >= 30 inlier points. This shows the calibrated poses support accurate metric triangulation where texture exists; it is NOT yet a test of whether Session 5's estimator failed to use lateral parallax. Unevaluated.

## Resume (if the owner reopens the campaign)
Read RULES.md, this file, `session5/SESSION5_STATE.md`, `V6_MULTIVIEW_SUPERVISION_REPORT.md`, `session5/e0/E0_PREREGISTRATION.md` (base results + extension rule), `NEXT_EXPERIMENTS.md`. Open items in priority order: (a) run inference/pairs/scoring on the 621 extension views (data already fetched, no bytes needed) or declare the extension void; (b) the full triangulation study with a pre-registration; (c) acquisition plan for new metric cohorts (needs owner-approved byte budget; 7.17 GB remaining).

---
(Previous state follows)

# CURRENT STATE — session 5 complete, E0 in progress (2026-12-18)
Session 5: validated metric multi-view geometry (synthetic + ETH3D GT + AV2 photometric); frozen foundations' cross-view consistency does NOT give a usable per-image ABSOLUTE scale label (corr <= 0.21 AV2, <= 0.42 ETH3D; pre-registered C1-C4 fail); no training run (Phase 3 not triggered). Relative scale between views is recoverable (corr 0.74-0.86) -> E0 consensus-label audit (`session5/e0/`, `V6_CONSENSUS_LABEL_AUDIT.md`). Ledger: see download_ledger.json (S5 + E0 entries tagged).
---
# CURRENT STATE — session 4 COMPLETE (2026-12-18 06:55): metric representation learning — NEGATIVE
Verdict: no spatial-representation adaptation (dense metric decoder, neck adapters, LoRA, partial unfreeze, family-centred supervision, camera-aware losses) improved held-out camera-family generalisation beyond the constant calibration; gate G FAILS for T3 (+8.3 % U LOFO-5) and T3o (-3.9 % = constant -3.8 %). In-distribution gain -13 % is domain fine-tuning. No ViT-L/FG escalation, no GPU pilot recommended. Report: `V6_REPRESENTATION_LEARNING_REPORT.md`; records: `session4/` (SESSION4_STATE.md). Ledger unchanged (17,281,869,330 B).
---
# CURRENT STATE — v6_development_20261216 (session 3 COMPLETE, 2026-12-17)

## Session 3 verdict (independent physical metric evidence) — details: `V6_PHYSICAL_EVIDENCE_REPORT.md`
No camera- or size-based evidence passes gate G; none is recommended for the metric-depth path. GeoCalib focal: no benefit beyond a constant focal-bias correction (+13 % on ARKit); gravity retained only pooled (89.9 %, ARKit 57.7 %). External size pilot stopped at the pre-registered Tier-1 gate (3.7 % availability); full pilot not run. PC-0 stays NON_DEPLOYABLE. Interim deployable system unchanged: untrained ViT-L + FoundationGeo ensemble (0.0959).
- Ledger: 17,281,869,330 B cumulative, 12,718,130,670 B remaining (session-3 allowance 1.959 / 2.2 GB used). New storage 6.6 GB (runs 4.7 GB + scratch 1.9 GB; weights retained).
- Code: pilots at `metric_evidence_review/pilots/` (136 tests pass, untracked, identified by digest); V6 commits unchanged (13383d1). AUTHORIZATION.json consumed (renamed `AUTHORIZATION.session3.consumed.json`); a new session needs a new grant.
- Resume: read RULES.md, this file, RESEARCH_JOURNAL.md, NEXT_EXPERIMENTS.md, pilots/PILOT_READINESS.md. Runs are resumable (`python -B -m pilots.launch.sequence --execute-all ...`); completed stages are never recomputed.

---
(Session 2 state, unchanged below)


Read first: `SESSION2_RULES.md`, `session2/PREREGISTRATION.md`, `V6_GENERALIZATION_REPORT.md` (session-2 report), then `V6_DEVELOPMENT_REPORT.md` (session 1). Session-2 working notes: `session2/SESSION2_STATE.md`.

## Verdict
Pre-registered development generalisation gate **FAILED** for every candidate (ViT-B / ViT-L / FoundationGeo): LOFO aggregate vs foundation (U): ERM head +11 / +17 / +19 %, best deployable (nested-LOUO amplitude) −4.2 / +1.0 / +4.9 % (= train constant). Zero-shot session-1 heads on ARKitScenes: +55 / +64 / +41 % worse. No major final GPU campaign is justified. Most robust measured system: untrained ViT-L + FoundationGeo geometric-mean ensemble (LOFO composite AbsRel 0.0959). `confirm` (new datasets) and `final` partitions untouched.

## Resume checklist
- Env: `source /Users/Shared/Code/Globals/globalEnv/bin/activate`. Code committed locally: `f34c994`, `13383d1` (37 tests pass). Nothing pushed. No background jobs running (queue1-4 done).
- Data/caches (scratch 4.1 GB): ARKitScenes 783 views (confirm 114 NOT cached), TUM 221 pairs; caches `cache/<f>/*.npz` + `manifests/cache2_<f>.jsonl` (orig and `__c70` centred crops for ViT-B all train/dev, ViT-L dev), ITR-05 grids `cache_itr05/`.
- Ledger: 15,322,956,008 B cumulative downloads, 14,677,043,992 B remaining.
- Not done: ITR-06, ITR-10 (unauthorised), ITR-04a for ViT-L/FG, ITR-04c, LODO/in-dist for R1-R5, ViT-L/FG robust transfers, exact-vs-interpolated focal check.
