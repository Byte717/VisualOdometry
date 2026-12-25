# V6 Session 5 — pre-registration (written 2026-12-18 ~09:00, after Phase-1 geometry validation, BEFORE any foundation-model cross-view diagnostic was computed)

## Data and partitions (no confirm/final access)
- AV2: the 66 train(50)/dev(16) logs of the cohort (`v6split1`); the 8 confirm logs and all final logs were never touched (metadata fetch asserts it). Partner frames come from the SAME log (scene-disjointness preserved).
- ETH3D high-res multi-view TRAINING scenes, partition rule `sha256("v6split1:eth3d:<scene>") mod 100` (train<60, dev<80, confirm<90, else final). `pipes` (final) and `terrace`/`delivery_area` (confirm) are LOCKED: see `quarantine_locked_partition/README.md` (pipes was accessed once, geometry-only, before the check; disclosed and deleted; terrace/delivery_area never downloaded). Usable: meadow, office, kicker (train), courtyard (dev). ETH3D is on the AGENTS "exposed, diagnostic-only" list: no generalisation claim from it.
- Unit of statistical independence: AV2 = log (scene), ETH3D = scene. ETH3D has 3-4 scenes, so every ETH3D statement is descriptive, not inferential.

## Phase 1 — geometric correctness (done before this file; results in `tables/`)
Synthetic unit tests (13) + real GT: ETH3D laser-scan GT reprojection (planar-z convention confirmed vs ray-length; perturbation sensitivity) and AV2 photometric pose-chain test.

## Phase 2 — diagnosis (frozen foundations; ViT-B all pairs, ViT-L and FoundationGeo on a fixed 1/3 hash subset of AV2 anchors + all ETH3D views)
Primary quantities per pair/regime: y*_A, y*_B (AbsRel-optimal log scales), cross-view residual rho at GT-co-visible points (true poses/intrinsics), scale-removed residual, common-scale label-free estimate y_hat = argmin_y median|rho(e^y D_A, e^y D_B)|.
**Useful-information criteria (frozen now):** metric-pose supervision "contains useful information beyond per-image depth labels" only if, for the foundation/regime tested, on pairs with informative geometry (median |t_z|/z >= 0.05 for AV2; baseline/depth >= 0.1 for ETH3D):
 (C1) corr(y_hat, y*_A) >= 0.5 and OLS slope in [0.5, 1.5] (scene-cluster bootstrap CI excludes 0 for the correlation);
 (C2) median |y_hat - y*_A| <= 0.7 * SD(y*_A) (the estimate is better than the dataset mean);
 (C3) label-free correction e^{y_hat} improves mean AbsRel over T0 by >= 5 % AND beats the train-fold constant, paired by scene (AV2) with CI excluding 0;
 (C4) the same sign of effect for the other foundation(s) tested.
 A foundation/dataset failing C1-C3 => "no demonstrated useful information"; underpowered (<20 AV2 logs or <5 ETH3D scenes in a stratum) is reported INCONCLUSIVE, never as a pass.
 Also reported (no pass/fail): decomposition of cross-view residual into global scale / focal (U vs K) / local geometry; coverage gain (fraction of pixels with a cross-view constraint vs labelled pixels); dependence on camera (front vs side) and displacement.

## Phase 3 — conditional training (ONLY if C1-C4 pass for ViT-B on AV2 at least; otherwise stop and report)
ViT-B (A.vitb), same T3o/T3-type adapter architecture as session 4 is NOT reused; new minimal prototype decided after Phase 2 (identical architecture for all arms). Arms with matched budgets and seeds:
 T0 foundation; constant calibration (train constant); SUP = ordinary single-image supervised loss; MV = SUP + cross-view metric-pose loss. Scene-disjoint: fit = AV2 train logs (+ ETH3D train scenes if used), evaluate AV2 dev logs and ETH3D dev scene.
 Budgets 150 -> 600 -> 2,000 steps, each extension only if the held-out MV-vs-SUP paired difference justifies it. Generalisation gate G (session-2 definition) unchanged; criteria not measurable with the available units (>= 5 adequate families) are reported "not measurable", power-limited results "inconclusive".
 Single-image inference only; poses/intrinsics/partners are training-time only.
