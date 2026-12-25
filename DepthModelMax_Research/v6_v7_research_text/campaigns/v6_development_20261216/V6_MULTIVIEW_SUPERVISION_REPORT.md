# V6 — Session 5: Controlled Multi-View Metric Supervision (report)

Campaign `v6_development_20261216`, session 5 (2026-12-18), Apple M-series / MPS fp32. Instructions: `session5/RULES.md`; pre-registration: `session5/PREREGISTRATION.md` (written before any model-based cross-view number existed; criteria **not modified**). Code: `depthModelMax/v6/mv/` (19 tests: 10 geometry, 3 AV2/ETH3D parsing, 6 consensus; additive) and `session5/src/`. Tables/figures with underlying data: `session5/tables/`, `session5/figures/`. Per-pair outputs: `session5/experiments/diag_*.jsonl`.

**Evidence status.** All AV2/ETH3D data used here are train/dev (AV2 `v6split1` train+dev logs; ETH3D train/dev scenes by the same hash rule). ETH3D is an *exposed, diagnostic-only* dataset (AGENTS §10) and has only 4 usable scenes: every ETH3D statement is descriptive. Nothing here is a confirmation or a generalisation claim.

## A. Executive summary

1. **Phase 1 (geometric correctness): passed.** The metric reprojection chain is validated on synthetic scenes (19 tests incl. occlusion, planar-z convention, pose conventions, and the scale/translation non-identifiability the owner warned about) **and on real ground truth**: ETH3D laser-scan GT reprojects between calibrated views with median |log ratio| 1.3e-4 – 3.1e-4 (planar-z convention confirmed; the ray-length alternative gives 2.8–5.6 %), a 5 % translation error or 1 % focal error is clearly visible; AV2 metric ego poses beat 10 %-perturbed translation in 95.9 % of 988 real pairs and a 1° rotation error in 97.4 % (photometric test, independent of the LiDAR/depth pipeline).
2. **Phase 2 (diagnosis of frozen foundations): the pre-registered usefulness criteria are NOT met.** For ViT-B (all 1,471 pairs), ViT-L and FoundationGeo (1/3 subset + all ETH3D), a label-free per-pair estimate of a view's metric scale from cross-view consistency with true poses has correlation with the oracle scale of **−0.08 to 0.06** (pre-registered common-scale estimator) and **0.05–0.21** (post-hoc two-scale estimator) on AV2 (63 logs) and **0.0–0.16 / 0.28–0.42** respectively on ETH3D (4 scenes, descriptive), against the required ≥ 0.5 (C1 FAIL everywhere). Applying the label-free correction **worsens** AbsRel on AV2 by +36…+100 % (C3 FAIL). ETH3D results are descriptive (4 scenes): the best case (FoundationGeo U, two-scale) improves raw AbsRel −18.9 % (−8.3 % vs a constant) but C1 still fails (corr 0.42).
3. **Decomposition.** On ETH3D global scale accounts for 90–92 % of the cross-view inconsistency (RMS² share), local geometry 7–12 %, focal (U vs K) < 1 %; on AV2 (sparse LiDAR, moving traffic) scale 21–40 %, local 59–83 %, focal ≈ 0–1.7 %. The solver's focal error is strongly anti-correlated with the scale error (corr −0.47 AV2 ViT-B, −0.61/−0.62 ETH3D ViT-B/FG), i.e. focal bias is *one cause* of the scale error, but fixing the focal alone moves cross-view consistency by < 2 %.
4. **A different finding, flagged post-hoc and exploratory:** the **relative** scale between two views of the same scene is recoverable from the same consistency constraint with correlation **0.74–0.86** to the oracle relative scale (all three foundations, U and K; slope 0.54–0.97), even though the absolute scale is not. This is the quantity the strategic review's consensus labels use (§4.6, C1); it motivates experiment E0, which is run separately (`V6_CONSENSUS_LABEL_AUDIT.md`).
5. **Dense reach:** cross-view constraints can touch ≈ 48 % of AV2 anchor pixels versus 1.9 % labelled by LiDAR (≈ 28× more pixels); ETH3D: 68 % vs 49 %.
6. **Phase 3 (training) was NOT run**, as pre-registered: it was conditional on C1–C4, which fail for ViT-B on AV2 (the pre-requisite). No ViT-B prototype, no matched-budget arms, no 150/600/2,000-step runs. **Stop condition honoured; no compute was spent on training.**
7. **Is there useful information in metric-pose supervision beyond per-image labels?** For *absolute* scale of a single image: **no demonstrated information** at the pair level (noise SD of the label-free estimate 0.30–0.45 vs the SD of the oracle scale errors 0.10–0.21). Where labels exist they carry far more scale information. What multi-view geometry adds is (i) coverage (≈ 28× more pixels on AV2), (ii) *relative* scale between views (corr ≈ 0.8) and (iii) independence from the label sensor. Whether (ii) can be turned into a label that makes a monocular student better is E0/E1/E2, not answered here.
8. **Incidents (disclosed):** one ETH3D scene in the locked `final` partition (`pipes`) was downloaded and used for a geometry-only check before the partition rule was applied (details, deletion and fixes: `session5/quarantine_locked_partition/README.md`). A guard prevented the locked `confirm` scene `terrace` from being fetched. No model was ever evaluated on either. Downloads: **3,575,224,695 B** this session (cap 4 GB); ledger 20,857,094,025 B cumulative.

## B. Data, licensing, accounting and verification

| item | what | bytes | licence / terms | verification |
|---|---|---|---|---|
| AV2 metadata | calibration (intrinsics, ego_SE3_sensor), `city_SE3_egovehicle` poses (metres), cuboid annotations for the **66 train+dev logs** (confirm/final logs never touched) | 53,744,104 | CC BY-NC-SA 4.0 | intrinsics equal the cohort's `K_native`; poses interpolated as in the cohort's depth projection; photometric pose test (§C) |
| AV2 partner frames | 1,031 same-camera frames at ±1 s with ego displacement ≥ 2.0 m (81 % of 1,275 anchors qualify), stored at 0.5× like the cohort; S3 listings | 397,497,730 | CC BY-NC-SA 4.0 | within-log partners only (scene-disjoint partitions preserved) |
| ETH3D | high-res multi-view TRAINING scenes **meadow, office (train bucket), kicker (train), courtyard (dev)**: distorted JPG + COLMAP calibration/extrinsics + float32 GT depth dumps; `pipes` (final) deleted | 2,738,067,675 B for the four scenes + 382,715,186 B for `pipes` | no explicit licence text found on eth3d.net; anonymous public download links; research use, cite Schöps et al. CVPR 2017 (not verified further) | calibration `THIN_PRISM_FISHEYE` reproduces COLMAP's own undistorted images to 2.2 grey levels (6.6 with a 1 % focal change); poses metric (scene depths 0.8–23 m, baselines 0.05–20 m); depth = planar z (measured) |
| archive checksums | SHA-256 of every archive in `download_ledger.json` (entries `session=S5`) | | | listings in `manifests/eth3d_archive_listings/` |

ETH3D partition rule: `sha256("v6split1:eth3d:<scene>") mod 100`: meadow 38, office 52, kicker 50, courtyard 68 (usable); pipes 97 (final), terrace 84 and delivery_area 87 (confirm) are **locked**. Scene identity = ETH3D scene; AV2 identity = log.

## C. Phase 1 — geometric correctness (every transformation validated before any model output)

* **Conventions** (`depthModelMax/v6/mv/geometry.py`): camera x-right/y-down/z-forward; depth = planar z; K in pixel-centre coordinates (COLMAP/ETH3D corner coordinates converted); T_wc = world←camera; metres. 
* **Synthetic and parsing unit tests (13 pass for Phase 1; 6 more for the E0 consensus code):** unproject/project round trip and principal point; identity warp; two-view warp equals ray casting exactly where visible (median 1e-6); A→B→A round trip; **occlusion** by an occluder is classified; planar-z vs ray length; **scale information exists only through translation** (zero-baseline pairs are invariant to scaling both depth maps; translated pairs are penalised with minimum at s = 1); scene-and-translation rescaling leaves residuals unchanged (the non-identifiability); gradient flows to depth; quaternion/pose conventions; AV2 pose interpolation/composition; thin-prism fisheye model; COLMAP pose parsing.
* **ETH3D real GT** (`tables/eth3d_geometry_validation_meadow_office_courtyard_kicker.json`; 330 neighbour pairs; 776-px undistorted views; GT-GT co-visibility):

| scene | planar-z residual (median) | ray-length hypothesis | pairs within 2 % | 5 % translation error | 0.5° / 2° rotation | 1 % focal |
|---|---|---|---|---|---|---|
| meadow | 1.3e-4 | 2.8e-2 | 100 % | 5.1e-3 | 7.5e-4 / 2.8e-3 | 1.8e-3 |
| office | 2.8e-4 | 5.5e-2 | 100 % | 1.6e-3 | 1.7e-3 / 5.7e-3 | 3.2e-3 |
| courtyard | 1.9e-4 | 5.0e-2 | 100 % | 1.1e-3 | 1.0e-3 / 3.9e-3 | 9.3e-4 |
| kicker | 3.1e-4 | 5.6e-2 | 100 % | 3.2e-3 | 1.5e-3 / 3.7e-3 | 3.9e-3 |

* **AV2 real data, independent of the depth pipeline** (`tables/av2_geometry_validation.json`; 988 pairs, moving-object cuboids masked in both frames): mean median |I_A − I_B| is **7.7** at the true metric pose versus 11.5 / 11.7 (translation ×0.9 / ×1.1), 13.6 / 14.9 (×0.8 / ×1.25), 12.2 / 16.6 (rotation 1° / 3°), 12.3–12.4 (±100 ms pose time shift), 19.7 (zero translation), 26.4 (another pair's pose); the true pose is better than each perturbation in 95.8–98.7 % of pairs (94–98 % for pairs with ≥ 5 m displacement). Figure `figures/fig_phase1_validation.png` (+ csv).
* **Occlusion, invalid pixels and moving objects:** occlusion/front/inlier classes with z-buffered forward warp; bilinear taps rejected across depth edges (10 %); invalid/zero-depth excluded; AV2 moving tracks (city-frame speed > 0.5 m/s) are masked by projected cuboid hulls in anchor and partner. For *predictions* the visibility set is decided from ground truth (ETH3D GT–GT) or from transferred LiDAR labels with B's own median scale removed (AV2, labelled `transfer_scale_gated`), never from the prediction being evaluated.

## D. Phase 2 — diagnosis of the frozen foundations

Pairs: AV2 1,031 (anchor = cohort view with LiDAR GT, partner = same camera ±1 s) for ViT-B (1,012 usable), 344 on the hash-fixed 1/3 subset for ViT-L and FoundationGeo; ETH3D 440 GT-co-visible pairs (4 scenes) for all three. Regimes U (unknown focal) and K (true focal). The new inference path reproduces the session-1 cached oracle scales (corr 0.996 on AV2 anchors).

### D1. Pre-registered usefulness criteria (informative-geometry subsets; AV2 |t_z|/z ≥ 0.05, ETH3D baseline/depth ≥ 0.1)
| foundation | data | regime | pairs (groups) | estimator | informative-subset corr [CI] | calib. slope | med abs err vs mean-predictor | C1 | C2 | AbsRel vs raw [CI] | vs constant [CI] | C3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A.vitb | av2 | U | 880 (63) | common scale (pre-reg.) | 0.02 [-0.02, 0.08] | 0.06 | 0.160 vs 0.066 | FAIL | FAIL | +84.5% [+67.5, +100.5] | +84.5% [+67.5, +100.5] | FAIL |
| A.vitb | av2 | U | 880 (63) | two-scale (post-hoc) | 0.13 [0.08, 0.24] | 0.27 | 0.083 vs 0.066 | FAIL | pass | +43.4% [+33.0, +54.0] | +43.4% [+33.0, +54.0] | FAIL |
| A.vitb | av2 | K | 879 (63) | common scale (pre-reg.) | 0.06 [0.02, 0.15] | 0.14 | 0.157 vs 0.055 | FAIL | FAIL | +98.0% [+78.7, +117.7] | +98.0% [+78.7, +117.7] | FAIL |
| A.vitb | av2 | K | 879 (63) | two-scale (post-hoc) | 0.09 [0.05, 0.21] | 0.20 | 0.084 vs 0.055 | FAIL | pass | +52.2% [+39.5, +64.9] | +52.2% [+39.5, +64.9] | FAIL |
| A.vitb | eth3d | U | 404 (4) | common scale (pre-reg.) | 0.16 [n/a: <8 scenes] | 0.46 | 0.316 vs 0.085 | FAIL | FAIL | +116.0%  | +131.6%  | inconclusive (4 scenes) |
| A.vitb | eth3d | U | 404 (4) | two-scale (post-hoc) | 0.41 [n/a: <8 scenes] | 0.87 | 0.075 vs 0.085 | FAIL | pass | +0.5%  | +7.7%  | inconclusive (4 scenes) |
| A.vitb | eth3d | K | 404 (4) | common scale (pre-reg.) | 0.13 [n/a: <8 scenes] | 0.43 | 0.304 vs 0.059 | FAIL | FAIL | +144.2%  | +184.6%  | inconclusive (4 scenes) |
| A.vitb | eth3d | K | 404 (4) | two-scale (post-hoc) | 0.39 [n/a: <8 scenes] | 0.92 | 0.072 vs 0.059 | FAIL | pass | +9.1%  | +27.2%  | inconclusive (4 scenes) |
| A.vitl | av2 | U | 297 (62) | common scale (pre-reg.) | -0.08 [-0.16, 0.09] | -0.12 | 0.130 vs 0.058 | FAIL | pass | +75.6% [+63.0, +94.1] | +85.8% [+67.2, +111.9] | FAIL |
| A.vitl | av2 | U | 297 (62) | two-scale (post-hoc) | 0.06 [0.01, 0.23] | 0.07 | 0.076 vs 0.058 | FAIL | pass | +35.6% [+22.5, +54.3] | +43.5% [+25.5, +68.7] | FAIL |
| A.vitl | av2 | K | 296 (62) | common scale (pre-reg.) | -0.02 [-0.12, 0.27] | -0.04 | 0.145 vs 0.046 | FAIL | pass | +100.4% [+79.4, +132.9] | +100.4% [+79.4, +132.9] | FAIL |
| A.vitl | av2 | K | 296 (62) | two-scale (post-hoc) | 0.05 [-0.01, 0.29] | 0.06 | 0.083 vs 0.046 | FAIL | pass | +54.6% [+36.8, +79.3] | +54.6% [+36.8, +79.3] | FAIL |
| A.vitl | eth3d | U | 404 (4) | common scale (pre-reg.) | -0.00 [n/a: <8 scenes] | -0.02 | 0.245 vs 0.048 | FAIL | FAIL | +201.6%  | +226.2%  | inconclusive (4 scenes) |
| A.vitl | eth3d | U | 404 (4) | two-scale (post-hoc) | 0.28 [n/a: <8 scenes] | 0.80 | 0.058 vs 0.048 | FAIL | pass | +50.6%  | +62.9%  | inconclusive (4 scenes) |
| A.vitl | eth3d | K | 404 (4) | common scale (pre-reg.) | 0.04 [n/a: <8 scenes] | 0.15 | 0.230 vs 0.053 | FAIL | FAIL | +176.9%  | +227.3%  | inconclusive (4 scenes) |
| A.vitl | eth3d | K | 404 (4) | two-scale (post-hoc) | 0.31 [n/a: <8 scenes] | 0.84 | 0.055 vs 0.053 | FAIL | pass | +38.6%  | +63.8%  | inconclusive (4 scenes) |
| foundationgeo | av2 | U | 299 (62) | common scale (pre-reg.) | 0.02 [-0.03, 0.23] | 0.03 | 0.129 vs 0.037 | FAIL | pass | +93.5% [+61.8, +136.8] | +92.5% [+61.2, +133.5] | FAIL |
| foundationgeo | av2 | U | 299 (62) | two-scale (post-hoc) | 0.21 [0.14, 0.33] | 0.29 | 0.072 vs 0.037 | FAIL | pass | +42.5% [+10.8, +80.0] | +41.8% [+10.8, +77.9] | FAIL |
| foundationgeo | av2 | K | 299 (62) | common scale (pre-reg.) | 0.01 [-0.03, 0.23] | 0.02 | 0.123 vs 0.032 | FAIL | pass | +98.1% [+65.4, +144.0] | +98.1% [+65.4, +144.0] | FAIL |
| foundationgeo | av2 | K | 299 (62) | two-scale (post-hoc) | 0.18 [0.08, 0.29] | 0.25 | 0.076 vs 0.032 | FAIL | pass | +50.7% [+17.1, +94.1] | +50.7% [+17.1, +94.1] | FAIL |
| foundationgeo | eth3d | U | 404 (4) | common scale (pre-reg.) | 0.04 [n/a: <8 scenes] | 0.10 | 0.294 vs 0.108 | FAIL | FAIL | +77.8%  | +101.2%  | inconclusive (4 scenes) |
| foundationgeo | eth3d | U | 404 (4) | two-scale (post-hoc) | 0.42 [n/a: <8 scenes] | 0.86 | 0.074 vs 0.108 | FAIL | pass | -18.9%  | -8.3%  | inconclusive (4 scenes) |
| foundationgeo | eth3d | K | 404 (4) | common scale (pre-reg.) | 0.03 [n/a: <8 scenes] | 0.08 | 0.243 vs 0.071 | FAIL | FAIL | +124.0%  | +135.9%  | inconclusive (4 scenes) |
| foundationgeo | eth3d | K | 404 (4) | two-scale (post-hoc) | 0.41 [n/a: <8 scenes] | 0.91 | 0.071 vs 0.071 | FAIL | pass | +2.8%  | +8.3%  | inconclusive (4 scenes) |

*Reading.* C1 (corr ≥ 0.5 with calibration slope in [0.5, 1.5], CI excluding 0) fails for every foundation, dataset and regime, for both estimators; AV2 correlations are −0.08 to 0.21. The "common scale (pre-reg.)" estimator is worse than the dataset-mean predictor (median abs error 0.13–0.16 vs 0.04–0.07). C2 "passes" numerically for several post-hoc rows, but its definition is weak (a near-constant predictor also passes: the dataset-mean predictor's own error is shown in the table), so it adds no support. **C3 fails everywhere on AV2** (+36…+100 % AbsRel); ETH3D rows are labelled *inconclusive* (4 scenes cannot support a CI), and C1 already fails there. C4 (consistency across foundations) is therefore moot: the sign is negative for all three. The two-scale estimator was developed **after** seeing the pre-registered one fail, is flagged post-hoc, and was evaluated under the same frozen criteria.

### D2. Decomposition: global scale vs focal vs local geometry (frozen models, scale removal by oracle per-view scales)
| foundation | data | pairs | RMS rho raw (U) | scale share | focal (U-K) share | local-geometry share | y* mean (U) | y* SD (U) | mean log(f_solver/f_true) | corr(focal err, y*_U) | AbsRel raw U -> oracle-scale U |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A.vitb | av2 | 1012 | 0.140 | 34% | 1.7% | 64% | +0.009 | 0.153 | -0.075 | -0.47 | 0.146 -> 0.099 |
| A.vitb | eth3d | 440 | 0.129 | 92% | 0.8% | 7% | -0.054 | 0.149 | -0.002 | -0.61 | 0.137 -> 0.029 |
| A.vitl | av2 | 344 | 0.136 | 40% | 1.0% | 59% | +0.039 | 0.208 | -0.083 | -0.29 | 0.160 -> 0.090 |
| A.vitl | eth3d | 440 | 0.086 | 91% | 0.0% | 10% | -0.018 | 0.102 | -0.011 | -0.21 | 0.088 -> 0.024 |
| foundationgeo | av2 | 344 | 0.121 | 21% | 0.0% | 83% | -0.033 | 0.191 | +0.036 | -0.17 | 0.133 -> 0.086 |
| foundationgeo | eth3d | 440 | 0.111 | 90% | 0.0% | 12% | -0.127 | 0.149 | +0.088 | -0.62 | 0.173 -> 0.028 |

*Method.* ρ = log z_exp − log D_B at co-visible points; "scale share" = 1 − RMS²(ρ with oracle per-view scales removed)/RMS²(ρ raw); "focal share" = RMS²(U) − RMS²(K) after scale removal; "local" = RMS²(K, scale removed). Medians over pairs; AV2 shares are depressed by sparse LiDAR, moving traffic and the occlusion gate.

### D3. Relative scale between views (post-hoc, exploratory; motivates E0)
| foundation | data | regime | pairs (groups) | corr(est. relative scale, oracle) | slope (est on true) | SD oracle rel. scale | residual SD | corr(est. absolute scale, y*_A) |
|---|---|---|---|---|---|---|---|---|
| A.vitb | av2 | U | 1012 (63) | 0.79 | 0.68 | 0.281 | 0.175 | 0.14 |
| A.vitb | av2 | K | 1011 (63) | 0.81 | 0.71 | 0.270 | 0.161 | 0.10 |
| A.vitb | eth3d | U | 440 (4) | 0.85 | 0.96 | 0.165 | 0.097 | 0.40 |
| A.vitb | eth3d | K | 440 (4) | 0.82 | 0.95 | 0.139 | 0.092 | 0.39 |
| A.vitl | av2 | U | 344 (63) | 0.75 | 0.54 | 0.323 | 0.215 | 0.06 |
| A.vitl | av2 | K | 343 (63) | 0.75 | 0.54 | 0.306 | 0.203 | 0.05 |
| A.vitl | eth3d | U | 440 (4) | 0.74 | 0.93 | 0.112 | 0.094 | 0.26 |
| A.vitl | eth3d | K | 440 (4) | 0.76 | 0.94 | 0.106 | 0.086 | 0.31 |
| foundationgeo | av2 | U | 344 (63) | 0.74 | 0.56 | 0.314 | 0.212 | 0.20 |
| foundationgeo | av2 | K | 344 (63) | 0.73 | 0.55 | 0.313 | 0.213 | 0.17 |
| foundationgeo | eth3d | U | 440 (4) | 0.86 | 0.97 | 0.139 | 0.079 | 0.41 |
| foundationgeo | eth3d | K | 440 (4) | 0.84 | 0.94 | 0.138 | 0.085 | 0.39 |

Relative scale is recovered far better (corr 0.74–0.86) than absolute scale (≤ 0.4): the cost surface in the relative parameter is sharp because it multiplies the whole depth range, while the absolute parameter enters only through t_z/z. The residual SD of the relative estimate (0.08–0.22) is still 55–80 % of the SD of the oracle relative scale on AV2 (regression slope 0.54–0.71), so a consensus built from it carries noise; E0 measures how much remains.

### D4. Coverage and the information that labels already carry
Cross-view constraints reach ≈ 48 % of AV2 anchor pixels (dense predicted geometry, no occlusion test) versus 1.9 % labelled by LiDAR; on ETH3D 68 % vs 49 % (labels already dense). Per-image labels pin the oracle scale directly; the label-free pose estimate has noise SD 0.30–0.45 (vs oracle-scale SD 0.10–0.21), and the cross-view residual is dominated by the foundation's own view-to-view scale mismatch and local geometry error divided by a weak sensitivity (median |t_z|/z = 0.16 on AV2, 0.24 on ETH3D): ρ ≈ −(s−1)·t_z/z_B for a common scale error s.
Dependence on geometry: Per camera (ViT-B, U, two-scale estimator): ring_front_center 0.19 and ring_front_right 0.22 (median |t_z|/z 0.22 / 0.28), rear cameras 0.11–0.15, but ring_front_left 0.02 and stereo_front_left 0.03 despite large |t_z|/z (0.19 / 0.24); side cameras 0.05 / 0.02 (|t_z|/z 0.05 / 0.07: motion perpendicular to the optical axis). Even the best cameras stay below 0.25.

## E. Phase 3 — conditional training: not run

Pre-registered trigger: C1–C4 pass for ViT-B on AV2 at least. They do not (§D1). Therefore none of the following was run: ViT-B prototype with cross-view metric supervision; the four matched arms (unmodified foundation / constant calibration / ordinary single-image supervision / identical training + cross-view loss); the 150-, 600-, 2,000-step ladder. **No training was justified by the evidence, and none was performed.** The previous-session constant-calibration and single-image-supervision baselines (S4) are unchanged and uncompared here because the comparison never started.

## F. What would change this conclusion
* The per-pair *absolute* scale estimate is limited by committee-level view-to-view scale mismatch. It improves only with (a) metric poses of higher quality *and* depth predictors whose local geometry is much better than their scale (ETH3D: local 7–12 % of the residual; AV2: 59–83 %), or (b) averaging many views per scene (the consensus route, E0).
* More informative geometry (forward/zoom-like motion on front cameras; ETH3D-like baselines) gave correlations of 0.27–0.42 at best, still below the pre-registered 0.5, and only on 4 ETH3D scenes (descriptive).
* ETH3D/AV2 offer too few independent scenes (4 and 63 logs of one rig) to test generalisation of a trained model anyway: any Phase-3 outcome would have been underpowered (inconclusive by the pre-registration).

## G. Storage management and cleanup ledger
Temporary downloads removed after verification (`session5/cleanup_ledger.json`): ETH3D archives (2.6 GB) and extracted raw data of the four scenes (≈ 12 GB; float32 depth dumps and 6048×4032 JPGs) — **14.8 GB** — after saving: validation tables, archive SHA-256 (ledger) and file listings, the derived 776-px views (43 MB) with a SHA-256 manifest (`manifests/kept_data_sha256.json`, 1,515 kept files), and the pair lists. Kept because E0 reuses them: AV2 metadata (52 MB), AV2 partner frames (264 MB), derived ETH3D views, and the committee/ViT-B prediction caches (1.2 GB, reproducible). Earlier `pipes` deletion is recorded in the same ledger. Nothing from Lambda evidence, other campaigns or user data was deleted. Raw ETH3D data would have to be re-downloaded (counts against the cap again) to repeat the Phase-1 ETH3D validation from scratch; its saved outputs are the evidence.

## H. Recommendation
* **No training investment follows from Session 5.** Metric-pose consistency does not provide a usable *absolute* per-image scale label with these foundations; it does expose relative scale between views. The decision value of that observation is exactly what E0 measures; it must not be read as a Session-5 pass.
* Keep: the validated geometry library (`mv/`), the ETH3D/AV2 loaders, the locked-partition guards and the cleanup/ledger tooling.
