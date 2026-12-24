# V6 session 3: independent physical metric evidence (report)

Date 2026-12-17 · machine Apple M5, 32 GiB · all numbers below were produced in this session by the code under `metric_evidence_review/pilots/` (136 synthetic tests pass) and are stored under
`metric_evidence_review/pilots/runs/` (per-view outputs, configs, source snapshots) and `report_tables/session3/`, `figures/session3/` (every table/figure has its CSV).

**Evidence status of everything here.** All cohorts are the repeatedly examined session-2 `train`+`dev` cohorts (2,816 views, 9 families). Every number is *exploratory development evidence*, not confirmation.
`confirm` and `final` partitions were never read (`units.check_buckets`; asserted by tests). Foundation pretraining exposure (documented in the foundations' papers, not verified here) is a separate matter from V6/pilot training exposure:
V6 heads were not used in any arm except the optional OOF V6 comparison in PC-0; no pilot parameter was fitted on an outer held-out family (all constants/consensus weights are leave-one-family-out; control and consensus fits use the other
families only). No dataset is claimed "unseen" or "clean". The session-2 gate G (`common/gate.py`) is unchanged.
Protocol labels: **U** = unknown intrinsics (the foundation's own focal unless an arm says otherwise), **K/known** = true intrinsics (oracle control, evaluation only); **raw** = no affine alignment; **common** = V6 short-side feed.

---

## A. Executive verdict

1. **No candidate passes the session-2 generalisation gate G; no new architecture is recommended.** GeoCalib (independent camera calibration) and the externally sourced object-size evidence both fail to add transferable metric evidence on these cohorts.
2. **GeoCalib is not retained for metric depth.** Its focal error is 3–4× the foundations' own (pooled RMSE 0.08–0.32 log vs 0.04–0.14), and re-solving the geometry at its raw focal worsens AbsRel by +44 % (ViT-L), +32 % (FoundationGeo), +45 % (ensemble) [U, raw]. The training-only consensus of a foundation's focal and GeoCalib's improves ViT-L by −6.3 % [−8.4, −4.1], but a *matched constant focal-bias correction with no GeoCalib information* gives −6.0 % and consensus-minus-control is −0.3 % [−1.5, +1.1]: the gain is the constant bias correction, not independent camera evidence. In the two-foundation ensemble the camera-assisted variants are −1.0 % [−1.9, −0.1] (own-set) / +0.2 % [−0.7, +1.1] (three-way) vs the untrained ensemble, ARKitScenes worse by +13–14 %. GeoCalib is **retained for gravity only** under the pre-registered pooled rule (89.9 % of plausible-floor views within 15°), with a documented failure mode on ARKitScenes (57.7 %) and TUM fr1 (74.6 %).
3. **Headroom exists but is not reachable with these cues.** With *true* intrinsics the ensemble improves by −15.2 % [−17.5, −12.8] (composite 0.0814 vs 0.0959); that recovers ≈25 % of the scalar-oracle headroom (0.0389). The independent focal estimators recover ≈1–2 % of it.
4. **The external object-size pilot stopped at the pre-registered Tier-1 gate.** Of 134 scene-balanced views only 5 contain a GT-measurable instance of an externally sourced category (3.7 %, Wilson-95 % upper bound 8.4 %; required point ≥ 25 % and upper ≥ 50 %); 0 of 3 sourced categories meet the accuracy/variance limits. This is *inadequate coverage, not absence of signal*: where a mask exists the extent is reconstructed accurately (robust log-SD of the oracle-scale reconstruction error 0.067 person n=5, 0.020 door n=2, 0.10 chair n=45, 0.105 table/desk n=32), but the only sourced categories (person, sheet of paper, door) are almost never present, and the measured extents of masks deviate strongly from nominal sizes (truncation/occlusion/pose). The full pilot (known-camera recovery, unknown-camera joint focal/scale, prior-variant comparison, combined cue) was **not run**, by rule.
5. **Cached Depth Pro 2 (PC-0) remains NON_DEPLOYABLE and informative-but-noisy**: its scale error is nearly uncorrelated with the ensemble's (r = 0.02) but 7.6× noisier; leave-one-family-out fusion improves SUN RGB-D KV1/KV2 (−7.6 %, −5.8 %), is neutral-to-worse on AV2 (+2.9 %, unresolved), −5.4 % [−8.7, −1.8] vs a constant on the 2 adequate families. It needs Depth Pro 2 re-run at GT-independent pixels (weights deleted; not authorised) to become a deployable test.
6. Paired FARO/LiDAR label diagnostic: the raw LiDAR arrays were not retained, so only a **derived** estimate is possible: label modality shifts the optimal log-scale by ≈0.013, about a tenth of the between-family spread of oracle scales (−0.03 … +0.09 excluding TUM). It does not explain the ARKit failure.
7. Resource use: 1.959 GB of the 2.2 GB session allowance (incl. one wasted 5.2 MB capped transfer); ledger reconciled; 6.6 GB of new campaign storage.

---

## B. Model compatibility and actual smoke-test results (real models, this machine)

| Item | Result |
|---|---|
| GeoCalib weights `geocalib-pinhole.tar` (116,074,121 B, CC BY 4.0) | SHA-256 `86d6aeac…722ac` recorded (no upstream digest exists); loaded with `torch.load(weights_only=True)` — no unpickling of arbitrary objects |
| GeoCalib source | pinned commit `1dedb29f…` fetched file-by-file (the repository zip is ~28 MB of demo media and tripped the 5 MB cap once: 5,242,880 B wasted, accounted); every file verified against its git blob SHA-1 |
| kornia 0.8.2 + kornia_rs 0.2.0 | installed only into the campaign `--target` directory (shared environment untouched); `preproc_backend = kornia` (no stub) for every run |
| GeoCalib CPU / MPS | finite, unit gravity on all 2,816 views (0 failures); CPU 0.8–0.95 s/view, MPS ≈0.23 s/view (2,816 views in 10.7 min) |
| GeoCalib CPU↔MPS parity | focal relative difference ≤ 8e-7, gravity ≤ 7e-6° (after seeding) |
| **GeoCalib non-determinism (found)** | `geocalib/modules.py:132` draws `torch.rand`; unseeded repeats of one image varied by up to 1.3 % in f. The wrapper now seeds per call (bit-reproducible, CPU = MPS) |
| **GeoCalib gravity sign (found)** | `vec3d` is the **UP** vector in a y-down camera (level camera → (0,−1,0)); the wrapper stores the canonical down vector `g_cam = −vec3d`. 40 plausible-floor views of the 60-view check: 95 % within 10° (unfiltered 79 %). 8 of 48 GT floor fits were walls facing the camera (|n_z| > 0.85) and were screened *after* seeing the first 24-view run (disclosed in `SESSION3_PREREGISTRATION.md`; both fractions reported) |
| V6 foundations (dense pass) | cache parity median \|Δlog D\| 4e-8 … 7e-6 (ViT-L and FoundationGeo, MPS and CPU); NumPy reference re-solve vs V6 LM solver at a forced focal: median relative depth difference 1.3e-3 / 2.1e-3 / 2e-5 (ViT-L, 3 views; FoundationGeo uses a scale field: reference parity **not tested**); CPU↔MPS 1e-7 … 7e-6; forward 0.8 s MPS vs 2.1 s CPU (ViT-L) |
| GroundingDINO-base (934,347,332 B) and SAM 2.1-large (897,903,899 B) | load offline; `Sam2Model` loads the `sam2_video`-typed checkpoint with a transformers warning (works); closed-vocabulary detections finite |
| Detector CPU↔MPS | same detections, boxes within 0.013 px, scores within 6e-4 → detector on MPS (2.6–2.8 s/view; CPU 4.4–5.0 s) |
| **SAM 2.1 CPU↔MPS mask parity (FAILED, criterion kept)** | mask IoU for identical boxes: min 0.837, median 0.98 over 37 detections / 12 views (worst: large furniture masks, multimask ambiguity). The criterion (IoU > 0.95) was not relaxed; SAM therefore runs on **CPU** (≈2.5 s/view) |
| Peak RSS | GeoCalib ≈3 GB, dense-pass smoke 2.9–4.3 GB, GroundingDINO+SAM smoke 4.7 GB (never near the 32 GiB limit; swap constant at 1.3 GB) |

Mock-world rehearsal (network blocked, mock models) and 136 synthetic tests cover every driver, resumption/checkpointing, accounting, snapshot identity and runtime no-leak checks (`PILOT_READINESS.md`).

---

## C. Cached complementary-evidence analysis (PC-0; **NON_DEPLOYABLE**: the cue uses the GT-valid pixel locations of the cache; dev views only; exploratory)

Cohort: 581 dev views (AV2 384 / SUN KV1 31 / KV2 97 / RealSense 33 / Xtion 36), no new inference, Depth Pro 2 not re-downloaded. Stages `pc0`, `pc0_ext`. Protocol: U, raw; AbsRel at the cached GT-valid pixels; ARKit and TUM have no cached Depth Pro 2 output.

| Arm (mean AbsRel, pooled over the 581 views) | value |
|---|---|
| ViT-L raw / FoundationGeo raw / Depth Pro 2 raw | 0.1193 / 0.1007 / 0.1938 |
| Untrained ensemble (geometric mean ViT-L, FoundationGeo) | 0.0964 |
| Ensemble + leave-one-family-out constant | 0.0956 |
| Ensemble + DP2 cue (LOFO β) | 0.0968 |
| Ensemble + constant + DP2 cue | 0.0938 |
| Ensemble oracle scalar | 0.0680 |
| ViT-L + OOF V6 head (session-2 R0, seed 0) | 0.1167 (vs ViT-L raw: AV2 −9.7 %, KV1 +0.8 %, KV2 +28 %, RealSense +25 %, Xtion +18 %) |

Error structure (HC1, measured, not assumed): corr(y\*_ens, y\*_DP2) pooled 0.031, within-family 0.022 (Spearman 0.38, winsorised 0.37); sd ratio DP2/ensemble 7.64 (robust 1.56 → heavy-tailed); within-family correlation of oracle-scale errors ViT-L–FoundationGeo 0.50, ViT-L–DP2 0.018, FoundationGeo–DP2 0.022; best single model per view: FoundationGeo 63.5 %, ViT-L 28.1 %, DP2 8.4 %. Cue split-half reliability 0.999 (the cue is stable; its noise is model error, not pixel sampling).
Conditional (within-family partial) correlation of the cue with the ensemble's oracle scale: AV2 0.20 [0.13, 0.26] (16 groups, unresolved), SUN KV1 0.60 [0.31, 0.78] (31 groups), KV2 0.31 [−0.04, 0.56] (26 groups), RealSense 0.25 (5 groups), Xtion 0.46 (3 groups). Negative controls (shuffled within family; other frame of the same scene group): ΔAbsRel 0.002 / 0.003, i.e. the effect is not a generic artefact.
LOFO fusion vs the untrained ensemble (per family, scene-cluster bootstrap): AV2 +2.9 % [+1.8, +4.3] (unresolved), KV1 −7.6 % [−12.8, −2.2], KV2 −5.8 % [−8.7, −1.9], RealSense +2.4 %, Xtion −8.0 % (unresolved); aggregate over the 2 adequate families −6.7 % [−9.7, −3.4]; **vs the constant-calibrated ensemble −5.4 % [−8.7, −1.8]**. Pilot criteria: HC1 (sd ratio ≤ 2) fail (7.6); HC2 (CI lower bound ≥ 0.15 in ≥ 3 families) fail (1 adequate family); HC3 numerically met on only 2 adequate families, which HC2 deems insufficient. Gate G: not satisfiable (INCOMPLETE/FAIL: 2 adequate families, no full-map, no seeds).
Reading: Depth Pro 2 carries *complementary but noisy* scale information on SUN RGB-D; whether it transfers deployably is not answerable from this cache. (Tables: `pc0_ext_*.csv`.)

---

## D. GeoCalib focal and gravity results

**Focal (log f_norm, raw estimators; 9 families; `focal_estimators_per_family.csv`).**

| family (views) | ViT-L bias / RMSE | FoundationGeo bias / RMSE | GeoCalib bias / RMSE |
|---|---|---|---|
| ARKit iPad (669) | −0.009 / 0.058 | +0.068 / 0.091 | +0.095 / 0.264 |
| AV2 ring (1275) | −0.080 / 0.109 | +0.036 / 0.063 | +0.044 / 0.184 |
| SUN KV1 (137) | −0.018 / 0.075 | +0.047 / 0.074 | +0.003 / 0.156 |
| SUN KV2 (278) | −0.038 / 0.053 | −0.014 / 0.042 | −0.011 / 0.083 |
| SUN RealSense (164) | −0.056 / 0.080 | −0.041 / 0.073 | +0.042 / 0.147 |
| SUN Xtion (72) | −0.104 / 0.118 | −0.058 / 0.077 | −0.058 / 0.156 |
| TUM fr1/fr2/fr3 (84/51/86) | −0.088/−0.027/−0.091 / 0.117/0.062/0.141 | +0.081/+0.059/−0.030 / 0.091/0.072/0.060 | +0.235/+0.225/+0.010 / 0.323/0.287/0.169 |

* **HA1 (independence)**: |corr(error_GeoCalib, error_solver)| ≤ 0.5 in 5/5 adequate families (ViT-L: 0.23, −0.19, 0.02, 0.14, 0.06; FoundationGeo: 0.27, 0.21, 0.06, 0.33, 0.33) — GeoCalib's focal error *is* nearly independent of the foundations' (unlike the foundations among themselves: 0.40, −0.04, 0.50, 0.36, 0.54), but independence is useless when the estimator is 3–4× noisier. Bias spread across the 5 adequate families: range 0.106, sd ≈ 0.04 (the threshold does not say which; moot because HA2 fails).
* **HA2 (accuracy)**: consensus RMSE ≤ 0.8 × best single (bias-corrected): met in **0/9, 0/9, 1/9** families (L+G, FG+G, L+FG+G; needs ≥ 4 adequate) → **fail**. Leave-one-*dataset*-out (`focal_lodo_dataset.csv`): L+G consensus RMSE 0.088/0.078/0.056/0.089 (ARKit/AV2/SUN/TUM) vs bias-corrected ViT-L alone 0.081/0.083/0.059/0.096: GeoCalib adds ≤ 8 % and is worse on ARKit; the three-way set gains come from FoundationGeo.
* **HA4 (gravity)** on all 2,816 views vs a GT-derived floor normal (diagnostic; `gravity_vs_gt_floor.csv`): a plausible floor exists in 2,072 views; pooled agreement ≤ 5° / 10° / 15°: 81.6 % / 87.6 % / **89.9 %** (≥ 85 % required → **pass**, covariance criterion not applied: layout unverified); median 1.7°. By family (≤ 15°): AV2 97.7 %, KV2 98.9 %, Xtion 98 %, TUM fr2 100 %, RealSense 90.4 %, KV1 87 %, TUM fr3 80 %, TUM fr1 74.6 %, **ARKit 57.7 %** (a 35 % failure mode at ≈ 90°; not explained by image orientation). HA5 (crop-scale stability) was not measured.

---

## E. Exact camera-assisted metric-depth evaluation

Every arm re-solves the depth shift at the arm's focal from a single network forward per view (`dense_<F>`, 2,816 views each, 0 failures, 0 fallbacks); pixels = the 2,048 cached GT-valid locations per view, common to all arms of a comparison. Constants are TRAIN-bucket median oracle scales of the *other* families. Composite = geometric mean of per-family mean AbsRel over the 5 adequate families (≥ 20 scene groups); TUM, Xtion are unresolved. Protocol U/raw unless marked ORACLE.

| Arm | composite AbsRel |
|---|---|
| A0 ViT-L raw / FoundationGeo raw | 0.1009 / 0.1088 |
| A1 at GeoCalib's focal: ViT-L / FoundationGeo / ensemble | 0.1455 / 0.1435 / 0.1388 |
| A2 own focal + GeoCalib (training-only consensus): ViT-L / FoundationGeo | 0.0946 / 0.1124 |
| **Matched control** (own focal, constant LOFO focal-bias correction, no calibrator): ViT-L / FoundationGeo / ensemble | 0.0949 / 0.1123 / 0.0942 |
| **A3 untrained ensemble (reproduces session 2: 0.0959)** | **0.0959** |
| A4 camera-assisted ensemble: E1 (each at its own consensus) / E2 (both at the three-way consensus) | 0.0950 / 0.0961 |
| Constant-calibrated ensemble (E0 + const / E2 + const) | 0.0959 / 0.0983 |
| A5 true-intrinsics oracle ensemble (evaluation only) | 0.0814 |

Paired scene-cluster comparisons (aggregate over adequate families, 95 % CI; `comparisons.csv`; worst = worst adequate family):

| Comparison | aggregate | frac. families improved | worst family | gate G |
|---|---|---|---|---|
| GeoCalib-focal ViT-L / FG / ensemble vs own solver | +44.2 % [+33.5, +55.9] / +31.9 % [+24.2, +40.6] / +44.7 % [+34.5, +56.4] | 0 / 0 / 0 | ARKit +201 % / +89 % / +162 % | FAIL |
| ViT-L consensus (L+G) vs solver | −6.3 % [−8.4, −4.1] | 0.80 | ARKit +24.1 % | FAIL |
| ViT-L matched constant control vs solver | −6.0 % [−8.3, −3.8] | 0.60 | ARKit +22.6 % | FAIL |
| **ViT-L consensus vs the control (what GeoCalib adds)** | **−0.3 % [−1.5, +1.1]** | 0.40 | +1.2 % | FAIL |
| FoundationGeo consensus (FG+G) vs solver | +3.2 % [+2.4, +4.1] | 0.40 | SUN KV2 +11.4 % | FAIL |
| FoundationGeo consensus vs its control | +0.01 % [−0.07, +0.11] | 0.60 | +0.3 % | FAIL |
| Three-way consensus: ViT-L / FoundationGeo vs solver | −1.6 % [−3.9, +0.6] / −3.2 % [−4.5, −2.1] | 0.6 / 1.0 | ARKit +20.9 % / −1.7 % | FAIL / FAIL |
| E1 vs E0 (untrained ensemble) | −1.0 % [−1.9, −0.1] | 0.80 | ARKit +13.9 % | FAIL |
| E2 vs E0 | +0.2 % [−0.7, +1.1] | 0.40 | ARKit +13.1 % | FAIL |
| E0 + constant vs E0 | −0.02 % [−0.9, +0.8] | 0.60 | ARKit +15.9 % | FAIL |
| matched-control ensemble (E_biascorr) vs E0 | −1.8 % [−2.7, −0.9] | 0.60 | ARKit +12.9 % | FAIL |
| E1 / E2 vs E_biascorr (GeoCalib's increment) | +0.8 % [+0.2, +1.5] / +2.0 % [+1.6, +2.5] | 0.4 / 0.0 | +3.2 % / +4.8 % | FAIL |
| E0 vs best member (ViT-L) / vs FoundationGeo | −4.9 % [−7.2, −2.7] / −11.9 % [−13.7, −10.1] | 0.8 / 1.0 | ARKit +19.6 % / −3.8 % | FAIL / INCOMPLETE |
| E_known (oracle intrinsics) vs E0 | −15.2 % [−17.5, −12.8] | 1.0 | −3.4 % | ORACLE |

Notes. (i) The consensus improves AV2/SUN because those families' ViT-L focals are biased low (−0.04 … −0.10) and a constant correction fixes it; ARKit's ViT-L focal is nearly unbiased (−0.009), so the same correction makes it worse — the family-dependent offset problem of session 2 reappears at the focal level. (ii) Focal RMSE improvements do not translate to metric depth except through the constant. (iii) Only 5 families are adequate; TUM (3 sequences, 4/2/4 groups) and Xtion (6 groups) are listed in the CSVs as unresolved. (iv) Oracle-intrinsics headroom per family: ARKit −16 %, AV2 −3 %, KV1 −10 %, KV2 −20 %, RealSense −25 %.
Source-pixel check: the sampled-pixel and full-map numbers agree in direction (section L).

---

## F. Object-size audit and category coverage (Tier 1; `pb_detect_bal24`, `pb_audit_bal24`, `pb_tier1_diag`)

Sample (pre-registered, label-free): ≤ 24 scene groups per family, one view each → **134 views** (ARKit 24, AV2 24, KV1 24, KV2 24, RealSense 22, Xtion 6, TUM fr1/fr2/fr3 4/2/4); GroundingDINO-base on MPS, SAM 2.1 on CPU, 10.7 min, 0 failures. Size table frozen (sha `a3c2083e…11c8`): **3 externally sourced entries** (person height, sheet of paper long edge, door height); 10 more categories are detected for audit only (no verified source; never used as nominal).

| Entry | detected | GT-measurable | deployment-side valid | mask-extent bias vs external centre (GT) | oracle-scale reconstruction error (median / robust SD; n) |
|---|---|---|---|---|---|
| person height (external) | 17 | 5 | 9 | −0.94 (n = 5; extents are of *visible masks*, truncated/seated) | +0.02 / 0.067 (5) |
| door height (external) | 34 | 2 | 9 | −0.60 (n = 2) | +0.001 / 0.020 (2) |
| sheet of paper (external) | 0 | 0 | 0 | – | – |
| chair | 171 | 48 | 100 | – (robust log-SD of measured heights 0.64; cross-family medians −1.06 … −0.29) | +0.011 / 0.102 (45) |
| table/desk | 166 | 32 | 59 | – (robust SD 0.32, 25 % outliers) | +0.042 / 0.105 (32) |
| kitchen counter / monitor / refrigerator | 39 / 14 / 4 | 8 / 2 / 3 | 11 / 9 / 3 | – | 0.23 / 0.02 / 0.002 |
| car / bus / bed / stop sign | 96 / 5 / 9 / 3 | 0 | 32 / 1 / 1 / 2 | – | no valid pair |

* **Coverage (HB2-type, GT-measurable):** 5/134 views (3.7 %); per family only SUN KV2 (4/24) and Xtion (1/6) have any; AV2/ARKit/KV1/RealSense/TUM: **0**. Deployment-side (no GT; predicted-geometry validity) 15/134 views (11 %). Pre-registered Tier-1 rule: S1 (point ≥ 0.25 and Wilson upper ≥ 0.50): **not met** (0.037; 0.084); S2 (≥ 2 sourced categories with ≥ 10 valid instances, |bias| ≤ 0.10, SD ≤ 0.20): **not met** (0 of 3; n = 5, 2, 0). **Decision STOP** (launcher exit 3).
* **Reconstruction accuracy (informative signal):** *given a mask*, extents measured on the predicted dense geometry (known-intrinsics arm, GeoCalib gravity as up) agree with GT-measured extents to a robust log-SD of 0.02–0.10 after the view's oracle scale; before scale alignment the raw error SD is 0.18–0.28 for chairs/tables — i.e. the geometry is fine, the *scale* is the unknown, which is exactly what a size prior would have to fix.
* **Common error shared by objects:** one-way ICC of the aligned error among objects of the same view 0.37 (24 views with ≥ 2 valid objects): objects in one view share a substantial error component, so naive independent-cue fusion would be over-confident (the fusion code has explicit common-error terms; not exercised on real data).
* **Truncation/occlusion/invalid reasons** (GT or prediction side, counts in `tier1_category_extents.csv`): touches image border, missing GT depth inside the mask, no GT floor for the up-vector, too few pixels — dominant for doors, persons, counters, cars.
* Detection thresholds were the wrapper defaults (box 0.35 / text 0.25), declared before the run; person/paper recall was not separately validated against a labelled set (**not measured**).

---

## G. Known-camera physical metric recovery — **not run (Tier-1 STOP)**
## H. Unknown-camera joint focal/scale recovery — **not run (Tier-1 STOP)**
## I. External versus dataset-fitted priors — **not run**; only the audit facts above exist

The prepared implementation (extent recovery, physical-prior lookup, joint (ℓ, δ) estimation with a GeoCalib focal cue, Student-t IRLS fusion with category caps and a common-error floor, refusal/fallback, per-family evaluation) is verified on synthetic/mock data (136 tests, including an end-to-end launcher test with network blocked and runtime proofs that deployment outputs do not change when GT, true K or evaluation pixels change). **It has not been exercised on real detections beyond the 134-view audit**, so nothing can be said about its real-data effect sizes. The dataset-fitted variants (P-phys+meas, P-emp) were deliberately not run: with 3 sourced categories the only way to get coverage would be dataset-fitted priors on chair/table/desk (n = 48/32 in Tier 1, robust log-SD 0.64/0.32, strong cross-family medians), which would not be *external physical* evidence and is exposed to exactly the dataset-offset problem of session 2.

---

## J. Paired-label supervision diagnostic (ARKitScenes FARO mesh vs Apple LiDAR) — limited, **derived**

The Apple LiDAR (`lowres_depth`) arrays used in the session-2 verification were read from the remote zip and **not retained locally** (confirmed: no local copy), and no additional data was acquired. What exists is the stored per-frame verification (`arkit_verification.json`: median FARO/LiDAR ratio, intercept, range slope over mutually valid high-confidence pixels). Using those statistics and *our* predictions for the 53 of 60 verified frames that are in the cohort, assuming a constant per-frame ratio (slope ≈ 0.026, i.e. negligible range dependence):

| quantity (53 frames, ensemble E0, U) | FARO labels | derived LiDAR labels |
|---|---|---|
| median log ratio FARO/LiDAR (label offset) | 0.0133 | – |
| mean oracle log-scale y\* | −0.023 | −0.038 (per-frame difference, median 0.0134) |
| raw AbsRel | 0.0951 | 0.1019 |
| AbsRel at the oracle scale | 0.0223 | 0.0280 |

The label-source offset in the optimal correction (≈ 0.013) is ≈ one tenth of the spread of per-family mean oracle scales (−0.033 ARKit … +0.094 RealSense; TUM fr3 +0.42), so **label modality is not the explanation of the dataset-dependent offset** on ARKit. Not measurable here: re-computed AbsRel on real LiDAR pixels, valid-pixel-support differences, depth-range dependence beyond the stored slope. This is a paired-label diagnostic on one sensor pair, not evidence that either sensor is universally more accurate. Table: `paired_label_arkit_derived.csv`.

---

## K. Per-family generalisation results and confidence intervals (leave-one-family-out; U; vs the untrained ensemble E0 unless stated)

Relative AbsRel change per family with scene-cluster bootstrap 95 % CI (adequate families only; others in `comparisons.csv`):

| Variant | ARKit (223 grp) | AV2 (66) | SUN KV1 (137) | SUN KV2 (94) | SUN RealSense (22) |
|---|---|---|---|---|---|
| E1 (own-set consensus) | +13.9 % | −0.5 % | −0.7 % | −8.3 % | −7.8 % |
| E2 (three-way consensus) | +13.1 % | +0.1 % | +0.2 % | −7.0 % | −4.3 % |
| E_biascorr (control, no calibrator) | +12.9 % | −0.4 % | +0.1 % | −11.1 % | −8.6 % |
| E0 + constant | +15.9 % | +1.7 % | −0.1 % | −8.7 % | −7.1 % |
| E_geocalib (GeoCalib focal only) | +162 % | +30 % | +47 % | +11 % | +15 % |
| E_known (oracle) | −16.1 % | −3.4 % | −9.5 % | −19.9 % | −25.1 % |

Worst-family regression of every camera-assisted candidate: ARKit +13 … +14 %. Leave-one-dataset-out: only the focal-level analysis was possible (section D); metric depth under dataset-held-out consensus would require another dense pass. Invalid/catastrophic predictions: **0 failed views, 0 invalid arms, 0 fallbacks, catastrophic-view rate (AbsRel > 1) 0 for all variants** on the sampled pixels. Per-view outputs: `pa_eval_ensemble/per_view.jsonl`, per-view per-arm scores `dense_<F>/eval_arms.jsonl`.

---

## L. Full-map comparisons (dev bucket, 910 views, ≤ 150,000 GT-valid pixels per view, model depth maps at half output resolution sampled bilinearly; `fullmap_dev_*.csv`)

Only 3 families are adequate on the dev bucket alone (ARKit 79 groups, KV1 31, KV2 26). Composite AbsRel (geometric mean over these 3, U, raw): ViT-L 0.0924, FoundationGeo 0.1121, **E0 0.0951**, E1 0.0973, E2 0.0978, E0 + const 0.0982, E2 + const 0.1020, oracle-intrinsics E 0.0764. Paired vs E0: E1 +2.2 % [+0.1, +4.7], E2 +2.8 % [+0.6, +5.4], E0 + const +3.2 % [+1.2, +5.5], oracle −19.6 % [−24.4, −15.0]. Per-family SqRel/RMSE/MAE/δ<1.25 and the invalid-pixel fraction (0 for every candidate) are in `fullmap_dev_per_family.csv` (e.g. ARKit δ₁: ViT-L 0.949, FoundationGeo 0.854, E0 0.941, E2 0.924; AV2 RMSE 7.7 / 6.7 / 6.6 / 6.6 m). No candidate survives the sampled-pixel evaluation, so full-map numbers were produced only for the reference candidates and the camera-assisted variants, as a check that the ordering (E0 at least as good as every camera-assisted variant) also holds on dense pixels. It is a development cohort (dev only), not a held-out test.

---

## M. Pilot-specific and original generalisation gate assessments

| Gate | Result |
|---|---|
| Session-2 gate G (criteria 1–7) | **FAIL** for every camera-assisted candidate (criteria 2 and 3 fail: ARKit regression > 5 %; aggregate far from −10 %); criterion 5 measured only for E-variants at dev (sampled + full-map: not preserved), 6 not applicable (deterministic), 7 (both foundations) not satisfied |
| HA1 independence | met (5/5 corr ≤ 0.5) |
| HA2 focal accuracy | **not met** (0/9, 0/9, 1/9 families) |
| HA3 metric payoff (agg ≤ −3 % with CI < 0, ≥ 60 % families improved, worst ≤ +3 %) | **not met** for every GeoCalib arm; the one arm with aggregate ≤ −3 % (ViT-L consensus, −6.3 %) fails the worst-family limit (+24 %) and is not better than its matched control (−0.3 %) |
| HA4 gravity | pooled **met** (89.9 %); ARKit/TUM fr1 below 85 % |
| HA5 crop stability | not measured |
| HB1–HB5 (size priors) | Tier-1 gate **not met** (availability 3.7 %); HB1 0/3 sourced categories pass; HB2 not reachable; HB3–HB5 not evaluated |
| HC1–HC3 (cached DP2) | HC1 fail (sd ratio 7.6), HC2 fail (1 adequate family with CI ≥ 0.15), HC3 numerically met on 2 adequate families — *diagnostic only, NON_DEPLOYABLE* |
| Pilot-specific gates | none constitutes a full generalisation pass |

---

## N. Recommended architecture / why none qualifies

Keep the **untrained ViT-L + FoundationGeo geometric-mean ensemble** (composite 0.0959, reproduced exactly) as the deployable interim system. Do **not** add GeoCalib to the metric-depth path (gain over a constant = 0, ARKit regression +13 %); use GeoCalib only as a gravity/up-vector provider where a floor-based fallback is also available, and not on handheld indoor sequences like ARKit without a plausibility check. Do not add size priors with the present 3-category table: coverage is 4 %. A constant focal-bias correction is the only "camera" component with a measurable benefit (ensemble −1.8 %, aggregate over adequate families) and it fails ARKit (+13 %); it does not pass gate G and its sign is family-dependent. The V6 head prior was not tested in combination (nothing physical survived to combine with).

---

## O. Resource accounting and remaining blockers

* **Downloads** (session allowance 2.2 GB incl. failures/retries; `download_accounting.csv`): GeoCalib weights 116,074,121 B; GeoCalib source files (pinned commit, individual files incl. licences) 4,250,078 B; kornia wheels 1,095,012 B; GroundingDINO-base 934,347,332 B; SAM 2.1-large 897,903,899 B; **failed**: 1 attempt (capped GeoCalib zip) 5,242,880 B wasted; **total 1,958,913,322 B** (89 % of the allowance; 241,086,678 B left). Shared ledger reconciled with 31 entries and a pre-merge copy: 15,322,956,008 → **17,281,869,330 B** (remaining 12,718,130,670 B), without double counting (tested).
* **Storage** (new, campaign-created): pilot runs 4.7 GB + scratch weights/source/wheels/`pylibs` 1.9 GB = 6.6 GB (target 25 GB, cap 30 GB). Retained deliberately: model weights (reproduction of this report), `runs/` (per-view outputs). Disposable if needed: `dense_*/dense/` deployment maps (≈ 2.5 GB, regenerable in 70 min).
* **Compute** (M5, MPS fp32, one heavy job at a time): GeoCalib 10.7 min; dense pass ViT-L 40.1 min (0.85 s/view incl. 14 arms: solver, GeoCalib, 4 consensus, known, known-K, 6 finite-difference), FoundationGeo 30.1 min, control passes 37.4 / 27.1 min, Tier-1 detection 10.7 min, CPU analyses seconds; tests 2.7 min.
* **Source identity**: every stage's `config.json` embeds the git commit (`13383d1`), tree digest of `depthModelMax/v5,v6` (working-tree bytes), the pilot code digest and thresholds SHA; `source_snapshot.tar.gz` per stage. The V6 source tree was clean (no modified or untracked V6 files); the pilots themselves live in the untracked `DepthModelMax_Research/` and are identified by digest only (not committed).
* **Incidents / errata (disclosed):** (1) the first Tier-0 test run executed with the real authorisation present: `test_cli_plans_do_not_load_models` and `test_execute_refused_without_authorisation` therefore ran one real `detect --smoke 1` (failed on missing weights, recorded as a bogus *complete* stage — see (2)) and one real GeoCalib smoke; harmless but recorded (`pb_detect_smoke1`); a hermetic fixture now hides the authorisation file from tests, and a second accidental drop of that fixture (an edit that truncated `conftest.py`) caused one more such run (`smoke_geocalib_20261217_173740`, A2 re-executed with the identical command) before being restored and pinned by a regression test; (2) *bug found and fixed*: a missing-weights error was logged as a per-view failure and the stage ended `complete` → `StageAbort`/`FailureBreaker`; (3) zero-detection views were logged as failures (reshape of an empty mask array) → fixed (explicit shape); (4) `digest_inputs` hashed an empty-string argument as the *current directory* (stage inputs spuriously "changed") → fixed, legacy stage states migrated once and recorded; (5) the GeoCalib source zip exceeded the 5 MB cap (above); (6) numpy 2.0.2/Accelerate emits spurious divide/overflow/invalid `matmul` warnings (verified equal to `einsum` on 276 extent calls); (7) pre-registered Tier-1 rule and the plausible-floor screen were written after the first GeoCalib results (disclosed in `SESSION3_PREREGISTRATION.md`).
* **Blockers for the physical-size route:** no verified sizes for further categories (owner approval + a documented source needed), no labelled person/paper recall set, Depth Pro 2 weights deleted, ScanNet++/Waymo/nuScenes access (owner).

---

## P. Exact recommended next experiments (all within the existing authorisation boundaries unless stated)

1. **Do not repeat** the session-2 calibration experiments or the GeoCalib focal arms. Close PA as *negative for metric depth*.
2. **Gravity-only follow-up (cheap, CPU/MPS, ≈ 20 min):** evaluate the A3-style ≥ 85 % rule *per family* with the existing `pa_gravity` outputs and decide whether an up-vector fallback (`floor_up_from_depth`) should replace GeoCalib on ARKit-like views; no new data.
3. **If the owner approves new sourced categories** (e.g. ISO/ANSI/BIFMA chair heights, ADA/IBC door and counter heights, vehicle width distributions with citations): extend `pb/size_table.json` with sourced centre *and* spread, freeze the vocabulary and audit rules, then re-run **only** `B3a`/`B4a` (≈ 11 min). Proceed to `B3`+`B5/B6` (≈ 4 h with SAM on CPU, or fix SAM-MPS parity) only if the Tier-1 rule is met. The prepared stages for K/U regimes and the three prior variants are ready.
4. **A cheaper availability probe before any detector:** use the dense predicted geometry itself (planes, floor, wall height, ceiling height) as a scale anchor candidate — physical priors that exist in every indoor view (ceiling/door-frame heights, floor-to-ceiling) rather than object categories. This needs a new, separately pre-registered cue and a sourced prior (building-code ceiling heights) — owner approval for the source.
5. **PC deployability test (needs authorisation):** re-run Depth Pro 2 at GT-independent dense pixels on the 581 dev views (weights ≈ 3 GB must be re-downloaded; ledger budget allows it) to test whether the SUN RGB-D gain (−5.4 % vs constant) survives with deployment-valid pixels; stop if the sd ratio stays > 2 (HC1).
6. **Data first (still the blocker named in session 2):** ≥ 5 further adequately sampled families (≥ 30 scene groups each, several cameras per scene) before any new learned method; new confirm buckets of ARKit/TUM remain untouched.
7. A GPU campaign remains **unjustified**.

---

## Files
`metric_evidence_review/pilots/` (code, runs, `SESSION3_PREREGISTRATION.md`, `PILOT_READINESS.md`), `report_tables/session3/*.csv|json`, `figures/session3/fig1_focal_rmse.png`, `fig2_arm_heatmap.png` (+ `_data.csv`), `fig3_tier1_categories.png`, shared ledger `download_ledger.json` (+ `download_ledger.pre_session3.json`).
