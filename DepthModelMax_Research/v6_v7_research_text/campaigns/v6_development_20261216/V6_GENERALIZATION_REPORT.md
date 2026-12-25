# DepthModelMax V6 — Session 2: Generalization Report

Campaign `v6_development_20261216`, session 2 (2026-12-17), Apple M5 / 32 GiB, CPU (heads) + MPS (foundation passes), FP32. Instructions: `SESSION2_RULES.md`; frozen protocol: `session2/PREREGISTRATION.md` (written before any new-domain evaluation); cost-benefit: `session2/manifests/DATA_COST_BENEFIT.md`. Code: `depthModelMax/v6/{robust,s2cohort}.py` (+ additive patches to `cache.py`, `pipeline.py`), commits `f34c994`, `13383d1` (37 tests pass); experiment scripts in `session2/src/`. Experiment ids `V6S2-xx` and `ITR-xx`; per-view predictions are in each `session2/experiments/*/per_view_predictions.npz`, per-family rows in `lofo_rows.csv`, all aggregate numbers are also appended to `results.csv` (395 rows).

**Protocol shorthand (stated next to every number):** *LOFO* = leave-one-physical-camera-family-out (train on the TRAIN-bucket views of all other families, evaluate on all train+dev views of the held-out family); *U* = unknown intrinsics, *K* = true intrinsics supplied; raw (no alignment); metric = view-level pixel AbsRel at the cached ≤2,048 sampled GT pixels unless "full-map" is stated; "aggregate" = geometric mean over adequately sampled families (≥ 20 independent scene groups) of AbsRel_model / AbsRel_foundation; CIs are scene-group cluster bootstraps. Only development data were used for ranking. **The new `confirm` partition and the locked `final` partition were never evaluated** (no candidate passed the development gate, so there was nothing to confirm).

---

## A. Executive summary

1. **The V6 scale head does not generalise to unseen camera families on the current data, with any recipe tested.** LOFO aggregate change vs the foundation (U, 3 seeds): ERM head (session-1 recipe) **+11.2 %** (ViT-B), **+17.2 %** (ViT-L), **+19.1 %** (FoundationGeo); the best deployable variant (nested leave-one-training-unit-out amplitude shrinkage, ITR-09) **−4.2 % / +1.0 % / +4.9 %**, which is no better than the training constant (−3.8 / −5.3 / +5.7 %). The pre-registered gate (≥ 10 % aggregate improvement, …) **FAILS for every candidate and every foundation** (§N).
2. **Zero-shot transfer of the unchanged session-1 checkpoints (V6S2-03, before any training on the new data):** on ARKitScenes (669 views, 223 scene groups — the only large new family) the head made unknown-camera AbsRel **+55 % / +64 % / +41 %** worse (ViT-B / ViT-L / FoundationGeo), and +37 / +55 / +51 % with true intrinsics, while the foundations themselves are already almost calibrated there (mean oracle log-scale +0.006…+0.008; AbsRel 0.107 / 0.073 / 0.131). The head adds a ≈ +0.10…+0.15 log correction learned on AV2/SUN. Head–oracle correlation on the new views: 0.22 / 0.06 / −0.19; sign agreement 0.65 / 0.63 / 0.42; fraction of images improved 0.46 / 0.42 / 0.33 (§D).
3. **Why it fails.** (i) The foundations' log-scale error has a *dataset/camera-unit-dependent mean* (oracle log-scale ≈ +0.006 ARKit, ≈ +0.004…+0.036 AV2, +0.05…+0.12 SUN sensors, +0.45 TUM fr3) that is *decodable from image features* (dataset identity from pooled features: balanced accuracy 0.98; from geometry statistics alone 0.59 — chance 0.25), so an in-distribution head can absorb it as a lookup. (ii) In-distribution gains are mostly that offset: a head using **only 4 camera numbers** gets −15.4 % in-distribution (all-feature head −19.4 %) but +1.3 % LOFO. (iii) The remaining image-level signal does not transfer to ARKit: held-out head–oracle slope on ARKit is +0.26 (U) and **negative (−0.15…−0.32) with true intrinsics**; even an *oracle* intercept leaves ARKit at +6 … +22 % (ITR-01, §E). (iv) Linear probes of y* have leave-family-out R² of −2.2 … −5.6 for feature sets containing pooled tokens and as low as −255 / −4,931 for geometry statistics alone (random-group CV: ≤ 0.26).
4. **Nothing proposed so far fixes it.** Domain-robust objectives R1–R5 (scene/dataset/family balancing, group-DRO, normalised DRO, episodic) are all worse than or equal to ERM (aggregate +10.1 … +19.0 %, §G). Offset-absorbing heads (ITR-02), identifier-channel removal / physical normalisation (ITR-03), focal consensus (ITR-05), paired crop consistency (ITR-04b) were each tested and each fails its pre-registered criterion (§E–§L). Nested amplitude calibration (ITR-09) is the only intervention that removes the large regressions (ARKit +77 % → +25 %), and it reduces the head to roughly a constant.
5. **The most robust measured system is not a trained head: the untrained geometric-mean ensemble of ViT-L + FoundationGeo** has the best LOFO composite AbsRel over the 5 adequately sampled families (0.0959 vs ViT-L 0.1009, FoundationGeo 0.1088; all V6-corrected variants 0.116–0.130, §K). On full maps (108 dev views, matched protocol) the V6-corrected ensemble has the best geometric-mean AbsRel across the 9 families (0.100 vs 0.129 ViT-L raw), but that comparison is dominated by families whose domains the session-1 heads were trained on, plus TUM (§L); it is not an unseen-domain result.
6. **A large final GPU campaign is NOT justified on current evidence** (§O). Diversity expanded only to 9 families / 4 datasets (target was ≥ 10 new families); only 4 families are adequately sampled besides AV2. Scaling curves show in-distribution gain growing with images and scenes but no demonstrated cross-domain gain from more data of the same kind.
7. **Report corrections (§B):** the session-1 "seedmean" = ensemble of three seeds' log-scale corrections; metric-averaged seeds give smaller gains (ViT-B U −22.8 vs reported −23.9 %). Fit/validation subset = 1,129/216 views (text said 1,174). Features are GT-free (bit-identical under GT/K perturbation); wrapper parity 2e-8.

---

## B. Previous-report reconciliation and leakage audit (V6S2-01)

Files: `session2/experiments/V6S2-01_audit/{audit_seed_and_buckets.json, gt_independence_and_parity_A.vitb.json}`. Historical results were not altered.

**B1. "seedmean" (dev, 581 views, per-seed vs aggregates; relative change of the 5-domain composite vs the foundation):**

| run | per-seed | mean of per-seed metrics | image-level metric average | **reported seedmean = mean of log-scale corrections** | arithmetic-mean scale |
|---|---|---|---|---|---|
| ViT-B U (V604noaug) | −22.0 / −23.3 / −23.2 | −22.8 | −22.8 | **−23.9** | −23.9 |
| ViT-L U | −19.0 / −18.1 / −18.8 | −18.6 | −18.6 | **−19.5** | −19.5 |
| FoundationGeo U | −8.8 / −11.7 / −9.8 | −10.1 | −10.1 | **−11.1** | −11.1 |
| ViT-B K | −10.3 / −13.7 / −12.6 | −12.2 | −12.2 | −13.3 | −13.2 |
| ViT-L K | −12.6 / −13.4 / −12.2 | −12.7 | −12.7 | −13.5 | −13.5 |
| FoundationGeo K | −5.4 / −10.1 / −1.0 | −5.5 | −5.4 | −7.3 | −7.2 |

So the labelled "3-seed mean" was a **prediction ensemble** (average of the seeds' log-scale corrections, equivalently a geometric-mean depth ensemble), not an average of metrics. Both are valid; the ensemble is 0.9–1.8 pp better, and the deployable wrapper (also a mean of head outputs) corresponds to the ensemble. The headline ViT-B result comes from `V604noaug` (originals only); `V604_scale_A.vitb_*` (4,035 views incl. crops, ensemble −16.1 %) is the superseded crop-augmented run.

**B2. Sizes (all U/K runs with aug=0):** train-bucket originals with finite oracle = 1,345 (244 scene groups); early-stopping validation = 216 views (36 groups, 15 % of groups, seed-0 draw); **fitting = 1,129**; dev scored = 581. The session-1 text "1,174 train views" is not matched by any recomputed count and is corrected here. The crop-augmented ViT-B run used 4,035 / 648 / 3,387.

**B3. Ground-truth dependence of inputs.** Static reading plus a dynamic test (5 dev views, ViT-B, MPS): the same RGB passed through `cache.extract` with (i) true depth, (ii) 0.5× depth with 50 % of GT pixels removed, (iii) K scaled by 1.37 gives **bit-identical** (max abs difference 0.0) values for every model input (solver focal/shift, metric scale, valid fraction, log-depth quantiles/mean/std, mask mean, non-positive-z fraction, pooled tokens) and identical unknown-camera log-depth at the sampled pixels. The validity/mask statistics are those of the *predicted* mask (`raw['mask']`), never the GT mask. GT enters only the oracle targets, the pixel loss, evaluation and the choice of which 2,048 pixels are sampled. In the K regime `log f` is the *supplied* intrinsics (legitimate only in known-camera mode). The deployed head needs no dataset id, scene label or GT K in the unknown-camera path.

**B4. Split leakage.** MLP inputs are standardised with fitting-view statistics only; ridge standardiser uses the training bucket only; clip bounds use training percentiles only; early-stopping groups come from the training bucket. No leakage found. **Selection exposure (disclosed):** the session-1 recipe (originals-only, MLP over ridge) was chosen on the same dev partition that scored it.

**B5. Wrapper parity.** Retained-checkpoint prediction from cached features vs the image-level `V6Estimator` on 5 dev views: max |Δ log-scale| = 2.1e-8 (ViT-B). Session-1 recorded ≤ 2e-8 (ViT-B/L), 1.5e-4 (FoundationGeo).

---

## C. New dataset, camera and scene diversity

Acquisition (all counted in `download_ledger.json`; cumulative 15,322,956,008 B, 14.68 GB remaining; session-2 downloads 9,052,162,146 B):

| source | what | licence | bytes | outcome |
|---|---|---|---|---|
| ARKitScenes (Apple CDN) | 783 views / 261 venues (`visit_id`), 1920×1440 wide RGB + **FARO-mesh depth**, per-frame intrinsics from raw `wide_intrinsics.zip`; frames rotated upright from `sky_direction` | Apple ARKitScenes licence (non-commercial research) | 2.76 GB (incl. 60 + 18 MB verification) | acquired; train 432 / dev 237 / confirm 114 (confirm **not cached**) |
| TUM RGB-D (streamed tgz) | 221 pairs from 10 sequences (fr1: desk2, 360, room, xyz; fr2: pioneer_360, desk; fr3: cabinet, large_cabinet, structure_texture_far, nostructure_texture_far); fr1/fr2 undistorted with published colour distortion | CC BY 4.0 | 6.29 GB | acquired; train 129 / dev 92; **all TUM families are underpowered (1–4 scene groups)** |
| SUN RGB-D extension | not acquired — the whole dataset contains only ~28 RealSense and 6 Xtion proxy groups, so more images cannot fix power | — | 0 | dropped |
| DIML/CVL | outdoor zip URLs return HTTP 404; indoor/raw behind Google/Naver Drive pages | — | 0 | **blocked** |
| ScanNet++, Waymo, nuScenes, Matterport3D, ScanNet, S3DIS | require authorised access / registration. Third-party Hugging Face mirrors exist but redistribute restricted data; not used | — | 0 | **owner action** (request access) |
| Boreas, DurLAR_S, A2D2 | accessible but deferred: Boreas licence unverified + asynchronous lidar/camera needing pose registration + single repeated route; DurLAR_S 4 drives of one route; A2D2 6 identical cameras count once, 4.6 GB un-indexed tar | — | 0 | **not done** |

**Decoding verification (V6S2-02):** ARKitScenes — FARO-mesh depth vs the independent Apple LiDAR depth of the same frames (60 frames, 18 MB): median ratio 1.016 (p10–p90 1.010–1.024), median |log ratio| 0.017, slope of log-ratio vs the range factor r = sqrt(1+x²+y²) 0.026 (p10–p90 −0.03…0.065) → **planar z, metres**, no radial pattern (a Euclidean-range GT would give slope ≈ 1). Registration shift search was uninformative (flat-wall scenes; mode at the search boundary) — registration is verified visually (3 rotated samples) only. TUM — 16-bit PNG ÷ 5000 (documented), pre-registered to colour by OpenNI; undistortion checked visually on 3 sequences; timestamp association |Δt| < 12 ms (not verified against motion). **Caveat:** TUM fr3 scenes (poster-covered planes, a cabinet on a floor) are scale-ambiguous — the foundations underestimate depth there by ≈ 40–50 % (oracle log-scale 0.45–0.49) with a *labelled-correct* GT; they are a hard OOD scene type, not evidence of a TUM labelling error.

**Diversity actually achieved** (`session2/tables/family_counts.json`; "adequate" = ≥ 20 scene groups in train+dev):

| family | datasets | views train/dev/confirm | groups train/dev/confirm | HFOV° | median scene depth m | adequate? |
|---|---|---|---|---|---|---|
| av2_ring (8 camera slots = ONE family) | AV2 | 891/384/189 | 50/16/8 | 47–63 | 20.7 | yes (66) |
| sun_kv1 (Kinect v1) | SUN | 106/31/13 | 106/31/13 | 57 | 1.5 | yes (137) |
| sun_kv2 (Kinect v2) | SUN | 181/97/54 | 68/26/15 | 69 | 2.0 | yes (94) |
| sun_realsense | SUN | 131/33/58 | 17/5/6 | 52 | 1.8 | yes (22) |
| sun_xtion | SUN | 36/36/0 | 3/3/0 | 55 | 2.0 | **unresolved** |
| arkit_ipad (**new**) | ARKitScenes | 432/237/114 | 144/79/38 | 47–63 | 1.3 | yes (223) |
| tum_fr1, tum_fr2 (Kinect v1 units), tum_fr3 (Xtion) (**new units**) | TUM | 38/46, 30/21, 61/25 | 2/2, 1/1, 3/1 | 62–63 | 1.1–2.2 | **unresolved** (4, 2, 4) |

Honest shortfall: **1 new adequately sampled family (iPad LiDAR) and 3 underpowered units**, against a target of ≥ 10 new families with ≥ 30 scene groups each. 4 datasets in total (2 new). The de-confounded designs requested (several cameras on the same scenes) are **not available** in this cohort: the only within-environment multi-camera contrast is the AV2 ring slots (one family); Kinect-v1 (SUN kv1, TUM fr1/fr2) vs Xtion (SUN, TUM fr3) provides "same sensor model, different environment" with 1–4 groups per unit.

---

## D. Zero-shot transfer of the unchanged session-1 checkpoints (V6S2-03)

Evaluated on ARKitScenes + TUM, train+dev buckets (890 views), **no image of these domains used in any fit**; AbsRel at sampled pixels; relative change vs the foundation; CIs: group-cluster bootstrap. Files `session2/experiments/V6S2-03_zeroshot_arkitscenes+tum/{summary.json,per_view.csv}`.

| foundation | regime | family | groups | base AbsRel | V6 head Δ | session-1 constant Δ | ViT-L+FG untrained ens. Δ |
|---|---|---|---|---|---|---|---|
| ViT-B | U | **arkit_ipad** | 223 | 0.107 | **+55.2 %** | +5.5 % | — |
| ViT-L | U | **arkit_ipad** | 223 | 0.073 | **+63.6 %** | +17.0 % | +19.6 % |
| FoundationGeo | U | **arkit_ipad** | 223 | 0.131 | **+41.3 %** | −4.1 % | — |
| ViT-B / ViT-L / FG | U | tum_fr1 (4 groups) | 4 | 0.154 / 0.168 / 0.118 | −24.9 / −29.9 / −25.7 % | −11.8 / −20.1 / +5.5 % | −15.4 % (L+FG) |
| ViT-B / ViT-L / FG | U | tum_fr2 (2 groups) | 2 | 0.218 / 0.238 / 0.149 | −8.6 / −21.6 / −6.5 % | −3.8 / −5.4 / +4.1 % | −26.1 % |
| ViT-B / ViT-L / FG | U | tum_fr3 (4 groups) | 4 | 0.365 / 0.332 / 0.288 | −24.9 / −6.9 / −9.0 % | −6.6 / −6.7 / +2.2 % | −5.8 % |
| ViT-B / ViT-L / FG | K | arkit_ipad | 223 | 0.090 / 0.059 / 0.102 | +37.2 / +54.8 / +50.5 % | +0.3 / +2.1 / −0.7 % | +22.6 % (L+FG) |

TUM improvements are favourable but rest on 1–4 scene groups per unit (**unresolved**, not evidence of transfer). Diagnostics over all 890 new views (U; ViT-B / ViT-L / FG): corr(ŷ, y*) 0.22 / 0.06 / −0.19; sign agreement 0.65 / 0.63 / 0.42; fraction of images improved 0.46 / 0.42 / 0.33; mean y* 0.066 / 0.068 / −0.001 vs mean ŷ 0.117 / 0.095 / 0.060 (residual bias −0.051 / −0.027 / −0.061); worst images and per-feature correlations with the residual are in `summary.json`. Known and unknown camera are reported separately in `summary.json` (K: corr −0.03 / −0.29 / −0.14). **This is transfer of the existing system, not performance after adding these domains to training.**

---

## E. Root-cause analysis of the transfer failure

### E1. Identity decodability and offsets (V6S2-04, ViT-B U; 2,816 views; group-held-out 5-fold ridge classifier; diagnostic only)

| representation | family balanced acc. (chance 0.11) | dataset balanced acc. (chance 0.25) | y* linear probe R²: random-group CV / leave-family-out |
|---|---|---|---|
| A geometry statistics (16) | 0.33 | 0.59 | 0.21 / **−255** |
| B pooled tokens | 0.79 | 0.98 | 0.26 / −2.97 |
| C geometry + pooled | 0.79 | 0.98 | 0.26 / −2.98 |
| D camera numbers only (log f, Δlog f, aspect, known) | 0.14 | 0.37 | 0.12 / −0.08 |
| E geometry+pooled minus focal channels | 0.79 | 0.98 | 0.26 / −2.97 |
| F geometry normalised by log f (+pooled) | 0.79 | 0.98 | 0.26 / −2.56 |

ViT-L and FoundationGeo give the same picture (family 0.86 / 0.89; dataset 0.99; LOFO R² −2.2 … −5.6, A −4,931 / −2.2). *Recognising the dataset does not by itself prove the head uses it as a shortcut*, but the in-distribution/LOFO contrast below is consistent with it. Per-family oracle log-scale (ViT-B U): arkit +0.006, av2 +0.004, kv1 +0.049, kv2 +0.099, realsense +0.122, xtion +0.052, tum_fr1 +0.130, tum_fr2 +0.045, tum_fr3 +0.487; within-family sd 0.085–0.30. Within-family correlations of single features with y* are weak (|r| ≤ 0.5; log f −0.49, shift −0.46).

### E2. Held-out error decomposition (ITR-01; `session2/experiments/ITR-01_decomposition/`)
Per held-out unit, r = ŷ − y*; excess MSE = MSE(head) − MSE(identity) split into intercept and image-level parts; ORACLE diagnostics (never deployable) in AbsRel. 24 of 30 adequately sampled (foundation × regime × family) units regress vs the foundation. Offset share of the excess ≥ 0.5 in 79 % and within-unit correlation ρ > 0 in 79 %; **both together in 58 % of regressing units — below the pre-registered 60 % threshold, so H1 is not supported as stated.** The failures separate cleanly:

| ARKitScenes (adequate) | ERM head vs foundation | train constant | **ORACLE intercept removed** | ORACLE intercept+slope | within-unit ρ | slope of y* on ŷ |
|---|---|---|---|---|---|---|
| ViT-B U | +76.6 % | +7.0 % | +11.6 % | −1.6 % | 0.17 | 0.26 |
| ViT-L U | +90.4 % | +20.6 % | +11.1 % | −0.4 % | 0.14 | 0.25 |
| FoundationGeo U | +74.3 % | −2.1 % | +6.3 % | −19.1 % | −0.11 | −0.16 |
| ViT-B K | +49.6 % | 0 % | +18.4 % | +0.3 % | **−0.09** | **−0.27** |
| ViT-L K | +62.1 % | +4.0 % | +21.6 % | −0.4 % | **−0.15** | **−0.32** |
| FoundationGeo K | +57.4 % | +0.9 % | +16.9 % | −2.2 % | **−0.07** | **−0.15** |

On ARKit, ≈ 60–90 % of the excess squared error is the intercept (head mean +0.10…+0.15 vs y* ≈ 0), **but removing it with an oracle does not rescue the unit** (still worse than the foundation) — the image-level relationship itself is absent or reversed there (negative slope for all three foundations with true K; the review's "all held-out correlations positive" does not hold for ARKit K). For SUN kv2 / realsense the intercept is the problem and the signal transfers (ρ 0.26–0.52). Aggregated over adequate families (geo-mean): ERM head +11.4 % / +17.5 % / +19.3 % (U), ORACLE intercept-removed −13.5 / −10.7 / −4.7 %, ORACLE intercept+slope −16.9 / −14.4 / −12.7 % (U; ViT-B / ViT-L / FG) — an upper bound, not an achievable result. Under K the oracle intercept+slope bound is only −3…−5 %.

### E3. Kinect v2 (the session-1 headline regression)
Not reproduced in this configuration. Held-out `sun_kv2` ERM change (ViT-B / ViT-L / FG): U −9.8 / −3.8 / −2.3 %; K +17.1 / +8.6 / +3.2 % (session 1: +35.4 % U, +20.8 % K for ViT-L, with a different training set). Depth-binned prediction/GT ratios on kv2 are flat across bins (0.90 in every range 0–12 m for ViT-B: a multiplicative offset, not depth-range dependent); kv2 has the widest HFOV (69°). Removing identifier channels (ITR-03) did not help kv2 (§F). Label-quality / sparse-mask causes are not separable with the data in hand (kv2 GT valid fraction 0.76).

### E4. GT-support bias of the oracle target (ITR-07; `ITR-07_08/`)
Dense families re-weighted to an AV2-like (lidar) pixel support: mean Δy* ≤ 0.003 in magnitude for every dense family except tum_fr2 (0.012–0.017, 2 groups), sd 0.006–0.03; AV2 on a dense-uniform support: mean Δ −0.004…+0.004 (sd 0.07–0.13: histogram-weighting noise); AV2 with a 10 m depth cap: mean Δ −0.017 (U) / −0.045 (K) for ViT-B/ViT-L. **H7 (|mean Δ| ≥ 0.02 from sparse vs dense support) is rejected for the dense→lidar direction** (≤ 15 % of the head's mean |correction|); there is a small depth-range effect for AV2 under K. It does not explain the transfer failure.

### E5. Xtion focal metadata (ITR-08)
Solver focal error δ_f = log f_u − log f_true: SUN Xtion (K = 570.3 px) −0.141 / −0.104 / −0.058 (ViT-B / ViT-L / FG); TUM fr3 (Xtion, published RGB K = 535.4) −0.146 / −0.091 / −0.030. If SUN's focal overstated the RGB focal by 6.5 %, SUN would be ≈ −0.063 *more* negative than TUM; the difference is +0.005 / −0.013 / −0.028. **H8 is not supported by this check, and not rejected** (6 and 4 scene groups; different scenes; SUN's "align" Xtion data may be warped into the IR frame whose focal is 570). I did not alter any SUN intrinsics; the registration convention remains unverified.

---

## F. Feature ablations (V6S2-04abl, ITR-03). ViT-B U, MLP head (same capacity except where input blocks are removed), 3 seeds, spec letters as in the task

LOFO aggregate (adequate families: arkit, av2, kv1, kv2, realsense; train constant: −3.8 %):

| spec | LOFO agg. | frac. families improved | worst family | in-distribution dev agg. (3 adequate families; const −4.6 %) |
|---|---|---|---|---|
| A geometry only | +55.2 ± 3.4 % | 0.20 | +405 % (ARKit) | −13.9 % |
| B pooled only | +12.2 ± 4.7 | 0.20 | +79 % (ARKit) | −18.7 % |
| C geometry + pooled (session-1) | +11.2 ± 4.3 | 0.47 | +77 % (ARKit) | −19.4 % |
| D camera numbers only | **+1.3 ± 0.7** | 0.40 | +30 % (realsense) | **−15.4 %** |
| E no explicit focal | +12.7 ± 8.4 | 0.27 | +78 % | −18.3 % |
| F focal-normalised geometry | +11.3 ± 3.4 | 0.47 | +89 % | −18.2 % |
| G1 L2-normalised pooled | +9.7 ± 5.2 | 0.40 | +67 % | −17.9 % |
| G2 robust (median/IQR, clip ±5) | +6.8 ± 1.2 | 0.40 | +75 % | −17.8 % |

Reading: (a) camera numbers alone reproduce 80 % of the in-distribution gain (−15.4 vs −19.4 %), i.e. the gain is largely recognising the camera/domain; (b) geometry statistics alone extrapolate catastrophically (+405 % on ARKit; y clip bounds limit the damage); (c) no representation transfers; the least harmful (D) does so by being nearly uninformative (≈ 0 change).

**ITR-03 (camera-as-identifier; V1 = remove {log f, Δlog f, known, log aspect}; V2 = V1 + centred depth statistics + one focal-normalised channel q50 − log f).** Pre-registered H3 required Kinect v2 held-out regression to shrink ≥ 10 pp for ViT-L and FG. Held-out `sun_kv2` (ERM spec C → V1 / V2): ViT-L U −3.8 → +23.6 / +20.3 %; K +8.6 → +11.4 / +7.4 %; FG U −2.3 → −6.8 / −6.2 %; K +3.2 → +2.8 / +15.8 %. Aggregate LOFO (U): ViT-B +14.9 / +10.8, ViT-L +23.0 / +18.9, FG +25.2 / +20.1 % vs spec C +11.2 / +17.2 / +19.1 %. **H3 rejected; the camera-as-identifier explanation is not supported.** (V3, recomposition at a fused focal, was run as ITR-05.)

---

## G. Domain-robust training (V6S2-05; ViT-B U, spec C, 3 seeds, ≈ 235 k parameters)

| strategy | LOFO agg. | frac. improved | worst family |
|---|---|---|---|
| R0 ERM | +11.2 ± 4.3 % | 0.47 | +77 % ARKit |
| R1 scene-balanced | +12.2 ± 2.5 | 0.33 | +79 |
| R2 dataset-balanced | +13.7 ± 3.6 | 0.40 | +108 |
| R3 family-balanced | +16.9 ± 5.5 | 0.33 | +112 |
| R4 group-DRO (mean + max, λ=1, family groups) | +14.0 ± 2.9 | 0.33 | +104 |
| R4n DRO normalised by train-only foundation error | +10.1 ± 1.4 | 0.40 | +83 |
| R5 episodic (MLDG-style, one internal family held out per step) | +19.0 ± 1.8 | 0.40 | +112 |
| train constant | −3.8 | — | — |

**No robust objective beats ERM or the constant** (differences between R0, R1, R4n are within seed spread). R5 was worst. In-distribution costs for R1–R5 were not completed (that run was stopped to prioritise the ITR experiments); LODO (dataset-held-out) was run for ERM, offset-absorbing and nested-amplitude heads only (§J). Transfer of the best recipe to ViT-L / FG: none qualified.

**ITR-09 — nested held-out-training-unit amplitude (α) and intercept (c) calibration** (grid α ∈ [0,1.5], c ∈ [−0.1,0.1], chosen from LOUO predictions of the *training* families only; the outer family is never used):

| foundation (U) | ERM LOFO agg. | α only | α + c | train constant | typical α (folds) |
|---|---|---|---|---|---|
| ViT-B | +11.2 ± 4.3 % | **−4.2 ± 0.2 %** | −2.5 ± 0.2 % | −3.8 % | 0.37–0.68 |
| ViT-L | +17.2 ± 4.4 | +1.0 ± 0.9 | −2.1 ± 0.2 | −5.3 | 0.20–0.60 |
| FoundationGeo | +19.1 ± 2.5 | +4.9 ± 0.3 | +5.1 ± 1.0 | +5.7 | 0.13–0.48 |

Worst family drops from +77 / +90 / +74 % (ARKit) to +25 / +18 / +30 %. Shrinkage removes the large regressions, but the calibrated head is **statistically indistinguishable from the constant** (paired vs-constant aggregate, ViT-B −0.1…−0.5 % with CIs spanning 0; ViT-L +5…+7 %, i.e. worse than the constant, CI excludes 0; FG −0.3…−1.0 %, CI spans 0). The intercept term c adds nothing consistently.

**ITR-02 — training-only nuisance offsets** (identifiable: Σ n_k b_k = 0 weighted-zero-mean offsets + L2 on b; deployment head = h(x) alone; offsets per dataset D / family F / camera id C; ViT-B/L/FG U, 3 seeds): LOFO agg. ViT-B ERM +11.2 → offD +6.5, offF +7.0, offC +11.5; ViT-L +17.2 → +15.6 / +13.6 / +22.2; FG +19.1 → +18.2 / +15.8 / +17.9 %. Pre-registered pass needed ≥ 5 pp better than ERM with CI excluding 0, ≥ 60 % units better, and aggregate ≤ 0: **fails** (aggregate stays positive; best gains 3.5–5 pp for offF/offD, ≤ 60 % units). Adding the nested calibration (ViT-B, offF): −4.6 % (α), −3.9 % (α+c) — identical to ITR-09 without offsets (−4.2 %), so absorbing nuisance offsets gives nothing beyond amplitude calibration. Selection of the deployment intercept/amplitude used only nested training units (no outer-unit data).

---

## H. Controlled diversity and sample-count scaling (V6S2-06; ViT-B U, ERM spec C, 3 draws × 2 seeds; `session2/experiments/V6S2-06_scaling/scaling_A.vitb.csv`)

Cohorts are drawn from the train-bucket pool. "In" = dev-bucket views of families present in the cohort; "unseen" = all views of absent families (≥ 20 views). Rel. change vs the foundation; unseen is undefined (NaN) when the cohort already contains nearly all families.

| axis (N=180 images unless stated) | level | mean scenes | mean families | datasets | in-domain Δ | unseen-family Δ |
|---|---|---|---|---|---|---|
| scenes | 10 / 30 / 90 / 180 | 10 / 30 / 90 / 180 | 4–8.7 | 3–4 | −3.9 / −9.3 / −13.9 / −13.8 % | +8.3 / −13.7 / −13.0 / −12.5 % |
| families | 1 / 2 / 4 / 7 | 84 / 72 / 101 / 120 | 1 / 2 / 4 / 7 | 1–3.7 | −22.1 / −23.5 / −15.1 / −10.5 % | −0.8 / +3.0 / +5.1 / −2.2 % |
| datasets | 1 / 2 / 3 / 4 | 73–117 | 1 / 5.7 / 8 / 9 | 1–4 | −7.4 / −17.9 / −19.2 / −12.5 % | +2.2 / +27.4 / +16.0 / n.a. |
| images (full diversity) | 45 / 90 / 180 / 360 / 720 / 1,906 | 42 / 72 / 117 / 184 / 263 / 394 | 8–9 | 4 | −7.0 / −9.0 / −11.3 / −10.1 / −15.5 / −19.6 % | −11.7 / n.a. / −30.8 / n.a. … |

Caveats: unseen cells exist only for cohorts that leave out families and usually concern the small TUM/Xtion families (single digits of groups), whose "unseen" gains are among the least reliable numbers in the report; they should not be read as transfer. What is solid: **in-distribution gain increases with images (−7 → −20 %) and with independent scenes (−4 → −14 %)** and *falls* when the same image count is spread across more families (−22 % with 1 family vs −10.5 % with 7) — the head fits whatever it is shown; there is **no monotone gain on unseen families** from more families/datasets in this experiment (+3 … +27 % for 2–3 datasets). Fraction of oracle headroom recovered in-domain: 0.10–0.38. No extrapolation to universal generalisation is made.

---

## I. Leave-one-physical-camera-family-out (LOFO)

Full per-family tables with CIs and per-view predictions: ERM head `session2/experiments/V6S2-07base_family_*`, calibrated heads `V6S2-ITR09_family_*` (`lofo_rows.csv`, `per_view_predictions.npz`, gate JSONs `gate_amp.json`, `gate_erm.json`); K-regime rows in the `V6S2-07base_*_K` directories; figure `session2/figures/fig_lofo_per_family.png` (+ `.csv`). Unresolved families (< 20 scene groups) are shown but excluded from every aggregate.

**ViT-B, unknown camera** (change vs foundation, mean of 3 seeds):

| family | groups | ERM head | nested-α | nested-α+c | train constant |
|---|---|---|---|---|---|
| arkit_ipad | 223 | +76.6 % | +25.4 % | +29.7 % | +7.0 % |
| av2_ring | 66 | +1.6 % | -3.7 % | +2.8 % | +1.8 % |
| sun_kv1 | 137 | +6.4 % | -4.9 % | -0.5 % | -2.0 % |
| sun_kv2 | 94 | -9.8 % | -28.2 % | -27.3 % | -14.5 % |
| sun_realsense | 22 | -0.7 % | -1.6 % | -8.7 % | -9.9 % |
| sun_xtion (unresolved) | 6 | -7.0 % | -15.0 % | -6.6 % | -5.4 % |
| tum_fr1 (unresolved) | 4 | -27.5 % | -23.0 % | -20.1 % | -10.5 % |
| tum_fr2 (unresolved) | 2 | -5.3 % | -5.6 % | -6.3 % | -3.4 % |
| tum_fr3 (unresolved) | 4 | -20.0 % | -11.3 % | -12.0 % | -5.8 % |

**ViT-L, unknown camera** (change vs foundation, mean of 3 seeds):

| family | groups | ERM head | nested-α | nested-α+c | train constant |
|---|---|---|---|---|---|
| arkit_ipad | 223 | +90.4 % | +17.5 % | +25.0 % | +20.6 % |
| av2_ring | 66 | -6.9 % | -3.9 % | -5.9 % | -5.4 % |
| sun_kv1 | 137 | +15.3 % | +1.8 % | +1.4 % | -0.4 % |
| sun_kv2 | 94 | -3.8 % | -14.3 % | -19.6 % | -19.6 % |
| sun_realsense | 22 | +14.1 % | +6.9 % | -6.4 % | -16.5 % |
| sun_xtion (unresolved) | 6 | +4.9 % | -3.7 % | +13.3 % | +3.7 % |
| tum_fr1 (unresolved) | 4 | -39.1 % | -13.7 % | -17.2 % | -16.4 % |
| tum_fr2 (unresolved) | 2 | -20.9 % | -6.8 % | -4.5 % | -4.5 % |
| tum_fr3 (unresolved) | 4 | -8.3 % | -6.1 % | -6.7 % | -5.5 % |

**FoundationGeo, unknown camera** (change vs foundation, mean of 3 seeds):

| family | groups | ERM head | nested-α | nested-α+c | train constant |
|---|---|---|---|---|---|
| arkit_ipad | 223 | +74.3 % | +29.8 % | +30.0 % | -2.1 % |
| av2_ring | 66 | +11.0 % | +2.1 % | +9.5 % | +0.0 % |
| sun_kv1 | 137 | +22.6 % | +0.5 % | +2.1 % | +1.1 % |
| sun_kv2 | 94 | -2.3 % | -5.1 % | -8.1 % | +19.2 % |
| sun_realsense | 22 | +4.2 % | +0.8 % | -3.9 % | +11.6 % |
| sun_xtion (unresolved) | 6 | +8.4 % | -2.5 % | +15.9 % | -1.8 % |
| tum_fr1 (unresolved) | 4 | -26.4 % | -12.2 % | -12.4 % | +11.2 % |
| tum_fr2 (unresolved) | 2 | -19.8 % | -10.3 % | -10.0 % | +8.2 % |
| tum_fr3 (unresolved) | 4 | -8.5 % | -4.0 % | -5.0 % | +4.4 % |

## J. Leave-one-dataset-out (LODO; ViT-B U; rows = families inside the held-out dataset)
ERM +18.3 % (frac. improved 0.33, worst +77 %); offD +16.5 % (0.13); nested α **+0.4 %** (0.60, worst +31 %), α+c +0.3 %; train constant −2.2 %. ViT-L / FoundationGeo LODO not run (time).

---

## K. Complementary foundations (V6S2-08; U; 3 seeds; identical views)

Geometric-mean AbsRel over adequate families (lower is better):

| variant | LOFO (arkit, av2, kv1, kv2, realsense) | in-distribution dev (arkit, kv1, kv2) |
|---|---|---|
| **ensemble raw (untrained geometric mean)** | **0.0959** | 0.0954 |
| ensemble raw + 0.25 × V6 correction | 0.0978 | 0.0874 |
| ViT-L raw | 0.1009 | 0.0926 |
| ensemble raw + 0.5 × V6 | 0.1024 | 0.0819 |
| FoundationGeo raw | 0.1088 | 0.1124 |
| ensemble raw + 0.75 × V6 | 0.1099 | 0.0794 |
| ensemble of corrected members | 0.1158 | 0.0822 |
| ViT-L + V6 | 0.1185 | 0.0810 |
| V6 head on the fused ensemble | 0.1203 | **0.0795** |
| FoundationGeo + V6 | 0.1298 | 0.0948 |
| (oracle scale on the ensemble) | 0.0389 | 0.0311 |

Unseen-domain accuracy favours the **untrained ensemble** (−4.9 % vs the best single member ViT-L; per family it is not uniformly better: ARKit 0.087 vs ViT-L 0.073). In-distribution the V6 head on the fused base is best (−16.7 % vs ensemble raw). Oracle log-scale errors of ViT-L and FoundationGeo are correlated per family (0.50–0.76; not independent); their *solver focal errors* are nearly uncorrelated (review; used in §L5).

---

## L. Full-map, geometry preservation, native resolution

### L1. Full valid depth maps, matched protocol (V6S2-09; 108 dev views = 12 per family × 9 families; unknown camera; session-1 checkpoints; `session2/experiments/V6S2-09_fullmap_matched/`)

| variant | AbsRel | SqRel | RMSE | MAE | δ1 | δ2 | δ3 | median-aligned AbsRel | scalar-aligned AbsRel | mean log bias | invalid-pred rate | AbsRel>1 images |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ViT-L raw | 0.1481 | 0.366 | 1.293 | 0.788 | 0.786 | 0.949 | 0.976 | 0.0559 | 0.0525 | −0.086 | 0 | 0.9 % |
| ViT-L + V6 | 0.1291 | 0.323 | 1.187 | 0.639 | 0.849 | 0.953 | 0.977 | 0.0559 | 0.0525 | −0.026 | 0 | 0.9 % |
| ViT-L + V6(α=0.39) | 0.1365 | 0.342 | 1.231 | 0.708 | 0.820 | 0.953 | 0.977 | 0.0559 | 0.0525 | −0.063 | 0 | 0.9 % |
| ViT-L raw, true K | 0.1267 | 0.334 | 1.245 | 0.713 | 0.874 | 0.955 | 0.977 | 0.0542 | 0.0508 | −0.039 | 0 | 0 % |
| FoundationGeo raw | 0.1296 | 0.194 | 1.119 | 0.640 | 0.821 | 0.986 | 0.995 | 0.0415 | 0.0414 | −0.066 | 0 | 0 % |
| FoundationGeo + V6 | 0.1102 | 0.182 | 1.085 | 0.614 | 0.884 | 0.989 | 0.995 | 0.0415 | 0.0414 | −0.022 | 0 | 0 % |
| ensemble raw | 0.1256 | 0.217 | 1.120 | 0.660 | 0.829 | 0.976 | 0.985 | 0.0444 | 0.0438 | −0.076 | 0 | 0 % |
| ensemble of corrected members | **0.1097** | 0.193 | 1.051 | 0.583 | 0.879 | 0.976 | 0.986 | 0.0444 | 0.0438 | −0.024 | 0 | 0 % |

Per-family full-map AbsRel (every variant × family) is in `fullmap_per_view.csv`. **Reading with care:** the 9-family geometric mean (ViT-L 0.1291 → 0.1090 with V6; FG 0.1237 → 0.1051; ensemble raw 0.1145 → corrected-members 0.1001) is dominated by AV2/SUN dev scenes (domains the heads were trained on) and the large TUM offsets; **on ARKit (unseen) V6 worsens ViT-L 0.087 → 0.105 and FoundationGeo 0.127 → 0.154, as the sampled-pixel results predict.** Sampled-pixel and full-map directions agree (same sign of effect per family); ranking among variants is the same in-domain; the exact magnitudes differ because the full-map subset is a different (stratified, 12-per-family) sample.

### L2. Geometry preservation
Global positive scale preserves pairwise depth ratios: max |log(D6_i/D6_j) − log(D0_i/D0_j)| over 4,000 random pixel pairs per view, all 108 views = **2.6e-7** (FP32 rounding; native protocol 2.4e-7). Median-aligned and scalar-aligned AbsRel are identical for raw and V6 (rows above), as required. Normal error and boundary F1 are identical for raw and scale-corrected variants (scale-invariant) and are **not interpreted**: the gradient-based normals (ARKit only, median ≈ 34°) and discontinuity F1 (0.04–0.06) are dominated by GT/prediction resolution mismatch and are reported only in the CSV. Camera adjustment (true K vs solver focal) *does* change geometry: median-aligned AbsRel 0.0559 → 0.0542 (ViT-L), 0.0415 → 0.0438 (FG) — small and of mixed sign. No camera-adjusted or spatial candidate was selected, so no further geometry change was assessed.

### L3. Native recommended resolution (54 dev views = 6 per family; ViT-L 3,600 tokens, FoundationGeo 2,500; matched protocol = 1,800/1,378 tokens at short side 384; **different resolution, different subset size**, not a controlled comparison)
Native: ViT-L raw 0.1520, ViT-L + V6 0.1221, FG raw 0.1228, FG + V6 0.1093, ensemble raw 0.1225, corrected members 0.1058; family geometric means 0.1306 / 0.0978 / 0.1188 / 0.1018 / 0.1139 / 0.0943. Rankings match the matched protocol; the heads were trained on matched-resolution features and applied to native-resolution features (out-of-protocol). Mean forward-pass time (average of the two models, MPS FP32, forward only) 1.65 s/view native; peak RSS 3.0 GB; no invalid predictions and no solver failures in either protocol. Latency is for this machine only.

### L4. Cached approximation vs exact inference
Cache-based head predictions vs the image-level wrapper: 2e-8 (B3/B5). The full-map pipeline recomputes all inputs from the image (exact deployable path). The ITR-05 depths are interpolations (§L5); the interpolation error against an exact re-solve at the consensus focal was **not measured**.

### L5. Focal consensus and fusion (ITR-05; 683 views = ≤ 80 per family; exact solves at 5 focals centred on the foundations' own mean solver focal; true K never read, clipping 0 views)
Bias vector and covariance estimated from TRAINING-bucket views of the other families. Adequately sampled held-out families (arkit, av2, kv1, kv2): log-focal RMSE of the consensus 0.066 / 0.053 / 0.065 / 0.043 vs bias-corrected ViT-L 0.081 / 0.089 / 0.089 / 0.042 and FG 0.068 / 0.051 / 0.063 / 0.066 — better than the *better* single solver in 1 of 4 families (≈ equal elsewhere); BLUE and robust-bounded weights coincide (weights inside bounds), equal weights similar. Depth effect (raw AbsRel at consensus vs own focal; BLUE): ViT-L +4.1 / −6.5 / +3.6 / −8.4 %; ensemble at consensus vs own focal +9.5 / +0.2 / +1.5 / −1.3 %; ensemble at consensus vs best member +18.7 / −2.5 / −4.3 / −0.5 % (ensemble at own focals +8.4 / −2.7 / −5.6 / +0.7). **H5(a), (b), (c) are not supported**: improved focal estimation helps ViT-L in 2/4 families (AV2, Kinect v2) and hurts in the other two; it does not improve the ensemble. Focal accuracy and metric depth accuracy are therefore not aligned here.

### L6. Zoom consistency (ITR-04; ViT-B; centred 0.7 crops, pixel-matched, 2,816 pairs (910 dev); `ITR-04_*`)
Required change Δy* = y*(crop) − y*(orig, same pixels): mean +0.091 (sd 0.111; on the 910 dev pairs RMSE of "ignore the zoom" = 0.149); spatial disagreement (sd of log-depth difference after removing the global shift, same pixels) median 0.041, p90 0.108 — the part a scalar correction cannot remove. **Session-1 retained head: Δŷ mean −0.093 (wrong sign), corr 0.30, violation RMSE 0.217 vs 0.149 for ignoring the zoom — anti-equivariant, confirmed on pixel-matched centred crops.** Paired training (ERM + λ|Δŷ − Δy*|, crops only in the paired term, GT-supervised upper bound): violation 0.196 (λ=0) → 0.131 (λ=0.3) → **0.116** (λ=1; ignore baseline 0.132; ratio 0.88, criterion < 0.7 not met). In-distribution dev aggregate −10.5 % → −14.0 / −14.3 %. Held-out change (λ=0 → 1): ARKit +70 → +99 %, kv1 +15 → +71 %, kv2 −19 → −29 %, realsense +7 → −28 %, tum_fr1 −31 → −21 %. **ITR-04b fails** (violation target not met; ARKit and kv1 regress further); ITR-04c (label-free) not pursued per its own gate. ViT-L / FG crops (ITR-04a) were not extracted.

---

## M. Selected architecture and checkpoint identities

**No architecture is frozen as a generalising candidate** — none passed the pre-registered development gate. Ranking of what survives (criteria 1–7 of the task):

| rank | system | unseen-domain accuracy (LOFO composite AbsRel / agg. vs foundation) | worst family | full-map | failures | cost |
|---|---|---|---|---|---|---|
| 1 | **untrained ViT-L + FoundationGeo geometric-mean ensemble** | 0.0959 (best) | ARKit +19 % vs ViT-L (worse than best member there) | 0.1256 (matched, vs 0.1481 / 0.1296 members) | none | 2 models |
| 2 | ViT-L raw | 0.1009 | — | 0.1481 | 0.9 % AbsRel>1 | 1 model |
| 3 | V6 head with nested-LOUO amplitude (ViT-B / ViT-L / FG) | −4.2 / +1.0 / +4.9 % (≈ constant) | +25 / +18 / +30 % (ARKit) | not separately run beyond α-shrunk rows (L1) | none | head 0.24–0.30 M |
| 4 | session-1 V6 heads (ERM) | +11 / +17 / +19 % | +77 / +90 / +74 % (ARKit) | best in-domain | none | — |

ViT-L and FoundationGeo are both kept: ViT-L is better on ARKit and in-domain after correction; FoundationGeo is better raw on AV2 and under U on full maps; no decisive preference exists (consistent with the gate failing for both). **Licensing (reported separately):** MoGe-2 CC-BY-NC-SA 4.0 (non-commercial), FoundationGeo MIT, Depth Pro 2 Apple AMLR research-only; data: ARKitScenes non-commercial research, TUM CC BY 4.0, AV2 CC BY-NC-SA 4.0, SUN RGB-D research use. No new checkpoints were retained (no candidate qualified). Session-1 checkpoints unchanged: `checkpoints/checkpoints_manifest.json` (SHA-256 96198e15…, 859069d2…, 1fe904a3…). Source identity: commits `f78008a` (session 1), `f34c994`, `13383d1` (session 2); `code_identity()` = `901f997b105032704b5848a22f5936cbf9eb55d7e31c6266dcd2aba7aee3b6d2` at report time.

---

## N. Pre-registered gate assessment (development; criteria exactly as frozen in `PREREGISTRATION.md`)

Candidates: nested-α head (the only variant without catastrophic regressions) and ERM (seed rows in `V6S2-ITR09_*/gate_*.json`; 3 seeds; U; adequate families = arkit, av2, kv1, kv2, realsense).

| criterion | ViT-B α | ViT-L α | FG α | ERM (B / L / FG) |
|---|---|---|---|---|
| 1 ≥ 70 % families improve | **pass** (0.80 all seeds) | fail (0.40–0.60) | fail (0.20–0.40) | fail |
| 2 no family > +5 % (point) | fail (+17…+37 %, ARKit) | fail (+15…+20 %) | fail (+23…+36 %) | fail |
| 2b statistically non-inferior (CI upper < +5 %) | not met for ARKit | not met | not met | — |
| 3 aggregate ≤ −10 % with CI excluding 0 | **fail**: −3.9 / −4.3 / −4.3 % ([−6.2,−1.7]) | fail: −0.3 / +1.6 / +1.8 % | fail: +5.3 / +4.6 / +4.8 % | fail (+5…+22 %) |
| 4 better than constant (CI) | fail (−0.1…−0.5 %, CI spans 0) | fail (+5…+7 %, worse) | fail (−0.3…−1.0 %, CI spans 0) | fail |
| 5 full-map geometry / failures | scale-only: ratios preserved (2.6e-7); no invalid predictions | same | same | same |
| 6 reproduces across seeds | verdict identical in 3/3 seeds (fail) | fail 3/3 | fail 3/3 | fail 3/3 |
| 7 strong on ViT-L **and** FG | no | no | no | no |

**Gate: FAIL.** Unresolved families (not counted in pass fractions, listed): sun_xtion, tum_fr1, tum_fr2, tum_fr3 (1–6 groups). The gate was not adjusted after seeing failures. Confirmation partition untouched; final partition locked.

---

## O. Is a major final training campaign scientifically justified?

**No, not now.** (1) No recipe passes the unseen-camera gate; the failure is systematic (negative-slope relationship on ARKit, intercept offsets differing in sign across datasets), not a seed or capacity effect (capacity was already shown irrelevant; R0–R5, offsets, identifier removal, focal consensus, crop consistency all fail). (2) Scaling evidence is limited to in-distribution gains; the extra diversity added here (ARKit, TUM) *exposed* the failure rather than curing it. (3) Total gain available from the current mechanism on unseen domains is bounded by oracle-slope arguments: with the intercept and slope both supplied by oracle the aggregate would be −13…−17 % (U) but that is exactly the information that does not transfer. A GPU campaign would only be justified if a data/supervision change first demonstrates a positive LOFO transfer on a new held-out, adequately sampled camera family.

## P. Remaining frontier benchmarks, data requirements, blockers
Frontier comparisons (MoGe-3, DA3, UniDepth, Depth Pro 2 results from session 1) are unchanged; Depth Pro 2 and MoGe-3 were not re-run. Data needed: (a) ≥ 10 further physical families each with ≥ 30 independent scene groups and *multiple cameras on the same scenes* — ScanNet++ (iPhone + DSLR; **request access**), Waymo / nuScenes / PandaSet (registration), Matterport3D / ScanNet (agreement forms), Boreas/DurLAR (licence check, pose registration), a purpose-collected multi-camera rig; (b) a pre-registered unseen-camera cohort with scene groups for the confirmation stage (new `confirm` buckets of ARKit/TUM exist but are untouched); (c) sensor-label bias controls (the same scene seen by a LiDAR/FARO-class reference and a consumer depth sensor). Blockers: DIML links dead; ScanNet++/Waymo/nuScenes access; TUM/SUN families too small to resolve; no CUDA host for MoGe-3's refiner. Not executed: ITR-06 (camera-height cue; authorised but deferred — the cached-pixel selection caveat makes it a weak diagnostic), ITR-10 (not authorised), ITR-04a on ViT-L/FG, ITR-04c, LODO/in-distribution for R1–R5, ViT-L/FG robust-training transfers, the new-confirmation evaluation.

## Q. Download and storage accounting
Ledger (`download_ledger.json`, recomputed independently): carried over 2,437,784,663 + session-1 entries 3,833,009,199 = 6,270,793,862 B at session start; session-2 entries (13): ARKitScenes 2,685,439,655 + pilot 60,369,580 + verification 17,806,670; TUM 349,445,005 + 417,954,230 + 782,381,450 + 448,204,271 + 660,816,325 + 1,893,351,095 + 507,027,217 + 497,551,823 + 520,806,553 + 211,008,272 = 9,052,162,146 B total this session → **cumulative 15,322,956,008 B (51 % of 30 GB), remaining 14,677,043,992 B.** No downloads were repeated. Campaign scratch now 4.1 GB (weights 1.2 GB, data 1.2 GB, caches 1.6 GB + 54 MB ITR-05 grids, source 13 MB, SUN index 39 MB) → peak additional temporary storage ≈ 4.2 GB, far below 25 GB. TUM tgz archives were streamed and never stored. All scratch content is campaign-owned and retained for resumption (nothing deleted this session).

## R. Recommended exact next steps
1. **Data (blocker):** obtain ScanNet++ (iPhone + DSLR on the same rooms) and at least one registered driving dataset with multiple camera models (e.g. nuScenes / Waymo); target ≥ 5 *adequately sampled* new families with multiple cameras per scene; keep hash-partition rule `v6split1`, fetch new `confirm`/`dev` only.
2. **Supervision:** test whether the dataset-dependent mean of y* is a *label-modality* effect (consumer depth sensors vs FARO/LiDAR) using scenes captured by both; if so, train on offset-corrected or reference-grade labels only.
3. **Do not re-run** R1–R5, identifier removal, nuisance offsets, focal consensus or paired-crop training on the current cohort; each failed its pre-registered criterion.
4. **Immediate deployable recommendation:** use the untrained ViT-L + FoundationGeo geometric-mean ensemble outside the training domains; apply the V6 head (or its 0.25–0.5 shrunk version, §K) only inside represented domains. Document this as a domain-conditional mode, not a general estimator.
5. If new multi-camera data arrive: pre-register an LOFO gate again; first run ITR-01 (decomposition) and the nested α calibration as cheap triage before any training.

---

## S. Independent-theory-review integration (ITR-xx) — summary of what survived

| mechanism proposed | result | status |
|---|---|---|
| Most of the in-domain gain is dataset/camera offsets | camera-numbers-only head: −15.4 % in-dist (vs −19.4 % full), +1.3 % LOFO; dataset id decodable 0.98 | **supported** (qualitative; 64–76 % figure not re-derived) |
| Out-of-domain failure is mainly intercept/amplitude with preserved signal (H1) | offset share ≥ 0.5 in 79 %, ρ>0 in 79 %, both 58 % (< 60 % threshold); ARKit slope +0.26 U / negative K; oracle intercept insufficient on ARKit | **partly supported; rejected for ARKit** |
| Amplitude calibration via nested LOUO (ITR-09) | removes large regressions (+11 % → −4 % B), equals the constant; fails the gate | **works as damage control, not as an improvement** |
| Nuisance-offset absorption (ITR-02) | −3.5…−5 pp at best, aggregate still ≥ 0 (or −4.6 % after α, = ITR-09) | **rejected** |
| Camera-as-identifier (ITR-03; Kinect v2) | removal worsens kv2 and aggregate; kv2 regression not reproduced with the expanded training set | **rejected** |
| GT-support bias (ITR-07) | |mean Δ| ≤ 0.003 dense→lidar | **rejected** (except small AV2 depth-cap effect) |
| Xtion metadata error (ITR-08) | SUN vs TUM Xtion δ_f differ by +0.005 / −0.013 / −0.028 (predicted −0.063) | **not supported; unverified** |
| Focal consensus & fusion (ITR-05) | focal RMSE ≈ best single solver; metric depth gains in 2/4 families, harm in 2/4; ensemble not improved | **rejected** |
| Zoom anti-equivariance (ITR-04a) | confirmed on pixel-matched centred crops (corr 0.30, violation 0.217 vs 0.149) | **supported as a diagnostic** |
| Paired crop consistency (ITR-04b) | violation ratio 0.88 (needs < 0.7); ARKit/kv1 worse | **rejected** (oracle-paired upper bound; label-free 04c not run) |
| Camera-height cue (ITR-06), object-size priors (ITR-10) | not executed | **untested** |

Theory-review simulations are not evidence for real-model improvement magnitudes; the 6–9 % linear-recalibration figure is a conditional log-RMSE estimate and was not realised: the best deployable change after calibration is the constant's −4 % / ~0 %.
