# DepthModelMax V6 — Development Report (campaign `v6_development_20261216`)

Written 2026-12-16/17 on an Apple M5 MacBook (32 GiB, MPS, Python 3.9.6, torch 2.8.0, FP32, batch 1). Every table below is rendered by `src/build_tables.py` from the CSV/JSON files in `experiments/` (no hand-typed numbers in the tables); figures are in `figures/` with their data next to them. Prose numbers were checked against those tables. Experiment ids V601–V616 map to `experiments/` and `results.csv`.

**Conventions.** *Raw* = metric depth as predicted. *Unknown camera* = intrinsics withheld (the foundation's own focal/shift solver); *known camera* = true intrinsics supplied. *Composite* = geometric mean over domains of the per-domain mean AbsRel (exposed cohort: 5 domains NYU, DIODE-in, DIODE-out, KITTI, ETH3D; new cohort: 5 domains Argoverse-2, and the SUN RGB-D sensors Kinect v1 / Kinect v2 / RealSense / Xtion). *Oracle* quantities read ground truth and are diagnostic upper bounds, never deployable. *Dev* = the new scene-disjoint development partition (ranking set); *confirm* = new independent partition used once as a gate (never for ranking); *final* = locked, never fetched. Depth is planar z. Protocol is stated next to every table.

---

## A. Executive summary and actual new numbers

**What was built and run.** Additive `depthModelMax/v6/` modules (tested: 33 tests pass), a new scene-disjoint cohort of 2,240 views (Argoverse 2 + SUN RGB-D, 13 physical camera ids), a pixel-sample feature cache for three foundations (MoGe-2 ViT-B, MoGe-2 ViT-L, FoundationGeo-1.1), an oracle ladder, camera estimators, deterministic / regional / distributional / risk-aware scale heads, a regional spatial-residual head, a fine-tuning control, scaling/transfer diagnostics, a one-shot confirmation gate, and a deployable inference wrapper whose output matches the cached head prediction to 1.5e-8–2e-8 (ViT-B/L) and 1.5e-4 (FoundationGeo) in log-scale.

**Principal findings (all in the stated protocol; development scenes disjoint from training scenes, but the dev *domains* are the training domains):**

1. **Foundations.** On the new dev cohort the unmodified raw AbsRel (unknown / known camera) is FoundationGeo 0.1004 / 0.0902, MoGe-2 ViT-L 0.1027 / 0.0951, MoGe-2 ViT-B 0.1337 / 0.1112, Depth Pro 2 L 0.1710 / 0.1439 (§B, table B2). On the exposed V5 cohort MoGe-2 ViT-L was best or tied (0.1186 / 0.1000 vs FoundationGeo 0.1304 / 0.0996; paired CIs include 0). No foundation is statistically established as best; FoundationGeo has the best aligned geometry on the dev cohort (0.0490 vs 0.0511 for ViT-L). The exposed cohort was **not** used for selection.
2. **Oracle ladder.** On dev (unknown camera) the best global scalar reduces composite AbsRel 0.1004→0.0453 (FoundationGeo), 0.1027→0.0471 (ViT-L), 0.1337→0.0550 (ViT-B); scale+shift reaches 0.0401 / 0.0408 / 0.0454; a 4×4 spatial field fitted on interleaved support blocks and scored on disjoint blocks reaches 0.0374 / 0.0390 / 0.0433 against a matched global-scale control of 0.0455 / 0.0473 / 0.0552 (§C). The oracle is a bound, not a result.
3. **Scale recovery works inside the training domains.** A small MLP (235k–302k parameters) on deployable geometry statistics + pooled frozen tokens, trained with the pixel-AbsRel loss on 1,174 train views, reduces dev composite AbsRel by **−23.9 %** (ViT-B, 3-seed mean, CI [−29.4, −19.5]), **−19.5 %** (ViT-L, [−25.9, −14.2]) and **−11.1 %** (FoundationGeo, [−16.2, −7.1]) relative to each model's own unknown-camera output, with every domain improving for ViT-B/ViT-L (worst domain −15.9 % / −13.0 %) and worst domain −2.4 % for FoundationGeo (§G, table G1). A train-only constant gives −6.0 / −6.2 / +0.2 % and the (privileged) domain-mean prior −8.1 / −5.5 / +4.0 %. The one-shot confirmation gate on 42 independent scene groups reproduces the gain: −29.1 % / −20.7 % / −14.5 % (§G, G3). The ≥ 10 % relative target is met in this in-distribution sense for all three foundations.
4. **It does not (yet) transfer to unseen domains.** Leave-one-domain-out transfer of the same head is mixed to negative: for the unknown-camera head, 4/6, 1/6 and 2/6 held-out units improve for ViT-B/ViT-L/FoundationGeo, with changes from −13.9 % to +35.4 % (§G, G4). Training on Argoverse only gives −2.3 %; adding Kinect-v2 −13.4 %; all five domains −26.7 % (ViT-B scaling run). The learned correction is primarily a *calibration to the camera/domain families in training*; with 13 camera ids and only two datasets the data do not support a claim of cross-camera generalization.
5. **Gain shrinks as the foundation improves.** Relative gain −23.9 → −19.5 → −11.1 %, oracle-scalar fraction recovered 0.41 → 0.36 → 0.20 (ViT-B → ViT-L → FoundationGeo). V6 on ViT-B (0.1017) equals the unmodified ViT-L (0.1027); V6 on ViT-L (0.0827) beats the unmodified FoundationGeo (0.1004) by 17.6 %.
6. **Camera.** The foundations' own focal estimator underestimates by 6–7 % (ViT-B/L, bias −0.063/−0.070 log) and is much worse under synthetic zoom (RMSE 0.20). Ridge estimators on frozen tokens reach RMSE 0.032 (ViT-L) / 0.034 (FoundationGeo) / 0.071 (ViT-B) on dev originals but this is mostly camera-family recognition: cross-dataset (leave-one-dataset-out) focal RMSE is 0.14–0.59. The independent Depth Pro 2 focal estimator beats the ViT-B/ViT-L solvers on originals (RMSE 0.0685 vs 0.1075/0.0982) but not FoundationGeo's (0.0623), and fails on zoomed crops. After the scale head, the camera estimator changes the result by only +0.3 pp (ViT-B), +2.2 pp (ViT-L), +2.9 pp (FoundationGeo) (§F, G2).
7. **Negative / null results kept.** Crop-zoom augmentation of the scale head *hurt* (−17.7 % vs −26.7 %); regional attention / reliability pooling did not beat global pooled tokens; the categorical/Gaussian distributions carry image-conditional information (NLL 2.51 vs 3.04 for the training prior, ViT-B) but their decisions are not better than the deterministic head; abstention / confidence gating / predicted-benefit gating never beat always applying the correction (risk-coverage monotone); fine-tuning the foundation's own scale head gave −17 to −18 % (ViT-B) and −14 to −15 % (ViT-L; no FoundationGeo run) vs −24 / −19 % for the frozen auxiliary head; regional spatial offsets gave −3.0 % [−4.3, −1.3] (ViT-B), −1.7 % (ViT-L, CI includes 0), −0.7 % (FG, CI includes 0) beyond global scale.
8. **Complementary foundations.** A geometric-mean depth ensemble of ViT-L and FoundationGeo (no learning) reaches 0.0909 vs 0.1004 for the best member (−9.5 %); adding the V6 head on the ensemble gives 0.0815, only 1.5 % better than the V6 head on ViT-L alone (0.0827). Giving one model's head the other's statistics did not help (§H).

**Bottom line.** The V6 mechanism (frozen foundation + camera-aware, deployable-statistics scale head) is real and reproducible on new scenes, cheap (head < 0.35 M parameters, seconds to train on CPU), and beats constant and ridge calibration. The evidence is **not sufficient** to authorise a large final GPU campaign on the current data: the transfer gate (§N, G4/G6) fails because the training data have too few independent camera families. What is required next is data diversity (≥ 20 physical camera families, wide-angle and telephoto), not a larger head or a bigger model. The strongest unmodified foundation (FoundationGeo-1.1, with MoGe-2 ViT-L as co-fallback) is preserved as the reproducible fallback.

Report path: `DepthModelMax_Research/campaigns/v6_development_20261216/V6_DEVELOPMENT_REPORT.md`.

---

## B. Frontier availability and matched benchmarks

### B1. What exists (verified from Hugging Face / GitHub APIs on 2026-12-16; web search was unavailable)

| Model | Identity / date | Licence | Size | Runs here? | Notes |
|---|---|---|---|---|---|
| MoGe-2 ViT-L / ViT-B (`microsoft/moge-2-*`) | arXiv 2507.02546 | CC-BY-NC-SA 4.0 | 331 M / 105 M | **yes** (archive copies, SHA verified) | baseline of V5 |
| MoGe-3 ViT-L / ViT-G | arXiv 2607.17967, released 2026-08-18 | CC-BY-NC-SA 4.0 | 370 M / 1.25 B | **no** | refiner requires FlexGEMM/Triton ("macOS is not supported"); un-refined output would not be MoGe-3. Not downloaded. |
| FoundationGeo-1.1 (`mxliu-hku/FoundationGeo-1.1`) | ECCV 2026, arXiv 2607.11588 | MIT | 313 M (1.25 GB) | **yes** (after 2 source patches) | MoGe-like, per-pixel metric scale field + ray-bias delta; DINOv3 ViT-L/16 |
| Depth Pro 2 L (+focal estimator) (`apple/DepthPro2-L`, `-focal`) | arXiv 2611.26603, 2026-11-20 | Apple AMLR (research only) | 357 M incl. focal (1.43 GB) | **yes** (3 source patches + timm via `pip --target`) | focal-normalised inverse depth; D = f/(W·w) |
| Depth Anything 3 Metric Large | 2025-11 | Apache-2.0 | 1.34 GB | **no** | needs omegaconf, einops, open3d, xformers, … (not installed; shared env untouched); requires intrinsics; not downloaded |
| UniDepth V2 ViT-L | 2025-02 | — | — | **no** | no successor found on the Hub; only historical V5 numbers exist |
| Metric3D V2 | 2024 | — | — | **no** | requires intrinsics; historical numbers only |

Source patches are in `manifests/foundationgeo_py39_patch.json` and `manifests/depthpro2_py39_patch.json`. FoundationGeo / Depth Pro 2 pretraining data are not fully known to us, so overlap with Argoverse 2 or SUN RGB-D is **unknown**; FoundationGeo's own paper table (not reproduced here) is the authors' claim.

### B2. Matched-resolution comparison

**Exposed V5 cohort (200 images, diagnostic only), matched protocol** (fed image short side 384; MoGe-2 1,800 tokens; FoundationGeo 1,378 tokens = same internal pixel area; Depth Pro 2 native on the fed image; FP32 MPS). Columns after `n_images`: composite AbsRel of raw, median-aligned, best scalar, scale+shift, inverse-affine oracles, and the held-out-block global-scale control / 4×4 spatial oracle.

| protocol | model | camera | n_images | raw | median_aligned | scale | scale_shift | inv_affine | sp_global | sp_spatial | invalid_gt_px_frac | forward_s_mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| matched | A.vitb | known | 200 | 0.1269 | 0.0545 | 0.0504 | 0.0359 | 0.0384 | 0.0508 | 0.0331 | 0.0000 | 0.3940 |
| matched | A.vitb | unknown | 200 | 0.1391 | 0.0517 | 0.0471 | 0.0359 | 0.0369 | 0.0472 | 0.0321 | 0.0000 | 0.3940 |
| matched | A.vitl | known | 200 | 0.1000 | 0.0478 | 0.0445 | 0.0316 | 0.0351 | 0.0450 | 0.0292 | 0.0000 | 0.8534 |
| matched | A.vitl | unknown | 200 | 0.1186 | 0.0454 | 0.0417 | 0.0316 | 0.0335 | 0.0422 | 0.0286 | 0.0000 | 0.8534 |
| matched | depthpro2-l | known | 200 | 0.1248 | 0.0569 | 0.0539 | 0.0407 | 0.0378 | 0.0547 | 0.0372 | 0.0003 | 0.5074 |
| matched | depthpro2-l | unknown | 200 | 0.1902 | 0.0569 | 0.0539 | 0.0407 | 0.0378 | 0.0547 | 0.0372 | 0.0003 | 0.5074 |
| matched | foundationgeo | known | 200 | 0.0996 | 0.0510 | 0.0483 | 0.0347 | 0.0372 | 0.0486 | 0.0326 | 0.0000 | 0.6182 |
| matched | foundationgeo | unknown | 200 | 0.1304 | 0.0475 | 0.0448 | 0.0347 | 0.0357 | 0.0451 | 0.0320 | 0.0000 | 0.6182 |

Per-domain raw AbsRel:

| protocol | model | camera | nyu_raw | diode_indoor_raw | diode_outdoor_raw | kitti_raw | eth3d_raw |
|---|---|---|---|---|---|---|---|
| matched | A.vitb | known | 0.0720 | 0.1589 | 0.2096 | 0.0920 | 0.1491 |
| matched | A.vitb | unknown | 0.0870 | 0.1639 | 0.1953 | 0.1331 | 0.1408 |
| matched | A.vitl | known | 0.0561 | 0.1416 | 0.1380 | 0.0890 | 0.1024 |
| matched | A.vitl | unknown | 0.0685 | 0.1955 | 0.1566 | 0.1025 | 0.1094 |
| matched | depthpro2-l | known | 0.1447 | 0.1168 | 0.1784 | 0.0710 | 0.1414 |
| matched | depthpro2-l | unknown | 0.2033 | 0.1621 | 0.2945 | 0.1256 | 0.2041 |
| matched | foundationgeo | known | 0.0730 | 0.1162 | 0.1643 | 0.0660 | 0.1066 |
| matched | foundationgeo | unknown | 0.0945 | 0.1579 | 0.2263 | 0.0852 | 0.1309 |

Other metrics (SqRel, RMSE, MAE, δ1, median log-scale):

| protocol | model | camera | composite_sq_rel | composite_rmse | composite_mae | composite_d1 | median_log_scale |
|---|---|---|---|---|---|---|---|
| matched | A.vitb | known | 0.2698 | 1.3298 | 0.9140 | 0.8276 | -0.0090 |
| matched | A.vitb | unknown | 0.2545 | 1.3663 | 0.9787 | 0.7920 | -0.0702 |
| matched | A.vitl | known | 0.1912 | 1.1273 | 0.7517 | 0.8993 | -0.0229 |
| matched | A.vitl | unknown | 0.2066 | 1.2086 | 0.8474 | 0.8066 | -0.0673 |
| matched | depthpro2-l | known | 5.7056 | 3.0899 | 0.9568 | 0.8649 | 0.0214 |
| matched | depthpro2-l | unknown | 6.0364 | 3.4330 | 1.4472 | 0.6081 | -0.0731 |
| matched | foundationgeo | known | 0.1857 | 1.1971 | 0.7833 | 0.8828 | -0.0119 |
| matched | foundationgeo | unknown | 0.2255 | 1.2795 | 0.9018 | 0.7401 | -0.0284 |

Scene-cluster paired bootstrap vs MoGe-2 ViT-L (relative change of the composite; + is worse):

| protocol | camera | model | metric | rel_change | CI95 |
|---|---|---|---|---|---|
| matched | unknown | A.vitb | abs_rel | +17.3% | [+5.8, +28.9] |
| matched | unknown | A.vitb | aligned_abs_rel | +13.7% | [+6.3, +23.1] |
| matched | unknown | A.vitb | absrel_scale | +13.0% | [+5.9, +21.9] |
| matched | unknown | foundationgeo | abs_rel | +9.9% | [-5.2, +26.5] |
| matched | unknown | foundationgeo | aligned_abs_rel | +4.6% | [-1.7, +14.8] |
| matched | unknown | foundationgeo | absrel_scale | +7.4% | [+1.0, +17.4] |
| matched | unknown | depthpro2-l | abs_rel | +60.3% | [+42.4, +79.3] |
| matched | unknown | depthpro2-l | aligned_abs_rel | +25.2% | [+8.9, +45.0] |
| matched | unknown | depthpro2-l | absrel_scale | +29.4% | [+12.8, +48.9] |
| matched | known | A.vitb | abs_rel | +26.9% | [+15.0, +38.1] |
| matched | known | A.vitb | aligned_abs_rel | +13.9% | [+7.0, +23.0] |
| matched | known | A.vitb | absrel_scale | +13.3% | [+7.0, +21.4] |
| matched | known | foundationgeo | abs_rel | -0.4% | [-9.8, +11.9] |
| matched | known | foundationgeo | aligned_abs_rel | +6.7% | [-0.5, +18.6] |
| matched | known | foundationgeo | absrel_scale | +8.5% | [+1.2, +20.6] |
| matched | known | depthpro2-l | abs_rel | +24.8% | [+10.5, +44.4] |
| matched | known | depthpro2-l | aligned_abs_rel | +18.9% | [+1.8, +41.8] |
| matched | known | depthpro2-l | absrel_scale | +21.1% | [+3.2, +43.9] |

Reading: A.vitl reproduces the V5 numbers exactly (0.1186 / 0.1000 / 0.0454 / 0.0417). FoundationGeo is statistically indistinguishable from ViT-L in raw error (CI includes 0) but is 7.4 % worse in best-scalar error (CI [+1.0, +17.4]) on this cohort. Depth Pro 2 is clearly worse here; its focal estimator is low-biased and its aligned error is 25 % higher. Per-domain winners differ (FoundationGeo best on KITTI and DIODE-indoor unknown, ViT-L best on NYU / ETH3D / DIODE-outdoor). A different aggregation (e.g. image-weighted) could change the order; none of this is a ranking claim.

**New dev cohort (581 original views, 5 domains), matched protocol, pixel samples** — the cohort never used by the project before (V607; confirm/final untouched):

| foundation | camera | n_views | raw | median_aligned | scale | scale_shift | inv_affine | sp_global | sp_spatial |
|---|---|---|---|---|---|---|---|---|---|
| A.vitb | known | 581 | 0.1112 | 0.0566 | 0.0531 | 0.0454 | 0.0459 | 0.0533 | 0.0424 |
| A.vitb | unknown | 581 | 0.1337 | 0.0583 | 0.0550 | 0.0454 | 0.0452 | 0.0552 | 0.0433 |
| A.vitl | known | 581 | 0.0951 | 0.0499 | 0.0457 | 0.0408 | 0.0414 | 0.0458 | 0.0382 |
| A.vitl | unknown | 581 | 0.1027 | 0.0511 | 0.0471 | 0.0408 | 0.0408 | 0.0473 | 0.0390 |
| depthpro2-l | known | 581 | 0.1439 | 0.0718 | 0.0673 | 0.0541 | 0.0471 | 0.0686 | 0.0513 |
| depthpro2-l | unknown | 581 | 0.1710 | 0.0718 | 0.0673 | 0.0541 | 0.0469 | 0.0686 | 0.0513 |
| foundationgeo | known | 581 | 0.0902 | 0.0486 | 0.0448 | 0.0401 | 0.0400 | 0.0450 | 0.0373 |
| foundationgeo | unknown | 581 | 0.1004 | 0.0490 | 0.0453 | 0.0401 | 0.0395 | 0.0455 | 0.0374 |

| foundation | camera | av2_raw | sun_kv1_raw | sun_kv2_raw | sun_realsense_raw | sun_xtion_raw |
|---|---|---|---|---|---|---|
| A.vitb | known | 0.1319 | 0.1046 | 0.0802 | 0.1291 | 0.1191 |
| A.vitb | unknown | 0.1392 | 0.1440 | 0.1149 | 0.1919 | 0.0965 |
| A.vitl | known | 0.1192 | 0.1071 | 0.0613 | 0.0866 | 0.1146 |
| A.vitl | unknown | 0.1343 | 0.1449 | 0.0768 | 0.0955 | 0.0801 |
| depthpro2-l | known | 0.1964 | 0.1346 | 0.0902 | 0.1115 | 0.2317 |
| depthpro2-l | unknown | 0.2161 | 0.2042 | 0.1166 | 0.1376 | 0.2067 |
| foundationgeo | known | 0.1010 | 0.1157 | 0.0645 | 0.0768 | 0.1030 |
| foundationgeo | unknown | 0.1047 | 0.1408 | 0.0782 | 0.0996 | 0.0890 |

On the new data FoundationGeo is slightly ahead in raw and aligned error (0.1004 vs 0.1027 raw, 0.0490 vs 0.0511 aligned, unknown camera); Depth Pro 2 has large scale-outlier errors (SD of the oracle log scale 0.52 vs 0.07–0.11 for the others, presumably because of very large or non-finite depths; the cause was not isolated). Pretraining overlap is unknown, so this is *not* evidence of generalization for any foundation.

### B3. Native recommended configuration (feasible subset)

Native = original image resolution; MoGe-2 ViT-L 3,600 tokens, ViT-B 1,800, FoundationGeo 2,500 tokens (its `resolution_level` 9), Depth Pro 2 at full resolution capped at 1 MP (memory on this machine). Run on the first 20 images of each exposed domain (100 images), compared with the matched protocol on the same 100 images:

| protocol | model | camera | n_images | raw | median_aligned | best_scalar | scale_shift | forward_s_mean | failed_images |
|---|---|---|---|---|---|---|---|---|---|
| matched | A.vitb | known | 100 | 0.1273 | 0.0560 | 0.0526 | 0.0369 | 0.3962 | 0 |
| matched | A.vitb | unknown | 100 | 0.1470 | 0.0509 | 0.0465 | 0.0369 | 0.3962 | 0 |
| matched | A.vitl | known | 100 | 0.1029 | 0.0508 | 0.0472 | 0.0339 | 0.8536 | 0 |
| matched | A.vitl | unknown | 100 | 0.1253 | 0.0471 | 0.0424 | 0.0339 | 0.8536 | 0 |
| matched | depthpro2-l | known | 100 | 0.1277 | 0.0606 | 0.0577 | 0.0430 | 0.5200 | 0 |
| matched | depthpro2-l | unknown | 100 | 0.1939 | 0.0606 | 0.0577 | 0.0430 | 0.5200 | 0 |
| matched | foundationgeo | known | 100 | 0.0986 | 0.0529 | 0.0505 | 0.0361 | 0.6228 | 0 |
| matched | foundationgeo | unknown | 100 | 0.1268 | 0.0482 | 0.0456 | 0.0360 | 0.6228 | 0 |
| native | A.vitb | known | 100 | 0.1272 | 0.0558 | 0.0527 | 0.0363 | 0.3854 | 0 |
| native | A.vitb | unknown | 100 | 0.1483 | 0.0498 | 0.0458 | 0.0363 | 0.3854 | 0 |
| native | A.vitl | known | 100 | 0.1055 | 0.0514 | 0.0480 | 0.0335 | 2.1530 | 0 |
| native | A.vitl | unknown | 100 | 0.1265 | 0.0472 | 0.0428 | 0.0335 | 2.1530 | 0 |
| native | depthpro2-l | known | 100 | 0.1216 | 0.0611 | 0.0572 | 0.0417 | 1.5258 | 0 |
| native | depthpro2-l | unknown | 100 | 0.1714 | 0.0611 | 0.0572 | 0.0417 | 1.5258 | 0 |
| native | foundationgeo | known | 100 | 0.1006 | 0.0523 | 0.0498 | 0.0354 | 1.3113 | 0 |
| native | foundationgeo | unknown | 100 | 0.1245 | 0.0479 | 0.0450 | 0.0353 | 1.3113 | 0 |

Reading (100 images, exposed cohort, diagnostic): native resolution changes the raw composite by at most +1 % for MoGe-2 / FoundationGeo (ViT-L 0.1253→0.1265, FoundationGeo 0.1268→0.1245, ViT-B 0.1470→0.1483, unknown camera) while costing 1.6–2.5× more time (ViT-L 0.85→2.15 s/image); only Depth Pro 2 benefits noticeably (unknown 0.1939→0.1714, known 0.1277→0.1216), consistent with a native-resolution design. The matched comparison is therefore not materially disadvantaging any model except Depth Pro 2, whose ranking on the matched protocol (worst) would remain last at native (0.1714 vs 0.1245–0.1483). Native results are available only for this subset and only on the exposed cohort.

---

## C. Foundation selection and the complete oracle ladder

**Ladder definition** (`depthModelMax/v6/oracle.py`, 8 unit tests): L0 raw; L1 best positive scale `s* = weighted median of g/p, weights p/g`; L2 scale+shift `s(p+t)` with `p+t>0` (1-D search over t, exact inner weighted median); L3 inverse-depth affine `1/D = a/p + b`, a>0, positive depth; L4 4×4 bilinear log-field fitted (ridge on first differences) on **support** pixels of a checkerboard of 6×6 blocks and scored on **disjoint evaluation** blocks, compared with the global scale fitted and scored the same way (columns `sp_global`, `sp_spatial`). Known-camera = true intrinsics.

Dev-cohort ladder (table B2, new cohort) in numbers: the L1→L2→L4 steps are 0.0453→0.0401→0.0374 (FoundationGeo), 0.0471→0.0408→0.0390 (ViT-L). Global scale removes most of the raw error (FoundationGeo 55 %, ViT-L 54 %, ViT-B 59 %); shift and low-resolution spatial structure are worth a further ~12 % and ~18 % of the scalar-oracle error (control-vs-spatial on held-out blocks), i.e. global scale is **sufficient for a first-order gain but not for the oracle floor**.

**R metric, `R = (E0 − Ef)/(E0 − Eo)`** (E0 = baseline X, Ef = competitor's unmodified raw, Eo = best scalar of X, all composites on dev, unknown camera):

| baseline X | competitor (unmodified, unknown cam) | E0 | Ef | Eo (best scalar of X) | R=(E0-Ef)/(E0-Eo) |
|---|---|---|---|---|---|
| A.vitb | A.vitl | 0.1337 | 0.1027 | 0.0550 | 0.3932 |
| A.vitb | foundationgeo | 0.1337 | 0.1004 | 0.0550 | 0.4222 |
| A.vitb | depthpro2-l | 0.1337 | 0.1710 | 0.0550 | -0.4747 |
| A.vitl | A.vitb | 0.1027 | 0.1337 | 0.0471 | -0.5567 |
| A.vitl | foundationgeo | 0.1027 | 0.1004 | 0.0471 | 0.0412 |
| A.vitl | depthpro2-l | 0.1027 | 0.1710 | 0.0471 | -1.2288 |
| foundationgeo | A.vitb | 0.1004 | 0.1337 | 0.0453 | -0.6029 |
| foundationgeo | A.vitl | 0.1004 | 0.1027 | 0.0453 | -0.0415 |
| foundationgeo | depthpro2-l | 0.1004 | 0.1710 | 0.0453 | -1.2807 |

Interpretation: R is the fraction of X's available scalar-oracle improvement that would be needed to match the competitor. ViT-B needs 39–42 % of its oracle headroom to match ViT-L / FoundationGeo; ViT-L needs 4 % to match FoundationGeo; R > 1 appears only for Depth Pro 2 (negative here because Ef > E0). The V6 head on ViT-B recovers 0.41 of its scalar headroom (table G1), i.e. roughly equals the ViT-L baseline (R = 0.39). **No competitor is matched by global scale alone with R > 1**; for matching the *oracle floor* spatial structure would be needed.

**Selection.** Foundation choice is made from evidence that is not an exposed benchmark: (i) strongest aligned geometry and raw/known-camera error on the new dev cohort — FoundationGeo-1.1, then ViT-L; (ii) licence — FoundationGeo MIT (others non-commercial); (iii) scale-head headroom — largest for ViT-B, smallest for FoundationGeo. **Chosen prototype foundations: FoundationGeo-1.1 (strongest raw/geometry, fallback = unmodified) with MoGe-2 ViT-L as co-fallback; ViT-B as the cheap development proxy.** The preserved unmodified fallback is the FoundationGeo-1.1 checkpoint (SHA-256 `029f04f3…`, `weights/FoundationGeo-1.1.pt`) and the A.vitl export (`280741fd…`).

Figure: `figures/fig1_oracle_ladder_dev.png` (data `fig1_oracle_ladder_dev.csv`).

---

## D. Dataset acquisition, camera diversity, scene diversity, split integrity

Sources (selective per-file or ranged-member downloads; no registration bypassed):

| Dataset | Licence | What was fetched | Depth |
|---|---|---|---|
| Argoverse 2 Sensor (anonymous S3) | CC BY-NC-SA 4.0 | 74 logs: calibration, poses, 3 lidar sweeps/log, ≤ 8 camera JPEGs per sweep (2 rear cameras fetched for dev/confirm logs only: held-out cameras) | lidar projected with motion compensation, z-buffer + parallax filter; **pinhole projection verified** (aligned log error lower than with k1–k3 distortion in 8/8 cameras, `manifests/av2_distortion_check.json`) |
| SUN RGB-D (Princeton; HTTP-Range reads of 776 selected members from the 6.89 GB archive) | research use (Song et al. 2015) | Kinect v1 (b3do), Kinect v2, RealSense, Xtion samples | raw `depth/*.png`, bit-rotation decode (checked: pred/gt median ratio 0.96–1.04 per sensor), holes = 0, > 10 m dropped |

**Not used:** NYU (kv1/NYUdata; exposed), ARKitScenes (licence allows non-commercial research, but the upsampling zips carry no intrinsics; the raw intrinsics assets would need a second download scheme — investigated, not done), TUM RGB-D (tgz only; deferred), Waymo/nuScenes/ScanNet (registration).

Achieved diversity (`manifests/cohort_v6_summary.json`):

| dataset | views | train/dev/confirm views | groups train/dev/confirm | camera ids | effective intrinsics | HFOV deg (min/med/max) | median scene depth m (p5/p50/p95) | GT px/view (p5/p50/p95) |
|---|---|---|---|---|---|---|---|---|
| av2 | 1464 | 891/384/189 | 50/16/8 | 8 | 80 | [46.9, 62.5, 63.0] | [7.52, 20.66, 37.08] | [9663, 14673, 17684] |
| sunrgbd | 776 | 454/197/125 | 194/65/34 | 5 | 5 | [52.3, 56.6, 69.2] | [1.12, 1.89, 2.84] | [164599, 251205, 352189] |
| TOTAL | 2240 |  |  | 13 | 85 |  |  |  |

Honest assessment against the targets: ≥ 100 independent training scenes **met** (50 AV2 logs + 194 SUN proxy groups, with the proxy caveat); 1,000–3,000 images **met** (2,240 views; 1,174 train originals); **≥ 20 camera/intrinsic settings NOT met**: 13 physical camera ids (8 Argoverse camera slots, 4 SUN sensors + 1 minor RealSense variant); 85 *effective* intrinsics but those are Argoverse per-log recalibrations (fx within ~2 %); the real field of view spans 47°–69° only (no wide-angle, fisheye or telephoto). Physical identity vs lens settings vs effective intrinsics vs synthetic transformations are kept separate: the only synthetic transformation is the random crop-zoom (`data.crop_view`, intrinsics updated with `crop_K`; cropped scene depth unchanged; each crop stays in its source partition) and it did not help the scale head (§G).

Partition rule (`data.bucket`, fixed before fitting): SHA-256 of dataset+group mod 100 → train < 60 ≤ dev < 80 ≤ confirm < 90 ≤ final. Result: 244 / 81 / 42 groups (train/dev/confirm); `final` (~10 % of groups) was never fetched, cached or evaluated. Audit (`manifests/audit_v6_cohort.json`, `src/b03_audit.py`): zero group overlap between partitions, `selection.check_disjoint` passes, 0 exact-duplicate images; frame adjacency: Argoverse sweeps ≥ 3 s apart within one log (one partition); SUN RGB-D groups are a proxy (capture session by date-hour; b3do images are single-image groups, true scene identity unknown). Held-out cameras: Argoverse rear-left/right (144 views, dev and confirm only, never in training).

Pretraining exposure: Argoverse 2 and SUN RGB-D are new to the project; whether MoGe-2, FoundationGeo or Depth Pro 2 saw them is **unknown** (SUN RGB-D is a common training/evaluation set).

---

## E. Constrained solver (geometry adapter) and regression results

`depthModelMax/v6/foundations.py::solve(points, mask, focal, solver='lm'|'robust')` exposes MoGe's LM solver and the V5 feasibility-constrained solver as an explicit option for every foundation (`Foundation.metric(..., solver=)`); `known K` supplies the focal through `focal_from_K`. Log-focal handling: the head/camera code works in `log f` (MoGe convention) with finite bounds from the cache grid (|Δlog f| ≤ 0.3).

Tests (`tests/test_solver_wrapper.py`, 14 pass): exact recovery of (f, t) on three scenes × three (f, t) pairs for both solvers (|Δf/f| < 2 %, |Δt| < 0.02, LM–robust agreement), known-focal branch, large positive shift (robust feasible and accurate), positivity of z+t under 3 % noise, fronto-parallel degenerate scene (no crash), empty mask (no crash). Real data parity on 1,200 (model, image, camera) cases of the exposed cohort:

| protocol | model | camera | n | max_abs_diff_absrel | mean_abs_diff_absrel | max_abs_diff_shift | lm_failed | robust_failed |
|---|---|---|---|---|---|---|---|---|
| matched | A.vitb | known | 200 | 0.0012 | 0.0000 | 0.0029 | 0 | 0 |
| matched | A.vitb | unknown | 200 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 |
| matched | A.vitl | known | 200 | 0.0004 | 0.0000 | 0.0009 | 0 | 0 |
| matched | A.vitl | unknown | 200 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 |
| matched | foundationgeo | known | 200 | 0.0005 | 0.0000 | 0.0093 | 0 | 0 |
| matched | foundationgeo | unknown | 200 | 0.0000 | 0.0000 | 0.0002 | 0 | 0 |

No failures for either solver on any real image; the constrained solver changes AbsRel by ≤ 1.2e-3 (max), i.e. it is a parity alternative, **not an accuracy improvement** on healthy data. The synthetic LM failure (large positive shift) is documented in V5 and covered by the test above.

---

## F. Camera estimation experiments (V603, V608)

Target `y = log f_true` (MoGe focal convention, fed grid). Estimators: **A** foundation geometric solver; **B** ridge on frozen pooled tokens (class + mean patch); **C** ridge on the 4×6 regional token grid; **D** Depth Pro 2 focal estimator (independent, pretrained on other data); **E** combinations; **F** true camera. Training views: train bucket originals (+ synthetic crop-zoom views for ViT-B only); grouped 5-fold CV for ridge strength; evaluation on dev. "absrel_raw" is the raw AbsRel of the base depth recomposed for the estimated focal (linear interpolation of the 5-point log-focal grid, ±0.3, checked: grid/solver mismatch ≤ 1 %); "after_oracle_scale" removes the scale effect (geometry effect of the camera).

| foundation | eval_set | estimator | n | rmse_logf | bias_logf | absrel_raw_composite | absrel_after_oracle_scale_composite |
|---|---|---|---|---|---|---|---|
| A.vitb | dev_all_orig | F_true | 581 | 0.0000 | 0.0000 | 0.1112 | 0.0531 |
| A.vitb | dev_heldout_cameras(av2 rear) | F_true | 96 | 0.0000 | 0.0000 | 0.1188 | 0.1001 |
| A.vitb | dev_synthetic_zoom_crops | F_true | 581 | 0.0000 | 0.0000 | 0.1362 | 0.0572 |
| A.vitb | dev_all_orig | A_geometric(solver) | 581 | 0.1075 | -0.0626 | 0.1323 | 0.0549 |
| A.vitb | dev_heldout_cameras(av2 rear) | A_geometric(solver) | 96 | 0.0602 | -0.0329 | 0.1207 | 0.0998 |
| A.vitb | dev_synthetic_zoom_crops | A_geometric(solver) | 581 | 0.2004 | -0.1388 | 0.1747 | 0.0570 |
| A.vitb | dev_all_orig | prior_constant | 581 | 0.2911 | 0.2790 | 0.2114 | 0.0705 |
| A.vitb | dev_heldout_cameras(av2 rear) | prior_constant | 96 | 0.2931 | 0.2930 | 0.1851 | 0.1180 |
| A.vitb | dev_synthetic_zoom_crops | prior_constant | 581 | 0.1525 | -0.1261 | 0.1631 | 0.0673 |
| A.vitb | dev_all_orig | B_pooled_ridge | 581 | 0.0711 | 0.0019 | 0.1263 | 0.0544 |
| A.vitb | dev_heldout_cameras(av2 rear) | B_pooled_ridge | 96 | 0.0643 | -0.0173 | 0.1206 | 0.1002 |
| A.vitb | dev_synthetic_zoom_crops | B_pooled_ridge | 581 | 0.0756 | -0.0082 | 0.1519 | 0.0571 |
| A.vitb | dev_all_orig | B_pooled_ridge_residual_on_A | 581 | 0.0712 | 0.0032 | 0.1263 | 0.0544 |
| A.vitb | dev_heldout_cameras(av2 rear) | B_pooled_ridge_residual_on_A | 96 | 0.0631 | -0.0096 | 0.1211 | 0.1003 |
| A.vitb | dev_synthetic_zoom_crops | B_pooled_ridge_residual_on_A | 581 | 0.0789 | -0.0083 | 0.1552 | 0.0572 |
| A.vitb | dev_all_orig | C_spatial_grid_ridge | 581 | 0.0785 | 0.0064 | 0.1231 | 0.0553 |
| A.vitb | dev_heldout_cameras(av2 rear) | C_spatial_grid_ridge | 96 | 0.0809 | -0.0226 | 0.1201 | 0.1007 |
| A.vitb | dev_synthetic_zoom_crops | C_spatial_grid_ridge | 581 | 0.0861 | -0.0044 | 0.1527 | 0.0581 |
| A.vitb | dev_all_orig | C_spatial_grid_ridge_residual_on_A | 581 | 0.0783 | 0.0078 | 0.1230 | 0.0555 |
| A.vitb | dev_heldout_cameras(av2 rear) | C_spatial_grid_ridge_residual_on_A | 96 | 0.0787 | -0.0164 | 0.1204 | 0.1008 |
| A.vitb | dev_synthetic_zoom_crops | C_spatial_grid_ridge_residual_on_A | 581 | 0.0925 | -0.0041 | 0.1535 | 0.0585 |
| A.vitb | dev_all_orig | D_depthpro2_focal | 581 | 0.0685 | 0.0202 | 0.1243 | 0.0562 |
| A.vitb | dev_heldout_cameras(av2 rear) | D_depthpro2_focal | 96 | 0.0558 | 0.0310 | 0.1223 | 0.1008 |
| A.vitb | dev_synthetic_zoom_crops | D_depthpro2_focal | 581 | 0.2185 | -0.1285 | 0.1757 | 0.0662 |
| A.vitb | dev_all_orig | E_A+D_linear | 581 | 0.1003 | 0.0766 | 0.1333 | 0.0561 |
| A.vitb | dev_heldout_cameras(av2 rear) | E_A+D_linear | 96 | 0.1062 | 0.0991 | 0.1315 | 0.1023 |
| A.vitb | dev_synthetic_zoom_crops | E_A+D_linear | 581 | 0.1184 | -0.0277 | 0.1534 | 0.0558 |
| A.vitb | dev_all_orig | E_A+D+pooled | 581 | 0.0698 | 0.0032 | 0.1262 | 0.0544 |
| A.vitb | dev_heldout_cameras(av2 rear) | E_A+D+pooled | 96 | 0.0622 | -0.0113 | 0.1209 | 0.1002 |
| A.vitb | dev_synthetic_zoom_crops | E_A+D+pooled | 581 | 0.0784 | -0.0086 | 0.1549 | 0.0573 |
| A.vitb | dev_all_orig | E_A+pooled | 581 | 0.0712 | 0.0031 | 0.1263 | 0.0544 |
| A.vitb | dev_heldout_cameras(av2 rear) | E_A+pooled | 96 | 0.0631 | -0.0098 | 0.1211 | 0.1002 |
| A.vitb | dev_synthetic_zoom_crops | E_A+pooled | 581 | 0.0787 | -0.0083 | 0.1551 | 0.0572 |
| A.vitl | dev_all_orig | F_true | 581 | 0.0000 | 0.0000 | 0.0951 | 0.0457 |
| A.vitl | dev_heldout_cameras(av2 rear) | F_true | 96 | 0.0000 | 0.0000 | 0.1132 | 0.0915 |
| A.vitl | dev_all_orig | A_geometric(solver) | 581 | 0.0982 | -0.0696 | 0.1023 | 0.0471 |
| A.vitl | dev_heldout_cameras(av2 rear) | A_geometric(solver) | 96 | 0.1037 | -0.0960 | 0.1287 | 0.0905 |
| A.vitl | dev_all_orig | prior_constant | 581 | 0.0834 | 0.0098 | 0.1220 | 0.0564 |
| A.vitl | dev_heldout_cameras(av2 rear) | prior_constant | 96 | 0.0238 | 0.0238 | 0.1100 | 0.0925 |
| A.vitl | dev_all_orig | B_pooled_ridge | 581 | 0.0322 | -0.0034 | 0.0905 | 0.0463 |
| A.vitl | dev_heldout_cameras(av2 rear) | B_pooled_ridge | 96 | 0.0138 | -0.0041 | 0.1141 | 0.0914 |
| A.vitl | dev_all_orig | B_pooled_ridge_residual_on_A | 581 | 0.0314 | -0.0036 | 0.0945 | 0.0462 |
| A.vitl | dev_heldout_cameras(av2 rear) | B_pooled_ridge_residual_on_A | 96 | 0.0123 | -0.0021 | 0.1135 | 0.0915 |
| A.vitl | dev_all_orig | C_spatial_grid_ridge | 581 | 0.0273 | -0.0019 | 0.0906 | 0.0461 |
| A.vitl | dev_heldout_cameras(av2 rear) | C_spatial_grid_ridge | 96 | 0.0170 | -0.0052 | 0.1142 | 0.0914 |
| A.vitl | dev_all_orig | C_spatial_grid_ridge_residual_on_A | 581 | 0.0282 | -0.0018 | 0.0913 | 0.0460 |
| A.vitl | dev_heldout_cameras(av2 rear) | C_spatial_grid_ridge_residual_on_A | 96 | 0.0147 | -0.0049 | 0.1141 | 0.0914 |
| A.vitl | dev_all_orig | D_depthpro2_focal | 581 | 0.0685 | 0.0202 | 0.1106 | 0.0495 |
| A.vitl | dev_heldout_cameras(av2 rear) | D_depthpro2_focal | 96 | 0.0558 | 0.0310 | 0.1108 | 0.0929 |
| A.vitl | dev_all_orig | E_A+D_linear | 581 | 0.0482 | 0.0015 | 0.0949 | 0.0472 |
| A.vitl | dev_heldout_cameras(av2 rear) | E_A+D_linear | 96 | 0.0231 | -0.0019 | 0.1143 | 0.0912 |
| A.vitl | dev_all_orig | E_A+D+pooled | 581 | 0.0312 | -0.0035 | 0.0943 | 0.0462 |
| A.vitl | dev_heldout_cameras(av2 rear) | E_A+D+pooled | 96 | 0.0121 | -0.0015 | 0.1134 | 0.0915 |
| A.vitl | dev_all_orig | E_A+pooled | 581 | 0.0314 | -0.0036 | 0.0945 | 0.0462 |
| A.vitl | dev_heldout_cameras(av2 rear) | E_A+pooled | 96 | 0.0123 | -0.0021 | 0.1135 | 0.0915 |
| foundationgeo | dev_all_orig | F_true | 581 | 0.0000 | 0.0000 | 0.0902 | 0.0448 |
| foundationgeo | dev_heldout_cameras(av2 rear) | F_true | 96 | 0.0000 | 0.0000 | 0.0970 | 0.0860 |
| foundationgeo | dev_all_orig | A_geometric(solver) | 581 | 0.0623 | 0.0192 | 0.1005 | 0.0453 |
| foundationgeo | dev_heldout_cameras(av2 rear) | A_geometric(solver) | 96 | 0.0508 | 0.0427 | 0.0986 | 0.0848 |
| foundationgeo | dev_all_orig | prior_constant | 581 | 0.0834 | 0.0098 | 0.1212 | 0.0557 |
| foundationgeo | dev_heldout_cameras(av2 rear) | prior_constant | 96 | 0.0238 | 0.0238 | 0.0963 | 0.0853 |
| foundationgeo | dev_all_orig | B_pooled_ridge | 581 | 0.0343 | 0.0022 | 0.0892 | 0.0461 |
| foundationgeo | dev_heldout_cameras(av2 rear) | B_pooled_ridge | 96 | 0.0256 | 0.0215 | 0.0970 | 0.0855 |
| foundationgeo | dev_all_orig | B_pooled_ridge_residual_on_A | 581 | 0.0322 | 0.0002 | 0.0910 | 0.0452 |
| foundationgeo | dev_heldout_cameras(av2 rear) | B_pooled_ridge_residual_on_A | 96 | 0.0185 | 0.0091 | 0.0972 | 0.0857 |
| foundationgeo | dev_all_orig | C_spatial_grid_ridge | 581 | 0.0407 | 0.0086 | 0.0901 | 0.0461 |
| foundationgeo | dev_heldout_cameras(av2 rear) | C_spatial_grid_ridge | 96 | 0.0467 | 0.0421 | 0.0975 | 0.0851 |
| foundationgeo | dev_all_orig | C_spatial_grid_ridge_residual_on_A | 581 | 0.0338 | 0.0027 | 0.0924 | 0.0449 |
| foundationgeo | dev_heldout_cameras(av2 rear) | C_spatial_grid_ridge_residual_on_A | 96 | 0.0236 | 0.0141 | 0.0970 | 0.0855 |
| foundationgeo | dev_all_orig | D_depthpro2_focal | 581 | 0.0685 | 0.0202 | 0.1049 | 0.0482 |
| foundationgeo | dev_heldout_cameras(av2 rear) | D_depthpro2_focal | 96 | 0.0558 | 0.0310 | 0.0986 | 0.0850 |
| foundationgeo | dev_all_orig | E_A+D_linear | 581 | 0.0456 | 0.0016 | 0.0922 | 0.0464 |
| foundationgeo | dev_heldout_cameras(av2 rear) | E_A+D_linear | 96 | 0.0274 | 0.0193 | 0.0971 | 0.0851 |
| foundationgeo | dev_all_orig | E_A+D+pooled | 581 | 0.0322 | -0.0025 | 0.0909 | 0.0454 |
| foundationgeo | dev_heldout_cameras(av2 rear) | E_A+D+pooled | 96 | 0.0157 | 0.0028 | 0.0975 | 0.0859 |
| foundationgeo | dev_all_orig | E_A+pooled | 581 | 0.0323 | -0.0024 | 0.0910 | 0.0454 |
| foundationgeo | dev_heldout_cameras(av2 rear) | E_A+pooled | 96 | 0.0155 | 0.0027 | 0.0975 | 0.0859 |

Leave-one-dataset-out camera transfer (ridge, train on one dataset, test on the other's dev originals):

| foundation | eval_set | estimator | rmse_logf | bias_logf | absrel_raw_composite |
|---|---|---|---|---|---|
| A.vitb | LODO train av2 -> dev sunrgbd | B_pooled | 0.5907 | 0.5451 | 0.3522 |
| A.vitb | LODO train av2 -> dev sunrgbd | B_pooled_res | 0.5045 | 0.4504 | 0.3310 |
| A.vitb | LODO train av2 -> dev sunrgbd | C_grid_res | 0.4294 | 0.4086 | 0.3489 |
| A.vitb | LODO train av2 -> dev sunrgbd | E_A+pooled | 0.5057 | 0.4517 | 0.3314 |
| A.vitb | LODO train av2 -> dev sunrgbd | prior_constant | 0.3089 | 0.2759 |  |
| A.vitb | LODO train av2 -> dev sunrgbd | A_geometric(solver) | 0.1114 | -0.0619 |  |
| A.vitb | LODO train sunrgbd -> dev av2 | B_pooled | 0.4164 | -0.4079 | 0.1561 |
| A.vitb | LODO train sunrgbd -> dev av2 | B_pooled_res | 0.3656 | -0.3575 | 0.1561 |
| A.vitb | LODO train sunrgbd -> dev av2 | C_grid_res | 0.3662 | -0.3522 | 0.1546 |
| A.vitb | LODO train sunrgbd -> dev av2 | E_A+pooled | 0.3664 | -0.3583 | 0.1562 |
| A.vitb | LODO train sunrgbd -> dev av2 | prior_constant | 0.2660 | 0.2654 |  |
| A.vitb | LODO train sunrgbd -> dev av2 | A_geometric(solver) | 0.1055 | -0.0630 |  |
| A.vitl | LODO train av2 -> dev sunrgbd | B_pooled | 0.1441 | -0.0424 | 0.1297 |
| A.vitl | LODO train av2 -> dev sunrgbd | B_pooled_res | 0.1291 | -0.0598 | 0.1185 |
| A.vitl | LODO train av2 -> dev sunrgbd | C_grid_res | 0.1318 | -0.0457 | 0.1211 |
| A.vitl | LODO train av2 -> dev sunrgbd | E_A+pooled | 0.1292 | -0.0595 | 0.1187 |
| A.vitl | LODO train av2 -> dev sunrgbd | prior_constant | 0.1404 | -0.0196 |  |
| A.vitl | LODO train av2 -> dev sunrgbd | A_geometric(solver) | 0.0814 | -0.0483 |  |
| A.vitl | LODO train sunrgbd -> dev av2 | B_pooled | 0.1296 | -0.1221 | 0.1370 |
| A.vitl | LODO train sunrgbd -> dev av2 | B_pooled_res | 0.0703 | -0.0373 | 0.1252 |
| A.vitl | LODO train sunrgbd -> dev av2 | C_grid_res | 0.0865 | -0.0424 | 0.1274 |
| A.vitl | LODO train sunrgbd -> dev av2 | E_A+pooled | 0.0703 | -0.0375 | 0.1252 |
| A.vitl | LODO train sunrgbd -> dev av2 | prior_constant | 0.0508 | 0.0476 |  |
| A.vitl | LODO train sunrgbd -> dev av2 | A_geometric(solver) | 0.1058 | -0.0805 |  |
| foundationgeo | LODO train av2 -> dev sunrgbd | B_pooled | 0.1382 | -0.0281 | 0.1289 |
| foundationgeo | LODO train av2 -> dev sunrgbd | B_pooled_res | 0.1152 | 0.0804 | 0.1109 |
| foundationgeo | LODO train av2 -> dev sunrgbd | C_grid_res | 0.0899 | 0.0527 | 0.0986 |
| foundationgeo | LODO train av2 -> dev sunrgbd | E_A+pooled | 0.1074 | 0.0582 | 0.1028 |
| foundationgeo | LODO train av2 -> dev sunrgbd | prior_constant | 0.1404 | -0.0196 |  |
| foundationgeo | LODO train av2 -> dev sunrgbd | A_geometric(solver) | 0.0654 | -0.0137 |  |
| foundationgeo | LODO train sunrgbd -> dev av2 | B_pooled | 0.1331 | -0.1187 | 0.1091 |
| foundationgeo | LODO train sunrgbd -> dev av2 | B_pooled_res | 0.0565 | -0.0317 | 0.1021 |
| foundationgeo | LODO train sunrgbd -> dev av2 | C_grid_res | 0.0526 | 0.0218 | 0.1037 |
| foundationgeo | LODO train sunrgbd -> dev av2 | E_A+pooled | 0.0569 | -0.0324 | 0.1022 |
| foundationgeo | LODO train sunrgbd -> dev av2 | prior_constant | 0.0508 | 0.0476 |  |
| foundationgeo | LODO train sunrgbd -> dev av2 | A_geometric(solver) | 0.0606 | 0.0361 |  |

Findings:
- The foundation solver is biased low (−0.063 / −0.070 log for ViT-B / ViT-L; +0.019 for FoundationGeo, whose estimator is the best of the three, RMSE 0.062) and degrades under synthetic zoom (ViT-B: RMSE 0.20).
- B/C/E reduce dev RMSE to 0.071 / 0.032 / 0.032 (ViT-B / ViT-L / FoundationGeo) and the raw AbsRel by 4.5 % / 11.5 % / 11.2 % (ViT-B 0.1323→0.1263, ViT-L 0.1023→0.0905, FG 0.1005→0.0892; true camera: 0.1112 / 0.0951 / 0.0902; the grid-interpolated solver base differs from the cached solver base by ≤ 1 %). For ViT-L the estimate is even slightly better than the true K because the true-K solve with a fixed focal is a stronger constraint on a model trained with free focal (V5 §D.6 observed the same).
- **This is largely camera-family recognition**: within-dataset correlations are low (0.10–0.18 on Argoverse for ViT-B) and cross-dataset RMSE is 0.14–0.59 (table above). Argoverse per-log focal differences (≈ 1–2 %) are not recoverable. Depth Pro 2's focal estimator is better than the ViT-B/ViT-L solvers on originals (RMSE 0.0685 vs 0.1075 / 0.0982) but worse than FoundationGeo's own (0.0623), and does not respond to synthetic zoom (RMSE 0.22, corr 0.15). Combining it with the solver (E) gave no improvement over B alone.
- With synthetic crop views in training (ViT-B), zoom RMSE drops to 0.076 on held-out crops *of the same crop-fraction family* — a within-augmentation result only.
- Held-out Argoverse rear cameras: all estimators are within noise of each other (96 views); the rear cameras have the same nominal focal as the training front/side cameras, so this is a weak test.
- **Effect on depth accuracy after the scale head** (table G2): camera estimate B changes the final composite by +0.3 pp (ViT-B −23.9→−24.2 %), +2.2 pp (ViT-L −19.5→−21.7 %), +2.9 pp (FoundationGeo −11.1→−14.0 %); true K adds a further 2–4 pp. The scale head partly compensates for focal error because it receives `log f` and the geometry statistics.

Figure: `figures/fig5_camera.png`.

---

## G. Deterministic scale recovery (V604, V608, V612, V613, V610)

Target `y* = log s*`, `s*` the AbsRel-optimal scalar on the cached pixels (oracle, training/evaluation only); prediction `ŷ` from deployable inputs only (geometry statistics: log f, log scale s_med, shift, valid fraction, mask mean, non-positive-z fraction, log-depth mean/std/5 quantiles, log aspect; pooled tokens P; or regional 4×6 token grid R). Heads: S0 controls (identity, train constant, domain mean — **privileged** because the domain label is not a deployable input), ridge on G / G+P / G+R, MLP on G+P (loss = pixel AbsRel + 0.1·|ŷ − y*|, AdamW 2e-3, wd 1e-2, cosine 120 epochs, early stopping on held-out train groups, hidden 128, dropout 0.2, identity-initialised output, clipping to the 0.5–99.5 percentiles of train targets), learned attention pooling (4 heads, 64-d) and reliability-weighted regional aggregation (per-cell value + softmax reliability). 3 seeds; recipe selected **on dev** (crop augmentation off, see below).

### G1. Unknown camera (regime U), dev originals — n = 581 views, 5 domains

`composite_absrel` is the head's composite; `rel_change` vs the foundation's own output; CIs are scene-group-cluster paired bootstrap percentiles (%).

| foundation | model | composite_absrel | baseline_composite | rel_change_vs_baseline | CI95 vs baseline | CI95 vs constant | oracle_fraction_recovered | corr_with_oracle | resid_rmse_logscale | sign_agreement | frac_images_improved | worst_domain_rel_change | mean_abs_correction |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A.vitb | S0_identity | 0.1337 | 0.1337 | 0.0000 | [0.0, 0.0] | [2.6, 11.8] | 0.0000 |  | 0.1162 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| A.vitb | S0_train_constant | 0.1257 | 0.1337 | -0.0598 | [-10.6, -2.6] | [0.0, 0.0] | 0.1015 |  | 0.1122 | 0.6661 | 0.5955 | 0.0221 | 0.0400 |
| A.vitb | S0_domain_prior(PRIVILEGED) | 0.1228 | 0.1337 | -0.0810 | [-17.7, -2.3] | [-8.7, 1.4] | 0.1375 | 0.2794 | 0.1083 | 0.6661 | 0.6265 | 0.0123 | 0.0318 |
| A.vitb | S_ridge_G | 0.1143 | 0.1337 | -0.1448 | [-20.6, -9.3] | [-12.7, -5.3] | 0.2459 | 0.5996 | 0.0920 | 0.7143 | 0.5886 | -0.0582 | 0.0677 |
| A.vitb | S_ridge_GP | 0.1078 | 0.1337 | -0.1935 | [-25.1, -14.8] | [-17.7, -11.0] | 0.3285 | 0.6794 | 0.0823 | 0.7849 | 0.6971 | -0.1153 | 0.0617 |
| A.vitb | S_ridge_GR | 0.1127 | 0.1337 | -0.1568 | [-22.3, -10.9] | [-14.1, -7.3] | 0.2663 | 0.6301 | 0.0872 | 0.7866 | 0.6885 | -0.1077 | 0.0625 |
| A.vitb | S_mlp_GP_seedmean | 0.1017 | 0.1337 | -0.2391 | [-29.4, -19.5] | [-23.3, -14.5] | 0.4059 | 0.7675 | 0.0722 | 0.8399 | 0.7435 | -0.1590 | 0.0680 |
| A.vitb | S_attn_GR_seedmean | 0.1023 | 0.1337 | -0.2345 | [-28.8, -19.5] | [-23.1, -14.2] | 0.3982 | 0.7408 | 0.0767 | 0.8348 | 0.7091 | -0.1371 | 0.0750 |
| A.vitb | S_rel_GR_seedmean | 0.1040 | 0.1337 | -0.2220 | [-26.9, -18.3] | [-22.0, -12.4] | 0.3770 | 0.7323 | 0.0778 | 0.8244 | 0.7263 | -0.1371 | 0.0683 |
| A.vitl | S0_identity | 0.1027 | 0.1027 | 0.0000 | [0.0, 0.0] | [1.0, 12.6] | 0.0000 |  | 0.0973 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| A.vitl | S0_train_constant | 0.0964 | 0.1027 | -0.0618 | [-11.2, -1.0] | [0.0, 0.0] | 0.1141 |  | 0.0829 | 0.7866 | 0.6919 | 0.0904 | 0.0500 |
| A.vitl | S0_domain_prior(PRIVILEGED) | 0.0971 | 0.1027 | -0.0546 | [-11.5, 1.6] | [-4.5, 5.8] | 0.1009 | 0.0679 | 0.0852 | 0.7866 | 0.7160 | 0.0220 | 0.0383 |
| A.vitl | S_ridge_G | 0.0972 | 0.1027 | -0.0541 | [-11.0, 0.3] | [-2.7, 3.7] | 0.0999 | 0.3727 | 0.0811 | 0.7556 | 0.6592 | -0.0064 | 0.0476 |
| A.vitl | S_ridge_GP | 0.0889 | 0.1027 | -0.1345 | [-19.1, -7.7] | [-13.4, -3.4] | 0.2485 | 0.5572 | 0.0702 | 0.8382 | 0.7349 | -0.0928 | 0.0536 |
| A.vitl | S_ridge_GR | 0.0922 | 0.1027 | -0.1022 | [-16.3, -3.6] | [-9.1, -0.3] | 0.1889 | 0.5263 | 0.0723 | 0.8193 | 0.7160 | -0.0451 | 0.0532 |
| A.vitl | S_mlp_GP_seedmean | 0.0827 | 0.1027 | -0.1950 | [-25.9, -14.2] | [-21.9, -8.7] | 0.3603 | 0.7247 | 0.0572 | 0.8916 | 0.7883 | -0.1302 | 0.0681 |
| A.vitl | S_attn_GR_seedmean | 0.0867 | 0.1027 | -0.1562 | [-24.0, -8.2] | [-19.3, -2.1] | 0.2885 | 0.6704 | 0.0617 | 0.8881 | 0.7849 | -0.1257 | 0.0632 |
| A.vitl | S_rel_GR_seedmean | 0.0843 | 0.1027 | -0.1790 | [-25.4, -10.9] | [-20.3, -5.7] | 0.3307 | 0.6930 | 0.0606 | 0.8778 | 0.7883 | -0.0880 | 0.0598 |
| foundationgeo | S0_identity | 0.1004 | 0.1004 | 0.0000 | [0.0, 0.0] | [-1.4, 1.1] | 0.0000 |  | 0.0744 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| foundationgeo | S0_train_constant | 0.1006 | 0.1004 | 0.0018 | [-1.1, 1.4] | [0.0, 0.0] | -0.0033 |  | 0.0741 | 0.5731 | 0.5318 | 0.0435 | 0.0100 |
| foundationgeo | S0_domain_prior(PRIVILEGED) | 0.1044 | 0.1004 | 0.0400 | [-4.3, 8.9] | [-5.3, 9.9] | -0.0728 | 0.2306 | 0.0760 | 0.6299 | 0.5164 | 0.2749 | 0.0381 |
| foundationgeo | S_ridge_G | 0.0988 | 0.1004 | -0.0161 | [-6.3, 2.8] | [-7.4, 3.9] | 0.0293 | 0.3610 | 0.0731 | 0.6575 | 0.5060 | 0.0516 | 0.0468 |
| foundationgeo | S_ridge_GP | 0.0958 | 0.1004 | -0.0459 | [-13.7, 0.9] | [-14.2, 1.7] | 0.0835 | 0.4253 | 0.0705 | 0.6678 | 0.5232 | 0.0105 | 0.0466 |
| foundationgeo | S_ridge_GR | 0.0969 | 0.1004 | -0.0353 | [-11.3, 1.7] | [-12.3, 2.4] | 0.0643 | 0.4215 | 0.0713 | 0.6781 | 0.5164 | 0.1112 | 0.0488 |
| foundationgeo | S_mlp_GP_seedmean | 0.0893 | 0.1004 | -0.1112 | [-16.2, -7.1] | [-16.8, -6.8] | 0.2026 | 0.5335 | 0.0650 | 0.7108 | 0.5818 | -0.0245 | 0.0449 |
| foundationgeo | S_attn_GR_seedmean | 0.0905 | 0.1004 | -0.0985 | [-17.5, -5.3] | [-18.1, -4.9] | 0.1794 | 0.5183 | 0.0649 | 0.7091 | 0.5645 | 0.0129 | 0.0435 |
| foundationgeo | S_rel_GR_seedmean | 0.0899 | 0.1004 | -0.1048 | [-17.7, -5.1] | [-18.1, -5.2] | 0.1909 | 0.5689 | 0.0627 | 0.7143 | 0.5835 | 0.0377 | 0.0447 |

Per-seed MLP(G+P) relative change: ViT-B −22.0 / −23.3 / −23.2 %, ViT-L −19.0 / −18.1 / −18.8 %, FoundationGeo −8.8 / −11.7 / −9.8 % (seed SD 0.6–1.5 pp). Per-domain gains: `figures/fig2_domain_gains.png`; predicted-vs-oracle scatter `figures/fig3_pred_vs_oracle.png`.

Observations. (i) MLP(G+P) beats ridge(G+P) (−23.9 vs −19.4 % for ViT-B) and ridge(G) alone gives only −1.6 % (FoundationGeo) and −5.4 % (ViT-L), not significant — a neural head with visual tokens is justified, but modestly over ridge(G+P). (ii) Visual tokens add to geometry statistics (preliminary run `V604pre`, ViT-B, MLP on G alone, 3-seed mean: −20.1 % vs −23.9 % with tokens). (iii) The correction is not just a prior: constant −6 %, domain mean −8 % / −5.5 % / +4 %. (iv) The head's correlation with the oracle is 0.53–0.77 on dev (0.62–0.81 on confirm), sign agreement 71–89 %, and the head improves 58–79 % of images; compare V5: correlation −0.06 / −0.10 on the exposed cohort.

### G2. Camera-aware pipeline (camera estimator → corrected base depth → scale head), dev originals

`composite_unknown_baseline` is the foundation as shipped; `rel_vs_unknown_baseline` is the change of the final composite. Camera estimates for train views are out-of-fold. `heldout_camera_rel` is the relative change on the 96 held-out Argoverse rear-camera dev views.

| foundation | camera | scale | composite_absrel | composite_unknown_baseline | composite_known_baseline | rel_vs_unknown_baseline | CI95 | worst_domain_rel_vs_unknown | heldout_camera_rel | rmse_logf |
|---|---|---|---|---|---|---|---|---|---|---|
| A.vitb | solver | no_scale | 0.1337 | 0.1337 | 0.1112 | 0.0000 | [0.0, 0.0] | 0.0000 | 0.0000 | 0.1075 |
| A.vitb | solver | train_constant | 0.1264 | 0.1337 | 0.1112 | -0.0541 | [-9.2, -2.5] | 0.0126 | 0.0923 | 0.1075 |
| A.vitb | solver | mlp_GP_seedmean | 0.1017 | 0.1337 | 0.1112 | -0.2391 | [-29.4, -19.5] | -0.1590 | -0.0747 | 0.1075 |
| A.vitb | B_pooled | no_scale | 0.1263 | 0.1337 | 0.1112 | -0.0553 | [-10.4, 0.3] | 0.1108 | 0.0002 | 0.0711 |
| A.vitb | B_pooled | train_constant | 0.1244 | 0.1337 | 0.1112 | -0.0695 | [-11.6, -1.3] | -0.0286 | -0.0243 | 0.0711 |
| A.vitb | B_pooled | mlp_GP_seedmean | 0.1013 | 0.1337 | 0.1112 | -0.2420 | [-29.4, -18.8] | -0.1533 | -0.0675 | 0.0711 |
| A.vitb | E_A+D+pooled | no_scale | 0.1262 | 0.1337 | 0.1112 | -0.0557 | [-10.5, 0.0] | 0.1116 | 0.0026 | 0.0698 |
| A.vitb | E_A+D+pooled | train_constant | 0.1244 | 0.1337 | 0.1112 | -0.0694 | [-11.6, -1.5] | -0.0299 | -0.0232 | 0.0698 |
| A.vitb | E_A+D+pooled | mlp_GP_seedmean | 0.1011 | 0.1337 | 0.1112 | -0.2440 | [-28.7, -19.6] | -0.1494 | -0.0580 | 0.0698 |
| A.vitb | F_true | no_scale | 0.1112 | 0.1337 | 0.1112 | -0.1681 | [-21.5, -11.0] | 0.2342 | -0.0142 | 0.0000 |
| A.vitb | F_true | train_constant | 0.1109 | 0.1337 | 0.1112 | -0.1702 | [-21.6, -11.1] | 0.1386 | -0.0334 | 0.0000 |
| A.vitb | F_true | mlp_GP_seedmean | 0.0965 | 0.1337 | 0.1112 | -0.2784 | [-33.0, -21.4] | -0.1341 | -0.0671 | 0.0000 |
| A.vitl | solver | no_scale | 0.1027 | 0.1027 | 0.0951 | 0.0000 | [0.0, 0.0] | 0.0000 | 0.0000 | 0.0982 |
| A.vitl | solver | train_constant | 0.0961 | 0.1027 | 0.0951 | -0.0646 | [-10.3, -2.3] | 0.0568 | -0.1464 | 0.0982 |
| A.vitl | solver | mlp_GP_seedmean | 0.0827 | 0.1027 | 0.0951 | -0.1950 | [-25.9, -14.2] | -0.1302 | -0.2150 | 0.0982 |
| A.vitl | B_pooled | no_scale | 0.0905 | 0.1027 | 0.0951 | -0.1190 | [-15.9, -8.1] | -0.0413 | -0.1193 | 0.0322 |
| A.vitl | B_pooled | train_constant | 0.0908 | 0.1027 | 0.0951 | -0.1162 | [-15.9, -7.4] | -0.0548 | -0.1335 | 0.0322 |
| A.vitl | B_pooled | mlp_GP_seedmean | 0.0804 | 0.1027 | 0.0951 | -0.2170 | [-28.8, -16.5] | -0.1933 | -0.1899 | 0.0322 |
| A.vitl | E_A+D+pooled | no_scale | 0.0943 | 0.1027 | 0.0951 | -0.0817 | [-14.0, -3.0] | 0.0038 | -0.1246 | 0.0312 |
| A.vitl | E_A+D+pooled | train_constant | 0.0947 | 0.1027 | 0.0951 | -0.0783 | [-14.0, -2.3] | 0.0349 | -0.1380 | 0.0312 |
| A.vitl | E_A+D+pooled | mlp_GP_seedmean | 0.0882 | 0.1027 | 0.0951 | -0.1413 | [-22.3, -8.0] | -0.0419 | -0.1595 | 0.0312 |
| A.vitl | F_true | no_scale | 0.0951 | 0.1027 | 0.0951 | -0.0745 | [-15.7, -0.4] | 0.4302 | -0.1255 | 0.0000 |
| A.vitl | F_true | train_constant | 0.0953 | 0.1027 | 0.0951 | -0.0725 | [-15.7, -0.1] | 0.4700 | -0.1369 | 0.0000 |
| A.vitl | F_true | mlp_GP_seedmean | 0.0822 | 0.1027 | 0.0951 | -0.1997 | [-27.2, -13.5] | 0.0154 | -0.2003 | 0.0000 |
| foundationgeo | solver | no_scale | 0.1004 | 0.1004 | 0.0902 | 0.0000 | [0.0, 0.0] | 0.0000 | 0.0000 | 0.0623 |
| foundationgeo | solver | train_constant | 0.1005 | 0.1004 | 0.0902 | 0.0004 | [-0.8, 0.9] | 0.0275 | -0.0098 | 0.0623 |
| foundationgeo | solver | mlp_GP_seedmean | 0.0893 | 0.1004 | 0.0902 | -0.1112 | [-16.2, -7.1] | -0.0245 | 0.0695 | 0.0623 |
| foundationgeo | B_pooled | no_scale | 0.0892 | 0.1004 | 0.0902 | -0.1115 | [-19.0, -4.5] | -0.0313 | -0.0133 | 0.0343 |
| foundationgeo | B_pooled | train_constant | 0.0892 | 0.1004 | 0.0902 | -0.1117 | [-19.0, -4.5] | -0.0316 | -0.0135 | 0.0343 |
| foundationgeo | B_pooled | mlp_GP_seedmean | 0.0864 | 0.1004 | 0.0902 | -0.1397 | [-19.6, -9.2] | -0.0241 | 0.0406 | 0.0343 |
| foundationgeo | E_A+D+pooled | no_scale | 0.0909 | 0.1004 | 0.0902 | -0.0948 | [-15.3, -4.6] | -0.0314 | -0.0084 | 0.0322 |
| foundationgeo | E_A+D+pooled | train_constant | 0.0909 | 0.1004 | 0.0902 | -0.0948 | [-15.3, -4.6] | -0.0313 | -0.0084 | 0.0322 |
| foundationgeo | E_A+D+pooled | mlp_GP_seedmean | 0.0884 | 0.1004 | 0.0902 | -0.1196 | [-16.2, -7.9] | -0.0122 | 0.0819 | 0.0322 |
| foundationgeo | F_true | no_scale | 0.0902 | 0.1004 | 0.0902 | -0.1020 | [-14.6, -4.3] | 0.1571 | -0.0137 | 0.0000 |
| foundationgeo | F_true | train_constant | 0.0901 | 0.1004 | 0.0902 | -0.1032 | [-14.8, -4.4] | 0.1446 | -0.0135 | 0.0000 |
| foundationgeo | F_true | mlp_GP_seedmean | 0.0836 | 0.1004 | 0.0902 | -0.1676 | [-22.4, -11.0] | 0.0043 | 0.0710 | 0.0000 |

### G3. One-shot confirmation gate (V612; train bucket only → confirm bucket; never used for ranking or tuning)

| foundation | regime | n_confirm_views | n_confirm_groups | baseline | model | train_constant | oracle_scalar | rel_vs_baseline | CI95 vs baseline | rel_vs_constant | CI95 vs constant | worst_domain_rel | corr_with_oracle |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A.vitb | U | 314 | 42 | 0.1371 | 0.0972 | 0.1247 | 0.0619 | -0.2911 | [-34.0, -23.6] | -0.2202 | [-27.1, -16.0] | -0.1567 | 0.8118 |
| A.vitb | K | 314 | 42 | 0.1128 | 0.0940 | 0.1138 | 0.0595 | -0.1665 | [-22.4, -10.7] | -0.1739 | [-23.4, -11.3] | -0.0874 | 0.7454 |
| A.vitl | U | 314 | 42 | 0.1117 | 0.0886 | 0.0971 | 0.0507 | -0.2069 | [-28.7, -12.8] | -0.0876 | [-15.5, -1.3] | -0.0961 | 0.6218 |
| A.vitl | K | 314 | 42 | 0.0901 | 0.0829 | 0.0879 | 0.0500 | -0.0793 | [-14.1, -2.3] | -0.0570 | [-11.2, -0.8] | -0.0460 | 0.4934 |
| foundationgeo | U | 314 | 42 | 0.1054 | 0.0901 | 0.1078 | 0.0507 | -0.1454 | [-20.7, -8.1] | -0.1642 | [-22.6, -9.7] | -0.0392 | 0.6578 |
| foundationgeo | K | 314 | 42 | 0.0889 | 0.0846 | 0.0899 | 0.0491 | -0.0477 | [-13.8, 5.6] | -0.0583 | [-15.0, 4.9] | 0.0007 | 0.4652 |

### G4. Leave-one-domain-out transfer of the V6 head (V613; 2 seeds, MLP G+P; `rel_vs_baseline` negative = improvement, `rel_constant_vs_baseline` = the train-constant on the same units)

| foundation | regime | held_out | n_dev | n_dev_groups | baseline | model | train_constant | rel_vs_baseline | rel_constant_vs_baseline | corr_with_oracle |
|---|---|---|---|---|---|---|---|---|---|---|
| A.vitb | U | av2 | 384 | 16 | 0.1392 | 0.1406 | 0.1570 | 0.0100 | 0.1277 | 0.5151 |
| A.vitb | U | sunrgbd(all sensors) | 197 | 65 | 0.1290 | 0.1245 | 0.1213 | -0.0351 | -0.0598 | 0.3938 |
| A.vitb | U | sun_kv1 | 31 | 31 | 0.1440 | 0.1812 | 0.1443 | 0.2583 | 0.0019 | 0.3258 |
| A.vitb | U | sun_kv2 | 97 | 26 | 0.1149 | 0.1004 | 0.0977 | -0.1266 | -0.1503 | 0.4825 |
| A.vitb | U | sun_realsense | 33 | 5 | 0.1919 | 0.1653 | 0.1832 | -0.1387 | -0.0453 | 0.7719 |
| A.vitb | U | sun_xtion | 36 | 3 | 0.0965 | 0.0950 | 0.0903 | -0.0149 | -0.0644 | 0.3691 |
| A.vitb | K | av2 | 384 | 16 | 0.1319 | 0.1404 | 0.1379 | 0.0646 | 0.0453 | 0.2195 |
| A.vitb | K | sunrgbd(all sensors) | 197 | 65 | 0.0993 | 0.1118 | 0.1010 | 0.1258 | 0.0173 | 0.0051 |
| A.vitb | K | sun_kv1 | 31 | 31 | 0.1046 | 0.1142 | 0.1059 | 0.0919 | 0.0124 | 0.2297 |
| A.vitb | K | sun_kv2 | 97 | 26 | 0.0802 | 0.1040 | 0.0848 | 0.2969 | 0.0570 | 0.3836 |
| A.vitb | K | sun_realsense | 33 | 5 | 0.1291 | 0.1211 | 0.1320 | -0.0617 | 0.0224 | 0.6548 |
| A.vitb | K | sun_xtion | 36 | 3 | 0.1191 | 0.1452 | 0.1147 | 0.2193 | -0.0366 | 0.3628 |
| A.vitl | U | av2 | 384 | 16 | 0.1343 | 0.1212 | 0.1235 | -0.0976 | -0.0804 | 0.4365 |
| A.vitl | U | sunrgbd(all sensors) | 197 | 65 | 0.0912 | 0.1006 | 0.0845 | 0.1030 | -0.0735 | 0.1744 |
| A.vitl | U | sun_kv1 | 31 | 31 | 0.1449 | 0.1650 | 0.1522 | 0.1389 | 0.0503 | 0.3477 |
| A.vitl | U | sun_kv2 | 97 | 26 | 0.0768 | 0.1040 | 0.0647 | 0.3536 | -0.1582 | 0.3464 |
| A.vitl | U | sun_realsense | 33 | 5 | 0.0955 | 0.0956 | 0.0795 | 0.0011 | -0.1679 | 0.3602 |
| A.vitl | U | sun_xtion | 36 | 3 | 0.0801 | 0.0813 | 0.0874 | 0.0143 | 0.0904 | 0.4120 |
| A.vitl | K | av2 | 384 | 16 | 0.1192 | 0.1155 | 0.1175 | -0.0310 | -0.0142 | 0.3972 |
| A.vitl | K | sunrgbd(all sensors) | 197 | 65 | 0.0825 | 0.0847 | 0.0830 | 0.0267 | 0.0059 | -0.1196 |
| A.vitl | K | sun_kv1 | 31 | 31 | 0.1071 | 0.1027 | 0.1081 | -0.0410 | 0.0089 | 0.3858 |
| A.vitl | K | sun_kv2 | 97 | 26 | 0.0613 | 0.0740 | 0.0607 | 0.2083 | -0.0097 | 0.2790 |
| A.vitl | K | sun_realsense | 33 | 5 | 0.0866 | 0.0822 | 0.0857 | -0.0516 | -0.0111 | 0.3983 |
| A.vitl | K | sun_xtion | 36 | 3 | 0.1146 | 0.1281 | 0.1243 | 0.1178 | 0.0850 | 0.0903 |
| foundationgeo | U | av2 | 384 | 16 | 0.1047 | 0.1104 | 0.1201 | 0.0552 | 0.1473 | 0.0880 |
| foundationgeo | U | sunrgbd(all sensors) | 197 | 65 | 0.0936 | 0.0912 | 0.0998 | -0.0257 | 0.0665 | 0.3795 |
| foundationgeo | U | sun_kv1 | 31 | 31 | 0.1408 | 0.1475 | 0.1396 | 0.0476 | -0.0088 | 0.4455 |
| foundationgeo | U | sun_kv2 | 97 | 26 | 0.0782 | 0.0998 | 0.0858 | 0.2757 | 0.0966 | 0.3460 |
| foundationgeo | U | sun_realsense | 33 | 5 | 0.0996 | 0.0898 | 0.1035 | -0.0988 | 0.0396 | 0.5275 |
| foundationgeo | U | sun_xtion | 36 | 3 | 0.0890 | 0.1008 | 0.0869 | 0.1332 | -0.0238 | 0.5563 |
| foundationgeo | K | av2 | 384 | 16 | 0.1010 | 0.1075 | 0.1080 | 0.0644 | 0.0688 | 0.0176 |
| foundationgeo | K | sunrgbd(all sensors) | 197 | 65 | 0.0817 | 0.0846 | 0.0820 | 0.0363 | 0.0037 | -0.0417 |
| foundationgeo | K | sun_kv1 | 31 | 31 | 0.1157 | 0.1052 | 0.1168 | -0.0906 | 0.0100 | 0.3997 |
| foundationgeo | K | sun_kv2 | 97 | 26 | 0.0645 | 0.0662 | 0.0669 | 0.0265 | 0.0375 | 0.2370 |
| foundationgeo | K | sun_realsense | 33 | 5 | 0.0768 | 0.0704 | 0.0765 | -0.0845 | -0.0041 | 0.6367 |
| foundationgeo | K | sun_xtion | 36 | 3 | 0.1030 | 0.1277 | 0.1030 | 0.2404 | 0.0000 | 0.4695 |

The unknown-camera head improves 4/6, 1/6, 2/6 of the held-out units (ViT-B, ViT-L, FoundationGeo) and the known-camera head 1/6, 3/6, 2/6; gains and losses reach ±10–35 %. Units with 3–5 scene groups (RealSense, Xtion) are very noisy. The mean over foundations is close to zero. **Cross-domain transfer is not established.** Ridge heads were worse (G, Appendix tables `t7b_lodo_*.md`).

### G5. Known-camera regime (K)

| foundation | model | composite_absrel | baseline_composite | rel_change_vs_baseline | CI95 vs baseline | CI95 vs constant | oracle_fraction_recovered | corr_with_oracle | resid_rmse_logscale | sign_agreement | frac_images_improved | worst_domain_rel_change | mean_abs_correction |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A.vitb | S0_identity | 0.1112 | 0.1112 | 0.0000 | [0.0, 0.0] | [-0.3, 0.6] | 0.0000 |  | 0.0918 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| A.vitb | S0_train_constant | 0.1110 | 0.1112 | -0.0018 | [-0.6, 0.3] | [0.0, 0.0] | 0.0034 |  | 0.0917 | 0.5129 | 0.4991 | 0.0167 | 0.0050 |
| A.vitb | S0_domain_prior(PRIVILEGED) | 0.0992 | 0.1112 | -0.1083 | [-16.1, -4.4] | [-16.1, -4.3] | 0.2072 | 0.3447 | 0.0872 | 0.6076 | 0.5026 | 0.0026 | 0.0415 |
| A.vitb | S_ridge_G | 0.1141 | 0.1112 | 0.0261 | [-2.9, 7.4] | [-3.2, 7.9] | -0.0500 | 0.4357 | 0.0876 | 0.6196 | 0.4785 | 0.0844 | 0.0516 |
| A.vitb | S_ridge_GP | 0.1035 | 0.1112 | -0.0693 | [-11.0, -1.1] | [-11.2, -1.1] | 0.1327 | 0.5364 | 0.0777 | 0.6282 | 0.5318 | 0.1110 | 0.0389 |
| A.vitb | S_ridge_GR | 0.1082 | 0.1112 | -0.0266 | [-6.6, 1.6] | [-6.7, 1.8] | 0.0509 | 0.4665 | 0.0819 | 0.6162 | 0.5095 | 0.1510 | 0.0392 |
| A.vitb | S_mlp_GP_seedmean | 0.0965 | 0.1112 | -0.1325 | [-21.9, -4.5] | [-21.7, -4.2] | 0.2536 | 0.6785 | 0.0676 | 0.7762 | 0.6781 | -0.0111 | 0.0481 |
| A.vitb | S_attn_GR_seedmean | 0.0954 | 0.1112 | -0.1419 | [-20.1, -6.6] | [-20.0, -6.2] | 0.2715 | 0.6665 | 0.0689 | 0.7487 | 0.6403 | -0.0414 | 0.0506 |
| A.vitb | S_rel_GR_seedmean | 0.0946 | 0.1112 | -0.1494 | [-21.7, -8.5] | [-21.5, -8.6] | 0.2859 | 0.6476 | 0.0704 | 0.7315 | 0.6420 | -0.0452 | 0.0478 |
| A.vitl | S0_identity | 0.0951 | 0.0951 | 0.0000 | [0.0, 0.0] | [-2.0, 0.2] | 0.0000 |  | 0.0755 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| A.vitl | S0_train_constant | 0.0959 | 0.0951 | 0.0089 | [-0.2, 2.0] | [0.0, 0.0] | -0.0171 |  | 0.0740 | 0.6334 | 0.6110 | 0.0850 | 0.0100 |
| A.vitl | S0_domain_prior(PRIVILEGED) | 0.0859 | 0.0951 | -0.0960 | [-14.5, -3.7] | [-15.0, -5.0] | 0.1848 | 0.2366 | 0.0740 | 0.4165 | 0.3821 | 0.0338 | 0.0179 |
| A.vitl | S_ridge_G | 0.0986 | 0.0951 | 0.0369 | [0.8, 6.4] | [0.8, 4.6] | -0.0711 | 0.1740 | 0.0770 | 0.4269 | 0.3718 | 0.1704 | 0.0254 |
| A.vitl | S_ridge_GP | 0.0922 | 0.0951 | -0.0304 | [-8.0, 1.7] | [-8.3, 0.2] | 0.0585 | 0.4311 | 0.0677 | 0.6265 | 0.5628 | 0.0018 | 0.0282 |
| A.vitl | S_ridge_GR | 0.0940 | 0.0951 | -0.0108 | [-5.8, 3.0] | [-5.9, 1.3] | 0.0209 | 0.3926 | 0.0696 | 0.6196 | 0.5628 | 0.0290 | 0.0277 |
| A.vitl | S_mlp_GP_seedmean | 0.0822 | 0.0951 | -0.1353 | [-19.1, -8.3] | [-19.6, -9.4] | 0.2603 | 0.6730 | 0.0548 | 0.7694 | 0.6988 | -0.0614 | 0.0384 |
| A.vitl | S_attn_GR_seedmean | 0.0878 | 0.0951 | -0.0764 | [-11.8, -3.5] | [-12.1, -5.2] | 0.1470 | 0.5758 | 0.0608 | 0.7573 | 0.6919 | 0.0044 | 0.0306 |
| A.vitl | S_rel_GR_seedmean | 0.0838 | 0.0951 | -0.1184 | [-16.3, -7.2] | [-16.8, -8.5] | 0.2278 | 0.5711 | 0.0620 | 0.7435 | 0.6816 | 0.0199 | 0.0349 |
| foundationgeo | S0_identity | 0.0902 | 0.0902 | 0.0000 | [0.0, 0.0] | [-0.1, 1.0] | 0.0000 |  | 0.0638 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| foundationgeo | S0_train_constant | 0.0898 | 0.0902 | -0.0044 | [-1.0, 0.1] | [0.0, 0.0] | 0.0087 |  | 0.0637 | 0.5387 | 0.5250 | 0.0169 | 0.0050 |
| foundationgeo | S0_domain_prior(PRIVILEGED) | 0.0873 | 0.0902 | -0.0319 | [-9.7, 2.6] | [-9.7, 3.4] | 0.0634 | 0.2859 | 0.0626 | 0.5921 | 0.4940 | 0.3070 | 0.0294 |
| foundationgeo | S_ridge_G | 0.0962 | 0.0902 | 0.0664 | [1.3, 11.2] | [1.4, 12.2] | -0.1321 | 0.0993 | 0.0681 | 0.5353 | 0.4320 | 0.3491 | 0.0297 |
| foundationgeo | S_ridge_GP | 0.0894 | 0.0902 | -0.0084 | [-8.5, 4.2] | [-8.5, 5.0] | 0.0167 | 0.2778 | 0.0659 | 0.5904 | 0.4716 | 0.1387 | 0.0346 |
| foundationgeo | S_ridge_GR | 0.0900 | 0.0902 | -0.0022 | [-6.2, 4.7] | [-6.2, 5.7] | 0.0044 | 0.2679 | 0.0668 | 0.5800 | 0.4630 | 0.1624 | 0.0358 |
| foundationgeo | S_mlp_GP_seedmean | 0.0836 | 0.0902 | -0.0731 | [-15.1, 0.2] | [-15.0, 0.4] | 0.1453 | 0.3996 | 0.0616 | 0.6299 | 0.5077 | 0.0186 | 0.0346 |
| foundationgeo | S_attn_GR_seedmean | 0.0877 | 0.0902 | -0.0279 | [-11.0, 6.7] | [-10.6, 6.9] | 0.0554 | 0.3595 | 0.0624 | 0.5990 | 0.4940 | 0.0387 | 0.0293 |
| foundationgeo | S_rel_GR_seedmean | 0.0861 | 0.0902 | -0.0447 | [-12.3, 3.3] | [-12.2, 3.8] | 0.0890 | 0.3941 | 0.0603 | 0.6076 | 0.5232 | 0.0199 | 0.0286 |

With true intrinsics the correctable error is smaller (baseline composites 0.1112 / 0.0951 / 0.0902) and the head gives −13.3 / −13.5 / −7.3 % (3-seed MLP means; the FoundationGeo CI [−15.1, +0.2] includes 0) — the privileged domain prior gives −10.8 / −9.6 / −3.2 %, so a large part of the known-camera gain is domain calibration.

### G6. Learning / scaling diagnostics (V610, ViT-B, MLP G+P, 2 seeds per level)

| axis | level | n_train_views | n_train_groups | n_cameras | params | rel | rel_sd | oracle_frac | worst_domain | heldout_cam |
|---|---|---|---|---|---|---|---|---|---|---|
| crop_aug | orig+synthetic_zoom | 3522.0000 | 208.0000 | 10.5000 | 235041.0000 | -0.1770 | 0.0238 | 0.3005 | -0.0376 | -0.0203 |
| epochs | 120 | 1174.0000 | 208.0000 | 10.5000 | 235041.0000 | -0.2667 | 0.0001 | 0.4529 | -0.1485 | -0.0512 |
| epochs | 15 | 1174.0000 | 208.0000 | 10.5000 | 235041.0000 | -0.2523 | 0.0075 | 0.4284 | -0.1550 | -0.0613 |
| epochs | 40 | 1174.0000 | 208.0000 | 10.5000 | 235041.0000 | -0.2510 | 0.0014 | 0.4263 | -0.1505 | -0.0598 |
| epochs | 5 | 1174.0000 | 208.0000 | 10.5000 | 235041.0000 | -0.2401 | 0.0204 | 0.4078 | -0.1424 | -0.0745 |
| head_width | 128 | 1174.0000 | 208.0000 | 10.5000 | 235041.0000 | -0.2667 | 0.0001 | 0.4529 | -0.1485 | -0.0512 |
| head_width | 32 | 1174.0000 | 208.0000 | 10.5000 | 54945.0000 | -0.2418 | 0.0157 | 0.4107 | -0.1563 | -0.0679 |
| head_width | 512 | 1174.0000 | 208.0000 | 10.5000 | 1324065.0000 | -0.2508 | 0.0077 | 0.4260 | -0.1527 | -0.0643 |
| head_width | 8 | 1174.0000 | 208.0000 | 10.5000 | 15681.0000 | -0.2331 | 0.0004 | 0.3958 | -0.1231 | -0.0319 |
| leave_domain_out_train | -av2 | 379.5000 | 165.0000 | 5.0000 | 235041.0000 | -0.1812 | 0.0411 | 0.3077 | 0.0577 | 0.2057 |
| leave_domain_out_train | -sun_kv1 | 1055.0000 | 118.0000 | 10.0000 | 235041.0000 | -0.1244 | 0.0242 | 0.2113 | 0.4602 | -0.0509 |
| leave_domain_out_train | -sun_kv2 | 1003.0000 | 150.0000 | 9.5000 | 235041.0000 | -0.1960 | 0.0295 | 0.3329 | -0.0428 | -0.0725 |
| leave_domain_out_train | -sun_realsense | 1049.0000 | 193.0000 | 9.0000 | 235041.0000 | -0.2283 | 0.0056 | 0.3877 | -0.1488 | -0.0452 |
| leave_domain_out_train | -sun_xtion | 1131.5000 | 205.0000 | 10.0000 | 235041.0000 | -0.2228 | 0.0143 | 0.3783 | -0.1365 | -0.0664 |
| n_scenes | 0.10#0 | 102.0000 | 21.0000 | 9.0000 | 235041.0000 | -0.1445 | 0.0182 | 0.2454 | -0.0824 | -0.0131 |
| n_scenes | 0.10#1 | 85.0000 | 21.0000 | 9.0000 | 235041.0000 | -0.1603 |  | 0.2722 | -0.0609 | -0.0233 |
| n_scenes | 0.25#0 | 222.5000 | 52.0000 | 10.0000 | 235041.0000 | -0.1428 | 0.0061 | 0.2425 | 0.0169 | -0.0194 |
| n_scenes | 0.25#1 | 303.0000 | 52.0000 | 10.0000 | 235041.0000 | -0.2155 | 0.0041 | 0.3660 | -0.1125 | -0.0613 |
| n_scenes | 0.50#0 | 559.5000 | 104.0000 | 11.0000 | 235041.0000 | -0.2458 | 0.0087 | 0.4174 | -0.1439 | -0.0480 |
| n_scenes | 0.50#1 | 538.0000 | 104.0000 | 10.0000 | 235041.0000 | -0.2066 | 0.0016 | 0.3509 | -0.0394 | -0.0568 |
| n_scenes | 1.00#0 | 1174.0000 | 208.0000 | 10.5000 | 235041.0000 | -0.2667 | 0.0001 | 0.4529 | -0.1485 | -0.0512 |
| train_domains | av2 | 768.0000 | 43.0000 | 6.0000 | 235041.0000 | -0.0234 | 0.0516 | 0.0397 | 0.0901 | -0.0657 |
| train_domains | av2+sun_kv2 | 909.5000 | 101.0000 | 7.0000 | 235041.0000 | -0.1343 | 0.0013 | 0.2281 | 0.0181 | -0.0506 |
| train_domains | av2+sun_kv2+sun_realsense | 1023.5000 | 115.0000 | 8.5000 | 235041.0000 | -0.1134 | 0.0121 | 0.1925 | 0.3197 | -0.0554 |
| train_domains | av2+sun_kv2+sun_realsense+sun_kv1+sun_xtion | 1174.0000 | 208.0000 | 10.5000 | 235041.0000 | -0.2667 | 0.0001 | 0.4529 | -0.1485 | -0.0512 |

- **Data:** relative gain grows with the number of training scene groups (21 → −15.2 %, 52 → −17.9 %, 104 → −22.6 %, 208 → −26.7 %) and has not saturated; it is far more sensitive to the *camera/domain families* present (Argoverse only −2.3 %, + Kinect-v2 −13.4 %, all five −26.7 %; leaving out Kinect v1 from training leaves a worst-domain change of +46 %).
- **Capacity:** insensitive from 16 k to 1.3 M parameters (−23.3 … −26.7 %; the 235 k head is best) → capacity is not the limiter.
- **Steps:** 5 epochs already −24.0 % (convergence is fast; no optimisation failure visible; training curves in `experiments/V604_*/train_curve_*.json`).
- **Crop augmentation:** −17.7 % vs −26.7 % without; synthetic camera views change the geometry statistics' distribution and add no real camera diversity.
- Diagnosis: insufficient *domain/camera diversity* (not capacity, not optimisation) limits generalization; **feature informativeness** is adequate within domains (corr 0.53–0.77); small-model trends are not extrapolated.

Figure: `figures/fig4_scaling.png`.

---

## H. Regional and independent evidence (V604, V605, V615, V616)

- **Regional vs global pooling.** Attention pooling over the 4×6 grid: ViT-B −23.5 %, ViT-L −15.6 %, FoundationGeo −9.9 %; reliability-weighted aggregation: −22.2 / −17.9 / −10.5 %; global pooled MLP: −23.9 / −19.5 / −11.1 % (table G1). **Regional evidence did not beat the global pooled baseline** in scene-disjoint development; ridge on the regional grid was also worse than ridge on pooled tokens (−15.7 vs −19.4 %, ViT-B). Attention weights were not found to concentrate on cell types that would indicate object-size reasoning (not analysed beyond this; no object dimensions were hard-coded).
- **Independent semantic / camera evidence.** The Depth Pro 2 focal estimate is available as an input (E) and did not improve the final result over B alone.
- **Complementary metric predictions** (another foundation's depth), same views and pixels. Table of pairwise complementarity (correlation of oracle log scales, of the median-removed pixel residuals, geometric-mean ensemble AbsRel):

| A | B | n_views | corr_oracle_logscale | corr_pixel_shape_residual | absrel_A | absrel_B | absrel_geo_mean_ensemble | ensemble_vs_best_member | oracle_scalar_A | oracle_scalar_B | oracle_scalar_ensemble |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A.vitb | A.vitl | 581 | 0.6939 | 0.9176 | 0.1337 | 0.1027 | 0.1115 | 0.0857 | 0.0550 | 0.0471 | 0.0492 |
| A.vitb | foundationgeo | 581 | 0.4508 | 0.7701 | 0.1337 | 0.1004 | 0.1052 | 0.0479 | 0.0550 | 0.0453 | 0.0470 |
| A.vitb | depthpro2-l | 581 | 0.0079 | 0.7273 | 0.1337 | 0.1710 | 0.1108 | -0.1709 | 0.0550 | 0.0673 | 0.0532 |
| A.vitl | foundationgeo | 581 | 0.4812 | 0.7762 | 0.1027 | 0.1004 | 0.0909 | -0.0947 | 0.0471 | 0.0453 | 0.0434 |
| A.vitl | depthpro2-l | 581 | 0.0255 | 0.7208 | 0.1027 | 0.1710 | 0.1009 | -0.0176 | 0.0471 | 0.0673 | 0.0505 |
| foundationgeo | depthpro2-l | 581 | 0.0294 | 0.5999 | 0.1004 | 0.1710 | 0.1080 | 0.0756 | 0.0453 | 0.0673 | 0.0484 |

Scale errors of ViT-L and FoundationGeo are only moderately correlated (0.48) so their raw ensemble is 9.5 % better than the best member (0.0909 vs 0.1004). A V6 head on a single model exploits much of the same slack:

| variant | composite_absrel | own_unmodified_base | unmodified_ensemble | corr_with_oracle | rel_vs_unmodified_own | rel_vs_unmodified_other_own | rel_vs_unmodified_ens |
|---|---|---|---|---|---|---|---|
| own+V6head | 0.0827 | 0.1027 | 0.0909 | 0.7247 | -0.1950 | -0.1766 | -0.0905 |
| own+other+V6head | 0.0842 | 0.1027 | 0.0909 | 0.7076 | -0.1799 | -0.1612 | -0.0734 |
| other_own+V6head | 0.0893 | 0.1004 | 0.0909 | 0.5335 | -0.1310 | -0.1112 | -0.0182 |
| ens+V6head | 0.0815 | 0.0909 | 0.0909 | 0.5412 | -0.2067 | -0.1886 | -0.1037 |

The head on the ensemble (0.0815) beats the head on ViT-L alone (0.0827) by 1.5 % and the head on FoundationGeo by 8.7 %; providing the other model's statistics to ViT-L's head made it slightly worse (0.0842). Doubling inference cost for ≤ 1.5 % is **not justified by this evidence**; the unlearned ensemble is a cheap option. Depth Pro 2's scale errors are uncorrelated with the others (0.01–0.03) because of its non-finite/large depths, not because of complementary information.

---

## I. Distributional and uncertainty experiments (V605, V606)

Implemented as specified: Gaussian (μ, σ), categorical over 41 bins with support from **training** targets only (percentiles 0.5–99.5 ± 0.05; the training histogram has entropy ≈ 3.0 nats), attention-pooled categorical, reliability-weighted *mixture* of per-cell categoricals (no independence product). Readouts: mode, median, E[y], log E[e^y], tilted median (AbsRel-optimal scale-only decision = weighted median of e^{y_j} with weights P_j e^{-y_j}; unit-tested against brute force), and a pixel-risk decision that convolves the distribution with the empirical pixel-residual distribution of training pixels.

| foundation | model | composite_absrel | rel_vs_baseline | ci_lo | ci_hi | worst_domain_rel | corr_with_oracle | nll_binned | cal_coverage_50 | cal_coverage_80 |
|---|---|---|---|---|---|---|---|---|---|---|
| A.vitb | prior_hist/tilted_median | 0.1251 | -0.0640 | -0.1188 | -0.0227 | 0.0390 |  | 3.0435 | 0.5009 | 0.8434 |
| A.vitb | det_mlp_GP | 0.1017 | -0.2391 | -0.2906 | -0.1961 | -0.1590 | 0.7675 |  |  |  |
| A.vitb | gauss_GP/mu | 0.1061 | -0.2064 | -0.2769 | -0.1532 | -0.1283 | 0.7326 | 2.5142 | 0.6076 | 0.8761 |
| A.vitb | gauss_GP/tilted_median | 0.1064 | -0.2042 | -0.2671 | -0.1570 | -0.1200 | 0.7309 | 2.5142 | 0.6076 | 0.8761 |
| A.vitb | cat_GP/mean_log | 0.1027 | -0.2320 | -0.2792 | -0.1865 | -0.1250 | 0.7669 | 2.5079 | 0.5542 | 0.8520 |
| A.vitb | cat_GP/tilted_median | 0.1017 | -0.2392 | -0.2810 | -0.1991 | -0.1328 | 0.7734 | 2.5079 | 0.5542 | 0.8520 |
| A.vitb | cat_GP/pixel_risk | 0.1015 | -0.2410 | -0.2810 | -0.1998 | -0.1374 | 0.7744 | 2.5079 | 0.5542 | 0.8520 |
| A.vitb | cat_attn_GR/tilted_median | 0.1055 | -0.2105 | -0.2621 | -0.1683 | -0.1057 | 0.7220 | 2.5412 | 0.5422 | 0.8227 |
| A.vitb | mix_rel_GR/tilted_median | 0.1026 | -0.2326 | -0.2712 | -0.1871 | -0.1446 | 0.7628 | 2.5572 | 0.5731 | 0.8520 |
| A.vitl | prior_hist/tilted_median | 0.0966 | -0.0600 | -0.1101 | -0.0030 | 0.0995 |  | 2.8583 | 0.5267 | 0.8434 |
| A.vitl | det_mlp_GP | 0.0827 | -0.1950 | -0.2635 | -0.1398 | -0.1302 | 0.7247 |  |  |  |
| A.vitl | gauss_GP/mu | 0.0820 | -0.2014 | -0.2659 | -0.1509 | -0.1665 | 0.7206 | 2.4644 | 0.5783 | 0.8382 |
| A.vitl | gauss_GP/tilted_median | 0.0820 | -0.2021 | -0.2621 | -0.1561 | -0.1708 | 0.7161 | 2.4644 | 0.5783 | 0.8382 |
| A.vitl | cat_GP/mean_log | 0.0854 | -0.1686 | -0.2481 | -0.0955 | -0.1182 | 0.6959 | 2.4190 | 0.5353 | 0.7952 |
| A.vitl | cat_GP/tilted_median | 0.0843 | -0.1796 | -0.2558 | -0.1117 | -0.1269 | 0.7101 | 2.4190 | 0.5353 | 0.7952 |
| A.vitl | cat_GP/pixel_risk | 0.0849 | -0.1737 | -0.2534 | -0.1014 | -0.1164 | 0.7082 | 2.4190 | 0.5353 | 0.7952 |
| A.vitl | cat_attn_GR/tilted_median | 0.0868 | -0.1547 | -0.2157 | -0.0977 | -0.1256 | 0.6587 | 2.4903 | 0.5594 | 0.8193 |
| A.vitl | mix_rel_GR/tilted_median | 0.0864 | -0.1590 | -0.2205 | -0.0988 | -0.1166 | 0.6700 | 2.4966 | 0.5473 | 0.8124 |
| foundationgeo | prior_hist/tilted_median | 0.1020 | 0.0159 | -0.0142 | 0.0443 | 0.1186 |  | 3.0122 | 0.4957 | 0.8554 |
| foundationgeo | det_mlp_GP | 0.0893 | -0.1109 | -0.1612 | -0.0693 | -0.0230 | 0.5325 |  |  |  |
| foundationgeo | gauss_GP/mu | 0.0917 | -0.0868 | -0.1663 | -0.0384 | -0.0308 | 0.4958 | 2.8520 | 0.4561 | 0.7418 |
| foundationgeo | gauss_GP/tilted_median | 0.0899 | -0.1045 | -0.1823 | -0.0596 | -0.0291 | 0.5095 | 2.8520 | 0.4561 | 0.7418 |
| foundationgeo | cat_GP/mean_log | 0.0948 | -0.0563 | -0.1504 | -0.0005 | 0.0237 | 0.4490 | 2.8363 | 0.4733 | 0.7590 |
| foundationgeo | cat_GP/tilted_median | 0.0942 | -0.0619 | -0.1549 | -0.0054 | 0.0277 | 0.4532 | 2.8363 | 0.4733 | 0.7590 |
| foundationgeo | cat_GP/pixel_risk | 0.0959 | -0.0453 | -0.1393 | 0.0105 | 0.0544 | 0.4506 | 2.8363 | 0.4733 | 0.7590 |
| foundationgeo | cat_attn_GR/tilted_median | 0.0931 | -0.0725 | -0.1579 | -0.0153 | 0.0439 | 0.4703 | 2.8179 | 0.5232 | 0.8038 |
| foundationgeo | mix_rel_GR/tilted_median | 0.0951 | -0.0534 | -0.1240 | -0.0087 | 0.0945 | 0.4207 | 2.8690 | 0.4974 | 0.7849 |

Bins / prior:

| foundation | K_bins | bin_support | prior_hist_entropy_nats | n_train | n_val | n_dev |
|---|---|---|---|---|---|---|
| A.vitb | 41 | [-0.42934801121225574, 0.4030684968454517] | 3.0485441321281157 | 1129 | 216 | 581 |
| A.vitl | 41 | [-0.43445488130802085, 0.31428350820656237] | 2.861112035529818 | 1129 | 216 | 581 |
| foundationgeo | 41 | [-0.2621555053346668, 0.33402203275262665] | 3.0980415785942848 | 1129 | 216 | 581 |

- The distributions **carry image-conditional information**: binned NLL 2.51 (ViT-B), 2.42 (ViT-L), 2.84 (FoundationGeo) vs 3.04 / 2.86 / 3.01 for the training-marginal histogram, i.e. 0.53 / 0.44 / 0.18 nats of information. They are **not** shown to be multimodal conditionally (we did not test this; pooled-target multimodality across datasets is not evidence).
- Calibration: 50 %/80 % central intervals cover 55 %/85 % (ViT-B), 54 %/80 % (ViT-L), 47 %/76 % (FoundationGeo): approximately calibrated, slightly wide for ViT-B and narrow for FoundationGeo.
- **Decisions:** tilted-median and pixel-risk readouts are the best categorical readouts for ViT-B/ViT-L (0.1017/0.1015 and 0.0843/0.0849) and beat mode/median/mean by 0.4–3 pp, but none beats the deterministic pixel-loss MLP (0.1017 / 0.0827 / 0.0893) except Gaussian-μ on ViT-L (0.0820, within noise). **Distributions add information but no demonstrated decision advantage here.**

### Risk-aware correction (V606)

`D = D0 exp(α ŷ)`:

| foundation | model | composite_absrel | rel_vs_baseline | ci_lo | ci_hi | worst_domain_rel |
|---|---|---|---|---|---|---|
| A.vitb | alpha=0.0/cat_GP_tilted | 0.1337 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| A.vitb | alpha=0.0/det_mlp_GP | 0.1337 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| A.vitb | alpha=0.25/cat_GP_tilted | 0.1217 | -0.0893 | -0.1017 | -0.0803 | -0.0622 |
| A.vitb | alpha=0.25/det_mlp_GP | 0.1216 | -0.0903 | -0.1105 | -0.0797 | -0.0619 |
| A.vitb | alpha=0.5/cat_GP_tilted | 0.1116 | -0.1650 | -0.1881 | -0.1471 | -0.1108 |
| A.vitb | alpha=0.5/det_mlp_GP | 0.1113 | -0.1670 | -0.2026 | -0.1461 | -0.1113 |
| A.vitb | alpha=0.75/cat_GP_tilted | 0.1048 | -0.2161 | -0.2478 | -0.1899 | -0.1413 |
| A.vitb | alpha=0.75/det_mlp_GP | 0.1046 | -0.2177 | -0.2578 | -0.1867 | -0.1445 |
| A.vitb | alpha=1.0/cat_GP_tilted | 0.1017 | -0.2392 | -0.2810 | -0.1991 | -0.1328 |
| A.vitb | alpha=1.0/det_mlp_GP | 0.1017 | -0.2391 | -0.2906 | -0.1961 | -0.1590 |
| A.vitb | conf_abstain(spread<median)/cat_GP_tilted | 0.1293 | -0.0325 | -0.0436 | -0.0231 | 0.0000 |
| A.vitb | spread_shrink 1/(1+(sp/s0)^2)/cat_GP_tilted | 0.1169 | -0.1255 | -0.1444 | -0.1118 | -0.0925 |
| A.vitb | predicted_benefit_gate/cat_GP_tilted | 0.1023 | -0.2346 | -0.2788 | -0.1926 | -0.1340 |
| A.vitl | alpha=0.0/cat_GP_tilted | 0.1027 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| A.vitl | alpha=0.0/det_mlp_GP | 0.1027 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| A.vitl | alpha=0.25/cat_GP_tilted | 0.0940 | -0.0848 | -0.0942 | -0.0740 | -0.0576 |
| A.vitl | alpha=0.25/det_mlp_GP | 0.0935 | -0.0894 | -0.0996 | -0.0787 | -0.0598 |
| A.vitl | alpha=0.5/cat_GP_tilted | 0.0876 | -0.1473 | -0.1684 | -0.1245 | -0.1004 |
| A.vitl | alpha=0.5/det_mlp_GP | 0.0864 | -0.1593 | -0.1821 | -0.1375 | -0.1095 |
| A.vitl | alpha=0.75/cat_GP_tilted | 0.0843 | -0.1790 | -0.2227 | -0.1358 | -0.1234 |
| A.vitl | alpha=0.75/det_mlp_GP | 0.0825 | -0.1964 | -0.2398 | -0.1622 | -0.1441 |
| A.vitl | alpha=1.0/cat_GP_tilted | 0.0843 | -0.1796 | -0.2558 | -0.1117 | -0.1269 |
| A.vitl | alpha=1.0/det_mlp_GP | 0.0827 | -0.1950 | -0.2635 | -0.1398 | -0.1302 |
| A.vitl | conf_abstain(spread<median)/cat_GP_tilted | 0.0977 | -0.0487 | -0.0688 | -0.0315 | 0.0000 |
| A.vitl | spread_shrink 1/(1+(sp/s0)^2)/cat_GP_tilted | 0.0889 | -0.1347 | -0.1511 | -0.1162 | -0.0940 |
| A.vitl | predicted_benefit_gate/cat_GP_tilted | 0.0840 | -0.1825 | -0.2581 | -0.1144 | -0.1456 |
| foundationgeo | alpha=0.0/cat_GP_tilted | 0.1004 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| foundationgeo | alpha=0.0/det_mlp_GP | 0.1004 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| foundationgeo | alpha=0.25/cat_GP_tilted | 0.0966 | -0.0383 | -0.0619 | -0.0225 | -0.0245 |
| foundationgeo | alpha=0.25/det_mlp_GP | 0.0944 | -0.0597 | -0.0879 | -0.0448 | -0.0294 |
| foundationgeo | alpha=0.5/cat_GP_tilted | 0.0941 | -0.0634 | -0.1154 | -0.0319 | -0.0387 |
| foundationgeo | alpha=0.5/det_mlp_GP | 0.0901 | -0.1031 | -0.1615 | -0.0727 | -0.0431 |
| foundationgeo | alpha=0.75/cat_GP_tilted | 0.0933 | -0.0712 | -0.1503 | -0.0257 | -0.0303 |
| foundationgeo | alpha=0.75/det_mlp_GP | 0.0882 | -0.1217 | -0.1976 | -0.0826 | -0.0403 |
| foundationgeo | alpha=1.0/cat_GP_tilted | 0.0942 | -0.0619 | -0.1549 | -0.0054 | 0.0277 |
| foundationgeo | alpha=1.0/det_mlp_GP | 0.0893 | -0.1109 | -0.1612 | -0.0693 | -0.0230 |
| foundationgeo | conf_abstain(spread<median)/cat_GP_tilted | 0.0994 | -0.0107 | -0.0195 | -0.0036 | 0.0000 |
| foundationgeo | spread_shrink 1/(1+(sp/s0)^2)/cat_GP_tilted | 0.0951 | -0.0533 | -0.0888 | -0.0312 | -0.0272 |
| foundationgeo | predicted_benefit_gate/cat_GP_tilted | 0.0943 | -0.0609 | -0.1533 | -0.0046 | 0.0309 |

Risk-coverage (images corrected in order of lowest predictive spread; composite AbsRel):

| coverage | A.vitb | A.vitl | foundationgeo |
|---|---|---|---|
| 0.1000 | 0.1333 | 0.1022 | 0.1003 |
| 0.2000 | 0.1320 | 0.1015 | 0.1002 |
| 0.3000 | 0.1312 | 0.0998 | 0.1001 |
| 0.4000 | 0.1302 | 0.0988 | 0.0999 |
| 0.5000 | 0.1294 | 0.0977 | 0.0997 |
| 0.6000 | 0.1282 | 0.0970 | 0.0991 |
| 0.7000 | 0.1261 | 0.0922 | 0.0987 |
| 0.8000 | 0.1221 | 0.0876 | 0.0987 |
| 0.9000 | 0.1142 | 0.0862 | 0.0949 |
| 1.0000 | 0.1017 | 0.0843 | 0.0942 |

- α = 0 reproduces the foundation exactly; the gain is monotone in α for ViT-B/ViT-L (α = 1 best). For FoundationGeo α = 0.75 is slightly better (−12.2 % vs −11.1 %, inside the CI): a mild shrinkage may help the strongest foundation.
- Confidence-based abstention (apply only when spread < training median) loses most of the gain (ViT-B −3.3 %), spread-calibrated shrinkage −12.6 %, and a learned **predicted-benefit gate** equals "always correct" (−23.5 % vs −23.9 %). The risk-coverage curves are monotone: **uncertainty does not identify images where the correction hurts**, reproducing the V5 finding. No non-degradation guarantee is claimed.
Figure: `figures/fig6_risk.png`.

---

## J. Spatial geometry correction (V609; Gate F)

Gate F condition: the oracle ladder (L4) shows ~18 % headroom beyond the global scalar. Implemented `D = D0 exp(δ + C(u))`, C bilinear over the 4×6 regional grid from per-cell evidence (shared-weight cell head + cell embedding; identity initialisation; tanh bound 0.25; **cell-mean-centred C** so δ is the only global term; no GT mask used at inference; penalty 0.1·λ‖c‖²). Trained with the pixel AbsRel loss on cached lidar/depth pixels (sparse-mask caveat: cells with no GT pixels are unconstrained). "shape change" = AbsRel after the per-image oracle scalar (geometry effect only).

| foundation | model | composite_absrel | rel_vs_baseline | ci_lo | ci_hi | shape_rel_change | mean_abs_pixel_offset | spatial_vs_global_only_seedmean |
|---|---|---|---|---|---|---|---|---|
| A.vitb | global_only/seedmean | 0.1046 | -0.2173 | -0.2621 | -0.1799 | 0.0000 | 0.0000 |  |
| A.vitb | global+spatial/seedmean | 0.1015 | -0.2405 | -0.2891 | -0.1978 | -0.0250 | 0.0142 | [-0.029570519216177704, -0.043268821209290924, -0.013309652353471155] |
| A.vitl | global_only/seedmean | 0.0826 | -0.1955 | -0.2667 | -0.1382 | 0.0000 | 0.0000 |  |
| A.vitl | global+spatial/seedmean | 0.0812 | -0.2093 | -0.2688 | -0.1614 | -0.0178 | 0.0094 | [-0.017202728159553593, -0.03455202462331062, 0.0021205893450255957] |
| foundationgeo | global_only/seedmean | 0.0900 | -0.1036 | -0.1788 | -0.0537 | 0.0000 | 0.0000 |  |
| foundationgeo | global+spatial/seedmean | 0.0894 | -0.1096 | -0.1811 | -0.0530 | -0.0106 | 0.0093 | [-0.006681754050657296, -0.023868823982772337, 0.013805703832343452] |

Spatial offsets of ≈ 0.9–1.4 % (mean absolute pixel offset) yield a shape change of −2.5 % (ViT-B), −1.8 % (ViT-L, CI includes 0), −1.1 % (FoundationGeo), and a composite gain beyond the matched global-only head of −3.0 % [−4.3, −1.3] for ViT-B and not significant for the others. Boundary, normal, invalid-prediction and aligned-ratio evaluations on full maps were not run (pixel-sample evaluation only); the offsets are small enough that boundary damage is unlikely but this is **unmeasured**. Conclusion: with the present data the learnable fraction of the spatial oracle headroom is ~1–3 %; **no expensive decoder fine-tuning is justified**. Fine-tuning control (V611): training the foundation's own metric-scale head (MLP on the class token; 1.18 M / 2.10 M parameters; geometry preserved by construction, class-token cache verified to 1e-4) with the same loss:

| foundation | model | composite_absrel | rel_vs_baseline | ci | worst_domain_rel | trainable_params |
|---|---|---|---|---|---|---|
| A.vitb | ft_scale_head/seed0 | 0.1110 | -0.1693 | [-0.16925946520927215, -0.22657788208088772, -0.115828584441724] | -0.0401 | 1181953 |
| A.vitb | ft_scale_head/seed1 | 0.1103 | -0.1748 | [-0.174836193747961, -0.22941284334297476, -0.1256101904997747] | -0.0453 | 1181953 |
| A.vitb | ft_scale_head/seed2 | 0.1091 | -0.1841 | [-0.18411965614464865, -0.23391942894386042, -0.13660104976909693] | -0.0729 | 1181953 |
| A.vitl | ft_scale_head/seed0 | 0.0879 | -0.1447 | [-0.1446817486671893, -0.2136226575088744, -0.07752150385551604] | -0.0832 | 2100225 |
| A.vitl | ft_scale_head/seed1 | 0.0882 | -0.1410 | [-0.14103386462817114, -0.207415243755006, -0.07257707308585912] | -0.0870 | 2100225 |
| A.vitl | ft_scale_head/seed2 | 0.0877 | -0.1465 | [-0.14649910885394046, -0.2229007692263429, -0.06870386103866484] | -0.1122 | 2100225 |

— worse than the frozen auxiliary head with geometry statistics (−17 to −18 % vs −24 % for ViT-B; −14 to −15 % vs −19.5 % for ViT-L). Selective fine-tuning was not escalated further (no scientific reason emerged).

---

## K. Comparison of V6 prototypes with their foundations and competitors

Dev originals, unknown camera, composite raw AbsRel (the matched, MPS, FP32, short-384 protocol). Competitor values are the **unmodified** foundations on the same views (table B2). "V6" = frozen foundation + MLP scale head (3 seeds), optionally with the B_pooled camera estimate.

| System | Dev composite AbsRel | vs own foundation | vs best unmodified (FoundationGeo 0.1004) |
|---|---|---|---|
| Depth Pro 2 L (unmodified) | 0.1710 | — | +70 % |
| MoGe-2 ViT-B (unmodified) | 0.1337 | — | +33 % |
| MoGe-2 ViT-L (unmodified) | 0.1027 | — | +2.3 % |
| FoundationGeo-1.1 (unmodified) | 0.1004 | — | 0 (best unmodified) |
| Unlearned ensemble ViT-L + FoundationGeo | 0.0909 | −9.5 % vs best member | −9.5 % |
| **V6 / ViT-B** | 0.1017 | −23.9 % | +1.3 % |
| **V6 / ViT-L** | 0.0827 | −19.5 % | −17.6 % |
| V6 / ViT-L + camera B | 0.0804 | −21.7 % | −19.9 % |
| **V6 / FoundationGeo** | 0.0893 | −11.1 % | −11.1 % |
| V6 / FoundationGeo + camera B | 0.0864 | −14.0 % | −13.9 % |
| V6 on ViT-L + FoundationGeo ensemble | 0.0815 | −10.4 % vs unmodified ensemble | −18.8 % |
| Oracle: best scalar (FoundationGeo) | 0.0453 | — | −54.9 % |
| Oracle: scale+shift / 4×4 spatial (held-out blocks) | 0.0401 / 0.0374 | — | — |

Scale-predictor diagnostics for the three prototypes (corr with oracle, residual log-scale RMSE, sign agreement, correction amplitude, fraction of images improved, worst domain, oracle fraction recovered) are in table G1. Known-camera: G5. Confirmation gate: G3.

Statistical status: the improvement of V6 over its own foundation is established with scene-clustered CIs excluding zero for all three foundations (dev) and reproduced on confirm. **Non-inferiority/superiority to the best frontier model is not established**: V6/ViT-L vs unmodified FoundationGeo (−17.6 %) compares a learned in-domain calibration with an unmodified model; the unmodified models were not given the same domain calibration. A fair test would apply the V6 head to FoundationGeo (−11.1 %, which is the matched comparison) — then V6/FoundationGeo vs V6/ViT-L favours ViT-L (0.0827 vs 0.0893, CI not computed). Historical V5 models on this cohort were not re-run (no local-correction weights exist; the exposed-cohort V5 results are in the V5 report).

---

## L. Hypotheses: succeeded, failed, unresolved

| Hypothesis | Status | Evidence |
|---|---|---|
| Image-level scale error is predictable from deployable evidence | **Supported in-domain**, unresolved across domains | G1, G3 vs G4 |
| A V6 head beats constant, domain-prior and ridge calibration | **Supported** | G1 |
| Gain ≥ 10 % without a domain regression (dev) | **Supported** (worst domain −2.4 … −15.9 %) | G1, G3 |
| Gain transfers across camera families / unseen domains | **Not supported / negative** | G4, G6 |
| Gain persists on a stronger foundation | **Partly** (attenuates: −23.9 → −19.5 → −11.1 %) | G1 |
| Regional spatial evidence beats global pooled evidence | **Failed** | G1, H |
| Reliability-weighted regional aggregation helps | **Failed** (≈ pooled) | G1, H |
| Learned camera (focal) estimation helps depth | **Weakly supported** (+0.3…+2.9 pp after the scale head; larger without it) but largely domain recognition | F, G2 |
| Independent pretrained focal estimator (Depth Pro 2) adds value | **Failed** | F |
| Synthetic crop-zoom augmentation helps scale prediction | **Failed** (−17.7 vs −26.7 %) | G6 |
| Distributional head improves decisions | **Not supported** (information yes, decisions no) | I |
| Uncertainty-based abstention / gating helps | **Failed** | I |
| Spatial residual field helps beyond global scale | **Marginal** (≤ 3 %) | J |
| Selective fine-tuning of the foundation scale head beats frozen head | **Failed** | J |
| Complementary foundation helps | **Raw ensemble yes (−9.5 %)**, learned complement no | H |
| Constrained solver improves accuracy | **No difference** on healthy data; fixes the synthetic failure | E |
| Feature informativeness / capacity limit the head | **Rejected as limiters**; domain/camera diversity limits | G6 |
| Foundation size effect on oracle recovery | oracle-scalar fraction recovered 0.41 / 0.36 / 0.20 | G1 |

---

## M. Recommended architecture (exact equations and source files)

**V6-Scale (recommended prototype).** Frozen foundation F ∈ {FoundationGeo-1.1 (primary), MoGe-2 ViT-L (co-fallback)}.
1. Network pass at short side 384 (tokens: FoundationGeo 1,378, MoGe-2 1,800) → point map `P`, mask `m`, metric scale `s` (scalar, or per-pixel field `S(u)` for FoundationGeo), encoder tokens.
2. Geometry (`foundations.solve`, LM or constrained): `(f, t)`; `z(u) = P_z(u) + t`; `D0(u) = z(u) s` (FoundationGeo: `z(u) S(u)`). Known camera: `f` from `fx` of the intrinsics.
3. Deployable inputs: `x = [log f, log f − log f_solver, log s_med, known, log(W/H), t, valid fraction, mean mask, non-positive-z fraction, mean and SD of log D0, q05,q25,q50,q75,q95 of log D0]` (16-d), `p = [class token, mean patch token]` (fp16-rounded).
4. `ŷ = clip( (1/3) Σ_k g_k(standardise(x), standardise(p)), y_lo, y_hi )`, `g_k` = LayerNorm/Linear/GELU towers (geometry, visual, 128 hidden, dropout 0.2) → MLP → scalar (identity-initialised).
5. `D(u) = D0(u) exp(α ŷ)`, α = 1 (0.75 optional for the strongest foundation), α = 0 reproduces F.
Loss (training only): `L = mean_v mean_u |D0 e^{ŷ} − g| / g + 0.1 |ŷ − y*|`, `y* = log` weighted median of `g/D0` with weights `D0/g`. The optional camera module (ridge on pooled tokens predicting `log f`) and the 4×6 regional offsets are *not* part of the recommended minimal architecture (camera: ≤ 3 pp; offsets ≤ 3 %); they are recorded as optional extensions.

Source files: `depthModelMax/v6/{foundations,cache,cachedata,scale,dist,heads,oracle,pipeline,data,campaign,remotezip,compat,moge_loader}.py`; experiments `src/v60*_*.py`–`v616_*.py` (campaign directory); tests `depthModelMax/v6/tests/` (33). Committed locally as `f78008a` (not pushed); `code_identity()` of V5 is unchanged (`901f997b…`; V6 files are outside it, so the V6 source identity is the git commit). Retained prototype checkpoints (heads for U and K regimes, 3 seeds each, weights-only `torch.save`):

| foundation | sha256_head_checkpoint | bytes | head_params | foundation_params | foundation_sha256 | wrapper_vs_cache_max_abs_diff(log scale) |
|---|---|---|---|---|---|---|
| A.vitb | 96198e1575eab96a21e51d22274f3925deec3c3cff2528ef92ea91d78fa0ec8f | 5719411 | 235041 | 104743592 | 16b8110e86d5dc5a... | 0.0000 |
| A.vitl | 859069d263bf8cc9a0fc28142dd10f0027ee0b686749a8f3bad352b71841c679 | 7335283 | 301601 | 330901544 | 280741fd09bc3f40... | 0.0000 |
| foundationgeo | 1fe904a32d61c9344e60f10646d81f42a448f0c983527fb9f669814c511b2173 | 7335893 | 301601 | 312997735 | 029f04f3afeafc22... | 0.0002 |

---

## N. Proposed GPU training configuration, and the authorisation gates

**Gate assessment (RULES §18.G):**

| # | Gate | Result |
|---|---|---|
| 1 | Mechanism learns meaningful metric/camera information | **Met** (corr with oracle 0.53–0.77 dev, 0.62–0.81 confirm) |
| 2 | Beats constant / deterministic calibration controls | **Met** (G1, CI vs constant excludes 0 for all three) |
| 3 | Persists across independent development scenes | **Met** (dev and one-shot confirm, scene-disjoint) |
| 4 | Transfers between small and larger foundations | **Partly met**: persists on ViT-B/ViT-L/FoundationGeo but attenuates; oracle fraction 0.41 → 0.36 → 0.20 |
| 5 | Relative geometry preserved | **Met** (scale head leaves aligned geometry unchanged by construction; offsets change shape by −1…−2.5 %) |
| 6 | No concealed domain regression | **Met in-distribution; not met out-of-distribution** (G4: up to +35 %) |
| 7 | Stable across seeds | **Met** (SD 0.6–1.5 pp) |
| 8 | Headroom to compete with frontier | **Oracle headroom yes (0.0453 / 0.0374); learnable headroom beyond in-domain calibration unproven** |

**Recommendation: do not launch a major GPU training run now.** The binding constraint is camera/domain diversity, which cannot be fixed by compute. What is required first (CPU-/laptop-scale or small cloud jobs; **no paid compute was used or authorised**): (a) ≥ 20 physical camera families including wide-angle, fisheye-corrected and telephoto, each with ≥ 30 independent scenes (candidate sources: more Argoverse/nuScenes/Waymo-type rigs after licence checks, ScanNet++/ARKitScenes with their intrinsics assets, Matterport-style rigs, TUM RGB-D, smartphone LiDAR sets); (b) pre-registered leave-one-camera-family-out evaluation (the G4 protocol) with a gate "improves ≥ 70 % of held-out families and none by > +5 %"; (c) repeat on a locked-final partition only once.

**If (a)–(b) pass, the proposed scaling configuration** (estimates, not measurements, unless marked):
- Foundation: FoundationGeo-1.1 frozen (fallback ViT-L). Trainable: scale head (≈ 0.30 M parameters: *measured* 301,601 for 1,024-d tokens; ViT-B 235,041). Frozen: everything else (313 M / 331 M parameters).
- Data: ≥ 50 k views from ≥ 20 camera families (≥ 2,500 views and ≥ 100 scenes per family), partitions by scene and camera family, ≥ 2 held-out families.
- Objective: pixel AbsRel + 0.1·|ŷ − y*| (+ optional Gaussian/categorical NLL, which adds calibration but not accuracy). AdamW lr 2e-3, wd 1e-2, cosine, ≤ 120 epochs, batch 64 views, early stopping patience 20 on held-out *groups*, clip to the 0.5–99.5 train-target percentiles; 3–5 seeds.
- Compute: head training is CPU-minutes (measured ≈ 10 s per seed at 1.2 k views; scales roughly linearly). The dominant cost is feature extraction: *measured* 0.55 s/view network time (FoundationGeo, MPS FP32, 384 short side) plus ≈ 0.04 s for the 7 solves → 50 k views ≈ 8 h on this laptop; on one datacentre GPU in FP16 an *estimated* 5–10× faster ≈ 1–2 h; at an *assumed* $1–2/GPU-h ≈ $2–5. Memory: *measured* in the V601 process with four models resident: RSS ≈ 3.1 GB and MPS allocation ≈ 4.5 GB at batch 1 (FP32); no gradient memory for the foundation because it is frozen.
- Checkpointing: per-seed head `.pt` (5–7 MB) + standardiser statistics + SHA-256; features cached incrementally per view (resumable, already implemented in `v602_cache.py`).
- Evaluation schedule: group-held-out validation every epoch; held-out-family gate every 10 k views added; confirmation once.
- Early termination: stop if held-out-family composite worsens for two consecutive increments or any family regresses > 5 %.
- Risks: domain-calibration shortcut (G4), pretraining overlap unknown, sparse lidar GT, label noise in SUN RGB-D, Kinect depth range limits (> 10 m dropped), diminishing returns on stronger foundations (−11 % for FoundationGeo).

---

## O. Remaining gap to frontier accuracy

- Best unmodified model on the new dev cohort (FoundationGeo-1.1): raw 0.1004 (unknown) / 0.0902 (known). Best V6 prototype: 0.0804 (ViT-L + camera B) and 0.0827 (ViT-L), 0.0864–0.0893 (FoundationGeo); confirm: 0.0886 (ViT-L), 0.0901 (FoundationGeo).
- Remaining distance to the **scalar oracle** is large: 0.0827 → 0.0471 (ViT-L), 0.0893 → 0.0453 (FoundationGeo): the heads recover 36 % / 20 % of that headroom; the spatial oracle floor is 0.0390 / 0.0374.
- Not measured: MoGe-3 (refiner unsupported on macOS), DA3 Metric, UniDepth, native-resolution results on the new cohort, boundary/normal metrics for the V6 outputs. **No state-of-the-art claim is made**; the cohorts are small, the dev domains were seen in training, and pretraining exposure is unknown.

---

## P. Limitations, blockers, source changes, storage accounting

**Limitations (all material).** (1) Only 2 datasets / 13 camera ids; real FOV 47–69°; the headline numbers are in-domain calibration (G4). (2) SUN RGB-D groups are a proxy; Kinect-class depth; some domains have 3–5 dev scene groups (wide CIs). (3) Argoverse depth is sparse lidar (≈ 2 % of pixels) with a parallax filter; AbsRel is estimated on ≤ 2,048 sampled pixels per view (≈ 1 % noise); full-map metrics (SqRel, RMSE, boundary, normals, invalid-prediction rate) were **not** computed for the V6 outputs (they leave geometry unchanged for the scale heads; the invalid-pixel rate is unchanged by construction, measured at 0.00–0.03 % for the foundations on the exposed cohort). (4) The training recipe (no crop augmentation) was chosen after seeing that augmentation hurt on dev; the confirm gate was run once afterwards. (5) Camera estimators for ViT-L/FoundationGeo were trained on originals only (no synthetic crops). (6) 3 seeds, one train/validation split. (7) The exposed cohort ladder and the V5 composites use different domains than the new cohort; absolute numbers are not comparable across cohorts. (8) Depth Pro 2 native uses a 1 MP cap; Depth Pro 2 and FoundationGeo needed third-party source patches (listed). (9) MPS FP32 vs historical CUDA FP16; latency is not compared with Lambda numbers. (10) V5 local-correction/winner weights do not exist, so V5 models were not re-benchmarked on the new cohort.

**Blockers.** MoGe-3 refiner (Triton/FlexGEMM) and DA3 dependencies on Python 3.9/macOS; ARKitScenes intrinsics; no additional real camera families obtainable without registration; no web search tool (frontier survey via official APIs only). A first V611 run on ViT-L failed (export path is a directory); fixed and re-run (log retained). The V601 native run was reduced to 100 images (compute).

**Source changes.** New: `depthModelMax/v6/` (commit `f78008a`, local only). Campaign scripts under `src/`. Third-party clones patched in scratch only (not in the repo). Shared environment: unchanged (timm 1.0.30 installed with `--target` into the campaign scratch). V2–V5 sources and archived evidence: untouched.

**Storage accounting** (`download_ledger.json`): cumulative downloaded counted against the 30 GB limit, including the 2,437,784,663 B carried over from V5:

| what | bytes | license | cleanup |
|---|---|---|---|
| FoundationGeo source clone (git --depth 1) | 13117105 | see repo | pending |
| ml-depth-pro-2 source clone (git --depth 1) | 11810476 | see repo | pending |
| Depth-Anything-3 source clone (git --depth 1) | 48775057 | see repo | pending |
| FoundationGeo-1.1.pt | 1252454886 | MIT | pending |
| timm 1.0.30 wheel (pip --target campaign pylibs, --no-deps) | 2700000 | Apache-2.0 | pending |
| DepthPro2-L.safetensors | 1335873268 | Apple AMLR (research use only) | pending |
| DepthPro2-L.config.json | 318 | Apple AMLR (research use only) | pending |
| DepthPro2-focal.safetensors | 93840880 | Apple AMLR (research use only) | pending |
| SUNRGBD.zip central directory only (HTTP Range) | 66936733 | SUN RGB-D: research use (Song, Lichtenberg, Xiao CVPR 2015); see site | retain index |
| Argoverse 2 sensor: selected files (calibration, poses, lidar sweeps, camera JPEGs) | 19338684 | CC BY-NC-SA 4.0 (non-commercial research) | processed samples retained in scratch until campaign close; raw downloads were in memory only |
| SUNRGBD.zip central directory again (adds header offsets) | 66936733 | SUN RGB-D research use | retain index |
| SUN RGB-D selected members (image, depth, intrinsics, scene) via HTTP Range | 135255890 | SUN RGB-D research use (Song et al. CVPR 2015); NYUdata subset excluded | retain until campaign close |
| Argoverse 2 sensor: selected files (calibration, poses, lidar sweeps, camera JPEGs) | 689139620 | CC BY-NC-SA 4.0 (non-commercial research) | processed samples retained in scratch until campaign close; raw downloads were in memory only |
| Argoverse 2 sensor: selected files (calibration, poses, lidar sweeps, camera JPEGs) | 0 | CC BY-NC-SA 4.0 (non-commercial research) | processed samples retained in scratch until campaign close; raw downloads were in memory only |
| Argoverse 2 sensor: selected files (calibration, poses, lidar sweeps, camera JPEGs) | 36258979 | CC BY-NC-SA 4.0 (non-commercial research) | processed samples retained in scratch until campaign close; raw downloads were in memory only |
| SUN RGB-D selected members (image, depth, intrinsics, scene) via HTTP Range | 60570570 | SUN RGB-D research use (Song et al. CVPR 2015); NYUdata subset excluded | retain until campaign close |

Carried over from V5: 2,437,784,663 B. Total counted: 6,270,793,862 B of 30,000,000,000 B.

Peak scratch footprint of this campaign ≈ 4.3 GB (weights 2.5 GB, features 1.1 GB, data 0.63 GB, sources 0.07 GB); far below the 25 GB target. Cleanup (see CURRENT_STATE.md): disposable Depth Pro 2 weights/focal estimator, the unused DA3 clone and the timm wheel directory were removed at closeout (1,499,823,594 B freed; scratch now 3.08 GB) after verifying that their experimental records are saved (re-running Depth Pro 2 therefore needs a new, ledger-counted download); FoundationGeo weights/source, the cache (1.1 GB) and the data (0.63 GB) are *retained deliberately* for reproduction and the next campaign.

---

## Appendix: file map

`results.csv` (machine-readable master table), `events.jsonl`, `download_ledger.json`, `experiments/V601…V616`, `report_tables/*.md`, `figures/*.png|csv`, `checkpoints/` (+ `checkpoints_manifest.json`), `manifests/` (cohort, audits, patches), `logs/`, `session_reports/`, `RESEARCH_JOURNAL.md`, `CURRENT_STATE.md`, `NEXT_EXPERIMENTS.md`.
