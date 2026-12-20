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

@@t1_exposed_ladder@@

Per-domain raw AbsRel:

@@t1b_exposed_per_domain_raw@@

Other metrics (SqRel, RMSE, MAE, δ1, median log-scale):

@@t1c_exposed_other_metrics@@

Scene-cluster paired bootstrap vs MoGe-2 ViT-L (relative change of the composite; + is worse):

@@t2_exposed_paired@@

Reading: A.vitl reproduces the V5 numbers exactly (0.1186 / 0.1000 / 0.0454 / 0.0417). FoundationGeo is statistically indistinguishable from ViT-L in raw error (CI includes 0) but is 7.4 % worse in best-scalar error (CI [+1.0, +17.4]) on this cohort. Depth Pro 2 is clearly worse here; its focal estimator is low-biased and its aligned error is 25 % higher. Per-domain winners differ (FoundationGeo best on KITTI and DIODE-indoor unknown, ViT-L best on NYU / ETH3D / DIODE-outdoor). A different aggregation (e.g. image-weighted) could change the order; none of this is a ranking claim.

**New dev cohort (581 original views, 5 domains), matched protocol, pixel samples** — the cohort never used by the project before (V607; confirm/final untouched):

@@t4_newcohort_ladder@@

@@t4b_newcohort_per_domain@@

On the new data FoundationGeo is slightly ahead in raw and aligned error (0.1004 vs 0.1027 raw, 0.0490 vs 0.0511 aligned, unknown camera); Depth Pro 2 has large scale-outlier errors (SD of the oracle log scale 0.52 vs 0.07–0.11 for the others, presumably because of very large or non-finite depths; the cause was not isolated). Pretraining overlap is unknown, so this is *not* evidence of generalization for any foundation.

### B3. Native recommended configuration (feasible subset)

Native = original image resolution; MoGe-2 ViT-L 3,600 tokens, ViT-B 1,800, FoundationGeo 2,500 tokens (its `resolution_level` 9), Depth Pro 2 at full resolution capped at 1 MP (memory on this machine). Run on the first 20 images of each exposed domain (100 images), compared with the matched protocol on the same 100 images:

@@t1d_native_vs_matched@@

Reading (100 images, exposed cohort, diagnostic): native resolution changes the raw composite by at most +1 % for MoGe-2 / FoundationGeo (ViT-L 0.1253→0.1265, FoundationGeo 0.1268→0.1245, ViT-B 0.1470→0.1483, unknown camera) while costing 1.6–2.5× more time (ViT-L 0.85→2.15 s/image); only Depth Pro 2 benefits noticeably (unknown 0.1939→0.1714, known 0.1277→0.1216), consistent with a native-resolution design. The matched comparison is therefore not materially disadvantaging any model except Depth Pro 2, whose ranking on the matched protocol (worst) would remain last at native (0.1714 vs 0.1245–0.1483). Native results are available only for this subset and only on the exposed cohort.

---

## C. Foundation selection and the complete oracle ladder

**Ladder definition** (`depthModelMax/v6/oracle.py`, 8 unit tests): L0 raw; L1 best positive scale `s* = weighted median of g/p, weights p/g`; L2 scale+shift `s(p+t)` with `p+t>0` (1-D search over t, exact inner weighted median); L3 inverse-depth affine `1/D = a/p + b`, a>0, positive depth; L4 4×4 bilinear log-field fitted (ridge on first differences) on **support** pixels of a checkerboard of 6×6 blocks and scored on **disjoint evaluation** blocks, compared with the global scale fitted and scored the same way (columns `sp_global`, `sp_spatial`). Known-camera = true intrinsics.

Dev-cohort ladder (table B2, new cohort) in numbers: the L1→L2→L4 steps are 0.0453→0.0401→0.0374 (FoundationGeo), 0.0471→0.0408→0.0390 (ViT-L). Global scale removes most of the raw error (FoundationGeo 55 %, ViT-L 54 %, ViT-B 59 %); shift and low-resolution spatial structure are worth a further ~12 % and ~18 % of the scalar-oracle error (control-vs-spatial on held-out blocks), i.e. global scale is **sufficient for a first-order gain but not for the oracle floor**.

**R metric, `R = (E0 − Ef)/(E0 − Eo)`** (E0 = baseline X, Ef = competitor's unmodified raw, Eo = best scalar of X, all composites on dev, unknown camera):

@@t5_R_metric@@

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

@@t13_dataset_inline@@

Honest assessment against the targets: ≥ 100 independent training scenes **met** (50 AV2 logs + 194 SUN proxy groups, with the proxy caveat); 1,000–3,000 images **met** (2,240 views; 1,174 train originals); **≥ 20 camera/intrinsic settings NOT met**: 13 physical camera ids (8 Argoverse camera slots, 4 SUN sensors + 1 minor RealSense variant); 85 *effective* intrinsics but those are Argoverse per-log recalibrations (fx within ~2 %); the real field of view spans 47°–69° only (no wide-angle, fisheye or telephoto). Physical identity vs lens settings vs effective intrinsics vs synthetic transformations are kept separate: the only synthetic transformation is the random crop-zoom (`data.crop_view`, intrinsics updated with `crop_K`; cropped scene depth unchanged; each crop stays in its source partition) and it did not help the scale head (§G).

Partition rule (`data.bucket`, fixed before fitting): SHA-256 of dataset+group mod 100 → train < 60 ≤ dev < 80 ≤ confirm < 90 ≤ final. Result: 244 / 81 / 42 groups (train/dev/confirm); `final` (~10 % of groups) was never fetched, cached or evaluated. Audit (`manifests/audit_v6_cohort.json`, `src/b03_audit.py`): zero group overlap between partitions, `selection.check_disjoint` passes, 0 exact-duplicate images; frame adjacency: Argoverse sweeps ≥ 3 s apart within one log (one partition); SUN RGB-D groups are a proxy (capture session by date-hour; b3do images are single-image groups, true scene identity unknown). Held-out cameras: Argoverse rear-left/right (144 views, dev and confirm only, never in training).

Pretraining exposure: Argoverse 2 and SUN RGB-D are new to the project; whether MoGe-2, FoundationGeo or Depth Pro 2 saw them is **unknown** (SUN RGB-D is a common training/evaluation set).

---

## E. Constrained solver (geometry adapter) and regression results

`depthModelMax/v6/foundations.py::solve(points, mask, focal, solver='lm'|'robust')` exposes MoGe's LM solver and the V5 feasibility-constrained solver as an explicit option for every foundation (`Foundation.metric(..., solver=)`); `known K` supplies the focal through `focal_from_K`. Log-focal handling: the head/camera code works in `log f` (MoGe convention) with finite bounds from the cache grid (|Δlog f| ≤ 0.3).

Tests (`tests/test_solver_wrapper.py`, 14 pass): exact recovery of (f, t) on three scenes × three (f, t) pairs for both solvers (|Δf/f| < 2 %, |Δt| < 0.02, LM–robust agreement), known-focal branch, large positive shift (robust feasible and accurate), positivity of z+t under 3 % noise, fronto-parallel degenerate scene (no crash), empty mask (no crash). Real data parity on 1,200 (model, image, camera) cases of the exposed cohort:

@@t3_solver@@

No failures for either solver on any real image; the constrained solver changes AbsRel by ≤ 1.2e-3 (max), i.e. it is a parity alternative, **not an accuracy improvement** on healthy data. The synthetic LM failure (large positive shift) is documented in V5 and covered by the test above.

---

## F. Camera estimation experiments (V603, V608)

Target `y = log f_true` (MoGe focal convention, fed grid). Estimators: **A** foundation geometric solver; **B** ridge on frozen pooled tokens (class + mean patch); **C** ridge on the 4×6 regional token grid; **D** Depth Pro 2 focal estimator (independent, pretrained on other data); **E** combinations; **F** true camera. Training views: train bucket originals (+ synthetic crop-zoom views for ViT-B only); grouped 5-fold CV for ridge strength; evaluation on dev. "absrel_raw" is the raw AbsRel of the base depth recomposed for the estimated focal (linear interpolation of the 5-point log-focal grid, ±0.3, checked: grid/solver mismatch ≤ 1 %); "after_oracle_scale" removes the scale effect (geometry effect of the camera).

@@t6_camera@@

Leave-one-dataset-out camera transfer (ridge, train on one dataset, test on the other's dev originals):

@@t6b_camera_lodo@@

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

@@t7_scale_U@@

Per-seed MLP(G+P) relative change: ViT-B −22.0 / −23.3 / −23.2 %, ViT-L −19.0 / −18.1 / −18.8 %, FoundationGeo −8.8 / −11.7 / −9.8 % (seed SD 0.6–1.5 pp). Per-domain gains: `figures/fig2_domain_gains.png`; predicted-vs-oracle scatter `figures/fig3_pred_vs_oracle.png`.

Observations. (i) MLP(G+P) beats ridge(G+P) (−23.9 vs −19.4 % for ViT-B) and ridge(G) alone gives only −1.6 % (FoundationGeo) and −5.4 % (ViT-L), not significant — a neural head with visual tokens is justified, but modestly over ridge(G+P). (ii) Visual tokens add to geometry statistics (preliminary run `V604pre`, ViT-B, MLP on G alone, 3-seed mean: −20.1 % vs −23.9 % with tokens). (iii) The correction is not just a prior: constant −6 %, domain mean −8 % / −5.5 % / +4 %. (iv) The head's correlation with the oracle is 0.53–0.77 on dev (0.62–0.81 on confirm), sign agreement 71–89 %, and the head improves 58–79 % of images; compare V5: correlation −0.06 / −0.10 on the exposed cohort.

### G2. Camera-aware pipeline (camera estimator → corrected base depth → scale head), dev originals

`composite_unknown_baseline` is the foundation as shipped; `rel_vs_unknown_baseline` is the change of the final composite. Camera estimates for train views are out-of-fold. `heldout_camera_rel` is the relative change on the 96 held-out Argoverse rear-camera dev views.

@@t8_pipeline@@

### G3. One-shot confirmation gate (V612; train bucket only → confirm bucket; never used for ranking or tuning)

@@t12_confirm_gate@@

### G4. Leave-one-domain-out transfer of the V6 head (V613; 2 seeds, MLP G+P; `rel_vs_baseline` negative = improvement, `rel_constant_vs_baseline` = the train-constant on the same units)

@@t17_lodo_nn@@

The unknown-camera head improves 4/6, 1/6, 2/6 of the held-out units (ViT-B, ViT-L, FoundationGeo) and the known-camera head 1/6, 3/6, 2/6; gains and losses reach ±10–35 %. Units with 3–5 scene groups (RealSense, Xtion) are very noisy. The mean over foundations is close to zero. **Cross-domain transfer is not established.** Ridge heads were worse (G, Appendix tables `t7b_lodo_*.md`).

### G5. Known-camera regime (K)

@@t7_scale_K@@

With true intrinsics the correctable error is smaller (baseline composites 0.1112 / 0.0951 / 0.0902) and the head gives −13.3 / −13.5 / −7.3 % (3-seed MLP means; the FoundationGeo CI [−15.1, +0.2] includes 0) — the privileged domain prior gives −10.8 / −9.6 / −3.2 %, so a large part of the known-camera gain is domain calibration.

### G6. Learning / scaling diagnostics (V610, ViT-B, MLP G+P, 2 seeds per level)

@@t11_scaling@@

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

@@t15_complementarity@@

Scale errors of ViT-L and FoundationGeo are only moderately correlated (0.48) so their raw ensemble is 9.5 % better than the best member (0.0909 vs 0.1004). A V6 head on a single model exploits much of the same slack:

@@t16_complement_head@@

The head on the ensemble (0.0815) beats the head on ViT-L alone (0.0827) by 1.5 % and the head on FoundationGeo by 8.7 %; providing the other model's statistics to ViT-L's head made it slightly worse (0.0842). Doubling inference cost for ≤ 1.5 % is **not justified by this evidence**; the unlearned ensemble is a cheap option. Depth Pro 2's scale errors are uncorrelated with the others (0.01–0.03) because of its non-finite/large depths, not because of complementary information.

---

## I. Distributional and uncertainty experiments (V605, V606)

Implemented as specified: Gaussian (μ, σ), categorical over 41 bins with support from **training** targets only (percentiles 0.5–99.5 ± 0.05; the training histogram has entropy ≈ 3.0 nats), attention-pooled categorical, reliability-weighted *mixture* of per-cell categoricals (no independence product). Readouts: mode, median, E[y], log E[e^y], tilted median (AbsRel-optimal scale-only decision = weighted median of e^{y_j} with weights P_j e^{-y_j}; unit-tested against brute force), and a pixel-risk decision that convolves the distribution with the empirical pixel-residual distribution of training pixels.

@@t9_distribution@@

Bins / prior:

@@t9d_bins@@

- The distributions **carry image-conditional information**: binned NLL 2.51 (ViT-B), 2.42 (ViT-L), 2.84 (FoundationGeo) vs 3.04 / 2.86 / 3.01 for the training-marginal histogram, i.e. 0.53 / 0.44 / 0.18 nats of information. They are **not** shown to be multimodal conditionally (we did not test this; pooled-target multimodality across datasets is not evidence).
- Calibration: 50 %/80 % central intervals cover 55 %/85 % (ViT-B), 54 %/80 % (ViT-L), 47 %/76 % (FoundationGeo): approximately calibrated, slightly wide for ViT-B and narrow for FoundationGeo.
- **Decisions:** tilted-median and pixel-risk readouts are the best categorical readouts for ViT-B/ViT-L (0.1017/0.1015 and 0.0843/0.0849) and beat mode/median/mean by 0.4–3 pp, but none beats the deterministic pixel-loss MLP (0.1017 / 0.0827 / 0.0893) except Gaussian-μ on ViT-L (0.0820, within noise). **Distributions add information but no demonstrated decision advantage here.**

### Risk-aware correction (V606)

`D = D0 exp(α ŷ)`:

@@t9b_risk@@

Risk-coverage (images corrected in order of lowest predictive spread; composite AbsRel):

@@t9c_risk_coverage@@

- α = 0 reproduces the foundation exactly; the gain is monotone in α for ViT-B/ViT-L (α = 1 best). For FoundationGeo α = 0.75 is slightly better (−12.2 % vs −11.1 %, inside the CI): a mild shrinkage may help the strongest foundation.
- Confidence-based abstention (apply only when spread < training median) loses most of the gain (ViT-B −3.3 %), spread-calibrated shrinkage −12.6 %, and a learned **predicted-benefit gate** equals "always correct" (−23.5 % vs −23.9 %). The risk-coverage curves are monotone: **uncertainty does not identify images where the correction hurts**, reproducing the V5 finding. No non-degradation guarantee is claimed.
Figure: `figures/fig6_risk.png`.

---

## J. Spatial geometry correction (V609; Gate F)

Gate F condition: the oracle ladder (L4) shows ~18 % headroom beyond the global scalar. Implemented `D = D0 exp(δ + C(u))`, C bilinear over the 4×6 regional grid from per-cell evidence (shared-weight cell head + cell embedding; identity initialisation; tanh bound 0.25; **cell-mean-centred C** so δ is the only global term; no GT mask used at inference; penalty 0.1·λ‖c‖²). Trained with the pixel AbsRel loss on cached lidar/depth pixels (sparse-mask caveat: cells with no GT pixels are unconstrained). "shape change" = AbsRel after the per-image oracle scalar (geometry effect only).

@@t10_spatial@@

Spatial offsets of ≈ 0.9–1.4 % (mean absolute pixel offset) yield a shape change of −2.5 % (ViT-B), −1.8 % (ViT-L, CI includes 0), −1.1 % (FoundationGeo), and a composite gain beyond the matched global-only head of −3.0 % [−4.3, −1.3] for ViT-B and not significant for the others. Boundary, normal, invalid-prediction and aligned-ratio evaluations on full maps were not run (pixel-sample evaluation only); the offsets are small enough that boundary damage is unlikely but this is **unmeasured**. Conclusion: with the present data the learnable fraction of the spatial oracle headroom is ~1–3 %; **no expensive decoder fine-tuning is justified**. Fine-tuning control (V611): training the foundation's own metric-scale head (MLP on the class token; 1.18 M / 2.10 M parameters; geometry preserved by construction, class-token cache verified to 1e-4) with the same loss:

@@t10b_finetune@@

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

@@t18_checkpoints@@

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

@@t14_ledger@@

Peak scratch footprint of this campaign ≈ 4.3 GB (weights 2.5 GB, features 1.1 GB, data 0.63 GB, sources 0.07 GB); far below the 25 GB target. Cleanup (see CURRENT_STATE.md): disposable Depth Pro 2 weights/focal estimator, the unused DA3 clone and the timm wheel directory were removed at closeout (1,499,823,594 B freed; scratch now 3.08 GB) after verifying that their experimental records are saved (re-running Depth Pro 2 therefore needs a new, ledger-counted download); FoundationGeo weights/source, the cache (1.1 GB) and the data (0.63 GB) are *retained deliberately* for reproduction and the next campaign.

---

## Appendix: file map

`results.csv` (machine-readable master table), `events.jsonl`, `download_ledger.json`, `experiments/V601…V616`, `report_tables/*.md`, `figures/*.png|csv`, `checkpoints/` (+ `checkpoints_manifest.json`), `manifests/` (cohort, audits, patches), `logs/`, `session_reports/`, `RESEARCH_JOURNAL.md`, `CURRENT_STATE.md`, `NEXT_EXPERIMENTS.md`.
