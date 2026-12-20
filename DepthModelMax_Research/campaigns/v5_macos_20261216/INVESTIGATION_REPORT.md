# DepthModelMax V5 — Investigation Report (campaign `v5_macos_20261216`)

Written 2026-12-16 on an Apple M5 MacBook (32 GiB, MPS, Python 3.9.6, torch 2.8.0). All numbers below are measured in this campaign unless labelled **[historical]**. Every table is rendered from CSV/JSON in `experiments/` and `figures/` (paths in Section K). The cohort is a **diagnostic subset of exposed benchmarks** (40 images × 5 domains): none of it is evidence of generalization, and the exposed sets must not be used for selection in the next campaign.

Conventions: *raw* = metric depth as predicted; *aligned* = per-image median-scaled (oracle diagnostic); *best scalar* = per-image oracle scalar minimizing AbsRel (diagnostic); *unknown* / *known* = intrinsics withheld / supplied; protocol = `common` (short side 384 px), 1,800 tokens, FP32, batch 1 unless stated. Depth is planar z (not Euclidean). "Composite" = geometric mean over the 5 domains of per-domain mean AbsRel. y = oracle log correction = −log(median pred / median gt) (positive: the model under-predicts depth).

---

## A. Executive summary

**What was done.** Local inference for all five available checkpoints (MoGe-2 ViT-L `A.vitl`, MoGe-2 ViT-B, V4-A1, `vitl.scale.s1`, `vitl.decoder.w0411`) now runs on CPU and MPS; a 200-image, 5-domain, scene-stratified diagnostic cohort (NYU, DIODE-indoor, DIODE-outdoor, KITTI, ETH3D) was evaluated with known and unknown intrinsics; scale error was decomposed with controlled interventions; the focal/shift solver was tested on synthetic geometry and real images; loss mathematics, scale predictability, distributional readouts and token sensitivity were measured; a selection module that cannot rank by confirmation was written and tested.

**Most important new findings (numbers in the sections cited).**

1. **The V5 ViT-L adaptations do not change geometry at all; they only change one scalar per image, and they change it in an uninformative way.** Paired over the cohort, `vitl.decoder.w0411` vs `A.vitl`: aligned AbsRel −0.06 % (CI −0.09 % … −0.03 %), i.e. nothing; raw AbsRel +6.5 % (CI +3.5 % … +10.0 %, unknown camera) and +10.0 % (known camera). `vitl.scale.s1` vs `A.vitl`: aligned 0.00 %, raw +1.7 % (CI −0.4 … +4.0 %) unknown, +5.9 % known (§D.2). Swapping components shows the decoder's geometry and metric-scale head are almost identical to the pretrained ones (§D.5).
2. **The learned global correction δ_g carries no information about the true scale error.** Over 200 images δ_g has std 0.020–0.025 (log units) while the oracle correction has std 0.152 and mean +0.089; corr(δ_g, oracle) = −0.06 (scale.s1) and −0.10 (decoder); sign agreement 47 %/46 %; the head moves predictions toward the oracle on only 44 % of images and increases the mean |error| (0.1245 → 0.1283; 0.1322 → 0.1377; |δ_g| never exceeds 0.044 / 0.056). On KITTI δ_g makes 97.5 %–100 % of images worse (§D.4, §D.9). V4-A1's head is more informative (corr +0.14 pooled, +0.48…+0.62 within four domains) but applies +0.216 on ETH3D where the oracle is −0.014 (ETH3D raw AbsRel 0.141 → 0.297).
3. **Baseline MoGe-2 under-predicts depth in all five domains at the common protocol, and image-level scale is 46–81 % of raw error.** `A.vitl`: oracle correction mean +0.089 (NYU +0.032, DIODE-in +0.179, DIODE-out +0.111, KITTI +0.097, ETH3D +0.026). Per-image oracle scalar cuts composite AbsRel 0.1186 → 0.0417 (−65 %); median alignment gives 0.0454. A prior-only correction (domain known!) recovers only 13 % (0.1266 → 0.1100) and a pooled prior 7 % (0.1176); so the remaining error needs *image-level* evidence (§D.8, §D.10).
4. **The focal estimate is the dominant, separable driver of unknown-camera scale error, and the global head is blind to the camera.** Depth log-scale responds to the focal handed to the solver with elasticity 0.74–0.87 (synthetic theory: ≈ z̄/z_pixel ≤ 1; §E.2). The solver's focal is biased low by 19 % (DIODE-indoor) and 11 % (DIODE-outdoor); providing the true K moves A.vitl's mean log-scale error from −0.179 to −0.006 on DIODE-indoor and from −0.111 to −0.023 on DIODE-outdoor, but KITTI keeps −0.080 (a metric-scale-head bias, not a focal bias). Perturbing the camera features fed to the heads (fx ±20 %, cx ±5 % of width) changes δ_g by ≤ 0.002 for the ViT-L heads (≤ 0.006 mean / 0.024 max for A1) — camera conditioning is effectively unused. Each dataset has a single camera, so the solver's within-dataset focal variation (5–11 % sd) is pure estimation noise; it feeds directly into depth scale (≈ 4–9 %), and within each domain the oracle correction y correlates with the estimated focal at r = −0.35 (DIODE-in), −0.55 (DIODE-out), −0.48 (ETH3D), −0.70 (KITTI), −0.72 (NYU) (§D.6, §J).
5. **The geometric solver has a reproducible, mathematically explained failure that matches the historical "negative focal / z ≤ 0" signature, but it does not occur for any local checkpoint on real images.** MoGe's LM solver starts at shift 0 and has no feasibility constraint: on synthetic geometry with large positive affine shift it returns non-finite residual errors or collapses to f ≈ 0.001–0.003 with 896–3,072 pixels at z + t ≤ 0 (success 33 % LM vs 100 % for the constrained solver). A feasibility-constrained 1-D global solver (`depthModelMax/v5/geometry.py`) fixes these cases and reproduces LM to ≤ 1.0e-3 in shift / 7.6e-4 in AbsRel on 400 real (model, image, camera) cases. 0 of 2,000 real runs (+3,400 variants) produced invalid GT pixels or z ≤ 0; the historical failing weights are not in the archive, so their failure is **not reproduced**.
6. **The loss is not the main cause of the KITTI regression.** Relative-error SmoothL1 (β = 0.05) puts the optimal log shift at −σ² (verified numerically to 3 digits), so over-estimation costs k× more than under-estimation by the same factor k. Measured σ is 0.066 (KITTI) → shift −0.004, up to 0.216 (DIODE-indoor) → −0.047. That is Bayes-optimal for AbsRel, it cannot explain a −0.02…−0.03 mean δ_g when the oracle correction on KITTI is +0.097.
7. **Token count is a minor lever.** 1,200/1,800/2,400/3,600 tokens change the mean depth scale of the pretrained models by ≤ 0.6 % (the metric-scale head output changes by up to +3.2 % but focal/shift compensate; A1 moves 1.9 % through its head), per-image scale by sd 2.5–5.6 %, and aligned AbsRel by ≤ 2.3 % between 1,800 and 3,600 tokens (1,200 tokens: +2.5 % ViT-L, +4.7 % ViT-B) with inconsistent sign between domain-mean and per-image summaries. Raw composite for A.vitl is 0.1261 / 0.1277 / 0.1225 / 0.1252 at 1,200 / 1,800 / 2,400 / 3,600 tokens — noise-level at n = 50. The 2,400/1,800 mismatch cannot account for the +30 % KITTI regression through the pretrained model's sensitivity (but the adapted weights trained at 2,400 are not available, so the mismatch in *training* is untested).
8. **Selection audit.** Reproduced r = 0.914 between development and confirmation scores over 439 qualifiers; winner advantage over the median qualifier 1.13 pp = 2.9 SD. The 439 qualifying windows change development aligned (shape) AbsRel by −0.11 % … +0.04 % (median −0.018 %) — every "improvement" the selection could find was an image-scale shift on indoor/synthetic data.
9. **Exact reproduction at image level.** On the 40 KITTI cohort images, local FP32/MPS AbsRel matches the archived CUDA FP16 values with median |Δ| 3.6e-4 – 5.0e-4 and max 1.8e-3 for four models (§D.1).

**Implementation status.** Runtime ✓ (CPU and MPS, 63 tests pass); baselines ✓; scale decomposition ✓; camera/solver ✓ (synthetic, real; constrained solver implemented, **not** wired into any model); loss math ✓; predictability ✓ (exploratory, n = 200, weak power); token sensitivity ✓; boundary attribution partial (edges exist only for KITTI and 24/40 ETH3D images); distributional feasibility ✓; selection module ✓. **Not possible:** any evaluation of a *local-correction* branch (no archived weights contain one), original-V5 winner weights, historical failing weights, training-token mismatch effect on adapted weights.

**Blockers** are in Section L.

---

## B. Runtime and repository state

| Item | Result |
|---|---|
| Code identity | `513aec99a38a1095` recomputed for both the working tree and `DepthModelMax_Research/models/v5_continuation/depthModelMax` (108 files each); HEAD before this session did not match it |
| Source preservation | Local commit `ca4328a` ("Snapshot V5 full-window follow-up source …") of the 7 modified + untracked V5 source/test/script files, `reports/v5_followup_closeout`, reconnaissance, consolidated AGENTS.md. `DepthModelMax_Research/` is **not** staged. Nothing pushed. New campaign modules are in commit `327f17d`; with them `code_identity()` is `901f997b10503270` (112 files; the four added files are additive, no existing file changed, so behaviour of `513aec99…` code paths is unchanged) |
| AGENTS.md | Duplicate blocks merged into one 10-section file; old "MacBook is for editing only" bullet reconciled with the campaign exception; V4 SSH lessons, template, environment rule, historical-model protection and integrity rules preserved; recon §16 rules added. Pre-consolidation copies: `manifests/AGENTS.md.HEAD`, `manifests/AGENTS.md.pre_consolidation_worktree` |
| `moge` / `utils3d` | Pinned `moge` `74fbce05…` is **MoGe-3** source (`requires-python >= 3.10`, pulls gradio, flex-gemm, pipeline). It cannot be pip-installed into the Python 3.9.6 environment and no install was attempted. `moge.model.v2` (all that V5 uses) imports on 3.9; `utils3d_moge` (pinned `62f09d58…`) is picked up by MoGe's own fallback import. A source-only copy is kept in `third_party/` (3.0 MB, MIT) and added to `sys.path` by `depthModelMax/v5/backend.py::add_pinned_moge`. **No package was installed, upgraded or removed in the shared environment.** |
| Device layer | `depthModelMax/v5/backend.py`: explicit device selection (no silent fallback), precision policy (FP32 default; FP16 only on CUDA), synchronize/timing/memory for CPU/MPS/CUDA, weight-only checkpoint loading with SHA-256 verification for the three archived layouts. CUDA paths in historical files untouched |
| Tests | 47 existing + 16 new pass (`python -m pytest depthModelMax/v5/tests`): backend (device, precision, timing/memory, CPU↔MPS conv parity), optimal-scalar closed forms vs numerical minimisation, constrained-solver regression tests (incl. LM-failure guard), selection separation |
| Inference parity | CPU vs MPS (FP32, synthetic 288×384, unknown and known camera): max relative difference ≤ 5.5e-6 for all 5 checkpoints (`experiments/D000_smoke/smoke.json`). Custom component pipeline vs `StudentEstimator.predict_for_evaluation`: max |Δ| 7.6e-5 m (float round-off) |
| Checkpoint hashes (recomputed) | `A.vitl` 280741fd09bc3f40…; `A.vitb` 16b8110e86d5dc5a…; `V4-A1` 07305eae7889f725…; `vitl.scale.s1` export 116cd6932b44efdac…; `vitl.decoder.w0411` export 7e4cb48fc899b764… (A.vitl, A.vitb, V4-A1, decoder equal the registry/roster values in the reconnaissance; the scale.s1 export hash was verified against its own `artifact_manifest.json`) |

Runtime and memory (batch 1, FP32, MPS, common protocol 1,800 tokens, 384×~512 input; measured inside the 5-model sweep; **not comparable to the RTX 3090 Lambda numbers**):

| model | forward_s_mean | forward_s_median | solve_s_mean | process_max_rss_gb | mps_driver_alloc_gb_max |
|---|---|---|---|---|---|
| A.vitb | 0.3670 | 0.3600 | 0.0020 | 3.0410 | 6.8330 |
| A.vitl | 0.7930 | 0.7890 | 0.0020 | 3.0410 | 7.0410 |
| V4-A1 | 0.3670 | 0.3600 | 0.0510 | 3.0410 | 6.8330 |
| vitl.decoder.w0411 | 0.7870 | 0.7770 | 0.0310 | 3.0410 | 6.8370 |
| vitl.scale.s1 | 0.7920 | 0.7850 | 0.0460 | 3.0410 | 6.9970 |

`solve_s` is solver + depth recomposition + head evaluation (≈ 2 ms for head-less models, 31–51 ms with a head, mostly the head's per-image statistics). At 3,600 tokens ViT-L takes 2.05 s/image (MPS driver allocation up to 9.2 GB with five models resident in one process). The 5-model sweep process had max RSS 3.0 GB; the D000 smoke process, which loads all five checkpoints on CPU and MPS in sequence, peaked at 6.9 GB. Swap usage read 185 MB at every spot check; no memory-pressure event occurred.

**Local inference capability:** all five checkpoints, unknown and known camera, CPU and MPS; GPU-scale training readiness is *not* claimed.

---

## C. Experimental methodology

**Cohort** (`manifests/cohort_v1.json`, selection salt `v5mac-cohort-v1`, scene round-robin ordered by SHA-256, 40 images per domain). Source: Hugging Face `Ruicheng/monocular-geometry-evaluation` revision `574610d7…` (NYUv2.zip, KITTI.zip, DIODE.zip, ETH3D.zip; SHA-256 matched the LFS object ids). These are the same archive family and row populations as the historical reserved sets (654 / 325 + 446 / 652 / 454 images); KITTI row ids were matched to the archived per-image records, DIODE/ETH3D id formats match the archived manifest, NYU here is the MoGe-processed official test split (the historical NYU test used the V4 cache, so NYU numbers are not an exact protocol match).

| Domain | Archive rows | Selected | Scene groups (selected / total) | Depth range (m) | Intrinsics |
|---|---|---|---|---|---|
| NYU | 654 | 40 | 40 / 157 (**proxy**: 8-id blocks, no scene metadata) | 0.001–10 | 40/40 |
| DIODE-indoor | 325 | 40 | 3 / 3 | 0.1–50 | 40/40 |
| DIODE-outdoor | 446 | 40 | 3 / 3 | 0.1–300 | 40/40 |
| KITTI (Eigen test) | 652 | 40 | 28 / 28 drives | 0.1–80 | 40/40 |
| ETH3D | 454 | 40 | 13 / 13 | 0.1–100 | 40/40 |

Each dataset uses a **single camera**, so within-domain focal is constant: "known camera" is a constant per domain and cannot reveal learning of camera dependence beyond 5 distinct focal values (true MoGe-convention focal: DIODE 2.065, NYU 1.334, KITTI 1.111, ETH3D 0.916). Domain label, camera and scene prior are confounded in every probe below.

**Protocol.** Identical to the historical `benchmark.evaluate`: `feed_image(..., 'common', short=384)`, prediction resized bilinearly to the GT grid with the support rule `support ≥ 1−1e-6`, mask `finite ∧ lo ≤ gt ≤ hi`, per-image metrics from `v4.evaluation.image_metrics` (AbsRel, SqRel, RMSE, MAE, δ1–3, aligned AbsRel, edge/normal metrics, log scale), per-image averaging, planar z. Known camera: archive normalized K → pixels (`_archive_camera`, skew rejected) → scaled to the fed grid. **Interventions** recompose depth from one network pass: z = points_z + t (t from the solver for the chosen camera), D_base = s_m·z, D = D_base·exp(δ_g) with δ_g computed by the model's own head on the chosen camera features, so that solver camera and head camera are independent factors. Pixel samples (8,192 per image) are stored for the loss/probe analyses; exact full-grid metrics are used for every reported AbsRel except §D.7–D.8 (sample-based, labelled).

**Not done / limits.** n = 40 per domain, 3 scenes for each DIODE set, NYU scenes are a proxy, single camera per domain, FP32 on MPS (historical: FP16 on CUDA), exposed benchmarks, no second seed (inference is deterministic), no historical failing weights, no checkpoint with a local branch. Domain-level CIs use a scene-cluster bootstrap (2,000 resamples, domains weighted equally) over the 5 domains' geometric mean.

Experiments and ids: D000 smoke, D001 baselines, D002 scale decomposition, D003 camera/solver (synthetic + real), D004 tokens, D005 boundaries, D006 loss math, D007 predictability, D008 distributional, D009 selection audit. Master table `results.csv` (1,026 rows), per-image tables in each `experiments/*/`.

---

## D. Complete numerical results

### D.1 Baselines (D001) and reproduction

Raw AbsRel, **unknown** camera (40 images/domain; geo5 = composite):

| model | nyu | diode_indoor | diode_outdoor | kitti | eth3d | geo5 |
|---|---|---|---|---|---|---|
| A.vitl | 0.0685 | 0.1955 | 0.1566 | 0.1025 | 0.1094 | 0.1186 |
| vitl.scale.s1 | 0.0648 | 0.1881 | 0.1689 | 0.1168 | 0.1063 | 0.1206 |
| vitl.decoder.w0411 | 0.0643 | 0.1889 | 0.1808 | 0.1379 | 0.1063 | 0.1263 |
| A.vitb | 0.0870 | 0.1639 | 0.1953 | 0.1331 | 0.1408 | 0.1391 |
| V4-A1 | 0.0714 | 0.1467 | 0.2116 | 0.0863 | 0.2974 | 0.1416 |

Raw AbsRel, **known** camera:

| model | nyu | diode_indoor | diode_outdoor | kitti | eth3d | geo5 |
|---|---|---|---|---|---|---|
| A.vitl | 0.0561 | 0.1416 | 0.1380 | 0.0890 | 0.1024 | 0.1000 |
| vitl.scale.s1 | 0.0607 | 0.1455 | 0.1391 | 0.1035 | 0.1048 | 0.1059 |
| vitl.decoder.w0411 | 0.0603 | 0.1463 | 0.1431 | 0.1236 | 0.1030 | 0.1100 |
| A.vitb | 0.0720 | 0.1589 | 0.2096 | 0.0920 | 0.1491 | 0.1269 |
| V4-A1 | 0.0769 | 0.2120 | 0.2138 | 0.0736 | 0.3221 | 0.1526 |

Median-aligned AbsRel (identical for models sharing a backbone, as it should be):

| model | nyu | diode_indoor | diode_outdoor | kitti | eth3d | geo5 |
|---|---|---|---|---|---|---|
| A.vitl | 0.0402 | 0.0417 | 0.0732 | 0.0461 | 0.0342 | 0.0454 |
| vitl.scale.s1 | 0.0402 | 0.0417 | 0.0732 | 0.0461 | 0.0342 | 0.0454 |
| vitl.decoder.w0411 | 0.0402 | 0.0416 | 0.0732 | 0.0461 | 0.0341 | 0.0454 |
| A.vitb | 0.0478 | 0.0499 | 0.0685 | 0.0531 | 0.0425 | 0.0517 |
| V4-A1 | 0.0478 | 0.0499 | 0.0685 | 0.0531 | 0.0425 | 0.0517 |

Best-scalar (oracle) AbsRel, unknown camera:

| model | nyu | diode_indoor | diode_outdoor | kitti | eth3d | geo5 |
|---|---|---|---|---|---|---|
| A.vitl | 0.0369 | 0.0380 | 0.0666 | 0.0421 | 0.0319 | 0.0417 |
| vitl.scale.s1 | 0.0369 | 0.0380 | 0.0666 | 0.0421 | 0.0319 | 0.0417 |
| vitl.decoder.w0411 | 0.0369 | 0.0379 | 0.0666 | 0.0421 | 0.0319 | 0.0416 |
| A.vitb | 0.0437 | 0.0448 | 0.0632 | 0.0473 | 0.0395 | 0.0471 |
| V4-A1 | 0.0437 | 0.0448 | 0.0632 | 0.0473 | 0.0395 | 0.0471 |

Scale bias = exp(mean over images of log(median pred / median gt)) − 1, unknown camera:

| model | nyu | diode_indoor | diode_outdoor | kitti | eth3d |
|---|---|---|---|---|---|
| A.vitl | -0.0313 | -0.1636 | -0.1049 | -0.0922 | -0.0255 |
| vitl.scale.s1 | -0.0097 | -0.1530 | -0.1272 | -0.1104 | -0.0206 |
| vitl.decoder.w0411 | -0.0118 | -0.1546 | -0.1479 | -0.1350 | -0.0332 |
| A.vitb | -0.0293 | -0.1056 | -0.0326 | -0.1256 | 0.0136 |
| V4-A1 | 0.0054 | -0.0675 | -0.0550 | -0.0579 | 0.2573 |

Known camera:

| model | nyu | diode_indoor | diode_outdoor | kitti | eth3d |
|---|---|---|---|---|---|
| A.vitl | -0.0039 | -0.0061 | -0.0223 | -0.0768 | 0.0065 |
| vitl.scale.s1 | 0.0183 | 0.0066 | -0.0467 | -0.0953 | 0.0116 |
| vitl.decoder.w0411 | 0.0173 | 0.0056 | -0.0680 | -0.1189 | 0.0002 |
| A.vitb | -0.0156 | 0.0571 | 0.0727 | -0.0673 | 0.0408 |
| V4-A1 | 0.0195 | 0.1169 | 0.0569 | 0.0018 | 0.2902 |

Composite summary (five-domain geometric means; `mean_abs_scale_bias` is the mean over domains of |scale bias|):

|  | raw_geo | aligned_geo | oracle_absrel_geo | mean_abs_scale_bias | forward_s_mean |
|---|---|---|---|---|---|
| ('A.vitl', 'unknown') | 0.1186 | 0.0454 | 0.0417 | 0.0835 | 0.7931 |
| ('vitl.scale.s1', 'unknown') | 0.1206 | 0.0454 | 0.0417 | 0.0842 | 0.7920 |
| ('vitl.decoder.w0411', 'unknown') | 0.1263 | 0.0454 | 0.0416 | 0.0965 | 0.7865 |
| ('A.vitb', 'unknown') | 0.1391 | 0.0517 | 0.0471 | 0.0613 | 0.3671 |
| ('V4-A1', 'unknown') | 0.1416 | 0.0517 | 0.0471 | 0.0886 | 0.3667 |
| ('A.vitl', 'known') | 0.1000 | 0.0478 | 0.0445 | 0.0231 | 0.7931 |
| ('vitl.scale.s1', 'known') | 0.1059 | 0.0478 | 0.0445 | 0.0357 | 0.7920 |
| ('vitl.decoder.w0411', 'known') | 0.1100 | 0.0479 | 0.0446 | 0.0420 | 0.7865 |
| ('A.vitb', 'known') | 0.1269 | 0.0545 | 0.0504 | 0.0507 | 0.3671 |
| ('V4-A1', 'known') | 0.1526 | 0.0545 | 0.0504 | 0.0971 | 0.3667 |

All other metrics (SqRel, RMSE, MAE, δ1–δ3) — unknown camera:

|  | sq_rel | rmse | mae | d1 | d2 | d3 |
|---|---|---|---|---|---|---|
| ('A.vitl', 'nyu') | 0.0432 | 0.2426 | 0.1598 | 0.9675 | 0.9900 | 0.9949 |
| ('A.vitl', 'diode_indoor') | 0.2786 | 1.0510 | 0.9370 | 0.6021 | 0.8974 | 0.9637 |
| ('A.vitl', 'diode_outdoor') | 0.9994 | 5.1179 | 3.2532 | 0.7488 | 0.9361 | 0.9862 |
| ('A.vitl', 'kitti') | 0.3328 | 2.9919 | 1.7476 | 0.9337 | 0.9926 | 0.9981 |
| ('A.vitl', 'eth3d') | 0.0941 | 0.6604 | 0.5130 | 0.8384 | 0.9957 | 0.9997 |
| ('vitl.scale.s1', 'nyu') | 0.0422 | 0.2373 | 0.1525 | 0.9723 | 0.9904 | 0.9950 |
| ('vitl.scale.s1', 'diode_indoor') | 0.2731 | 1.0319 | 0.9182 | 0.6491 | 0.9043 | 0.9646 |
| ('vitl.scale.s1', 'diode_outdoor') | 1.1106 | 5.4302 | 3.5958 | 0.7060 | 0.9292 | 0.9859 |
| ('vitl.scale.s1', 'kitti') | 0.3825 | 3.1702 | 1.9537 | 0.9027 | 0.9915 | 0.9979 |
| ('vitl.scale.s1', 'eth3d') | 0.0908 | 0.6656 | 0.5135 | 0.8513 | 0.9967 | 0.9997 |
| ('vitl.decoder.w0411', 'nyu') | 0.0413 | 0.2360 | 0.1514 | 0.9727 | 0.9904 | 0.9950 |
| ('vitl.decoder.w0411', 'diode_indoor') | 0.2731 | 1.0437 | 0.9305 | 0.6541 | 0.9088 | 0.9643 |
| ('vitl.decoder.w0411', 'diode_outdoor') | 1.2305 | 5.7436 | 3.9285 | 0.6555 | 0.9250 | 0.9855 |
| ('vitl.decoder.w0411', 'kitti') | 0.4677 | 3.4586 | 2.2624 | 0.8154 | 0.9896 | 0.9976 |
| ('vitl.decoder.w0411', 'eth3d') | 0.0913 | 0.6976 | 0.5373 | 0.8564 | 0.9985 | 0.9998 |
| ('A.vitb', 'nyu') | 0.0537 | 0.2865 | 0.2039 | 0.9642 | 0.9886 | 0.9944 |
| ('A.vitb', 'diode_indoor') | 0.2108 | 0.9469 | 0.7641 | 0.6889 | 0.9145 | 0.9886 |
| ('A.vitb', 'diode_outdoor') | 1.2905 | 5.7201 | 3.6698 | 0.6929 | 0.9417 | 0.9840 |
| ('A.vitb', 'kitti') | 0.4876 | 3.6033 | 2.2723 | 0.8368 | 0.9863 | 0.9962 |
| ('A.vitb', 'eth3d') | 0.1499 | 0.8514 | 0.6910 | 0.8092 | 0.9699 | 0.9992 |
| ('V4-A1', 'nyu') | 0.0478 | 0.2536 | 0.1610 | 0.9630 | 0.9888 | 0.9948 |
| ('V4-A1', 'diode_indoor') | 0.1616 | 0.8377 | 0.6835 | 0.7648 | 0.9660 | 0.9890 |
| ('V4-A1', 'diode_outdoor') | 1.5201 | 6.2037 | 4.1886 | 0.6942 | 0.9127 | 0.9820 |
| ('V4-A1', 'kitti') | 0.2949 | 2.9500 | 1.5460 | 0.9452 | 0.9909 | 0.9981 |
| ('V4-A1', 'eth3d') | 0.4803 | 1.5447 | 1.3728 | 0.3981 | 0.9485 | 0.9989 |

Known camera (AbsRel repeated):

|  | abs_rel | sq_rel | rmse | mae | d1 | d2 | d3 |
|---|---|---|---|---|---|---|---|
| ('A.vitl', 'nyu') | 0.0561 | 0.0385 | 0.2197 | 0.1335 | 0.9784 | 0.9911 | 0.9951 |
| ('A.vitl', 'diode_indoor') | 0.1416 | 0.3187 | 0.9503 | 0.8296 | 0.7800 | 0.9414 | 0.9721 |
| ('A.vitl', 'diode_outdoor') | 0.1380 | 0.8594 | 4.6184 | 2.7006 | 0.8889 | 0.9562 | 0.9850 |
| ('A.vitl', 'kitti') | 0.0890 | 0.2780 | 2.8682 | 1.5725 | 0.9598 | 0.9940 | 0.9984 |
| ('A.vitl', 'eth3d') | 0.1024 | 0.0873 | 0.6583 | 0.5103 | 0.9036 | 0.9985 | 0.9998 |
| ('vitl.scale.s1', 'nyu') | 0.0607 | 0.0403 | 0.2299 | 0.1434 | 0.9781 | 0.9915 | 0.9954 |
| ('vitl.scale.s1', 'diode_indoor') | 0.1455 | 0.3246 | 0.9582 | 0.8410 | 0.7699 | 0.9427 | 0.9722 |
| ('vitl.scale.s1', 'diode_outdoor') | 0.1391 | 0.9170 | 4.8855 | 2.9304 | 0.8724 | 0.9543 | 0.9847 |
| ('vitl.scale.s1', 'kitti') | 0.1035 | 0.3229 | 3.0481 | 1.7818 | 0.9499 | 0.9935 | 0.9983 |
| ('vitl.scale.s1', 'eth3d') | 0.1048 | 0.0874 | 0.6766 | 0.5250 | 0.9113 | 0.9991 | 0.9998 |
| ('vitl.decoder.w0411', 'nyu') | 0.0603 | 0.0393 | 0.2281 | 0.1420 | 0.9782 | 0.9915 | 0.9954 |
| ('vitl.decoder.w0411', 'diode_indoor') | 0.1463 | 0.3136 | 0.9556 | 0.8384 | 0.7625 | 0.9432 | 0.9722 |
| ('vitl.decoder.w0411', 'diode_outdoor') | 0.1431 | 0.9893 | 5.1607 | 3.1855 | 0.8258 | 0.9502 | 0.9841 |
| ('vitl.decoder.w0411', 'kitti') | 0.1236 | 0.3977 | 3.3314 | 2.0824 | 0.9274 | 0.9924 | 0.9981 |
| ('vitl.decoder.w0411', 'eth3d') | 0.1030 | 0.0884 | 0.7049 | 0.5407 | 0.9229 | 0.9994 | 0.9998 |
| ('A.vitb', 'nyu') | 0.0720 | 0.0492 | 0.2593 | 0.1701 | 0.9677 | 0.9881 | 0.9952 |
| ('A.vitb', 'diode_indoor') | 0.1589 | 0.3675 | 1.0487 | 0.8833 | 0.7680 | 0.9656 | 0.9950 |
| ('A.vitb', 'diode_outdoor') | 0.2096 | 1.5003 | 5.3771 | 3.3729 | 0.6882 | 0.9120 | 0.9789 |
| ('A.vitb', 'kitti') | 0.0920 | 0.3440 | 3.2725 | 1.7643 | 0.9363 | 0.9905 | 0.9979 |
| ('A.vitb', 'eth3d') | 0.1491 | 0.1534 | 0.8689 | 0.7134 | 0.8107 | 0.9755 | 0.9997 |
| ('V4-A1', 'nyu') | 0.0769 | 0.0490 | 0.2620 | 0.1726 | 0.9651 | 0.9884 | 0.9954 |
| ('V4-A1', 'diode_indoor') | 0.2120 | 0.2984 | 1.0732 | 0.9375 | 0.6749 | 0.9255 | 0.9890 |
| ('V4-A1', 'diode_outdoor') | 0.2138 | 1.7514 | 5.7532 | 3.6824 | 0.7114 | 0.8914 | 0.9804 |
| ('V4-A1', 'kitti') | 0.0736 | 0.2504 | 2.7756 | 1.3180 | 0.9551 | 0.9934 | 0.9987 |
| ('V4-A1', 'eth3d') | 0.3221 | 0.5305 | 1.5749 | 1.4095 | 0.3346 | 0.9106 | 0.9967 |

**Exact reproduction check (image level).** For the same KITTI images (archive row ids from `manifests/cohort_v1_rowmap.json`) the archived historical per-image AbsRel (Lambda, CUDA FP16, `_v5_followup_vitl_fullwindow/final/*/unknown/kitti_reserved.json`) versus this campaign (MPS FP32):

|  | n | local_mean_absrel | archive_same_images | median_abs_diff | max_abs_diff |
|---|---|---|---|---|---|
| ('A.vitb', 'kitti') | 40.00000 | 0.13312 | 0.13364 | 0.00049 | 0.00180 |
| ('A.vitl', 'kitti') | 40.00000 | 0.10253 | 0.10265 | 0.00036 | 0.00091 |
| ('V4-A1', 'kitti') | 40.00000 | 0.08631 | 0.08662 | 0.00042 | 0.00165 |
| ('vitl.decoder.w0411', 'kitti') | 40.00000 | 0.13790 | 0.13784 | 0.00050 | 0.00096 |

So the local pipeline reproduces the historical numbers image-by-image to ≈ 4e-4 AbsRel (median). The 40-image subset means differ from the full 652-image archive (e.g. A.vitl 0.1026 here vs 0.1128 on all 652 [historical]); this is a subset effect, not an irreproducibility. **This cross-check exists only for KITTI** (the only archived per-image records on the same archive rows that I located for four of the five models); NYU/DIODE/ETH3D per-image archive comparisons were not performed.

Qualitative relation to the historical headline (full benchmarks, **[historical]**): decoder vs A.vitl on KITTI +30.5 % (all 652); here on 40 images +34.5 % (0.1025 → 0.1379); V4-A1 vs A.vitb on KITTI −32.7 % [historical] vs −35.2 % here; A1 on ETH3D +115 % [historical] vs +111 % here (0.1408 → 0.2974). Directions and sizes agree.

### D.2 Paired comparisons (scene-cluster bootstrap, geometric mean over domains, relative change of mean AbsRel)

| comparison | raw change | aligned change |
|---|---|---|
| vitl.scale.s1 vs A.vitl / unknown | +1.7% [-0.4, +4.0] | -0.000% [-0.000, -0.000] |
| vitl.scale.s1 vs A.vitl / known | +5.9% [+3.5, +9.3] | -0.000% [-0.000, +0.000] |
| vitl.decoder.w0411 vs A.vitl / unknown | +6.5% [+3.5, +10.0] | -0.064% [-0.091, -0.030] |
| vitl.decoder.w0411 vs A.vitl / known | +10.0% [+6.6, +15.4] | +0.127% [+0.050, +0.209] |
| V4-A1 vs A.vitb / unknown | +1.8% [-5.8, +10.2] | +0.000% [-0.000, +0.000] |
| V4-A1 vs A.vitb / known | +20.2% [+10.7, +30.2] | -0.000% [-0.000, +0.000] |

Reading: the *aligned* column is the geometry/shape effect; it is ≈ 0 for every V5/V4 variant (changes at the 1e-6 level for calibration heads, which cannot alter shape, and −0.06 %/+0.13 % for the decoder). The entire effect of every adaptation is in the raw column, and it is harmful for the ViT-L variants (all CIs > 0 for the decoder; scale.s1 known-camera CI > 0); V4-A1 helps in KITTI, NYU, DIODE-indoor and hurts in ETH3D and DIODE-outdoor, netting +1.8 % (CI −5.8 … +10.2 %) unknown and +20.2 % (CI +10.7 … +30.2 %) known.

### D.3 Oracle scale decomposition (D002)

For the two pretrained models (unknown camera). *scale share of raw* = 1 − best-scalar AbsRel / raw AbsRel:

|  | raw | median-aligned | best scalar (AbsRel) | best scalar (log L2) | best scalar (RMSE) | scale share of raw | mean log(pred/gt) of medians | sd across images | AbsRel-opt vs median log tilt |
|---|---|---|---|---|---|---|---|---|---|
| ('A.vitb', 'diode_indoor') | 0.1639 | 0.0499 | 0.0448 | 0.0536 | 0.0693 | 0.7267 | -0.1116 | 0.1854 | -0.0072 |
| ('A.vitb', 'diode_outdoor') | 0.1953 | 0.0685 | 0.0632 | 0.0704 | 0.1083 | 0.6763 | -0.0332 | 0.2037 | -0.0042 |
| ('A.vitb', 'eth3d') | 0.1408 | 0.0425 | 0.0395 | 0.0409 | 0.0493 | 0.7192 | 0.0135 | 0.1728 | -0.0024 |
| ('A.vitb', 'kitti') | 0.1331 | 0.0531 | 0.0473 | 0.0495 | 0.0575 | 0.6445 | -0.1342 | 0.0822 | -0.0029 |
| ('A.vitb', 'nyu') | 0.0870 | 0.0478 | 0.0437 | 0.0459 | 0.0489 | 0.4974 | -0.0297 | 0.0804 | -0.0026 |
| ('A.vitl', 'diode_indoor') | 0.1955 | 0.0417 | 0.0380 | 0.0447 | 0.0531 | 0.8057 | -0.1787 | 0.2210 | -0.0022 |
| ('A.vitl', 'diode_outdoor') | 0.1566 | 0.0732 | 0.0666 | 0.0727 | 0.0999 | 0.5744 | -0.1109 | 0.1534 | -0.0053 |
| ('A.vitl', 'eth3d') | 0.1094 | 0.0342 | 0.0319 | 0.0337 | 0.0404 | 0.7080 | -0.0258 | 0.1380 | -0.0018 |
| ('A.vitl', 'kitti') | 0.1025 | 0.0461 | 0.0421 | 0.0433 | 0.0492 | 0.5897 | -0.0967 | 0.0776 | -0.0022 |
| ('A.vitl', 'nyu') | 0.0685 | 0.0402 | 0.0369 | 0.0406 | 0.0419 | 0.4611 | -0.0318 | 0.0646 | -0.0016 |

Best scalars for the different objectives (closed forms, verified against numerical minimisation to 3 decimals, §E.3) give different corrections: the AbsRel-optimal scalar sits 0.2–0.7 % (log) below the median-alignment scalar per image (last column).

### D.4 What the learned global head does (D002/D007)

Effect of removing δ_g (base_abs_rel vs with-head AbsRel), per domain, unknown camera, and the oracle correction of each model's own base:

|  | mean_delta_g | mean_oracle_base_correction | corr_dg_oracle | abs_rel_head_removed | abs_rel_with_head | images_where_head_helps |
|---|---|---|---|---|---|---|
| ('vitl.scale.s1', 'diode_indoor') | 0.0127 | 0.1787 | -0.0330 | 0.1955 | 0.1881 | 0.7750 |
| ('vitl.scale.s1', 'diode_outdoor') | -0.0252 | 0.1109 | -0.4069 | 0.1566 | 0.1689 | 0.2000 |
| ('vitl.scale.s1', 'eth3d') | 0.0050 | 0.0258 | 0.4264 | 0.1094 | 0.1063 | 0.6250 |
| ('vitl.scale.s1', 'kitti') | -0.0203 | 0.0967 | 0.1406 | 0.1025 | 0.1168 | 0.0250 |
| ('vitl.scale.s1', 'nyu') | 0.0220 | 0.0318 | 0.3021 | 0.0685 | 0.0648 | 0.5750 |
| ('vitl.decoder.w0411', 'diode_indoor') | 0.0150 | 0.1830 | -0.0535 | 0.1977 | 0.1889 | 0.7750 |
| ('vitl.decoder.w0411', 'diode_outdoor') | -0.0318 | 0.1282 | -0.4246 | 0.1644 | 0.1808 | 0.2000 |
| ('vitl.decoder.w0411', 'eth3d') | 0.0044 | 0.0382 | 0.4138 | 0.1099 | 0.1063 | 0.6000 |
| ('vitl.decoder.w0411', 'kitti') | -0.0267 | 0.1183 | 0.1113 | 0.1177 | 0.1379 | 0.0000 |
| ('vitl.decoder.w0411', 'nyu') | 0.0243 | 0.0362 | 0.2941 | 0.0694 | 0.0643 | 0.6000 |
| ('V4-A1', 'diode_indoor') | 0.0418 | 0.1116 | 0.4841 | 0.1639 | 0.1467 | 0.5250 |
| ('V4-A1', 'diode_outdoor') | -0.0234 | 0.0332 | -0.0163 | 0.1953 | 0.2116 | 0.4250 |
| ('V4-A1', 'eth3d') | 0.2155 | -0.0135 | 0.4754 | 0.1408 | 0.2974 | 0.1500 |
| ('V4-A1', 'kitti') | 0.0746 | 0.1342 | 0.5296 | 0.1331 | 0.0863 | 0.8750 |
| ('V4-A1', 'nyu') | 0.0351 | 0.0297 | 0.6160 | 0.0870 | 0.0714 | 0.7250 |

Pooled head-vs-oracle statistics (200 images; `o` = oracle log correction of the model's own base, `dg` = δ_g):

|  | n | corr(delta_g, oracle) | sign_agreement | mean_delta_g | std_delta_g | mean_oracle | std_oracle | fraction_images_improved_by_delta_g(abs(o-dg)<abs(o)) | mean_abs_err_before(abs(o)) | mean_abs_err_after(abs(o-dg)) |
|---|---|---|---|---|---|---|---|---|---|---|
| vitl.scale.s1/unknown | 200 | -0.0626 | 0.4750 | -0.0012 | 0.0202 | 0.0888 | 0.1520 | 0.4400 | 0.1245 | 0.1283 |
| vitl.scale.s1/known | 200 | -0.1960 | 0.3900 | -0.0011 | 0.0202 | 0.0212 | 0.1331 | 0.3300 | 0.0906 | 0.0972 |
| vitl.decoder.w0411/unknown | 200 | -0.1009 | 0.4600 | -0.0030 | 0.0246 | 0.1008 | 0.1518 | 0.4400 | 0.1322 | 0.1377 |
| vitl.decoder.w0411/known | 200 | -0.2442 | 0.3850 | -0.0029 | 0.0246 | 0.0319 | 0.1347 | 0.3300 | 0.0950 | 0.1038 |
| V4-A1/unknown | 200 | 0.1420 | 0.6400 | 0.0687 | 0.1130 | 0.0591 | 0.1624 | 0.5450 | 0.1345 | 0.1415 |
| V4-A1/known | 200 | 0.1107 | 0.6000 | 0.0723 | 0.1109 | -0.0161 | 0.1549 | 0.4600 | 0.1113 | 0.1414 |

### D.5 Component interventions

Swaps between a model and its reference (same images, unknown camera, raw AbsRel). `X_geometry_R_scale` = X's z + shift with the reference's metric scale, no head; `R_geometry_X_scale_nohead` = reference geometry with X's raw metric-scale head; `R_geometry_X_scale_withhead` additionally includes X's δ_g:

|  | nyu | diode_indoor | diode_outdoor | kitti | eth3d | geo |
|---|---|---|---|---|---|---|
| ('V4-A1', 'R_geometry_X_scale_nohead') | 0.0870 | 0.1639 | 0.1953 | 0.1331 | 0.1408 | 0.1391 |
| ('V4-A1', 'R_geometry_X_scale_withhead') | 0.0714 | 0.1467 | 0.2116 | 0.0863 | 0.2974 | 0.1416 |
| ('V4-A1', 'X_geometry_R_scale') | 0.0870 | 0.1639 | 0.1953 | 0.1331 | 0.1408 | 0.1391 |
| ('vitl.decoder.w0411', 'R_geometry_X_scale_nohead') | 0.0688 | 0.1970 | 0.1633 | 0.1146 | 0.1095 | 0.1227 |
| ('vitl.decoder.w0411', 'R_geometry_X_scale_withhead') | 0.0644 | 0.1881 | 0.1796 | 0.1347 | 0.1060 | 0.1254 |
| ('vitl.decoder.w0411', 'X_geometry_R_scale') | 0.0690 | 0.1963 | 0.1576 | 0.1054 | 0.1096 | 0.1198 |
| ('vitl.scale.s1', 'R_geometry_X_scale_nohead') | 0.0685 | 0.1955 | 0.1566 | 0.1025 | 0.1094 | 0.1186 |
| ('vitl.scale.s1', 'R_geometry_X_scale_withhead') | 0.0648 | 0.1881 | 0.1689 | 0.1168 | 0.1063 | 0.1206 |
| ('vitl.scale.s1', 'X_geometry_R_scale') | 0.0685 | 0.1955 | 0.1566 | 0.1025 | 0.1094 | 0.1186 |

Reference (final models, unknown camera, raw AbsRel):

| model | nyu | diode_indoor | diode_outdoor | kitti | eth3d | geo |
|---|---|---|---|---|---|---|
| A.vitb | 0.0870 | 0.1639 | 0.1953 | 0.1331 | 0.1408 | 0.1391 |
| A.vitl | 0.0685 | 0.1955 | 0.1566 | 0.1025 | 0.1094 | 0.1186 |
| V4-A1 | 0.0714 | 0.1467 | 0.2116 | 0.0863 | 0.2974 | 0.1416 |
| vitl.decoder.w0411 | 0.0643 | 0.1889 | 0.1808 | 0.1379 | 0.1063 | 0.1263 |
| vitl.scale.s1 | 0.0648 | 0.1881 | 0.1689 | 0.1168 | 0.1063 | 0.1206 |

Findings: for `vitl.scale.s1` the geometry is bit-identical to the reference (frozen backbone); for the decoder, replacing its geometry+scale by the pretrained ones changes composite AbsRel by only 0.1263 → 0.1198 (geometry + pretrained scale) / 0.1227 (pretrained geometry + decoder scale-head) / 0.1254 (… + δ_g): the adapted decoder shifts the scale head by about −1.7 % on KITTI and contributes essentially nothing else. **The local-correction branch** cannot be intervened on: none of the archived weights contains one (`local = none` in all configs).

### D.6 Camera attribution on the cohort (focal vs scale head)

A.vitl, per domain: log-scale error with the focal estimated by the solver (*unknown*) vs the dataset's true K (*known*); `focal_term` = unknown − known:

| domain | mean_lr_unknown | mean_lr_known | mean_focal_term(lr_unk-lr_known) | rms_lr_unknown | rms_lr_known | rms_focal_term | absrel_unknown | absrel_known | aligned_unknown | aligned_known |
|---|---|---|---|---|---|---|---|---|---|---|
| diode_indoor | -0.1787 | -0.0061 | -0.1726 | 0.2821 | 0.2123 | 0.2096 | 0.1955 | 0.1416 | 0.0417 | 0.0408 |
| diode_outdoor | -0.1109 | -0.0226 | -0.0883 | 0.1877 | 0.1409 | 0.1283 | 0.1566 | 0.1380 | 0.0732 | 0.0836 |
| eth3d | -0.0258 | 0.0065 | -0.0323 | 0.1387 | 0.1194 | 0.0763 | 0.1094 | 0.1024 | 0.0342 | 0.0366 |
| kitti | -0.0967 | -0.0799 | -0.0168 | 0.1234 | 0.0959 | 0.0494 | 0.1025 | 0.0890 | 0.0461 | 0.0496 |
| nyu | -0.0318 | -0.0039 | -0.0279 | 0.0713 | 0.0446 | 0.0480 | 0.0685 | 0.0561 | 0.0402 | 0.0403 |
| ALL | -0.0888 | -0.0212 | -0.0676 | 0.1757 | 0.1344 | 0.1191 | 0.1265 | 0.1054 | 0.0471 | 0.0502 |

Focal estimation (solver focal vs the dataset's true focal in MoGe convention) and how it maps to depth scale (`slope` = d(known − unknown scale)/d(focal log-error); −1 means depth scale ∝ focal):

|  | focal_log_err_mean | focal_log_err_std | corr(focal_log_err, known-minus-unknown scale) | slope(known-minus-unk scale ~ focal_log_err) |
|---|---|---|---|---|
| diode_indoor | -0.1891 | 0.1198 | -0.9844 | -0.9897 |
| diode_outdoor | -0.1135 | 0.0951 | -0.9056 | -0.8986 |
| eth3d | -0.0396 | 0.0804 | -0.9751 | -0.8490 |
| kitti | -0.0159 | 0.0698 | -0.9731 | -0.6563 |
| nyu | -0.0358 | 0.0492 | -0.9886 | -0.7943 |

Interpretation: DIODE's under-estimation is a focal-estimation problem (indoor mean log-scale −0.179 → −0.006 with the true K); KITTI's is not (−0.097 → −0.080). With the true K, DIODE-indoor still has an image-to-image scale spread of rms 0.212. Known-camera depth is better in raw terms (composite 0.1000 vs 0.1186) but slightly worse in aligned terms (0.0478 vs 0.0454) because the shift solve with a fixed focal is a stronger constraint on a point map that was trained with free focal. Both focal noise and scale-head spread contribute to the unknown-camera scale variance: pooled var(lr_unknown) 0.0231 = 0.0177 (true-K residual) + 0.0097 (focal term) + 2 × (−0.0021) (covariance).

Each dataset has one camera (true focal constant to ≤ 0.3 %), so within-domain variation of the estimated focal (sd/mean: NYU 4.7 %, KITTI 7.1 %, ETH3D 7.7 %, DIODE-outdoor 9.2 %, DIODE-indoor 11 %) is estimation noise. It is visible in the scale: within-domain Pearson r(oracle correction y, estimated focal) = −0.72 NYU, −0.35 DIODE-in, −0.55 DIODE-out, −0.70 KITTI, −0.48 ETH3D, i.e. 12–52 % of the within-domain variance of the oracle scale is explained by focal noise alone (§J feature-correlation table). Pooled over the five cameras, the log–log regression of the estimate on the truth has slope 0.833 (shrinkage toward the training prior; `focal_shrinkage.json`).

### D.7 Camera/solver experiments (D003)

**Synthetic solver suite** (`experiments/D003_solver/synthetic_solver.csv`, generative model xy = uv·z/f, z_pred = z − t; success = |Δf/f| < 5 %, |Δt| < 0.05 and no z + t ≤ 0 pixel). "moge_lm" = unmodified `recover_focal_shift`; "robust" = the feasibility-constrained solver:

|  | n | errors | success | median_abs_t_err | p95_abs_t_err | negative_focal | runs_with_nonpositive_depth |
|---|---|---|---|---|---|---|---|
| ('known_exact_focal', 'moge_lm') | 140.0000 | 0.0000 | 0.9714 | 0.0000 | 0.0000 | 0.0000 | 4.0000 |
| ('known_large_shift', 'moge_lm') | 15.0000 | 2.0000 | 0.3846 | 0.8416 | 466.2642 | 0.0000 | 8.0000 |
| ('known_noise', 'moge_lm') | 150.0000 | 0.0000 | 0.9333 | 0.0012 | 0.0585 | 0.0000 | 0.0000 |
| ('known_perturbed_focal', 'moge_lm') | 32.0000 | 0.0000 | 0.0000 | 0.1002 | 0.4139 | 0.0000 | 0.0000 |
| ('known_pp_shift', 'moge_lm') | 15.0000 | 0.0000 | 0.9333 | 0.0062 | 0.0436 | 0.0000 | 0.0000 |
| ('known_structured_mask', 'moge_lm') | 6.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| ('unknown_exact', 'moge_lm') | 140.0000 | 0.0000 | 0.8571 | 0.0000 | 0.5000 | 0.0000 | 4.0000 |
| ('unknown_large_shift', 'moge_lm') | 15.0000 | 2.0000 | 0.3846 | 0.7999 | 386.9559 | 2.0000 | 8.0000 |
| ('unknown_noise', 'moge_lm') | 150.0000 | 0.0000 | 0.7800 | 0.0011 | 1.0438 | 0.0000 | 0.0000 |
| ('unknown_pp_shift', 'moge_lm') | 15.0000 | 0.0000 | 0.8000 | 0.0111 | 0.3766 | 0.0000 | 0.0000 |
| ('unknown_sparse_mask', 'moge_lm') | 150.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| ('unknown_structured_mask', 'moge_lm') | 6.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| ('known_exact_focal', 'robust') | 140.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| ('known_large_shift', 'robust') | 15.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| ('known_noise', 'robust') | 150.0000 | 0.0000 | 0.9333 | 0.0012 | 0.0585 | 0.0000 | 0.0000 |
| ('known_perturbed_focal', 'robust') | 32.0000 | 0.0000 | 0.0000 | 0.1002 | 0.4139 | 0.0000 | 0.0000 |
| ('known_pp_shift', 'robust') | 15.0000 | 0.0000 | 0.9333 | 0.0062 | 0.0436 | 0.0000 | 0.0000 |
| ('known_structured_mask', 'robust') | 6.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| ('unknown_exact', 'robust') | 140.0000 | 0.0000 | 0.8857 | 0.0000 | 0.4895 | 0.0000 | 0.0000 |
| ('unknown_large_shift', 'robust') | 15.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| ('unknown_noise', 'robust') | 150.0000 | 0.0000 | 0.7800 | 0.0011 | 1.0443 | 0.0000 | 0.0000 |
| ('unknown_pp_shift', 'robust') | 15.0000 | 0.0000 | 0.8000 | 0.0111 | 0.3819 | 0.0000 | 0.0000 |
| ('unknown_sparse_mask', 'robust') | 150.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| ('unknown_structured_mask', 'robust') | 6.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

Failure anatomy (details in the CSV): LM fails when the true affine shift is large and positive (z_pred ≤ 0 at the start shift 0): either `Residuals are not finite in the initial point` or convergence to f ≈ 0.0013–0.0033 with t ≈ 0.019 and 896–3,072 pixels at z + t ≤ 0 (the "street_ground" scene at t = 0.5 for every focal; `smooth_random` at t ≥ 0.8). With a **known focal** a wrong given focal ε is not an error in the shift but an error in the depth scale: median(z+t̂)/z_true = 0.753 / 0.832 / 0.915 / 0.957 / 1.044 / 1.088 / 1.177 / 1.269 for ε = −30 % … +30 %. Fronto-parallel input is unidentifiable (f, t trade off), for both solvers. Multiplicative point noise (0–10 %, 10 trials × 3 scenes per level) gives unknown-camera success of 78 % for both solvers and known-camera success of 93 %; sparse masks (down to 1 %) and structured masks were harmless.

**Real images**, 8 images/domain × 5 models × up to 22 camera configurations (3,400 rows; `real_camera_variants.csv`). Depth-scale elasticity d log(depth)/d log(fx given to the solver) (true-K reference; per model):

|  | A.vitl | vitl.scale.s1 | vitl.decoder.w0411 | A.vitb | V4-A1 |
|---|---|---|---|---|---|
| fx*0.8 | 0.742 | 0.742 | 0.744 | 0.751 | 0.750 |
| fx*0.9 | 0.781 | 0.781 | 0.782 | 0.788 | 0.786 |
| fx*0.95 | 0.799 | 0.799 | 0.800 | 0.804 | 0.802 |
| fx*1.05 | 0.831 | 0.831 | 0.832 | 0.834 | 0.832 |
| fx*1.1 | 0.846 | 0.846 | 0.847 | 0.848 | 0.847 |
| fx*1.2 | 0.873 | 0.873 | 0.874 | 0.874 | 0.872 |

Camera mode matrix (mean over 40 images; known/unknown solver × camera features of the head):

|  | abs_rel | median_log_scale_ratio | delta_g |
|---|---|---|---|
| A.vitl/solver=unk cam=unk | 0.1366 | -0.0781 | 0.0000 |
| A.vitl/solver=known cam=known | 0.1151 | -0.0062 | 0.0000 |
| A.vitl/solver uses fy as fx | 0.1152 | -0.0060 | 0.0000 |
| vitl.scale.s1/solver=unk cam=unk | 0.1399 | -0.0817 | -0.0036 |
| vitl.scale.s1/solver=known cam=known | 0.1205 | -0.0098 | -0.0035 |
| vitl.scale.s1/solver=known cam=zeros | 0.1205 | -0.0098 | -0.0036 |
| vitl.scale.s1/solver=unk cam=known | 0.1399 | -0.0817 | -0.0035 |
| vitl.scale.s1/solver uses fy as fx | 0.1207 | -0.0095 | -0.0035 |
| vitl.decoder.w0411/solver=unk cam=unk | 0.1467 | -0.0962 | -0.0059 |
| vitl.decoder.w0411/solver=known cam=known | 0.1254 | -0.0230 | -0.0059 |
| vitl.decoder.w0411/solver=known cam=zeros | 0.1254 | -0.0230 | -0.0059 |
| vitl.decoder.w0411/solver=unk cam=known | 0.1467 | -0.0962 | -0.0059 |
| vitl.decoder.w0411/solver uses fy as fx | 0.1256 | -0.0227 | -0.0059 |
| A.vitb/solver=unk cam=unk | 0.1480 | -0.0472 | 0.0000 |
| A.vitb/solver=known cam=known | 0.1445 | 0.0257 | 0.0000 |
| A.vitb/solver uses fy as fx | 0.1445 | 0.0259 | 0.0000 |
| V4-A1/solver=unk cam=unk | 0.1759 | 0.0216 | 0.0688 |
| V4-A1/solver=known cam=known | 0.1937 | 0.0978 | 0.0721 |
| V4-A1/solver=known cam=zeros | 0.1927 | 0.0943 | 0.0686 |
| V4-A1/solver=unk cam=known | 0.1756 | 0.0252 | 0.0723 |
| V4-A1/solver uses fy as fx | 0.1937 | 0.0981 | 0.0721 |

Sensitivity of δ_g to the camera features supplied to each head (mean |Δδ_g| versus the true-camera reference; fx ± 5/10/20 %, cx ± 5 % of width):

|  | vitl.scale.s1 | vitl.decoder.w0411 | V4-A1 |
|---|---|---|---|
| solver=known cam=known | 0.0000 | 0.0000 | 0.0061 |
| solver=known cam=zeros | 0.0000 | 0.0000 | 0.0002 |
| solver=unk cam=known | 0.0000 | 0.0000 | 0.0063 |
| solver true (cam fx*0.80) | 0.0000 | 0.0000 | 0.0021 |
| solver true (cam fx*0.90) | 0.0000 | 0.0000 | 0.0010 |
| solver true (cam fx*0.95) | 0.0000 | 0.0000 | 0.0005 |
| solver true (cam fx*1.05) | 0.0000 | 0.0000 | 0.0005 |
| solver true (cam fx*1.10) | 0.0000 | 0.0000 | 0.0009 |
| solver true (cam fx*1.20) | 0.0000 | 0.0000 | 0.0017 |
| cam cx+0.05w | 0.0000 | 0.0000 | 0.0000 |
| cam cx-0.05w | 0.0000 | 0.0000 | 0.0000 |

Results on real images: 0 invalid GT pixels and 0 pixels with z ≤ 0 in all 2,000 sweep runs and 3,400 variants; focal range 0.71–2.27, shift range −0.34…+0.97 (A.vitb with known K). The constrained solver equals LM to ≤ 9.3e-6 in focal and ≤ 1.0e-3 in shift (2/400 cases > 1e-3), ≤ 7.6e-4 in AbsRel. Therefore: **(i)** no solver failure is observed for these checkpoints; **(ii)** a *learned-calibration* failure (head) is bounded: B_g = 0.25 (follow-up) or 0.7 (A1/original default) and B_l ≤ 0.25 limit the heads' multiplicative effect to e^{0.95} ≈ 2.6, so the historical known-camera AbsRel of 2.6 – 35 cannot come from the heads and must come from the base/solver output of those (unavailable) adapted weights — supported by arithmetic, not reproduced.

### D.8 Token sensitivity (D004; first 10 images/domain = 50, same images across budgets, unknown camera)

|  | n | raw_geo | aligned_geo | mean_log_scale_ratio | mean_metric_scale | mean_focal | mean_shift | mean_delta_g | edge_abs_rel_aligned | forward_s | mps_driver_gb_max | paired_dlogscale_vs_1800_mean | paired_dlogscale_vs_1800_sd | paired_rel_change_aligned_vs_1800 | paired_rel_change_raw_vs_1800 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ('A.vitb', 1200) | 50.0000 | 0.1439 | 0.0583 | -0.0609 | 5.6095 | 1.3636 | 0.0223 | 0.0000 | 0.1717 | 0.2234 | 5.6352 | -0.0046 | 0.0562 | 0.0471 | 0.0578 |
| ('A.vitb', 1800) | 50.0000 | 0.1441 | 0.0560 | -0.0563 | 5.8949 | 1.3532 | 0.0194 | 0.0000 | 0.2188 | 0.3709 | 6.8331 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| ('A.vitb', 2400) | 50.0000 | 0.1419 | 0.0561 | -0.0575 | 5.9971 | 1.3411 | 0.0159 | 0.0000 | 0.1270 | 0.5302 | 8.4075 | -0.0011 | 0.0332 | 0.0087 | 0.0069 |
| ('A.vitb', 3600) | 50.0000 | 0.1462 | 0.0557 | -0.0602 | 6.1514 | 1.3354 | 0.0141 | 0.0000 | 0.2074 | 0.9050 | 9.1632 | -0.0039 | 0.0413 | 0.0196 | 0.0876 |
| ('A.vitl', 1200) | 50.0000 | 0.1261 | 0.0508 | -0.0739 | 5.8826 | 1.3703 | 0.0138 | 0.0000 | 0.1422 | 0.4683 | 5.6394 | 0.0057 | 0.0313 | 0.0250 | 0.0086 |
| ('A.vitl', 1800) | 50.0000 | 0.1277 | 0.0514 | -0.0796 | 6.0910 | 1.3612 | 0.0098 | 0.0000 | 0.1715 | 0.7974 | 7.0408 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| ('A.vitl', 2400) | 50.0000 | 0.1225 | 0.0503 | -0.0732 | 6.2207 | 1.3527 | 0.0074 | 0.0000 | 0.1648 | 1.1871 | 8.4075 | 0.0064 | 0.0251 | 0.0127 | -0.0225 |
| ('A.vitl', 3600) | 50.0000 | 0.1252 | 0.0510 | -0.0775 | 6.3345 | 1.3579 | 0.0096 | 0.0000 | 0.1317 | 2.0645 | 9.1674 | 0.0021 | 0.0372 | 0.0227 | -0.0055 |
| ('V4-A1', 1200) | 50.0000 | 0.1465 | 0.0583 | 0.0091 | 5.6095 | 1.3636 | 0.0223 | 0.0700 | 0.1717 | 0.2229 | 5.6352 | 0.0012 | 0.0489 | 0.0471 | 0.0758 |
| ('V4-A1', 1800) | 50.0000 | 0.1397 | 0.0560 | 0.0078 | 5.8949 | 1.3532 | 0.0194 | 0.0642 | 0.2188 | 0.3704 | 6.8331 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| ('V4-A1', 2400) | 50.0000 | 0.1404 | 0.0561 | 0.0007 | 5.9971 | 1.3411 | 0.0159 | 0.0582 | 0.1270 | 0.5342 | 8.4075 | -0.0071 | 0.0301 | 0.0087 | 0.0477 |
| ('V4-A1', 3600) | 50.0000 | 0.1439 | 0.0557 | -0.0107 | 6.1514 | 1.3354 | 0.0141 | 0.0495 | 0.2074 | 0.8997 | 9.1611 | -0.0185 | 0.0381 | 0.0196 | 0.0605 |
| ('vitl.decoder.w0411', 1200) | 50.0000 | 0.1364 | 0.0507 | -0.0910 | 5.7991 | 1.3681 | 0.0123 | -0.0050 | 0.1421 | 0.4601 | 5.6394 | 0.0055 | 0.0309 | 0.0249 | 0.0563 |
| ('vitl.decoder.w0411', 1800) | 50.0000 | 0.1366 | 0.0513 | -0.0964 | 6.0030 | 1.3591 | 0.0083 | -0.0046 | 0.1713 | 0.7928 | 6.8373 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| ('vitl.decoder.w0411', 2400) | 50.0000 | 0.1316 | 0.0503 | -0.0899 | 6.1299 | 1.3506 | 0.0058 | -0.0045 | 0.1647 | 1.1830 | 8.4180 | 0.0065 | 0.0249 | 0.0127 | -0.0265 |
| ('vitl.decoder.w0411', 3600) | 50.0000 | 0.1346 | 0.0509 | -0.0938 | 6.2411 | 1.3558 | 0.0081 | -0.0040 | 0.1318 | 2.0531 | 9.1674 | 0.0027 | 0.0370 | 0.0229 | 0.0464 |
| ('vitl.scale.s1', 1200) | 50.0000 | 0.1302 | 0.0508 | -0.0767 | 5.8826 | 1.3703 | 0.0138 | -0.0027 | 0.1422 | 0.4604 | 5.6394 | 0.0054 | 0.0310 | 0.0250 | 0.0396 |
| ('vitl.scale.s1', 1800) | 50.0000 | 0.1307 | 0.0514 | -0.0821 | 6.0910 | 1.3612 | 0.0098 | -0.0025 | 0.1715 | 0.8005 | 6.8373 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| ('vitl.scale.s1', 2400) | 50.0000 | 0.1258 | 0.0503 | -0.0756 | 6.2207 | 1.3527 | 0.0074 | -0.0024 | 0.1648 | 1.1782 | 8.4159 | 0.0065 | 0.0250 | 0.0127 | -0.0202 |
| ('vitl.scale.s1', 3600) | 50.0000 | 0.1289 | 0.0510 | -0.0796 | 6.3345 | 1.3579 | 0.0096 | -0.0021 | 0.1317 | 2.0494 | 9.1674 | 0.0025 | 0.0370 | 0.0227 | 0.0190 |

Known camera:

|  | n | raw_geo | aligned_geo | mean_log_scale_ratio | paired_dlogscale_vs_1800_mean | paired_rel_change_aligned_vs_1800 |
|---|---|---|---|---|---|---|
| ('A.vitb', 1200) | 50.0000 | 0.1350 | 0.0622 | 0.0036 | -0.0137 | 0.0509 |
| ('A.vitb', 1800) | 50.0000 | 0.1311 | 0.0603 | 0.0173 | 0.0000 | 0.0000 |
| ('A.vitb', 2400) | 50.0000 | 0.1303 | 0.0611 | 0.0233 | 0.0060 | 0.0095 |
| ('A.vitb', 3600) | 50.0000 | 0.1304 | 0.0614 | 0.0264 | 0.0091 | 0.0541 |
| ('A.vitl', 1200) | 50.0000 | 0.1071 | 0.0533 | -0.0123 | -0.0034 | 0.0473 |
| ('A.vitl', 1800) | 50.0000 | 0.1049 | 0.0528 | -0.0089 | 0.0000 | 0.0000 |
| ('A.vitl', 2400) | 50.0000 | 0.1037 | 0.0522 | 0.0003 | 0.0092 | 0.0159 |
| ('A.vitl', 3600) | 50.0000 | 0.1037 | 0.0526 | -0.0073 | 0.0016 | 0.0356 |
| ('V4-A1', 1200) | 50.0000 | 0.1596 | 0.0622 | 0.0768 | -0.0079 | 0.0509 |
| ('V4-A1', 1800) | 50.0000 | 0.1464 | 0.0603 | 0.0848 | 0.0000 | 0.0000 |
| ('V4-A1', 2400) | 50.0000 | 0.1491 | 0.0611 | 0.0846 | -0.0001 | 0.0095 |
| ('V4-A1', 3600) | 50.0000 | 0.1463 | 0.0614 | 0.0790 | -0.0057 | 0.0541 |
| ('vitl.decoder.w0411', 1200) | 50.0000 | 0.1194 | 0.0533 | -0.0280 | -0.0036 | 0.0468 |
| ('vitl.decoder.w0411', 1800) | 50.0000 | 0.1171 | 0.0528 | -0.0244 | 0.0000 | 0.0000 |
| ('vitl.decoder.w0411', 2400) | 50.0000 | 0.1150 | 0.0523 | -0.0151 | 0.0093 | 0.0156 |
| ('vitl.decoder.w0411', 3600) | 50.0000 | 0.1142 | 0.0527 | -0.0223 | 0.0021 | 0.0355 |
| ('vitl.scale.s1', 1200) | 50.0000 | 0.1153 | 0.0533 | -0.0150 | -0.0036 | 0.0473 |
| ('vitl.scale.s1', 1800) | 50.0000 | 0.1127 | 0.0528 | -0.0114 | 0.0000 | 0.0000 |
| ('vitl.scale.s1', 2400) | 50.0000 | 0.1112 | 0.0522 | -0.0021 | 0.0093 | 0.0159 |
| ('vitl.scale.s1', 3600) | 50.0000 | 0.1105 | 0.0526 | -0.0094 | 0.0020 | 0.0356 |

(`paired_*` are mean per-image differences against the 1,800-token run of the same checkpoint and image.) Figure: `figures/d004_token_sensitivity.png`. The metric-scale head output rises with tokens (+1.9 % at 2,400, +3.2 % at 3,600 vs 1,800; −2.9 % at 1,200) but the solved focal (≤ 0.9 %) and shift change so that the net depth scale of the pretrained models moves ≤ 0.6 % on average; per-image net scale scatter is sd 2.5–3.7 % (ViT-L) and 3.3–5.6 % (ViT-B). Aligned AbsRel differs from 1,800 by +1.3 % (2,400) and +2.3 % (3,600) per image (ViT-L) while domain-mean geometric means are within ±2 % with mixed sign: no budget is clearly better for shape. Raw composite is lowest at 2,400 (−4 % vs 1,800 for A.vitl, driven by DIODE-indoor and ETH3D scale noise; KITTI gets worse with tokens: 0.1044 / 0.1203 / 0.1206 / 0.1332 at 1,200…3,600). Edge metrics are non-monotonic across budgets and rest on 24 ETH3D images plus KITTI — inconclusive. **Token count changes metric scale less than local geometry's noise level and neither changes by more than a few percent.**

### D.9 Boundary and local-geometry attribution (D005)

Edges (neighbour log-depth jump > 0.1; 2-px tolerance band) exist only in KITTI (40/40, sparse LiDAR GT, edge F1 ≈ 0.06) and 24/40 ETH3D images; none of the NYU/DIODE cohort images has a GT jump above the threshold (their dense depth is smooth at this threshold), so boundary conclusions are limited to KITTI/ETH3D. Raw vs median-aligned boundary AbsRel (unknown camera):

|  | n_with_edges | edge_abs_rel | edge_abs_rel_aligned | edge_f1 | normal_err_deg |
|---|---|---|---|---|---|
| ('kitti', 'A.vitl') | 40.0000 | 0.1307 | 0.0929 | 0.0649 | 36.4617 |
| ('kitti', 'vitl.scale.s1') | 40.0000 | 0.1410 | 0.0929 | 0.0649 | 36.4617 |
| ('kitti', 'vitl.decoder.w0411') | 40.0000 | 0.1575 | 0.0928 | 0.0649 | 36.4638 |
| ('kitti', 'A.vitb') | 40.0000 | 0.1620 | 0.1073 | 0.0607 | 37.0614 |
| ('kitti', 'V4-A1') | 40.0000 | 0.1253 | 0.1073 | 0.0607 | 37.0614 |
| ('eth3d', 'A.vitl') | 24.0000 | 0.1805 | 0.1769 | 0.0396 | 17.2987 |
| ('eth3d', 'vitl.scale.s1') | 24.0000 | 0.1784 | 0.1769 | 0.0396 | 17.2987 |
| ('eth3d', 'vitl.decoder.w0411') | 24.0000 | 0.1782 | 0.1768 | 0.0395 | 17.3038 |
| ('eth3d', 'A.vitb') | 24.0000 | 0.2421 | 0.1984 | 0.0337 | 18.8223 |
| ('eth3d', 'V4-A1') | 24.0000 | 0.3864 | 0.1984 | 0.0337 | 18.8223 |

For the decoder on KITTI the raw boundary AbsRel is +11.7 % worse than A.vitl (0.1575 vs 0.1410) but the aligned boundary AbsRel is identical (0.0928 vs 0.0929), edge F1 identical (0.0649 both) and normal error identical (36.46°). **The apparent boundary degradation of the V5 decoder is entirely image-scale error.** ETH3D aligned edge AbsRel 0.1768 vs 0.1769. Edge F1 is computed on log differences and is scale-invariant by construction; edge AbsRel is not. Representative examples (consistent colour ranges; `figures/d005_representative_examples.png`, data in `figures/d005_representative_examples_data.npz`): accurate-geometry/wrong-scale (DIODE-indoor #15: A.vitl raw 0.6025, aligned 0.0834); wrong geometry (DIODE-outdoor #34: aligned 0.6012; sparse GT, tree/sky); decoder best/worst vs A.vitl (ETH3D #25: 0.352 → 0.289, aligned 0.041 both; DIODE-outdoor #12: 0.058 → 0.113, aligned 0.034 both); V4-A1 best/worst vs A.vitb (DIODE-indoor #9: 0.273 → 0.026; ETH3D #39: 0.168 → 0.617). In all six the aligned error is unchanged by the adaptation. No invalid-prediction example exists in this cohort. Depth-binned errors (`experiments/D002_decomposition/error_vs_depth.csv`, `figures/d002_error_vs_depth.png`) show the bias is depth-dependent but the cohort has too few far-range bins to quantify a tilt.

Near/far, thin-structure and low-texture subsets were **not** analysed beyond the depth bins (no masks for them in the archives).

### D.10 Invalid predictions and failures

|  | images | images_with_invalid_gt_px | images_with_z_le_0 | max_z_nonpositive_px | min_focal | max_focal | min_shift | max_shift |
|---|---|---|---|---|---|---|---|---|
| ('A.vitb', 'known') | 200.0000 | 0.0000 | 0.0000 | 0.0000 | 0.9130 | 2.0650 | -0.2240 | 0.9700 |
| ('A.vitb', 'unknown') | 200.0000 | 0.0000 | 0.0000 | 0.0000 | 0.7640 | 2.2740 | -0.2450 | 0.4200 |
| ('A.vitl', 'known') | 200.0000 | 0.0000 | 0.0000 | 0.0000 | 0.9130 | 2.0650 | -0.2230 | 0.7440 |
| ('A.vitl', 'unknown') | 200.0000 | 0.0000 | 0.0000 | 0.0000 | 0.7110 | 2.1510 | -0.3440 | 0.3450 |
| ('V4-A1', 'known') | 200.0000 | 0.0000 | 0.0000 | 0.0000 | 0.9130 | 2.0650 | -0.2240 | 0.9700 |
| ('V4-A1', 'unknown') | 200.0000 | 0.0000 | 0.0000 | 0.0000 | 0.7640 | 2.2740 | -0.2450 | 0.4200 |
| ('vitl.decoder.w0411', 'known') | 200.0000 | 0.0000 | 0.0000 | 0.0000 | 0.9130 | 2.0650 | -0.2240 | 0.7420 |
| ('vitl.decoder.w0411', 'unknown') | 200.0000 | 0.0000 | 0.0000 | 0.0000 | 0.7090 | 2.1490 | -0.3470 | 0.3440 |
| ('vitl.scale.s1', 'known') | 200.0000 | 0.0000 | 0.0000 | 0.0000 | 0.9130 | 2.0650 | -0.2230 | 0.7440 |
| ('vitl.scale.s1', 'unknown') | 200.0000 | 0.0000 | 0.0000 | 0.0000 | 0.7110 | 2.1510 | -0.3440 | 0.3450 |

No failures, no excluded images (every image has ≥ 10 valid GT pixels), no solver exceptions in the cohort runs.

---

## E. Mathematical analysis

### E.1 Model and error decomposition
Per image, D(u) = s_m · (z̃(u) + t) · exp(δ_g + c(u)), where z̃ = point-map z, t = solved shift, s_m = metric scale head, δ_g = global correction, c = centered local correction (absent in all available weights). With r(u) = log D(u) − log g(u) = [log(z̃+t) − log g + log s_m] + δ_g + c, the image-level scale component is r̄ = median_u r(u); AbsRel(δ) ≈ mean|e^{r+δ} − 1|. Raw AbsRel = shape term (fixed by z̃, t) + scale term (r̄, δ_g); the oracle intervention removes r̄ only.

### E.2 Focal → depth scale (a structural coupling, measured and derived)
MoGe's solver fits f·xy/(z_pred+t) ≈ uv. If the point map obeys xy = uv·z_true/f₀ and z_pred = z_true − t₀, then with a focal f = f₀(1+ε) the best constant shift satisfies t ≈ t₀ + ε·z̄ (z̄ a fit-weighted mean depth), hence z_pred + t = z_true + ε·z̄ and the depth scale error at a pixel is ε·z̄/z(u). Synthetic median(z+t̂)/z_true = 1 + 0.88ε (e.g. +10 % focal → +8.8 %); real images: elasticity 0.74–0.87. Both the *known-camera* path (wrong given focal) and the *unknown-camera* path (wrong estimated focal) therefore turn a focal error almost 1:1 into a global depth-scale error. Consequences: (a) the scale head s_m is not the only scale carrier; (b) a global head that corrects log depth after the solver has to know the focal error to correct it; (c) a bounded global head that ignores K (as measured) cannot fix a DIODE-like −19 % focal bias.

### E.3 Optimal scalars (ORACLE)
For one image with pixels (p_i, g_i): a_i = p_i/g_i.
- AbsRel: f(s) = mean|s a_i − 1| = (1/n)Σ a_i |s − 1/a_i| → s* = weighted median of g_i/p_i with weights p_i/g_i (tilted toward smaller s, i.e. toward under-prediction of far/over-predicted pixels).
- SqRel: Σ(s p − g)p/g = 0 → s* = Σp / Σ(p²/g). RMSE: s* = Σ p g / Σ p². Log-L2: s* = exp(mean(log g − log p)); log-L1: exp(median(log g − log p)).
Verified against `scipy.optimize.minimize_scalar` (`test_closed_forms_match_numerical_minimisation`, tolerance 1e-3 in s).
Composite AbsRel after the per-image optimum: AbsRel-opt 0.0417 (A.vitl) < median-aligned 0.0454; the RMSE-optimal scalar gives 0.053 AbsRel on DIODE-indoor (vs 0.038 for the AbsRel-optimal) because far pixels dominate, and the log-L2-optimal 0.045.

### E.4 Loss behaviour in log-scale correction δ
Let r_i = log(p_i/g_i), e_i(δ) = e^{r_i+δ} − 1, l_i = r_i + δ.

| Loss | Value | ∂/∂δ |
|---|---|---|
| AbsRel | mean\|e\| | mean sign(e) e^{r+δ} |
| SmoothL1_β (follow-up, β = 0.05) | mean ρ_β(e), ρ = e²/2β (\|e\|<β), \|e\|−β/2 | mean clip(e/β,−1,1) e^{r+δ} |
| squared relative | mean e² | 2 mean e e^{r+δ} |
| log-L1 | mean\|l\| | mean sign(l) |
| log-Huber | mean ρ_β(l) | mean clip(l/β,−1,1) |
| log-L2 | mean l² | 2 mean l |

*Symmetric multiplicative errors.* Over- vs under-estimation by factor k: |e| = k−1 vs 1−1/k, ratio exactly k (AbsRel over/under = 1.05, 1.10, 1.25, 1.50, 2.00 for k = 1.05…2.0; SmoothL1 ratio slightly smaller). Log losses are exactly symmetric.

| k | absrel:under | absrel:over | absrel_over/under | smoothl1_rel:under | smoothl1_rel:over | log_l1:under | log_l1:over |
|---|---|---|---|---|---|---|---|
| 1.05 | 0.0476 | 0.0500 | 1.0500 | 0.0227 | 0.0250 | 0.0488 | 0.0488 |
| 1.1 | 0.0909 | 0.1000 | 1.1000 | 0.0659 | 0.0750 | 0.0953 | 0.0953 |
| 1.25 | 0.2000 | 0.2500 | 1.2500 | 0.1750 | 0.2250 | 0.2231 | 0.2231 |
| 1.5 | 0.3333 | 0.5000 | 1.5000 | 0.3083 | 0.4750 | 0.4055 | 0.4055 |
| 2.0 | 0.5000 | 1.0000 | 2.0000 | 0.4750 | 0.9750 | 0.6931 | 0.6931 |

*Optimal δ under uncertainty.* If r ~ N(m, σ²): AbsRel minimiser δ* = −(m + σ²) (tilting by e^{r} moves the mean to m+σ²); squared relative: δ* = −m − 1.5σ²; log-L1/Huber/L2: δ* = −m. Numerically (r ~ N(0,σ²), 100k samples, bounded Brent; columns are argmin δ):

| sigma | theory_absrel | absrel | smoothl1_rel | sq_rel_err | theory_sq_rel_err | log_l1 | log_huber | log_l2 | absrel_at_0 | absrel_at_opt |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.02 | -0.0004 | -0.0003 | -0.0006 | -0.0006 | -0.0006 | 0.0001 | 0.0000 | 0.0000 | 0.0160 | 0.0160 |
| 0.05 | -0.0025 | -0.0023 | -0.0029 | -0.0037 | -0.0038 | 0.0002 | 0.0000 | 0.0000 | 0.0399 | 0.0399 |
| 0.1 | -0.0100 | -0.0100 | -0.0104 | -0.0149 | -0.0150 | 0.0004 | -0.0000 | 0.0001 | 0.0800 | 0.0797 |
| 0.15 | -0.0225 | -0.0226 | -0.0230 | -0.0336 | -0.0337 | 0.0006 | 0.0001 | 0.0001 | 0.1206 | 0.1192 |
| 0.2 | -0.0400 | -0.0404 | -0.0406 | -0.0598 | -0.0600 | 0.0008 | 0.0003 | 0.0002 | 0.1617 | 0.1585 |
| 0.3 | -0.0900 | -0.0909 | -0.0913 | -0.1347 | -0.1350 | 0.0012 | 0.0007 | 0.0003 | 0.2466 | 0.2357 |
| 0.4 | -0.1600 | -0.1614 | -0.1617 | -0.2398 | -0.2400 | 0.0017 | 0.0011 | 0.0004 | 0.3366 | 0.3106 |
| 0.5 | -0.2500 | -0.2520 | -0.2517 | -0.3751 | -0.3750 | 0.0021 | 0.0016 | 0.0005 | 0.4337 | 0.3824 |

AbsRel and SmoothL1 (β = 0.05) agree with −σ² to ≤ 0.002 at σ = 0.5; squared relative error with −1.5σ² to ≤ 0.001; every log loss returns ≈ 0 (≤ 0.0021). Hence relative-error losses *systematically favour smaller predicted depth under uncertainty, by −σ²*, and this is exactly what minimises expected AbsRel — it is the Bayes-optimal point decision for that metric, not a defect of the objective. The log losses would produce the median log scale, which is *worse* in expected AbsRel (0.0800 → 0.0797 at σ = 0.1; 0.4337 → 0.3824 at σ = 0.5). **Symmetric log loss does not improve AbsRel**; it would remove the −σ² bias at a cost in the metric. Non-Gaussian targets (argmin δ of each loss; the table lists mean/median of −r for reference):

|  | absrel | smoothl1_rel | sq_rel_err | log_l1 | log_huber | log_l2 | median_logratio_neg | mean_logratio_neg |
|---|---|---|---|---|---|---|---|---|
| bimodal_pm0.2 | -0.1716 | -0.1596 | -0.0595 | -0.0003 | -0.0004 | -0.0000 | 0.0049 | -0.0000 |
| right_skew_logexp | 0.0275 | 0.0249 | -0.0464 | 0.0460 | 0.0434 | -0.0006 | 0.0460 | -0.0006 |
| heavy_tail_t3 | -0.0101 | -0.0110 | -0.2150 | -0.0001 | -0.0002 | -0.0002 | -0.0001 | -0.0002 |
| ambiguity_0.6/0.4 | 0.0656 | 0.0395 | -0.0706 | 0.1209 | 0.1084 | -0.0100 | 0.1209 | -0.0100 |

For a skewed or two-component target the AbsRel optimum moves a long way from the median (e.g. skewed-exp: +0.0275 AbsRel vs +0.046 median; 60/40 ambiguity: +0.066 vs +0.121), i.e. the objective is sensitive to the *shape* of the target distribution, so a single regressed number is a poor summary under ambiguity (relevant for §J).

*Recovered per-image data* (A.vitl/A.vitb base, 8,192-pixel samples per image; δ-optimal for each loss computed on each image; across-image σ is the std of the per-image log-L1 optimum):

|  | n | mean_delta_logl1(median-aligned) | mean_delta_absrel | mean_delta_smoothl1 | within_image_tilt(absrel-logl1) | across_image_sigma_of_oracle_logscale | minus_sigma2_prediction | mean_pixel_std_logratio |
|---|---|---|---|---|---|---|---|---|
| A.vitb/diode_indoor | 40.0000 | 0.1144 | 0.1072 | 0.1109 | -0.0072 | 0.1860 | -0.0346 | 0.0789 |
| A.vitb/diode_outdoor | 40.0000 | 0.0353 | 0.0311 | 0.0294 | -0.0042 | 0.2011 | -0.0404 | 0.1155 |
| A.vitb/eth3d | 40.0000 | -0.0097 | -0.0121 | -0.0139 | -0.0024 | 0.1715 | -0.0294 | 0.0586 |
| A.vitb/kitti | 40.0000 | 0.1319 | 0.1288 | 0.1286 | -0.0031 | 0.0698 | -0.0049 | 0.0819 |
| A.vitb/nyu | 40.0000 | 0.0222 | 0.0195 | 0.0182 | -0.0027 | 0.0773 | -0.0060 | 0.0782 |
| A.vitl/diode_indoor | 40.0000 | 0.1790 | 0.1768 | 0.1779 | -0.0022 | 0.2163 | -0.0468 | 0.0634 |
| A.vitl/diode_outdoor | 40.0000 | 0.1073 | 0.1023 | 0.1018 | -0.0050 | 0.1504 | -0.0226 | 0.1129 |
| A.vitl/eth3d | 40.0000 | 0.0292 | 0.0274 | 0.0250 | -0.0018 | 0.1385 | -0.0192 | 0.0493 |
| A.vitl/kitti | 40.0000 | 0.0964 | 0.0942 | 0.0927 | -0.0022 | 0.0657 | -0.0043 | 0.0726 |
| A.vitl/nyu | 40.0000 | 0.0255 | 0.0239 | 0.0236 | -0.0016 | 0.0661 | -0.0044 | 0.0730 |

The within-image tilt (AbsRel-opt minus log-L1-opt) is −0.0016 … −0.0072 (pixel-level spread 0.05–0.12 → −σ_px² of the same order). The across-image spread of the oracle correction is 0.066–0.216, so *if the head only knew the domain*, its AbsRel-optimal output would sit −σ² = −0.004 (KITTI, NYU) … −0.047 (DIODE-indoor) below the median oracle; for KITTI the median oracle is +0.090. Measured head mean on KITTI = −0.020 (scale.s1), −0.027 (decoder). Loss asymmetry explains about 0.004–0.005 of a ≥ 0.11 gap on KITTI.

*Sparse GT masks and supervision weight.* Per-image weights in the follow-up objective are equal (mean over each image's mask), but the *information* per image differs: valid GT pixels per image (min/median/max): KITTI 13k/75k/119k; DIODE-outdoor 48k/322k/770k; ETH3D 0.59M/1.95M/2.61M. Top-1 scene share of valid pixels in the 40-image cohorts: 34 % (DIODE-indoor, 3 scenes), 46 % (DIODE-outdoor, 3 scenes), 8 % (KITTI), 11 % (ETH3D); the follow-up training cohort used 2 scene groups per domain, so each scene dominates its domain's gradient. In training, with 4,715 DIODE-indoor and 9,172 outdoor images from 17 training scenes [historical] the head can fit scene identity.

*Centering on the actual evaluated mask.* The V5 centering enforces zero *full-grid* mean of the local correction. For a proposal proportional to log depth (the typical depth-correlated correction), the mean over the GT mask differs from the full-grid mean by (|Δ| in log-depth units per unit amplitude): DIODE-indoor 0.015, NYU 0.065, ETH3D 0.096, KITTI 0.204, DIODE-outdoor 0.219 (mean |·|; max 0.73):

| domain | mask_frac | leak_mean | leak_abs_mean | leak_abs_max | leak_norm_abs |
|---|---|---|---|---|---|
| diode_indoor | 0.869 | 0.010 | 0.015 | 0.062 | 0.053 |
| diode_outdoor | 0.454 | -0.058 | 0.219 | 0.729 | 0.390 |
| eth3d | 0.684 | -0.066 | 0.096 | 0.484 | 0.162 |
| kitti | 0.155 | -0.183 | 0.204 | 0.545 | 0.265 |
| nyu | 0.837 | -0.056 | 0.065 | 0.402 | 0.132 |

So a "mean-zero" local correction with amplitude B_l = 0.035–0.25 leaks up to 0.007–0.05 (KITTI-like) into the scale measured on the evaluated mask: centering over the full grid does not separate scale from geometry where the GT covers 15 % of the grid (KITTI).

### E.5 Predictability and distributional readouts (definitions)
y = −log(median p/median g) (positive = base too small). A decision δ applied to an image whose true needed correction is y has scale-only AbsRel ≈ |e^{δ−y} − 1| (shape ignored; realized values use the stored pixels). With a predictive distribution q(y): AbsRel-optimal δ* = median of the density ∝ q(y)e^{−y} (for Gaussian q: m − σ²); E[scale] readout log E e^{y} = m + σ²/2 is the wrong direction (+σ²/2 vs −σ²: 1.5σ² apart); exp E[log] = median for symmetric q.

---

## F. Root causes

### F.1 Confirmed (measured here)
1. **V5 ViT-L adaptations leave geometry unchanged and modify only the per-image scalar** (aligned −0.06 %…0.00 %; swap tables). Any claimed local-shape gain of the decoder/LoRA/joint candidates is not present at the level of resolution of this cohort.
2. **δ_g is uninformative / wrong-signed** (corr −0.06/−0.10; sign 47 %/46 %; magnitude std 0.02 vs oracle 0.15), mean δ_g −0.001…−0.003 against mean oracle +0.089/+0.101. Its domain means (decoder) are +0.024 (NYU) … −0.027 (KITTI): it reproduces a small indoor-like offset and applies it everywhere.
3. **Base MoGe-2 at this protocol under-predicts depth in all five domains** and image-level scale explains 46–81 % of raw AbsRel; the composite oracle-scalar AbsRel is 0.0417.
4. **Focal estimation → depth scale** (elasticity 0.74–0.87; DIODE focal biased −19 %/−11 %). KITTI's bias is not focal (−0.080 with true K).
5. **Camera features do nothing** in the ViT-L heads (|Δδ_g| ≤ 0.002 for ±20 % fx, ±5 % cx) and little in A1 (mean 0.006, max 0.024 for true K vs none).
6. **LM solver defect** reproduced on synthetic data (start at t = 0, no feasibility), with the historical symptom (focal ≈ 0 and many z + t ≤ 0 pixels) and fixed by the constrained solver; no occurrence on real images for the available weights.
7. **Selection**: r = 0.914 dev–confirmation over 439 qualifiers; selected-step histogram {128: 402, 0: 92, 256: 37}; best-by-confirmation (`w0411`, dev −4.23 %, conf −4.39 %) vs best-by-development (`w0057`, dev −4.63 %, conf −4.13 %); the winner's advantage over the median qualifier 1.13 pp = 2.9 SD of the qualifier distribution; qualifiers' development aligned (shape) point changes lie within [−0.11 %, +0.04 %] (median −0.018 %). The reported development/confirmation "gains" are image-scale shifts on indoor/synthetic data.
8. **Loss asymmetry** is −σ² (verified) and is small for KITTI (≤ 0.005).
9. **Token budget** effects on the pretrained models are ≤ 3 % per image and ≤ 0.6 % in mean depth scale.
10. **Boundary degradation of the decoder is scale-only** on KITTI/ETH3D.
11. **A1's gain/loss pattern is a scale effect**: aligned unchanged (0.0517 for both), raw KITTI −35 %, ETH3D +111 %; its δ_g mean by domain is +0.075 KITTI, +0.216 ETH3D while the oracle is +0.134 and −0.014.

### F.2 Strongly supported
- **The −30 % KITTI regression of the V5 selection winner is the head applying an indoor-trained scale offset to an outdoor domain where the base already under-predicts** (δ_g −0.027 vs oracle +0.118 on KITTI for the decoder; 100 % of KITTI cohort images worse). The training mix contained NYU 567, DIODE 4,715 indoor / 9,172 outdoor [historical] with 2 scene groups per domain in development.
- **Known-camera collapses (AbsRel 2.6–35 [historical]) cannot originate in the bounded heads** (max factor e^{0.95}); they most plausibly originate in the adapted base/solver outputs (shift divergence: the synthetic known-focal failure produces shift errors up to 466 and depth ×0.25). Unreproduced.
- **Domain-incompatible scale corrections**: the oracle domain means (+0.032, +0.179, +0.111, +0.097, +0.026) differ by 7× and a single bounded constant (or any camera-blind head) cannot serve all; the best domain-free constant (global mean) helps KITTI (0.1025 → 0.0736) and hurts NYU (0.0686 → 0.0951) and ETH3D (0.1095 → 0.1400).

### F.3 Plausible but unverified
- The 2,400/1,800 training/evaluation token mismatch in the original V5 contributed to the original winner's degradation (the pretrained model is insensitive; adapted weights not available).
- Training on randomly known/unknown cameras (`known_camera_prob 0.5`) with a head that does not use K blends two incompatible base-scale regimes (known and unknown differ by +0.07 mean log scale), shrinking δ_g toward the mean.
- The 0.05·mean(δ_g²) penalty plus gradient clipping at 0.5 and 128–192 selected steps keep δ_g near zero; step-128 selection in 402/439 windows is consistent with early saturation on a signal-free target.
- A local branch is useless unless scale is first corrected (cannot test).
- DIODE's focal bias is a regression-to-the-prior effect of FOV ambiguity (slope 0.83 across cameras).

### F.4 Unresolved
- Whether any image feature predicts the oracle scale across scenes: probes on pooled CLS/neck features (n = 200, 5 cameras) fail scene-grouped CV (rmse 0.151–0.154 vs domain-mean baseline 0.152; leave-one-domain-out 0.159), but n is small and confounded; this is a *negative power-limited* result, not proof of absence.
- The size of the interaction between solver focal noise and head correction in the original (unavailable) weights.
- Real-outdoor behaviour on fresh data (all numbers are exposed benchmarks).
- Why A1's head predicts +0.216 on ETH3D (an out-of-distribution camera/resolution?); the ETH3D images are 2048×1365 JPEGs of DSLR scenes, the head may key on image statistics.

---

## G. Architecture assessment

| Component | Verdict | Evidence |
|---|---|---|
| Base MoGe-2 (points head, mask head, encoder) | **Useful, keep frozen as geometry**. Aligned AbsRel 0.0454 (ViT-L), 0.0517 (ViT-B); adaptation never improved it | §D.2, §D.5 |
| Base metric-scale head `s_m` | **Weak / biased**: the dominant remaining error; KITTI −0.08 even with true K; DIODE-indoor rms 0.21 | §D.6 |
| Geometric solver (`recover_focal_shift`) | **Fragile and a structural scale carrier**. Failure with large positive shift; focal noise 5–11 % → 4–9 % scale noise; focal bias −19 % on DIODE | §D.7 |
| Constrained solver (new) | **Safe drop-in** on real data (≤ 1e-3 shift diff), fixes synthetic failures; not tied to accuracy | §D.7 |
| Global head δ_g (CLS + neck mean + base stats + cam₅) | **Ineffective** as trained (uncorrelated, camera-blind, ≈ 0 mean). Not harmful in principle (zero-init, bounded; |δ_g| ≤ 0.056) but it learned a non-transferable indoor offset | §D.4 |
| Bounded tanh output B_g | Not the limiting factor for ViT-L heads (|δ_g| ≤ 0.056 ≪ 0.25); **too small**: 11.5 % of oracle corrections exceed 0.25 and 0.5 % exceed 0.7 | §J |
| Local head / gate / centering | **Not evaluable** (no weights). Math: full-grid centering leaks up to 0.2×amplitude into the mask mean on sparse GT | §E.4 |
| Anchor (frozen-initial scale constraint) | Not evaluable directly. Behaviourally: adapted decoder differs from the pretrained base by < 2 % in scale and ≈ 0 in shape — the adaptation is nearly inert | §D.5 |
| Loss (relative SmoothL1, β = 0.05) | **Correct for AbsRel** (Bayes-optimal −σ² tilt), not the root cause; training signal is image-scale-only | §E.4 |
| Camera conditioning (cam₅ features) | **Ineffective**: no measurable effect on δ_g | §D.7 |
| Selection procedure | **Invalid for ranking** (dev–conf r = 0.914; 439/531 pass) | §F.1 |

---

## H. Recommended fixes (ranked by expected accuracy gain × evidence ÷ cost)

**H1. Make focal/field-of-view a first-class estimated quantity with explicit uncertainty, and stop letting the solver silently set scale.**
- Evidence: focal ↔ depth elasticity 0.74–0.87; solver focal −19 %/−11 % biased on DIODE, unknown-camera scale rms 0.176 vs 0.134 with true K; focal-term variance 0.0097 of 0.0231.
- Rationale: log D̂ = log s_m + log(z̃ + t̂(f̂)); a learned FOV head (trained with dataset intrinsics, which every training source here provides) removes the point-map-regression noise and shrinkage. Report f̂ with a predictive spread; propagate to scale.
- Files: `v4/gpsd.py::depth_from_output`, `cam_features_batch`; `v5/geometry.py` (new constrained solver as the shape/shift step); `v5/decomposition.py`.
- Implementation: (a) adopt `recover_focal_shift_robust` for shift; (b) add a small FOV regression head on pooled features trained with intrinsics (log f target; datasets with intrinsics: NYU, DIODE, KITTI-like, Hypersim); (c) provide f̂ to the solver in unknown-camera mode (known-camera mode already does).
- Data/training: frozen backbone, tiny head; features cached once (pooled CLS + neck mean: 2,048 floats/image); minutes on the MacBook.
- Ablations: solver-only fix vs + FOV head vs true K; scene-disjoint CV of FOV prediction (single-camera domains give no signal — need ≥ 20 distinct cameras).
- Success: unknown-camera focal log error sd within a camera < 3 %, bias < 3 % on held-out cameras; composite raw AbsRel (unknown) ≥ 8 % better than `A.vitl` with aligned unchanged (±0.5 %).
- Failure modes: FOV is ambiguous in a single image for unusual lenses; fewer than ~20 distinct training cameras overfits; DIODE-like narrow FOV extrapolation.

**H2. Replace "global head learns a correction from pooled features" with an explicit, camera-aware, scene-disjointly trained scale model on top of frozen features, evaluated against the oracle ladder.**
- Evidence: δ_g corr −0.06/−0.10 with oracle; prior-only correction recovers at most 13 % of the 65 % potential; pooled-feature ridge R² ≈ 0 on 200 images/5 cameras.
- Rationale: oracle scalar composite 0.0417 vs raw 0.1186 is the ceiling; to move toward it the model needs image-level, camera-level evidence (focal estimate, depth statistics, scene type) and many more distinct *scenes* (not images). Candidate inputs already computed: s_m, f̂, t̂, median/quantiles of log base depth, valid fraction, encoder CLS.
- Files: `v4/gpsd.py::GlobalCalibration/CorrectionHeads`, `v5/followup_training.py::_loss`.
- Proposal: a head with explicit inputs [log s_m, log f̂, t̂, log-depth quantiles, CLS] plus a *uncertainty output* (σ̂) and a **shrinkage-to-zero gate** (δ_g = 0 unless |μ̂|/σ̂ > τ); train with AbsRel-consistent objective; zero-init retained.
- Data: new scene-disjoint real indoor + outdoor cohorts with ≥ 100 scenes per domain; frozen features cached (~2 KB/image).
- Ablations: (i) constant offset, (ii) domain-mean oracle, (iii) head without camera, (iv) with focal/shift inputs, (v) with uncertainty gate; 3 seeds; scene-grouped CV.
- Success (pre-registered): composite raw AbsRel ≥ 10 % better than `A.vitl` on a fresh locked cohort, no domain worse by > 3 %, aligned within ±0.5 %, δ_g–oracle correlation ≥ 0.4 within each domain.
- Failure modes: head learns dataset identity (confound), scene scarcity, domain-incompatible corrections (§F.2).

**H3. Fix selection before any further training campaign (low cost, essential).**
- Evidence: §F.1.7.
- Implementation: `depthModelMax/v5/selection.py` (train | development ranking | single-shot confirmation gate | locked final; dedupe by SHA-256 and by (parent, dev score); `check_disjoint` for scenes and documented clones), tests in `tests/test_selection_stdlib.py`. Replace `followup.select` and `followup_window.shortlist` call sites.
- Success: ranking invariant to confirmation/final values (tested); enough independent scenes: ≥ 20 development and ≥ 20 confirmation scenes per domain (the old cohorts had 2).

**H4. Keep the base geometry frozen; treat decoder/LoRA/joint adaptation as a research control, not a candidate.**
- Evidence: aligned change −0.06 %…0 %; the adaptation shifts only s_m by −1.7 %; 439 qualifiers ±0.04 % aligned.
- Rationale/cost: removes 13 M–77 M trainable parameters and the selection noise, leaving a few-hundred-k parameter head. Revisit decoder adaptation only with a loss that has aligned/shape terms and a data source that actually exposes shape error.

**H5. Domain/camera-aware calibration range and mixed objective.**
- Evidence: 11.5 % of oracle corrections exceed ±0.25; DIODE-indoor 27.5 %. B_g = 0.25 cannot reach them.
- Proposal: B_g = 0.7 only behind the uncertainty gate (H2); use AbsRel-matched loss (keep SmoothL1(e)) for the *decision* and add a log-L1 auxiliary on the scale target to stabilise training (keeping the −σ² tilt only through the final readout).
- Success: no image with |δ_g| > 0.25 unless σ̂ < 0.1.

**H6. Distributional scale head (research option, see Section J).** Cheap to cache-train; do after H1/H2 baselines exist.

**H7. Local correction branch only after scale is fixed.** Use mask-aware centering (zero mean on the *supervised* mask during training and a mean-preserving projection at inference), compare on aligned metrics; start from the calibrated model. Expected gain unknown; evidence of need: aligned AbsRel 0.0454 is already near the oracle-scalar 0.0417 floor of scale effects; the boundary metrics show no local defect to fix except sparse-GT noise.

---

## I. Next-session experiment matrix

All from frozen `A.vitl` (ViT-L) and `A.vitb` initialization; features cached once at 1,800 tokens; fresh scene-grouped cohorts (Section J.5 candidates); selection via `selection.py`; every row is evaluated on development (ranking), confirmation (single gate), and a locked final that is never touched before freezing.

| ID | Initialization / trainable | Inputs | Loss | Data | Baselines | Evaluation |
|---|---|---|---|---|---|---|
| X1 | frozen A.vitl; none (solver swap only) | image | — | none | A.vitl with LM solver | raw/aligned AbsRel, focal error, invalid counts on cohort + synthetic suite; expect parity on healthy cases |
| X2 | frozen A.vitl; FOV head (≈ 0.1 M params) | CLS + neck mean | smooth-L1 on log f | datasets with intrinsics, ≥ 20 cameras | solver focal | within-camera focal sd, bias, depth-scale error with f̂ |
| X3 | frozen A.vitl; scale head v2 (inputs: log s_m, log f̂, t̂, depth quantiles, CLS) | cached | AbsRel-consistent SmoothL1 + log-L1 aux | scene-disjoint indoor+outdoor | zero, global constant, domain-mean oracle, existing `scale.s1` | composite raw vs A.vitl, per-domain regression ≤ 3 %, aligned ±0.5 %, corr(δ_g, oracle) |
| X4 | X3 + uncertainty output + abstention τ | same | NLL on y with Gaussian or K-bin | same | X3 | selective-risk curves, fraction corrected, worst-domain bias |
| X5 | X3 with K-bin distribution (K = 32, ±0.5) | same | cross-entropy on soft-binned y | same | X3 regression | AbsRel-optimal readout vs mean/median/mode (§J) |
| X6 | decoder adaptation control | image | X3 loss + aligned-shape term | same | X3 frozen backbone | shape effect (aligned AbsRel) |
| X7 | token control | image | — | cohort | 1,800 | confirm ≤ 3 % effect with the final head |

Pre-registered stops: abandon X5/X4 if X3's scene-grouped corr(δ_g, oracle) < 0.2 on the development scenes; do not pursue X6 unless the aligned term gives ≥ 1 % aligned improvement on development.

---

## J. Distributional research assessment (D008)

**Empirical oracle distribution y** (A.vitl base, unknown camera; n = 40 per domain):

|  | n | mean | std | iqr | skew | excess_kurtosis | frac_abs_gt_0.25(follow-up bound) | frac_abs_gt_0.7(A1/V5-default bound) | frac_abs_gt_0.10 | gmm_best_k |
|---|---|---|---|---|---|---|---|---|---|---|
| all | 200 | 0.089 | 0.152 | 0.146 | 1.320 | 6.199 | 0.115 | 0.005 | 0.470 | 2 |
| nyu | 40 | 0.032 | 0.064 | 0.071 | 0.699 | 1.016 | 0.000 | 0.000 | 0.125 | 1 |
| diode_indoor | 40 | 0.179 | 0.218 | 0.140 | 0.957 | 3.424 | 0.275 | 0.025 | 0.800 | 2 |
| diode_outdoor | 40 | 0.111 | 0.151 | 0.168 | 0.621 | 0.243 | 0.175 | 0.000 | 0.525 | 1 |
| kitti | 40 | 0.097 | 0.077 | 0.108 | 0.638 | 1.283 | 0.025 | 0.000 | 0.475 | 1 |
| eth3d | 40 | 0.026 | 0.136 | 0.157 | -0.075 | -0.018 | 0.100 | 0.000 | 0.425 | 1 |

Widths differ by 3.4× across domains (std 0.064 NYU … 0.218 DIODE-indoor; pooled 0.152), skew is positive in four of five domains (pooled 1.3, excess kurtosis 6.2 — heavy right tail from DIODE-indoor images up to +0.98). Pooled GMM BIC prefers 2 components; per-domain BIC prefers 1 except DIODE-indoor (2): **multimodality across images exists only through domain mixing and one scene-driven tail**, which does *not* establish conditional ambiguity of a single image.

**Bin support.** ±0.5 (32 bins; 0.031 log per bin) leaves 2.0 % of targets out of support, ±0.7 (32 bins) 0.5 %, ±0.7 with 64 bins 0.5 % (occupied 34 of 64 bins; discretisation error ≤ 0.011). The follow-up bound B_g = 0.25 would clip 11.5 % of images (27.5 % in DIODE-indoor).

**Readouts.** Synthetic distributions (δ ; expected scale-only AbsRel):

|  | gaussian_s0.15 | bimodal_60/40(-0.15,+0.25) | skewed_exp(0.15) |
|---|---|---|---|
| mean_scale (delta ; E AbsRel) | +0.011 ; 0.1226 | +0.030 ; 0.1975 | +0.012 ; 0.1116 |
| exp_mean_log (delta ; E AbsRel) | +0.000 ; 0.1209 | +0.010 ; 0.1896 | -0.000 ; 0.1064 |
| median (delta ; E AbsRel) | -0.000 ; 0.1209 | -0.121 ; 0.1449 | -0.047 ; 0.0952 |
| mode (delta ; E AbsRel) | -0.034 ; 0.1198 | -0.152 ; 0.1466 | -0.107 ; 0.1034 |
| absrel_optimal (delta ; E AbsRel) | -0.023 ; 0.1195 | -0.133 ; 0.1440 | -0.060 ; 0.0946 |

For a Gaussian the AbsRel-optimal readout is the median shifted by −σ² (δ = −0.0225 at σ = 0.15, E = 0.1195 vs 0.1209 for the median and 0.1226 for log E[e^y]); for the bimodal 60/40 case, expectation-type readouts (mean-scale, exp-mean-log) are 31–36 % worse than the median/AbsRel-optimal (0.190 / 0.198 vs 0.144), which land on the dominant mode; for a skewed target the AbsRel-optimal sits −0.06 vs median −0.047. **Mean of the distribution (E[scale] or exp E[log]) is a poor decision rule for AbsRel under bimodality; the decision rule should be the e^{−y}-tilted median.**

**Prior-only estimators on the real targets** (leave-scene-out predictive distribution from the other scenes, realized AbsRel on the held-out images; raw (no correction) = 0.1266; per-image oracle median alignment = 0.0472):

Domain known:

|  | nyu | diode_indoor | diode_outdoor | kitti | eth3d | mean |
|---|---|---|---|---|---|---|
| zero | 0.0686 | 0.1956 | 0.1569 | 0.1025 | 0.1095 | 0.1266 |
| mean_scale(log E exp y) | 0.0674 | 0.1568 | 0.1524 | 0.0743 | 0.1212 | 0.1144 |
| exp_mean_log(E y) | 0.0671 | 0.1504 | 0.1497 | 0.0739 | 0.1190 | 0.1120 |
| median | 0.0668 | 0.1504 | 0.1462 | 0.0737 | 0.1188 | 0.1111 |
| mode(kde) | 0.0666 | 0.1501 | 0.1475 | 0.0748 | 0.1144 | 0.1107 |
| absrel_optimal(min mean AbsRel) | 0.0657 | 0.1498 | 0.1477 | 0.0721 | 0.1153 | 0.1101 |

Pooled (domain unknown):

|  | nyu | diode_indoor | diode_outdoor | kitti | eth3d | mean |
|---|---|---|---|---|---|---|
| zero | 0.0686 | 0.1956 | 0.1569 | 0.1025 | 0.1095 | 0.1266 |
| mean_scale(log E exp y) | 0.1032 | 0.1521 | 0.1447 | 0.0744 | 0.1461 | 0.1241 |
| exp_mean_log(E y) | 0.0934 | 0.1558 | 0.1434 | 0.0729 | 0.1382 | 0.1207 |
| median | 0.0794 | 0.1639 | 0.1430 | 0.0736 | 0.1278 | 0.1176 |
| mode(kde) | 0.0741 | 0.1689 | 0.1441 | 0.0758 | 0.1216 | 0.1169 |
| absrel_optimal(min mean AbsRel) | 0.0747 | 0.1715 | 0.1433 | 0.0756 | 0.1218 | 0.1174 |

With domain known, every readout gives 0.110–0.114 (−10 % … −13 % vs raw); the AbsRel-optimal constant (0.1101) is best and the mean-scale readout worst (0.1144). Pooled with the domain unknown: 0.1169–0.1241 (−2 % … −8 %); the mode/median/AbsRel-optimal are within 0.0007 of each other and better than the mean readouts. So a *calibrated distribution* helps relative to a point mean-type readout only by a small margin when the prior is all that is known.

**Abstention / conservative correction.** A scene-grouped CV ridge probe on pooled features (PCA 32) applied only when |predicted correction| > τ·residual-sd:

| tau | fraction_corrected | mean_absrel | mean_absrel_raw |
|---|---|---|---|
| 0.0 | 1.0000 | 0.1203 | 0.1266 |
| 0.25 | 0.8900 | 0.1208 | 0.1266 |
| 0.5 | 0.7150 | 0.1253 | 0.1266 |
| 0.75 | 0.0700 | 0.1251 | 0.1266 |
| 1.0 | 0.0150 | 0.1249 | 0.1266 |
| 1.5 | 0.0000 | 0.1266 | 0.1266 |
| 2.0 | 0.0000 | 0.1266 | 0.1266 |

The probe predicts near-zero corrections (residual sd 0.153 ≈ target sd); raising τ only moves the result monotonically from the full-correction value (0.1203) toward the raw value (0.1266); there is no operating point where abstaining beats correcting everything, and the probe never approaches the domain prior (0.1100); it is not informative enough for useful abstention. Probes (all scene-grouped CV, y target, unit: log scale; AbsRel computed after applying the predicted correction to 8,192-pixel samples; 200 images):

|  | rmse_logscale | mean_absrel_after | corr_pred_y |
|---|---|---|---|
| zero_correction(raw) | 0.1757 | 0.1266 |  |
| global_mean_cv | 0.1566 | 0.1232 | -0.2719 |
| domain_label_mean_cv(oracle-domain) | 0.1518 | 0.1140 | 0.1604 |
| scalar_features_ridge_cv | 0.1655 | 0.1297 | 0.0354 |
| pooled_cls+neck0_ridge_cv | 0.1514 | 0.1165 | 0.1396 |
| pooled_cls+neck0_pca32_ridge_cv | 0.1535 | 0.1203 | 0.0436 |
| scalar+pooled_pca32_ridge_cv | 0.1535 | 0.1203 | 0.0437 |
| oracle_median_alignment(per-image, upper bound) | 0.0000 | 0.0472 | 1.0000 |
| pooled_pca32_ridge_leave_one_DOMAIN_out | 0.1593 | 0.1269 | -0.2704 |

Feature correlations with y (Pearson; rows = scalar features of the base, columns = scope; blank = constant feature): pooled correlations are ≈ 0 (|r| ≤ 0.18) but within domains the solver's focal and shift correlate strongly and consistently negatively with y (focal r = −0.35…−0.72, shift −0.40…−0.71) while the metric-scale head and log base median depth flip sign between domains (+0.40/+0.29 DIODE-outdoor, +0.23/+0.05 KITTI, negative elsewhere): see `figures/d007_feature_correlations.png`.

|  | all | nyu | diode_indoor | diode_outdoor | kitti | eth3d |
|---|---|---|---|---|---|---|
| log_scale_head | -0.08 | -0.30 | -0.32 | 0.40 | 0.23 | -0.40 |
| focal | 0.12 | -0.72 | -0.35 | -0.55 | -0.70 | -0.48 |
| shift | 0.10 | -0.71 | -0.40 | -0.44 | -0.69 | -0.62 |
| z_median | 0.04 | -0.20 | -0.25 | 0.02 | -0.14 | -0.34 |
| log_base_median_depth | -0.07 | -0.32 | -0.33 | 0.29 | 0.05 | -0.45 |
| model_valid_frac | -0.18 |  |  | -0.49 | -0.05 | 0.19 |
| aspect | 0.01 |  |  |  | 0.05 | -0.01 |

**Assessment.**
- *Is a distribution useful beyond a deterministic scale?* Yes in principle: the y distribution is wide (sd 0.152), right-skewed, with 11.5 % beyond ±0.25, and the AbsRel decision depends on its shape; a point regressor trained with a symmetric loss lands on the median, one trained with the follow-up loss on the −σ²-tilted median, and expected-value readouts are worse under skew/bimodality (synthetic differences 3–37 %). *But the real evidence for conditional (single-image) ambiguity is absent*: cross-image multimodality is explained by domains; the available features do not predict y, so residual width = marginal width and a distribution would mostly reproduce the prior.
- *Is uncertainty-aware correction supported?* Not yet. One exception: within a camera the estimated focal explains 12–52 % of the variance of y, so a *focal-normalised* scale would already remove part of the spread, but without knowing the camera the model cannot tell focal noise from a real focal difference. Otherwise: abstention on the current probe gives ≤ 0.5 pp; conservative correction toward 0 is already what the trained head does (and it is wrong on KITTI). The abstention idea needs an informative predictor first (H1/H2).
- *Spatial aggregation* (per-pixel/per-region scale distributions) is not testable here: no local branch weights and the focal/scale errors are global by construction (focal→depth elasticity ≈ 0.8 multiplicative across the image). Not supported.
- **Recommendation:** do **not** implement the distributional head first. Implement X1–X3 (solver, FOV head, informative scale head) and cache features; then run X5 as a cheap comparison (K-bin head ≈ the same 140 k parameters; train in minutes on cached features). The AbsRel-tilted median readout is mandatory for any distributional head. No novelty or performance claim is made.

### J.5 Fresh dataset candidates for the next campaign (accessibility checked this session)
| Candidate | Domain | What was verified | Not verified |
|---|---|---|---|
| Argoverse 2 Sensor | outdoor urban, 7 ring cameras + LiDAR + calibration | `s3://argoverse/datasets/av2/sensor/{train,val,test}/<log-uuid>/` is anonymously listable over HTTPS; per-log prefixes; one val log ≈ 320 frames × 96–135 MB per ring camera; intrinsics files per log (selective per-log/per-camera download is feasible) | licence text (commonly cited as CC BY-NC-SA 4.0), exposure to MoGe-2 pretraining, LiDAR→depth conversion protocol (sparse, like KITTI) |
| TUM RGB-D (freiburg sequences) | indoor Kinect | `https://cvg.cit.tum.de/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_long_office_household.tgz` answers HTTP 200, 1.48 GB per sequence (scene groups = sequences, intrinsics published) | licence (stated on the TUM site as CC BY 4.0 — not re-read), depth noise/holes, pretraining exposure |
| ARKitScenes | indoor, iPad LiDAR + laser | project page and README reachable; licence file not read; guessed asset URL returned 403 (download goes through the project's script) | access terms, selective download mechanics, sizes |
| nuScenes, Waymo Open, KITTI-360, DrivingStereo | outdoor | not attempted — require registration/terms acceptance | all |
| Already exposed (do not reuse for claims) | — | NYU, DIODE, KITTI, ETH3D, iBims-1, HAMMER, DDAD, GSO, Hypersim, VKITTI2, TartanAir | — |

Group IDs for splitting: AV2 log uuid, TUM sequence name. A locked final cohort should be frozen by scene id *before* any model sees it; none was accessed in this session.

---

## K. Reproducibility and cleanup

**Source.** Snapshot commit `ca4328a` (code identity `513aec99a38a1095`); new campaign code: `depthModelMax/v5/{backend,diagnostics,geometry,selection}.py`, tests `tests/test_backend_diagnostics.py`, `tests/test_selection_stdlib.py` (committed after the campaign; see `git log`). Campaign scripts: `campaigns/v5_macos_20261216/src/*.py`. Historical V2/V3/V4 files unmodified (verified by `git status`).

**Commands** (each with `source /Users/Shared/Code/Globals/globalEnv/bin/activate`, `PYTHONDONTWRITEBYTECODE=1`, cwd = campaign directory):
`python src/d000_smoke.py A.vitb,V4-A1,A.vitl,vitl.scale.s1,vitl.decoder.w0411 cpu,mps` · `python src/fetch.py NYUv2.zip KITTI.zip DIODE.zip ETH3D.zip` · `python src/cohort.py 40` · `python src/d001_main.py experiments/D001_main` · `python src/agg_main.py` · `python src/d002_analysis.py` · `python src/d003_synthetic.py` · `python src/d003_real.py experiments/D003_solver per_domain=8` · `python src/d003_summary.py` · `src/run_d004_chain.sh` (= `d001_main.py experiments/D004_tokens_{2400,3600,1200} per_domain=10 tokens=T`) · `python src/d004_analysis.py` · `python src/d005_figs.py` · `python src/d006_loss.py` · `python src/d007_d008.py` · `python src/d009_selection_audit.py` · `python src/make_tables.py && python src/log_results.py && python src/build_report.py`. Seeds: cohort selection by SHA-256 salt; pixel samples seeded by (index, domain); numerics deterministic (inference only).

**Data accounting** (`download_ledger.json`): new downloaded bytes **2,437,784,663** (NYUv2.zip 245,955,535; KITTI.zip 248,798,343; DIODE.zip 572,740,140; ETH3D.zip 1,358,222,402 — all SHA-256 equal to the Hugging Face LFS ids; MoGe-3 source 11.6 MB; utils3d_moge 0.46 MB). Peak campaign scratch ≈ 3.0 GB (archives 2.3 GB + cohort 0.65 GB + sources 26 MB) — both ≪ 25 GB working ceiling. No model weights were downloaded; the archived Lambda checkpoints were used read-only.

**Deleted** (campaign-owned, verified inside `.scratch/v5_macos_20261216/`): the four archive zips, the two cloned source trees. **Retained for the next session:** `.scratch/v5_macos_20261216/cohort/` (200 decoded image/depth/K npz, 0.65 GB; needed to re-run any model on the identical cohort without re-downloading 2.4 GB; manifest hashes in `manifests/cohort_v1.json`); `third_party/` (3 MB); all per-image tables, records, pixel samples, maps and pooled features under `experiments/` (264 MB; permanent research records, not temporary data). No new checkpoints were created (`checkpoints/` empty).

**Artifacts.** `results.csv` (1,026 aggregate rows), `events.jsonl`, `download_ledger.json`; per-image: `experiments/D001_main/per_image.csv`, `records.jsonl` (full components), `samples/*.npz`, `maps/*.npz`, `features_*.npz`; `experiments/D002_decomposition/*.csv`; `experiments/D003_solver/{synthetic_solver.csv,real_camera_variants.csv,*.json}`; `experiments/D004_*`; `experiments/D006_loss/`, `experiments/D007_D008/`, `experiments/D009_selection_audit/`; figures `figures/*.png` with `*.csv|json|npz` beside each.

**Figures:** d002_raw_vs_aligned, d002_scale_distributions(.csv), d002_global_vs_oracle_correction, d002_error_vs_depth, d003_focal_shift_sensitivity, d004_token_sensitivity, d005_representative_examples, d006_loss_gradient_curves, d006_optimal_delta_vs_sigma, d007_d008_oracle_distribution_and_probes, d007_feature_correlations.

**Verification.** `shasum`-style integrity of the archive was not re-run (reported passing in the reconnaissance); key checkpoint hashes were recomputed (Section B). Tests: 63 pass.

---

## L. Remaining blockers and cautions for the next agent

1. **No local-correction weights, no original-V5 winner, no historical failing weights** exist in the archive: the local branch, anchor, centering and the known-camera collapses can only be analysed mathematically or re-trained.
2. **All evaluation data are exposed benchmarks** and the NYU scene grouping is a proxy; DIODE has three scenes per split. Nothing here supports generalization claims.
3. **Single camera per dataset** confounds domain, camera and scale; predictability probes have low power (n = 200, five cameras). A FOV/scale head needs ≥ 20 cameras to be learnable and testable.
4. **Dependency:** MoGe's `moge` package cannot be pip-installed on Python 3.9; use `backend.add_pinned_moge`. Do not "upgrade" the shared env without authorization.
5. **Precision:** this campaign is FP32 on MPS; historical results are FP16 CUDA. Image-level agreement is ≈ 4e-4 AbsRel on KITTI; FP16 effects on the failing solver cases were not tested.
6. **Constrained solver is unvalidated on the failing weights** and is not wired into `depth_from_output`; wiring it changes known-camera and unknown-camera depth by ≤ 1e-3 on healthy cases (400 cases) — decide explicitly.
7. **Training on the MacBook** was not attempted: no training result exists; training budget estimates in the reconnaissance remain unmeasured. Forward alone is 0.37 s (ViT-B) / 0.79 s (ViT-L) per image on MPS FP32 at 1,800 tokens.
8. The report's D007/D008 numbers use 8,192-pixel samples per image and scale-only AbsRel; full-grid AbsRel after correction was not recomputed.
9. Edge/boundary conclusions rest on KITTI sparse LiDAR and 24 ETH3D images only.
10. `AGENTS.md` now authorizes bounded local experiments for this campaign; the final locked cohort must be defined before any training.
