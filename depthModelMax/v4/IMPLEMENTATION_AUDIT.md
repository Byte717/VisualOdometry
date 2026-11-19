# V4 implementation audit of the existing V2/V3 code

Written before V4 implementation, from reading the repository (Mac, no data, no GPU). Findings are labelled
**VERIFIED** (the code was read, the behaviour is unambiguous from the source, or `git` reported it) or **HYPOTHESIS**
(depends on data that only exists on the Lambda workstation; V4's `audit` / `preflight` check it there and write the
evidence to `runs/_v4/dataset_audit.json` and `runs/_v4/splits.json`). Nothing in V2 or V3 was changed.

Impact classes: **C** correctness of reported numbers, **P** performance, **R** reproducibility.

| # | Status | Impact |
|---|---|---|
| 1 | VERIFIED | C |
| 2 | VERIFIED | C |
| 3 | VERIFIED | C |
| 4 | VERIFIED | C/R |
| 5 | VERIFIED | C |
| 6 | VERIFIED | R |
| 7 | VERIFIED | C |
| 8 | VERIFIED | C (low) |
| 9 | VERIFIED | P/C |
| 10 | VERIFIED | C |
| 11 | HYPOTHESIS | C |
| 12 | HYPOTHESIS | C |
| 13 | HYPOTHESIS | C |
| 14 | VERIFIED | C (low) |

## Verified findings

### 1. Internal validation and official evaluation use different NYU protocols
* **Where**: `depthModelMax/v3/evaluation.py::evaluate_image` (mask = `item['mask'] & (gt > 0)`, no crop) versus
  `depthModelMax/v3/evaluate.py::evaluate_split` (`crop = eigen_crop_mask(...)` when `dataset == 'nyu'`, `mask &= crop`).
* **Actual**: development-validation NYU AbsRel (used to pick V3 checkpoints) is computed on the full frame; the official NYU
  number uses the Eigen crop. The two numbers are not comparable and the selection metric never saw the protocol it is
  reported under.
* **Expected**: one mask definition for every NYU number.
* **Verified by**: reading both functions. **Correction (V4)**: `evaluation.evaluate_set` applies the Eigen crop to every NYU set
  (`EvalSet.eigen_crop`), development and held-out alike, and states it in each result (`eigen_crop: true`).

### 2. Development-validation images are cached at ~384 px, "native" evaluation of foundation models is not native
* **Where**: `v2/data/nyu.py::prepare(train_short=384)`, `v2/data/diode.py::prepare(train_short=384)`,
  `v2/data/vkitti2.py`, `v2/data/hypersim.py` (all via `common.cache_shape`). Official caches are native (NYU 480x640,
  DIODE 768x1024).
* **Actual**: any model evaluated "at its recommended resolution" on development data receives an up-sampled 384 px image.
  The development score is therefore a *low-resolution* score. A model that is strongest at 1.8k-token MoGe resolution or
  Depth Anything 3's 504 px is disadvantaged there and not at the held-out test.
* **Expected**: the protocol must say what resolution the model saw.
* **Verified by**: reading `prepare`. **Correction (V4)**: two named protocols, `common` (every model sees the cached image
  resized to a 384 px short side) and `native` (the cached image as stored, each adapter applying its own recommended
  resizing); both are reported separately, never merged, and the limitation is printed in `report.md`. Re-caching 81 GB of DIODE
  train at native resolution is outside the download budget and was not done.

### 3. Pixels a model declares invalid can silently improve its metrics
* **Where**: `v3/evaluate.py::evaluate_split` / `v2/metrics.py::depth_metrics` evaluate on `gt-valid & isfinite(pred)`.
* **Actual**: V3's own models never predict invalid pixels, so it did not matter. MoGe-2/3 return `inf` (their mask) at pixels
  they consider invalid (sky, boundaries): dropping those from the metric lets a model abstain from hard pixels.
* **Correction (V4)**: predicted-invalid pixels that GT marks valid are filled with the image's median valid prediction and
  `pred_valid_fraction` is reported for every model.
* **Verified by**: `MoGeModel.infer` source (`torch.where(mask, depth, torch.inf)`).

### 4. Unknown-camera performance was never measured
* **Where**: `v3/evaluate.py::evaluate_split` (`K = K_doc if model.uses_camera else None`); `v3/evaluation.py::evaluate_image`.
* **Actual**: camera-aware V3 models always received the dataset's documented intrinsics at test time; camera-free ones
  received none. The task's default deployment (unknown intrinsics) was therefore only measured for DirectDepth.
* **Correction (V4)**: every evaluation is labelled `camera=unknown|known`; ranking and selection use the unknown-camera
  result; models that need K (Depth Anything 3 metric, Metric3D v2) are evaluated *only* with known K and are excluded
  from the default-mode ranking instead of being given a guessed focal length.

### 5. Skipped images are invisible in the reported image counts
* **Where**: `v2/metrics.py::depth_metrics` (`if m.sum() < 10: continue`) and `v3/evaluate.py` (`'images': len(raw)`).
* **Actual**: an image whose valid mask has fewer than 10 pixels is dropped without a count of how many were dropped.
* **Correction (V4)**: `evaluation.evaluate_set` reports `images` and `skipped_images`.

### 6. The V3 working tree is dirty: V3 results cannot be tied to a commit
* **Where**: `git status` at the start of this task lists 16 modified files under `depthModelMax/v3/` and one untracked test.
* **Actual**: V3 evaluations were run from a tree that does not match HEAD; the recorded configs do not identify the code.
* **Expected**: every artifact names the exact code that produced it.
* **Correction (V4)**: every result, checkpoint, export and the preflight record `common.git_identity()` (commit + dirty flag of
  `depthModelMax/v4`) and a SHA-256 digest of the V4 sources; `run` refuses a stale preflight.

### 7. Leakage is audited, not enforced
* **Where**: `v3/data.py::audit` only appends to `rep['issues']` and only for non-NYU shared scene names; `build` refuses
  `official_eval` splits but performs no source-file, scene or image-content overlap check across train / validation / test.
* **Correction (V4)**: `datasets.build_split_manifest` + `check_leakage` make the following hard errors (preflight fails, the
  campaign does not start): an official split in train/dev, shared scenes or source files between train and dev, NYU
  guard-band violations, test scene names present in train, and pixel-confirmed duplicate images between train and dev/test.
  Hash collisions alone never count as duplicates (dHash hits are confirmed on 32x32 thumbnails), because a false positive
  would block the whole campaign.

### 8. Depth is stored as float16
* **Where**: `v2/data/common.py::write_split` (`np.float16`).
* **Actual**: spacing is 2^-7 m at 8-16 m and 0.25 m at 256-512 m (relative error <= 0.05%). Not a defect for AbsRel, but not
  lossless; `audit` records the spacing per cache. Documented in the report limitations.

### 9. Latency measurement
* **Where**: `v3/evaluate.py::evaluate_split` (first image is the only warm-up; `times[1:]`; includes `autocast` setup).
* **Correction (V4)**: `evaluation.profile_estimator`: 10 warm-up calls, 30 timed calls, CUDA synchronisation around each,
  batch size 1, median/p10/p90, separate peak VRAM, parameter count and FlopCounterMode FLOPs.

### 10. Two selection scores exist in V3
* **Where**: `v3/evaluation.py::validate` writes `score` (geometric mean over *all* validation splits including Hypersim and
  VKITTI2), `score_core` (NYU, DIODE indoor, DIODE outdoor) and `score_mean`.
* **Actual**: easy to select on the wrong one.
* **Correction (V4)**: one definition, `selection.selection_score` = geometric mean over exactly `nyu`, `diode_indoor`,
  `diode_outdoor`; any missing domain gives infinity (no imputation); per-domain regression limits are checked separately.

### 14. `nyu.prepare` rounds to a multiple of 16 while the helper's default/doc say 14
* **Where**: `v2/data/nyu.py::prepare` passes `16` to `cache_shape` (default 14).
* **Actual**: harmless for 480x640 -> 384x512 (exact 4:3). `camera.intrinsics_for` handles unequal x/y scales correctly (verified by
  `tests/test_geometry.py`). Recorded only to prevent confusion.

## Hypotheses (checked on Lambda by `cli audit` / `cli preflight`)

### 11. NYU "scene" blocks are a proxy
* **Where**: `v2/data/nyu.py::_scene_of` (25-frame index blocks), `v3/data.py::nyu_guard_band`.
* **Hypothesis**: the Ultralytics conversion's file index is not guaranteed to be recording-contiguous, so blocks and the 5-frame
  guard band may not isolate rooms. **V4 evidence**: `splits.json` reports guard-band violations, exact pixel duplicates, and the
  count of near-duplicates (<= 2 dHash bits) between train and dev/test; scene/room-level isolation of NYU cannot be proven
  from the cache and is listed as a limitation.

### 12. NYU depth maps may be the filled (`depths`) rather than raw (`rawDepths`) variant
* **Hypothesis**: if the PNG depth is the inpainted map, `valid_fraction` is ~1.0 and no invalid pixels exist. `audit` reports the
  sampled valid fraction; results are comparable with the standard Eigen/Zoe-style protocol only if it is the filled variant.

### 13. DIODE train/val scene identifiers
* **Hypothesis**: scene names are numbered separately in train and val, so equal strings could be coincidences. V4 treats a shared
  scene string between a training cache and an *official* cache as an error anyway (it is checked on Lambda; a false positive
  is visible in `splits.json` and has to be investigated, not ignored).

## Design consequences adopted in V4
* V2/V3 caches, `v2.camera`, `v2.metrics`, `v3.data.build`, `v3.procs` and `v3.budget.lr_factor` are reused read-only; the V4
  trainer, evaluation, scheduler, reporting and export are new because the V3 versions are specific to the SGTT models and to the
  V3 launcher.
* The student gets zero-initialised correction heads *around* the pretrained MoGe-2 model; the unmodified student is a candidate
  (A0) evaluated through the official `MoGeModel.infer`. `preflight` proves numerically that the differentiable depth path used in
  training equals `infer` and that a fresh GPSD equals the base prediction exactly.
