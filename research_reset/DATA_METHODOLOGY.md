# Data methodology (inherited, fixed across controlled comparisons)

## 1. Principle
Dataset design is **not** a research variable in this programme. Every controlled architecture comparison (B1 vs B2 vs C1 vs C2) uses the **same** frames, sampling weights, crops, augmentations, labels, masks and evaluation, inherited from the published **MoGe-2** recipe (the base model's own training mixture; arXiv 2507.02546 Table A.1, 24 datasets, verified this session). The machine-readable proposal is `DATASET_MANIFEST.json`.

Why MoGe-2's recipe rather than FoundationGeo's or MetricAnything's:
- it is the recipe of the selected base checkpoint, so fine-tuning on it does not shift the data distribution away from what the model already knows (a shift would confound any architectural effect);
- its loaders and losses exist in the pinned source (`moge_pinned/moge/train/dataloader.py`, `losses.py`, `train_moge12.py`);
- FoundationGeo's 19-dataset/10.2 M corpus is not itemised in the sections read, and MetricAnything's 20 M pseudo-labelled corpus requires its teacher.

FoundationGeo's focal-diverse renders (23.7 k frames) are the only optional addition. If used, they are added to **all** arms (fixed component), never to one arm.

## 2. What other successful models do (summary)
| Model | Data | Synthetic vs real | Pseudo-labels | Filtering / masks | Camera handling in data |
|---|---|---|---|---|---|
| MoGe-2 | 24 sets, 8.9 M | 16 synthetic + 3 LiDAR + 5 SfM | none; real labels **refined** (mismatch filtering + edge-preserving completion) | invalid/sky masks; mask head | random crops with FOV variation (MoGe recipe) |
| FoundationGeo | 19 sets, 10.2 M + 23.7 k renders | mixed | none reported | blur/exposure filter, no overhead views, physical depth ranges | focal-diverse rendering |
| MetricAnything | ~20 M pairs, 10 k+ cameras | mixed captured/reconstructed | dense pseudo-labels from a sparse-prompt teacher | validity masks; z-depth convention | native resolution supervision |
| DA3-Metric | 14 sets incl. Taskonomy, DDAD, AV2, Waymo, ScanNet++, ARKit | teacher on synthetic | teacher depth aligned to sparse GT (80 %) | sky mask | canonical focal 300 |
| DA V2 | 595 k synthetic + 62 M unlabeled real | synthetic labels only for the teacher | 62 M pseudo-labelled | — | metric heads fine-tuned per domain |
| Metric3D v2 | 16 M, 18 sets | mostly real | — | — | canonical camera transform |

Lesson for this programme: every frontier model relies on **many datasets and camera models**; the V5/V6 failure mode (small cohorts teach offsets) is consistent with this.

## 3. Training vs evaluation roles
- **Training:** the 24 MoGe-2 datasets (manifest `training`). For a pilot, a stratified ~1.3 % subset (≈ 117 k frames, ≈ 160 GB estimated) preserving MoGe-2 weights; FoundationGeo ran its controlled ablations on 5 % stratified subsets (Table 4), which is the precedent for subset-based controlled comparisons.
- **Development ranking (base-unseen families):** SUN RGB-D non-NYU sensors and TUM RGB-D (V6 train/dev buckets only), plus nuScenes validation keyframes (outdoor). None is in MoGe-2's training list. Grouped by scene / capture session / log.
- **Confirmation gate (may veto, never ranks):** the standard 10-benchmark MoGe-2 protocol (NYU, KITTI, ETH3D, iBims-1, GSO, Sintel, DDAD, DIODE, Spring, HAMMER) — exposed for this project, so it is reported for community comparability only.
- **Final:** a fresh, pre-registered cohort chosen before any pilot result is seen (owner decision; candidates: DIML indoor, Cityscapes/DrivingStereo, ScanNet v1 test scenes — each must first be checked against every inherited checkpoint's training list).
- **Excluded from training:** all evaluation benchmarks; Virtual KITTI 2 (clones KITTI test drives); V6 locked partitions (by visit/log id).

## 4. Training-exposure audit of inherited checkpoints
| Checkpoint | Training sets overlapping our evaluation candidates | Consequence |
|---|---|---|
| MoGe-2 | ARKitScenes, Argoverse2, ScanNet++, Taskonomy, Waymo, Hypersim, TartanAir … (Table A.1) | ARKit/AV2 are **not** base-unseen (V6 used them as LOFO families — that was "student-held-out" only) |
| FoundationGeo | Argoverse2 (1.5 M frames), ARKitScenes (441 k) (project record) | same |
| DA3-Metric | Taskonomy, DDAD, Argoverse, Waymo, ScanNet++, ARKitScenes, DIML-outdoor, Cityscapes, … | DDAD/DIML/Cityscapes are not zero-shot for DA3 |
| Metric3D v2 | large driving/indoor mixture [K] | verify DDAD/nuScenes before comparison |
| MetricAnything | ARKitScenes, SUN RGB-D among sources (project record) | SUN RGB-D is **not** unseen for MetricAnything |

Rule: a dataset used in any compared checkpoint's training is reported as "exposed to model X", never as zero-shot for X.

## 5. Unified sample interface (implemented)
`research_reset/data/interface.py` — `DepthSample` with RGB, metric depth, validity mask, intrinsics, depth convention, units, dataset/scene/camera identifiers, GT source and range, split and exposure provenance. Validated by `tests/test_interface.py` (7 tests, including the local 200-image cohort).

### 5.1 Planar depth vs Euclidean range
The interface stores **planar depth z** (distance along the optical axis). Datasets that distribute **range** r (Euclidean distance from the camera centre; e.g. Hypersim `depth_meters`, Taskonomy `depth_euclidean`) are converted with

  z(u, v) = r(u, v) / ‖K⁻¹ [u, v, 1]ᵀ‖,

where K is the pinhole intrinsic matrix in pixels of the array. Worked example: at a pixel 30° off-axis (‖K⁻¹[u,v,1]‖ = 1/cos 30° = 1.155), a range of 5.00 m is a planar depth of 4.33 m — a 15 % error if the convention is ignored. `to_planar`/`to_range` are tested for round-trip exactness and for equality at the principal point.

### 5.2 Geometric augmentation that preserves physical meaning
| Operation | Intrinsics update | Depth values |
|---|---|---|
| crop at (x₀, y₀) | c_x −= x₀, c_y −= y₀ | unchanged |
| resize by (s_x, s_y) | f_x ·= s_x, f_y ·= s_y, c ← (c + ½)s − ½ | unchanged, nearest sampling of valid pixels only |
| horizontal flip (width W) | c_x ← (W − 1) − c_x | unchanged |
| zoom by k (crop 1/k + resize back) | f ·= k | unchanged |

Depth is never multiplied to imitate a focal change (that would describe a different scene). Tests verify that crop and flip preserve back-projected 3D points and that resize/zoom never interpolate depth values.

### 5.3 Leakage control
- Splits are made per **group** (scene, visit, drive/log, trajectory) by a salted hash (`group_bucket`) or stratified group k-fold (`group_kfold`); a group never straddles folds (tested).
- Neighbouring frames of one trajectory share a group by construction.
- Documented clone relationships (VKITTI2 → KITTI) are excluded, and exact-RGB hashes are not relied upon for clone detection.

## 6. Deployment constraint
Inference is RGB-only. Intrinsics may be used in training losses (GT point maps, augmentation bookkeeping) and may be supplied optionally at test time (known-K regime reported separately), but no architecture in this programme requires them.

## 7. What exists locally and what is missing
- Local: the 200-image exposed cohort (645 MB) and the two MoGe-2 checkpoints. **No training dataset is available locally**; V6 datasets were deleted at closeout.
- Missing: every training set in the manifest; all development families; the FoundationGeo checkpoint. Projected pilot download ≈ 160 GB (subset) with peak 2–4× higher where datasets ship as large archives — this needs explicit owner approval and must happen on the GPU machine's storage, not on the MacBook (30 GB campaign cap).
