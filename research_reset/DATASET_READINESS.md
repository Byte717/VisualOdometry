# Dataset preparation readiness (updated session 4, 2026-12-20)

**Verdict: 5 of 6 pilot datasets are validated on real files and prepared by one automated, resumable tool; IRS is not (manual download pending; adapter tested on a synthetic EXR only).** The owner accepted the ARKitScenes, Argoverse 2 and Taskonomy licences in the session-4 conversation (recorded in RULES.md; the agent accepted nothing); `deploy/prepare_data.sh accept` makes the owner's acceptance a precondition on every new host.

## S4.1 Result table (sample mode: 2-3 scenes, 6-9 frames per dataset; evidence `experiments/S4_real_data/<dataset>.json`, `figures/fig_s4_<dataset>.png`)
| Dataset | Real data used (scenes / frames) | Source and access (verified) | Raw -> converted convention | Checks passed |
|---|---|---|---|---|
| Hypersim | 2 / 6 (+ S3: 3 / 7) | per-scene zip members via range requests (CC BY-SA 3.0) | float16 RANGE metres -> planar z in a virtual pinhole frame; NaN -> unknown | range-vs-planar 6/6; GT-normal agreement 2.8-6.8 deg; edge alignment peak within 1 px 6/6 |
| TartanAir | 2 / 6 (+ S3: 2 / 5) | HF zip members via range requests (BSD-3-Clause) | float32 planar z (float16-quantised); sky 16128 m -> +inf | planar>range 6/6; sky 0-95 % of pixels -> mask_inf; edge peak 5/6 |
| ARKitScenes | 3 / 9 (one video per sky direction: Up, Left, Down) | Apple CDN: `upsampling/<fold>/<video>.zip` members (`wide`, `highres_depth`) + raw `wide_intrinsics.zip` (5 KB) | uint16 mm, 0 invalid -> planar metres; frames rotated UPRIGHT by `sky_direction`, K rotated | **rotation check: back-projected points equal the original rotated about the optical axis to 1e-16 m** (Left 90 deg, Down 180 deg); planar>range 9/9; edge corr(0) > far 9/9, peak within 1 px 4/9 |
| Taskonomy | 2 buildings / 8 (+ per-view FoV 46.9-74.4 deg) | `datasets.epfl.ch/taskonomy/<building>_{rgb,depth_zbuffer,point_info}.tar`, direct public URLs, no form (owner's choice) | uint16 1/512 m planar z, 65535 invalid; K from per-view `field_of_view_rads` | planar>range 8/8; model-vs-GT FoV ratio 0.96-1.11; edge corr(0) > far 7/8 |
| Argoverse 2 | 2 logs / 6 (3 ring cameras each) | anonymous S3 over HTTPS (calibration, pose, one lidar sweep, ring JPEGs) | single LiDAR sweep -> city frame -> camera at its own timestamp -> sparse planar z (0.4-0.6 % of pixels) | model FoV ratio 1.04-1.16, depth ratio 0.88-1.03; camera/lidar offset <= 22 ms; images are rectified per the AV2 documentation ("provided in an undistorted format"); **alignment evidence weak** (edge statistic positive in 4/6 frames) - visual overlays only |
| IRS | none | OneDrive only (anonymous API returns `unauthenticated`; browser download by the owner) | disparity EXR -> z = 480 x 0.1 / d | adapter tested on a synthetic EXR; **unvalidated on real files** |

Common checks (all five real datasets): RGB/depth shapes equal; metric units (independent check: MoGe-2 ViT-B predicted median depth / ground truth = 0.74-1.18 over all 35 frames, so no unit or scale error of any order of magnitude; MoGe-2 saw these datasets, so this is not a precision check); predicted vs ground-truth horizontal FoV ratio 0.85-1.16 (no intrinsics error of the order of tens of percent); 16-bit log-depth round trip <= 4.1e-5 relative; depth-derived normals face the camera >= 96.8 % (dense sets); unmodified upstream perspective augmentation on the prepared data: 3D consistency P' = R P, per-draw median relative error <= 7e-4 over 12 draws per dataset (Argoverse 2: 8.6e-8), roughly half of the draws horizontally flipped.

## S4.2 Decisions and defects found with real data
1. **ARKitScenes frames are stored sideways** (`sky_direction` Left 43 %, Down 18 %, Up 39 % of videos). Rotated upright (exactly invertible; documented: MoGe-2's own preprocessing is unknown).
2. **Published `depth_unit: 0.001` for ARKitScenes would silently scale our metre labels by 1/1000** (the 3D-consistency check returned a relative error of 999). The generated training config therefore forces `depth_unit: 1` for every dataset (we store metres) and drops the published `depth: depth_completed.png` keys (MoGe-2's refined labels are not available).
3. **Mask semantics for raw (non-completed) labels.** Upstream defaults treat NaN as "finite", i.e. unknown pixels would be taught as valid foreground (sparse LiDAR: everything but 0.5 % of the image). Set `finite_depth_mask: only_known` for ARKitScenes and Argoverse 2 (Hypersim, Taskonomy already had it), so unknown pixels are ignored by the mask loss.
4. **Taskonomy tars are unindexed and their member order differs per modality**; frames are found by intersecting prefixes (cost ~1.5 MB per matched frame at 80 frames per building; 10 MB per frame at 4 frames per building, i.e. sample mode is expensive per frame, pilot mode is not). FoV varies per view (0.79-1.31 rad), so `point_info` is required.
5. **Argoverse 2 k1-k3 are large (-0.24, -0.21, 0.32) but the images are already undistorted** (documentation); they are recorded, not applied. LiDAR labels are raw single sweeps (no completion, occlusion leakage and motion not filtered).
6. **Hypersim/TartanAir findings from session 3 still apply** (tilt-shift cameras, unreliable GT normals, sky sentinel).
7. A stalled connection hung the tool twice (>10 min at 99 % CPU, not reproducible): every group is now under a watchdog (default 600 s) and retried on the next run; HTTP timeouts are (15 s connect, 90 s read).
8. `plan`/`run` are deterministic (SHA-256 selection with fixed salts) and exclude V6 confirm/final buckets (ARKitScenes visit_id and video_id, Argoverse 2 log_id) before anything is fetched.

## S4.3 Pilot-scale plan (network listing only; nothing downloaded for it beyond 90 MB of directory/size metadata)
`prepare_data.py plan --mode pilot --frames 30000` (five available datasets, published weights renormalised over them; IRS excluded until it exists):
| Dataset | Weight | Groups | Target frames | Estimated download | Prepared size (estimate) |
|---|---|---|---|---|---|
| Hypersim | 0.139 | 457 scenes | 4,167 | 1.4 GB | ~2.6 GB |
| TartanAir | 0.139 | 42 trajectories | 4,167 | 9.0 GB | ~1.3 GB |
| ARKitScenes | 0.239 | 598 videos | 7,167 | 20.8 GB | ~6 GB |
| Taskonomy | 0.278 | 105 buildings | 8,333 | ~12.5 GB | ~3.3 GB |
| Argoverse 2 | 0.206 | 147 logs | 6,167 | 2.9 GB | ~2.2 GB |
| **Total** | 1.0 | | 30,000 | **~47 GB** | **~15 GB** (peak disk ~20 GB; raw files are deleted per group) |
With IRS (published weight 0.135 of the six-dataset mixture) the other weights would be multiplied by 0.865. Wall-clock for the download is unmeasured (network dependent; 6 parallel shard processes by default).
**This pilot-scale acquisition was NOT run** (the 2 GB allowance applies; the owner can run `deploy/prepare_data.sh pilot` on a CPU instance with persistent storage; see DEPLOYMENT.md). Pilot mode has therefore been tested only through planning and through the 2-shard sample run.

## S4.4 What still blocks "all six datasets ready"
IRS real-sample validation (owner's manual download; `deploy/validate_irs.sh <dir>`); a full pilot-scale acquisition run; the preregistered unseen-family dev sets (SUN RGB-D non-NYU, TUM, nuScenes) are not staged, so the experiment's dev split is scene-held-out within the training families (INDEPENDENCE_AUDIT.md).

---

# Session 3 section (kept)


## Session 3 result in one table (the six pilot datasets)
Evidence: `experiments/S3_real_data/results.json`, `figures/fig_s3_real_samples.png`, `figures/fig_s3_real_augmented.png` (data in `experiments/S3_real_data/figure_data.npz`), `manifests/real_data_access_s3.json`, `manifests/real_samples_s3.json` (URL, member, size, SHA-256 of every file used). Renormalised weights: six-dataset pilot Hypersim 0.120, TartanAir 0.120, IRS 0.135, ARKitScenes 0.207, Taskonomy 0.240, Argoverse 2 0.178 (published weights 5.0, 5.0, 5.6, 8.6, 10.0, 7.4; sum 41.6); the two validated datasets alone: 0.5 / 0.5 (upstream sampler, 4,000 draws: 0.490 / 0.510, within 1.3 sigma).

| Dataset | Status | Real data used | Licence / access (checked this session) |
|---|---|---|---|
| **Hypersim** | **VALIDATED on real files** | 3 scenes, 7 frames (incl. one tilt-shift scene and one with 12 % no-hit pixels) | CC BY-SA 3.0, public Apple CDN, no click-through. Range requests into the 2.2 GB per-scene zips: 4-7 MB network per scene. |
| **TartanAir** | **VALIDATED on real files** | 2 environments, 5 frames (one with 15 % sky) | **BSD-3-Clause** per the Hugging Face dataset card (not gated). Session 2's recollection "CC BY 4.0" was wrong. |
| IRS | **BLOCKED**: no scriptable source | none | code Apache-2.0; data only on a OneDrive folder; data terms not stated. Owner action in `real_data_access_s3.json`. |
| ARKitScenes | **BLOCKED: licence agreement** | none | Apple licence text ("your use ... constitutes acceptance"); non-commercial terms; not accepted on the owner's behalf. |
| Taskonomy | **BLOCKED: licence agreement** | none | official Omnidata downloader requires an explicit `--agree` flag. |
| Argoverse 2 | **BLOCKED: terms of use** | none | CC BY-NC-SA 4.0 + terms to be accepted by the owner. V6-locked logs must not be used. |

Total network use for the two validated datasets: 41.9 MB (cap 1 GB); 21.2 MB of sample files; nothing from the four blocked datasets was fetched.

### Per-check results (what was actually measured)
| Check | Hypersim (7 frames) | TartanAir (5 frames) |
|---|---|---|
| RGB / depth alignment, shape | all (768x1024) / (480x640) equal; `render_entity_id == -1` equals the NaN-depth mask exactly in 7/7 | equal (480x640) |
| Depth units | metres (planar <= range everywhere; planar depth about 1-20 m) | metres (planar 1.4-428 m non-sky) |
| Range vs optical-axis depth | stored values are **RANGE**: RANSAC-plane test prefers the range hypothesis in 7/7 frames (inliers 0.19-0.51 vs 0.11-0.24); conversion `z = r * (R_q n)_z` | stored values are **planar z**: planar hypothesis wins 5/5 (0.12-0.54 vs 0.04-0.23) |
| Validity | NaN = no-hit (windows, sky): 0-11.8 % of pixels; written as "unknown", config `finite_depth_mask: only_known` keeps them out of both masks | none invalid; **sky = 16128 m (float16 saturation sentinel)** on 12-15 % of outdoor pixels |
| Invalid / sky handling in the upstream loader | NaN -> mask_fin = False, mask_inf = False (verified on augmented views) | sky -> +inf (our converter, threshold 10,000 m) -> mask_inf = True, mask_fin = False; **assumption**: MoGe-2's own preprocessing of TartanAir sky is not documented (without it, the upstream clip would turn 16,128 m into a finite ~1,500-4,500 m target) |
| Intrinsics | per-scene `M_cam_from_uv` -> K and a virtual rotation: standard scenes fx = fy = 886.81, c = (511.5, 383.5); **ai_037_002 (tilt-shift): fx = 887.54, c = (572.9, 457.1) (61 px, 73 px off-centre) and a 0.53 degree virtual rotation** | fx = fy = 320, principal point at the image centre = (319.5, 239.5) in 0-based pixel centres (documentation says 320, 240: half-pixel convention, documented choice) |
| Effect of ignoring that | naive standard pinhole mis-states planar depth by median 2.0 % / max 5.2 % and GT-normal consistency worsens 4.4 deg -> 6.5 deg (ai_037_002) | n/a |
| Surface normals | upstream computes normals from depth (not from GT normals). Upstream-vs-GT median angle 4.4-6.6 deg (6 frames), and 6.1 deg sign-agnostic on the 7th. **GT normals of ai_023_005 frame 30 are back-facing for 47 % of pixels** (GT facing fraction 0.53), depth-derived normals face the camera 99.8 % - Hypersim GT normals have unreliable orientation and must not be used for supervision | no GT normals; depth-derived normals face the camera 98-100 % |
| Depth round trip through MoGe's 16-bit log PNG | max relative error 2.1e-5; NaN/inf preserved | 4e-5; inf (sky) preserved |
| Depth precision of the source | float16 on disk (relative step 2^-11 = 0.05 %) | float16-quantised values: normals at 300-400 m are noise (median angle between rotated and recomputed normals 18-29 deg on far scenes vs 3-8 deg elsewhere) |
| Perspective augmentation (unmodified upstream warp), real data | 3D consistency P' = R P, 22 augmented draws: per-draw median relative error <= 2.9e-4 (all 48 draws of both datasets: median 1.7e-4) | 26 draws, per-draw median relative error <= 9.5e-4; 26 of the 48 draws (both datasets) were horizontally flipped and are exact because upstream target intrinsics always have the principal point at (0.5, 0.5) |
| Normal consistency after warp (rotated vs recomputed) | median 6.1 deg (22 draws) | median 5.4 deg (26 draws; 18-29 deg on far outdoor scenes, see precision row) |
| Scene identifiers / split units | scene `ai_VVV_NNN`; scene-hash split gave train 4 / held 3 frames over 3 scenes | `env/level/trajectory`; both trajectories in train |
| Upstream compatibility | all 48 augmented draws processed, 0 invalid, labels `A`, `is_metric = True` | same |

### Defects and decisions found with real data (none could have been found with synthetic fixtures)
1. **Hypersim tilt-shift scenes are not centred pinholes.** Documented in `training/real_adapters.py`; handled exactly with an RQ factorisation of the ray matrix. Whether MoGe-2's authors did this is unknown.
2. **Hypersim GT normals are unreliable in orientation**; training must keep using depth-derived normals (upstream behaviour).
3. **TartanAir sky sentinel** needs an explicit rule (assumption recorded above).
4. **TartanAir / Hypersim float16 depth** limits normal quality at range.
5. The licence recollection for TartanAir was wrong (corrected above); IRS has no scriptable public source.

### Still unvalidated (cannot be validated without owner action)
IRS EXR disparity -> depth (f = 480 px, B = 0.1 m per the README; unverified on files); ARKitScenes (PNG16 mm, per-frame pincam; refined `depth_completed.png` availability unverified); Taskonomy (`depth_zbuffer` 1/512 m vs `depth_euclidean` range); Argoverse 2 (LiDAR -> planar projection, ring-camera pinhole). Their converters remain tested on synthetic fixtures only. **Until those four are validated the six-dataset pilot mixture is not ready**; a two-dataset (Hypersim + TartanAir, both synthetic, label type A, metric) mixture is ready for engineering and for a pipeline-level pilot, but it lacks label types B and C (real sensor depth).

---

# Session 2 table (kept; the Real column is superseded by the table above for Hypersim and TartanAir)

Legend — **Conv.**: conversion primitive implemented and unit-tested on synthetic fixtures (`training/adapters.py`); **Real**: verified on a real sample (Hypersim and TartanAir: session 3, see above); **Deps**: packages missing from the shared environment (to install on the GPU machine, not here). Weights/label types/metric flags are the published MoGe-2 values (checked by test). Licences: [K] = recalled, verify before use.

| Dataset | Weight | Label | Metric | Raw convention (pitfall) | Conv. | Real | Deps | Licence [K] | Split unit |
|---|---|---|---|---|---|---|---|---|---|
| BlendedMVS | 12.0 | B | no | PFM depth, MVS scale | reader tbd | no | — | CC BY 4.0 | scene |
| Taskonomy | 10.0 | B | yes | PNG16 1/512 m, 65535 invalid; **depth_euclidean is range** | yes | no | — | Taskonomy terms | building |
| ARKitScenes | 8.6 | B | yes | PNG16 mm | yes | no | — | Apple non-commercial | visit (exclude V6-locked) |
| Argoverse2 | 7.4 | C | yes | LiDAR sweeps + calibration | yes | no | pyarrow | CC BY-NC-SA 4.0 | log (exclude V6-locked) |
| Waymo | 6.4 | C | yes | TFRecord range images | yes (projection) | no | waymo tools | Waymo non-commercial | segment |
| MegaDepth | 5.6 | C | no | HDF5, SfM scale | reader tbd | no | h5py | CC BY 4.0 | scene |
| IRS | 5.6 | A | yes | EXR **disparity** | yes | no | OpenEXR | research | scene |
| Hypersim | 5.0 | A | yes | HDF5 **range** (distance to camera centre) | yes (range→planar) | **yes (s3)** | h5py | CC BY-SA 3.0 | scene |
| TartanAir | 5.0 | A | yes | npy planar m | yes | **yes (s3)** | — | BSD-3-Clause (HF card; s3 correction) | env/trajectory |
| ScanNet++ | 4.8 | B | yes | PNG16 mm; DSLR fisheye (undistort) | partial (undistortion tbd) | no | — | application | scene |
| ObjaverseV1 | 4.8 | A | no | renders | renderer | no | Blender | per-asset CC | object |
| Structured3D | 4.8 | A | yes | PNG16 mm | yes | no | — | application | scene |
| MidAir | 4.0 | A | yes | float16 PNG **range** | yes (range→planar) | no | — | CC BY-NC-SA 4.0 | trajectory |
| ApolloSynthetic | 4.0 | A | yes | to confirm | no | no | — | research | sequence |
| GTA-SfM | 2.8 | A | yes | HDF5 | reader tbd | no | h5py | research | sequence |
| UrbanSyn | 2.1 | A | yes | EXR | reader tbd | no | OpenEXR | CC BY-SA 4.0 | sequence |
| Synscapes | 2.0 | A | yes | EXR | reader tbd | no | OpenEXR | registration | image |
| UnrealStereo4K | 1.7 | A | yes | NPY **disparity** | yes | no | — | research | scene |
| KenBurns | 1.6 | A | no | EXR | reader tbd | no | OpenEXR | CC BY-NC-SA 4.0 | scene |
| MatrixCity | 1.3 | A | yes | EXR cm | reader tbd | no | OpenEXR | research | block |
| MVS-Synth | 1.2 | A | yes | EXR | reader tbd | no | OpenEXR | research | sequence |
| Synthia | 1.2 | A | yes | PNG16 cm | yes | no | — | CC BY-NC-SA 3.0 | sequence |
| EDEN | 1.2 | A | no | to confirm | no | no | — | research | scene |
| A2D2 | 0.8 | C | yes | LiDAR (camera frame) | yes | no | — | CC BY-ND 4.0 | drive |

## Summary
- **Implemented and tested:** the MoGe on-disk format writer, the unmodified upstream loader/augmentation on fixtures, scene-isolated split indices, and conversion primitives covering every depth convention in the mixture (PNG16 units, range→planar, disparity→depth, LiDAR→planar projection).
- **Not ready:** no dataset has been converted from a real file; readers for HDF5/EXR/PFM formats depend on packages to install on the GPU machine; ScanNet++ DSLR undistortion and Waymo range-image decoding are not implemented.
- **Unverified availability:** MoGe-2's refined real-data labels (`depth_completed.png`, referenced by the published config); if unavailable, B/C label types use raw sensor/scan depth (documented deviation from the published recipe).
- **Minimum pilot subset:** see STAGED_PILOT.md (Stage 2 uses ≈ 6 datasets / ≈ 30 k frames, chosen to cover all three label types and every depth convention).
