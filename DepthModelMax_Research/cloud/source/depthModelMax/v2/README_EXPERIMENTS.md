# DepthModelMax V2: architecture experiments (RayQuery, SpatialQuery, GeoSpatialQuery)

```bash
cd depthModelMax/v2
./train.sh        # checks, hand-over from the old runs, GPU checks, start A + B, queue C; then exits
./monitor.sh      # live read-only dashboard (q quits; training keeps running; you can log out)
```

Status: implemented and statically checked on a Mac (compile, pyflakes, pure-Python tests). No GPU test or
training has run yet. `./train.sh` runs the GPU checks on the workstation before anything starts.

All three keep the core idea unchanged:
* the model predicts the response S(q, x) for any query distance q;
* it is trained toward T(z, q) = min(z/q, q/z) = exp(-|log z - log q|);
* metric depth is recovered by the differentiable ratio-curve fit, then refined with RGB.

No external depth model is used or downloaded. All three use the same cached pretrained DINOv2-L.

## 1. Audit of the existing implementation (what the code actually does)

| Area | Finding | Effect |
|---|---|---|
| Query decoder resolution | S(q, x) is decoded at **stride 4**. The fitted log-depth was upsampled **bilinearly** to full resolution; only a small refiner (4 convs, 32 channels, bounded tanh correction) adds detail. | Blurred depth discontinuities and thin structures (concern 4). |
| Distance conditioning | The query enters at stride 4 only (FiLM + 2 blocks + rank-16 term + attention to coarse tokens). Coarse and mid DPT features are fused query-independently. | The query cannot select coarse context per distance. |
| Camera | **No intrinsics reach the model.** At the training scale the focal lengths are NYU 415 px, DIODE and Hypersim 443 px, vKITTI2 738 px. The two outdoor sources disagree by 1.66x in apparent object size at equal depth. | The model can only learn an average camera, which biases metric scale (concerns 1, 2, 5). This is the most likely contributor to the DIODE-outdoor error. |
| Zoom augmentation | `scale_aug` divided depth by the zoom factor and kept the focal length. That is a scene-scale relabel (Metric3D's canonical camera), not a camera zoom. It was undocumented as such. | Physically inconsistent for any camera-aware model (concern 7). |
| Curve fit | Softmin over 256 log-candidates plus 3 projected Gauss-Newton steps. On ideal curves it is exact (0.000% interior error for 4-64 queries). It still assumes the ideal curve shape, so a calibration error in the learned S moves the fitted depth. | Fit error = response error, not grid error (concern 6). This is now measured; see diagnostics. |
| Query coverage | Recovery and inference queries are log-spaced over 0.05-300 m. An indoor image (0.5-10 m) gets about 11 of 32 queries inside its range. | An accuracy limit for NYU. Adaptive queries are deliberately **not** added in this round (to isolate A/B/C); listed under future work. |
| Stage 3 | All 24 ViT-L blocks unfreeze at once with one backbone learning rate. The decoder LR warm-restarts to its full peak at the same moment. AdamW decays pretrained backbone weights toward 0. | Sudden large updates to the pretrained features: a plausible cause of validation getting worse in stage 3 (concern 3). |
| Selection | The arithmetic mean of AbsRel over the validation sets. DIODE outdoor (~0.5) contributes about 4x more than NYU (~0.13). | Selection mostly followed DIODE outdoor. |
| Data | NYU (mm), DIODE (m), vKITTI2 (cm, sky = 65535 masked) and Hypersim (ray distance converted to planar depth with the nominal camera) are converted correctly. No wrong depth scaling was found. | No bug. Hypersim tilt-shift scenes are approximated (documented). |

**Bugs found and fixed in this round:**
* The zoom augmentation was not physically labelled. There are now two explicit modes:
  * `camera`: K scales and depth is unchanged;
  * `canonical`: the earlier relabel, kept only for camera-free models.
* Crops and flips did not track intrinsics at all. Every item now carries the exact (fx, fy, cx, cy) of its
  crop, using pixel-centre conventions (`camera.py`, tested by projection).

## 2. Architectures

```text
            RGB ──> DINOv2-L ──> DPT reassemble/fusion ─┬─ stride 14 (coarse) ──┐            [B, C only]
                                                         ├─ stride 7  (mid)   ──┤            [B, C only]
                                                         └─ stride 4  (fine)  ──┼─> per query q:
camera K ──> ray features r(u,v) = ((u-cx)/fx, (v-cy)/fy, 1)  [A, C]            │   e(q) = DistanceEncoder(log q)
             + log fx, log fy, principal point ──> camera FiLM of e(q)  [A, C]   │   coarse ─FiLM(e)─block─┐ up
                                                                                │   mid ────FiLM(e)─block─┤ up   [B, C]
                                                                                │   fine ───FiLM(e)─2 blocks─> logit
                                                                                │   + u(q)·P(x) ─> S(q, x)
{S(q_i)} ──> differentiable ratio-curve fit (softmin + Gauss-Newton) ──> log z at stride 4
     ──> convex x4 upsampling, weights from stride-2 image features [B, C]   (bilinear in A / historical)
     ──> RGB-guided refiner ──> metric depth
```

| Run | Flags | What changes | Why it should help |
|---|---|---|---|
| `ray_query` (A, GPU 0) | `camera_rays` | (1) Unit-ray direction + Fourier features of the ray slopes, added to the shared query features at every query-conditioned scale; they also feed the rank-16 basis P(x). (2) log fx, log fy and the principal point FiLM-modulate every distance embedding e(q). | A surface of size L at depth z spans f·L/z pixels, so metric depth from appearance needs f. A floor h below the camera is at z = h·fy/(v - cy), so the ray direction fixes planar geometry. The decoder can then compare q with f·L/l instead of assuming an average camera. |
| `spatial_query` (B, GPU 1) | `spatial_query` | The query also FiLM-conditions stride-14 and stride-7 DPT features (one query block each), fused top-down into the stride-4 per-query features. The top-down paths are zero-initialised, so the decoder starts as the historical one. The fitted depth is upsampled by a learned convex (RAFT-style) x4 upsampler driven by stride-2 features that include the RGB skip. | Coarse per-query context ("is anything at ~q metres in this region?") at low cost (the coarse and mid grids are 8% and 33% of the fine grid's pixels). Edges are reproduced by choosing one side of a discontinuity instead of blending both. No extra attention: convolutions are cheaper and already cover the needed receptive field. |
| `geospatial_query` (C, first free GPU) | both | A + B; nothing else. | Tests whether the two are complementary. |

Added parameters (counted by hand from layer shapes; `./train.sh` prints exact counts from the meta-device
build):
* A: 0.12 M (ray encoder 50 k, camera FiLM 74 k);
* B: 0.33 M (multiscale query path 0.29 M, convex upsampler 39 k);
* C: 0.46 M.

That is under 0.2% of the model (DINOv2-L alone is 304 M). B adds roughly 20-25% to the per-query decoder
compute and nothing to the backbone. `./train.sh` measures the real step time and peak VRAM.

Camera policy: camera-ray models require K. Training uses only datasets with documented calibration
(`camera.CALIBRATION`); Hypersim's nominal camera is flagged `nominal`. `predict()` raises instead of
guessing when K is missing. Evaluation uses each split's documented intrinsics, never anything derived from
labels.

## 3. Shared changes (identical for A, B, C and the optional control)

**Training stability, stage 3:**
* gradual unfreezing: the last 8 blocks for the first 15% of stage 3, then all blocks;
* layer-wise LR decay 0.85;
* the decoder's stage-3 peak LR halved, with a 2000-step warmup;
* no weight decay on pretrained backbone weights;
* clipping at 1.0 (as before).

**Selection and stopping:**
* Selection uses the geometric mean of AbsRel over the validation sets, so equal relative changes on NYU and
  DIODE outdoor count equally. The arithmetic mean is also logged.
* Early stopping applies in stage 3 only, after 12 validations without improvement and never before 40% of
  stage 3. `best_infer.pt` always holds the best weights.

**Same data and sampling as the historical runs:** NYU 1, DIODE 1.5, Hypersim 1, vKITTI2 0.5; the same seed,
so the same validation scenes; crop 336x448. No zoom augmentation for any run: a camera zoom is ill-posed
for camera-free B, and a relabel is wrong for camera-aware A and C.

**Same optimisation:** AdamW, 16 images per optimizer step on one GPU (4 x accumulation 4), the same losses
(l1log, SILog, gradient, coarse, ratio 2.0), the same query sampling, depth range, curve fit and refiner.

**Same budget:** the same number of optimizer steps for all, planned from the slowest architecture's measured
stage-2 and stage-3 step times (default target 36 h, hard cap x1.35, both ending on a validation). There is
no hard-coded 40-hour stop.

**Loss:** unchanged. A normal or edge auxiliary loss was evaluated and not added: the multi-scale
log-gradient matching already constrains local structure, and normals from Kinect depth with holes are noisy.

**New validation diagnostics** (internal validation only; not benchmark claims):
* AbsRel by ground-truth distance (0-2, 2-5, 5-10, 10-30, >30 m);
* boundary AbsRel (within 2 px of depth edges);
* scale bias and spread;
* median-aligned AbsRel (diagnostic only);
* curve-fit vs refined AbsRel and δ1 (the refiner's gain);
* response calibration: mean S - T for queries within 15% of the true depth and beyond e times;
* for camera models, focal sensitivity d log z / d log f measured with the image fixed (geometry says 1;
  0 means the camera is ignored).

## 4. Initialization (no run initializes from another new run)

Every experiment starts at optimizer step 0 with a new optimizer and copies compatible tensors from
`teacher_v2/checkpoints/best_infer.pt`:
* DINOv2-L backbone, DPT decoder, trunk, refiner;
* the refiner's first convolution is extended with zero channels for the fit-confidence inputs.

The query decoder and the new modules start from their own initialization. `RUN/init_report.json` lists
every reused, extended and new tensor by name. The historical query runs (`query_teacher`, `query_teacher_v2`)
were also initialized from `teacher_v2`.

## 5. Comparability and what the results can and cannot show

* A vs B vs C: only the two flags differ (checked by `tests/test_experiments.py`).
* Against the historical `query_teacher`: the shared training changes (stage-3 schedule, selection metric,
  early stopping, 1 GPU) also differ. A win of A over `query_teacher` therefore does not by itself prove that
  camera rays helped. `./train.sh --with-control` queues `query_control` (the historical decoder with the
  same shared settings), which removes that caveat.
* C beating A and B suggests complementarity only if the margins exceed run-to-run noise (single seed;
  noise not yet measured).

## 6. How train.sh works

1. **Phase 1, while the old jobs still hold the GPUs:**
   * Linux; the venv at `$MAX_VENV` (default `~/vo_max/venv-cu128`) and its torch build;
   * both GPUs' identity through `CUDA_VISIBLE_DEVICES` (by UUID);
   * the dataset caches;
   * the cached DINOv2-L and `teacher_v2` weights (`HF_HUB_OFFLINE=1`: nothing is downloaded);
   * all three architectures built on the meta device with their parameter groups and teacher_v2 coverage;
   * the unit tests on the CPU, including tiny forward/backward passes of every variant;
   * run-directory compatibility and the queue decision.
2. **Hand-over:** `query_teacher` and `query_teacher_v2` are asked to stop. Each writes a final checkpoint,
   which is verified. They are never killed or deleted, and no other process is touched.
3. **Phase 2:** full-size stage-3 forward/backward/optimizer steps of each architecture on each GPU it may
   run on:
   * finite losses and gradients;
   * query dependence, and camera dependence for A and C;
   * peak VRAM below the card minus 0.75 GiB;
   * step times, which give the step plan.

   If anything fails, nothing starts, and `./train.sh --restore-legacy` hands the GPUs back to the old runs.
4. **Queue supervisor:** detached; it survives SSH disconnects; one per machine (lock). It launches A on
   GPU 0, B on GPU 1, and C on the first GPU that frees up, through `./scripts/max`'s isolation and claims.
   * A failed run is resumed from its checkpoint at most twice, then given up.
   * A user-stopped run is left alone; `./train.sh` resumes it.
   * A run that used up its budget is never extended automatically.
   * Running or finished runs are never touched.
5. **Rerunning `./train.sh`:**
   * If the supervisor is alive, it only asks it to re-check stopped or failed runs.
   * Otherwise it restarts the supervisor, which reads the saved plan. The step plan is reused, so runs
     stay comparable.

State: `~/vo_max/runs/_experiments/` (`state.json`, `queue.log`, `preflight-*.json`).

## 7. Risks and limitations

* Untested on GPUs: memory fit (B and C use more decoder activations), throughput, and the convergence of
  the new modules.
* Hypersim intrinsics are nominal; tilt-shift scenes are slightly wrong for the camera models.
* Camera-ray models need intrinsics at inference. For VO that is available; for arbitrary photos it is not.
* No zoom augmentation means no focal-length diversity beyond the four datasets' cameras (415-738 px). Camera
  zoom for the camera models alone would be a separate, follow-up ablation.
* Early stopping uses internal validation (a small NYU holdout from 795 images); it can stop late or early.
* Long-term targets (NYU AbsRel < 0.08 encouraging, < 0.06 competitive, ~0.045 frontier) are goals. The
  NYU training set here is the 795-image labelled subset; published frontier models use tens of thousands of
  raw frames.

Future work (deliberately not in this round, to keep the ablation clean):
* adaptive second-pass queries placed around the coarse depth;
* per-scene Hypersim intrinsics;
* camera-zoom augmentation for A and C;
* the raw NYU training split.
