# Coupled camera, scale and geometry: literature, identifiability, intrinsics handling and a first experiment series

Written 2027-01-02 for brief D, direction 3. Review only: nothing here was trained or measured. It builds on
`FINAL_REPORT.md`, `ARCHITECTURE.md` sections 1, 3 and 6, `DEPTHPRO_AUDIT.md` 1.2 and
`../recurrent_depth_20261228/LITERATURE.md`, and does not repeat that last note. Where a fact comes from there, it is
cited as "[LIT-1228]".

How sources were read, marked in every row:
- **[read]**: the HTML full text was fetched in this session through a summarising fetch. Numbers were quoted by that
  summary, not checked line by line against the PDF.
- **[abs]**: only the arXiv abstract was fetched.
- **[mem]**: from the reviewer's background knowledge, not fetched this session. Treat it as unverified.
- **[LIT-1228]**: read in the earlier note.

Check any number against the PDF before quoting it in a report.

Notation:
- One image, W x H pixels. Pinhole camera K with fx, fy (pixels) and principal point (cx, cy).
- Z(u) is metric depth at pixel u.
- Our model writes log Z(u) = g(u) + s + log(fx/W), where g is the mean-removed log canonical depth (shape, "G"), s is
  the global log-scale in canonical units (this includes our constant log 3), and fx/W is the camera ("C").

## 1. Prior work

| work | link | what exactly is done (relevant part) | data / model scale | measured gain (as reported) | read |
|---|---|---|---|---|---|
| UniDepth (v1) | https://arxiv.org/abs/2403.18913 | A self-promptable camera module predicts a dense camera representation that conditions the depth features. A geometric invariance loss keeps camera-prompted features consistent across augmentations. Output separates camera (rays) from depth. | see V2 | in V2's Table XI: camera conditioning raises delta1 50.1 to 54.5 (zero-shot aggregate) | [abs]; numbers via V2 [read] |
| UniDepthV2 | https://arxiv.org/abs/2502.20110 | Four camera tokens (initialised like class tokens) pass through 2 self-attention layers and predict multiplicative residuals on fx, fy, cx, cy around a centred-pinhole start. Rays are backprojected, normalised to the sphere and written as azimuth/elevation, then sine-encoded (128 ch). Depth features are conditioned by **cross-attention** at each resolution: MLP(CA(F, E)). Geometric invariance loss: L1 between one augmented view's output mapped into the other view and a stop-gradient copy of the other, bidirectional, rescale 2^U[-2,2], shift U[-0.1,0.1], weight 0.1. An uncertainty map is trained by L1 to the detached log-depth error (weight 0.1). Single pass, no iteration. | 23 datasets, ~16 M images. ViT-S/B/L = 34 / 114 / 354 M parameters. 300 k iterations, batch 128. | Camera conditioning: delta1 49.3 to 54.5, F_A 49.2 to 56.0 (zero-shot). Putting L_con on Z vs on the features: 54.5 vs 55.3. No run without L_con is reported. Uncertainty: nAUSE 0.20-0.22 in-domain, 0.54-0.65 zero-shot (ranking degrades under shift). | [read] |
| Metric3D / Metric3D v2 | https://arxiv.org/abs/2404.15506 | Canonical camera space (focal f_c). Either relabel the depth, D_c = D f_c/f, or resize the image by f_c/f (principal point scaled too). Inference divides back. This **needs the focal at test time**: the paper calls single-image focal "ill-posed", assumes known focal, and chooses internet-photo focals by hand from the shape. ConvGRU refinement at 1/4 resolution: depth, unnormalised normal and hidden state. Each step adds predicted deltas; H0 is re-fed. | 16 datasets, >16 M images. ConvNeXt-L, DINOv2-reg S/L/g. 800 k iterations, batch 192. | AbsRel on KITTI / NYU zero-shot: no canonical transform 0.568 / 0.584; CAM-Convs 0.178 / 0.333; CSTM_image 0.097 / 0.210; CSTM_label 0.081 / 0.212. f_c = 1000 "slightly better". Best step count 4-8 [LIT-1228]; "more steps do not consistently help" [read]. | [read, first 100 k chars] |
| Depth Pro | https://arxiv.org/abs/2410.02073 | Canonical inverse depth C = f/(W Z). A separate FOV head is trained after the depth network, on focal-diverse data. The metric depth is multiplied by the estimated focal (the same coupling as ours, `DEPTHPRO_AUDIT.md` 1.2). | see [LIT-1228] | FOV delta25: depth encoder only 60.0, separate encoder 74.4, both 78.2 [LIT-1228] | [LIT-1228] |
| MoGe | https://arxiv.org/abs/2410.19115 | Affine-invariant point map (x, y, z up to scale and z-shift). Focal and shift are recovered by a closed-form / 1-D optimal-alignment solver, with the principal point at the centre. | millions of images, ViT-L | not re-read | [mem] |
| MoGe-2 | https://arxiv.org/abs/2507.02546 | As MoGe, plus a class-token MLP for the global metric scale (a conv head was worse). Focal enters depth only through the shift. Crop augmentation keeps the view inside the source image (no padding) and recentres the principal point. | see [LIT-1228] | our copy: focal recovery costs 0.019 size with a guessed camera (Stage 20) | [LIT-1228] + our measurement |
| Depth Anything 3 | https://arxiv.org/abs/2511.10647 | Target is depth plus a per-pixel 6-D ray map r = (t, d), d = R K^-1 p (unnormalised). Point P = t + D d. A dual-DPT head (shared reassembly, separate fusion) predicts depth and rays. Intrinsics for one view come from a DLT homography between canonical and predicted rays, then an RQ decomposition. An additional camera-token head predicts FOV, quaternion and translation. DA3-Metric follows Metric3D's canonical transform with f_c = 300. | public data, teacher-student, DINO ViT-S to g | Table 6 (Auc3, multi-view): depth+ray 48.7 vs depth+cam 10.8 (HiRoom), 35.5 vs 13.3 (ScanNet++). Adding the camera head gives a mixed result. This is a multi-view pose result, not monocular metric depth. | [read] |
| DUSt3R / MASt3R | https://arxiv.org/abs/2312.14132, https://arxiv.org/abs/2406.09756 | Focal from a predicted point map: principal point fixed at the centre, f = argmin sum_i conf_i \|\|(u_i - c) - f (X_i/Z_i, Y_i/Z_i)\|\|, solved robustly (Weiszfeld). Confidence-weighted. No metric scale in DUSt3R; MASt3R adds metric point maps. | multi-view, ~8.5 M pairs (DUSt3R) | focal quality not re-read | [mem] |
| GeoCalib | https://arxiv.org/abs/2409.06704 | A network predicts a dense Perspective Field (up-vector and latitude per pixel) plus per-pixel confidences, which are **unsupervised** and get gradient only through the optimiser. A differentiable Levenberg-Marquardt solve (10 iterations in training, initial damping 0.1) finds gravity (roll, pitch), log f and distortion. Trained end to end through the solver. Trivial initialisation (f = 0.7 max(W,H)) was as good as clever ones. | 2,912 panoramas to 37 k crops (vFoV 20-105 deg). SegNeXt. 75 k steps. | Median FoV error in deg: Stanford2D3D 3.21 vs ParamNet* 9.01, DeepCalib* 6.67; LaMAR 3.03 vs 14.71 / 10.93. Ablation (MegaDepth FoV): LM alone 8.70; + end-to-end 7.22; + learned confidences 4.80; final 4.46. **The solver alone did not help; training through it with confidences did.** Gravity is estimated better than FoV. | [read] |
| Perspective Fields | https://arxiv.org/abs/2212.03239 | Per-pixel up-vector + latitude, claimed invariant/equivariant to crop, warp and rotation. ParamNet regresses camera parameters from the fields. | | numbers not read (GeoCalib's table gives ParamNet's) | [abs] |
| WildCamera | https://arxiv.org/abs/2306.10988 | Dense "incidence field" (per-pixel ray), claimed invariant to crop and resize. RANSAC recovers all 4 intrinsics. Notes that intrinsics from depth/normal maps need low-bias depth. Applications include crop/manipulation detection. | | no numbers in abstract | [abs] |
| CoL3D | https://arxiv.org/abs/2502.08902 | A shared Swin + iDisc-style decoder feeds a depth head and a camera head. The camera head predicts an incidence field as a residual on a canonical-focal field. Coupling is a **Chamfer loss** on the point cloud built from predicted depth and predicted intrinsics. Single pass, no iteration. | single-dataset training (NYU 24 k, KITTI 23 k, Taskonomy-tiny 250 k) | NYU RMSE: no camera head 0.295; naive joint 0.307 (worse); + canonical + Chamfer 0.294. FoV error 0.731 to 0.709. **Naive joint training hurt depth; the coupled version only recovered it.** | [read] |
| LeReS | https://arxiv.org/abs/2012.09365 | Stage 1: affine-invariant depth. Stage 2: point-cloud encoders (applied to the cloud unprojected with the current estimates) predict the depth shift and the focal. From memory, the shift and focal modules are applied one after another on distorted clouds. | | abstract has no numbers | [abs]; sequential detail [mem] |
| Single View Metrology in the Wild | https://arxiv.org/abs/2007.09529 | Jointly estimates camera orientation, FOV and absolute scale through object priors (people, cars) and bounding-box projections. From memory, a multi-stage refinement of camera and heights. | | no numbers in abstract | [abs]; refinement [mem] |
| CAM-Convs | https://arxiv.org/abs/1904.02028 | Camera-aware channels (centred coordinates and FOV maps) are concatenated into the conv decoder. | | Lost clearly to the canonical transform in Metric3D v2's Table IX (above). | [abs] + Metric3D v2 table [read] |
| ZeroDepth, UniK3D, Depth Any Camera | https://arxiv.org/abs/2306.17253, https://arxiv.org/abs/2503.16591, https://arxiv.org/abs/2501.02464 | Ray/camera embeddings as encoder input (ZeroDepth). Spherical-harmonic ray basis for any camera (UniK3D). Equirectangular canonical space for wide FOV (DAC). | | not re-read | [mem] |
| IEBins | https://arxiv.org/abs/2309.14137 | Iterative elastic bins. A GRU (separable 5x5 convs) at 1/4 resolution updates a per-pixel distribution over 16 bins per stage, and the search range narrows each stage. Maximum 6 stages. | NYU, KITTI, SUN RGB-D (single-dataset) | NYU AbsRel by stage count: 1: 0.093, 2: 0.090, 4: 0.088, 6: 0.087, 7: 0.087. Elastic vs fixed bin: 0.087 vs 0.090 (NYU), equal on KITTI. | [read] |
| iDisc, NeWCRFs | https://arxiv.org/abs/2304.06334, https://arxiv.org/abs/2203.01502 | iDisc: cross-attention to a small set of learned "internal discretisation" tokens. NeWCRFs: window fully-connected CRF decoder. Neither iterates over camera or scale. | single-dataset | not re-read | [mem] |
| RAFT (iteration template) | https://arxiv.org/abs/2003.12039 | Tied ConvGRU; state = flow + hidden; correlation re-queried each step; gamma-weighted loss on all iterations; convex upsampling (which we already use). | | tied > untied for flow [LIT-1228] | [LIT-1228] |

**Search result on the owner's exact question.** This is a limited search: one extended web search plus the fetches
above. It found **no** published single-image method that iteratively refines focal, global metric scale and dense
geometry together, each conditioned on the others. The nearest pieces are:
- GeoCalib: an iterative camera solve from a dense field.
- Metric3D v2 and IEBins: iterative refinement of geometry only.
- LeReS: sequential shift then focal.
- CoL3D: one-pass camera + depth with a consistency loss.
- Single View Metrology: camera + scale from object priors.

"Not found" is not proof of novelty. Even if novel, the combination is incremental over these pieces.

**What the evidence supports, for design:**
1. **Camera-conditioned geometry features help at scale.** UniDepthV2 reports +5.2 delta1 with ~16 M images. But
   Metric3D v2 found a canonical label/image transform much better than CAM-Convs channels. We already have the
   canonical transform.
2. **Camera from a dense geometric field via a differentiable, confidence-weighted solve beats direct regression only
   when trained through the solve.** GeoCalib shows this for gravity and FOV. Whether it carries over to focal-from-depth
   is not shown.
3. **Naively adding a jointly trained camera head can hurt depth.** See CoL3D on NYU.
4. **Iterative geometry refinement gives small, saturating gains:** IEBins 0.093 to 0.087 on NYU; Metric3D v2 peaks at
   4-8 steps.
5. **No source shows iteration reducing global *scale* error** (as [LIT-1228] also found).

## 2. Identifiability from one image

Pinhole projection: u = fx X/Z + cx, v = fy Y/Z + cy. Four symmetries matter.

1. **Global scale.** Scaling the scene, (X, Y, Z) to (aX, aY, aZ), leaves the image unchanged for any a. So **metric
   scale is never identifiable from geometry**. It comes only from learned priors: object sizes, room heights, camera
   height above the floor, texture statistics.
2. **Focal-distance (dolly-zoom).** Take a scene at mean distance Z0 with depth range dZ. The image changes to first
   order only through fx/Z0. The perspective term that separates f from Z0 scales with dZ/Z0.
   - With f to a f and Z0 to a Z0 (extent held fixed), the image changes by O((a - 1) dZ/Z0).
   - **Focal is identifiable only through perspective effects**: converging parallels, foreshortening of known angles,
     and size change with depth. It fails for far or shallow scenes.
   - For our indoor photos dZ/Z0 is typically large (rooms), so focal is well posed there; it is poorly posed for close-up
     planar shots. This is the reasoning behind Metric3D's "ill-posed" statement and WildCamera's "needs low-bias depth".
3. **Focal-shift coupling.** If the network outputs affine-invariant depth (unknown scale and shift), focal and shift
   must be solved together. MoGe/DUSt3R/LeReS do this. A wrong focal is partly absorbed by a wrong shift, which is our
   measured 0.019 size loss for the copy (Stage 20).
4. **The canonical quantity.** Z/f = (object size in metres)/(object size in pixels).
   - This is identifiable from **object priors alone, without the focal**. It is why Depth Pro and we predict
     log(Z W/fx).
   - Metric Z then needs fx separately: log Z = g + s + log(fx/W).
   - In this parametrisation **s (canonical scale) and log fx are exactly redundant under a metric-only loss.** The null
     direction (s + c, log fx - c) leaves every metric depth unchanged.

**Principal point and aspect.**
- With cx, cy free, focal is less constrained: a shift of the principal point and a tilt of the scene trade off.
- MoGe, DUSt3R and Depth Pro all fix the principal point at the centre. Square pixels (fx = fy) are universal in modern
  cameras.
- fx != fy arises only from anisotropic resizing. It is **unidentifiable** unless training includes it.
- Our MLP regresses fy and cx/cy too. With our crop augmentation the principal point does move, so predicting it is
  defensible. Tying fy = fx is simpler and removes one redundant degree of freedom.

**Gravity.**
- Known gravity (an IMU, or a predicted up-vector as in Perspective Fields/GeoCalib) plus a floor-plane or camera-height
  prior gives metric scale: handheld camera height is roughly 1.2-1.7 m (a rough prior, not measured here).
- GeoCalib reports gravity is estimated more accurately than FOV.
- Gravity must not be a deployment input under our rules, but a predicted up-field could be an auxiliary output.
- Whether our ARKit lists keep the gravity-aligned poses is **not checked**.

**What the literature says about focal-scale coupling in depth error.**
- In canonical designs (Depth Pro, ours) a relative focal error is the same relative depth error
  (`DEPTHPRO_AUDIT.md` 1.2; `ARCHITECTURE.md` 6.8).
- Metric3D v2 declines to estimate focal at all.
- "What the Averages Hide": 79.3 % of failed images without intrinsics had correct structure but wrong scale
  [LIT-1228].
- Two zoom-sensitivity papers: digital zoom breaks metric depth without the true intrinsics [LIT-1228, abs only].

**Our own data says the focal is not our current bottleneck.**
- Our size error barely moves when the true camera is given (0.1634 vs 0.1659, FINAL_REPORT section 5).
- So on the development photos, **almost all of our scale error is in s, not in fx.**
- Prediction (unverified): coupling that improves the camera cannot lower our in-distribution size error much. A gain
  would have to come from better s or better g.

**Keeping S and C from duplicating each other** (what each option does, and what breaks without it):
1. **Explicit camera supervision on log fx.** We have it (weight 0.4). It fixes log fx to the true value and pins the
   null direction.
2. **A known-camera metric loss.** We have it (weight 0.5): the metric depth computed with the *true* fx must be right.
   This trains s independently of the fx estimate. This is why our K-protocol size is good.
   - In a coupled loop, S must also be trained in a branch where C is replaced by the true camera.
   - Otherwise S learns to compensate C's errors: U-mode looks fine and K-mode degrades.
3. **Mean removal in g.** We have it. g cannot carry scale, so s is the only scale path. Keep this in every iteration:
   subtract the spatial mean after every residual update.
4. **Stop-gradient on the camera in the S-module input** (option). S sees C's value but does not back-propagate into
   it, so S cannot pull C toward a compensating value. RAFT-style detaching of state between iterations is similar.
5. **Diagnostics.**
   - Per-photo correlation of (s error, log fx error) in U-mode. A strong negative correlation means compensation.
   - The K-mode sensitivity dlog Z / dlog f_given. It should be 1 for our canonical head. Below 1, the model ignores
     the given camera.
   - The U-K gap.
6. **Consistency constraints.**
   - Geometric invariance (UniDepthV2): predictions for two crops/zooms of one photo, mapped into a common frame, must
     agree in metric depth. This directly penalises a focal that does not track the zoom.
   - Point-cloud consistency (CoL3D Chamfer, or our MoGe-style shape terms unprojected with the *predicted* K instead
     of the labelled K) gives the camera a geometric gradient. Our current shape terms send no gradient to the camera
     (`ARCHITECTURE.md` section 6, loss list).

## 3. Intrinsics under crop, resize, flip and zoom

Convention (state it in code): pixel centres at integer coordinates; the image covers [-0.5, W - 0.5]; this is OpenCV's
convention for K. The "continuous" convention (centres at i + 0.5) differs by half a pixel in cx, cy only.
- **Crop** at offset (x0, y0), size w x h: fx' = fx, fy' = fy, cx' = cx - x0, cy' = cy - y0. Depth values unchanged.
  If a representation uses fx/W, then W becomes w after the crop; not updating it is a bug.
- **Resize** by sx = W'/W, sy = H'/H.
  - With half-pixel resampling (cv2.resize, torch align_corners=False): fx' = sx fx, fy' = sy fy,
    cx' = sx (cx + 0.5) - 0.5, cy' = sy (cy + 0.5) - 0.5.
  - In the continuous convention: cx' = sx cx.
  - With align_corners=True: fx' = fx (W' - 1)/(W - 1) and cx' = cx (W' - 1)/(W - 1).
  - Depth values are unchanged. Use nearest (or validity-aware) resampling for depth: bilinear creates flying pixels at
    edges.
- **Crop then resize** (digital zoom by z about a window at (x0, y0) of size W/z x H/z, resized back to W x H):
  fx' = z fx, fy' = z fy, cx' = z (cx - x0 + 0.5) - 0.5. Metric depth is unchanged. Our canonical target
  g + s = log(Z W/fx') drops by log z, so the network must infer z from content. This is exactly the zoom-sensitivity
  problem.
- **Zoom out with padding**: fx' = z fx with z < 1, and cx' = z (cx + 0.5) - 0.5 + pad_x. The padded border is a
  shortcut cue for z, which the network can learn and which never occurs at deployment. MoGe-2 avoids padding.
  `data.py` zoom_min 0.8 pads with the ImageNet mean (observed).
- **Horizontal flip**: cx' = W - 1 - cx (integer-centre convention) or W - cx (continuous). fx, fy, cy unchanged.
  - After an off-centre crop, forgetting this is a large error (2 |cx - (W - 1)/2|), not a half pixel.
- **Vertical flip** is analogous in cy. 90-degree rotation swaps (fx, fy) and maps (cx, cy) to (H - 1 - cy, cx) for a
  clockwise turn.
- **Anisotropic resize** (aspect change, e.g. Depth Pro's square 1536 input): fx and fy scale differently. Any solver
  that assumes fx = fy (MoGe, DUSt3R) is then wrong. Depth Pro avoids it by defining C through the original W and fx
  (`DEPTHPRO_AUDIT.md` 1.2).
- **FOV conversions**: fx = 0.5 W / tan(hfov/2). Pairing a vertical FOV with W, or mixing focal normalisations (ours
  fx/W; MoGe relative to the half-diagonal; Metric3D pixels with f_c = 1000; DA3-Metric f_c = 300), are common
  mistakes.
- **Canonical relabelling** (Metric3D CSTM_label): D_c = D f_c/f. Image unchanged.
- **Common mistakes:**
  - not updating cx after a crop;
  - scaling depth values on resize;
  - applying the image flip but not the cx flip;
  - normalising by the pre-crop W;
  - mixing pixel conventions between the data loader and evaluation;
  - computing the focal label from EXIF mm without the sensor width;
  - letting padding reveal the zoom.

**Observed in our code (read-only, not tested):**
- `research_reset/match/data.py` scales K by diag(sx, sy, 1) (continuous convention) and flips with cx' = W - cx
  (continuous).
- `remote/flip.py` flips with W - 1 - cx (integer-centre).
- `remote/camera.py` crop-resize uses cx' = (cx - x) w/cw (continuous).
- These are internally consistent within each file but differ between training and the flip read-out by about one
  pixel (0.16 % of 640). That is negligible for depth, but should be made one convention with a unit test before any
  principal-point result is reported.

## 4. Recommended first series (ViT-S, 8,000 steps, batch 8, one GPU)

**Baseline B0** = `detail12_moge5_blur`, three seeds already trained (FINAL_REPORT section 2). Reuse them; re-run only
if the code digest changes.

All arms below keep:
- the DINOv2-S trunk and the four taps;
- the recipe, augmentation, loss terms and weights;
- the seeds 0/1/2;
- the same photos.

Only the head changes. The recurrent state lives at 30 x 40 or 60 x 80. FLOP estimates below are back-of-envelope, not
measured:
- One ConvGRU of three 3x3 convs on 64 ch at 30 x 40 is about 0.5 GFLOP per iteration (~2 GFLOP at 60 x 80), against
  88.85 for B0.
- So K = 4 at 60 x 80 is about +9 % compute.
- Because the extra cost is small, equal-data-exposure (same 8,000 steps) is the primary comparison. An equal-compute B0
  (steps x measured time ratio) is needed only where training time grows more than 10 %.

State per iteration k:
- hidden h_k (64 ch);
- g_k: mean-removed log canonical depth at 1/4 resolution;
- s_k;
- c_k = (log fx/W, cx, cy) with fy tied to fx;
- optionally log-variances sigma_g (per pixel), sigma_s and sigma_c.

Rules for every update:
- All updates are residual in log space, with tanh-bounded steps.
- g is re-centred after every update.
- Supervise every iteration with RAFT's gamma = 0.8 weighting.
- The final output uses the convex upsampler we already have.

| id | design | what it tests | extra params (est.) |
|---|---|---|---|
| C1 | **One pass, camera-conditioned decoder.** Sine-encoded ray angles (atan((u - cx)/fx), atan((v - cy)/fy)) from the predicted camera (U) or the given camera (K) are added through a zero-initialised 1x1 conv at the 30 x 40 and 60 x 80 decoder levels. No iteration. | the value of C into G alone (UniDepthV2's mechanism in a cheap form). Stage 21 put camera features in the *encoder* and failed; this is the decoder. | ~0.02 M |
| C2 | **One refinement, G into S and C.** After B0's decoder, an attention-pooling module over the decoder features and g (4 heads, 64 ch) plus [cls, mean] outputs Δs and Δc. | geometry-conditioned scale and camera. Stage 24's richer head was on pooled tokens only, not on decoded geometry. | ~0.1 M |
| C3 | **Full coupled loop, tied weights, K = 4**, order G, then S, then C as in the brief. The G-module is a ConvGRU on [F_proj, g_k, rays(c_k), s_k broadcast]. The S/C-module is C2's pooling on [h_k+1, g_k+1] with inputs s_k, c_k, and predicts Δs, Δc and their log-variances. Training samples K from {1..6}, evaluated at 1, 2, 4 and 8. | the owner's hypothesis | ~0.3 M |
| C3-sim | C3 with a simultaneous update (all three modules read state k) | update order | same |
| C4 | **Solve-and-fuse camera.** Add 2 xy channels (a point map, as recommended in FINAL_REPORT 8.3). A differentiable confidence-weighted ridge solve of fx and shift from the points (our existing `reference_fit` solve plus per-pixel confidence, GeoCalib/DUSt3R-style). It is fused with the regressed fx by inverse-variance weighting. One pass, or inside C3 as the C-module. | geometry-derived camera without the copy's 0.019 penalty; also tests the point-map output | ~0.01 M + 2 ch |

**Controls (required before any gain is attributed to *coupling*):**
- **X1 "cut links".** C3 with the same weights, iterations and FLOPs, but the cross inputs replaced by constants:
  - rays from a fixed nominal camera;
  - s_k not broadcast;
  - the S/C-module sees only [cls, mean] and h (not g).

  This is iteration without coupling. **C3 minus X1 is the coupling effect.**
- **X2 "untied".** C3 with separate weights per iteration (about 4x head parameters). Separates sharing from capacity.
- **X3 "parameter- and FLOP-matched one pass".** B0 with its decoder widened (64 to about 80 channels) until the head
  parameters and FLOPs match C3. Separates capacity from recurrence.
- **X4 "loss only".** B0 with the MoGe-style shape terms unprojected with the *predicted* K, so the camera gets a
  geometric gradient (CoL3D-style). No architecture change. If X4 matches C3, the coupling is a loss effect.
- **X5 "oracle inputs"** (diagnostic, evaluation only): feed the true camera, and separately the true s, into C3's
  loop.
  - If the true s does not improve g, drop the S-into-G link.
  - If the true camera does not improve s, drop the C-into-S link.
- **X6 "wrong camera"** (evaluation only):
  - Shuffle cameras across photos in the loop's ray input, and separately perturb the given K by ±20 %.
  - If the output is unchanged, the model ignores its camera input and "coupling" is nominal.
  - For our canonical head, the expected response is dlog Z / dlog f = 1.

**Schedule and gates** (to be registered in PREREG before the first run):
1. Implementation checks first: gradient flow to every module; K = 1 reproduces B0's output when the new convs are zero;
   checkpoint/resume; no NaN at K = 8.
2. Seed-0 screen of C1, C2, C3 and C4 with X1 and X3 (6 runs, about 6-7 h at ~3,600-4,000 s each on the 4080).
3. Our seed spread in raw error is about 0.015 (0.187-0.202). So a seed-0 screen only filters clear failures. Suggested
   rule: drop an arm whose raw or size is worse than B0 seed 0 by more than 0.01, or whose shape is worse by more than
   3 %.
4. Survivors and their matched controls get seeds 1-2. Verdicts use paired room/scene bootstrap as in
   `remote/verdict.py`, with the primary endpoint size (where an effect is plausible) and shape as a guard.
5. ViT-B confirmation only for an arm that beats **both** B0 and its X1/X3 controls on three seeds.
6. Combinations (e.g. C1 + C4) only after each passes alone.

**Predicted failure modes (hypotheses, not observations):**
- (a) **No in-distribution gain on size.** The focal is not our bottleneck (section 2), and the S-module's new
  information (decoded g) may already be available in the tokens. Stage 24 is weak evidence of this.
- (b) **Compensation.** s learns to cancel c errors. U looks fine, K-mode size worsens, and the errors become
  negatively correlated. Watch the K column.
- (c) **Shape gains from extra decoder compute, not coupling.** C3 ≈ X1 ≈ X3. IEBins and Metric3D v2 suggest gains of a
  few percent that saturate by 4-6 steps.
- (d) **Camera collapse to a dataset prior.** ARKit devices and Hypersim have few distinct focals, and zoom augmentation
  is only 0.8-1.25. The camera module then learns "which dataset" rather than geometry. X6 and the zoom sweep
  (section 5) expose it.
- (e) **Drift past training iterations** at K = 8 (Deja View collapses past ~30 steps [LIT-1228]). Mitigate with
  bounded steps, re-centring and random K.
- (f) **CoL3D-type degradation** from naive joint heads (C2 without the K-branch loss).
- (g) **Instability from exp/clamps.** Our read-out clamps log Z to ±9. Check for saturation.

**One recipe-level confound to fix before the series:**
- If the series widens the zoom range (needed to make camera coupling matter), B0 must be retrained with the same
  range. That is then a new pair, not a comparison with the existing B0 seeds.
- Prefer crop-only zoom (1.0-2.0, no padding) for all arms.

## 5. Measuring camera sensitivity and unseen cameras with existing data

No downloads are needed. Use development photos only. NYU, iBims and DIODE are reported as exposed diagnostics and
never ranked on.

1. **Digital-zoom sweep (synthetic unseen focals).**
   - Centre crops with z in {1, 1.15, 1.3, 1.5, 1.75, 2.0}, resized back with exact K updates (section 3).
     `remote/camera.py` already implements z = 1.3 ("long").
   - Values above 1.25 lie **outside the training zoom range**, so they are a clean "unseen focal" test within our
     domain.
   - Report per z:
     - the log fx error;
     - the slope of predicted log fx against log z (ideal 1);
     - size, shape and raw in U and K;
     - the **zoom consistency**: the median |log Z_z - log Z_1| on the overlapping region. This is label-free; ideal 0.
2. **Off-centre crops.** Windows shifted by ±10-20 % of W. This tests cx prediction and the depth invariance to
   principal-point shift. Report the cx error in pixels and the size change.
3. **Aspect perturbation.** Anisotropic resize by 0.85-1.15 in x only (fx != fy). Tests whether tying fy = fx hurts and
   whether the model uses fy. Diagnostic only: it is not realistic.
4. **Given-camera response (K mode).** Scale the given fx by {0.8, 0.9, 1.1, 1.25} and regress the change of
   median log Z on log scale.
   - Canonical models should give 1.
   - Coupled models that trust their own estimate give less than 1, which is bad in K mode.
5. **Natural camera cohorts.**
   - Bin the development photos by their true fx/W, which varies by ARKit device and Hypersim scene.
   - Report errors per bin and against the distance from the training fx/W distribution. Report the bin counts: some
     bins will be tiny.
   - The brief says Hypersim has "a few focal lengths"; their actual spread in our lists is **not checked here**.
   - A stricter leave-camera-out test needs retraining without one fx/W cluster. It costs one run per arm, so do it only
     for a finalist.
6. **Cross-domain.** Train on ARKit only and test on Hypersim photos (and the reverse). This is a domain shift, not a
   camera shift. It costs an extra run per arm, so finalists only.
7. **Error correlation.**
   - Per-photo Pearson/Spearman correlation of size errors between B0, the MoGe-2 copy and each coupled arm. Existing
     per-photo CSVs cover B0 and the copy.
   - The brief's "correlation of scale errors across foundation models" is only answerable for models we have run. No
     released models are scored.
   - Also report the within-model correlation of (s error, log fx error) for the compensation check.
8. **Exposed diagnostics.** Score NYU, iBims and DIODE under U and K with their own K; report only.
9. **For every number:** the protocol (U/K, raw/aligned), valid pixel and photo counts, and room/scene-bootstrap
   intervals.

**Unknowns flagged:**
- The gravity availability in our ARKit lists.
- The real spread of focals in the Hypersim lists.
- Whether any coupled variant beats B0 at all.
- Every [mem] row in section 1.
