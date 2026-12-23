# R2 protocol: does the ensemble gain survive, and can a label beat the ensemble?

Frozen 2026-12-22, before Block A was run and before any fresh family was downloaded or scored. Directive: `../../context/driver/R2_directive.md`; its kill criteria are adopted unchanged. `e = ln(pred/truth)`, median over valid pixels. |e| is reported as the mean over images, then the equal mean over sets.

## Block A (DIMED public results, exposed sets, no inference)
**A1. Frozen ensemble rule.** Candidate lineages whose weights we may use: MoGe family (moge2, moge3, metricanything_pointmap), FoundationGeo-1.1, UniDepthV2 (s/b/l), UniK3D (s/b/l). From each take the checkpoint with the lowest no-K |e|. Equal weights on log scale. The result is not changed after this.

**A2. Two-model control.** `size(X) + camera(UniK3D)`, with `size = e_K` and `camera = e_U - e_K`, for X = MetricAnything and MoGe-2. In deployment terms: run X with UniK3D's focal. This additive form is an approximation; Gate 1 measures the real thing.

**A3. Lineage test.** All pairs among the no-K checkpoints in `results/main`. Per set, gain = 1 - |e|(pair average) / |e|(better member), averaged over sets. Regress gain on: both members' |e| ratio, both members' |e|, and a same-lineage indicator; then add the within-set error correlation. Uncertainty: resample checkpoints (not pairs), 2,000 draws. Lineage is dropped as a claim if its coefficient interval includes 0 once correlation is included.
Lineage labels: MoGe-2, MoGe-3 and MetricAnything are one family. FoundationGeo is labelled separately; because it also builds on MoGe code, the test is repeated with it inside the MoGe family.

**A4. Models by views.** For scenes with at least 8 images: |median e over n views|, n = 1, 2, 4, 8, for MoGe-2, MetricAnything and the frozen ensemble. Also the within-scene and between-scene sd of `e` for each.

## Block B, Gate 1 (fresh families, inference)
- Parity first: our `e` against DIMED's per-image `metric_scale` on TUM-Ref (215 images, exposed). Pass: median absolute difference at most .01 and correlation at least .99, per model and regime. A model that fails is fixed or excluded before any fresh image is scored.
- Families, sampling, conventions and hashes go in `PANEL.md`, committed before scoring.
- Primary: mean |e|, no K, frozen ensemble against MetricAnything. Pass needs a gain of at least 8% over the fresh families together, a site-bootstrap interval above 0, and no family more than 5% worse. An interval crossing 0 with a favourable point is inconclusive.
- Camera-only verdict if the two-model control captures at least 80% of the ensemble's gain.

## Block C, Gate 2 and Block D
As in the directive. Their details are added in a dated amendment before each is scored.

## Amendment 1 (2026-12-22, before any fresh or video image was scored)
**Common input protocol for Gate 1.** Every fresh image goes through MoGe's evaluation loader (recentres the optical axis, crops), as in the parity check. Models run at resolution level 9 without output masking. ZEDD scenes val_0004, 0015, 0028, 0042 were viewed for data checks and are excluded, leaving 46.

**Gate 2 data (exposed, diagnostic).** ARKitScenes: the 20 S7 `dev` visits, up to 40 evenly spaced frames each. Argoverse 2: the 20 S7 `dev` logs, front camera, 40 evenly spaced frames, one-sweep lidar depth. ETH3D: every unlocked scene except delivery_area, terrace and pipes, as packaged by the MoGe benchmark, reported as indoor and outdoor. Images are used as they are, not recentred, because recentring needs the true principal point.

**Structure from motion.** pycolmap, SIFT, longer side 1024, exhaustive matching, one shared SIMPLE_RADIAL camera per scene, principal point at the centre. The starting focal is the median field of view predicted by the ensemble members. Largest model only. It gets no poses, depth or true intrinsics.

**Labels.** `r_i` = median over the frame's triangulated points of ln(ensemble depth / SfM depth). A frame is covered if it is registered with at least 30 usable points and the scene has at least 5 covered frames.
- L1: frozen ensemble per image, no K. Ensemble depth = the geometric mean of the four members' depths at each pixel.
- L2: L1 depth times exp(median_j r_j - r_i), so all frames of a scene share one consensus size.
- L3: as L2, with every member run with the single SfM focal of that scene.
- L4: as L2, with every member run with the true focal (ceiling).
- Uncovered frames keep L1. If the SfM focal is outside half to twice its starting value, the scene counts as failed and keeps L1.

**Gate 2 scoring.** `|e|` over all frames, averaged per scene, then over scenes. Scene bootstrap, 2,000 draws. Outdoor passes on either Argoverse 2 or ETH3D outdoor, but ETH3D has too few scenes to carry the claim alone and will be marked so. Coverage, focal error and failures are reported.

## Amendment 2 (2026-12-22, before any fresh image was predicted or any label scored)
Arms are built from full-resolution depth maps in `code/arms.py`; decisions in `experiments/R2/gates.py`.
- **Ensemble** = geometric mean of the four members' depths at each pixel. This is the deployable form of "equal log weights".
- **Depth output (i)** = MetricAnything geometry times one scalar, the median log ratio to the ensemble.
- **Depth output (ii)** = every member rerun with the geometric-mean focal of the four; MetricAnything's geometry times the consensus scalar.
- **Two-model control** = MetricAnything actually rerun with UniK3D's focal.
- |e| is averaged within a site, then over sites, then equally over families.
- Decision rule, as in the directive: FAIL if any family is more than 5% worse, if the gain is not positive, or if it is below 8% with an interval above 0. INCONCLUSIVE if the gain is positive but the interval crosses 0. PASS otherwise.
- Boundary F1 is dropped as uninformative here: outputs (i) and the ensemble's base share MetricAnything's geometry, so it cannot change under a scalar. Aligned AbsRel is reported for all arms.

## Amendment 3 (2026-12-22, before any label was scored)
The ARKitScenes frames fixed in Amendment 1 come from the sparse "upsampling" subset. SfM registered only 30 of 391 frames, so L2 and L3 would equal L1 almost everywhere. ETH3D registered 359 of 373. Only registration counts and focals were looked at.

Replacement: same 20 visits and videos, raw `vga_wide` video, 40 frames evenly spaced over the middle 20 seconds. Truth is the synchronised `lowres_depth` LiDAR map (0.1 to 5 m), upsampled by nearest neighbour. Family name `ARKitScenes-video`. All label and scoring rules are unchanged. The failed sparse set is kept as a coverage record: **SfM labels need overlapping video.**

## Amendment 4: Block D control (2026-12-23, before training)
**What.** A separate copy of MoGe-2's encoder and scale head predicts ln S. Geometry and focal stay frozen MoGe-2. Target: the ln S that makes the frozen no-K prediction match truth in the median.
**Data.** 453 ARKitScenes visits (4 frames) and 396 Argoverse 2 logs (6 front-camera frames), train buckets only, 4 views per frame with random zoom and aspect around the true principal point. **Two camera types only.** This is much narrower than MAGE's data, so a weak result here does not contradict MAGE.
**Training.** 6,000 steps, batch 8, 1,200 tokens, AdamW, encoder lr 1e-5, head 1e-4, warm-up 300, cosine to 0, smooth L1. Family, then scene, then view are sampled uniformly. Seeds 0, 1, 2. Last checkpoint; no selection.
**Gate before training.** Overfitting 64 views must reach mean absolute error below .03.
**Scoring.** Exposed benchmarks only (NYUv2, KITTI, unlocked ETH3D, iBims-1, DDAD, DIODE, HAMMER), no K, macro |e| against MoGe-2, scene bootstrap where scene names exist. No tuning on these numbers this round.
**Correction to Amendment 4 (before any evaluation).** The target was built from the frozen branch's ln S at 1,200 tokens and an error measured at 2,400, so what is learned is the correction `new - old` at 1,200 tokens. It is therefore applied as `e_new = e_MoGe2 + (new - old)` with both evaluated at 1,200 tokens. The first version of the evaluator used 3,600. Overfit gate: passed, .0103 on 64 views.
