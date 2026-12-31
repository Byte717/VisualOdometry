# Prior art and in-repo precedent for the "scale-preserving hierarchical geometry decoder" (written 2026-12-31)

Proposed challenger (BRIEF_20261231.md, section 4): log depth = s + G + R.  s = global log scale, G = coarse normalized
log depth, R = fine residual from an inexpensive local RGB branch, made zero-mean inside every coarse cell (R <- R - cellmean(R)),
so detail cannot move any coarse cell's mean log depth.  Coarse and fine parts are supervised separately with valid-pixel
masks; reconstruction is differentiable.

Scope and honesty notes.
- Literature search: about 15 web searches and about 12 page or code fetches on 2026-12-31.  For most papers only the
  abstract, the HTML method section or one code file was read, not the full paper.  "Not verified" marks details that were
  not read in a primary source.  The search was not systematic (no citation-graph sweep, no Google Scholar export); work
  outside depth estimation, super-resolution and climate downscaling was hardly searched.  Nothing below is a novelty
  claim: it lists what was found and what was not found.
- Repo search: `research_reset/match/*.py` and the ANALYSIS / PREREG / CURRENT_STATE / NEXT_EXPERIMENTS / reviews files of
  the five campaigns named in the brief.  Numbers are copied from the file named next to them.  No Python was run.

---------------------------------------------------------------------------------------------------------------------------

## Part 1. Prior work

### 1.1 The closest matches to the exact constraint

**(a) Lee and Kim, "Monocular Depth Estimation Using Relative Depth Maps", CVPR 2019.**
Jae-Han Lee, Chang-Su Kim.  https://openaccess.thecvf.com/content_CVPR_2019/html/Lee_Monocular_Depth_Estimation_Using_Relative_Depth_Maps_CVPR_2019_paper.html ;
code https://github.com/jaehanlee-mcl/monocular-depth-estimation-using-relative-depth-maps
- What it does: a CNN predicts ordinary depth at several scales and sparse relative depths between region pairs; the
  relative maps are completed with ALS (rank-1 comparison matrix); all maps are decomposed into components and
  recombined with optimal weights.
- Decomposition (read in the authors' `depth_decomposition.m`): every scale is made by box-averaging log depth (geometric
  mean of each 2x2 block); each component is the ratio fine / box-upsampled coarse, i.e. in log space
  log(fine) - up(log coarse).  The coarsest (1x1) level is the global geometric mean.  Reconstruction is multiplicative and
  telescopes back to full resolution.
- Exact zero-mean-per-cell constraint: **yes, in log depth, for the decomposition of predicted maps** (box path: the log
  residual sums to zero over every 2x2 block, by construction).  The ground-truth path in the same file resizes with
  `lanczos3`, so there it holds only approximately; one non-integer resize (256 -> 427x561) also breaks exact blocks.  A
  search snippet quotes the paper's Proposition 3 as "the arithmetic mean of each residual map ... is zero"; the PDF itself
  returned HTTP 403, so the proposition's exact wording is **not verified**.
- Difference from the challenger: the decomposition is applied to whole predicted maps from separate scale outputs and
  combined afterwards (not, as far as read, a single end-to-end decoder that emits a constrained residual); there is no
  separate metric-scale head (2019, relative/NYU setting); per-component supervision does exist (they decompose GT into
  the same components).  This is the most direct precedent found for "global log mean + per-scale log residuals that
  are zero-mean per coarse cell".

**(b) Hard "downsampling-consistent" output layers in super-resolution / downscaling.**
- Geiss and Hardin, "Strictly Enforcing Invertibility and Conservation in CNN-Based Super Resolution for Scientific
  Datasets", Artificial Intelligence for the Earth Systems 2(1), e210012, 2023 (arXiv:2011.05586, first version 2020).
  https://arxiv.org/abs/2011.05586 .  A differentiable final layer makes the HR output exactly reproduce the LR input under
  2D-average (N x N block) downsampling.  Whether their operator is additive or multiplicative: **not verified** (abstract
  only read).
- Harder, Hernandez-Garcia, Ramesh, Yang, Sattegeri, Szwarcman, Watson, Rolnick, "Hard-Constrained Deep Learning for
  Climate Downscaling", JMLR 24 (2023), paper 365.  https://jmlr.org/papers/v24/23-0158.html , https://arxiv.org/abs/2208.05424 .
  Read in the arXiv HTML: the Additive Constraint Layer is y_j = y~_j + x - (1/n) sum_i y~_i over each N x N super-pixel,
  so every block mean equals the LR value x exactly; multiplicative and softmax variants also exist.
- Bahat and Michaeli, "Explorable Super Resolution", CVPR 2020 (arXiv:1912.01839).  https://arxiv.org/abs/1912.01839 .
  A module wrapping any SR network that analytically guarantees the output downsamples to the LR input.  A search summary
  describes it as a projection with H^T(HH^T)^-1; the exact form and kernel were **not verified** on the page.  (For a box
  kernel such a projection reduces to "subtract each block's mean, add the LR value" - my derivation, not their text.)
- Exact constraint: **yes, mathematically the same operation** (subtract the per-block mean of a residual / output so the
  block mean is fixed), but in image or climate-field super-resolution where the coarse field is an *observed input*, not a
  network prediction, and not in log depth.
- Difference: in the challenger G is itself predicted, so the constraint does not inject any information; it only
  removes the fine branch's ability to change coarse means.  In SR it guarantees consistency with measured data.

**(c) Haar-wavelet depth decoding: Ramamonjisoa, Firman, Watson, Lepetit, Turmukhambetov, "Single Image Depth Prediction
with Wavelet Decomposition" (WaveletMonoDepth), CVPR 2021.**  https://arxiv.org/abs/2106.02022 ,
https://github.com/nianticlabs/wavelet-monodepth
- What it does (ar5iv text): coarse depth at 1/16, then at each level the decoder predicts Haar high-frequency
  coefficients and an inverse DWT doubles resolution; only the reconstructed depth/disparity is supervised (multi-scale,
  Monodepth2-style), not the coefficients; sparse high-frequency coefficients let the decoder skip computation
  (roughly half or less of the decoder multiply-adds).  Quantity: disparity (KITTI) or depth (NYUv2), not log depth.
- Exact constraint: **implicitly yes per 2x2 block at each level, if the LL band is the previous level's output** - the
  Haar detail bands (LH, HL, HH) are zero-sum over each 2x2 block, so the block mean is fixed by LL.  This is a property of
  the Haar transform (my derivation); that their code passes the previous estimate unchanged as LL was **not verified**
  (decoder file not located).  The paper does not present it as a mean-preservation constraint.
- Difference: no separate coarse/fine supervision, no metric-scale head, not log depth; the motivation is efficiency.

### 1.2 Laplacian-pyramid and coarse-to-fine residual decoders (no per-cell constraint found)

**LapDepth: Song, Lim, Kim, "Monocular Depth Estimation Using Laplacian Pyramid-Based Depth Residuals", IEEE TCSVT
31(11):4381-4393, 2021.**  https://github.com/tjqansthd/LapDepth-release
- Read in `model.py`: coarsest level (H/16) = sigmoid output; each finer level predicts a tanh residual from decoder
  features concatenated with the upsampled previous residual and the input image's Laplacian band at that level; the map
  is rebuilt as residual + bilinear-upsampled previous level; final depth = sigmoid(...) x max_depth.
- Exact constraint: **no** - no mean subtraction of residuals.  Residuals live in a bounded linear-depth space, not log;
  no separate global metric-scale branch.  Per-level supervision of residuals: **not verified** (loss file not read).
- Relation: the same s + coarse + residual reconstruction idea minus the constraint and minus the scale split; the RGB
  Laplacian input is a "local RGB branch".

**Ghiasi and Fowlkes, "Laplacian Pyramid Reconstruction and Refinement for Semantic Segmentation" (LRR), ECCV 2016**
(arXiv:1605.02264, https://arxiv.org/abs/1605.02264).  High-resolution layers only correct residual errors of the
low-resolution prediction, with boundary masking.  Segmentation, not depth; no zero-mean constraint (from abstract;
details not re-read).

**Lai, Huang, Ahuja, Yang, "Deep Laplacian Pyramid Networks for Fast and Accurate Super-Resolution" (LapSRN), CVPR 2017**
(arXiv:1704.03915).  Predicts band residuals per level added to upsampled images.  No block-mean constraint as far as
known; authors and ID taken from the search listing and memory, **not verified** on the page.

**Coarse + residual monocular depth refinement**: OCFD-Net (arXiv:2203.10925, 2022, self-supervised; a residual branch
gives "smooth depth compensations" to a coarse map) and PRO, "One Look is Enough" (ICCV 2025, arXiv:2503.22351; per-patch
residuals relative to a coarse whole-image depth) appeared in an extended search.  Neither was read beyond the snippet;
whether either constrains residual means is **not verified** (snippets show no such constraint).

**MoGe-2 decoder (our reference).**  Wang et al., "MoGe-2: Accurate Monocular Geometry with Metric Scale and Sharp
Details", NeurIPS 2025, arXiv:2507.02546 (https://arxiv.org/abs/2507.02546).  Read in the HTML: DINOv2 features from four
layers summed; a convolutional neck of residual blocks and stride-2 transposed convolutions to 16x, UV encoding at every
level; task heads; metric scale from a separate 2-layer MLP on the CLS token multiplying an affine-invariant point map
("decouple" scale from relative geometry).  No coarse-plus-residual output and no per-cell zero-mean constraint.
Relation: MoGe-2 already has s separated from relative geometry (as does our design, see Part 2); its multi-scale
character is in the losses, not in a constrained output.

**MoGe-1 multi-scale local loss.**  Wang, Xu, Dai, Xiang, Deng, Tong, Yang, "MoGe: Unlocking Accurate Monocular Geometry
Estimation for Open-Domain Images with Optimal Training Supervision", CVPR 2025 (oral), arXiv:2410.19115.  Read in the
HTML: local regions are spheres around GT anchors with radius r = alpha z sqrt(W^2+H^2)/(2f), alpha in {1/4, 1/16,
1/64}; each region gets its own affine (scale, shift) alignment before an inverse-depth-weighted L1.  Relation: a
*supervision* that is invariant to each region's own scale - the loss-side counterpart of "fine detail should not be
blamed for coarse offsets".  Not an output constraint.

**DPT / Depth Anything.**  Ranftl, Bochkovskiy, Koltun, "Vision Transformers for Dense Prediction", ICCV 2021
(arXiv:2103.13413); Yang et al., "Depth Anything", CVPR 2024 (arXiv:2401.10891; its model card states a DPT head on
DINOv2).  Reassemble ViT tokens from several layers into a feature pyramid and fuse coarse-to-fine with residual conv
units; one output head.  Residuals are in features, not in depth; no output constraint.  (DPT details from memory, not
re-read this session.)

**Depth Pro.**  Bochkovskii et al., "Depth Pro: Sharp Monocular Metric Depth in Less Than a Second", ICLR 2025
(arXiv:2410.02073).  Multi-scale patches through a shared DINOv2 encoder plus a global image encoder, DPT-like fusion,
separate focal (FOV) head.  No constrained residual.

**Tile / patch refinement (only marginally relevant).**  Miangoleh, Dille, Mai, Paris, Aksoy, "Boosting Monocular Depth
Estimation Models to High-Resolution via Content-Adaptive Multi-Resolution Merging", CVPR 2021; Li, Bhat, Wonka,
"PatchFusion", CVPR 2024 (arXiv:2312.02284).  Both fuse a coarse whole-image prediction with finer tile predictions by
a learned merge; PatchFusion states it aims to keep the coarse map's global scale while taking detail from tiles.  The
consistency is learned, not a hard mean constraint.

### 1.3 Guided depth upsampling / joint filtering

- Kopf, Cohen, Lischinski, Uyttendaele, "Joint Bilateral Upsampling", ACM TOG (SIGGRAPH) 2007 - edge-aware weights from the
  RGB guide (from memory, not re-read).  Weights are normalized, so outputs are convex combinations of LR samples, but the
  block mean is not preserved.
- He, Sun, Tang, "Guided Image Filtering", ECCV 2010 / TPAMI 2013 - local linear model q = a I + b per window (from memory,
  not re-read).  Window means of q follow the filtered input approximately, not exactly per output cell.
- Wu, Zheng, Zhang, Huang, "Fast End-to-End Trainable Guided Filter", CVPR 2018 (arXiv:1803.05619) - differentiable
  guided-filter layer that produces HR output from an LR map and an HR guide.  How A, b are upsampled: **not verified**.
- Pan, Dong, Ren, Lin, Tang, Yang, "Spatially Variant Linear Representation Models for Joint Filtering" (SVLRM), CVPR 2019
  - a CNN predicts per-pixel linear coefficients mapping the guide to the target.
- Kim, Ponce, Ham, "Deformable Kernel Networks for Joint Image Filtering" (DKN), IJCV 2021 (arXiv:1910.08373) - per-pixel
  learned neighbour offsets and weights.
- RAFT convex upsampling (Teed and Deng, ECCV 2020; from memory) - each fine pixel is a softmax-weighted combination of
  the 3x3 coarse neighbours.  **Our `detail_depth` / `detail12` head uses exactly this** (candidates.py, DetailDepth).
- Exact constraint in this family: **none found**.  Relation: these are the "inexpensive local RGB branch" options; any of
  them could produce R before the per-cell mean is removed.

### 1.4 Summary of the search

| item | coarse + residual output | separate global log scale | exact per-cell zero-mean residual | domain |
|---|---|---|---|---|
| Lee and Kim CVPR 2019 | yes (multiplicative, per scale) | global geometric mean as coarsest level | yes for box-decomposed predictions; approximate for GT (lanczos) | log depth |
| Geiss and Hardin 2023; Harder et al. JMLR 2023 | output layer on any SR net | no | yes (additive layer), coarse = observed input | climate / radar fields |
| Explorable SR (CVPR 2020) | wrapper on SR net | no | equivalent for box kernel (derivation; details not verified) | images |
| WaveletMonoDepth (CVPR 2021) | yes (Haar) | no | implicit per 2x2 via Haar algebra (not stated, code not checked) | depth / disparity |
| LapDepth (TCSVT 2021) | yes | no | no | normalized linear depth |
| MoGe / MoGe-2 | no | yes (MoGe-2 MLP scale) | no (local *losses* are per-region scale-free) | point maps |
| DPT, Depth Anything, Depth Pro | feature-level only | Depth Pro: focal head | no | inverse depth / disparity |
| JBU, guided filter, SVLRM, DKN, RAFT convex | upsampling operators | no | no | any |

Found: the mean-preserving residual operation itself (Lee and Kim in log depth; Harder et al. / Geiss and Hardin as
an architectural layer; Haar algebra).  Not found: a paper that combines a learned *metric* global log-scale head, a
predicted coarse normalized log-depth map, and a per-coarse-cell zero-mean fine residual from a separate RGB branch with
separate coarse/fine supervision.  Given how shallow the search was, that absence is weak evidence.

---------------------------------------------------------------------------------------------------------------------------

## Part 2. What this repository already tried

### 2.0 What our design already has (code, not a run)
`research_reset/match/candidates.py`, `_MetricMixin._field`: the decoder's raw map is resized, its **whole-image mean is
subtracted**, then log 3 + s is added, where s comes from the scene MLP on pooled tokens ("Give the scene head sole
control of the spatial mean in log space").  So s + G with a zero-mean G already exists in every design here
(`detail_depth`, `detail12`, `detail_pyramid`, the recipe `detail12_moge5_blur`).  The upsampling head of `detail_depth`
is RAFT-style convex upsampling (3x3 neighbours, 4x4 subpixels) steered by a pixel-unshuffled RGB skip
(`self.rgb`, `self.mid`): already "an inexpensive local RGB branch", unconstrained.  The only new element of the
challenger is the per-coarse-cell zero-mean R plus separate coarse/fine supervision.

### 2.1 `detail_pyramid` - an unconstrained Laplacian-style residual decoder (closest precedent to arm B)
Code: `research_reset/match/variants_arch.py` (drafted by an outside model, reviewed).  Late tap (block 12) -> layout at
the 1,200-token grid; middle tap (block 6) skip at level 1; four levels of widths 256/160/96/48, each 2x, UV encodings at
every level, pixel-unshuffled RGB into the finest level; **a shape head at each level whose output is added to the
bilinearly upsampled running shape** (`shape = c._resize(shape, size) + delta`), final 2x pixel-shuffle head; then the
global mean is removed and s added.  No per-cell constraint, and only the final map is supervised.
Result, `DepthModelMax_Research/campaigns/why_20261228/ANALYSIS.md` (W2, seed 0, 8,000 steps, old photos):
> `detail_pyramid` 0.235 against `detail12` 0.234: scene-paired difference +0.001 (95 % -0.005 to +0.006).  Shape +0.002
> (-0.001 to +0.004), and no gain at depth edges (+0.002).  The new decoder does not help on the development photos, at
> 24.3 M weights against 22.9 M.  ...  Report-only: NYU 0.197 against 0.228.

Verdict (same file, table): "W2 pyramid decoder | no gain".  Pre-registered in `why_20261228/PREREG.md` as "refuted if
not 5 % better, or shape not better"; the ANALYSIS also recorded, before the result, "the pyramid decoder alone will not
close the gap".  Reviewer forecasts (`why_20261228/reviews/FIXES_*.md`): 0.241-0.258 expected, all too pessimistic on raw.
Later (overnight PREREG, stage 16 "Not taken up"): "a wider decoder (a different 24.3 M decoder gave nothing)".
The ablation variants in the same file (`detail_pyramid_joint`, `_last`, `8`, `_one_head`, `_half`, `_no_rgb`, `_no_uv`,
`_native`) have no recorded results in the files searched.

### 2.2 `detail_patches` - MoGe-like global + local supervision on the 8-block base
Code: `research_reset/match/variants_loss.py` (`DetailPatches`): our network unchanged; the centred log field is lifted
along estimated rays; a global affine point fit plus local fits in tiles of 80/24/8 half-resolution cells (160/48/16
input pixels), seams moved each step, GT-ball masks, the two finer levels on rendered labels only.
Result, `why_20261228/ANALYSIS.md` (W4, seed 0):
> `detail_patches` 0.258 against `detail_depth` 0.269 (4.0 % better; scene-paired -0.011, 95 % -0.020 to -0.002).  Shape
> 0.121 / 0.172 against 0.130 / 0.184 (-7 % and -6 %; -0.011, -0.018 to -0.004), edges and flat areas alike.  Better on
> both sets, but under both bars (5 % raw, 8 % shape).

Verdict: under the bars, not adopted as such; its terms were folded into `detail12_moge5` (overnight PREREG stage 3:
"`detail12_patches_all` dropped: its terms are a subset of these").  Its successor is the adopted recipe:
`overnight_20261229/ANALYSIS.md` Run 1 (`detail12_moge5` 0.224 vs `detail12` 0.234, shape 0.099 / 0.136 vs 0.107 / 0.149)
and Run 3 (`detail12_moge5_all` 0.1967 vs `detail12_all` 0.2106, shape 0.109 vs 0.121, "-10 %, both sets").
Lesson for the challenger: scale-free *local supervision* improved shape "edges and flat areas alike" - i.e. the gain was
not concentrated in fine detail.

### 2.3 `detail12_affine` - tile-wise affine-invariant shape loss
Code: `research_reset/match/variants_scale.py` (`_affine_tiles`: whole photo, 120 px tiles, 40 px tiles on sharp labels,
each tile standardized).  Result, `why_20261228/ANALYSIS.md` (W3):
> `detail12_affine` 0.2344 against `detail12` 0.2341: raw unchanged ... Shape 0.100 / 0.145 against 0.107 / 0.149 (-6 % and
> -3 %; overall -0.005, -0.010 to +0.000), edges better (-0.007, -0.010 to -0.003).  Under the 8 % shape bar: not adopted.

### 2.4 `detail_local` - log-depth shape inside tiles, each tile's own mean removed
Code: `research_reset/match/variants.py` (`tiled_shape`, `DetailLocal`): robust error after subtracting each tile's mean
log error (tiles: whole photo, 120, 40 px; LiDAR frames skip 40).  This is the **loss-side** version of the challenger's
constraint: the per-tile mean of the log error is removed exactly as R's per-cell mean would be.
Status: registered as M1 in `recurrent_depth_20261228/PREREG.md` and present in `recurrent_depth_20261228/rtx4080/manifests/jobs.json`
(`detail_local_s0__long` etc.), but **no recorded result was found** in any campaign file searched; that study was paused
(`recurrent_depth_20261228/CURRENT_STATE.md`).  Treat it as not run.

### 2.5 Stage 14 - MoGe-2's finest (level-64) patch loss
Defect, `overnight_20261229/ANALYSIS.md` ("The finest local loss term barely runs"), 24 rendered training photos, loss grid
every 2nd pixel:
> | patch_4 | 100 % | 2549 |  / | patch_16 | 96.5 % | 185 | / | patch_64 | 5.6 % | 13 |
> The pinned loss drops smaller patches and still divides by all 4,096, so level 64 has about 1/18 of its intended weight.

Screens (same file), each against its own design's rooms seed 0:
- Ours, `detail12_moge5_blur_fine`: shape both 0.1022 (0.1051) -> 0.1035 (0.1055), +1.3 % (+0.4 %); real / rendered
  0.0925 / 0.1118 -> 0.0927 / 0.1142; raw 0.1868 (0.1845) -> 0.1853 (0.1868).  "Needed shape 3 % lower.  No effect we can
  detect, so our recipe stays; no repeats."
- Copy, `moge_s_blur_fine`: shape 0.0994 (0.1003) -> 0.0995 (0.1007), "none"; real / rendered 0.0886 / 0.1103 ->
  0.0871 / 0.1119; raw 0.2096 (0.2182) -> 0.2042 (0.2083).  "fails the screen on shape".
(Parentheses: without the two rendered scenes that share a building with training.)
Prior expectation recorded in `why_20261228/reviews/WHERE_opus.md`: "perfect detail below 16 px would gain only 2 % / 5 %,
so the dead patch_64 is not worth a run"; repeated in overnight ANALYSIS ("would improve shape only 2-5 %").  The method
behind that 2-5 % figure was not located in `why_20261228/reviews/opus_scripts/` (an1-an4 model size and shape
statistics only); treat it as a reviewer estimate.
Lesson: restoring the finest-scale supervision (fine detail of about 16 px patches) did not move shape for either design.

### 2.6 Other decoder / local-detail designs
`depthpro75_20261227/CURRENT_STATE.md`, first round, **2,000 steps**, one seed (a short screen), raw AbsRel, camera unknown:
| run | params | dev | ARKit dev | Hypersim dev |
|---|---|---|---|---|
| detail_depth | 15.8 M | .323 | .377 | .269 |
| tile_depth | 16.0 M | .334 | .399 | .268 |
| ray_range | 16.0 M | .342 | .404 | .281 |
`tile_depth` (candidates.py) adds short local ViT passes on four crops with DPT fusion; `ray_range` uses MoGe's ConvStack
neck with UV at every level and an RGB skip.  At 8,000 steps (`recurrent_depth_20261228/NEXT_EXPERIMENTS.md`): base
design dev .269, aligned (shape) .157; ray range .278, shape .159.  `why_20261228/reviews/FIXES_opus.md`: "ray_range shows a
narrow pyramid does not help".

### 2.7 Did any run already separate coarse from fine error?
Partly, by pixel class and by alignment, not by spatial frequency:
- `why_20261228/ANALYSIS.md` (8-block base vs copy, scale fixed per image): ARKit edges 0.218 vs 0.173, flat 0.128 vs
  0.090; Hypersim edges 0.251 vs 0.198, flat 0.177 vs 0.126.  "The shape gap is as large on flat surfaces as at edges
  (Hypersim +0.051 flat, +0.053 edges).  So missing fine detail is not the main cause."
- `overnight_20261229/ANALYSIS.md` Run 4 (`detail12_moge5_all` vs copy): edge pixels "carry about a third of the gap
  (ARKit 0.0004 of 0.0033, Hypersim 0.0016 of 0.0031) and flat areas the rest".
- Scale vs shape split: same files ("after fixing overall size" and "after best scale and shift" rows).
- No low/mid/high-frequency (band-pass) error decomposition, no coarse-resolution-vs-full-resolution geometry score, and
  no oracle per-cell-mean correction was found in the files searched.  That is the open diagnostic the brief asks for
  (section 3) and it would directly test the challenger's premise.

### 2.8 Levers that did move shape (for comparison)
From `overnight_20261229/ANALYSIS.md`: more real rooms (Run 2, ARKit 0.272 -> 0.221 raw); MoGe-2 shape terms (Run 3,
shape -10 %); more rendered scenes (stage 11, rendered shape 0.1227 -> 0.1128); 16,000 steps (stage 12, shape -5.4 % real,
-7.1 % rendered, under the bar); ViT-B encoder (stage 13, three seeds, shape 0.1021 -> 0.0870, -15 %).  Screens that did
not: finest loss (stage 14), teacher distillation and 1,600 tokens (stage 16).  Current standing (stage 11, three seeds):
"Shape: ours is 0.0030 (3 %) behind" the MoGe-2 copy, while raw "matches".

---------------------------------------------------------------------------------------------------------------------------

## What this means for the challenger

- For: the exact operation has precedent (Lee and Kim 2019 in log depth; hard additive constraint layers in downscaling)
  and is cheap; it would stop an RGB branch from biasing coarse means, and the remaining 3 % shape gap is broad.
- Against: our designs already isolate s with a zero-mean G, so only the per-cell term is new; the evidence says the shape
  gap is coarse/broad, not fine (flat areas as bad as edges; edges about a third of the gap; ViT-B, data and losses move
  shape, while the finest patch loss, 1,600 tokens and a wider decoder did not).
- Redundancy: `detail_pyramid` (unconstrained per-level residuals, RGB at the finest level, separate s) gave no gain
  (+0.001 raw, +0.002 shape); the constraint can only restrict that design, so a gain would have to come from the separate
  coarse/fine supervision, which overlaps MoGe-2's local terms already in the recipe.  `detail_local` (loss-side
  equivalent) was never run.
- Run the frequency-band / coarse-vs-full diagnostic first; train the challenger only if high-frequency error is a
  material share of the shape gap.
