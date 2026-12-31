# Depth Pro audit: our copies against the official implementation (2026-12-31)

Read-and-count audit, no GPU, no weights downloaded. Sources:
- Our copies: `research_reset/match/depthpro_s.py` (wrapper, losses, focal handling), `research_reset/third_party/depth_pro_s/`
  (Apple's classes, modified; `CHANGES.md`), trainer `research_reset/match/train.py`.
- Official code: `apple/ml-depth-pro`, `main` = commit `9e65e4dbe9568d23c546fcec53302b10445e109e` (checked with
  `git ls-remote` today; this is the same commit our copy is pinned to in `research_reset/third_party/THIRD_PARTY.json`).
  Raw files `src/depth_pro/{depth_pro.py, network/{encoder,decoder,fov,vit,vit_factory}.py}` were fetched to a temporary
  folder and diffed against our copy.
- Paper: arXiv 2410.02073 (HTML version), read via a web fetch that returns summaries/quotes. Items marked "paper" below
  come from that reading; I did not see the PDF typesetting, so table numbers are as the fetch reported them.
- Results: `DepthModelMax_Research/campaigns/depthpro75_20261227/rtx4080/experiments/*__long/{result.json,train.jsonl}`
  (8,000-step RTX 4080 runs, seed 0) and `DepthModelMax_Research/campaigns/why_20261228/rtx4080/analysis/*__long.json`.
- Counting script (new): `DepthModelMax_Research/campaigns/overnight_20261229/scripts/count_depthpro_params.py`.

Protocols below: U = camera unknown (focal estimated), K = camera given (oracle intrinsics); "raw" = metric AbsRel, no
alignment; "scaled" = AbsRel after per-image median scale (diagnostic only, uses ground truth).

## 0. Short answer

1. **Official parameter count (code at 9e65e4d, including the focal estimator): 951,991,330** (three DINOv2-L/16 ViTs
   of 303,739,904 each + 40.77 M of encoder/decoder/heads). **75 % = 713,993,498.** Without the field-of-view (FOV)
   branch it is 647,731,777. The paper's Table 5 says "504M"; I could not reconcile that with the released code (see 3.3).
2. Our copies reproduce Apple's code faithfully *as code* (diff in 2.1: only parameterisation of crop size, and two
   optional sharing modes). The conversion `depth = f_px / (W * C)` and its inverse used as the training target are
   consistent with the official `infer()` (verified by reading).
3. The poor results are **not mainly a focal problem**: with the true camera given (K), the copies are still far behind the
   MoGe-2 copy (ARKit dev raw .281-.293 vs .240; Hypersim dev .246-.261 vs .191), and the scale-invariant ("scaled")
   error, which no focal error can affect, is 45-50 % worse on every set (e.g. ARKit .134 vs .092, Hypersim .191-.202 vs
   .133, NYU .113 vs .075). The gap is relative geometry (shape).
4. The most likely causes (inferred, not tested) are the scaled-down design's **tiny token grids** (each 128-px crop and
   the whole-image "image encoder" see 8 x 8 = 64 DINOv2 tokens, against 24 x 24 = 576 in the official model and ~1,200
   global tokens in our MoGe-2 copy), and **losses that in practice reduce to trimmed inverse-depth MAE** (the logged
   gradient/Laplacian terms are ~1 % of the MAE term), which under-weights far range (Hypersim depth range compressed to
   .71-.73 of truth vs .87 for the MoGe-2 copy). Sequential vs joint focal training cannot affect depth weights in our
   code (FOV inputs are detached) and changes only the focal estimate.

## 1. Architecture: official vs our copies

### 1.1 Data flow (official, 1536 input; our copy in brackets, 512 input)

Input: RGB resized (aspect not preserved) to a square S x S, normalised to [-1, 1] (`Normalize(0.5, 0.5)`). [Our
wrapper: `x * 2 - 1`, same.] S = 4 x ViT crop size = 1536 [512].

Encoder (`DepthProEncoder`):
- Pyramid: x0 = S, x1 = S/2, x2 = S/4 (bilinear).
- Split into crops of the ViT size c = 384 [128]: x0 into 5 x 5 crops, stride 0.75c (25 % overlap); x1 into 3 x 3, stride
  0.5c (50 % overlap); x2 is one crop. 35 crops, batched through ONE shared **patch ViT** (no attention across crops).
- Each crop gives a g x g token grid, g = c/16 = 24 [8]. Merging drops the overlap by trimming `padding` tokens at every
  internal seam: 3 at x0, 6 at x1 [ours g/8 = 1 and g/4 = 2]. Check: x0 grid 21+18+18+18+21 = 96 = 1536/16 [7+6+6+6+7
  = 32 = 512/16]; x1 18+12+18 = 48 [6+4+6 = 16]. Paper describes this as a Voronoi partition around crop centres; the
  code implements it as fixed trims (equivalent for this regular grid).
- Two intermediate block outputs of the patch ViT on the 25 finest crops (blocks 5 and 11 of 24 [blocks 2 and 5 of 12])
  are merged the same way: "latent0", "latent1".
- **Image ViT**: a second ViT on x2 (the whole image at c x c) -> g x g grid. [In `depthpro_s_one` the patch ViT's x2
  output is reused, which is exactly what a shared-weight image ViT would compute.]
- Projections/upsampling (1x1 conv, then stride-2 transposed convs, no bias): latent0 -> 256 [64] channels at 8x the
  merged grid; latent1 -> 256 [64] at 4x; x0 -> 512 [128] at 2x; x1 -> 1024 [256] at 2x; x2 -> 1024 [256] at 2x; image
  grid -> ConvT 1024 [256] at 2x, concatenated with x2 and fused by a 1x1 conv.
  Official spatial sizes: 768, 384, 192, 96, 48 [ours 256, 128, 64, 32, 16].

Decoder (`MultiresConvDecoder`, DPT-like): each level projected to D = 256 [64] channels (1x1 at level 0 or identity, 3x3
otherwise), fused coarse-to-fine by `FeatureFusionBlock2d` (two pre-activation residual 3x3 blocks, ConvT x2 except at
level 0, 1x1 out conv). Output D channels at S/2.

Depth head: 3x3 conv D -> D/2, ConvT x2 (to S), 3x3 conv -> 32, ReLU, 1x1 -> 1, **ReLU**. Output = canonical inverse
depth C at S x S. Official final bias initialised to 0 [ours set to 0.5 after construction, `depthpro_s.py`].

FOV head (`FOVNetwork`): input = the decoder's coarsest projected level (`lowres_features`, D @ S/32), **detached**,
-> 3x3 s2 conv to D/2 (S/64 = 24 [8]); plus a third **FOV ViT** run on the image downsampled 4x (c x c), whose tokens
go through Linear(1024 -> 128 [384 -> 32]) and are added; then 3x3 s2 -> D/4, 3x3 s2 -> D/8, final conv with kernel
6 [2] -> 1 scalar = horizontal FOV in degrees. Matches the paper's "kernel sizes 3, 3, 6; strides 2, 2, 1".
[`depthpro_s`: own FOV ViT, as official. `depthpro_s_nofov`: no third ViT; a 1x1 conv on the **detached** image-ViT
grid replaces it. `depthpro_s_one`: the same, with the one shared ViT.]

### 1.2 Output representation and focal conversion (verified by reading code; paper agrees)

- Paper: "Dm = f_px / (w C)". Official `infer()`: `inverse_depth = C * (W / f_px)`, `depth = 1 / clamp(inverse_depth,
  1e-4, 1e4)`, with W the width of the image before the square resize, and, if no focal is given,
  `f_px = 0.5 W / tan(0.5 * deg2rad(fov_deg))`.
- Our `DepthProS.predict()`: identical formula (`inverse = C * (width / fx)`, same clamp, same FOV -> fx conversion);
  with K given it uses `K[0,0]`. Our training target: `C* = (fx / W) / z` -- the exact inverse of the official
  conversion. Because the square resize is applied to both image and target via `W` and `fx` of the original image,
  the anisotropic resize does not enter the formula (it scales x only, and C is defined via the horizontal focal/width).
- Consequence (useful sanity check, already visible in the data): changing focal multiplies C-derived depth by one
  global factor, so the scaled AbsRel must be identical under U and K. It is (e.g. depthpro_s ARKit .1335 U and .1335
  K) -- the focal path is wired as intended.
- Edge case not checked on our checkpoints: the final ReLU can output exactly 0, which becomes 10,000 m. The released
  model does this on many ARKit dev frames (recorded in `depthpro75_20261227/CURRENT_STATE.md`: 218/300 photos with
  AbsRel > 1). Whether our copies produce clamp pixels is **not verified** (test 3 below).

### 1.3 Dimensions side by side

| item | official (`dinov2l16_384`) | our copies (`dinov2s16_128`) |
|---|---|---|
| network input | 1536 x 1536 | 512 x 512 |
| ViT | DINOv2-L, 24 blocks, D 1024, 16 heads, 16-px patches (resized from 14) | DINOv2-S, 12 blocks, D 384, 16-px patches (resized from 14) |
| crop size / tokens per crop | 384 / 24 x 24 = 576 | 128 / 8 x 8 = 64 |
| tokens through patch ViT (35 crops, + CLS) | 20,195 | 2,275 |
| global context (image ViT) | 576 tokens of a 384-px thumbnail | 64 tokens of a 128-px thumbnail |
| DINOv2 position grid | resampled 37 x 37 -> 24 x 24 | resampled 37 x 37 -> 8 x 8 |
| hook blocks / encoder dims | [5, 11] / [256, 512, 1024, 1024] | [2, 5] / [64, 128, 256, 256] |
| decoder width D | 256 | 64 |
| decoder output / depth output | 768 / 1536 | 256 / 512 |
| FOV ViT input | 384 px (24 x 24 tokens) | 128 px (8 x 8) [`depthpro_s` only] |
| merge trims (high / mid) | 3 / 6 tokens | 1 / 2 tokens |

For comparison, our MoGe-2 copy (`research_reset/match/moge_s.py`) is trained at 1,200 tokens, aspect-preserving, with
global attention over the whole image.

## 2. Item-by-item comparison with the official implementation and paper

### 2.1 Code diff (official 9e65e4d vs `research_reset/third_party/depth_pro_s`)

`decoder.py`: identical. Other files differ only in:
- `vit_factory.py`: new preset `dinov2s16_128`. `vit.py`: `num_patches` updated on resize (bookkeeping).
- `encoder.py`: crop size read from the ViT instead of the literal 384; merge trims `out_size//8`, `out_size//4` instead
  of literals 3, 6 (identical for 24-token crops, correct for 8, verified arithmetically above); `.contiguous()` (MPS);
  optional reuse of the patch ViT as image ViT; optional return of the image grid.
- `fov.py`, `depth_pro.py`: final FOV kernel follows the grid (6 -> 2); optional FOV from the detached image grid.
- Not ported: `create_model_and_transforms` is unused; our wrapper builds the modules directly with D = 64 and
  `last_dims = (32, 1)` (official `(32, 1)` too).
- Patch-embedding resize when loading DINOv2 (`DepthProS.load_encoder`): bicubic 14 -> 16 and multiplied by 196/256 =
  0.766, same as the official `resize_patch_embed` code. The paper text reportedly says the kernel was "scaled by a
  factor of 1.3" (= 256/196). Our copy follows the code; which one Apple used for the released model is **not verified**
  (irrelevant for the released checkpoint, relevant only when initialising from DINOv2).

None of these code changes can explain a large error by itself; the architecture is the official one at reduced size.

### 2.2 Training: paper vs our copies

| item | paper (as read) | our copies (`depthpro_s.py`, `train.py`, 4080 runs) | could explain a large error? |
|---|---|---|---|
| initialisation | DINOv2 ViT-L for patch and image encoders | DINOv2 ViT-S, all ViTs from the same weights | scale-down by design; affects absolute level, not a bug |
| data | stage 1: many real + synthetic sets; stage 2: synthetic only (Hypersim, TartanAir, ... 9 sets) | ARKit 6 : Hypersim 2 per batch (6,649 + 2,400 frames), single stage | same data as the other copies; not a relative explanation |
| budget | 250 + 100 epochs of 72,000 (unit read as samples: 25.2 M; **not verified** whether samples) at batch 128 | 8,000 steps x batch 8 = 64,000 exposures (~0.25 % of 25.2 M) | same for every copy; may hurt the more data-hungry design more (unknown) |
| optimiser | Adam, wd 0, LR enc 1.28e-5 / dec 1.28e-4, 1 % warmup, 80 % constant, 19 % at x0.1, grad clip 0.2, pretrained LayerNorm frozen | AdamW, wd 0.05 (matrices), LR 1e-5 / 2e-4, 200-step warmup, cosine to x0.1, clip 1.0, LayerNorms trained | minor; clipping is active on 99 % of logged steps (median grad norm 8.1) but equally for MoGe copy (2.8, 100 %) and with Adam a global rescale mostly cancels |
| augmentation | colour 75 %, blur 30 %, centre-crop FOV aug 50 % | shared trainer: zoom 0.8-1.25 crop (`data.augment`); no colour/blur | minor for dev-set comparison |
| metric loss | MAE on C; real data: drop top-20 % error pixels per image | MAE on C, per-image mean; non-sharp (ARKit) drops worst 20 % | matches |
| non-metric data | normalised by mean absolute deviation from the median | none (all data metric) | n/a |
| stage-1 extra | scale-and-shift-invariant gradient loss on synthetic | not implemented; derivative losses from step 0 instead | possible contributor to shape (unknown size) |
| derivative losses | stage 2: MAGE = Scharr-gradient L1, MALE = Laplacian L1, MSGE = Scharr-gradient L2, each over M = 6 scales by blur + 2x downsample; weights not found | synthetic only: finite-difference gradient L1 (w 1), Laplacian L1 (w 0.5), normal loss (w 0.1) over 4 scales via 2/4/8 average pooling; MSGE replaced by normals | **yes, plausibly**: logged at step 7,999: MAE .053, gradient .0004, Laplacian .00085, normal .043 -- the derivative terms are numerically negligible, so detail/shape supervision is effectively MAE + 0.1 x normals |
| metric normalisation | Table 16: "CSTM-label" (Metric3D label transform) | canonical C = fx / (W z) | likely equivalent in intent (C already divides out focal); exact meaning **not verified** |
| focal head training | after depth training, depth network frozen, L2 loss on FOV, own ViT | jointly from step 0; loss ((FOV - FOV*) / 90 deg)^2, weight 1; FOV ViT trainable at encoder LR | changes focal only (see 2.3) |
| resolution | 1536 train and test | 512 train and test; predictions upsampled to native | by design |

### 2.3 Is the focal handling the problem? (from existing results)

Because the FOV branch receives detached decoder/image features, joint training cannot change the depth weights except
through the shared global gradient clip; the depthpro_s and depthpro_s_nofov runs have the same median grad norm (8.06
vs 8.10), so that coupling is negligible. The focal estimate itself is worse jointly trained (mean |log focal error| on
ARKit dev: depthpro_s .146, nofov .126, one .136; our MoGe-2 copy .139). Effect on raw AbsRel, U -> K:

| run | ARKit dev U / K | Hypersim dev U / K | NYU U / K | scaled AbsRel ARKit / Hypersim / NYU |
|---|---|---|---|---|
| depthpro_s (67.7 M) | .343 / .293 | .276 / .261 | .238 / .173 | .134 / .202 / .114 |
| depthpro_s_nofov (46.0 M) | .291 / .288 | .250 / .251 | .175 / .175 | .135 / .195 / .113 |
| depthpro_s_one (24.4 M) | .306 / .281 | .255 / .246 | .199 / .176 | .134 / .191 / .113 |
| moge_s copy (35.1 M) | .261 / .240 | .193 / .191 | .151 / .137 | .092 / .133 / .075 |

(8,000 steps, seed 0, one run each; no uncertainty estimate here.) Oracle focal removes .00-.05 of raw error for the
copies, and they remain .04-.06 (ARKit) and .05-.07 (Hypersim) behind the MoGe-2 copy with K given. The shape error
is the same for all three copies -- so neither the third ViT nor the separate image ViT buys anything at this budget --
and the copies compress Hypersim's depth range (predicted/true spread .71-.73 vs .87 for the MoGe-2 copy; near-bin
bias +.40, far-bin bias -.18 to -.20; `why_20261228/rtx4080/analysis`).

### 2.4 Ranked candidate explanations (inferred, none tested yet)

1. **Token budget / global context.** The whole-scene context comes from a 64-token, 128-px thumbnail; each crop sees
   only 64 tokens and never attends across crops. DINOv2's position grid is resampled from 37 x 37 to 8 x 8, far outside
   its pretraining range (the official 24 x 24 is closer). This is a property of shrinking 1536 -> 512 while keeping
   the 4x crop geometry, not of Depth Pro at full size. Consistent with: shape error identical across 24-68 M variants;
   our own tiled models (`tile_depth`, scaled .131 ARKit) show the same ceiling.
2. **Effective loss = inverse-depth MAE.** L1 on C weights an error of dz at depth z by dz/z^2, so far surfaces are
   barely supervised; the derivative terms that should add shape supervision are ~1 % of the loss. Matches the range
   compression. The paper relies on 25 M samples and a two-stage curriculum to overcome this; we have 64 k.
3. **Joint FOV training** costs .00-.05 raw AbsRel under U only (above). Real but secondary.
4. Smaller items: [-1, 1] input normalisation (official) rather than the ImageNet statistics DINOv2 was trained with
   (our MoGe-2 copy uses ImageNet statistics) -- matters at short fine-tuning budgets, size unknown; trainable vs
   frozen LayerNorm; no colour/blur augmentation; decoder width 64.
5. Ruled out by reading: wrong canonical formula, wrong focal conversion, wrong merge trims, wrong crop counts.

## 3. Parameter counts

### 3.1 Method

`timm` is not installed in the shared environment (and nothing was installed). The script imports the real Apple /
copy classes for everything except the ViTs and replaces each ViT with a stand-in holding exactly timm's DINOv2
VisionTransformer parameter tensors after Apple's resizing (patch_embed.proj 3 x 16 x 16 conv, cls_token, pos_embed
(g^2 + 1) x D, per block norm1, qkv, proj, ls1, norm2, fc1, fc2, ls2, final norm; no mask/register tokens; fc_norm and
classifier are Identity). Built on the meta device: no memory, no weights.

Per ViT: 24 x (12 D^2 + 15 D) + (3*16*16*D + D) + (g^2 + 1) D + D + 2D. DINOv2-L/16 at 384 (D 1024, g 24):
302,358,528 + 787,456 + 590,848 + 1,024 + 2,048 = **303,739,904**. DINOv2-S/16 at 128 (D 384, 12 blocks, g 8):
**21,624,192**.

Validation: the same script reproduces the three parameter counts recorded by the 4080 training runs exactly
(67,662,906 / 46,038,714 / 24,414,522, also in `research_reset/match/tests/test_models.py`). Independent check of the
official total: the released checkpoint's size, read with an HTTP HEAD request (nothing downloaded), is 1,904,446,787
bytes; 951,991,330 parameters x 2 bytes (fp16) = 1,903,982,660 bytes, leaving ~0.46 MB for serialisation overhead.
That fp16 storage is used is an inference; the official loader uses `strict=True` and only tolerates missing `fc_norm`
keys, so the checkpoint must hold this parameter set.

Reproduce: `python -I DepthModelMax_Research/campaigns/overnight_20261229/scripts/count_depthpro_params.py <dir with
official src/depth_pro at 9e65e4d> research_reset/third_party/depth_pro_s` (shared environment).

### 3.2 Results

| component | official Depth Pro | depthpro_s | depthpro_s_nofov | depthpro_s_one |
|---|---|---|---|---|
| patch encoder ViT | 303,739,904 | 21,624,192 | 21,624,192 | 21,624,192 |
| image encoder ViT | 303,739,904 | 21,624,192 | 21,624,192 | 0 (shared) |
| encoder projections / upsamplers / fuse | 20,187,136 | 1,491,456 | 1,491,456 | 1,491,456 |
| decoder | 19,667,200 | 1,230,400 | 1,230,400 | 1,230,400 |
| depth head | 397,633 | 31,873 | 31,873 | 31,873 |
| FOV ViT | 303,739,904 | 21,624,192 | - | - |
| FOV ViT -> feature Linear / 1x1 projection | 131,200 | 12,320 | 12,320 | 12,320 |
| FOV conv head | 388,449 | 24,281 | 24,281 | 24,281 |
| **focal estimator total** | **304,259,553** | 21,660,793 | 36,601 | 36,601 |
| **total** | **951,991,330** | 67,662,906 | 46,038,714 | 24,414,522 |
| total without FOV branch | 647,731,777 | 46,002,113 | 46,002,113 | 24,377,921 |

- **75 % of the official total (with focal estimator): 713,993,498.**
- If the focal estimator were excluded: 75 % of 647,731,777 = 485,798,833.
- Our largest copy is 7.1 % of the official total.

### 3.3 The paper's "504M"

The paper's Table 5 (fvcore counts) lists Depth Pro at 504M parameters and 4370 GFLOPs at HD. No combination of the
released modules gives 504M (one ViT-L alone is 303.7 M; two ViT-L plus decoder is 647.7 M). The README says the
released model "has been re-trained" and is "close to" the paper's; the paper's model may have differed, or fvcore may
have counted differently. **Not reconciled.** For a budget defined against the implementation we can actually run, use
951,991,330 (75 % = 713,993,498), and state the paper figure separately.

FLOPs were not measured in this audit (the brief asked for parameters); only token counts are given in 1.3.

## 4. Cheap validation tests before spending GPU time (max 6)

1. **Canonical round trip (CPU, synthetic, no weights).** Make a random depth map z and intrinsics (fx != fy, 640 x 480);
   build C* = fx / (W z) as the loss does, resize to 512^2 and back as `forward`/`predict` do, convert with
   `predict`'s formula given K and given the FOV `2 atan(W / 2fx)`. Expect z back to interpolation error, and the FOV
   path equal to the K path. Turns the reading in 1.2 into a regression test.
2. **Oracle-focal decomposition from existing files (CPU).** From the per-image CSVs (`per_image_*_U.csv` vs `_K.csv`)
   compute per-photo raw AbsRel differences and their correlation with |log focal error|, with scene-clustered
   intervals. Confirms that focal accounts for at most ~.05 and that the remaining gap is shape.
3. **Clamp/ReLU check (one inference pass per checkpoint).** Fraction of pixels with C <= 1e-4 (depth at the 10,000 m
   ceiling) and the distribution of C on the 600 dev frames for the three copies. A non-zero fraction would point at
   the head, not the architecture.
4. **Loss-magnitude audit (CPU, one batch).** For a Hypersim batch, compute each loss term's value and its gradient norm
   on the decoder; confirm the derivative terms are ~1 % of the MAE gradient, and compute the per-depth-bin weight of the
   inverse-depth MAE. Decides whether re-weighting (or log-depth) is worth one 8k screen.
5. **Token-budget probe (frozen DINOv2-S, small).** On ~200 dev frames, fit a linear probe from frozen DINOv2-S features
   to log-depth at 8 x 8 vs 24 x 24 grids (128 vs 384 px input), with [-1, 1] vs ImageNet normalisation. A large gap at
   8 x 8 supports explanation 1 without training the full model.
6. **Released-model parity check (already partly done).** The released Depth Pro scored NYU .100 / iBims .162 raw (U) in
   `depthpro75_20261227/CURRENT_STATE.md`; scoring it once more on the same harness with K given (only if the weights fetched
   in that campaign are still present; do not download them again) separates its focal error from its depth error and
   validates that our harness treats Depth Pro's output convention correctly.

## 5. What was not verified

- Paper details are from a web reading of the HTML version (summaries and short quotes), not from the PDF; loss
  weights, the unit of "epoch length 72000", FOV training data and steps were not found.
- That timm's `vit_large_patch14_dinov2` has no extra parameters beyond the stand-in (fc_norm/head Identity, no mask
  token): inferred from timm's design and from the exact match of our copies' counts (which used real timm on the
  4080) and the checkpoint size; timm itself was not run here.
- The patch-embedding scale (0.766 in code vs "1.3" in the paper text).
- None of the explanations in 2.4 has been tested; they are hypotheses ranked by the evidence above.
