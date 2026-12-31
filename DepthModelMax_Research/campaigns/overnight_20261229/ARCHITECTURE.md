# Exact architectures: our model, the MoGe-2 copies, the Depth Pro copies

Written 2026-12-31. Source: `research_reset/` at commit f0a8232. The measured files in `research_reset/match/` had no
uncommitted changes. Every count below was **measured** on the Mac CPU with batch 1 and random weights. Pretrained
weights were not loaded, because neither parameter counts nor FLOPs depend on them. Anything not measured is marked
"not measured".

Reproduce from the repository root:

```sh
PYTHONPATH=DepthModelMax_Research/.scratch/jepa_mac_20261227/pydeps \
  python DepthModelMax_Research/campaigns/overnight_20261229/scripts/arch_cost.py     # -> architecture_cost.json
python DepthModelMax_Research/campaigns/overnight_20261229/scripts/arch_components.py  # -> architecture_components.json
```

The PYTHONPATH supplies `timm` 1.0.30 from an existing campaign scratch folder. Only the Depth Pro copies need it, and
nothing was installed.

**FLOP protocol.** This is `research_reset/match/cost.py` unchanged, and its `counter()` is imported from there.

- torch `FlopCounterMode` on the CPU, 640 x 480 input, 2 FLOPs per multiply-add.
- Matrix multiplies, convolutions and attention are counted. The CPU form of scaled-dot-product attention is added with
  torch's own formula.
- Activations, normalisations, resizing, softmax and element-wise operations are **not** counted. This leaves out, for
  example, the arithmetic of our convex upsampling and the camera read-outs.
- "Train" is one forward and backward pass of the model's own loss on `check.synthetic(2)`, divided by 2.

The per-component split covers inference only. It comes from the module tree that `FlopCounterMode` records. The
per-module split of the training count was dropped, because torch attributes backward operations to the wrong modules
(for example, it charged about 170 GFLOP to a 20 k-parameter convolution).

**Parameter definitions.**

- "Params": all unique parameters.
- "Trainable": those with `requires_grad`.
- "Active": parameters that receive a gradient when the model's own `predict` runs with the camera estimated (the main
  protocol). For each model, the parameters left out of "active" are listed below.

Data files:

- `architecture_cost.json`: raw per-module parameters, inference FLOPs and output shapes.
- `architecture_components.json`: the grouped tables below.
- Scripts: `scripts/arch_cost.py` and `scripts/arch_components.py`.

## 0. Summary table (640 x 480 photo, camera estimated)

| model | where defined | params | trainable | active (estimated camera) | inference GFLOP | train GFLOP / photo |
|---|---|---|---|---|---|---|
| ours `detail12_moge5_blur` | `match/variants_moge.py` | 22,937,974 | 22,937,590 | 22,937,590 | 88.85 | 278.51 |
| ours ViT-B `detail12_moge5_blur_vitb` | `match/remote/vitb.py` | 87,758,326 | 87,757,558 | 87,757,558 | 269.46 | 833.10 (1,090.28 with block checkpointing, as trained) |
| MoGe-2 copy `moge_s_blur`, `moge_s` read-out | `match/moge_s.py`, `variants_moge.py` | 35,103,656 | 35,103,656 | 28,832,932 by gradient; 31,968,069 used (mask head used through a threshold) | 351.00 | 1,065.68 |
| same weights, `reference_fit` read-out | `match/variants_loss.py` | 35,103,656 | 35,103,656 | 28,832,932 | 351.00 | 1,065.68 (same loss as `moge_s`) |
| MoGe-2 copy ViT-B `moge_b_blur` | `match/remote/copyb.py` | 104,743,592 | 104,743,592 | 96,800,548 | 541.29 | 1,649.29 (no checkpointing, as trained) |
| Depth Pro copy `depthpro_s` | `match/depthpro_s.py` | 67,662,906 | 67,662,906 | 67,589,050 | 145.63 | 436.94 |
| `depthpro_s_nofov` | same | 46,038,714 | 46,038,714 | 45,964,858 | 142.76 | 428.31 |
| `depthpro_s_one` | same | 24,414,522 | 24,414,522 | 24,340,666 | 139.88 | 419.68 |

Parameters left out of "active":

- **DINOv2 `mask_token`** (384, or 768 for ViT-B). It is used only in DINOv2 pre-training. Ours freezes it. The MoGe-2
  copies leave it trainable, but it never gets a gradient.
- **MoGe-2 `normal_head`** (3,135,203 for ViT-S, 3,971,171 for ViT-B). It is computed at inference but not read.
- **MoGe-2 `mask_head`** (3,135,137 for ViT-S, 3,971,105 for ViT-B). The `moge_s` read-out uses it only through
  `mask > 0.5` inside the numpy focal/shift solver, so it gets no gradient. `reference_fit` does not use it at all.
- **Depth Pro `decoder.fusions.4.resnet1`** (73,856). The coarsest fusion block gets no skip input, so this unused branch
  is present in Apple's class as well. Our model deletes the same branch (`candidates._decoder`).

Latency and peak VRAM: **not measured** in this document.

## 1. Our model `detail12_moge5_blur` (DINOv2-S)

### Class chain

`Detail12Moge5Blur` (`variants_moge.py`) = `variants_twelve.Soft` + `Detail12Moge5`, with weight 5.

- `Detail12Moge5` inherits from `Detail12Moge`, which inherits from `variants_loss.DetailGlobal` and `variants.Detail12`.
- `variants.Detail12` is `candidates.DetailDepth` with the encoder replaced by `variants._FullEncoder`.
- Everything above `DetailDepth` changes only the **loss**: `Soft` blurs training photos, and `Detail12Moge` adds the
  MoGe-2 shape terms. The network is exactly `DetailDepth` plus `_FullEncoder`. This is why the recorded cost of every
  `detail12_*` variant is identical.

### Data flow at 640 x 480 (shapes measured with forward hooks)

```
image 3x480x640 in [0,1]
 |-- resize (bilinear) to 420x560, ImageNet mean/std ---------------------------------------------------.
 |   DINOv2-S/14, 12 blocks, width 384, 6 heads; token grid 30x40 = 1200 patch tokens + 1 cls           |
 |   (_grid(image, 1200): rows = round(sqrt(1200 / (4/3))) = 30, cols = 40)                             |
 |   position embedding: the 37x37 grid resized bilinearly to 30x40 (cls position kept)                 |
 |   taps after blocks 2, 4, 6, 12 (1-based), each through the final LayerNorm -> concat 4x384 = 1536ch |
 |   pooled = [cls(block 12), mean of patch tokens(block 12)] = 768                                     |
 |-- pixel_unshuffle(image, 4) -> 48 x 120 x 160 ("rgb" skip, no ViT)                                  |
 v                                                                                                      v
 rgb : conv3x3 48->48 + GroupNorm(1) + SiLU            -> fine 48x120x160      project: conv1x1 1536->128 + GN + SiLU -> 128x30x40
 mid : avgpool2 -> conv3x3 48->48 + GN + SiLU           -> mid  48x60x80
 decoder = Depth Pro's MultiresConvDecoder(dims [48, 48, 128], width 64), unused coarsest resnet1 removed:
   convs.2 conv3x3 128->64 @30x40 -> fusions.2: resnet2, deconv x2, conv1x1          -> 64x60x80
   convs.1 conv3x3 48->64  @60x80 -> fusions.1: resnet1(skip)+x, resnet2, deconv x2, conv1x1 -> 64x120x160
   convs.0 conv1x1 48->64  @120x160 -> fusions.0: resnet1(skip)+x, resnet2, conv1x1  -> 64x120x160
   (resnet = ReLU, conv3x3 64->64, ReLU, conv3x3 64->64, identity skip)
 head: conv3x3 64->32 + GN + SiLU, conv1x1 32->145 = 1 log-depth channel + 9x16 convex weights   -> 145x120x160
 convex x4 upsampling (RAFT-style): softmax over 3x3 neighbours for each of 16 sub-pixels    -> raw 1x480x640
 scene: LayerNorm(768) -> Linear 768->128, ReLU, Linear 128->5     (on `pooled`)
```

### Depth representation and metric read-out (`candidates._MetricMixin`)

```
field  = (raw - spatial_mean(raw)) + log 3 + s0          s0 = scene[0]: the ONLY control of the mean log depth
f/W    = 0.9 * exp(clamp(scene[1:3], -2, 2))              (fx/W, fy/W, each in [0.12, 6.65])
c      = image centre + 0.4 * W * tanh(scene[3:5])        principal point
log Z  = field + log(fx / W)                              i.e. field = log(Z * W / fx) = -log(Depth Pro's canonical inverse depth)
Z      = exp(clamp(log Z, -9, 9))                         metres at 480x640; fx is the estimate, or the given K under the known-camera protocol
```

- **Network output.** One channel, a log of focal-normalised depth. There is no xy output, no shift, no mask and no
  normals.
- **Focal estimation.** Direct regression of fx, fy, cx and cy by the 5-output scene MLP from the cls token and the mean
  patch token. Only fx enters the depth. The camera is predicted, not derived from geometry.
- **Global scale.** `s0` from the same MLP. The mean of the network's map is subtracted, so the decoder controls only
  the shape. Metric depth is exp(shape + log 3 + s0) * fx/W. A relative error in the estimated fx is therefore a relative
  error of the same size in every depth value. Depth Pro has the same coupling; MoGe-2 does not.

### Parameters and inference FLOPs per component (`detail12_moge5_blur`)

| component | params | GFLOP |
|---|---|---|
| encoder: patch embedding (14x14, 3->384) | 226,176 | 0.542 |
| encoder: 12 transformer blocks (1,775,232 and 6.466 GFLOP each) | 21,302,784 | 77.590 |
| encoder: cls / position / mask token, final LayerNorm | 527,616 | 0 |
| project (1x1 conv 1536->128 + GN) | 196,864 | 0.472 |
| rgb skip (3x3 conv 48->48 @120x160 + GN) | 20,832 | 0.796 |
| mid skip (3x3 conv 48->48 @60x80 + GN) | 20,832 | 0.199 |
| decoder.convs (three level projections) | 104,448 | 0.560 |
| decoder.fusions.2 (30x40 -> 60x80) | 94,400 | 0.256 |
| decoder.fusions.1 (60x80 -> 120x160) | 168,256 | 1.730 |
| decoder.fusions.0 (120x160) | 151,872 | 5.820 |
| head (3x3 64->32 + GN, 1x1 32->145) | 23,281 | 0.886 |
| scene MLP (log scale + camera) | 100,613 | 0.0001 |
| convex upsampling, resize, read-out (element-wise; not counted by protocol) | 0 | 0 |
| **total** | **22,937,974** | **88.85** |

- Encoder: 22,056,576 parameters (96.2 %) and 78.13 GFLOP (87.9 %).
- Everything after the encoder: 881,398 parameters and 10.72 GFLOP.

## 2. Our ViT-B model `detail12_moge5_blur_vitb`

`remote/vitb.py`: `Detail12Moge5BlurViTB` = `Detail12Moge5Blur` with the encoder replaced by `variants_scale._ViTBase`.

- **Encoder.** Full DINOv2-B/14: 12 blocks, width 768, 12 heads, same 30x40 grid. Same taps after blocks 2, 4, 6 and 12
  through the final norm, concatenated to 3,072 channels. Block checkpointing is on during training.
- **Changed layers.** `project` becomes conv1x1 3072->128 + GN, and `scene` becomes LayerNorm(1536) + MLP 1536->128->5.
  Everything else is unchanged: the rgb and mid skips, the decoder, the head, the convex upsampling and the read-out.

| component | params | GFLOP |
|---|---|---|
| encoder: patch embedding (14x14, 3->768) | 452,352 | 1.084 |
| encoder: 12 transformer blocks (7,089,408 and 21.432 GFLOP each) | 85,072,896 | 257.186 |
| encoder: cls / position / mask token, final LayerNorm | 1,055,232 | 0 |
| project (1x1 conv 3072->128 + GN) | 393,472 | 0.944 |
| rgb + mid skips | 41,664 | 0.995 |
| decoder (convs + 3 fusions) | 518,976 | 8.366 |
| head | 23,281 | 0.886 |
| scene MLP | 200,453 | 0.0002 |
| **total** | **87,758,326** | **269.46** |

Training FLOPs per photo:

- 833.10 GFLOP with block checkpointing switched off (the algorithmic count).
- 1,090.28 GFLOP with checkpointing on, as `vitb.py` trains it. This was measured separately with the same counter on a
  `Detail12Moge5BlurViTB(checkpoint_blocks=True)` model. The checkpointed blocks run their forward pass a second time
  during the backward pass, which explains the difference.

## 3. MoGe-2 copy `moge_s_blur` (readouts `moge_s` and `reference_fit`)

`moge_s.MoGeS` wraps the **unmodified pinned** `moge.model.v2.MoGeModel` (`research_reset/third_party/moge_pinned/`)
with the `model_config` of the released `microsoft/moge-2-vits-normal`: 35,103,656 parameters, equal to the count
recorded for the release. `moge_s_blur` adds only `Soft` (blurred training photos).

Settings that differ from an upstream run:

- Training uses a fixed 1,200 tokens. Upstream samples from `num_tokens_range` [1200, 3600].
- `onnx_compatible_mode` on the encoder: plain bilinear resize of the photo, without antialiasing.
- fp32 output projections switched off.
- Losses are on every second pixel (`STRIDE = 2`).

### Data flow at 640 x 480 (shapes measured)

```
image -> resize to 420x560 (bilinear), ImageNet mean/std -> DINOv2-S/14, token grid 30x40 (base_h = round(sqrt(1200/(4/3))) = 30)
  get_intermediate_layers(n=[5, 11]) = outputs of blocks 6 and 12 (1-based), each through the final LayerNorm
  each: conv1x1 384->384 (output_projections), the two are SUMMED -> 384x30x40;   cls token of block 12 -> scale_head
neck = ConvStack, 5 levels (30x40, 60x80, 120x160, 240x320, 480x640), widths 384/256/128/64/32,
       residual blocks per level [0, 1, 1, 1, 0], no norms, ReLU, replicate padding;
       level 0 input = [features, uv] (386ch, conv1x1 -> 384); levels 1-4 input = normalized view-plane uv only (2ch, conv1x1)
       resamplers: conv-transpose x2 + conv3x3 (levels 0->1->2->3), bilinear x2 + conv3x3 (level 3->4)
       all five level outputs are passed on (dim_out None)
points_head, normal_head, mask_head = three more ConvStacks with the SAME structure and separate weights; each takes all five
       neck levels through a conv1x1 per level and ends in a conv1x1 at 480x640 (3, 3 and 1 channels)
scale_head = MLP 384->384->384->1 (ReLU) on the cls token
```

### Depth representation and read-outs

- **Network output.** A 3-channel affine-invariant point map at 480x640, remapped with `remap_output='exp'`:
  z = exp(o_z), (x, y) = (o_x, o_y) * z. Also a mask (sigmoid), normals (unit length) and `metric_scale` = exp(scale_head).
- **`moge_s` read-out** (`MoGeS.predict`, the upstream recipe):
  - `recover_focal_shift(points, mask > 0.5)` runs a least-squares solve in numpy on a 64x64 nearest-neighbour
    downsample. It returns one focal length (fx = fy, relative to the half diagonal, principal point at the image centre)
    and a z-shift.
  - Depth = (z + shift) * metric_scale.
  - Focal is **derived from the predicted geometry**, with no learned focal parameter. It changes the depth only through
    the shift. The global scale comes from a separate head.
- **`reference_fit` read-out** (`variants_loss.ReferenceFit._readout`, our own):
  - Same weights and loss. A differentiable closed-form ridge fit of XY = uv * (a Z + b) on every 7th pixel, without the
    mask, gives the focal (W/a) and the shift.
  - Depth = softfloor(z / mean z + shift) * mean z * metric_scale.
  - With K given, only the shift is fitted.

### Parameters and inference FLOPs per component (`moge_s_blur`)

| component | params | GFLOP |
|---|---|---|
| encoder: patch embedding | 226,176 | 0.542 |
| encoder: 12 transformer blocks | 21,302,784 | 77.590 |
| encoder: cls / position / mask token, final LayerNorm | 527,616 | 0 |
| encoder.output_projections (2 x conv1x1 384->384) | 295,680 | 0.708 |
| neck | 3,049,792 | 66.175 |
| points_head | 3,135,203 | 68.675 |
| normal_head (not read by either read-out) | 3,135,203 | 68.675 |
| mask_head (`moge_s` read-out: threshold only; `reference_fit`: unused) | 3,135,137 | 68.636 |
| scale_head | 296,065 | 0.001 |
| **total** | **35,103,656** | **351.00** |

Per level of the neck, in GFLOP:

| level | part | GFLOP |
|---|---|---|
| 0 | input 1x1 | 0.356 |
| 0 -> 1 | resampler | 6.606 |
| 1 | residual block | 11.325 |
| 1 -> 2 | resampler | 6.921 |
| 2 | residual block | 11.325 |
| 2 -> 3 | resampler | 6.921 |
| 3 | residual block | 11.325 |
| 3 -> 4 | resampler (bilinear + conv3x3 64->32 at 480x640) | 11.325 |
| 1-4 | uv inputs together | 0.07 |

Each head repeats the same pattern, with 0.354 / 0.629 GFLOP input 1x1 convolutions and a 0.059 GFLOP output convolution.

Summary:

- Encoder, including the projections: 22.35 M parameters and 78.84 GFLOP.
- **Neck plus heads: 12.46 M parameters and 272.2 GFLOP (77.5 % of the total).**
- The `normal_head` and `mask_head` alone account for 137.3 GFLOP that the `reference_fit` read-out never uses.

## 4. MoGe-2 copy ViT-B `moge_b_blur`

`remote/copyb.py`: the same pinned `MoGeModel`, configured with the released ViT-B settings (recorded in
`research_reset/experiments/E001_foundation_diagnostics/model_moge2_vitb.json`):

- `dinov2_vitb14` encoder, `intermediate_layers` [5, 11], `dim_out` 768.
- Neck and heads `dim_res_blocks` [768, 256, 128, 64, 32]. Only level 0 is wider than in the ViT-S copy.
- `scale_head` MLP 768->768->768->1.

Losses, data, the blur and the training schedule are those of the ViT-S copy. Gradient checkpointing is off.

| component | params | GFLOP |
|---|---|---|
| encoder: patch embedding | 452,352 | 1.084 |
| encoder: 12 transformer blocks | 85,072,896 | 257.186 |
| encoder: cls / position / mask token, final LayerNorm | 1,055,232 | 0 |
| encoder.output_projections (2 x conv1x1 768->768) | 1,181,184 | 2.831 |
| neck | 3,886,528 | 68.182 |
| points_head | 3,971,171 | 70.681 |
| normal_head | 3,971,171 | 70.681 |
| mask_head | 3,971,105 | 70.641 |
| scale_head | 1,181,953 | 0.002 |
| **total** | **104,743,592** | **541.29** |

## 5. Depth Pro copies `depthpro_s`, `depthpro_s_nofov`, `depthpro_s_one`

`match/depthpro_s.py` builds Apple's own classes from `research_reset/third_party/depth_pro_s/`. This is a modified copy
of `apple/ml-depth-pro` at 9e65e4d; `CHANGES.md` there lists the edits. It uses the preset `dinov2s16_128`.

**Copy versus the original Depth Pro defaults** (from the vendored `depth_pro.py` and `vit_factory.py`):

| setting | copy | original Depth Pro |
|---|---|---|
| ViT | DINOv2-S, patch resized 14 -> 16 (bicubic, area-corrected) | DINOv2-L/16 (`dinov2l16_384`) |
| crop size | 128 px, 8x8 tokens per crop | 384 px, 24x24 tokens |
| network input | 512 x 512 | 1536 x 1536 |
| `encoder_feature_dims` | [64, 128, 256, 256] | [256, 512, 1024, 1024] |
| decoder width | 64 | 256 |
| hooks | blocks 3 and 6 (0-based 2, 5) of 12 | 0-based 5 and 11 of 24 |

In both, the hook ids at positions 3 and 4 of the list (8 and 11 in the copy) are not used by the encoder.

### Data flow at 640 x 480 (shapes measured)

```
image -> resized to 512x512 (aspect NOT kept), x*2-1 -> pyramid 512 / 256 / 128
  512: 5x5 crops of 128 (overlap 0.25), 256: 3x3 crops (overlap 0.5), 128: 1 crop  -> 35 crops x (64 patch + 1 cls) tokens
patch_encoder ViT (all 35 crops in one batch, 12 blocks): hooks after blocks 3 and 6, final output after block 12 + norm
  merge with trimmed overlaps: hooks and final 5x5 -> 32x32 tokens; 3x3 -> 16x16; 1 -> 8x8
  upsample_latent0 (block-3 tokens): conv1x1 384->64, 3x deconv x2       -> 64x256x256
  upsample_latent1 (block-6 tokens): conv1x1 384->64, 2x deconv x2       -> 64x128x128
  upsample0/1/2 (final tokens of the 3 pyramid levels): conv1x1 + deconv -> 128x64x64, 256x32x32, 256x16x16
image_encoder ViT on the 128-px photo (8x8) -> deconv 384->256 x2 -> concat with level-2 -> conv1x1 512->256 = 256x16x16
decoder MultiresConvDecoder(dims [64, 64, 128, 256, 256], width 64): 16 -> 32 -> 64 -> 128 -> 256, output 64x256x256
head: conv3x3 64->32, deconv x2 -> 512, conv3x3 32->32, ReLU, conv1x1 32->1, ReLU -> canonical inverse depth 1x512x512
fov (depthpro_s):  own ViT on the 128-px photo -> Linear 384->32 on 8x8 tokens, + conv3x3/2 (64->32) of the detached
                   coarsest decoder feature (16x16 -> 8x8); conv3x3/2 32->16, conv3x3/2 16->8, conv2x2 8->1 -> FOV degrees
fov (_nofov, _one): the same, with the own ViT replaced by conv1x1 384->32 on the (detached) image-encoder grid
_one: image_encoder IS patch_encoder; its output for the 128-px crop is reused (no second pass)
```

### Depth representation and focal

- **Network output.** Canonical inverse depth C, a ReLU output at 512x512. The copy initialises the final bias to 0.5
  and the FOV bias to 60 degrees.
- **Read-out** (`DepthProS.predict`, the same formula as Apple's `infer`):
  - fx = 0.5 W / tan(FOV / 2), principal point at the image centre.
  - Inverse depth = C * W / fx, resized bilinearly to 480x640 in inverse depth, then Z = 1 / clamp(., 1e-4, 1e4).
- **Global scale.** There is no separate scale head. C is metric once multiplied by W/fx, so a focal error rescales
  depth, as in our model.
- **Training.** In the copy, the FOV is trained jointly from step 0: ((FOV - true FOV)/90)^2, added to the depth loss.
  The depth loss is a reconstruction, because Apple publishes none. Whether this matches the original two-stage focal
  training was **not audited here**.

### Parameters and inference FLOPs per component

| component | `depthpro_s` params | GFLOP | `_nofov` params | GFLOP | `_one` params | GFLOP |
|---|---|---|---|---|---|---|
| patch_encoder ViT (35 crops; 8.278 GFLOP per block) | 21,624,192 | 100.660 | 21,624,192 | 100.660 | 21,624,192 | 100.660 |
| image_encoder ViT (1 crop) | 21,624,192 | 2.876 | 21,624,192 | 2.876 | shared: 0 | 0 |
| upsample_latent0/1 | 131,072 | 0.973 | same | 0.973 | same | 0.973 |
| upsample0/1/2 | 835,584 | 0.466 | same | 0.466 | same | 0.466 |
| upsample_lowres + fuse_lowres | 524,800 | 0.117 | same | 0.117 | same | 0.117 |
| decoder.convs | 405,504 | 2.189 | same | 2.189 | same | 2.189 |
| decoder.fusions (5; fusions.0 at 256x256 alone 19.864) | 824,896 | 27.670 | same | 27.670 | same | 27.670 |
| head | 31,873 | 7.801 | same | 7.801 | same | 7.801 |
| fov: own ViT + Linear | 21,636,512 | 2.878 | - | - | - | - |
| fov: image_projection | - | - | 12,320 | 0.002 | 12,320 | 0.002 |
| fov: downsample + conv head | 24,281 | 0.003 | 24,281 | 0.003 | 24,281 | 0.003 |
| **total** | **67,662,906** | **145.63** | **46,038,714** | **142.76** | **24,414,522** | **139.88** |

Focal / FOV modules:

- `depthpro_s`: 21,660,793 parameters and 2.88 GFLOP.
- `_nofov` and `_one`: 36,601 parameters and 0.005 GFLOP.

The parameter count of the official Depth Pro release, including its FOV encoder, was **not measured** here. The 75 %
budget for that objective cannot be set from this document.

## 6. What is actually different about our architecture

This compares `detail12_moge5_blur` with the pinned MoGe-2 code and our copy of it (`moge_s_blur`), and with the Depth Pro
copy where relevant. Each item states what the code does and whether the difference is likely to matter. None of these
items is claimed as novel. Every mechanism listed has a known precedent, which is named in the item.

### Same in both

- The same DINOv2-S/14 backbone with all 12 blocks.
- The same 1,200-token (30x40) grid at 640x480, and the same resize to 420x560.
- The same output resolution of 480x640.
- The same training data and steps in the matched comparisons. That is protocol, not architecture.

### Differences

1. **Encoder layers read.**
   - Ours reads four layers (after blocks 2, 4, 6 and 12), concatenates them (1,536 channels) and applies one 1x1 conv
     to 128.
   - MoGe-2 reads two layers (blocks 6 and 12) and sums two 1x1 convs to 384.
   - Four DPT-style taps against two is a minor change and **probably cosmetic**.

2. **Decoder size and structure.**
   - Ours uses Apple's `MultiresConvDecoder`, 64 wide, over three levels (30x40 -> 120x160), with one shared trunk and a
     1-channel output.
   - MoGe-2 uses a 5-level ConvStack neck (384 -> 32 wide, up to 480x640) plus three full 5-level heads (points, normals,
     mask).
   - Counting everything after the ViT (feature projections, decoder, heads and scale/camera MLP), ours has 0.88 M
     parameters and 10.7 GFLOP. MoGe-2 has 13.05 M and 272.9 GFLOP.
   - This is the source of nearly all of our parameter and FLOP saving. A smaller decoder is **not** a contribution in
     itself. The DPT/Depth Pro decoder is prior art.

3. **Upsampling from 1/4 to full resolution.**
   - Ours uses learned convex 3x3 x 16 upsampling of the log-depth map (RAFT's convex upsampling).
   - MoGe-2 uses two more decoder levels (240x320 with a residual block, then a bilinear upsample and conv at 480x640).
   - This is a real structural difference, but a known mechanism.

4. **Raw-photo skip into the decoder.**
   - Ours feeds the pixel-unshuffled photo (48 channels at 120x160, average-pooled to 60x80) through one conv each into
     the two finest decoder levels.
   - MoGe-2 and the Depth Pro copy see the photo only through the ViT.
   - This is a real difference. RGB-guided refinement is common in prior work. Whether it helps was not isolated here.

5. **No UV input.**
   - MoGe-2 concatenates normalised view-plane coordinates at all five decoder levels.
   - Ours gives the decoder no pixel coordinates.
   - This is a real difference, with untested effect.

6. **What the network outputs.**
   - Ours outputs one channel: log of focal-normalised depth, log(Z W / fx), with its spatial mean removed. This is Depth
     Pro's canonical representation in log space.
   - MoGe-2 outputs a 3-channel affine-invariant point map (x, y, log z) that is free in scale and z-shift, plus a mask
     and normals.
   - Ours has no xy output and no shift. Its shape is fixed up to one scale.
   - This difference is substantive.

7. **Focal estimation.**
   - Ours **regresses** fx, fy, cx and cy with a 5-output MLP on [cls, mean token].
   - MoGe-2 has no focal parameter. Focal and shift are **solved** from the predicted point map: by numpy least squares in
     the `moge_s` read-out, or by our differentiable ridge fit in `reference_fit`.
   - Depth Pro uses a separate FOV head (conv on detached decoder features, optionally its own ViT).
   - Our camera head is closest in spirit to Depth Pro's, but much cheaper (0.1 M parameters against 21.7 M for
     `depthpro_s`). It also predicts the principal point, which neither does.
   - This difference is substantive.

8. **How focal and scale combine.**
   - In ours, metric depth = exp(shape + log 3 + s0) * fx/W. The estimated focal multiplies every depth, so a 10 %
     focal error is a 10 % depth error. Depth Pro has the same property.
   - In MoGe-2, the metric scale comes from a separate head on the cls token, and focal enters only through the shift.
   - This is the most consequential architectural difference for the metric error. It is **inherited from Depth Pro's
     canonical-depth design**, not new.

9. **Global-scale head.**
   - Ours: LayerNorm + MLP 768->128->1 (one output of the 5-output MLP), on cls and mean token, setting the mean log
     depth.
   - MoGe-2: MLP 384->384->384->1 on cls only, multiplying the point map.
   - Both factor depth into shape times one predicted scale. The log-space mean-centred form is a reparametrisation and is
     **probably cosmetic**.

10. **Unused or auxiliary heads.**
    - MoGe-2 computes a normal head and a mask head at inference: 6.27 M parameters and 137.3 GFLOP. With the
      `reference_fit` read-out, neither is used.
    - Ours has neither head.
    - The normal head only carries an auxiliary training signal, so removing it changes the training signal, not the
      deployed function.

11. **Smaller differences, probably cosmetic.**
    - Normalisation: GroupNorm(1) + SiLU in our convs, against no norms and ReLU in MoGe-2's residual blocks.
    - Position-embedding interpolation: ours is plain bilinear; MoGe uses DINOv2's own interpolation.
    - Ours keeps the mask token frozen.

### Loss and training differences (NOT architecture; listed so they are not mistaken for it)

- **Ours.**
  - Our own terms: robust log-depth error with the estimated camera (weight 1) and with the given camera (0.5); camera
    error on log focal and principal point (0.4); multi-scale log-gradient edge term on sharp labels (0.5).
  - Plus 5 x MoGe-2's global, patch and 3-D edge terms on exp(field - mean), unprojected with the labelled K. These send
    no gradient to the camera.
  - No normal term.
- **MoGe-2 copy.** Upstream term sets: "A" on rendered frames (global, three patch levels, edge, normal 0.1) and "C" on
  LiDAR frames (global, level-4 patches). Both also use mask BCE (0.1) and metric-scale loss (0.1).
- **Both.** The `Soft` training-photo blur and losses on every second pixel.
- **Depth Pro copy.** A reconstructed loss: canonical-inverse MAE with the worst 20 % trimmed on non-sharp frames,
  gradient, Laplacian and normal terms, and the FOV term.

Earlier campaign notes found that much of MoGe-2's lead came from its supervision: `reference_simple` scored 0.239
against 0.217 (`variants_moge.py` docstring). That is a loss effect, not an architectural one.

### Plain assessment

The parameter and FLOP saving comes almost entirely from a smaller, single-output decoder. That is an efficiency result,
not a novel mechanism.

The differences that change what the model *can represent* are these:

- (6) one log-depth channel with no shift;
- (7)/(8) a regressed camera that multiplies into metric depth;
- (4) the raw-photo skip;
- (5) the absence of UV input.

Each has a clear precedent:

- (6)/(8) Depth Pro's canonical depth;
- (3) RAFT's convex upsampling;
- (4) RGB-guided refinement in general.

Which of them, if any, accounts for the measured accuracy differences has not been isolated by an ablation in this
document.

## 7. Reconciliation with earlier records

| record | earlier value | measured here | status |
|---|---|---|---|
| `detail12_moge5_blur` (`why_20261228/manifests/cost.json`) | 22.938 M / 88.85 / train 278.51 | 22.938 M / 88.85 / 278.51 | agrees |
| `moge_s_blur` (same file) | 35.104 M / 351.0 / 1,065.68 | 35.104 M / 351.00 / 1,065.68 | agrees |
| `depthpro_s`, `_nofov`, `_one` (`recurrent_depth_20261228/manifests/cost.json`) | 67.663 / 145.63 / 436.94; 46.039 / 142.76 / 428.31; 24.415 / 139.88 / 419.68 | same | agree |
| ViT-B ours (PREREG stage 13: "87.8 M") | 87.8 M | 87.758 M | agrees |
| `detail_vitb` hand estimate (`why_20261228/manifests/cost.json`, "hand estimates from the outside reviews") | 87.76 M / 269 / train 1,080 | 87.758 M / 269.46 / 833.10 without checkpointing, 1,090.28 with | inference agrees; the hand training figure is close to the checkpointed count and 30 % above the algorithmic one |
| `moge_b_blur` (PREREG stage 15: "104.7 M") | 104.7 M; FLOPs not previously recorded | 104.744 M / 541.29 / 1,649.29 | parameters agree; FLOPs are new |
| PREREG reading B "ours 178 GFLOP" | 178 | 2 x 88.85 = 177.7 (photo plus mirror, two passes) | consistent |

No measured number disagrees with an earlier measured record. The only mismatch is with the hand-estimated `detail_vitb`
training figure. That figure was never a measurement.
