# Smaller indoor depth models

**Train DetailDepth first.** At VGA it can use every RGB pixel for edge placement while
paying for one transformer pass. RayRange is my second bet if calibration transfer
is the bottleneck. TileDepth tests whether extra local transformer work buys
anything over RGB skips. These are ranked hypotheses and hand counts; there are
no training, runtime or benchmark measurements here.

There are two experiments. Only public DINOv2-S/14 initialization and the common
labelled training stream enter the three-way challenge. The released-weight
experiment at the end is a separate research-only compression track.

## What survives from the releases

* `moge/model/v2.py` and `modules/dinov2_encoder.py`: aspect-aware tokens,
  projected intermediate layers, UV at five decoder levels, affine points,
  optional mask/normal heads and an exponentiated CLS scale. Inference recovers
  focal and a Z shift (shift alone with supplied focal), then applies scale.
  With metric labels and sparse LiDAR, I'd avoid learning an affine gauge, a
  hole mask and normals simultaneously. Missing LiDAR is poor supervision for
  whether a surface exists.
* `depth_pro/network/encoder.py`: 25 overlapping high-res views, 9 medium,
  1 low, early high-res hooks and a separate global encoding of the low view.
  The five-level decoder fuses coarse to fine. `depth_pro.py` predicts
  canonical inverse depth `C`; `FOVNetwork` takes **detached** coarse features
  plus another encoding of the low view. `1/Z = C W/fx`. Three backbones and
  a 1536-square pyramid are particularly expensive for a 640×480 source.

`candidates.py` uses MoGe's `DinoVisionTransformer`, `MLP` and (in RayRange)
`ConvStack`, and Apple's `MultiresConvDecoder` in the two canonical models.
It bypasses the unavailable MoGe geometry helpers and the fixed 384-pixel
split, fixed merge paddings and hook state in Apple's encoder. Reusing one
hooked encoder twice could overwrite the first pass's features.

## Budget and initialization

Count **all unique parameters**, including frozen ones, with
`sum(p.numel() for p in model.parameters())`. The exact copy configs/counts
and MoGe checkpoint config aren't here. The smaller copy has at least one
ViT-S; Depth Pro with three S towers already has about 66 M before decoding.
For the standard MoGe S/14 backbone alone, width `d=384`:

* Block = `12d² + 15d = 1,775,232` (attention and 4× MLP, nine widths of
  biases, four of norm, two of LayerScale).
* Other = `(3×14² + 1 + 1370 + 1 + 1 + 2)d = 753,792` for patch projection,
  positions, CLS, mask and final norm. Twelve blocks give **22,056,576**;
  75% gives **16,542,432**. Even ignoring positions, tokens, norm and patch
  bias in the reference, `0.75 × (12 blocks + 588d) = 16,146,432`.
  All three fit that stricter bound too. Recheck against the instantiated
  copies if their backbones change.
* Keep the first eight blocks intact: **14,955,648** shared design cost per
  model. This preserves pretrained inputs to every retained block. The risk is
  lost late semantics and applying the learned terminal norm early. Use
  multiple normalized taps, normalize again after projection, and fine-tune.
  `load_encoder` drops only keys for blocks 8–11 (zero-based), strictly loads
  everything else including LayerScale and the unused frozen mask token, and
  does no patch conversion. Resize the 37² position grid bilinearly at runtime,
  leaving the CLS position alone. The encoder rate applies to these pretrained
  tensors only; all projections and heads use the new-weight rate.

| Model | Scene MLP incl. norm | Tap projections | RGB path | Decoder | Final head | Total incl. encoder | % of bare S |
|---|---:|---:|---:|---:|---:|---:|---:|
| DetailDepth | 100,613 | 196,864 | 41,664 | 518,976 | 23,281 | **15,837,046** | 71.8 |
| RayRange | 100,097 | 196,864 | in decoder | 757,516 | in decoder | **16,010,125** | 72.6 |
| TileDepth | 100,613 | 172,480 | 48,608 | 751,744 | 19,024 | **16,048,117** | 72.8 |

Arithmetic for auditing:

* Scene = `2×768 + 769×128 + 129×outputs` (5 or 1). A normalized convolution
  costs `(k²×in + 2)×out`. Taps use 1×1, RGB uses two 3×3s, final heads
  use `18,496 + 33×(145 or 16)`.
* For `n` levels at width `D=64`, Apple's fusions cost
  `[37n + 4(n−1) − 18]D² + (5n−2)D`: two two-conv residuals and one 1×1
  per level, deconv except at finest, remove the never-called coarsest skip
  residual. Add `48D + 9D×sum(other input widths)`; widths fine to coarse
  are `[48,48,128]` or `[48,64,96,128]`.
* RayRange: widths `[128,96,64,32]`, one block each. `Σ(18d²+6d)=554,880`,
  three bilinear+conv transitions `Σ(9ab+b)=184,512`, input projections
  `17,728`, output `396`. Pixel rearrangement and camera fitting have no weights.

## Three bets and how to reject them

All take ImageNet-normalized RGB into DINO; RGB skips use RGB minus 0.5.
Grid sides are rounded from token budget and aspect (ratio bounded to 1:3–3:1).
CLS and mean patch token jointly predict a global log scale around log(3).
Subtracting the full-image mean of the dense log field before adding this scalar
makes scale identifiable without seeing the valid mask at inference. This can
still bias scale when missing depth is concentrated on distant surfaces.

**1. DetailDepth — single-pass canonical depth with learned upsampling.**
At VGA, concatenate blocks 2/4/6/8 (one-based) on 30×40 tokens from 420×560.
Rearrange 4×4 native RGB neighborhoods into channels; fuse learned 120×160
and 60×80 skips with the semantic grid. Predict one log-depth value and
16 distributions over its 3×3 neighborhood per coarse cell. Each output pixel
gets a convex combination, initially close to bilinear. RGB can move a
discontinuity between two depth hypotheses even with sparse depth supervision.
The global head also predicts two log focals and two principal offsets.
The log field is `log(Z W/fx)`, so either predicted or supplied `fx` rescales
depth exactly. Risks: fine objects absent from all nine samples cannot be
recovered, and texture can steer the weights to false edges.

**Kill test:** in one short fit, replace just the learned weights at evaluation
with their fixed bilinear prior. Check held-out sharp edge F1 and gradient
error on textured planar regions. If there's no edge gain or texture leakage
dominates, drop the learned upsampler. Confirm a close call with a matched
fixed-weight fit. Without dense labels, use valid laser-edge pairs as a
diagnostic and defer any sharpness claim.

**2. RayRange — fit a camera from the image, predict metric radial distance.**
Same global taps, UV skips at 1/2/4/8× token resolution, final 2× RGB
rearrangement and subpixel output. Predict log range `log R` and residuals
to a default dense `(X/Z,Y/Z)` ray field. Per axis let `u=(pixel−mid)/W`.
Fit `ray=a u+b` by spatial moments, with a small ridge toward `a=1/0.9`,
bounded positive slope, `f=W/a` and `c=mid−W b/a`. This differentiable
fit needs neither valid depth nor an iterative solver. Reproject using the
fitted or supplied camera: `Z=R/sqrt(1+rx²+ry²)`. Known K therefore affects
off-axis geometry without globally rescaling every point. Dense ray targets
come from training K even in depth holes. Risk: UV can memorize the iPad
camera and the fitted slopes can hide locally inconsistent rays.

**Kill test:** on dev, compare predicted K with the train-median normalized
K and oracle K on the same fields. Include a fixed centered digital zoom
with correctly transformed K and any distinct synthetic cameras. If fitted
focal error fails to beat the constant on changed cameras and outer-quartile
depth error does not improve, abandon the ray fit. Zoom checks equivariance;
it does not establish cross-device generalization.

**3. TileDepth — global semantics plus shallow local detail.**
One 18×24 global pass (blocks 6/8) and four 20×26-token crops of a
36×48-token image (blocks 2/4 only). The same parameters process both.
Align crops to 14-pixel boundaries and linearly blend four overlapping token
rows/columns: `2(h+2)−4=2h`. Fuse the global grid, merged double grid,
and 4×/8× RGB features, then shuffle 4× to 576×768 and resize. Only the
global pass controls mean scale and camera, as in DetailDepth. Local attention
can separate objects before pooling without independent tile scales. Risks:
crop-position resets, seams, conflicting gradients and extra runtime.

**Kill test:** during a short fit compare the local branch to replacing it
with upsampled global blocks 2/4 through the same projection (matched short
control). Compare true-edge recall and error around crop joins versus
parallel strips away from joins. Reject if no edge benefit, visible seam
penalty or dominated by DetailDepth on accuracy and time.

## Training and decision protocol

* Use `base.py` batches, zero-based pixel centers, upright zero-skew K,
  principal prior `((W−1)/2,(H−1)/2)`. Adjust K with all crops/resizes/flips
  using the same pixel convention. Return positive planar Z in metres and
  pixel K at the original resolution, preserving batch size. Supplied K is
  returned as given. The standard run passes **no K**. No test-time scale
  alignment, per-dataset calibration or predicted-mask rejection.
* Loss: robust `sqrt(e²+0.01²)−0.01` on log Z residuals with predicted K,
  plus 0.5× with true K (anchors canonical depth or range), 0.4× camera loss
  (log focal ratios, twice the normalized center error, also dense ray error
  for RayRange), and 0.5× log-gradient residuals at 1/4/16-pixel spacings.
  Require two valid endpoints and `sharp=True` for gradients. Average spatial
  errors per nonempty image. Nonpositive/nonfinite/invalid depth is replaced
  before log; an empty depth batch still trains calibration. No edge or normal
  supervision from iPad LiDAR.
* M5: start FP32, microbatch 1, accumulate to the copies' effective batch.
  Match optimizer, encoder/head schedules, images seen, order, augmentations,
  synthetic fraction and checkpoint selection. No `grid_sample`, CUDA,
  special sparse kernels or online weight fetches. At VGA the first two
  models spend `8×1200=9600` patch-token block evaluations; TileDepth spends
  `8×432+4×4×520=11,776` with shorter sequences. One materialized six-head
  1201² attention matrix is about 35 MB FP32; Adam, gradients and parameters
  about 257 MB at 16 M. These exclude activations, workspaces and allocator
  overhead. Measure peak unified memory and images/s; checkpoint blocks if
  needed. Keep only current/best checkpoints and stream images within 30 GB.
* Before a sweep: import with the bundled trees and compatible torch,
  torchvision and timm (Apple's package initializer also imports a HEIF reader).
  Check counts, strict rejection of a missing QKV, disjoint/exhaustive parameter
  groups, finite backward with empty/mixed masks, and native-size batched
  prediction including `B=1` and odd dimensions. Verify doubling supplied
  `fx` doubles canonical models' Z; verify RayRange with ideal synthetic rays.
  Overfit eight frames, then run the kill tests at about 10% of the common
  image budget. Keep all pilot decisions on development data.
* Split by visit (47 train, 30 dev, 40 laser test); keep any Hypersim scenes
  disjoint. Evaluate locked finalists and both copies on the laser test and
  native NYUv2, iBims-1 and indoor DIODE with identical masks, crops and
  depth limits per benchmark. Report metric AbsRel, RMSE, δ1, focal relative
  error, principal error/W, edge precision/recall/F1 where labels support
  them, known-K diagnostics and throughput. Define edges consistently, e.g.
  adjacent valid depths differing by >10%, 2-pixel matching tolerance, and
  report official boundary scores separately. Avoid treating LiDAR holes as
  edges. Compare paired per-visit/scene differences, bootstrapping visits or
  scenes, and repeat close contests across seeds. Proposed match gate versus
  **each** copy per dataset: one-sided 95% upper bounds on degradation ≤2%
  relative AbsRel/RMSE, ≤1 percentage point δ1/edge F1 and ≤1 point mean
  relative focal error where available. Wide intervals are inconclusive.
  Reserve “beat” for supported improvement with no failed gate.

## Two RTX 3090s

Fund **DetailDepth** first if it clears the gate: low attention cost for one
global view, detail work independent of transformer width, and a simple
calibrated fallback. Fund **RayRange** only with a repeatable unknown-camera
advantage. Hold **TileDepth** unless its edge gain survives the time and seam
controls; increasing width magnifies the repeated local work. Broaden cameras,
scenes and dense supervision before spending on L; more correlated frames from
47 visits won't resolve camera ambiguity.

For an L/14 experiment take width 1024, 16 heads, public L initialization,
proportionally spaced taps and the same small decoders. A literal 24-block
backbone is `24×12,598,272 + 1963×1024 = 304,368,640`; add the table's
non-encoder costs plus 166,400 for pooling and 327,680 for projections
(286,720 for TileDepth). That's about 306 M, under the released Depth Pro
cap but **not certified against 75% of MoGe-L**. For the same conservative
challenge use 16 of 24 blocks, taps 4/8/12/16 and local exit 8:
203,582,464 backbone, under 206 M total versus a bare-L cap of 228,276,480.
Use one process per 24 GB card, DDP, microbatch 1, gradient accumulation,
BF16 where supported, FP32 losses and block checkpointing. Full L Adam state
plus FP32 weights and gradients costs roughly 4.9 GB per replica before
activations and communication. Profile one step per card before raising tokens;
two cards do not pool memory under DDP.

## Fastest path to ≤75% of released Depth Pro

**Keep both depth encoders, decoder and depth head frozen and identical.**
Budget `0.75×951.99 = 713.9925 M`. Delete only the 303.74 M ViT in
`fov.encoder[0]`: **648.25 M (68.1%)**, leaving about 65.74 M spare.
Keep the projection `fov.encoder[1]`, downsample and head. Count the exported
student alone, including all frozen tensors; exclude the teacher completely
from deployment. Expect little latency gain: 35 patch views plus global and
FOV become 36 instead of 37 ViT views. This is a parameter saving.

1. Establish the released baseline with its own normalization, 1536 resize,
   inverse-depth interpolation, clamps and evaluation protocols. Compare the
   three encoder weights and outputs on the identical 384 downscale first.
   If the FOV encoder equals one of them, reuse that output directly. Otherwise
   try each tap without training and score focal agreement. Equal input alone
   says nothing about learned features.
2. Return the image encoder's **token sequence before reshape** or the last
   `B` patch sequences (view 35) alongside the usual features. Use the chosen
   tokens once: remove CLS, project 1024→128, reshape to 24², add
   `fov.downsample(features_0.detach())` from the 48² decoder input projection,
   run the original `fov.head`. Rewire the forward explicitly; setting the
   encoder to `None` changes the head path. Check canonical C and known-focal
   predictions for equality before training. Never average the depth towers.
3. First fit only that projection to the teacher's 128-channel projected FOV
   tokens on diverse, permitted, non-evaluation images. Then tune the small
   FOV layers on robust error in `log(fx/W) = log(0.5 / tan(FOV_deg × π/360))`
   plus a decaying feature loss. Bound angles away from 0 and 180. Include
   wide/narrow cameras, indoor/outdoor scenes and crops, checking true K on
   labelled validation data. Stream or shard temporary features; for frozen
   depth the coarse branch needs only the low view, its fusion and the
   decoder's last input projection. No need to run the other 34 views in
   every distillation step.
4. **Cheap rejection:** for fixed C, away from clamps,
   `Z_student/Z_teacher = fx_student/fx_teacher` everywhere. Screen on
   held-out log-focal errors and tails, and rescale baseline predictions for
   a quick metric check. If transfer stalls, use both taps with a small adapter
   or distil into an independent S/16 FOV encoder (~22 M plus changed linear,
   ~670 M total), retaining exactly the same depth path.
5. Finally rerun actual standalone student and release side by side, estimated
   and supplied focal separately. Predeclare tolerances (use the gate above
   plus official FOV and boundary metrics with their own thresholds), compare
   per benchmark and camera group, and publish paired uncertainty, counts and
   latency. Include the release's full published evaluation suite and splits
   before claiming release-wide parity. If only the indoor archive is available,
   limit the result to that archive. Oracle focal parity alone cannot establish
   the headline claim. Respect Apple's research-only weight terms for teacher,
   derivatives and any distribution.
