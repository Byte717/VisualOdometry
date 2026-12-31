# Architecture specifications (code: research_reset/match/)

Input I: B x 3 x 480 x 640 in [0,1].  W = 640.  K = [fx 0 cx; 0 fy cy; 0 0 1] in input pixels.

## Reference (candidates.DetailDepth), 15.84 M
- DINOv2 ViT-S/14, blocks 1-8, image resized to a 30 x 40 token grid; taps 2/4/6/8 (normalised), 1536 x 30 x 40.
- project: 1x1 conv to 128 x 30 x 40.  RGB skips: pixel-unshuffled 48 channels at 120 x 160 and 60 x 80.
- decoder (Depth Pro MultiresConvDecoder, 64 wide) + convex 4x upsampling head, raw field.
- pooled = [CLS, mean token] (768) to an MLP with 5 outputs a = (a_s, a_fx, a_fy, a_cx, a_cy).
- Canonical log depth F = raw - mean(raw) + log 3 + a_s  = log(Z W / fx), so C = f/(W Z) = exp(-F).
- fx/W = 0.9 exp(clamp(a_f, -2, 2)); principal offset/W = 0.4 tanh(a_c).
- Z = exp(F + log(fx/W)), with the true K if given, else the estimate.
- Loss: rho(e) = sqrt(e^2 + 1e-4) - 0.01 on log-depth error: metric (estimated K) + 0.5 calibrated (true K)
  + 0.4 camera + 0.5 multi-scale log-gradient on rendered photos.

## Camera variants (crop-only zoom, offsets within 5 % of the middle)
- detail_metric: F is read as log Z directly; K unused (not in the first round).
- detail_ray: r(u,v) = ((u-cx)/fx, (v-cy)/fy), 2 x 480 x 640; zero-initialised 1x1 convolutions add r (resized) to the
  48-channel skips.  K is the true one for half of each training batch, else the estimate (detached).  +192 weights.
- detail_focal: separate ViT-S blocks 1-4 on an 18 x 24 grid; a conv head over (tokens to 32 channels, depth shape
  detached, coordinates); [branch CLS+mean 768, depth-stream pooled 768 detached, spatial 32] to 48 to (log fx, log fy).
  Depth errors send no gradient to the focal estimate.  23.80 M.

## Recurrent core (variants._Core): detail_once (T=1), detail_shared (T=4, one set of weights), detail_untied (T=4, four)
E = AvgPool2(project) as 300 x 128.  H_0 = E, q_0 = 0 (300 x 1), s_0 = a_s.
For t = 0..T-1:
  x = W_in [H_t ; E ; q_t ; s_t]                     300 x 258 -> 300 x 256
  x = Block(Block(x))                                pre-LN self-attention (8 heads x 32) + MLP x4
  u = W_out LN(x)                                    300 x 128; LN scale starts at 0, so u = 0 at the start
  H_{t+1} = H_t + u
  q_{t+1} = q_t + w_q u;  q_{t+1} -= mean over tokens
  s_{t+1} = s_t + w_s mean(u)
Decode project + up(H_T - E); add up(q_T) to the raw field; F = raw - mean(raw) + log 3 + s_T.  At the start the output
is bit-identical to the reference.  Weights: 17.52 M (once, shared), 22.56 M (untied).

## Looped encoder (detail_loop) and its control (detail12)
h = blocks 1..8 (taps 2/4/6 from this pass).  h' = h + tanh(g) (F_{5..8}(h) - h), g = 0 at the start, then the final
norm; h' feeds the fourth tap and the pooled head.  15.84 M.  detail12 uses the real blocks 9-12 instead, taps
2/4/6/12: 22.94 M, the same operation count.

## JEPA adaptation (jepa_pretrain.py)
18 x 24 grid (252 x 336 pixels); 48 tiles of 3 x 3 patches, 19 kept, 29 hidden; hidden patch tokens are removed before
block 1.  Teacher: EMA 0.996 of the student, sees the whole image.  Predictor: 2 transformer decoder layers, width 128,
positional queries.  Loss: L1 to layer-normalised teacher tokens of block 8 on hidden positions (masked arm); plus
0.25 x visible positions and a block-4 target with its own head (dense arm), plus a position-only baseline term.
4,000 steps of 8 photos.  The exported encoder replaces the DINOv2 weights of detail_depth (--encoder).

## Geometry probe (geometry_probe.py)
Frozen DINOv2 blocks 1-8.  Hidden patches never enter the context.  A one-head cross-attention predictor: queries are
hidden positions; keys/values are 64 visible tokens with their rays and 3D points from true depth; an equal predictor
gets zeros for the points.  Evaluated on development photos with the depth distorted (smooth, shuffled across scenes,
scaled 0.5-2), against the position-only mean.

## Cost per photo (manifests/cost.json; FlopCounterMode with attention added by hand)
| model | M params | inference GFLOP | training GFLOP |
|---|---|---|---|
| moge_s | 35.10 | 351.0 | 1065.7 |
| depthpro_s / nofov / one | 67.66 / 46.04 / 24.42 | 145.6 / 142.8 / 139.9 | 436.9 / 428.3 / 419.7 |
| detail_depth / metric / ray | 15.84 | 63.0 | 196.5 |
| ray_range / tile_depth | 16.01 / 16.05 | 66.9 / 67.4 | 208.9 / 204.3 |
| detail_focal | 23.80 | 70.5 | 219.4 |
| detail_once | 17.52 | 64.2 | 200.1 |
| detail_shared / untied | 17.52 / 22.56 | 67.7 | 210.7 |
| detail_loop / detail12 | 15.84 / 22.94 | 88.9 | 278.5 |
| JEPA pretraining step (per photo) | - | - | 33.5 |
Peak graphics memory at two photos per forward (training): 3.5-3.6 GB for every detail_* variant.

## Local shape loss (variants.DetailLocal)
The reference plus one term.  e = F - log Z* (log-depth error up to a constant per photo).  For tile sizes s in
{whole photo, 120, 40} (LiDAR frames: the first two), with a tile offset that moves each step:
  S_s = mean over valid pixels of rho(e - mean of e inside the pixel's tile);  tiles with under 2 valid pixels skipped.
  shape = mean over s of S_s, averaged over photos; added to the reference loss with weight 1.  Same weights, 15.84 M.
