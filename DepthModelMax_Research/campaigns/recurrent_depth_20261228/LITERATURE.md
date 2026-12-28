# Literature and novelty, 2026-12-28

Collected by three research agents with web access.  [read] = page or PDF fetched (usually through a summarising fetch,
not line-checked); [abs] = abstract only; [snip] = search result only.  Check numbers against the PDFs before citing.
"Not found" below means a limited search did not find it; it is not proof of novelty.

## Verdict
| Proposed piece | Already done | What might still be open |
|---|---|---|
| Canonical inverse depth + separate focal estimator | Depth Pro, Depth Pro 2, Metric3D v2, DA3 (canonical focal) | nothing in the mechanism |
| Camera-ray conditioning | UniDepthV2, DA3 | nothing in the mechanism |
| Shared-weight recurrent refinement of metric depth with fixed evidence and hidden state | Metric3D v2 (ConvGRU), MoGe-3 (residual loop) | a tied-vs-untied study for monocular metric depth at equal compute and equal parameters (not found); evidence that iterating lowers global SCALE error (not found) |
| Looped / gated ViT blocks, random iteration count, input re-injection | Deja View, Solv3R, LoopMap (multi-view); RAPTOR, LoopDVR, GramLoop (encoder replay) | single-image metric depth use (not found) |
| JEPA auxiliary loss for depth | JEPADepth (self-supervised photometric depth, small gain) | supervised metric depth with JEPA on a small ViT (not found) |
| Depth-conditioned latent prediction fed back into depth | parts only (Pose-JEPA, CroCo: two views) | the single-view loop was not found; see ASSESSMENT.md for why it cannot measure scale |

A combination of these pieces is not by itself a contribution.

## Focal length and metric scale
- Depth Pro, https://arxiv.org/abs/2410.02073 [read]: canonical inverse depth; field-of-view head on frozen depth features
  plus a separate ViT, trained after the depth network on added focal-diverse data.  Ablation (focal delta25): depth
  encoder only 60.0, separate encoder only 74.4, both 78.2.
- Depth Pro 2, https://arxiv.org/abs/2611.26603 [read]: separate DINOv3 ViT-S (23.5 M) for focal length trained on about
  92 M photos with EXIF; depth crops 60-100 % of the window with intrinsics updated, no resampling.
- MoGe-2, https://arxiv.org/abs/2507.02546 [read]: focal and shift solved from the point map; one global scale from a
  CLS-token MLP (conv head was worse).  Augmentation: perspective crops with uniform field of view, view kept inside the
  source image (no padding), principal point recentred.
- MoGe-3, https://arxiv.org/abs/2607.17967 [read]: shared sparse refinement for detail; global metrics barely move.
- UniDepthV2, https://arxiv.org/abs/2502.20110 [read]: camera module to ray embeddings; scale augmentation 2^[-2,2].
- Metric3D v2, https://arxiv.org/abs/2404.15506 [read]: canonical camera; recurrent ConvGRU refinement of canonical depth
  and normals; best step count 4-8.
- "What the Averages Hide", https://arxiv.org/abs/2611.20518 [read]: without intrinsics, 79.3 % of failed images have
  correct structure but wrong scale; no model wins on every metric.
- Zoom sensitivity: https://arxiv.org/abs/2611.17903 and https://arxiv.org/abs/2612.32398 [abs]: digital zoom still
  breaks metric depth without true intrinsics.
- Spatially varying or prior-based scale is published: FoundationGeo https://arxiv.org/abs/2607.11588 [read], H-MoGe
  https://arxiv.org/abs/2612.03132 [read] (people as rulers), UniMetric https://arxiv.org/abs/2610.16945 [read].

## Recurrence
- Deja View, https://arxiv.org/abs/2605.30215 [read]: closest architecture (DINOv2 then one looped block with step
  conditioning and gates, 8-16 iterations), multi-view; shared beat 16 unshared blocks; collapses past about 30 steps.
- RAFT, https://arxiv.org/abs/2003.12039 [read]: tied beats untied for optical flow (correspondence re-queried each step).
- Against: bViT, https://arxiv.org/abs/2605.10661 [read]: at equal FLOPs, shared blocks lose to untied (ImageNet;
  small gap only at large width).  Iso-depth scaling, https://arxiv.org/abs/2604.21106 [abs]: r loops count as about
  r^0.46 distinct blocks (language models).  RAPTOR, https://arxiv.org/abs/2512.19941 [read]: looped depth on NYUv2 does
  not reach the untied ViT-B.
- Solv3R, https://arxiv.org/abs/2611.02857 [read]: stable far beyond training length only with input re-injection,
  state normalisation and random depth in training.

## Layer looping around Qwen4
Alibaba's Qwen4 releases were not found to loop layers.  The "looped Qwen4" projects are third-party add-ons
(https://github.com/ShokouP/looped-qwen4: untrained replay of 4 blocks, hurt a reasoning benchmark; a frozen-backbone
study learned a gate of about 1.6 %).  "Closing the Loop", https://arxiv.org/abs/2610.00673 [read], converts Qwen3-1.7B
into a 3-pass loop with a near-identity input mix: small gains, pretrained weights kept trainable.

## JEPA
- V-JEPA 2.1, https://arxiv.org/abs/2603.14482 [read]: masked L1 to EMA-teacher tokens plus a "dense" loss on visible
  tokens weighted by distance to the mask (lambda 0.5 in released configs), four hierarchical levels; EMA 0.99925.
- On a ViT-S, adding only the dense loss HURT patch features (Bootleg, https://arxiv.org/abs/2603.15553, Table 35
  [read], ImageNet-1k).
- JEPADepth, https://arxiv.org/abs/2607.26600 [read]: auxiliary JEPA loss on KITTI self-supervised depth, AbsRel
  0.105 to 0.101; other loss weights made it worse than none.
- No study of supervised metric depth plus JEPA on ViT-S/B with under 100 k images was found.
- Geometry-conditioned neighbours need two views: Pose-JEPA https://arxiv.org/abs/2612.27869, CroCo
  https://arxiv.org/abs/2210.10716.
