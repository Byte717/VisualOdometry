## 2. Architecture and mathematical formulation

### 2.1 The foundation and where metric information enters (observed from the code, `moge/model/v2.py`)
MoGe-2 ViT-B (`A.vitb`, 104.7 M parameters; sha256 `16b8110e…`) maps an image to an **affine-invariant point map** p(u) = (x(u), y(u), z(u)) (z = exp of a head output), a mask m(u), and a **single global metric scale** s = exp(MLP(cls)) read from the DINOv2 class token. Metric depth is assembled outside the network by a non-differentiable solver: with the solved focal f and z-shift t, D(u) = (z(u)+t)·s. In the **unknown-camera regime (U)** the solver estimates (f, t) from the point map; in the **known-camera regime (K)** f is fixed by the supplied intrinsics and only t is solved. Hence the foundation's *only* metric channel is one scalar per image computed from one token: precisely the kind of global quantity the session-1 head corrected after the fact.

### 2.2 What was added (all identity-initialised; `depthModelMax/v6/rep/model.py`)

```
image (3,H,W) ─► DINOv2-B encoder (12 blocks; tapped at blocks 5, 11) ─► patch tokens ─┐        class token ─► scale_head(MLP) ─► log s_cls
                   │  T3: LoRA r=8 on qkv/proj/fc1/fc2 of blocks 8-11   (+393 k)       │                                        │
                   │  T3u: blocks 10-11 fully trainable (14.2 M, lr 2e-5)              ▼                                        │
                   │                                                      neck (ConvStack): levels 0..4                          │
                   │                                                      768@1x  256@2x  128@4x  64@8x  32@16x  (+uv channels)  │
                   │                              T2b: zero-init residual adapters on levels 0-2 (+103 k) ──────────────────────┐ │
                   │                                                                                                           ▼ │
                   │         ┌───────────── dense metric decoder (152 k, zero-init outputs) ◄── levels 0,1,2                     │
                   │         │   proj 1x1 -> 64 ch, fuse at 2x resolution, residual 3x3 block,                                    │
                   │         │   local head 1x1 -> l_U(u), l_K(u)   (bounded 0.35·tanh, spatial mean removed)                      │
                   │         │   global head on pooled features -> g_U, g_K (bounded 0.7·tanh)       [T5: + focal head, aux only] │
                   │         ▼                                                                                                    │
                   │   points_head / mask_head (frozen)  ◄── (adapted) neck ──► p(u), m(u) ──► MoGe LM solver (f, t; detached) ──┘
                   ▼
        D_r(u) = (z(u) + t_r) · exp(log s_cls + g_r) · exp(l_r(u)),     r ∈ {U, K}      (g = l = 0 ⇒ the foundation exactly)
```
The regime r selects one of two decoder outputs; **no camera number and no regime flag is an input** (an earlier shared-output version was an error, Appendix A item 1). Because l_r(u) has zero spatial mean, g_r carries the global metric correction and l_r(u) only *relative metric structure*; a global positive scale preserves all pixel-pair depth ratios exactly (verified 2.6e-7 in session 2).

Trainable parameters (measured, `config.json`): **T2** 152,452 (decoder). **T2b** 255,172 (decoder + 102,720 neck adapters). **T3** 545,668 (decoder 152,452 + LoRA A 172,032 + B 221,184). **T3u** 14,331,268 (decoder + 14,178,816 encoder-block parameters). **T5** adds 4,225 (focal head; 549,893). The foundation keeps 104,743,592 frozen parameters (14.2 M of them trainable only in T3u). For comparison the session-1 pooled head has ≈ 0.24 M parameters and consumes only [cls, mean-token, 22 scalar statistics].

### 2.3 Objectives (`rep/losses.py`; natural logs; N = 4,096 random valid GT pixels per view; both regimes solved and averaged)
With e_i = log D_i − log g_i (g_i the ground-truth planar depth):

| term | definition | purpose |
|---|---|---|
| L_metric | (1/N) Σ min(\|e_i\|, 2) | direct metric supervision (log-L1; AbsRel-aligned, outlier-robust) |
| L_rel | sqrt( mean e² − (mean e)² + 1e-6 ) | relative structure: error left after the best global scale; equals the RMS of pixel-pair log-ratio errors / √2 (Eigen et al. scale-invariant log loss) |
| L_distill | mean over neck levels 0-2 of ‖n−n^T‖²/‖n^T‖² + (1 − cos(cls, cls^T)) | geometry preservation: teacher = adapters off / frozen copy |
| L_loc | mean l² | the spatial field is a perturbation |
| L_pts (T4) | (1/N) Σ ‖s·p_i + τ·e_z − P_i‖ / z_i, P_i = z_i·(uv_i/f_true, 1) | **camera-aware**: GT intrinsics enter the loss; (s, τ) per-view closed-form scale/z-shift, no gradient (MoGe's affine-invariant point loss) |
| L_cons (T4) | (1/M) Σ \|log D_crop(u) − log D_full(u)\| at identical physical pixels of an original and a random crop (same camera centre, different intrinsics) | valid cross-view consistency (pose-free) |
| L_cam (T5) | \|log f̂ − log f_true\| | joint camera supervision (auxiliary head; never used for depth) |

Total: L = L_metric + 0.5 L_rel + 0.1 L_loc + 1.0 L_distill [+ 1.0 L_pts + 0.5 L_cons] [+ 0.5 L_cam]. **Family-centred supervision (`o` arms)** replaces log D_i by log D_i + b_f in L_metric only, with b_f the fit-family mean of the oracle log-scale of T0 (constants computed from the *fit* families; deployment uses no b_f), i.e. the decoder is trained on within-family deviations only (a fixed-effects design; theory review §6E).

Established formulations these follow (not claimed as novel): scale-invariant log loss (Eigen 2014), MoGe's affine-invariant point-map loss with a closed-form scale/shift, canonical-camera/known-focal thinking of Metric3D (the K regime and L_cons), UniDepthV2's explicit camera pathway (L_pts, L_cam, here weaker: supervision only), LoRA (Hu 2021), feature distillation for catastrophic-forgetting control. The idea tested — adapting *spatial* representations so the metric channel reads dense features instead of one token — is the premise of those methods, not a new claim.

### 2.4 Optimisation (declared before running; not tuned)
AdamW (wd 0.01); lr 1e-3 (decoder/adapters), 3e-4 (LoRA), 2e-5 (unfrozen blocks); 10-step warm-up then cosine to 10 %; grad-clip 1.0; **8 views per optimizer step** (4 original+crop pairs for L_cons arms: the same number of forward passes); family-balanced → group-balanced → uniform view sampling; fp32 on MPS; activation checkpointing in arms with point-map gradients. One optimizer step = 8 images processed (T4: 4 pairs = 8 images). A 150-step run therefore processes 1,200 images (≈ one epoch of a ~1,250-view fit set).
