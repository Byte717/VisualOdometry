# Architecture investigation (session 2): implementation-level review and prototypes

Sources: code read this session — MoGe-2 (pinned `moge/model/v2.py`, `modules/*`), FoundationGeo @ 66cf2588 (`foundationgeo/model/v1.py`), Depth Anything 3 @ 3d835ec (`model/da3.py`, `model/dpt.py`, `configs/da3metric-large.yaml`, `utils/io/input_processor.py`, `utils/alignment.py`), UniDepthV2 (`unidepth/models/unidepthv2/decoder.py`, main branch), Depth Pro (`src/depth_pro/network/encoder.py`), Metric3D (`mono/model/decode_heads/RAFTDepthNormalDPTDecoder5.py`); MetricAnything from the paper (§3.3, §5.2) only.

## 1. What each model actually does (tensor level)
| Model | Encoder → decoder interface | Decoder | Geometry output | Camera handling | Metric scale | Normals | Uncertainty |
|---|---|---|---|---|---|---|---|
| MoGe-2 | 2 (B) / 4 (L) ViT layers, each 1×1-projected to 768/1024 and **summed** into one 1/14 map; CLS separately | conv stack, ×2 upsampling ×4 (transposed conv), UV channels concatenated at every level, **no skips** | affine point map (exp-remapped z), mask | none explicit; focal recovered from the point map by a solver | `exp(MLP(CLS))`, target = detached alignment scale | separate conv head (loss only) | mask only |
| FoundationGeo | 4 DINOv3 layers (4, 11, 17, 23) projected and **summed** at 1/16 | MoGe-v1-style: 3 upsampling stages + bilinear to full res; shared trunk; output blocks for points, mask, log-scale field, ray delta | ray-corrected affine point map; **per-pixel scale field** | none explicit (focal-diverse data) | exp(per-pixel field) | from points | mask |
| DA3-Metric | 4 DINOv2 layers (4, 11, 17, 23) **reassembled at 4 resolutions** (DPT, channels 256/512/1024/1024) | DPT fusion (RefineNet blocks) | canonical depth + sky | **needs K**: D = d · f_proc / 300 | explicit via focal | — | — |
| UniDepthV2 | multi-level features + CLS tokens | camera head predicts fx, fy (exp) → dense rays → polar/azimuth Fourier embedding → **per-level camera prompting** of depth features | log-depth + confidence | **self-prompted camera module** | implicit in log-depth | — | **confidence** |
| Depth Pro | shared ViT on **overlapping patches at 3 image scales** (1×, 0.5×, 0.25×) + global image encoder; hooked intermediate blocks reassembled with transposed convs | DPT-like multi-resolution fusion | inverse depth | separate focal (FoV) estimator | via focal | — | — |
| Metric3D v2 | DINOv2-reg + DPT-like | **RAFT-style ConvGRU iterative refinement at 1/8–1/32 updating depth and normal jointly** | depth + normal (+ uncertainty for normal sampling) | canonical camera transform (needs K) | via canonical camera | **joint, iterative** | normal uncertainty |
| MetricAnything student | DPT with **inverted skips** (deep layers near the output) | DPT | metric depth with a distance-balanced log loss | — | dense | — | — |

## 2. Observations that define candidate directions
1. **Interface bottleneck (MoGe family).** MoGe-2 and FoundationGeo collapse all tapped layers into one low-resolution sum; DPT-family models give each layer its own resolution and fusion step. Whether the sum discards usable geometry is measurable (E021).
2. **Unused geometric output (MoGe-2).** MoGe-2 trains a normal head but its point map never sees it; Metric3Dv2 and IronDepth-style models propagate depth through predicted normals. Whether the normal head knows more than the point map is measurable (E022).
3. **Camera handling is implicit in the MoGe family** (E020: 1.5× zoom changes metric depth by 0.10–0.15 log without intrinsics); DA3/Metric3D make the scale an explicit function of the focal; UniDepthV2 conditions features on predicted rays. This is a representation choice (§4, P3).
4. **Uncertainty** is first-class in UniDepthV2 (confidence) and Metric3Dv2; MoGe-2 has only a validity mask. V6 showed distributions do not improve point decisions; not pursued for accuracy.

## 3. Candidates (precise change, mechanism, prior work, overhead, compatibility, controls, local testability)
See §5 for the measured evidence.

**P1 — Layer-separated multi-resolution fusion** (`models/modules.py::LayerFusion`, variant `lsf`).
- Change: keep MoGe-2's summed path; add, for four evenly spaced layers (ViT-B {2→level 2, 5→level 1, 8→level 0}; ViT-L {5, 11, 17}), a 1×1 projection, transposed-conv upsampling to the target neck level, 3×3 conv, and a zero-initialised 1×1 output added to that level's input (`moge_adapter.neck_forward`).
- Mechanism: the neck can use early-layer (local, edge-level) information at fine levels without it being entangled in a single 1/14 sum.
- Prior work: DPT reassemble/fusion (Ranftl et al. 2021); DA2/DA3; MetricAnything's inverted assignment (deep→fine) is a competing hypothesis — the assignment direction is itself an ablation.
- Overhead: 1.21 M parameters on ViT-B (1.2 % of 104.7 M), 1.35 M on ViT-L (0.4 % of 330.9 M); latency not measured for this module (comparable modules ≤ 1 %, E011).
- Compatibility: exact identity at initialisation with the real checkpoint (test).
- Control: `lsf_ctrl` — identical architecture and parameter count fed the already-available summed map (no new information).
- Local: correctness, gradients, identity (done); information content via E021. Accuracy needs Stage 2.

**P2 — Normal-guided geometric refinement** (`NormalRefine`, variant `ngr`).
- Change: after the heads, solve focal/shift (detached), then iterate z'(p) = z(p) + g(p)[Σ_q w_pq (n_q·z_q r_q)/(n_q·r_p) − z(p)] over 8-neighbours with learned weights (uniform at init) and a learned gate (zero at init); points rescaled along their rays.
- Mechanism: transfers the normal head's local geometry into the point map; planes become self-consistent; edge-aware weights avoid smoothing across discontinuities.
- Prior work: IronDepth (Bae et al., BMVC 2022) depth propagation with normals; Metric3Dv2 joint depth–normal ConvGRU; GeoNet (2018); NDDepth (ICCV 2023); P3Depth (CVPR 2022).
- Overhead: 2,844 parameters (both sizes); a few 3×3 neighbourhood operations per iteration at full resolution (latency not measured).
- Compatibility: identity at init (test, tolerance 1e-6); exact plane is a fixed point and a perturbed plane is denoised (test).
- Control: gate fixed at 0 (same compute, no refinement); B1.
- Local: E022 measures whether the normal head carries extra geometry and whether training-free propagation helps.

**P3 — Explicit camera-aware metric scale (representation change).**
- Change: make the scale pathway an explicit function of the model's own focal estimate, log s = log(f̂/f_c) + h(CLS), as DA3/Metric3D do with the true focal, optionally conditioning the decoder on Fourier-encoded rays (UniDepthV2).
- Mechanism: zoom changes f̂ and therefore s by construction; the network only has to learn h.
- Problem found: in MoGe-2 the relative map already responds to zoom (ΔZ ≈ +0.05…+0.14) and the CLS head partly compensates (ΔS ≈ −0.12, E020); adding log f̂ to a pretrained head double-counts the zoom unless both pathways are retrained. It is not identity-preserving and is closer to retraining than to a module.
- Status: documented, **not prototyped**; tested only indirectly through DA3 in E020.

**E — Zoom-consistency objective** (session 1; objective, not architecture). Retained as a training-signal option; requires encoder adaptation (E014).

**Rejected this session without prototyping:** another attention/global-token module (session 1 GLX evidence; ViT already global); distributional depth heads (no decision gain in V6; AdaBins-style bins are an output parameterisation, not information); Depth-Pro-style multi-scale patch encoder (requires retraining the encoder on patches — not a fine-tuning-scale change).

## 5. Measured evidence for the prototypes (preregistered E021/E022; frozen models; exposed 191-image cohort; no training)

**E021 — does MoGe-2's layer sum discard geometry?** (ViT-B, 60,924 token cells, 49,886 with GT normals; ridge probes, scene-held-out 5-fold)

| Features | Dims | R² relative log-depth | Normal error (mean °) | Discontinuity AUC |
|---|---|---|---|---|
| **sum (MoGe-2 neck input)** | 768 | **0.878** | **14.6** | **0.932** |
| layer 11 only | 768 | 0.864 | 16.2 | 0.913 |
| layers 5 + 11 (tapped, separate) | 1,536 | 0.866 | 16.1 | 0.921 |
| layers 2, 5, 8, 11 (separate) | 3,072 | 0.864 | 16.3 | 0.923 |
| random 768-d projection of the 4 layers | 768 | 0.848 | 16.3 | 0.921 |

Result: the summed, learned projection is the *best* linear representation on every target; separate or additional layers add no linearly decodable geometry (gain −0.014 R², −1.7°). Rule (≥ 0.05 R² or ≥ 1°) **not met → P1 not supported**. Caveat: linear probes bound linear information at token resolution; they cannot exclude a gain that a nonlinear decoder would extract at finer resolution, but they remove the main motivation.

**E022 — does the normal head know more than the point map, and does propagation transfer it?** (ViT-L, 151 dense-GT images, U, 1,800 tokens)

| Quantity | Mean | NYU | DIODE-in | DIODE-out | ETH3D |
|---|---|---|---|---|---|
| normal-head error (°) | **17.4** | 31.9 | 8.7 | 13.1 | 15.7 |
| point-map normal error (°) | 20.4 | 33.0 | 11.3 | 18.8 | 18.1 |
| after training-free propagation (°) | 20.5 | 33.1 | 11.6 | 19.0 | 17.8 |
| oracle-scalar (shape) AbsRel before → after | 0.0438 → 0.0451 | 0.0369 → 0.0369 | 0.0381 → 0.0381 | 0.0645 → 0.0687 | 0.0335 → 0.0342 |

Result: the normal head is 3.0° better than the point map (criterion 1 met, barely), but fixed-weight propagation does not transfer it (−0.1°) and slightly harms shape (+2.9 %). Rule **not met → P2 not supported** in its training-free form. Unexplored: learned weights (IronDepth-style) — would need Stage 2 training, without a mechanistic signal to justify it. NYU errors (~32°) reflect noisy finite-difference normals of the NYU GT in this cohort, not the models.

**P3 — explicit camera-aware scale (diagnostic, existing E020 records, U regime).** Adding α·log(f̂/f_ref) to the log-scale, with α fitted on 1.5× zooms and tested on 1.25× and 2×: |Δ| 0.105 → 0.103 (ViT-L), 0.126 → 0.121 (ViT-B), 0.107 → 0.106 (MetricAnything), 0.149 → 0.144 (FoundationGeo); native-view scale error unchanged (0.127 → 0.128 ViT-L). The model's own focal change does not carry the correction (`experiments/E020_camera_consistency/p3_coupling_check.txt`). **Not supported.**

**Camera-module transplant (UniDepthV2-style ray prompting) — evidence from E020.** UniDepthV2, whose decoder is conditioned on predicted rays, is the *least* zoom-consistent model audited (U |Δ| 0.218 at 1.5×; focal follows only 37 % of the zoom). Transplanting its camera module into MoGe-2 is therefore **not supported** as a fix for camera inconsistency.

## 6. Conclusions
| Candidate | Local evidence | Verdict for realistic-scale testing |
|---|---|---|
| P1 layer-separated fusion | E021: sum is the best linear representation (−0.014 R², −1.7°) | **No** (motivation removed) |
| P2 normal-guided refinement | E022: head +3.0° better, training-free propagation −0.1°, shape +2.9 % | **No** (learned variant possible but unmotivated) |
| P3 camera-coupled scale | coupling check: ≤ 0.015 |Δ| reduction | **No** |
| Camera-module transplant (UniDepthV2) | UniDepthV2 least consistent | **No** |
| GLX, regional field, multi-teacher distillation (session 1) | worse than plain fine-tuning / published / shared errors | **No** |
| Zoom-consistency objective (training signal, architecture unchanged) | target confirmed across 5 checkpoints (E020 gate met); optimisable when the encoder adapts (E014); local accuracy cost; partly ambiguity-limited (E020 §4) | **Only as a small, gated Stage-2 test** (STAGED_PILOT.md) |

The implementation-level investigation found **no architectural bottleneck with evidence** in the MoGe-family decoder (information is not lost at the layer sum; the normal head's extra knowledge is not cheaply transferable; camera modules do not solve camera inconsistency). The measured failures are dominated by (i) per-image scale errors shared across all families (session 1) and (ii) a focal/scale ambiguity under unknown intrinsics that known intrinsics remove. Both point to **data, supervision and optional camera metadata**, not to new decoder modules.
