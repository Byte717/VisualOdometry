# Literature and implementation review (research_reset, 2026-12-18)

**Source levels.** **[P]** read this session from the primary paper (arXiv HTML) or the official code; **[P-abs]** primary abstract read this session; **[P-tab]** number taken from a primary comparison table read this session (MoGe-2 Tables A.1, A.2, B.3; FoundationGeo Tables 4–6); **[K]** recalled from the primary paper without re-reading it this session (treat as needing re-verification before citing); **[Proj]** verified project measurement. Nothing here is from AI-generated summaries; two web search snippets were used only to locate primary sources.

The pinned MoGe-2 source (`DepthModelMax_Research/campaigns/v5_macos_20261216/third_party/moge_pinned/moge`) was read directly: `model/v2.py`, `model/modules/dinov2_encoder.py`, `model/modules/conv_stack.py`, `train/losses.py`, `train/train_moge12.py` **[P, code]**.

## 1. Model-by-model review

### 1.1 MoGe (CVPR 2025, arXiv 2410.19115) and MoGe-2 (arXiv 2507.02546) — the base family
- **Architecture [P, code].** DINOv2 ViT encoder (patch 14). Intermediate layers (ViT-B: blocks 5, 11; ViT-L: 5, 11, 17, 23) are each projected by a 1×1 conv to `dim_out` (768 / 1024) and **summed** into one feature map at 1/14 resolution — there are no multi-resolution skips. Normalised view-plane UV coordinates are concatenated at 5 levels. A convolutional `ConvStack` neck (ViT-L widths 1024→256→128→64→32, transposed-conv upsampling ×2 per level; normalisation layers removed in MoGe-2) feeds conv heads for the affine-invariant point map (`exp` remap of z), the validity mask, and surface normals. Measured here: ViT-B model 104.7 M parameters, ViT-L 330.9 M **[Proj]**.
- **Representation.** Affine-invariant point map P (scale and z-shift unknown). Depth and focal are recovered at inference by a focal/shift solver; known focal → shift-only solve.
- **Metric scale (MoGe-2).** `log s = MLP(CLS)` (3-layer MLP, hidden = width, CLS token of the last selected ViT layer); metric depth D = s·(z + t). Training target for s is the scale of the online (ROE) alignment between the *predicted* relative map and GT, **detached**; loss = MSE in log space (`metric_scale_loss`) **[P, code]**. Ablation (ViT-B, 100k it.): decoupled CLS-MLP beats a decoupled conv head (metric-depth error 16.5 vs 17.7) and entangled SI-log/shift-invariant designs **[P-tab]**.
- **Losses.** Global affine-invariant point loss with ROE alignment, multi-scale local affine-invariant loss, normal loss, mask loss, metric scale loss; MoGe-2 adds real-data refinement (mismatch filtering + edge-preserving completion with a synthetic-trained model) **[P]**.
- **Training [P].** 24 datasets (16 synthetic, 3 LiDAR, 5 SfM; weights in Table A.1), ~8.9 M frames, MoGe sampling weights and cropping/augmentation. Encoder lr 1e-5, neck/heads 1e-4, halved every 25k steps; 120k iterations, **32 A100 × 120 h**; ablations ViT-B for 100k iterations.
- **Runtime [P-tab, A100].** 326 M params; 1200 tokens: 29 ms FP16 / 82 ms FP32, 0.96 GB.
- **Evaluation sets [P].** NYUv2, KITTI, ETH3D, iBims-1, GSO, Sintel, DDAD, DIODE, Spring, HAMMER.
- **Limitations acknowledged.** Fine structures; out-of-distribution scale (from the paper's limitations and DIMED).

### 1.2 FoundationGeo (ECCV 2026, arXiv 2607.11588) [P]
- **Architecture.** DINOv3-initialised ViT-L + lightweight MoGe-style upsampling CNN decoder; multi-scale encoder features fused by **element-wise summation**. Stage 1: affine-invariant relative point map + mask (global alignment, multi-scale local, normal, edge and mask losses). Stage 2: a **ray-direction correction field** (bounded tangent-plane rotation, range preserved) and a **pixel-wise scale field** ŝ_i predicted from shared point-map features; metric point p̃_i = p̂′_i · ŝ_i; coupled metric L1 weighted by 1/z plus field-specific losses (γ_s, γ_r, γ_Δ = 0.2, 0.1, 0.05).
- **Training.** 19 datasets, 10.2 M frames; filtering (blur/exposure, overhead views, physical depth ranges); 55k (stage 1) + 20k (stage 2) iterations on **32 H20**; stage 1 lr encoder 1e-5 / decoder 1e-4 halved every 20k; stage 2 lr 1e-6 / 1e-5; augmentations colour jitter, blur, JPEG, random crop. 23,700 Blender renders with diverse focal lengths ("FGD").
- **Evidence.** 7-benchmark mean AbsRel 14.8 vs MoGe-2 15.7; controlled ablations at **5 % stratified subsets, ViT-L, 8×H20, 40k iterations**: single-stage 22.4; two-stage 19.6; + global scale 20.1; + spatial fields 19.3; + field losses 18.8. Full data: MoGe-2 + FGD 15.1; without FGD 15.0; fixed-focal FGD 15.3.
- **Key finding.** Benchmarks whose focal lengths fall outside the training distribution (DDAD, ETH3D, HAMMER, DIODE; ~1000–1373 px) degrade; focal-diverse rendered data repairs part of it.
- **Acknowledged limitations.** Camera models beyond focal; limited capacity of lightweight calibration fields; future work explicitly lists "hierarchical spatial fields, uncertainty-aware calibration, or **stronger coupling between global camera cues and local geometric refinement**".
- **Licence.** MIT (project record). Training code availability: not verified this session.

### 1.3 MetricAnything (ECCV 2026, arXiv 2601.22054) [P]
- Aggregates ≈ 20 M image–depth pairs from reconstructed and captured sources (10,000+ camera models) as metric z-depth + validity masks; trains a **sparse-metric-prompt teacher**, then distils prompt-free students from dense teacher pseudo-labels.
- Students: (1) DINOv3 ViT-H+/16 + DPT head from scratch, 144 H200 × 200k steps; (2) **fine-tuned from MoGe-2**, 80 H200 × 10k steps (lr 2.5e-6 backbone / 2.5e-5 head); inputs 1536×1536.
- Student design: a **distance-balanced inverse-depth loss** D_log = 1 − ln(x)/ln(C) and an **"inverse skip-connection" DPT**: deep ViT features injected near the output, shallow features into early decoder layers; ablation (Table 12) favours it under pseudo-label supervision but not under noisy real labels.
- Reports the first clear metric-depth data-scaling trend.

### 1.4 Depth Anything 3 (arXiv 2511.10647) [P]
- Plain DINO transformer, depth-ray target, any-view geometry; teacher trained on synthetic data produces pseudo-depth for real data, **aligned to the sparse/noisy GT** by robust scale/shift.
- **DA3-Metric**: trained on 14 datasets including **Taskonomy, DDAD, Argoverse, Waymo, ScanNet++, ARKitScenes**, … ; base resolution 504, varied aspect ratios, AdamW lr 5e-6 / 5e-5, batch 64, 160k iterations; canonical focal f_c = 300 (metric depth = canonical depth × f / 300, i.e. needs intrinsics); 80 % aligned teacher labels / 20 % original GT.
- **Audit consequence:** DA3-Metric results on DDAD are not zero-shot at the dataset level.

### 1.5 Depth Anything V2 (NeurIPS 2024, arXiv 2406.09414) [P-abs; details K]
- Synthetic-only labelled data for a ViT-G teacher (595 k images), 62 M pseudo-labelled real images for students (25 M–1.3 B parameters), DPT decoder on DINOv2; relative (affine-invariant inverse depth) output; metric variants fine-tuned separately for indoor (Hypersim) and outdoor (Virtual KITTI 2) [K]. 335 M params at 518² [P-tab].

### 1.6 Metric3D v2 (TPAMI 2024, arXiv 2404.15506) [P-abs; details K]
- **Canonical camera space transformation**: images/labels are mapped to a canonical focal so metric depth becomes focal-independent (requires intrinsics); joint depth–normal optimisation; DINOv2-reg ViT backbone with an iterative (ConvGRU) refinement decoder [K]; 16 M training frames [P-tab]; 412 M params at 1064×616 [P-tab].
- **Audit:** its training mixture includes driving datasets such as DDAD [K — verify before citing].

### 1.7 UniDepth (CVPR 2024, 2403.18913) and UniDepthV2 (2502.20110) [P-abs; details K]
- Self-promptable **camera module** predicting a dense ray representation that conditions depth features (cross-attention); **pseudo-spherical output** (azimuth, elevation, log-depth) disentangling camera from depth; **geometric invariance loss** making camera-prompted depth features invariant across geometric augmentations of the same image (the closest published relative of a zoom-consistency objective). V2 adds an uncertainty output, edge-guided loss and simplifications [K]; 16 M training frames, 354 M params [P-tab].

### 1.8 Depth Pro (ICLR 2025, 2410.02073) and Depth Pro 2 (2611.26603) [P-abs; details K]
- Multi-scale ViT: a shared patch encoder applied to overlapping patches at several scales plus a global image encoder, fused in a DPT-like decoder; focal-length estimation head; inverse-depth output; boundary-accuracy metrics; 504 M params, 1536² (20,160 tokens) [P-tab].
- Depth Pro 2: images + video clips (1–32 frames), multi-view self-consistency with ground-truth poses (project record [R]); S/B/L/H sizes, DINOv3 backbone, separate 23.5 M focal estimator (project record [R]).

### 1.9 MoGe-3 (arXiv 2607.17967) [P-abs]
- Lifts a coarse point map to a sparse voxel shell and refines it with sparse 3D convolutions (Self-guided Sparse Refinement) for thin structures; needs FlexGEMM/Triton (macOS unsupported, project record).

### 1.10 Backbones: DINOv2 (2304.07193) and DINOv3 (2508.10104) [P-abs; details K]
- DINOv2: self-distilled ViTs (patch 14; ViT-L 304 M), standard initialisation of MoGe/MoGe-2/UniDepth/Metric3Dv2/DA2.
- DINOv3: scaled SSL (7B teacher), **Gram anchoring** to stop dense-feature degradation in long schedules, distilled ViT-S…H+ (patch 16, RoPE); used by FoundationGeo, MetricAnything, Depth Pro 2.

### 1.11 Classical metric heads: AdaBins (CVPR 2021, 2011.14141) and ZoeDepth (2302.12288) [P-abs; details K]
- AdaBins: a mini-ViT on decoder features predicts **per-image adaptive bin centres**; depth = Σ_k softmax-probability_k × centre_k — a genuine per-pixel *probability distribution* over depth bins (relevant to the project's original distance-conditioned idea, which used *compatibility scores*, not probabilities).
- ZoeDepth: relative pretraining (MiDaS, 12 datasets) + **metric bins module** with attractor layers; domain-specific heads selected by a latent router (NYU / KITTI).

### 1.12 Recent related work located this session [P-abs or search snippet]
- **DIMED** (2611.20518): 12 models, 7 benchmarks; 79.3 % of bad-image failures are scale-only and shared across models.
- **EpiDistill** (2607.15600): distils epipolar attention of rectified-stereo tokens into a single-view model to improve metric scale (ETH3D, DIODE).
- **PxDepth** (2608.16984): separates global context (large-patch ViT) from a pixel-space predictor with context-modulated pixel transformer blocks.
- **UniScale** (2602.23224): modular metric-scale head over image, camera and aggregated patch tokens of VGGT (multi-view).
- **X-Lens** (2607.12993): DINOv2 + DPT + scale-regression MLP; learnable calibration tokens; Jacobian-based distortion bias in attention.
- **MAGE** (2612.17342, project record): VLM-sourced "accidental rulers", a global scale branch on MoGe-3 (reported −24.2 % vs MoGe-2).
- **Distill Any Depth** (2502.19204): cross-context distillation, multi-teacher (assistant) guidance for relative depth.

## 2. Comparison matrix

| Model | Encoder / init | Patch / tokens | Feature fusion | Decoder | Output repr. | Camera handling | Scale prediction | Normals | Uncertainty | Params | Train data | Metric needs K? |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MoGe-2 L | DINOv2 ViT-L | 14 / 1200–3600 | 4 layers, 1×1 proj, **sum** | Conv upsampler + UV | affine point map + global s | focal/shift solver; optional fov | **MLP(CLS)**, target = alignment scale | head | mask only | 326 M | 24 sets, 8.9 M | no |
| FoundationGeo | DINOv3 ViT-L | 16 | multi-layer **sum** | MoGe-style CNN | affine point map → **pixel scale field + ray correction** | data-driven focal coverage | dense field | derived | mask | ~314 M (project) | 19 sets, 10.2 M + 23.7 k renders | no |
| MetricAnything student | DINOv3 ViT-H+/16 or MoGe-2 init | 16, 1536² | DPT, **inverted skips** | DPT | metric depth (distance-balanced inverse-log loss) | — | dense | — | — | 326 M (MoGe-2 init) | ~20 M pseudo-labels | no |
| DA3-Metric L | DINO ViT | 14, base 504 | dual-DPT | DPT | canonical depth ×f/300 | **needs K** | dense | — | conf. | ~0.35 B | 14 sets incl. DDAD | yes |
| DA V2 (metric) | DINOv2 | 14, 518² | DPT (4 layers) | DPT | inverse depth / metric fine-tune | none | dense | — | — | 335 M | 595 k synth + 62 M pseudo | no |
| Metric3D v2 L | DINOv2-reg | 14, 1064×616 | DPT + ConvGRU | iterative | canonical-camera depth | **canonical transform (needs K)** | dense | joint | — | 412 M | 16 M | yes (or default) |
| UniDepthV2 L | DINOv2 | 14 | camera-conditioned attention | transformer decoder | pseudo-spherical rays + log-depth | **self-prompting camera module** | dense | — | yes | 354 M | 16 M | no |
| Depth Pro | DINOv2 patch + image encoders | multi-scale, 1536² | multi-scale ViT | DPT-like | inverse depth | **focal head** | dense | — | — | 504 M | ~6 M | no |
| ZoeDepth | MiDaS BEiT-L | 16 | DPT | DPT + metric bins | bin mixture | none | bins per domain | — | — | ~345 M | 12 rel + 2 metric | no |
| AdaBins | EfficientNet | — | U-Net | mini-ViT | adaptive bins (prob.) | none | per-image bins | — | implicit | 78 M | NYU or KITTI | no |

Parameter counts and resolutions for DA V2, Metric3D v2, UniDepth V2, Depth Pro, MoGe and MoGe-2 are from MoGe-2 Table B.3 **[P-tab]**; others from the project records or [K].

## 3. Which components demonstrably contribute (published controlled evidence only)
| Component | Evidence | Size of effect |
|---|---|---|
| Decoupled global scale from CLS (vs conv head) | MoGe-2 ablation, ViT-B | metric depth error 17.7 → 16.5 |
| Spatial scale field (vs global scale) | FoundationGeo Table 4, 5 % subsets | 20.1 → 19.3 (→ 18.8 with field losses) |
| Two-stage relative→metric training | FoundationGeo Table 4 | 22.4 → 19.6 |
| Focal-diverse rendered data | FoundationGeo Table 5 | DIODE δ1 55.2 → 69.7; avg AbsRel 15.0 → 14.8 |
| Inverted skip connections (pseudo-label regime) | MetricAnything Table 12 | dataset-dependent |
| Real-data refinement | MoGe-2 Table 4 | sharper details at equal accuracy |
| Data scale and camera diversity | MetricAnything scaling curves | monotone gains 2 M → 20 M |

## 4. Ideas that can be combined without full foundation pretraining
1. Insert identity-preserving modules into a pretrained MoGe-family model and train with the published recipe at reduced data fraction (FoundationGeo's 5 % stratified-subset protocol is an established, affordable ablation regime).
2. Replace or augment the CLS-only scale readout with a readout that sees dense patch evidence (UniScale-style, single-view).
3. Spatial scale fields (FoundationGeo) with explicit identifiability constraints (zero-mean regional component).
4. Camera/zoom consistency as a training objective (UniDepth-style invariance at the output rather than the feature level) on unlabeled crops.
5. Focal-diverse data (FoundationGeo FGD) as a fixed part of the data recipe rather than a variable.

## 5. Novelty classification
| Idea | Classification |
|---|---|
| Dense-evidence (patch-token) scale head for a single-view model | **Published in variants** (UniScale multi-view; MAGE global branch; ZoeDepth/AdaBins global bins). Engineering adaptation for MoGe-2 |
| Two-way global-token ↔ patch exchange between encoder and decoder (SAM-style) | **Straightforward engineering adaptation**; the ViT encoder already mixes all tokens globally. Novelty low unless tied to a measured failure mechanism |
| Pixel-wise scale field | **Published** (FoundationGeo) |
| Zero-mean bounded regional field (identifiable hierarchy global + regional) | **Novelty uncertain** (small variation of FoundationGeo; identifiability constraint not found in the sources read) |
| Zoom/crop-consistency of *metric* output under unknown intrinsics, label-free | **Partially published** (UniDepth geometric invariance on features; self-supervised multi-resolution consistency, e.g. RA-Depth [K]); application to MoGe-2's decoupled scale/shift pathway with a measured failure is a **potentially novel empirical contribution** |
| Multi-teacher property-specific distillation | **Published in variants** (Distill Any Depth, MetricAnything, DA3, RADIO-style agglomeration [K]) |
| Cross-view consensus scale labels | Close prior work (Scale4D, StableDepth, Depth Pro 2); tested in V6 E0: inconclusive |

No claim of "never attempted" is made; the search covered the primary papers listed and two targeted web searches.
