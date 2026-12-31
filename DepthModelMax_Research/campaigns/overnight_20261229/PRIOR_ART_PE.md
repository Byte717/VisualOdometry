# Prior art: camera-aware positional encodings inside ViT attention

Read-only literature review, written 2026-12-31. Sources are public arXiv abstract/HTML pages and public GitHub files fetched on that date. "Verified" means read on the page or source file during this review. "Not verified" means not read here. Nothing in this file was run.

## 1. RoFormer (arXiv:2104.09864, Su et al.)

- **What it does:** RoPE encodes absolute position by rotating query and key vectors, so the q·k product depends only on the relative position. For a token at position m, each 2-D feature pair i is rotated by the angle m·θ_i. The standard schedule is θ_i = 10000^(-2i/d). This schedule was confirmed only as restated in RoPE-ViT's Eq. 9; RoFormer's own text was not read here. The abstract also says RoPE works with linear self-attention.
- **Code:** The arXiv page links to the Hugging Face Transformers RoFormer documentation. The exact implementing file was not opened (not verified).
- **Dense prediction:** None. RoFormer is a language model.

## 2. RoPE-ViT (arXiv:2403.13298, Heo et al., ECCV 2024)

- **RoPE-Axial:** The x pairs rotate by θ_t·p^x and the y pairs by θ_t·p^y, where p are integer patch indices. The frequencies are θ_t = 100^(-t/(d_head/4)). The paper notes that vision works better with a smaller base than language (100 instead of 10000).
- **RoPE-Mixed:** The rotation angle is θ^x_t·p^x + θ^y_t·p^y. The frequency pairs are learnable, separate per head and per layer, and add about 0.01% to ViT-B's parameter count. The paper argues that axial RoPE cannot represent diagonal directions.
- **Code:** github.com/naver-ai/rope-vit. File `self-attn/rope_self_attn.py` contains:
  - `compute_axial_cis`, whose default argument is theta=100. However, `RoPEAttention` passes `rope_theta`, which defaults to 10.0.
  - `init_2d_freqs`, which defaults to theta=10 and draws a random rotation per head.
  - `compute_mixed_cis` and `apply_rotary_emb`.
- **CLS handling (from the code):** The grid side is computed as `sqrt(N-1)`. Only `q[:, :, 1:]` and `k[:, :, 1:]` are rotated, and the CLS token is concatenated back unrotated.
- **How it reaches dense tasks:** This is **not a retrofit**. The ViTs were trained from scratch on ImageNet-1k with RoPE: DeiT-III, 400 epochs, with the absolute position embedding (APE) removed by default. Those backbones were then used for detection and segmentation. The paper does not fine-tune RoPE into an existing APE checkpoint (verified for the text read).
- **Dense results:**

  | Task and setup | APE | RoPE-Axial | RoPE-Mixed | RoPE-Mixed + APE |
  |---|---|---|---|---|
  | COCO box AP, DINO-ViTDet, ViT-B | 49.4 | 50.8 | 51.2 | 51.1 |
  | ADE20k mIoU, UperNet, ViT-B single-scale | 47.7 | 49.0 | 49.6 | 50.0 |
  | ADE20k mIoU, ViT-L single-scale | 50.8 | 51.8 | 51.5 | 52.0 |

- **Resolution results (ImageNet, trained at 224):**
  - ViT-S at 512: APE 75.4, Axial 76.1, Mixed 79.1.
  - ViT-S at 96: APE 35.4, Mixed 55.7, Mixed + APE 58.5.
  - Learnable axial frequencies reach 77.8 at 512. The authors attribute most of Mixed's gain to frequency mixing, not to learning the frequencies.
- **Pitfall:** RoPE alone is worse than APE + RoPE at low resolution, which suggests the absolute signal still matters. No depth results are reported.

## 3. DINOv3 (arXiv:2508.10104)

- **Paper statements:** DINOv3 replaces DINOv2's learned APE with RoPE. Each patch gets coordinates in a normalized [-1, 1] box. During training, the box is randomly scaled to [-s, s] with s in [0.5, 2] "to improve the robustness of the model to resolutions, scales and aspect ratios". Table 2 lists 4 registers for both DINOv2 and DINOv3, and a patch size of 16 for DINOv3 versus 14 for DINOv2. A high-resolution adaptation stage (global crops 512 and 768, 10k iterations) keeps Gram anchoring, which the authors found essential.
- **Code:** github.com/facebookresearch/dinov3, file `dinov3/layers/rope_position_encoding.py`, class `RopePositionEmbedding`. These details were verified in the code:
  - **Parameters:** `base=100` by default, or `min_period`/`max_period`. The periods are `base ** (2*arange(D_head//4)/(D_head//2))`, which gives D_head/4 periods per axis.
  - **Coordinates:** Pixel centres are divided by H and W separately (`normalize_coords="separate"`) and mapped to [-1, 1].
  - **Training augmentations:** `shift_coords`, `jitter_coords` (log-uniform per axis) and `rescale_coords` (one log-uniform factor shared by both axes). All three default to None in the module and in the `DinoVisionTransformer` constructor. Which values the released checkpoints were trained with was not verified.
  - **Angles:** `angles = 2*pi*coords/periods`, tiled to D_head; the function returns (sin, cos).
  - **Prefix handling:** In `dinov3/layers/attention.py`, `SelfAttention.apply_rope` computes `prefix = N - sin.shape[-2]`. The prefix tokens (CLS and storage/register) are passed through unrotated, and `rope_apply` applies `x*cos + rotate_half(x)*sin`.
- **Implication for DINOv2:** DINOv2's spatial information comes from a learned APE added once at the input. Adding RoPE to DINOv2 is therefore a retrofit, not something DINOv2 was trained with. No published DINOv2-to-RoPE retrofit with identity preservation was found (see section 8 for the related DINOv2-to-ALiBi retrofit). DINOv3 shows that its normalized-coordinate RoPE generalizes across resolutions, but only because it was trained from the start with RoPE and coordinate rescaling.

## 4. "What DINO saw" (arXiv:2603.16840, Pawlowsky et al., v1 March 2026, v3 November 2026)

**Found.** This paper is about ALiBi, not RoPE.

- **Problem:** Linear probes show that DINOv2 features carry positional bias (content-independent position artefacts). The bias appears across several objectives and positional encodings.
- **Retrofit method:** The authors fine-tune DINOv2-ViT-S/14 with 4 registers to use a 2D ALiBi bias instead of its learned APE:
  - "The learned PE was frozen and set to zero during finetuning."
  - The four most positional channels are zeroed during training.
  - The model is distilled toward the frozen original DINOv2 embeddings with a cosine similarity loss.
  - Data: COCO-Stuff (about 120k images) or an ImageNet subset of 25k images.
  - Schedule: 15 epochs at 224 (lr 1e-4, batch 256), then 5 epochs at 518 (lr 1e-5, batch 32), AdamW.
- **Bias form:** Negative Euclidean patch distance with wrap-around boundaries, normalized by the maximum distance. The paper's main choice is a constant slope m = 1 for every head. Learned per-head slopes "can lead to undesirable long-range positional biases" (Fig. S7).
- **Code:** github.com/tldr-group/dino-saw, file `dinosaw/alibi_logic.py`, functions `get_distance_matrix` and `get_alibi_slope`, classes `AlibiAttention` and `AlibiSelfAttention`. In this code, the CLS and register rows and columns of the bias matrix stay zero, so prefix tokens get no spatial bias (inferred from the code). The bias is passed as `attn_mask` to `F.scaled_dot_product_attention`, so a fused kernel is still used.
- **Results:** Frozen-feature linear-probe segmentation:

  | Model | VOC07 mIoU | ADE20k mIoU |
  |---|---|---|
  | DINOv2 | 0.680 | 0.240 |
  | ALiBi-Dv2 | 0.692 | 0.239 |

  The positional R² of the features drops strongly, for example from 0.83 to -0.23 on micrographs.
- **Pitfalls stated by the authors:** ALiBi-Dv2 "features degrade at high resolutions" (Supplement S5), unlike DINOv2 and DINOv3. Multiscale fine-tuning was important. Depth was **not evaluated**.
- **Relevance:** This is the only published replacement of DINOv2's APE with a relative bias found in this review. It needed full distillation, and it was destructive, not identity-preserving.

## 5. UniDAC (arXiv:2603.27105, Ganesan, Guo, Ren, Liu; CVPR 2026)

- **What it is:** A monocular metric depth model for perspective, fisheye and 360° cameras. It builds on Depth Any Camera (DAC, arXiv:2501.02464): input images are converted to equirectangular projection (ERP) using known intrinsics and DAC's lookup table.
- **Depth model:** Metric depth is split into relative depth and a spatially varying scale, produced by a "Depth-Guided Scale" module. The CLS token feeds an MLP for the shift.
- **RoPE-φ:** This is a camera-geometry RoPE inside the encoder, on ERP coordinates:
  - It is standard 2D RoPE with base 100 (ψ_k = 100^(-4k/d)), raised to a latitude-dependent power: R_φ[n] = R[n]^w(φ_n).
  - The weight is w(φ) = δ + (1-δ)·cos φ, which shrinks rotation near the poles to mimic geodesic distance. Setting δ = 1 recovers plain 2D RoPE.
  - The text is internally inconsistent on whether latitude is v/W or vπ/W.
- **Backbone:** ViT-L initialized from DINOv3, which already uses RoPE.
- **Ablation (ViT-B, zero-shot):**

  | Encoding | ScanNet++ AbsRel | KITTI-360 AbsRel |
  |---|---|---|
  | 2D RoPE | 0.177 | 0.254 |
  | RoPE-φ | 0.140 | 0.239 |

- **Intrinsics:** Main results use ground-truth intrinsics. With predicted intrinsics (AnyCalib), ScanNet++ AbsRel goes from 0.104 to 0.110 and KITTI-360 from 0.169 to 0.198.
- **DINOv2 versus DINOv3:** The authors state they do not change the DINO encoders' positional embedding scheme, and that DINOv3's RoPE suits large-FoV generalization better than DINOv2's APE. How RoPE-φ coexists with the DINOv2 variant is unclear in the text read (not verified).
- **Code:** No repository was given in the text read.

## 6. RayRoPE (arXiv:2601.15275, Wu, Jeon, Chang, Tuzel, Tulsiani)

- **Setting:** Multi-view attention.
- **Token position:** Each token is a ray segment from the camera centre c to the point at depth d along its ray. A per-layer linear layer predicts d and an uncertainty σ (both through exp), **without depth supervision**.
- **Rotation coordinates:** For each query camera P_i = K_i·T_i, every key ray is projected into the query frame, giving the 6-vector [c_x, c_y, c_z, u, v, 1/d']. RoPE rotations exp(i·ω_f·x_c) are applied per component with predefined frequencies (values not extracted).
- **Uncertainty:** Each component is treated as uniform on [x_min, x_max], so the encoding becomes the expected rotation (e^{iωx_max} - e^{iωx_min}) / (iω(x_max - x_min)). This reduces to ordinary RoPE when σ = 0.
- **What is rotated:** Queries are rotated by ρ(x_i)ᵀ, keys and values by ρ(x_j)⁻¹, and the output by ρ(x_i), in the GTA style. CLS handling is not discussed.
- **Results:**
  - Novel-view synthesis on RE10K: LPIPS 0.085 versus 0.112 for PRoPE.
  - Stereo depth (UniMatch, AbsRel), ScanNet unseen: 0.127 baseline, 0.101 with PRoPE, 0.095 with RayRoPE.
  - **No monocular depth evaluation.**
- **Overhead:** Relative to PRoPE, about 4% at training and 13% at inference.
- **Code:** github.com/Lucas-707/RayRoPE, file `pos_enc/rayrope.py`, class `RayRoPE_DotProductAttention`, plus `pos_enc/utils/rayrope_mha.py`.

## 7. Camera-aware attention and the closest prior art for monocular metric depth

### Multi-view camera-aware attention

- **PRoPE, "Cameras as Relative Positional Encoding"** (arXiv:2507.10496, Li, Yi, Liu, Gao, Ma, Kanazawa; NeurIPS 2025). Code: github.com/liruilong940607/prope; implementing file not opened.
  - **Formula:** Attention is D ⊚ Attn(Dᵀ⊚Q, D⁻¹⊚K, D⁻¹⊚V), with D_t = diag(I_{d/8} ⊗ P̃_i(t), RoPE_{d/4}(x_t), RoPE_{d/4}(y_t)). P̃ is the 4×4 lifted K·T. Half of the channels are projective and half are pixel RoPE.
  - **Key fact:** For two patches of the same image, the projective term "evaluates to identity", so single-view PRoPE "exactly falls back to RoPE". **In a monocular model, PRoPE carries no intrinsics.**
  - **Results:** With varying intrinsics on RE10K, PRoPE reaches 21.42 PSNR versus 15.77 for GTA. Stereo depth AbsRel on SUN3D improves from 0.131 to 0.117. The paper also pairs PRoPE with token-level "CamRay" features (PRoPE + CamRay 21.78 PSNR in its ablation).
- **GTA** (arXiv:2310.10375, Miyato, Jaeger, Welling, Geiger; ICLR 2024): Relative SE(3) transforms (plus SO(2) RoPE) applied to Q, K and V, for multi-view novel-view synthesis.
- **CaPE** (as described in the PRoPE paper): D_t = I_{d/4} ⊗ T_i applied to Q and K only. The CaPE paper itself was not read.
- **HRoPE** (arXiv:2610.28284) and **WorldRoPE** (arXiv:2610.16337, abstract only): Multi-view only.
- **MeRoPE** (arXiv:2609.01252) and **MemoryRoPE** (arXiv:2612.35659): Ray-direction RoPE for video generation. Seen in search results only; not read.

### Single-image or fisheye camera-geometry RoPE

- **FishRoPE** (arXiv:2604.10391, Ahuja et al., Qualcomm). The closest mechanism found.
  - **Per-patch angles:** Incidence angle θ = r_KB⁻¹(r), computed with 5 Newton steps from the Kannala-Brandt polynomial, and azimuth φ = atan2(v-c_y, u-c_x).
  - **Rotation:** The θ half of the channels rotates by θ·ω and the φ half by φ·ω, with ω_i = 10000^(-2i/(d/2)). It is applied to q and k in self-attention.
  - **Backbone:** **Frozen DINOv2 ViT-B/14 with LoRA** (rank 16 on q and v).
  - **What is unspecified:** Handling of the APE, the CLS token and any identity-preserving initialization.
  - **Tasks:** Fisheye detection and BEV segmentation only, **no depth**.
  - **Ablation (WoodScape mAP / SynWoodScapes mIoU):**

    | Position encoding | mAP | mIoU |
    |---|---|---|
    | Learned APE | 51.8 | 59.2 |
    | 2D axial RoPE | 52.5 | 61.4 |
    | FishRoPE | 54.2 | 65.1 |

    There is no ray-feature-conditioning control.
  - **Code:** No URL found.
- **X-Lens** (arXiv:2607.12993). Metric depth from **multiple** calibrated fisheye and pinhole views.
  - Uses a FishRoPE-based rotary embedding on per-patch rays r on the unit sphere, with logits qᵢᵀ R_{rⱼ-rᵢ} kⱼ, on a compact DINOv2 backbone.
  - No ablation of the rotary embedding was found in the text read.
  - Code: github.com/zhouhengamerica/XLens (not opened).
- **RayTun3R** (arXiv:2607.02711): Learns residual corrections to the absolute and rotary encodings of frozen 3D foundation models (10,752 parameters) for fisheye online adaptation. It "remains competitive on depth accuracy"; no numbers were extracted.

### Monocular metric depth models (camera information outside encoder attention)

- **UniDepth / UniDepthV2** (arXiv:2502.20110; code github.com/lpiccinelli-eth/unidepth):
  - Rays K⁻¹[u,v,1] are converted to azimuth and elevation and sine-encoded (64 harmonics per dimension).
  - They are injected by **cross-attention into the decoder** at 4 feature levels, not into encoder attention.
  - Ablation (ViT-S, 100k steps), conditioning versus none: δ1 54.5 versus 49.3 (V2); 54.5 versus 50.1 (V1).
- **Metric3D** (arXiv:2307.10984): A "canonical camera space transformation" that resolves focal ambiguity, outside the network. Whether it rescales images or labels was not verified.
- **MoGe-2** (arXiv:2507.02546):
  - Metric scale comes from a two-layer MLP on the DINOv2 CLS token, with exp output.
  - Intrinsics are not an input; focal and shift are recovered by optimization from the point map.
  - It relies on interpolated DINOv2 APE, and the neck adds a UV positional encoding.
- **Depth Pro** (arXiv:2410.02073; code github.com/apple/ml-depth-pro): Predicts canonical inverse depth C, and metric depth is D = f_px / (w·C). A separate field-of-view head uses frozen depth features. Focal length is not an encoder input.
- **MapAnything** (arXiv:2509.13414, multi-view, also runs on single images):
  - Ray directions pass through a shallow convolutional encoder and are **summed** with DINOv2 patch features.
  - The authors state "we do not use Rotary Positional Embedding (RoPE)" and that "RoPE leads to unnecessary biases".
- **OmniPoint** (arXiv:2609.09394): A ray map encoded by a light convolutional encoder and fused with features, plus a learned "intrinsics present" token. Metric depth δ1 averaged over six benchmarks is 83.5 without intrinsics and 85.0 with them. No RoPE is mentioned.
- **CAM-Convs** (arXiv:1904.02028): Camera-parameter channels added to convolutions for single-view depth. The channel formulas could not be extracted from the PDF (not verified).
- **Depth Anything 3** (arXiv:2511.10647): Only the abstract was read ("with or without known camera poses"). How the camera is injected was not verified.

### Verdict on novelty

I found **no published monocular metric depth model that puts pinhole camera-ray or angular RoPE inside the encoder's self-attention**.

The nearest works are:
- **UniDAC RoPE-φ:** monocular metric depth with a geometry-aware RoPE in the encoder, but on equirectangular coordinates after camera conversion, with a DINOv3 backbone.
- **FishRoPE:** angular RoPE retrofitted into a frozen DINOv2 with LoRA, but without depth.
- **X-Lens:** ray RoPE for multi-view metric depth.

A pinhole-camera variant of these is therefore an incremental combination, not a new mechanism. Searches used included combinations of: camera-aware rotary position embedding, monocular metric depth, ray, intrinsics, focal length, DINOv2, and retrofit. Coverage of late-2026 preprints is incomplete.

## 8. 2D ALiBi and distance-penalty attention biases

- **CROMA** (arXiv:2311.00566, NeurIPS 2023): Introduced 2D-ALiBi, a Euclidean patch-distance bias with ALiBi's geometric per-head slopes, plus a cross-modal variant. It reports running on images up to 17.6× larger at test time. Only the abstract and search snippets were read.
- **Scale-ALiBi** (arXiv:2604.10347): Multiplies the distance by ground sample distance. Search snippet only, not verified. It is a physical-units analogue of using camera-normalized distance.
- **What DINO saw:** See section 4. The dino-saw code also has a fixed geometric-slope option, 1/(2^(8/H))^(i+1). The paper's chosen setting is a constant m = 1 with learned slopes rejected. Heads with zero penalty were not found in any paper read; in standard geometric slopes, every head has a nonzero slope.
- **"When Attention Goes Blind"** (arXiv:2608.03994): In language models, a linear ALiBi bias can underflow and leave heads "partially blind". Clamping was harmless, and log-scaled distances helped extrapolation. This is a pitfall for large bias slopes in low precision.
- **Kernel compatibility:** ALiBi biases work with fused SDPA through `attn_mask`, as dino-saw does, but some backends lose the fastest kernel when given a dense mask (not measured here). RoPE leaves the attention kernel untouched.

## 9. Practical notes for a DINOv2 ViT-S/14 retrofit

These notes are inference, not tested.

### (a) Identity-preserving RoPE in the last four blocks

- **Where to rotate:** Rotate only patch tokens (indices 1..1200 for a 30×40 grid). Leave the CLS token unrotated, as RoPE-ViT and DINOv3 both do in their code. Keep DINOv2's APE.
- **Angles:** Use angle_k(token) = g·ω_k·x(token), where g is a learnable scalar per head (or per head and frequency) **initialized to 0**. Zero angles give the identity rotation, so the output equals the pretrained model exactly. A unit test can check this to float precision.
- **Gradient at g = 0:** It is not zero. ∂(qᵀR(g·Δ)k)/∂g at g = 0 equals Δ·qᵀJk, where J is the 90° generator. So the gate is not stuck, unlike a product of two zero-initialized factors.
- **Frequency layout:** Use the axial layout of the DINOv3 code: 16 frequencies for x and 16 for y in a 64-dimensional head. A "rotate a subset of pairs" option limits disruption of the pretrained subspace.
- **Pinhole coordinates:** x = (u-c_x)/f_x.
  - A 90° horizontal field of view gives x in [-1, 1], which is exactly DINOv3's normalized box. At 560 px width, f_x ≈ 280, so one patch step is Δx ≈ 0.05, the same as DINOv3's 2/40.
  - At 60°, x is in [-0.58, 0.58] and Δx ≈ 0.029.
  - DINOv3's schedule (base 100; periods 1 to about 75 in coordinate units; ω = 2π/period, about 0.084 to 6.3 rad per unit) therefore transfers directly. The highest frequency turns about 0.18 to 0.31 rad per patch, well below aliasing (π per step), and the lowest turns about 0.1 to 0.17 rad across the whole image.
  - Ranges of ω up to roughly 30 rad per unit stay alias-free at 60° (π/0.029 ≈ 108). They were not tested.
- **Angular coordinates:** atan(x) spans ±π/4 at 90° and ±π/6 at 60°, so the same schedule applies.
- **Key caveat:** RoPE depends only on coordinate **differences**. For pinhole x, x_q - x_k = (u_q - u_k)/f_x, so the principal point cancels. Pinhole-ray RoPE is exactly pixel RoPE with frequencies scaled by 1/f_x: it injects focal length only. atan(x), unit-sphere rays and Kannala-Brandt θ are nonlinear, so they also carry the principal point and position, as UniDAC and FishRoPE exploit. This is consistent with PRoPE reducing to RoPE in single view. DINOv3's rescale augmentation trains invariance to exactly this coordinate scale, a further reason to expect a small effect from focal-scaled RoPE (hypothesis).

### (b) Evidence on stable training

- **Gated, zero-initialized rotary additions on a pretrained ViT:** No published study was found. A GitHub issue in a nanoVLM fork proposes a zero-initialized scalar on the RoPE angles, but it is an unvalidated proposal.
- **Indirect evidence:**
  - FishRoPE trained with RoPE on frozen DINOv2 plus LoRA and outperformed APE. Its initialization was not described.
  - RayTun3R learns small residual rotary corrections on frozen models.
  - "What DINO saw" needed cosine distillation to the frozen original and multiscale fine-tuning after a destructive switch. Its features still degraded at high resolution.
- **Recommendation:** Add a feature-alignment term to the frozen encoder output early in training, and log g per head.

### (c) Controls that isolate "rotary geometry" from "camera information"

1. **Same trainable parameters, gate frozen at 0.** Controls for the extra fine-tuning of the last four blocks.
2. **Pixel RoPE with the same gate and coordinates normalized by image size.** Relative position without the camera.
3. **Focal-agnostic RoPE.** Dataset-mean f_x for every image.
4. **Camera as features, not rotation.** A ray or atan map, sine-encoded and summed to patch tokens before the last four blocks, as in MapAnything, PRoPE's CamRay or UniDepth. Match parameters and initialize the projection to zero so the start is also exact.
5. **Both 4 and the RoPE variant together.** Tests whether the two are complementary.
6. **Test-time sensitivity.** Perturb f by ±10–20% and use estimated versus known intrinsics. If the metric changes appropriately, the camera signal is used.

Report raw and scale-aligned AbsRel separately, since the effect may land on scale rather than shape.

## Sources

arXiv: 2104.09864, 2403.13298, 2508.10104, 2603.16840, 2603.27105, 2601.15275, 2507.10496, 2310.10375, 2604.10391, 2607.12993, 2607.02711, 2502.20110, 2507.02546, 2410.02073, 2509.13414, 2609.09394, 2307.10984, 1904.02028, 2511.10647, 2311.00566, 2608.03994, 2610.28284.

GitHub: naver-ai/rope-vit, facebookresearch/dinov3, tldr-group/dino-saw, Lucas-707/RayRoPE, liruilong940607/prope, lpiccinelli-eth/unidepth, apple/ml-depth-pro.
