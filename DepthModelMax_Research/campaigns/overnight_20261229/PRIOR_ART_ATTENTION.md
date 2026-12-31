# Prior art: attention modifications and dual-resolution encoders for a pretrained DINOv2 ViT-S

Written 2026-12-31. Read-only literature review from public arXiv pages, arXiv HTML renderings, and public GitHub pages. Nothing was downloaded, cloned or run. A statement marked **not verified** was not confirmed against a primary source in this review. Formulas are copied from the papers or code. FLOP figures in the last section are this review's own arithmetic. They are not from any paper.

Notation: N = number of tokens, d = model width (384 for ViT-S), h = heads (6), d_h = head dimension (64), X = layer input.

---

## 1. Differential Transformer V1 (arXiv:2410.05258)

**What it does.**
- Projections: [Q1;Q2] = X W_Q and [K1;K2] = X W_K, each split into two halves of width d. V = X W_V, of width 2d.
- Per head: DiffAttn(X) = (softmax(Q1 K1^T/sqrt(d)) - lambda * softmax(Q2 K2^T/sqrt(d))) V.
- lambda = exp(lq1 . lk1) - exp(lq2 . lk2) + lambda_init. The four lambda vectors have length d_h and are shared by all heads in a layer.
- lambda_init = 0.8 - 0.6 * exp(-0.3 * (l - 1)). The paper reports that a constant 0.8 or 0.5 changes results very little.
- Each head is normalised separately and then multiplied by the fixed factor (1 - lambda_init). Eq. 3 calls this normalisation RMSNorm, while the figure and text call it GroupNorm. In the code it is `RMSNorm(2*head_dim, elementwise_affine=True)`.
- To match parameter counts, the number of heads is halved (h = d_model / 2d), so each differential head has twice the width.

**Official code.** github.com/microsoft/unilm/tree/master/Diff-Transformer. I read `multihead_diffattn.py`: `lambda_init_fn(depth) = 0.8 - 0.6*exp(-0.3*depth)`, the lambda vectors are initialised from N(0, 0.1), and `attn = attn_weights[:,:,0] - lambda_full*attn_weights[:,:,1]`, followed by `self.subln(attn)` and `* (1 - self.lambda_init)`. Two kernel versions exist: `multihead_flashdiff_1.py` (two flash calls, for libraries that allow different qk and v widths) and `multihead_flashdiff_2.py` (four calls with V split in half). A custom FlashAttention-2 fork is linked as aka.ms/flash-diff.

**Kernel compatibility.** It works with fused kernels because it is two ordinary softmax attentions whose outputs are subtracted. No N x N matrix is needed. Cost is roughly two attention calls on half-width heads.

**Overhead.** At matched width, the only extra parameters are 4 d_h lambda scalars and the norm weights per layer. It is not free when bolted onto an existing model (see below).

**Dense prediction or depth results.** The paper is about language models only. Not verified for vision.

**Using it with a pretrained model.** The pretrained ViT-S has 6 heads with q and k of width 64. V1 assumes 3 differential heads with width-128 q/k halves, so the pretrained weights do not map onto it directly. One compatible option is to **add** a second query/key branch (Q2, K2) to each pretrained head and keep the pretrained softmax(Q1 K1^T) V as branch 1. With lambda = 0, branch 1 is exactly the pretrained head.
- Two parts of V1 prevent an exact identity start. With lambda_init > 0 and lambda = exp(.)-exp(.)+lambda_init, lambda is near lambda_init and not 0 at initialisation. The per-head RMSNorm with the (1 - lambda_init) factor rescales the pretrained head output.
- A start with exactly zero contribution therefore requires removing the norm and the rescale and setting lambda_init = 0 with equal exp terms. One way is to tie lq2 = lq1 and lk2 = lk1 at initialisation. A zero-initialised scalar gate is simpler.
- This is a deviation from V1 and has not been tested in the paper.

## 2. Differential Transformer V2 (Microsoft, January 2026)

Sources: the Hugging Face blog huggingface.co/blog/microsoft/diff-attn-v2 and github.com/microsoft/unilm/tree/master/Diff-Transformer/Diff-Transformer-V2 (file `multihead_flashdiffv2.py`, of which I read the README only).

**What it does.**
- One `flash_attn_func` call runs on 2h query heads with the baseline number of KV heads.
- The output heads are split by parity: attn1 = out[:, 0::2] and attn2 = out[:, 1::2]. Then out = attn1 - sigmoid(lam) * attn2.
- lam is projected from X per token and per head.
- The paired heads must be in the same GQA group, so they share K and V. The README marks a split by first half and second half (`chunk`) as a wrong implementation, and pairing heads across groups as unstable.

**What changed from V1, and why.**
- Per-head RMSNorm is removed. The blog says it destabilises late large-scale pretraining and estimates a magnification of about sqrt(n).
- The (1 - lambda_init) factor, the lambda_init schedule and the exp reparametrisation are all removed.
- lambda is bounded in (0, 1) by the sigmoid. The blog says that letting the lower bound reach 0 matters for removing attention sinks.
- Q, K and V have equal head widths, so stock FlashAttention works and no custom kernel is needed. V1 had to load the value cache twice during decoding.

**Overhead.** Extra query heads, plus the lambda projection (d -> h). Parameter count is not matched to the baseline. The blog says attention parameters are "borrowed" from elsewhere. Results are early observations from ongoing runs with no formal report. They cover language models only.

**Using it with a pretrained model.** This is the most retrofit-friendly variant.
- Keep the 6 pretrained query heads as the "1" heads. Add 6 new query heads ("2"), each sharing its partner's pretrained K and V.
- Initialise the lam projection bias to a large negative value, so that sigmoid(lam) is close to 0. A pure zero needs an extra zero-initialised gate g in out = attn1 - g * sigmoid(lam) * attn2.
- At g = 0 the output equals the pretrained output exactly, and it runs as one fused SDPA call with 12 query heads.
- Extra cost: one more set of QK^T and AV products per head, which doubles the attention FLOPs. Add d x d parameters for W_Q2 (147k per layer for ViT-S).

## 3. Linear Differential Vision Transformer (arXiv:2511.00833, NeurIPS 2025)

**What it does.** It introduces "Visual-Contrast Attention" (VCA). For each head:
- **Stage I.** Average-pool the query map to an h' x w' grid, giving n tokens t. Make two streams, t+ = t + e+ and t- = t + e-, with learnable positional offsets. Compute v± = softmax(t± K^T/sqrt(d)) V, then v_hat = (1 - lambda_init) RMSNorm(v+ - lambda v-).
- **Stage II.** A = softmax(Q t+^T/sqrt(d)) - lambda2 * softmax(Q t-^T/sqrt(d)), with shape N x n. The output is (1 - lambda_init2) RMSNorm(A v_hat).
- lambda uses the V1 parametrisation.
- Cost is about 7 N n d per head, O(N n C) instead of O(N^2 C). n is a hyperparameter, with 8x8 (n = 64) given as an example.
- The authors report under 0.3M extra parameters on DeiT-Tiny. They also claim no extra FLOPs, which I did not check.

**Results.** DeiT-Tiny ImageNet top-1 goes from 72.2 to 75.6. They also report FID gains on DiT and SiT. **There are no dense-prediction or depth results.** All models are **trained from scratch**.

**Code.** github.com/LeapLabTHU/LinearDiff (repository not opened).

**Kernel compatibility.** Both stages are ordinary softmax attentions with short key sets (n keys), so SDPA can run them.

**Using it with a pretrained model.** Not addressed by the paper. It is structurally close to Agent Attention (pooled proxy tokens). There is no identity initialisation, because the pooled path replaces full attention.

## 4. Talking-Heads Attention (arXiv:2003.02436)

**What it does.**
- J[n,m,h_k] = Q.K per head.
- Mix across heads before the softmax: L = einsum(J, P_l[h_k, h]).
- Apply the softmax over m.
- Mix across heads after the softmax: U = einsum(W, P_w[h, h_v]).
- Output = U applied to V.

**Overhead.**
- Parameters: h_k*h + h*h_v. For ViT-S with 6 heads that is 72 per layer.
- Compute: an extra n*m*h*(h_k + h_v) multiplications. For ViT-S at N = 1201 this is about 1201^2 * 6 * 12 ≈ 0.10 G MACs per layer. That is about 10% of the attention matmuls, which cost 1.11 G MACs (my arithmetic).
- The paper itself warns that the small head dimensions can make the projections expensive on accelerators.

**Kernel compatibility.** **No.** Both mixings act on the full N x N logits and weights, so the attention matrix must be materialised. FlashAttention and SDPA cannot be used.

**Results.** T5 language models only. At 24 heads, perplexity goes from 1.669 to 1.624, SQuAD F1 from 91.04 to 91.83, and MNLI-m from 86.41 to 87.42. Projecting both logits and weights mattered more than projecting either one alone. CaiT later used talking-heads in vision. Its exact CaiT gains are not verified here.

**Using it with a pretrained model.** Set P_l = I and P_w = I. This reproduces the pretrained output exactly. Residual parametrisation (I + zero-initialised delta) is the safe choice.

## 5. Super Attention (arXiv:2403.01643, v3, 16 February 2025)

Title: "Cost-Effective Attention Mechanisms for Low Resource Settings: Necessity & Sufficiency of Linear Transformations".

**What it does.** It builds on their "Efficient" attention, which removes the per-head W_K and W_V projections and uses column slices of K and V instead.
- S_i = softmax(Q W_Q_i K_i^T / sqrt(d_k)).
- V'_i = W_A V_i, where **W_A is an l x l (context-length x context-length) learned token-mixing matrix shared by all heads**.
- H_i = S_i V'_i.
- W_A can be made lower-triangular for causal models.

**Cost.**
- W_A adds l^2 parameters. At N = 1201 that is about 1.44M per layer, roughly equal to the whole attention block of ViT-S.
- Applying W_A costs N^2 d MACs.
- It **requires a fixed sequence length**. The authors say this is why it was not used for translation or generative language modelling.
- **Low-rank or shared versions of W_A are not discussed.** Only per-head W_A is mentioned, as an alternative that adds parameters.

**Results.** Small-scale only:
- MNIST: 96.96 vs 93.73.
- CIFAR-100: 79.62 vs 72.28.
- An 8-block ViT-B variant on ImageNet-1K at 112 px (one run): 79.29 vs 74.35.
- A no-pretraining ablation gives mixed results.

There are no dense-prediction results and no code link. The code is said to be in the supplementary material.

**Kernel compatibility.** W_A V is a dense matmul that can run before SDPA, so a fused kernel is possible. The cost and the fixed-N constraint remain. Removing W_K and W_V is incompatible with pretrained weights.

**Using it with a pretrained model.** Use V' = (I + W_A) V with W_A = 0, keeping the pretrained projections. It would need re-learning for every input resolution. I consider this a poor fit for variable-resolution depth.

## 6. ViT-AdaLA (arXiv:2603.16063)

Authors: Li, Yoon, Lai, Dernoncourt, Kuen, Kong and Bui. Project page: jackyfl.github.io/vitadala-project-page. **No code link was found.**

**What it does.** It converts a pretrained softmax ViT to linear attention in three stages:
1. **Attention alignment.** Add a linear-attention module to each block, with feature map phi(x) = ELU(x) + 1 (vanilla linear attention, chosen over Hedgehog-style learned maps). Train only its Q, K and V projections. The loss is per-block MSE between the softmax attention output and the linear attention output, summed over layers. Data: COCO, 4 epochs, batch 32 per GPU, lr 1e-2.
2. **Feature alignment.** Train the whole linearised model with an MSE loss between its final-layer features and the frozen softmax teacher's. This corrects errors that accumulate across layers. Data: ImageNet-22K, 10 to 30 epochs depending on backbone, batch 16 per GPU, lr 1e-3, backbone lr multiplier 0.1.
3. **Supervised task fine-tuning.**

Setup: 8 H100 GPUs at 512 x 512. Step counts and image counts are not given. The decay schedule is described inconsistently between the main text and the appendix.

**Results.** Backbones are ViT-L sized: DINOv2-L, CLIP-L, SigLIP-L and IN1K ViT-L.

| Result (DINOv2-L) | Softmax | ViT-AdaLA |
|---|---|---|
| ImageNet top-1 | 86.8 | 86.0 |
| ADE20K mIoU (Mask2Former) | 56.73 | 55.55 |
| Cityscapes mIoU at 512 | 74.86 | 72.40 |
| Cityscapes mIoU at 1024 | 80.98 | 78.73 |

- The best baseline reported is Monarch attention, at 44.95 ADE20K mIoU.
- **No depth results.**
- The conversion costs about 1 to 2.5 mIoU on segmentation, and the gap does not close at higher resolution.

**Kernel compatibility.** Linear attention needs no N x N matrix. It also does not use FlashAttention, so its real speed depends on the implementation.

## 7. EfficientViT: two unrelated papers

**MIT Han lab, "Multi-Scale Linear Attention for High-Resolution Dense Prediction" (arXiv:2205.14756).**
- Attention: O_i = ReLU(Q_i)(Σ_j ReLU(K_j)^T V_j) / (ReLU(Q_i) Σ_j ReLU(K_j)^T).
- The paper says ReLU linear attention "cannot generate concentrated attention maps" and is weak on local detail.
- It compensates in two ways: a depthwise convolution inside each FFN, and multi-scale tokens built by aggregating 5x5 neighbourhoods of Q, K and V with depthwise-separable convolutions.
- Code: github.com/mit-han-lab/efficientvit, file `efficientvit/models/nn/ops.py`, class `LiteMLA`:
  - V is padded with a row of ones so a single matmul yields the denominator.
  - eps = 1e-15.
  - Autocast is disabled and fp16 is upcast to fp32.
  - The class switches to quadratic ReLU attention when H*W <= dim.
- Results: up to 13.9x lower GPU latency than SegFormer on Cityscapes "without performance loss". It also reports gains in super-resolution and Segment Anything.
- ReLU linear attention ran 3.3 to 4.5x faster than softmax on a mobile CPU at similar computation.
- **The backbone is a new hierarchical network trained on ImageNet, not a conversion of a pretrained ViT.** No depth results.

**Microsoft, "Memory Efficient ViT with Cascaded Group Attention" (arXiv:2305.07027, CVPR 2023).**
- A sandwich layout with one MHSA between FFNs. Cascaded group attention feeds each head a different channel split.
- Aimed at fast, low-resolution classification. The attention appears to remain softmax and quadratic; the abstract does not say.
- Code: github.com/microsoft/Cream/tree/main/EfficientViT.

**Relevance to a high-resolution depth encoder.** The MIT paper is the relevant one. Its ReLU kernel, depthwise-conv compensation and multi-scale aggregation are now inherited by JetViT (section 8), which converts pretrained DINOv3 and Depth Anything V2. The Microsoft paper does not address high-resolution scaling.

## 8. Converting pretrained transformers to linear attention

- **Hedgehog** (arXiv:2402.04347, ICLR 2024).
  - A learnable MLP feature map trained to mimic softmax attention weights. It aims to keep softmax's low entropy ("spiky") and its monotonicity in the dot product.
  - Reports recovering more than 99% of Transformer quality, both from scratch and in fine-tuned conversion. For BERT this means up to +8.7 GLUE points over earlier linear attentions.
  - It matches attention **weights**, which needs the N x N map during training. The exact loss was not verified from the abstract.
- **LoLCATs** (arXiv:2410.10254, ICLR 2025). Code: github.com/HazyResearch/lolcats.
  - Stage 1, "attention transfer": an MSE loss on attention **outputs** per head and layer, rather than on weights.
  - Stage 2: LoRA with rank 8 on q, k, v and o.
  - The feature map is Hedgehog-style. Each layer is a **hybrid of 64-token sliding-window softmax and linear attention**.
  - About 40M tokens of 50K Alpaca samples.
  - It still trails the original model, by up to 42.4 points on 5-shot MMLU for the low-rank variants.
- **Liger** (arXiv:2503.01496, ICML 2025). Code: github.com/OpenSparseLLMs/Linearization.
  - Reuses the pretrained key weights to build gated-recurrence gates, so no parameters are added. Then LoRA.
  - Recovers about 93% of Llama-3.2-1B performance.
- **LinFusion** (arXiv:2409.02097). Code: github.com/Huage001/LinFusion.
  - Replaces Stable Diffusion self-attention with "generalised linear attention".
  - Feature maps f' and g' are a linear branch **initialised from the pretrained W_Q and W_K** plus a zero-initialised nonlinear branch (Linear-LayerNorm-LeakyReLU).
  - Loss: L_simple + 0.5 L_kd (output) + 0.5 L_feat (per-module output MSE against the original attention).
  - About 169k LAION images, 100k iterations at 512 px. The introduction says 50k iterations, which contradicts the 100k.
  - **Key finding:** without attention normalisation, so that weights do not sum to 1, quality at unseen resolutions collapses. COCO FID at 1024 px is 359.6 without normalisation and 36.3 with it.
- **JetViT** (arXiv:2605.26636, CVPR 2026 Findings; Han lab; code "to be released").
  - This is the closest prior art for this project. It does post-training conversion of **pretrained DINOv3 and Depth Anything V2** into hybrids of linear, window and a few full-attention blocks.
  - All W_Q, W_K, W_V, W_O and MLP weights are inherited.
  - Linear block: O = ReLU(Q)ReLU(K)^T V + DynamicDWConv(V).
  - A supernet holds two attention options per layer. Feature distillation is applied to the features the head consumes, which for a DPT depth head means the four intermediate layers. Depth students are trained on Depth Anything V2-Giant pseudo-labels.
  - For depth on a 24-layer ViT-L, only **2 full-attention blocks are kept, at layers 13 and 17**. The first block is always linear.

    | Model | DIODE AbsRel | Sintel AbsRel | Cityscapes AbsRel | DA2K accuracy |
    |---|---|---|---|---|
    | Depth Anything V2-L | 0.231 | 0.222 | 0.111 | 97.60 |
    | JetViT version | 0.228 | 0.226 | 0.108 | 97.84 |

  - Speed: up to 1.79x throughput on H100 with Giant. Full attention used SDPA, and linear attention was pure PyTorch without custom kernels.
  - Distillation step counts are not given. CLS and register tokens are not mentioned.
- **ViT-Linearizer** (arXiv:2504.00037). Cross-architecture distillation from a ViT into Mamba, using activation matching plus masked prediction. It reports a speedup on high-resolution Cityscapes segmentation. The figure of 4.2x comes from a search snippet and is not verified.
- **Hybrid layer layouts.**
  - In language models, Qwen3-Next uses 3 Gated-DeltaNet layers per 1 softmax layer, according to secondary sources (S. Raschka's gallery and an Alibaba blog). This is not verified from a primary model card.
  - In vision, SoLA-Vision (arXiv:2601.11164) reports that sparse softmax layers in the middle-to-late layers help. It does not say whether its models are trained from scratch, and its exact count of softmax layers is not verified.
  - JetViT's search placed full attention at the middle and late layers 13 and 17, not on a regular every-third pattern.
  - I found **no paper that specifically tests "every third layer softmax" on a pretrained ViT.**
- **Exact softmax for the CLS token, linear attention for spatial tokens.** Searched without success.
  - CaiT's class-attention layers (only the CLS token queries) are related in spirit.
  - Computing the CLS row exactly costs O(N d) per layer, so it is cheap. A fused kernel can do it as a separate SDPA call with one query.
  - The spatial-query/CLS-key interaction is already exact in linear attention up to the kernel approximation.
  - I found no published ablation of this split.

**What is known to work.**
1. Initialise from the pretrained W_Q, W_K, W_V, W_O and MLP weights (LinFusion, JetViT, ViT-AdaLA).
2. Align layer outputs (LoLCATs, LinFusion, ViT-AdaLA stage 1), then align final or head-consumed features against the frozen teacher (ViT-AdaLA stage 2, JetViT).
3. Normalise the attention so the weights sum to 1 (LinFusion).
4. Add a local convolution path to recover locality (EfficientViT, JetViT).
5. Keep a few full-softmax layers in the middle or late part of the network (LoLCATs windows, JetViT).

**What degrades.**
- Pure linear attention without these steps.
- Unnormalised kernels at unseen resolutions.
- Knowledge-heavy language-model tasks (MMLU).
- About 1 to 2.5 mIoU on segmentation even after the ViT-AdaLA recipe.

**Choice of feature map.**
- ELU + 1 (ViT-AdaLA) and ReLU (EfficientViT, JetViT) are fixed and cheap.
- Learned MLPs (Hedgehog, LoLCATs) or a pretrained-initialised map plus a zero-initialised nonlinearity (LinFusion) are learned.
- There is no head-to-head comparison on depth.

## 9. Prior art for the whole proposed architecture

Proposed: a global DINOv2 ViT (CLS to scale MLP, camera head, global features), plus a high-resolution local ViT (multi-crop, or linear attention over the full image), plus a light fusion decoder for monocular metric depth.

- **Depth Pro** (arXiv:2410.02073).
  - Fixed 1536 x 1536 input.
  - A shared-weight **patch encoder** runs a ViT over 384 x 384 crops at several scales: 35 patches, with the two finest scales overlapping (25 and 9 patches).
  - A separate **image encoder** sees the whole image at 384 x 384. Features merge in a DPT-like decoder.
  - It predicts canonical inverse depth C and converts it with D_m = f_px / (w * C).
  - The FOV head is a convolutional head on frozen depth features plus a separate ViT encoder, trained afterwards.
  - 504M parameters, about 4370 GFLOPs, 341 ms on a V100.
  - DINOv2-L as the backbone is not verified from the text I read. I also did not find a shared-versus-separate encoder ablation.
  - **The global-plus-multi-crop-local layout (design B) is Depth Pro's.**
- **MoGe-2** (arXiv:2507.02546).
  - DINOv2-L encoder (ViT-B in ablations) with a convolutional neck, UV positional encoding and no normalisation layers.
  - Metric scale comes from a **two-layer MLP on the CLS token** with an exponential output, multiplied onto an affine-invariant point map. Focal length and shift are recovered by optimisation.
  - Ablation (ViT-B, 10 datasets): CLS-MLP gives metric depth Rel 16.5 with δ1 72.8. A convolutional scale head gives 17.7 with 68.4. Entangled shift-invariant gives 16.9 with 68.8.
  - **The scale MLP is MoGe-2's.**
- **UniDepth V2** (arXiv:2502.20110).
  - ViT-S/B/L encoder.
  - Camera module: 4 camera tokens through 2 self-attention layers, predicting focal and principal-point residuals.
  - Rays are back-projected to azimuth and elevation and given a sine encoding (64 harmonics per angle).
  - Encoder features are **conditioned on camera embeddings by cross-attention** at four scales. Output is log-depth in pseudo-spherical form.
  - A known camera can be injected at inference.
  - The Small model has 34.2M parameters, 0.29 TFLOPs at 0.5 MP and 23 ms on an A6000.
  - **No high-resolution branch.**
  - Camera-ray conditioning of depth features is UniDepth's prior art.
- **Metric3D v2** (arXiv:2404.15506). A canonical-camera transform: train in a fixed-focal space, then de-canonicalise with D = D_c / omega_d. The exact definition of omega_d and the canonical focal length of 1000 are not verified.
- **Depth Anything 3** (arXiv:2511.10647). A plain DINOv2 transformer that predicts depth plus ray maps for any number of views. There is no dual-resolution encoder as far as the abstract shows.
- **PatchFusion** (arXiv:2312.02284) and **PatchRefiner V1/V2** (2406.06679, 2501.01121).
  - Tile-based high-resolution metric depth: a coarse global map plus fine tiles, with a Global-to-Local module.
  - PatchRefiner V2 notes that PatchFusion needs at least 17 base-model forward passes per image.
- **Hyden** (ICLR 2026). A low-resolution ViT branch for global context plus a **full-resolution CNN** branch, fused by an MLP. Applied to Depth Anything V2 and to MoGe-2 metric point maps. No numbers were read.
  - **This is the closest existing "global ViT plus high-resolution linear-cost branch" for metric geometry. The high-resolution branch is a CNN, not linear attention.**
- **DAGE** (arXiv:2603.03744). A dual stream: low-resolution global attention plus a per-frame high-resolution stream with a cross-attention adapter. It targets video and multi-view geometry. Whether the high-resolution stream is a ViT, and whether it predicts metric scale, are not verified.
- **JetViT** (above). It linearises a pretrained Depth Anything V2 encoder. It is a single encoder, not a dual design, and has no metric scale head.
- **State-space or Mamba depth models.** MambaDepth (2406.04532, self-supervised KITTI), LMDepth (2505.00980) and MonoViM (preprint). None of these combine a pretrained DINOv2 global encoder with a scale MLP.
- **Prompt Depth Anything and DINOv3-based depth.** Not reviewed in detail and not verified.
- **Camera geometry inside attention.** PRoPE, "Cameras as Relative Positional Encoding" (arXiv:2507.10496, NeurIPS 2025), builds on GTA and injects intrinsics and extrinsics into self-attention for multi-view transformers. Its reported gains include stereo depth in UniMatch. Relative to that work and UniDepth, the owner's primary research question (camera geometry in attention for monocular metric depth) is **not novel in principle**. Any novelty would lie in the specific monocular, pretrained-preserving form and in measured gains.

**Verdict on combination novelty.** Searches covered dual-encoder or dual-path high-resolution monocular depth, linear attention combined with high-resolution depth and DINOv2, Mamba depth, conversion of pretrained ViTs to linear attention, and the CLS-softmax/patch-linear split. None found a published system that combines a **pretrained global DINOv2 ViT with a CLS scale MLP** with a **high-resolution linear-attention ViT** for monocular metric depth.
- The parts are prior art: the global/local split (Depth Pro, Hyden, DAGE), the scale MLP (MoGe-2), camera-ray conditioning (UniDepth, PRoPE), and linearisation of a pretrained depth ViT (JetViT, ViT-AdaLA).
- The combination appears unpublished as of this search. It is an engineering combination, and a reviewer would likely see it as incremental unless it shows a clear accuracy-per-FLOP gain.

---

## 10. Practical arithmetic for ViT-S (d = 384, h = 6, d_h = 64, MLP 4d)

Per layer, in multiply-accumulates (MACs). FLOPs ≈ 2 x MACs.
- Projections plus MLP: 12 N d^2 = 1.769M x N.
- Softmax attention (QK^T and AV): 2 N^2 d.
- Linear attention (phi(K)^T V and phi(Q)(KV), plus the normaliser): about 2 N d d_h + 2 N d = 49.9k x N.
- Explicit attention matrix: h N^2 elements per layer per image.
- Linear-attention state: h d_h (d_h + 1) ≈ 25k numbers per image, independent of N.

| Tokens N (input at patch 14) | Projections + MLP (G MACs per layer) | Softmax attention | Linear attention | 12-layer GFLOPs, softmax | 12-layer GFLOPs, linear | h N^2 matrix, fp32 / bf16 |
|---|---|---|---|---|---|---|
| 1,201 (420x560) | 2.13 | 1.11 | 0.06 | 77.6 | 52.4 | 35 / 17 MB |
| 4,801 (840x1120) | 8.50 | 17.70 | 0.24 | 629 | 210 | 553 / 277 MB |
| 19,201 (1680x2240) | 33.98 | 283.1 | 0.96 | 7,611 | 838 | 8.8 / 4.4 GB |

For comparison, Depth Pro-style tiling with 4 non-overlapping 1,200-token crops costs 4 x 3.23 = 12.9 G MACs per layer, against 26.2 for global softmax and 8.7 for linear. With 16 crops it costs 51.7.

**Break-even points.**
- Attention FLOPs equal projection plus MLP FLOPs at N = 6d = 2,304 tokens.
- In FLOPs, linear attention is cheaper than softmax once N > d_h (about 64).
- Wall-clock is different. SDPA and FlashAttention never store the N x N matrix, so with fused kernels softmax memory is O(N d). Its time is FLOP-bound but heavily optimised.
- Pure-PyTorch linear attention is memory-bound, with extra reshapes and fp32 casts (EfficientViT disables autocast).
- At N = 1,201, linear attention saves at most 32% of encoder FLOPs and probably little wall-clock. The saving matters from about 4,800 tokens (3x FLOPs) and decisively at 19,200 tokens (9x).
- Without a fused kernel, softmax training at 19,200 tokens needs about 8.8 GB per layer just to store the attention matrices. Whether PyTorch on Apple's MPS backend dispatches a memory-efficient SDPA kernel was not verified, so measure it.

**Recipe I would try first** (JetViT/LinFusion-style, inferred and not tested):
1. Copy the pretrained ViT-S weights.
2. Replace attention in all but about 2 to 3 middle-to-late blocks with normalised ReLU or ELU+1 linear attention, plus a zero-initialised depthwise-conv path on V. Keep the pretrained W_Q, W_K, W_V and W_O.
3. Compute the CLS query row exactly with a 1-query SDPA call.
4. Stage 1: per-block output MSE against the frozen softmax ViT on existing training images at 420x560, updating only Q, K and the conv path.
5. Stage 2: MSE on the 4 intermediate features the decoder consumes, against the frozen teacher at the target high resolution. This assumes the teacher fits in memory with fused SDPA.
6. Only then train for depth.

Report the teacher-student feature error per layer before any depth number, so that conversion damage is separated from architectural capability.
