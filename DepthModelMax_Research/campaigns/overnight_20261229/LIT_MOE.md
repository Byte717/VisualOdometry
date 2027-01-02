# Mixture of experts for our metric depth model: prior work, risks, and first screens

Written 2027-01-02 by a literature-review agent for brief D (`BRIEF_20270102_D_loops_experts_coupled.md`, part 2). Nothing
here was trained or run on a GPU. The layouts and costs of our model come from `FINAL_REPORT.md` and `ARCHITECTURE.md`
sections 1 and 6. The earlier note `../recurrent_depth_20261228/LITERATURE.md` covers looping and focal estimation, and
this note does not repeat it.

**How each source was read.**
- **[pdf]**: the arXiv PDF was fetched, converted to text locally, and the sections named in the row were read
  (method, the ablations cited, limitations). No paper was read cover to cover.
- **[html]**: an HTML page was read through a summarising fetch. The numbers were not line-checked against the paper.
- **[abs]**: abstract only.
- **[snip]**: search-result snippet only.
- **[mem]**: from background knowledge and not checked in this session. Verify before citing.

Numbers in the table are the papers' own numbers, on their own benchmarks.

**Our model in one line.** DINOv2-S/B, 12 blocks, 1,200 patch tokens at 640 × 480, taps after blocks 2, 4, 6 and 12. A
0.88 M decoder outputs one log depth channel, mean-removed. A 5-output MLP (0.1 M) on [class token, mean patch token]
gives fx, fy, cx, cy and the global log scale s0. The trunk has 22.9 M parameters (ViT-S) or 87.8 M (ViT-B). Training is
8,000 steps at batch 8 on indoor data only (ARKit real and Hypersim rendered), with an encoder learning rate of 1e-5 and a
new-part learning rate of 2e-4.

## 1. Prior work

| work | link | what was done | data / model scale | measured result (their numbers) | read? |
|---|---|---|---|---|---|
| V-MoE (Riquelme et al. 2021) | https://arxiv.org/abs/2106.05974 | Token-level top-k MoE replacing the FFN in every other ViT block (or only the last n). Top-k is taken after the softmax, which makes k = 1 trainable. Router noise has std 1/E. The auxiliary loss is ½ importance + ½ load, with weight λ = 0.01. Batch Prioritized Routing; capacity C = 1.05 upstream. | Pretrained on JFT-300M; S/32 to H/14 (up to 15 B parameters); E = 32, k = 2 by default. | Beats dense at matched compute upstream and in transfer. Placing MoE only in the last n layers costs "little" quality. The noise changed about 15 % of routing decisions in early layers and 2–3 % in deep ones. **Small-data appendix:** with a 9 M-image JFT subset, V-MoE-L/32 (8 experts) could not use its extra capacity; from 30 M images it could. On ImageNet-21k (14 M), sparse models generally overfitted and were worse than dense, **except ViT-S, where the MoE won at once**. RandAugment helped the MoEs and hurt the dense models. **Specialisation:** class-specific in the last layers; early layers route by patch position. | [pdf] |
| Soft MoE (Puigcerver et al. 2023) | https://arxiv.org/abs/2308.00951 | Each expert slot is a softmax-weighted mix of all tokens in one image (dispatch). Outputs are mixed back per token (combine). No token dropping and no balance loss. X and Φ are L2-normalised for stability. | JFT-4B; S/8 to H/14; 128 or more experts in the last half of the blocks; up to 54 B parameters. | S/16 Soft MoE beats dense ViT-B/16 on JFT and 10-shot ImageNet at lower cost. B/16 matches H/14 at 32 vs 334 GFLOP/img and 1.5 vs 8.6 ms/img (TPU). Placement ablation on S/16 (12 blocks): MoE in the last two blocks (10, 11) gave the best 10-shot accuracy among the single and double placements shown. One slot per expert was best. Limitations: not causal, and memory grows with the number of experts. | [pdf] |
| Switch Transformer (Fedus et al. 2021) | https://arxiv.org/abs/2101.03961 | Top-1 routing. Load-balance loss α·N·Σ f_i P_i with α = 1e-2 (swept 1e-1 to 1e-5). The router is computed in float32 ("selective precision"). Initialisation scale reduced ×10. "Expert dropout" (higher dropout inside experts) when fine-tuning. | C4 language modelling, up to 1.6 T parameters. | α = 1e-2 balanced load quickly without hurting the main loss. The 0.1× initialisation reduced quality variance early in training. | [pdf] |
| GShard (Lepikhin et al. 2020) | https://arxiv.org/abs/2006.16668 | Top-2 gating. The second expert is used with probability proportional to its gate. Auxiliary loss on mean gates; local group dispatch with capacity. | Translation model with 600 B parameters. | Engineering reference for capacity and group dispatch. | [pdf, gating section] |
| Expert Choice (Zhou et al. 2022) | https://arxiv.org/abs/2202.09368 | Each expert picks its top tokens (capacity c), so balance is guaranteed without an auxiliary loss. Tokens get a variable number of experts. | 8 B active / 64 experts, language. | More than 2× faster convergence than top-1/top-2 gating. Limitation: routing depends on the other tokens in the group. If the group spans the batch, one image's output depends on the other images. | [pdf] |
| Routers in vision MoE (Liu et al. 2024) | https://arxiv.org/abs/2401.15969 | Controlled comparison of routers in ViT MoEs. | JFT pretraining, ImageNet transfer. | Expert Choice beats Token Choice. Soft MoE beats sparse routers at fixed compute. | [snip] |
| ST-MoE (Zoph et al. 2022) | https://arxiv.org/abs/2202.08906 | **Router z-loss** (mean squared log-sum-exp of the router logits, c_z = 1e-3). Studies fine-tuning of sparse models. | Language, up to 269 B parameters. | The z-loss stabilised training with no quality loss; update clipping stabilised but hurt quality. Input jitter (×U[1 ± 1e-2]) and dropout improved stability but lowered quality. **Sparse models overfit small fine-tuning sets:** on CB (250 examples) dense beat sparse on validation; on ReCoRD (138 k) sparse won by several points. Sparse models preferred a smaller batch and a higher learning rate in fine-tuning. Dropping 10–15 % of tokens did not hurt, and the balance loss helped fine-tuning. Updating only the expert weights hurt badly; updating only the non-expert weights was about as good as updating all. Whole-expert dropout did not help. | [pdf] |
| DeepSeekMoE (Dai et al. 2024) | https://arxiv.org/abs/2401.06066 | Fine-grained experts (mN small experts, mK active) plus K_s **always-on shared experts**. Small expert-level balance factor and a larger device-level one. | 2 B to 16 B parameters on 2 T tokens. | 2 B model ≈ GShard 2.9 B (which has 1.5× the expert parameters and compute). Shared experts reduce redundancy: disabling the top routed experts hurts DeepSeekMoE more, i.e. its experts are less redundant. | [pdf, method and analysis] |
| Sparse upcycling (Komatsuzaki et al. 2023) | https://arxiv.org/abs/2212.05055 | A dense checkpoint becomes an MoE. **Each expert is an exact copy of the dense FFN, and the router is random.** Half the FFN layers are converted; Expert Choice with C = 2 (vision). Optimizer state reused (helps vision). Combine weights normalised to sum to 1 per token (helps vision, hurts language). | JFT; ViT-B/16, L/16; T5. 32 experts. Extra budget of +10 % to +100 % of the original pretraining. | ViT-B/16 gained ≥ 1 % on 10-shot ImageNet with 13 % extra training time, against 58 % for dense continuation. About 6 of 12 MoE layers was best for B/16. Random expert initialisation is worse at small budgets. Copies plus small noise: no effect; large noise: hurts. More experts or more layers give a bigger initial quality drop. | [pdf] |
| Mobile V-MoE (Daxberger et al. 2023) | https://arxiv.org/abs/2309.04354 | **Image-level** routing (whole image to top-k experts) in small ViTs. Router guided by super-class labels built from a dense ViT-S confusion matrix. | ImageNet-1k (1.28 M) from scratch; DeiT-Ti and smaller. | Ti: +3.39 % over dense; 54 MFLOP model: +4.66 %. Ablations on Ti: 2 MoE layers best; 6 layers −0.62 %; 8 layers −6.22 %. E = 10 best. Super-class routing +2.72, end-to-end image routing +1.87, token routing +3.15, random-class routing −2.48. | [pdf] |
| GMoE (Li et al. 2023), "Sparse MoE are domain generalisable learners" | https://arxiv.org/abs/2206.04046 | **Upcycled DeiT ViT-S/16** (ImageNet-1k): FFNs copied into E = 6 experts, top-2, MoE in the **last two** even blocks, cosine or linear router, V-MoE noise and balance loss. | DomainBed, small datasets (PACS, VLCS, OfficeHome, TerraIncognita, DomainNet); ViT-S. | **The closest evidence at small data and ViT-S scale.** Leave-one-domain-out accuracy, ERM ViT-S/16 vs GMoE-S/16: PACS 86.2 → 88.1, VLCS 79.7 → 80.2, OfficeHome 72.2 → 74.2, TerraInc 42.0 → 48.5, DomainNet 47.3 → 48.7. Last-2 beat every-2 (PACS 87.8 vs 81.8). Experts correlate with visual attributes. Classification only. | [pdf] |
| ViMoE (Han et al. 2024) | https://arxiv.org/abs/2410.15732 | **DINOv2 ViT-S/14 and B/14** with the FFN of the last L blocks turned into N ∈ {2, 4, 8} experts. Top-1: image-level (class token) for classification, token-level for segmentation. One shared expert. | ImageNet-1k fine-tuning (200 epochs at batch 1024); ADE20K; CIFAR-100. | ViT-S: 83.1 → 84.2 with the shared expert (N = 8, L = 2); without it, 83.9. ADE20K 50.8 → 51.5 mIoU (L = 1, shared expert, 50 vs 47 GFLOP). **Without a shared expert and with MoE in all 12 layers, training broke:** CIFAR-100 52.9 % vs 91.3 %, ADE20K 42.0 vs 50.8. Only the last one or two layers specialised by class. How the experts were initialised was not confirmed. | [html] |
| M3ViT (Liang et al. 2022) | https://arxiv.org/abs/2210.14793 | Task-conditioned MoE FFNs in a multi-task ViT (segmentation, depth and others). | PASCAL-Context, NYUD-v2. | Claims an 88 % FLOP cut at single-task inference with higher accuracy than encoder-focused multi-task methods. Routing is by task, not by scene. | [pdf, intro and table 1] |
| Mod-Squad (Chen et al. 2023) | https://arxiv.org/abs/2212.08066 | MoE in the ViT with a loss on task–expert mutual information. | Taskonomy (13 tasks), PASCAL-Context. | The specialisation is per task, not per scene. | [snip] |
| ZoeDepth (Bhat et al. 2023) | https://arxiv.org/abs/2302.12288 | **Metric heads as scene-type experts** on a shared relative-depth DPT/BEiT-L trunk: one metric-bins head per domain (NYU indoor, KITTI outdoor). Routers: R.1 labelled, R.2 trained on the scene label, R.3 "auto" without labels. | Relative pretraining on 12 datasets; metric fine-tuning on NYU + KITTI; BEiT-L. | Two heads vs one shared head (†), REL: NYU 0.077 vs 0.081, KITTI 0.057 vs 0.061. Routers, NYU/KITTI REL: labelled 0.080/0.057, **trained 0.077/0.057, auto 0.102/0.075**. Unsupervised image-level routing to scale heads was clearly worse, with two very different domains. | [pdf] |
| Metric3D (Yin et al. 2023) | https://arxiv.org/abs/2307.10984 | No experts. Camera heterogeneity is handled by a **canonical camera transform** (labels or images rescaled to one focal), then de-canonicalised at inference. | 8 M+ images, 11 datasets. | Identifies focal length as the key factor for metric recovery. This is the non-MoE answer to "several cameras", and ours already follows it (the fx/W multiply). | [pdf, sections 3.1–3.2] |
| UniDepth (Piccinelli et al. 2024) | https://arxiv.org/abs/2403.18913 | No experts. A self-prompting camera module predicts dense rays that condition the depth features; pseudo-spherical output; geometric invariance loss. | Large multi-dataset, zero-shot on 10 sets. | Conditioning, not routing, is its route to camera generality. | [pdf, abstract and method snippets] |
| MoE3D (2026) | https://arxiv.org/abs/2601.05208 | **Per-pixel soft mixture of K depth heads** replacing VGGT's DPT head; temperature-scaled softmax gate per pixel. | Fine-tuned on Hypersim + Virtual KITTI, 1–2 views. | Sharper depth edges and fewer flying points. Control: fine-tuning without MoE gives Acc 0.055 vs 0.035 with MoE; a frozen backbone gives 0.087. Monocular depth about equal to VGGT. Multi-view; not metric-scale specific. | [pdf, method and ablation] |
| MoRE (Gao et al., CVPR 2026) | https://arxiv.org/abs/2510.27234 | Token-level MoE on VGGT's FFNs, upcycled (experts replicated from the pretrained FFN); balance loss weight 0.01; MoE added in a second stage. | VGGT data plus unreported internal data; sizes not reported. | Without vs with MoE (same steps, parameters not matched): NYUv2 AbsRel 0.054 → 0.051, δ1 0.953 → 0.957. **No routing analysis.** | [html] |
| DepthAgent (2026) | https://arxiv.org/abs/2605.23281 | A VLM agent picks or fuses whole pretrained depth models per image, using camera and scene cues. | Not stated in the abstract. | No numbers in the abstract. Experts here are whole models, not layers. | [abs] |
| SMoEStereo (ICCV 2025), EndoGMDE (2025) | https://openaccess.thecvf.com/content/ICCV2025/papers/Wang_Learning_Robust_Stereo_Matching_in_the_Wild_with_Selective_Mixture-of-Experts_ICCV_2025_paper.pdf , https://arxiv.org/abs/2509.01206 | MoE-LoRA or adapter experts on frozen foundation models (DINOv2 among them for stereo; endoscopy for EndoGMDE). | Not checked. | Not checked. | [snip] |
| Hash layers (Roller et al. 2021); MegaBlocks (Gale et al. 2022) | https://arxiv.org/abs/2106.04426 , https://arxiv.org/abs/2211.15841 | Fixed (hash) routing as a no-learning control; dropless block-sparse MoE kernels. | | | [mem] |

**Nothing found that uses MoE for metric scale from a single image**, beyond ZoeDepth's domain heads. MoE3D and MoRE are
the only depth/geometry MoEs with an ablation against the same model without MoE, and both are multi-view. Their dense
controls are not matched in parameters. This is what a limited search found, not proof that nothing else exists.

**Repo note.** `depthModelMax/v3/config.py` has a usage-entropy "balance" term (0.02) in the V3 token design. No MoE
layer exists in `research_reset/match/`.

## 2. What is known about failure modes, balance, stability and initialisation

**Expert collapse.** Without a balance term, top-k routers tend to send most tokens to a few experts (Shazeer 2017, cited
by DeepSeekMoE [pdf]).

**Standard remedies** (all [pdf]):
- Switch loss α·E·Σ f_i P_i with α = 1e-2.
- V-MoE importance + load loss, λ = 0.01.
- Expert Choice, which is balanced by construction.
- Soft MoE, which has no discrete assignment and so no collapse of token counts. Its slots can still become redundant.

**Balance is not quality.** ST-MoE found fine-tuning robust to 10–15 % dropped tokens. DeepSeekMoE warns that strict
balance constraints "compromise model performance".

**Implication for batch 8 with image-level routing:** a balance loss over 8 images is very noisy. Use it with a small
weight, or use soft image routing and only monitor balance.

**Router z-loss.** c_z = 1e-3 on the mean squared log-sum-exp of the router logits. It fixes logit growth and costs
nothing measurable (ST-MoE [pdf]). We train in fp32, so the round-off motive is weaker. It is still a cheap guard.

**Noise and jitter.**
- V-MoE: Gaussian noise with std 1/E on router logits, "robust" to the value [pdf].
- ST-MoE: multiplicative jitter lowered quality at XL scale [pdf].
- Recommendation: no jitter by default. V-MoE noise is one optional arm.

**Short fine-tuning from a dense checkpoint.** All the upcycling evidence has a budget of at least +10 % of full pretraining
(JFT scale). Our budget is 64,000 photo-samples, orders of magnitude smaller. The fine-tuning evidence points in opposite
directions:
- ST-MoE: sparse models overfit 250 examples but win at 138 k.
- GMoE: upcycled ViT-S helps on DomainBed-size sets.
- ViMoE: DINOv2 ViT-S helps with a shared expert; without one it is unstable when many layers are converted.

**Our own learning-rate constraint (inference, labelled).** The encoder learning rate is 1e-5, and Stage 10 found 3e-5
clearly worse for the whole encoder. Copied experts trained at 1e-5 for 8,000 steps may barely diverge from each other.
In that case the MoE is functionally the dense model, and a null result says nothing about MoE. Measure divergence;
section 4 C has an arm for it.

**Initialising experts from the dense FFN** (the first two are from the literature; the analysis is ours, labelled):
- **Exact copies with top-k weights renormalised over the selected experts.** The output equals the dense FFN at step 0,
  so the pretrained function is preserved (Komatsuzaki: normalisation helped vision). **Caveat (our analysis):** with
  identical experts and top-1 renormalised weights the gate value is always 1, so the router gets **no gradient** until the
  experts differ. Experts differ only because they see different tokens. Expect routing to be arbitrary early.
  Un-normalised top-1 (output p·FFN) does give the router a gradient, but it scales the FFN output by about 1/E at step 0
  and breaks the pretrained function.
- **Copies plus noise.** Small noise has no effect and large noise hurts (Komatsuzaki [pdf]).
- **Shared + routed, function-preserving (our suggestion).** y = ½·FFN_shared(x) + ½·Σ_selected ĝ_e·FFN_e(x), with every
  FFN a copy of the dense one. This gives exactly the dense output at step 0. It matches the ViMoE and DeepSeekMoE finding
  that a shared expert stabilises training. An alternative is to zero-initialise the routed experts' output layer
  (y = FFN_shared + Σ ĝ_e·FFN_e,zero); this is also function-preserving, and the experts grow from zero like adapters.
- **Partitioning the FFN hidden units into E experts** ("MoEfication" style, [mem]). This lowers active compute but changes
  the function at step 0 when k < E. Not recommended at our budget.
- **Router initialisation.** Random small weights (upcycling); zero initialisation gives uniform soft routing at step 0.
  The router learning rate should be the new-part rate (2e-4), not the encoder rate.

**Placement.** Several sources agree that the last one or two blocks are the right place for a first screen: V-MoE
(Last-n costs little quality), GMoE (last-2 beats every-2 for domain generalisation), the Soft MoE S/16 table (blocks 10
and 11), ViMoE (only the last one or two layers specialise; many layers without a shared expert break). Mobile V-MoE found
2 layers best and 8 layers −6 %.

**Routing stability.** The reported measures are:
- routing-flip rate between checkpoints (our suggestion);
- V-MoE's "value of routers" test, replacing routers by random ones layer by layer;
- DeepSeekMoE's "disable the top routed experts".
None of these papers reports flip rates during short fine-tuning. That is unknown.

## 3. GPU implementation for a 12-block ViT-S/B, 1,200 tokens, batch 2–8 (RTX 4080, PyTorch)

**Sizes (arithmetic from `ARCHITECTURE.md`; the per-block check reproduces the measured 6.466 GFLOP):**
- **ViT-S:** one FFN is 384 → 1536 → 384, 1,181,568 parameters and 2.83 GFLOP per image per block. That is 44 % of a block;
  the rest is QKV, projection and the 1,201² attention.
- **ViT-B:** one FFN is 4,722,432 parameters and 11.33 GFLOP per block, 53 % of a block.
- **Tokens per batch:** 8 × 1,201 = 9,608. One token tensor is 9,608 × 384 × 4 B = 14.8 MB (ViT-S), so gathers are cheap.

**Cost of E experts in L = 2 blocks:**

| option | extra parameters (ViT-S) | extra GFLOP per image if every expert is computed (dense-masked) | top-1 sparse compute |
|---|---|---|---|
| E = 2 | +2.36 M (+10 %) | +5.7 (+6 %) | ≈ dense |
| E = 4 | +7.09 M (+31 %) | +17.0 (+19 %) | ≈ dense |
| E = 8 | +16.5 M (+72 %) | +39.7 (+45 %) | ≈ dense |
| ViT-B, E = 8 | +66.1 M (+75 %) | +158.6 (+59 %) | ≈ dense |

**Implementations.**
1. **Dense-masked.** Run every expert on every token and multiply by a gate that is zero for unselected experts. It is
   simplest and deterministic, and it is needed anyway for soft routing. Its cost is the table's "dense-masked" column.
   Use it for E ≤ 4 screens, and for the "all experts computed" control that measures the router's pure overhead.
2. **Gather/scatter loop** (no capacity limit, nothing dropped). Sort token indices by expert, then loop over E experts:
   `index_select` → FFN → `index_add_` with the gate weight. With E = 8 and 9,608 tokens, each expert gets about 1,200
   tokens, which is still a large enough matmul for the 4080. The overhead is about 2E small kernel groups per layer.
   **Recommended default for top-1 and top-2.** Expected overhead, an estimate **to be measured**: a few percent of step
   time with 2 MoE layers. Use no capacity factor; at 9,608 tokens on one GPU, dropping tokens buys nothing.
3. **Grouped matmul** (`torch._grouped_mm` in recent PyTorch, or MegaBlocks). Check availability and support on sm_89
   before relying on it; this was not verified here. At E ≤ 8 and 2 layers it is unlikely to beat the loop by enough to
   matter.
4. **Image-level routing** (A, B, and C-image). Group the 8 images by expert and run each group, or compute all experts
   for heads that are tiny (the scale MLP: computing all K is free).
5. **Soft MoE, per image.** Dispatch and combine cost 3·n·S·d MAC per layer: 1.66 GMAC (3.3 GFLOP) for S = n = 1,201 slots
   at ViT-S, which is more than the FFN itself. With S = 256 slots it is 0.71 GFLOP plus 0.6 GFLOP of expert work, but
   every token then receives only slot mixtures: **an information bottleneck for dense prediction** (our analysis). So use
   Soft MoE only **alongside** the kept dense FFN (shared expert), never in place of it.
6. **Expert Choice.** Define the group as one image (1,201 tokens), never the batch. Otherwise batch-1 inference differs
   from batch-8 training.

**What to measure, per run:**
- Step time with CUDA events after warm-up, for training and for batch-1 and batch-8 inference.
- `torch.cuda.max_memory_allocated` peak.
- The same model with identical experts and a uniform router, which separates router and dispatch overhead from expert
  FLOPs.
- Tokens per expert per layer (histogram), the router entropy of the mean usage and the mean per-token entropy, and dropped
  tokens (0 if dropless).
- The z-loss and balance-loss values, expert weight divergence ‖W_e − W_0‖/‖W_0‖, and pairwise expert output cosine or
  CKA on the same tokens.
- Active parameters, counted as shared + k/E of the routed parameters for top-k; all of them for soft routing.

**Measurement caveat from `FINAL_REPORT.md`:** the 4080 was shared during the last latency rows, so take timings when no
other job runs.

## 4. Recommended first screens (ViT-S, 8,000 steps, batch 8, about 1 h each on the 4080)

**Shared rules** (suggested, to be fixed in PREREG before any run):
- Same data, sampling (6 ARKit + 2 Hypersim), augmentations, learning rates and steps as `detail12_moge5_blur`. New
  routers and heads use the new-part learning rate 2e-4; copied experts use the encoder rate 1e-5 unless the arm says
  otherwise.
- One fresh dense baseline with the MoE code path switched off, to prove the new code does not regress.
- **Primary read-outs:** shape (scale-aligned AbsRel) and size (|median log ratio|), plus raw, all under protocol U; K as
  secondary.
- **Seed noise:** the raw seed spread is 0.187–0.202, so one-seed raw differences under about 0.01 are not evidence. Screen
  on seed 0, advance only arms that pass a registered bar on shape or size, and confirm with seeds 1–2.
- Dev photos only; the sealed sets are not touched.

### A. Metric scale experts (cheapest; start here)

Shared trunk and decoder. K copies of the scene-MLP scale output: either s0 only, or s0 plus focal as an arm.

| arm | description | extra parameters / compute |
|---|---|---|
| A1 | Soft image-level mixture, K = 4. Router Linear(768 → 4) on the pooled LayerNorm features. s0 = Σ w_k s0_k in log space. | about +0.3 M / ≈ 0 |
| A2 | Top-1, K = 4. Straight-through or Gumbel top-1 with the renormalised weight; balance loss weight 1e-2 over the batch; z-loss 1e-3. | same |
| A3 | Router trained on dataset id (ARKit / Hypersim) with a cross-entropy term, as in ZoeDepth R.2. Deployable, since labels are used only in training. | same |
| A4 | K ∈ {2, 8} of the winner. | |

**Controls:**
- **A-ens:** uniform average of K heads with no router (ensembling without conditioning).
- **A-wide:** one scale head with hidden 512 instead of 128 (matched parameters).
- **A-rand:** a frozen random router (conditional but unlearned).

All of these are free in compute, so parameters and compute are matched by construction, and only "learned routing" vs
"more parameters" needs separating.

**Predicted failure modes:**
- The router learns real vs rendered and nothing else.
- The soft router goes uniform, so the model equals A-ens.
- No change in size error. ZoeDepth's two-head gain (0.081 → 0.077 REL) came from indoor vs outdoor, whose scale ranges
  differ far more than ARKit vs Hypersim. Its unlabelled router was much worse than the labelled one.

### B. Geometry decoder experts

Keep the trunk, project, fusions.2 and fusions.1. The experts are K copies of the final head's depth branch (conv3×3
64 → 32 + GN + SiLU, conv1×1 32 → 1). The shared 144-channel convex-upsampling mask is kept. Each expert adds about 0.71
GFLOP and about 19 k parameters.

| arm | description |
|---|---|
| B1 | Image-level soft routing from the pooled tokens, K = 4. |
| B2 | Spatially varying routing: a per-pixel softmax over K from a conv1×1 on the 64-channel 120×160 features, with temperature τ (MoE3D style). **The most promising B arm** (hypothesis): the measured shape gap is partly at edges (12 % real, 50 % rendered; `FINAL_REPORT.md` §5), and per-pixel selection between hypotheses is exactly MoE3D's edge mechanism. |
| B3 | Bigger experts: K = 2 copies of fusions.0 + head (5.8 + 0.9 GFLOP each). Image-level top-1 (compute ≈ dense) vs soft (compute ×2). |

**Controls:**
- **B-wide:** head hidden channels 32 → 32·K (matched parameters, same compute as soft B1/B2).
- **B-ens:** uniform average of the K heads.
- **B-randgate:** a frozen random per-pixel gate (same parameters and compute as B2; no learned routing).
- **B3-dense:** fusions.0 widened to match the parameters.

**Predicted failure modes:**
- B2's gate becomes a smooth position map or a near-uniform blend, so it equals B-ens.
- Gains in edge-band error that do not show in AbsRel.
- B3 overfits.

**Report the edge-band shape error separately**, using the Stage 18 bands.

### C. Transformer experts (upcycled DINOv2 FFNs)

MoE in the FFN of **blocks 11 and 12 only** (1-based). The router is a linear layer on the LayerNorm-ed token (token
routing) or on the class token (image routing). It uses the new-part learning rate, z-loss 1e-3 and Switch balance 1e-2
over the 9,608 tokens of the batch. The router is computed in fp32.

**Stage 1 (E = 4):**

| arm | description |
|---|---|
| C1 | Copies, top-1 token routing, renormalised. |
| C2 | C1 with the function-preserving shared expert (½ shared + ½ routed; section 2). |
| C3 | Top-2 with the shared expert. |
| C4 | Soft MoE residual next to the kept FFN: S = 256 slots, L2-normalised. |
| C5 | C2 with an expert learning rate of 1e-4. Tests whether the experts fail to diverge at 1e-5; experts only, the rest of the encoder stays at 1e-5. |

**Stage 2:** E ∈ {2, 8} and image-level routing for the best Stage 1 arm.

**Controls, which separate the three explanations:**
- **More parameters:** C-widen, dense FFN hidden widened E× in the same blocks by duplicating hidden units and dividing
  W2 by E. This is function-preserving (Net2Net-style), with the same total parameters as the MoE and E× the FFN compute.
  It doubles as the **total-parameter-matched dense model** and, for soft or dense-masked routing, the
  compute-matched one.
- **Conditional computation:** C-hash, a fixed random or hash routing of tokens to the same E experts. Same parameters
  and same active compute as top-1; only the learned router is missing. If C1 or C2 ≈ C-hash, the router adds nothing.
- **More compute:** C-widen2, the FFN widened 2×, which matches top-2's active compute. Compare C3 against it.
- The dense baseline at the same 8,000 × 8 samples covers equal data exposure. Top-1 has ≈ dense compute, so for top-1
  equal data also means about equal compute. Report measured step time, not only FLOP.

**Predicted failure modes:**
- The experts stay near copies at 1e-5, so MoE ≈ dense. C5 and the divergence metric detect this.
- Routing follows token position (V-MoE early layers) or real vs rendered.
- Collapse to one expert if the balance weight is too low.
- Overfitting on 24–42 k homogeneous photos (ST-MoE): watch the train-vs-dev loss gap.
- C1 (no shared expert) may be less stable than C2, as in ViMoE.

**Budget:**
- Stage A: 3 arms + 3 controls ≈ 6 h (ViT-S, seed 0).
- Stage B: 3 + 4 ≈ 7 h.
- Stage C: 5 + 3 ≈ 8 h, then Stage 2.
- Confirm the survivors on ViT-B (about 1.75 h per run) with two more seeds.
- Combine A + B + C only if at least two survive individually, with leave-one-out ablations.

## 5. Evidence of specialisation on our data, and cheapest added diversity

**Would count as evidence** (each compared against the same statistic for C-hash, B-randgate or A-rand, and a
permutation null):
1. **The routing carries information beyond the dataset label.** Measure the mutual information between the expert choice
   and the metadata within each dataset:
   - near/far: the median-depth tercile of the photo or the depth bin of the pixel;
   - complexity: label depth-gradient energy or edge density;
   - surface type: normals from the labels.
   Measure it on dev photos.
2. **Causal dependence.** On dev photos, forcing the wrong expert, or a random router at evaluation time, degrades the
   metric by more than the seed spread. Dropping the most-used expert hurts more than dropping a random one.
3. **Consistency.** The same routing structure appears in two seeds (expert identity up to permutation, matched by the
   Hungarian method on usage profiles). Low flip rate between steps 6,000 and 8,000.
4. **Accuracy.** A gain over C-hash and over C-widen in shape or size, in the same direction in both seeds.

**Inconclusive on this data:**
- Routing that separates ARKit from Hypersim. The rendering style separates them trivially; this tells us nothing about
  cameras or scenes.
- Early-layer routing by patch position, which is generic (V-MoE).
- Balanced usage with near-identical experts.
- Any claim about indoor vs outdoor (every photo is indoor) or about focal length. The dev set's focal range is narrow
  (ARKit devices and Hypersim's default camera; the exact range should be tabulated from the labels before claiming this).
- A null accuracy result on ViT-S / 8,000 steps. V-MoE needed at least 30 M images to use extra capacity from scratch, and
  ST-MoE saw sparse models lose on tiny fine-tuning sets. **A null result here does not show MoE fails at scale.** It
  shows MoE does not pay at this data and budget.

**Cheapest ways to make the test informative** (suggestions only; nothing was downloaded):
1. **Free: focal diversity from the photos we already have.** Random crop-and-resize zoom of 1×–2× with intrinsics updated
   (Depth Pro 2 used 60–100 % crops) spreads fx/W by about 2×. Rotations or aspect changes with consistent K are another
   option. This is the only way to test "focal experts" without new data. Keep a dev subset at native crop as well.
2. **Cheap: a small metric outdoor training slice** of a few thousand frames from a LiDAR or synthetic outdoor source.
   Exposure rules in AGENTS.md §10 restrict *evaluation* use of KITTI, Virtual KITTI 2, DDAD, TartanAir, DIODE and others,
   not training use. Any generalisation claim then still needs a new cohort with group IDs. Check the licence and size
   against the 4080's disk and the ledger first.
3. **Cheap: more rendered variety with different cameras.** The previously fetched tilted-lens Hypersim set (about 3.6 GB,
   deleted at close, re-fetchable with `remote/tilt_data.py`) adds camera variation within the rendered domain.
4. **Priority order, if only one is possible:** (1) first, since it costs nothing and targets the camera question directly;
   then (2), because indoor/outdoor is the only split where published depth experts (ZoeDepth) showed a gain.

## 6. Bottom line (inference from the sources, not measured on our model)

- **A** is nearly free and directly testable. Expect a null on indoor-only data.
- **B2** (per-pixel experts) has the one mechanism-level reason to help our measured shape gap at edges.
- **C** has the best external support (GMoE, ViMoE, MoRE on small or fine-tuning data, all upcycled with the last one or
  two blocks converted and, in ViMoE, a shared expert). It also carries the largest risk that 8,000 steps at lr 1e-5 is
  too little for the experts to diverge.

In every case, the learned-versus-random router control is the one that decides whether "conditional computation" (as
opposed to parameters or compute) did anything.
