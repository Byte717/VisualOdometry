# Looped transformers and recurrent refinement for monocular METRIC depth: literature and first screens

Written 2027-01-02 for brief D, part 1. Extends `../recurrent_depth_20261228/LITERATURE.md` (Deja View, RAFT, bViT,
RAPTOR, Solv3R, Metric3D v2, MoGe-3, iso-depth scaling, Closing the Loop). Those are repeated here only where a new detail
was read. No training was run for this note.

**Reading labels (honest):**
- [full]: the arXiv HTML or PDF text was fetched this session through a summarising fetch tool. Numbers were not
  line-checked against tables unless marked "checked".
- [abs]: the abstract page only.
- [snip]: a search-result snippet only.
- [prior]: from the earlier note, not re-read.
- [mem]: from the reviewer's background knowledge, not fetched this session. Verify before citing.

## 0. What our own record already says (local files)

- `recurrent_depth_20261228/SPEC.md`: the earlier reference was 8 DINOv2-S blocks, 15.84 M. Its tied core (`variants._Core`)
  ran 2 new transformer blocks, width 256, on 300 pooled tokens for T = 4 passes. The state was H (tokens), q (relative
  log depth) and s (log scale). The encoder tokens E were re-injected at every pass, there was a zero-initialised output
  LayerNorm, the output was bit-identical to the reference at step 0, and only the final pass was supervised.
- Measured arms: once (T = 1, 17.52 M), shared (T = 4, 17.52 M) and untied (T = 4, 22.56 M). The looped encoder
  `detail_loop` repeated blocks 5-8 with a tanh gate and was compared with the real blocks 9-12.
- Results as the owner gives them: raw AbsRel 0.2729 (shared) against 0.2688 (single pass), so no difference.
  `NEXT_EXPERIMENTS.md` (one seed, RTX 4080): base 0.269, looped ×4 0.270. Scale-fixed error was 0.157 against 0.152,
  and NYU was 0.274 against 0.259.
- No untied, `detail_loop` or per-pass (rollout 1/2/4/8) result was found in the Mac copy of that folder. Treat them as
  **not available** rather than negative.
- The current baseline `detail12_moge5_blur` (ViT-S 22.94 M, 88.85 GFLOP) uses 12 blocks and taps 2/4/6/12. One ViT-S
  block at 1,200 tokens costs 1.775 M parameters and 6.466 GFLOP (ARCHITECTURE.md §1). Global scale `s0` comes from an
  MLP on [CLS, mean token] of block 12. The decoder controls only the shape, because the map mean is removed.
- Seed spread of raw error is 0.187-0.202 (ViT-S). A one-seed difference under about 0.01 is not evidence.

## 1. Prior work

| work (link) | what was done | scale (model / data) | measured result | read |
|---|---|---|---|---|
| **Deja View** https://arxiv.org/abs/2605.30215 | DINOv2-B (trained at 0.1× lr) feeds one looped multi-view block. Channel scales on attention, MLP and output: s = 1 + MLP(sinusoid(t_k, t_k+1)), with the MLP zero-initialised. No input re-injection. Only the final state is supervised. K ~ Beta(2,1) scaled to [8,16] | 200 k + 40 k iterations, multi-view | Shared beat 16 independent blocks with the same data and compute (Rel-L2 0.040 against 0.056; AUC@3 33.3 against 23.0). Quality rises from k = 1 to 16. AUC@3 peaks near the trained K. Rel-L2 holds to about 30 steps and then collapses from unbounded growth of some channels. Re-injection variants did not prevent this | [full] |
| **Solv3R** https://arxiv.org/abs/2611.02857 | Fine-tunes Deja View's block as a stationary operator. u = U(z^k + W·LN(z^0)), with W zero-initialised. z^{k+1} = ρ·u/RMS(u), where ρ = 0.85 is the final RMS of Deja View. Constant gates are initialised at the mean of Deja View's 16 step gates. Each step runs 16-40 no-gradient calls, then 8 calls with gradient. With p = 0.15 it adds state noise or resets views. Final-only loss plus distillation | 117 M, encoder and heads frozen | AUC@5 is 77.2 at 16 calls, 79.1 at 128 and 78.8 at 1024. Removing input injection, state normalisation or random depth gives **0.0 at 1024 calls**. Step-conditioned gates give 71.5 → 23.5. No untied baseline | [full] |
| **LoopViT** https://arxiv.org/abs/2602.02156 | One weight-tied core of L hybrid layers (RMSNorm attention with RoPE, plus a ConvGLU with a 3×3 depthwise convolution). z_{t+1} = M(z_t + e_t), where e_t is a learned step embedding. Past the trained range the last embedding is reused. Trained at a fixed T (e.g. 12) with final-only loss. Stops when the mean pixel entropy falls below 0.05 | 3.8-18 M, ARC-AGI with RE-ARC | ARC-AGI-1 pass@2 is 65.8 (18 M), against 54.5 for the 18 M feed-forward VARC. **No compute-matched untied control**, and no re-injection or step-embedding ablation. Extrapolation beyond the trained T is not reported | [full] |
| LoopSight https://arxiv.org/abs/2611.28575 | LoopViT plus a gated prediction memory: a separate read-out state, cross-attention gated writes per patch and channel, and an "asymptotic loop encoding". Loop count sampled from a truncated Gaussian | small, ARC, Sudoku, ImageNet | +6.6 points pass@2 over LoopViT-Small. Extrapolation not stated in the abstract | [abs] |
| LoopDVR https://arxiv.org/abs/2611.32067 | Groups of similar backbone layers and decoder layers share one block, initialised from the **last** layer of each group. The final backbone block stays untied. A zero-effect "loop adapter" (LN + MLP, α = 1, β = 0) follows each reuse. Distilled from DINOv3 | detection, instance segmentation and pose on COCO; S-X | 23-29 % fewer parameters for -0.4 to -0.8 AP (segmentation +1.0). Group-end init beat random, group-start and group-average. Adapters gave 50.9 against 49.4 AP. Equal-parameter shallower net: looping +3.0 AP. **Equal-FLOP untied (the original) still wins on detection** | [full, first 60 %] |
| LoFT https://arxiv.org/abs/2612.12494 | Video geometry with two weight-shared loops: feature aggregation over wider temporal windows, and a camera (pose and field of view) state fed back into features | 80 dataset sources | Best overall on three video benchmarks (as claimed). Init and extrapolation not in the abstract | [abs] |
| RD-ViT https://arxiv.org/abs/2605.03999 | A single looped ViT block with per-loop LoRA, "stable state injection", ACT and optional MoE | cardiac MRI segmentation, about 3-6 M | Dice 0.882 against 0.872 for a standard ViT (full data). Claims no degradation with more loops than trained (no numbers) | [abs] |
| RAPTOR https://arxiv.org/abs/2512.19941 | Recurrent block replay distilled from a ViT | NYUv2 among the tasks | Does not reach the untied ViT-B | [prior] |
| bViT https://arxiv.org/abs/2605.10661 | Shared and untied ViT blocks at equal FLOPs | ImageNet | Shared loses; the gap is small only at large width | [prior] |
| MiniViT https://arxiv.org/abs/2204.07154 | Weight multiplexing: shared weights plus small per-layer transforms, and distillation | ImageNet | Large parameter cut at a small accuracy cost; FLOPs unchanged | [mem] |
| Universal Transformer https://arxiv.org/abs/1807.03819 | One shared layer applied T times with a position-plus-step embedding added each step, and per-position ACT | algorithmic, bAbI, LAMBADA, MT | Gains on algorithmic and bAbI tasks; small on MT | [mem] |
| ALBERT https://arxiv.org/abs/1909.11942 | All-layer sharing plus factorised embeddings | BERT-scale | Far fewer parameters. At equal width, sharing costs accuracy; compute is not reduced | [mem] |
| Lessons on parameter sharing https://arxiv.org/abs/2104.06022 | M unique layers assigned to N positions by sequence, cycle or cycle-rev | WMT-scale MT | Claims efficiency in parameters and time; numbers not read | [abs] |
| Looped transformers for in-context learning https://arxiv.org/abs/2311.12424 | One looped block with the input re-added each loop. Loss on a window of the last b loops (from memory) | toy regression | Matches a standard transformer with under 10 % of the parameters. Stable past the trained loops (from memory; verify) | [abs]+[mem] |
| Reasoning with latent thoughts https://arxiv.org/abs/2502.17416 | A k-layer block looped L times against kL layers | synthetic tasks, LMs | Near-parity on reasoning. A reasoning-against-memorisation split; a looping-inspired regulariser | [abs] |
| **Recurrent depth (Geiping et al.)** https://arxiv.org/abs/2502.05171 | Prelude, recurrent core and coda. e is re-injected each step by concat plus adapter (better than addition at scale). s_0 ~ truncated N(0, 0.4). r ~ log-normal Poisson with mean 32. Backprop through the last 8 steps only. "Sandwich" RMSNorm | 3.5 B / 800 B tokens | Gains saturate by task (ARC-E: 49.1 / 65.1 / 69.5 / 69.9 at r = 4 / 8 / 16 / 32). GSM8K still improves at r = 64. **Failed runs**: hidden-state collapse, and a run whose core ignored its state (r = 1 equalled r = 32) | [full] |
| Ouro / LoopLM https://arxiv.org/abs/2510.25741 | Looped LM with an entropy-regularised learned exit | 1.4 B / 2.6 B, 7.7 T tokens | Matches dense models up to 12 B (claimed). Gains attributed to knowledge manipulation, not capacity | [abs] |
| Retrofitted recurrence https://arxiv.org/abs/2511.07384 | A pretrained non-recurrent LM converted to recurrent depth with a curriculum of recurrence counts | LM, maths | Beats plain post-training of the original at equal compute (claimed) | [abs] |
| Relaxed Recursive Transformers https://arxiv.org/abs/2410.20672 | Pretrained LM to a looped block (stepwise / average init, from memory) plus depth-wise LoRA | Gemma 2B → 1B | Recovers most of Gemma 2B; beats similar-size models | [abs]+[mem] |
| DeepLoop https://arxiv.org/abs/2607.13491 | Residual scaling for looped Post-LN: α = (2N)^½, β = (8N)^-½, N = unrolled depth | GPT-2 S/M | Reused blocks need stronger residual down-scaling than untied depth | [abs] |
| Iso-depth scaling https://arxiv.org/abs/2604.21106 | r loops count as about r^0.46 distinct blocks | LMs | see left | [prior] |
| End-to-end algorithm synthesis (Bansal et al.) https://arxiv.org/abs/2202.05826 | "Recall": the input is re-fed each iteration. "Progressive loss": no behaviour tied to an iteration number | mazes, prefix sums, chess | Extrapolates to harder inputs with more iterations. Names "overthinking", i.e. degradation with too many iterations | [abs] |
| ACT https://arxiv.org/abs/1603.08983 ; PonderNet https://arxiv.org/abs/2107.05407 | Learned halting: an ACT ponder cost; PonderNet a geometric prior plus KL | small tasks | Adaptive compute works; ACT is sensitive to the ponder-cost weight | [mem] |
| Mixture-of-Depths https://arxiv.org/abs/2404.02258 | Per-token top-k routing around a block; untied weights | LMs | Equal quality at fewer FLOPs per pass; not a loop | [mem] |
| Mixture-of-Recursions https://arxiv.org/abs/2507.10524 | A recursive block plus per-token recursion depth by a router | LMs | Claimed better than untied at equal compute in small LMs | [mem] |
| DEQ https://arxiv.org/abs/1909.01377 ; MDEQ https://arxiv.org/abs/2006.08656 | Fixed point of one layer; implicit backward pass | LMs; ImageNet, Cityscapes segmentation | Near-parity with constant memory; slow, solver-sensitive | [mem] |
| RAFT https://arxiv.org/abs/2003.12039 | ConvGRU that re-queries correlation each step; γ = 0.8 per-step supervision; tied beat untied | flow | see earlier note | [prior] |
| RAFT-Stereo / IGEV https://arxiv.org/abs/2109.07547 , https://arxiv.org/abs/2303.06615 | Same scheme for stereo. IGEV initialises from a geometry volume, so fewer iterations are needed | stereo | Late iterations change little; pruning them is proposed (https://arxiv.org/abs/2602.20496 [snip]) | [mem] |
| Metric3D v2 https://arxiv.org/abs/2404.15506 | ConvGRU refining canonical depth and normals | large mixed metric data | Best 4-8 steps | [prior] |
| **IEBins** https://arxiv.org/abs/2309.14137 | GRU optimiser at 1/4 resolution. Hidden state from the decoder. Each stage narrows elastic depth bins (16 bins). K = 6 stages, with a loss summed over all stages | Swin-L, NYU / KITTI | NYU AbsRel 0.095 (same net, regression, no optimiser) → 0.087 (IEBins); RMSE 0.337 → 0.314 (Table 5, checked). Appendix: almost no change beyond 6 stages. **Confounded**: bins, extra parameters and compute; no equal-compute control | [full PDF, text extracted] |
| R-MSFM (ICCV 2021) https://openaccess.thecvf.com/content/ICCV2021/html/Zhou_R-MSFM_Recurrent_Multi-Scale_Feature_Modulation_for_Monocular_Depth_Estimating_ICCV_2021_paper.html | Parameter-shared decoder updates inverse depth at a fixed resolution; 3 or 6 updates | self-supervised KITTI, ResNet-18 | Small and fast; state of the art on KITTI at the time (claimed) | [snip] |
| IronDepth https://arxiv.org/abs/2210.03676 | Single image: iterative depth propagation guided by predicted normals and their uncertainty | NYU / ScanNet | Detail and consistency gains (numbers not read) | [snip] |
| MoGe-3 https://arxiv.org/abs/2607.17967 | Shared sparse residual loop | large | Detail improves; global metrics barely move | [prior] |
| Diffusion depth: DDP https://arxiv.org/abs/2303.17559 , Marigold https://arxiv.org/abs/2312.02145 | Iterative denoising of depth. Marigold is affine-invariant | NYU / KITTI; SD-based | More steps help a little and saturate early; scale comes from outside (from memory) | [mem] |
| DepthFormer https://arxiv.org/abs/2203.14211 , BinsFormer https://arxiv.org/abs/2204.07120 | DepthFormer: transformer and CNN fusion, **not looped**. BinsFormer: stacked untied query-decoder layers with per-layer auxiliary supervision | NYU / KITTI | Listed because the owner named them; neither is weight-shared recurrence | [mem] |
| FocusAnchor https://arxiv.org/abs/2611.32970 | Iterative **scale** refinement of a depth prior using focus cues | zero-shot metric | ZEDD AbsRel 0.485 → 0.110 (first scale iteration) → 0.089 (4 iterations) | [snip] |
| VIMD https://arxiv.org/abs/2509.19713 | GRU refines per-pixel scale against visual-inertial points; 3 steps | monocular + IMU | Works with 10-20 metric points per image | [snip] |

Searches for "looped transformer + single-image (monocular) metric depth" found nothing. The closest are multi-view (Deja View,
Solv3R, LoFT), detection and segmentation (LoopDVR, RD-ViT) and detail refiners (IEBins, Metric3D v2, MoGe-3). This is
a limited search, not proof of absence.

## 2. Stability beyond the trained count, and starting from pretrained weights

### 2.1 What keeps long rollouts stable (the evidence, strongest first)
1. **Input re-injection, with normalisation and random depth: all three are needed.**
   - Solv3R: removing any one gives 0.0 AUC at 1024 calls.
   - Deja View: re-injection alone did not stop the collapse past about 30 steps. Re-injection is necessary, not sufficient.
   - Geiping et al.: concatenation plus adapter beats addition.
   - Bansal et al.: "recall" is the same idea.
2. **Bound the state.** Reported failures are norm growth (Deja View) and token collapse (Geiping bad run 1). Fixes that
   were reported: a fixed-RMS rescale of the whole state (Solv3R ρ·u/RMS(u)), and sandwich norms (Geiping et al.,
   "required"). A convex GRU update also bounds the state (hidden state in [-1, 1]).
3. **Random iteration counts in training.**
   - Geiping et al.: log-normal Poisson counts with truncated backprop over the last 8 steps.
   - Solv3R: 16-40 no-gradient steps, then 8 with gradient.
   - Deja View: Beta(2,1) over [8,16]. This still collapsed past about 2× the maximum.
   - LoopSight: a truncated Gaussian.
   - Solv3R's no-gradient prefix is what makes "continue from any state" a trained behaviour.
4. **Stationary operator (no step index), or a clamped one.**
   - Solv3R: step-conditioned gates fell 71.5 → 23.5 from 16 to 1024 calls; constant gates gave 78.8.
   - LoopViT reuses its last step embedding past training.
   - Inference: **iteration embeddings and extrapolation pull in opposite directions.** If step conditioning is used, make
     it saturate (e.g. a function of min(t, T_train)) or condition on "remaining budget" only when K is fixed.
5. **Perturbation training.** Solv3R adds state noise and state resets: 61.7 against 78.8 at 1024 calls without them.
6. **Residual down-scaling for reused blocks** (DeepLoop). Untied DeepNorm rules under-scale tied visits.
7. **Halting.** LoopViT uses an entropy threshold. Solv3R stops on a relative-change threshold γ = 0.02. ACT and PonderNet
   learn to halt. For a depth regressor the natural stop is ‖Δ log Z‖ below a threshold.
8. **"Overthinking" is real** (Bansal et al.; Deja View's AUC@3 peaks near the trained K). Extrapolation must be
   measured, not assumed.

### 2.2 Starting a loop from a pretrained, non-looped network
- **Identity-at-start (our existing pattern).** The added recurrence writes h ← h + g·(F(·) − h), with g = tanh(0) = 0 at
  initialisation, or ends in a zero-initialised LayerNorm or LayerScale. Iteration 1 then equals the pretrained network
  exactly; our earlier core was bit-identical at step 0.
  - Known risk: Geiping et al.'s bad run 2, where the model learns to ignore the state. A zero gate can sit in the same
    basin: gradient to g is non-zero, but small if F(h) − h is small.
  - Monitor g, the loop's share of the update norm, and the error per pass.
- **Replace-and-tie** (LoopDVR). Tie blocks i..j to one block initialised from the **last** block of the group. This was
  better than first, average or random in LoopDVR. Insert zero-effect adapters (α = 1, β = 0) per reuse. This cuts
  parameters, but the first pass is no longer the pretrained network. Expect a drop that fine-tuning must recover.
- **Relaxed sharing.** Per-loop LoRA (Relaxed Recursive Transformers; RD-ViT) and per-loop adapters (LoopDVR) give
  iteration-specific capacity at small parameter cost. Both also break strict stationarity (see 2.1 point 4).
- **Distil or curriculum.**
  - RAPTOR distils the untied ViT into the loop.
  - Retrofitted recurrence raises the recurrence count over training.
  - Solv3R starts from a trained looped model and sets constant gates to the mean of its step gates. It does not claim
    iteration 1 equals the original.
- **Specific to DINOv2 (inference, not measured).** Re-applying block 12 to its own output is off-distribution: block 12
  never saw its own output as input. The zero gate hides this at the start. Re-injecting the pre-loop tokens
  (W·LN(h_0), with W zero-initialised) gives the block a fixed anchor, as in Solv3R.

## 3. Attribution: recurrence against more compute against more parameters

Notation: B = added block(s) (one DINOv2-S block: 1.78 M parameters, 6.47 GFLOP at 1,200 tokens); K = passes.

| arm | parameters | inference FLOPs | what it isolates |
|---|---|---|---|
| A0: baseline, 8k steps | P | C | reference |
| A0+: baseline trained for the same **training** FLOPs as the loop arm (more steps) | P | C | "spend the compute on data exposure instead" |
| T1: loop module present, K = 1 (same parameters as T_K) | P + p | C + c | adding a module without extra passes |
| **T_K**: tied, K passes | P + p | C + Kc | recurrence |
| **U_K**: K untied copies, each initialised like T_K's block, same gates | P + Kp | C + Kc | the value of the extra parameters at equal compute |
| W_K: the same extra FLOPs spent elsewhere (e.g. more tokens or a wider decoder) | ~P | C + Kc | whether any compute sink helps |

- Recurrence beyond compute: T_K against U_K. LoopViT, RD-ViT and LoopDVR never ran this exact control. Deja View did
  (shared won, multi-view). bViT did (untied won, ImageNet).
- Compute at fixed parameters: T_K against T1.
- Parameters at fixed compute: U_K against T_K.
- Better than training longer: T_K against A0+.
- The clean question is "T_K > U_K". Because "T_K ≈ U_K > T1" would mean it is the compute, not the sharing.

**Pitfalls**
1. **Initialisation confound.** If U_K copies block 12 K times while T_K ties block 12, the starts are identical. If U_K
   uses blocks 9..12 and T_K repeats 12, the comparison tests pretrained content, not tying. Use the same source block
   for every copy.
2. **Effective learning rate.** A tied weight's gradient is a sum over K visits. Adam normalises the size, but noise and
   direction differ; DeepLoop argues that residual scaling must change. Either give T_K and U_K the same lr grid (2 values),
   or report that one lr may favour one arm.
3. **Supervision changes compute.** Decoding at every pass adds (K − 1) decoder and loss passes per step. If T_K gets
   intermediate supervision, give U_K the same (it can decode after each untied block) so training FLOPs match.
4. **Variable K makes U_K undefined beyond its depth.** Extrapolation is a T-only property. Compare T_K at K' > K against
   U_K at K and against T_K at K, not against nothing.
5. **Inference against training FLOPs.** Truncated BPTT makes training cheaper than inference for long rollouts. Report
   both, plus wall-clock and peak memory (a K-pass backward stores K activations unless checkpointed).
6. **Seed noise.** About 0.015 raw range across three seeds. A single-seed screen detects only large effects; use the
   existing three-seed rule (paired seeds, room-resampled intervals).
7. **Selecting K on development photos**, then reporting on the same photos, is selection bias. Fix K before the run,
   or treat it as a hyperparameter with its own held-out check.
8. **The added module must start as the identity in every arm.** Otherwise "T1 worse than A0" mixes disruption with
   capacity.
9. **Parameter counting.** Include gates, adapters, step embeddings and re-injection projections. Per-loop LoRA makes
   "tied" partly untied.
10. **Read the per-pass curve only if passes are decodable.** With final-only supervision, intermediate states need
    not be valid depth (Deja View decodes once). An "anytime" curve then measures nothing.

## 4. Recommended first screens (ViT-S, 8,000 steps, batch 8, seed 0 screen, then three seeds for passers)

Base for every arm: `detail12_moge5_blur` with unchanged data, losses, learning rates and evaluation. New modules start
as the identity. Costs are estimated from the per-block FLOPs in ARCHITECTURE.md; the ConvGRU cost is the reviewer's
arithmetic, not measured. The baseline ViT-S seed 0 took 3,518 s.

**S1. Encoder-tail loop: block 12 as a stationary refiner (placement: encoder output).**
- Update: h_{t+1} = N(h_t + g ⊙ (F12(h_t + W·LN(h_0)) − h_t)), for t = 1..K−1.
  - h_0 = output of pretrained block 12.
  - g: per-channel, zero-initialised.
  - W: zero-initialised.
  - N: fixed-RMS rescale to the RMS of h_0 (Solv3R style).
- Tap 12 and the pooled scale input are read after the last pass.
- Arms: T4 (+19.4 GFLOP, about +22 %, +0.15 M parameters) and U4 (3 untied copies of block 12, +5.3 M). Add T1 only if
  T4 or U4 passes.
- **Why this placement first:** it is the only placement whose extra compute feeds the global-scale head (block-12 pooled
  tokens) as well as tap 12. Taps 2/4/6 and the pretrained low-level features are untouched.
- Prediction: |Δraw| < 0.01, i.e. a null, as in bViT, RAPTOR and our 8-block result. If anything moves, expect U4 ≥ T4.
- Failure modes:
  - g stays near 0, so the loop is ignored.
  - Tap-12 drift hurts shape.
  - Instability at K > 4 without N.

**S2. Decoder ConvGRU refinement: recurrent geometry refinement with the previous depth (placement: decoder).**
- Placement: at 60 × 80, after `fusions.1`.
- Hidden state h_0 = tanh(conv(decoder features)).
- Fixed context = decoder features at 60 × 80 plus the projected tap-12 features, computed once (this is the "original
  image features" input).
- Input per step = [current field F_t (log focal-normalised depth, mean removed) at 60 × 80, its gradients, the context].
- Output per step: ΔF_t = conv(h) (zero-initialised), and Δs_t = MLP(mean-pool h) (zero-initialised). This is the scale
  update; it lets us test whether iteration touches scale.
- Convex upsampling of the final F to full resolution, as now.
- Training: K ~ Uniform{1..6} per batch (expected mean 3.5). Gradient through all steps (the state is small). Loss at
  every step with RAFT weights γ^(K−t), γ = 0.8.
- Arms:
  - T (tied GRU).
  - U (6 untied GRUs; with random K, the untied arm runs its first K modules).
  - T with final-only loss.
- Estimate: about 3 GFLOP and 0.3 M parameters per step at 64 channels (about +3 % FLOPs per step).
- Evaluate at K = 0, 1, 2, 4, 6, 8, 16, 32.
- Prediction, from the literature (IEBins 8 % on NYU, though confounded; Metric3D v2 uses 4-8 steps; MoGe-3's global
  metrics are flat):
  - Shape error may fall 1-3 %.
  - Size error unchanged.
  - Gains saturate by K = 4-6.
  - Beyond the trained K, stable only if the update is convex (GRU) and the context is re-read each step.
- Failure mode: it duplicates what `fusions.0` already does, because our decoder is already multi-resolution, so the gain is
  zero.

**S3. Revival of the token-level recurrent core on the 12-block base (placement: between encoder and decoder).**
- Run only as one arm that fixes what the 8-block test lacked:
  - per-pass supervision of q and s (decode at each pass);
  - K ~ {1..6};
  - re-injection as concat plus adapter;
  - the RMS state norm.
- Against its untied twin.
- Prior: the null of 0.2729 against 0.2688. Cheap (300 tokens) but low expected value. Queue it after S1 and S2.

**S4. Iteration conditioning (on whichever of S1 or S2 passes).**
- Arms:
  - stationary (none);
  - step embedding clamped at T_train;
  - Deja View-style gates s = 1 + MLP(embed(t/K)), zero-initialised.
- Prediction, from Solv3R: step conditioning helps in range a little, and hurts at K ≫ T_train.

**S5. Variable-K training and extrapolation (on the passer).**
- Train with random K as in S2 and the no-gradient prefix of Solv3R.
- Report error at K = 1..32 plus the halting rule ‖ΔF‖ < ε.
- Pass criterion for "inference-time scaling": error at 2·T_train ≤ error at T_train, across three seeds.

**S6. Mid-encoder loop (blocks 7-9 looped; placement: intermediate features).**
- Lowest priority. It alters taps 6 onward and the pretrained block 10-12 inputs: the most disruption to DINOv2 for the
  least evidence. Only if S1 shows tied ≥ untied.

**Decision rule (same as the project's existing bar):**
- ≥ 5 % relative raw gain on both development sets.
- Three paired seeds, with a room or scene 95 % interval excluding zero.
- Shape and size not worse.
- At equal **training** FLOPs against A0+, and T_K ≥ U_K for "recurrence" to be credited.

**Which is most likely to help a METRIC model (inference from the literature, not measured).**
- S2 is the placement with the best precedent in monocular depth: IEBins, Metric3D v2, R-MSFM, IronDepth.
- Its likely benefit is shape and detail, which is where our model trails the MoGe-2 copy (3-6 %). It does not help
  scale; we already lead on scale.
- S1 is the only placement with a path to scale, but it has the weakest prior (bViT, RAPTOR and our null).
- The positive tied results (Deja View, Solv3R, LoFT, RAFT, FocusAnchor) all **re-read new evidence** each step: other
  views, correlation volumes, focus cues. A single image offers none.
- Expected overall outcome: a null or a small shape gain at +3-22 % FLOPs. **The dense, non-recurrent baseline stays the
  default unless S2 passes the rule.**

## 5. Does iteration lower GLOBAL SCALE error?

- **No single-image evidence was found.**
  - MoGe-3: refinement leaves global metrics flat [prior].
  - Metric3D v2's per-step scale was not found [prior].
  - IEBins reports NYU AbsRel/RMSE gains, but not separated into scale and shape.
  - Our 8-block test: raw error was unchanged while scale-fixed error moved 0.157 → 0.152. That points, if anything, to shape.
- **Iteration does fix scale when each step reads new metric evidence.**
  - FocusAnchor: focus cues, 0.485 → 0.089 over 4 scale iterations [snip].
  - VIMD: inertial points [snip].
  - Multi-view (Deja View, Solv3R) reports Sim(3)-aligned or scale-aligned metrics, so it is silent on scale.
- **Argument (ASSESSMENT.md §1).** Scaling the scene leaves the image unchanged. A loop over fixed single-image features can
  only re-express a prior that the single pass could also learn. Any scale gain would be optimisation or capacity, not new
  information. The U_K control tests exactly that.
- **Measure it anyway, cheaply.** Log size = |median log(pred/true)| and shape separately at every pass in S1 and S2
  (Δs_t is explicit in S2). If size falls with t while shape is flat, that would be new evidence, and the first found.
