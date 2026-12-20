# S7 protocol — frozen before any sample fetch or prediction

**Question.** Does a dense metric consensus (DMC) scale pathway beat MoGe-2 ViT-L's CLS scale pathway, ordinary fine-tuning and calibration, and does inverse-variance weighting add anything over uniform aggregation? This is a decision experiment. It is not a search.

## Cohorts (`groups.json`, fixed before fetching; roles in `cohort.py`)

| Role | Content | Used for |
|---|---|---|
| `train` | 80 ARKitScenes visits + 80 AV2 logs, 4 frames each (new, not S6) | fitting |
| `s6_train` | frozen S6 learning groups (160 frames) | fitting; the S6-recipe replication fits only these |
| `inner` | 8 + 8 further training groups (64 frames) | hyperparameter and epoch choice only |
| `dev` | 20 + 20 fresh MIX-dev groups (160 frames) | **primary ranking** (in-domain development) |
| `s6_dev` | frozen S6 dev groups (128 frames) | reproduction of historical findings only |
| `sun` | SUN RGB-D non-NYU, V6 dev bucket, ≤3 frames per capture-session proxy (218 frames, 150 groups) | independent-family check; never used for fitting or choice |

**Scene separation and checkpoint exposure are reported separately.**
- All roles are disjoint by physical group: visit, log or session proxy.
- MoGe-2 was trained on ARKitScenes and Argoverse 2. Every ARKitScenes/AV2 role is therefore *seen-family* for the checkpoint, and exact frame overlap is unknown. No generalization claim is made from them.
- SUN RGB-D is absent from MoGe-2's published training list, so it is an unseen family for MoGe-2. It is indoor only.
- Its V6 dev bucket was previously used by V6 to rank V6 candidates.
- V6 confirm and final buckets are never fetched.
- NYU is excluded.

## Model, inputs and conventions

- **Model and inputs.** MoGe-2 ViT-L, official weights (SHA-256 `280741fd…`), MPS fp32. RGB is resized to 896 px long side, antialiased. Labels are planar z in metres on a 384-px long-side grid (S6 `cache.inputs`). The regime is U (unknown intrinsics, MoGe's own focal/shift solver). The MoGe mask is applied, and no ground truth (GT) enters any prediction.
- **Relative depth.** `r = z + t` from `recover_depth`. The original metric depth is `exp(c)·r`, where `c` is the CLS scale-head output.
- **Token counts.** Untouched model at 1,200, 1,728 and **3,600 (MoGe default, resolution level 9)**. All scale pathways are fitted and evaluated on 3,600-token outputs. Decoder fine-tuning is trained on 1,728-token features, because 3,600-token decoder backpropagation measured 13.1 GB on a 16 GB machine. It is evaluated at 3,600 (primary) and 1,728 (secondary).

## Arms

**Untouched and calibration (fitted on `train` ∪ `s6_train`)**
- `L1200`, `L1728`, `L3600`: the untouched model at three token counts.
- `cal`: one global log-scale offset added to `c`. It is the median over training images of `log s* − c`.
- `cal_family`: the same, but fitted per dataset. It uses the dataset label, so it is a **diagnostic only, not RGB-only**.
- `cal_s6`: a global offset fitted on `s6_train` at 1,728 tokens. Used for the S6 reproduction.

**Scale target.** `log s* = median over GT-valid ∩ model-valid pixels of log(gt / r)`. It is used for training and calibration only.

**Decoder fine-tuning (all with 3 seeds)**
- `FT_s6`: the S6 recipe replicated on `s6_train`. 160 steps at batch 1, learning rate (LR) 2.5e−6, global + edge + scale losses.
- `FT_lo` and `FT_hi`:
  - Train on `train` ∪ `s6_train`, one pass at batch 4 (200 updates), warm-up 20 steps then cosine decay.
  - Trainable parameters are the neck and the points, mask and scale heads. The encoder is frozen (cached features).
  - **Full upstream objective per label type.** ARKitScenes uses type B (global, patch_4, patch_16, edge, metric_scale, mask). Argoverse 2 uses type C (global, patch_4, metric_scale, mask). `normal_map` is omitted because there are no GT normals.
  - LR 2.5e−6 (`lo`) and 2.5e−5 (`hi`, the published fine-tuning head rate).
  - No augmentation.

**Scale pathways on frozen 3,600-token MoGe-2 (all with 3 seeds)**
- `CLS`: the pretrained scale-head MLP trained on cached CLS tokens with MSE on log scale against `log s*`.
- **DMC head (new, ~1.6 M parameters).**
  - Input: encoder features plus projected CLS. Structure: 1×1 → 256, two 3×3 residual blocks, then 64 logits per token cell.
  - Support: uniform in log depth over [0.1, 200] m.
  - Target: the per-cell histogram of GT log depth, split linearly between adjacent bins (two-hot).
  - Cell valid when ≥50% of its label pixels are model-valid. Relative log depth per cell is the mean of `log r`.
  - Per-cell quantities: `μ_i = E_p[ℓ]`, `v_i = Var_p[ℓ] + Δ²/12`, and the local log-scale `l_i = μ_i − mean_cell log r`.
  - Uniform consensus: `ĝ_U = mean_i l_i`.
  - Weighted consensus: `ĝ_W = Σ w_i l_i / Σ w_i` with `w_i = 1/v_i`, clipped at 10× the per-image median weight.
  - Output depth: `exp(ĝ)·r`.
- DMC variants:
  - `DMC_ce`: cross-entropy only. Yields three paired readouts from the same head: `direct` (per-pixel `exp μ`, bilinear in log), `uniform` and `weighted`.
  - `DMC_U`: cross-entropy + |ĝ_U − log s*|, trained through the uniform aggregator.
  - `DMC_W`: cross-entropy + |ĝ_W − log s*|, trained through the weighted aggregator. **This is the pre-declared primary candidate.**
  - New-parameter LR, epochs and the `CLS` LR are chosen on `inner` only, from {3e−4, 1e−3} (DMC) and {1e−5, 1e−4, 1e−3} (CLS), with at most 40 epochs.
- **Weights cannot hide hard regions at evaluation.** Every arm is scored on every common-mask pixel. Weights come only from the predicted distribution, which is also bound by a proper scoring rule (cross-entropy).

## Metrics and uncertainty

- **Common mask.** Per cohort, the mask is the GT-valid pixels intersected with the valid pixels of every evaluated arm and seed.
- **Metrics.**
  - Raw AbsRel.
  - Signed and absolute median log(pred/gt).
  - Aligned AbsRel (oracle median ratio; diagnostic only).
  - Boundary F1: log-jump > 0.1, tolerance 2 px, on dense labels only (ARKitScenes, SUN).
  - Native coverage.
- **Aggregation.** Frames are averaged within scene and scenes within family. In-domain composites are the geometric mean of the ARKitScenes and AV2 family means. SUN is reported alone.
- **Intervals.** 4,000 hierarchical bootstrap draws resample scenes within family, and in each draw one training seed per fitted model. Arms that share one model share the draw. Point estimates are seed means, and the between-seed SD is reported. Intervals are descriptive and not multiplicity-adjusted.
- **Uncertainty calibration (DMC).**
  - Per-cell predicted SD vs `|μ_i − ℓ_gt,i|`, with Spearman correlation.
  - Coverage of the central 50% and 90% predictive intervals.
  - Effective sample size `(Σw)²/Σw²`.
  - Nominal global SE `√(1/Σw)` vs realized `|ĝ − log s*|`.
  - Bin-range coverage: the share of GT outside [0.1, 200] m.

## Pre-registered decisions

Effect `Δ = 100·(1 − arm/reference)` on raw AbsRel.

1. **FT gain survives calibration:** `FT_*` beats `cal` (or `cal_s6` on `s6_dev`) with a seed-inclusive 95% CI above 0.
2. **DMC beats the CLS pathway:** `DMC_W` beats both `CLS` and `cal` on `dev` with a CI above 0 and Δ ≥ 3%.
3. **Weighting matters:** `DMC_W` beats `DMC_U`, and `DMC_ce.weighted` beats `DMC_ce.uniform`. Each needs a CI above 0 and Δ ≥ 1%.
4. **Transfer:** criterion 2 also holds on `sun`, with no AV2 regression greater than 3%.
5. **GPU preparation** only if 2, 3 and 4 all hold and `DMC_W` is not worse than the best of `FT_*`. Otherwise the outcome is reject or inconclusive. Neither leads to a new architecture family.
