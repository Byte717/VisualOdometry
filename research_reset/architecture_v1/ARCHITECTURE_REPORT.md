# Session 6 — Real-scene architecture screen

**Choose MoGe-2 ViT-L at 1,728 tokens with ordinary fine-tuning.** It achieved **0.09885** common U raw AbsRel versus **0.10998** untouched, a 10.12% reduction on these development scenes. This is an adaptation result, not a fusion win. The sole GPU challenger is **L + frozen DA3-Metric concatenation**. It added a small signal relative to an equally sized interpolation adapter but still lost to ordinary adaptation. Run the short comparison only; there is no case yet for large-scale training.

## Decision evidence

**Strong-backbone challenge (S6e).** Post hoc transfer to the best untouched model after the B screen. One seed (73), same dev scenes, no new tuning. `XL_` in artifacts means L at 1,728 tokens, not a new backbone. All values below are single-RGB U. Raw = common metric AbsRel ↓; in/out = ARKitScenes/AV2 raw ↓; shape = common median-aligned AbsRel ↓; scale = absolute median log error ↓; F1 = raw ARKit boundary F1 ↑.

| L, 1,728 tokens | Raw | In | Out | Shape | Scale | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Pretrained | .10998 | .06307 | .19178 | .05843 | .06831 | .50031 |
| **Ordinary FT** | **.09885** | **.05711** | **.17109** | .05804 | **.05384** | .48849 |
| DA3 concat | .10024 | .05759 | .17448 | .05821 | .05853 | .49210 |
| Interpolation concat | .10093 | .05807 | .17540 | .05824 | .05918 | .48745 |
| Plain bins | .09985 | .05802 | .17185 | **.05796** | .05572 | .48978 |
| Ordered transport | .09990 | .05832 | .17110 | .05811 | .05516 | .48755 |

* FT vs untouched L: 10.12% relative raw reduction, paired scene-bootstrap 95% interval **[6.77, 13.53]%**. Most of the improvement was in metric scale. Shape changed little and edge F1 **fell**. There is no controlled evidence of a simultaneous improvement on all targets.
* DA3 vs interpolation: **+0.68% [0.39, 0.98]** raw reduction at identical initialization and 414,560 additional trainable parameters. Against FT: **−1.41% [−3.70, 0.36]**. The larger frozen encoder and its extra sampling remain bundled. The DA3 result supports a narrow test of whether more training can exploit that information, not adopting it now.
* Transport vs plain bins: **−0.04% [−0.62, 0.52]**; same 672,464 added parameters and supervision. No reproducible reason to pay for this arm next. Retain both implementations.

**B screen (S6c/d).** Full dev endpoints, same protocol as above, shared mask across the combined ranking/replication table. Secondary columns are seed 61 except where only 73 was run (†). Dashes = not run. Fixed `geo` = pixelwise geometric mean of B and L. Arm names and every score are in [endpoints](s6/resultsPaired/endpoints.json).

| Model | Raw 61 or fixed | Raw 73 | In | Out | Shape | Scale | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| B 432 pretrained | .14366 | — | .09392 | .21974 | .07810 | .07397 | .38311 |
| L 432 pretrained | .12667 | — | .08916 | .17995 | .06572 | .06240 | .39740 |
| B 1,728 pretrained | .13030 | — | .08682 | .19557 | .06900 | .07921 | .49334 |
| L 1,728 pretrained | .10998 | — | .06307 | .19179 | .05843 | .06831 | .50031 |
| B 2,592 pretrained | .13227 | — | .08727 | .20048 | .06923 | .08674 | .52536 |
| geo 432 | .12403 | — | .08152 | .18872 | .06853 | .05947 | .37353 |
| geo 1,728 | .11377 | — | .06810 | .19007 | .06009 | .07021 | .49281 |
| B FT 432 | .14029 | .13906 | .09688 | .20316 | .07744 | .07204 | .35324 |
| **B FT 1,728** | **.12627** | **.12521** | .08576 | .18592 | .06873 | .07462 | .47621 |
| Interpolation attention | .13903 | .13686 | .09641 | .20049 | .07729 | .07424 | .35469 |
| B tiles attention | .13932 | .13699 | .09665 | .20082 | .07726 | .07423 | .35922 |
| L concat | .13936 | — | .09674 | .20077 | .07726 | .07431 | .36949 |
| L gate | .13899 | — | .09643 | .20032 | .07726 | .07353 | .36236 |
| L attention | .13925 | .13733 | .09664 | .20067 | .07711 | .07411 | .36090 |
| DA3 concat | .13878 | .13749 | .09594 | .20075 | .07705 | .07380 | .35135 |
| Interpolation concat † | — | .13676 | .09347 | .20010 | .07642 | .07238 | .36824 |
| DA3 attention | .13892 | .13714 | .09615 | .20074 | .07706 | .07403 | .35684 |
| Depth Pro attention | .13891 | — | .09613 | .20074 | .07714 | .07437 | .36056 |
| Plain bins | .13911 | .13774 | .09591 | .20178 | .07730 | .07329 | .35652 |
| Ordered transport | .13902 | .13791 | .09602 | .20128 | .07734 | .07399 | .36192 |

**What the controls establish.** With ordinary B adaptation, increasing resolution reduced raw error by **10.00% [2.41, 16.71]** and **9.96% [2.23, 16.91]**. Denser tiles did not outperform just increasing the single-encoder resolution. Even B 2,592 improved boundaries further while slightly worsening raw error vs B 1,728. L at higher resolution substantially helped indoors but worsened untouched outdoor raw error. The fixed ensemble that won the procedural screen lost to L 1,728 here.

At 432 tokens, attention arms all add 374,112 trainable weights. DA3 vs interpolated B changed raw error reduction from +0.075% to −0.200% across seeds. B tiles and L tiles also failed to beat that control consistently. With simple concat (340,320 new weights), DA3 lost by 0.53% to interpolation on seed 73. Ordered vs plain bins changed sign (+0.065%, −0.122%). Depth Pro, gate and L concat were screened once. These are negative **short frozen-encoder** results; they do not rule out a stronger training recipe or native Depth Pro pyramid.

**Learning curves:** common U raw AbsRel on the fixed 32-image panel, one per dev group. Do not compare the panel values directly to the 128-image means. DA3 led briefly on L, then ordinary FT overtook it. This is why the GPU plan compares curves rather than selecting a favorable checkpoint.

| Arm and seed | 0 | 40 | 80 | 160 |
|---|---:|---:|---:|---:|
| B FT 61 | .12452 | .12319 | .12223 | .11765 |
| B high FT 61 | .10382 | .10125 | .10073 | .09747 |
| B + DA3 concat 61 | .12452 | .12280 | .11900 | .11410 |
| L FT 73 | .09420 | .09222 | .08804 | .08412 |
| L + DA3 concat 73 | .09420 | .09254 | .08488 | .08657 |
| L + interpolation concat 73 | .09420 | .09314 | .08508 | .08721 |
| L + bins 73 | .09420 | .09277 | .08682 | .08558 |
| L + transport 73 | .09420 | .09296 | .08673 | .08544 |

**Coverage:** 128/128 dev images, no failed predictions or excluded scenes. Of 6,917,261 labelled pixels, 6,908,071 were jointly valid in the paired B table and 6,908,096 in the L challenge. Masks include intermediate checkpoints on panel frames, so intervals only compare within a table. Native coverage averaged 100% ARKit and 99.02–99.18% AV2. F1 available on 58/64 indoor frames covering all 16 visits; six lacked sufficient evaluable jump support. No outdoor F1. The repeated seed uses the same scenes, not another independent cohort.

## What was actually compared

The question is whether a second pretrained encoder or distribution-guided decoder improves on spending the same opportunity on MoGe itself. This is a **development comparison**, not a zero-shot benchmark. [Frozen protocol](s6/PROTOCOL.md) · [pre-fetch group assignments](s6/groups.json) · [sample manifest](s6/frames.jsonl) · [per-frame audit](s6/audit.jsonl). The session 5 record and decoder equations below are historical.

```text
RGB, long side 896 ─┬─ MoGe-2 B full frame → X[768,18,24], CLS[768] ──────────┐
                    │                                                         │
                    └─ frozen tower → aligned V[1024,36,48] ──→ mix X,V       │
                         B / L: projected MoGe layer sum         ├→ ΔX + ΔCLS ─┤
                         DA3-Metric: mean of 4 pre-DPT taps      └→ centred    │
                         Depth Pro: overlapping patch ViT             Δfine   ↓
                                                               MoGe neck and heads
Alternative: B → point decoder + 48 log-depth bins → CDF-weighted messages → neck/CLS
All paths: predicted point map + learned scale → original unknown-focal solve → z (m)
```

Shapes omit batch and transpose spatial axes in portrait. The same RGB supplies all tiles. Neither camera calibration nor depth enters prediction. The cached decoder resizes outputs to the scoring grid before recovery. The untouched higher-resolution controls change the **internal sampling**, not the input file or scoring raster. B and L mean MoGe-2 normal ViT-B and ViT-L.

### Source choice, compatibility and prior art

* Before downloading, compared the official [DA3-Large](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/3d835ec/src/depth_anything_3/configs/da3-large.yaml) (1.644 GB, alternating attention, concatenated 2,048-channel representation, dual DPT and camera pathways) and [DA3-Metric-Large](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/3d835ec/src/depth_anything_3/configs/da3metric-large.yaml) (1.337 GB, single-image canonical depth with aligned teacher). Chose the latter for matching patch geometry and direct sharp-depth supervision. This is a source-based hypothesis, **not** a measured win over DA3-Large. Strictly loaded the entire official checkpoint. Average the four normalized 1,024-channel maps from blocks 4,11,17,23 before DPT, removing the single-view axis. There is no canonical depth multiplied by a supplied focal length.
* [Apple Depth Pro](https://github.com/apple/ml-depth-pro/tree/9e65e4dbe9568d23c546fcec53302b10445e109e/src/depth_pro/network) fits the remaining budget (1.904 GB). Strictly loaded the **patch encoder** namespace only. Instead of the 35-patch pyramid, use four 384² crops with stride 288 on 672² RGB in [−1,1]. Remove CLS, discard three tokens at each inner seam, assemble 42² and bilinearly map to the fusion grid. This stretches the aspect ratio inside this tower, unlike MoGe tiles. It tests a distinct patch-pretrained signal, not standalone Depth Pro or native-resolution quality. The absent 1.305 GB MetricAnything student would exceed 4 GB combined; no MetricAnything result.
* [S6a smoke](s6/smoke.txt): CPU shape probes then MPS RGB-only `infer`, exact initial depth parity, nonzero output changes after moving the zero projections, finite nonzero checkpointed gradients in all adapter tensors. Total parameters B+DA3 **409,485,320**, B+Pro **408,857,608**; each attention module **374,112**. The synthetic perturbation was discarded.
* The session 5 overlap review still applies. [PatchFusion](https://arxiv.org/abs/2312.02284) uses global-to-local guidance, [PatchRefiner V2](https://arxiv.org/abs/2501.01121) coarse-to-fine refinement and gradient matching, [HyDen](https://openreview.net/forum?id=2eL6yXLCh8) local/global and pooled scale fusion, and [FuseDepth](https://doi.org/10.1016/j.mlwa.2026.101010) gated geometric cues. Neither more tiles, another ViT, nor generic attention establishes novelty. Our tests isolate a within-cell contrast route with zero direct CLS contribution and a parameter-free ordered-distribution affinity.

### Data and exposure

* **288 distinct RGB hashes**: four views from each of 36 ARKitScenes visits and four cameras at one sweep in each of 36 Argoverse 2 logs. Both from official training folds. Per family: 20 learning groups (80 images), 16 dev groups (64). The statistical unit is the visit/log, not an independent camera frame. Physical site/route overlap across IDs is unknown.
* `ec0be55` fixed groups before fetching, `3d215de` fixed the comparison before real predictions. S4 train/dev hash split, no held buckets. V6 confirm/final excluded at **both** visit/video and log level before sample requests; training restricted to V6 training groups. Also skipped S4 samples and conservative prefixes of V6 train/dev download order (see `s6/cohort.py`). Historical evaluation images were not read. This exclusion is not proof against unrecorded reuse.
* [MoGe-2 Table A.1](https://arxiv.org/abs/2507.02546) includes both families. [DA3 §4.4](https://arxiv.org/abs/2511.10647) lists ARKitScenes and Argoverse citing AV2. [Depth Pro appendix](https://arxiv.org/abs/2410.02073) includes ARKitScenes training; AV2 not found there, exposure unknown. Exact inherited scene/frame overlap is unknown throughout. This screen cannot establish unseen-family transfer.
* S4 loader: rotate indoor RGB and mesh depth upright; convert mm to planar metres. Outdoor single-sweep LiDAR projected at camera time, nearest z-buffer when reducing; no hole filling, occlusion/motion errors possible. GT calibration for labels/loss only. After NumPy BLAS warnings, an [independent solve and einsum check](s6/projection.txt) reproduced all 144 outdoor label masks and depths within 0.000001 m. A stalled ZIP range read was stopped, fixed and regression tested; earlier transfers remain charged.

### Learning and measurement

All local measurements use MPS fp32, CPU upstream losses, one image at a time. The S6c control trains the pretrained neck, point and scale heads (AdamW 2.5e−6). Every augmented arm trains these plus its adapter (1e−4). Encoders, normal and mask head weights frozen. Identical one-pass, scene-balanced order, no augmentation, clip 1. Upstream global point and metric-scale terms; dense edge term for ARKit, no edge loss on sparse AV2. Bin variants add 0.05 × soft-bin CE. The evaluation is at a long side of 384; coarse/fine tokens are 432/1,728. The 2,592 B control approximates the aggregate B-plus-tiles token count, **not** equal compute. A capacity control uses interpolated B features without a second encoder. The tiled B control uses another frozen copy of the same weights. No deployment latency claim.

Primary: **common, unknown intrinsics (U), raw planar metric AbsRel**. Evaluate on the intersection of GT and valid predictions including model masks. Average frames within scene, scenes within family, geometric mean of family means. Also measure per-model native valid support. Shape is oracle median-aligned U AbsRel, never used at inference. Scale is absolute median log prediction/GT per image, then equal family mean. Boundary F1 uses raw log-depth jumps >0.1 with two-pixel tolerance, ARKit only. Intervals resample paired scenes within families 4,000 times; they are descriptive, not multiple-comparison-adjusted. The fixed intermediate panel is one frame per dev scene, not the entire endpoint cohort.

---

## Session 6 recommendation for controlled GPU screening

**The defensible research result is the control comparison.** Isolate the effect of sample density, trainable adapter capacity and the second pretrained representation. Evidence supports higher-resolution ordinary adaptation. Even a detectable benefit of external features over interpolation can disappear against ordinary FT. The specific routing/transport hypotheses remain falsifiable; neither is an established improvement or a priority claim.

**Only two model choices:** L ordinary FT as the primary, L + DA3 concat as a short, conditional challenge. In the latter, `X` is `[1024,36,48]`, `V` is `[1024,72,96]`; project to 96 channels, concatenate X with mean-pooled 2×2 V, mix and inject into both X and CLS with zero-start projections. No fine route, gate, attention or external camera. Dense DA3 here also upsamples the source RGB; dense sampling cannot create input detail. The challenger tests whether joint thaw and more scenes can exploit the small matched-capacity signal. Its local deficit vs ordinary FT makes it expendable.

| Existing runner inputs | [Short](s6/gpu_short.json) | [Extension](s6/gpu_extend.json) |
|---|---:|---:|
| Seeds | 0, 1 | 0, 1, 2 |
| Updates per fixed-step arm | 80 | 400 |
| Warm-up / evaluate / checkpoint every | 8 / 20 / 20 | 40 / 100 / 100 |
| Fixed dev images per family, up to | 12 | 32 |
| Runner ceiling, including evaluation | 4 GPU-h | 16 GPU-h |
| Fit reserve | 20% | 20% |

* B0 = untouched **L**. Five runs per seed: `B1` (legacy name, ordinary **L**, 1,728 tokens), `L_high` (3,456 tokens training and evaluation), `XL_capacity_concat` (same 414,560 new parameters using interpolated X), `XL_DA_concat`, `equal_XL_DA_concat` (B1 trained for `round(steps × measured_DA_seconds / measured_B1_seconds)`). Compare realized optimizer time within 5%; wall time is a proxy for compute, not exact FLOPs. The high-resolution and equal-time controls answer different questions.
* Batch 8 effective, AdamW, warm-up/cosine, 2.5e−6 backbone, 2.5e−5 heads and adapter, clip 1, mixed bf16 encoder, EMA maintained, live weights evaluated. Thaw L blocks 20–23, final norm/projections, neck and heads. Freeze DA3. Use the [S4 five-family pilot](../DATASET_READINESS.md), normalized published sampling, all upstream losses, augmentation and same-seed streams. Neither local training nor local dev groups enter GPU dev selection. Actual acquisition still needed. Inherited family exposure remains.
* **Decision rule, assessed after short:** only extend if DA3 beats ordinary and interpolation on raw U in both seeds, no >3% family regression, no >1 percentage point coverage drop, and a shape or dense boundary benefit. Stop if the higher-resolution or equal-time control matches or beats it. Automatic futility is weaker: >5% worse than B1 at a matched evaluation after 40% of steps. Extension is a new matched schedule, not a continuation selected at the best interim checkpoint. Require ≥5% over the strongest control, consistent seeds, paired scene interval excluding zero and independent-family checks before larger training. No pretense of a final test here.
* Stage the official L/B files (`RR_CKPT_VITL`, `RR_CKPT_VITB` for ensemble evaluation), `RR_DA3_WEIGHTS`, pinned DA3 `src` on `PYTHONPATH` and the DA3 subset of [isolated dependencies](s6/requirements-extra.txt) on the future host. Use the existing [deployment procedure](../DEPLOYMENT.md) with `RR_CONFIG` pointing to the absolute stage JSON and a separate `RR_RUN` per stage. The inherited setup fetches only B by default. Preflight checks L checksum, same-host synthetic CPU parity, actual thawed blocks, resume, training memory/time and projected evaluation cost. Require a fresh successful full preflight and explicit owner cap. `architecture_v1.compare` uses the run plan and common masks; pass all completed arm names for one seed. Do not apply the legacy E1 gate.
* Plan for one 80 GB class GPU, adequate CPU RAM and ≥60 GB free for stage output plus data/weights. DA3+L alone is ~636M parameters, ~2.54 GB per fp32 state before optimizer, EMA and activations. Fit, startup cost, timing and Linux/CUDA correctness are **unmeasured**. The ceilings constrain the runner, not staging/preflight or a whole billing session; checks occur between steps. Neither stage was launched.

## Audit and replay

* [Seed 61 original](s6/results61/) · [paired endpoints](s6/resultsPaired/endpoints.json) · [curves](s6/resultsPaired/panel.json) · [paired intervals](s6/resultsPaired/paired_ci.json) · [per image](s6/resultsPaired/per_image.csv) · [L transfer](s6/resultsTransfer/). `results61` is the same seed, not an extra run. The paired table recomputes intersection masks. Ratios are `100 × (1 − candidate/reference)`; positive means lower error. `score.py` computes aggregates, `verify.py` checks IDs, finite scores and support. Training logs retain inputs by index, losses, gradient norms, elapsed seconds, resources and final trainable-state hashes. No fitted weights selected for deployment.
* `ea89569`: [S6b extraction](s6/cache.txt). `21aae1b`: [S6c control](s6/control.txt) and [11 variants/controls](s6/learning.txt). `e8ec994`: [S6d repeat](s6/repeat.txt) and [S6e transfer](s6/transfer.txt). The `start.seed` field in original logs is setup seed 61. Per-arm seed and `argv` specify the actual paired order and adapter initialization (61 or 73). S6d/e were specified after S6c; see [state](s6/STATE.md).
* 27 runs × 160 updates = **4,320** finite steps. One shared training order per seed. First dev image after each fit: exact live vs cache point/scale/mask agreement on the scoring grid, plus valid native RGB-only inference. Runs plus extraction took 5,856 s (excludes download, smoke checks and score generation); peak sampled driver allocation 9.26 GB, process peak RSS 4.77 GB, not additive. Six S6 tests passed with staged weights, including the selected L+B1/DA3/interpolation freeze and backward test. A CPU check does not validate CUDA.
* On the original machine, use the shared environment from `AGENTS.md`. Commands below are **replay references**, not startup steps for review. From repo root, prefix each with `python -m research_reset.architecture_v1.s6.` and use new output names. `assets source` restores pinned sources; install the listed extras only to the scratch `temp/libs` via `pip --target --no-deps`. `assets weights` is necessary only if missing. `cohort fetch` uses the frozen plan. `cache smoke`; `cache prepare B L vitb vitl da3 pro`; `learn 61`; `score NEW61`; `learn 73 repeat`; `score NEWPAIRED repeat`; `cache L_high`; `cache da3_high`; `learn 73 transfer`; `score NEWTRANSFER transfer`. Reruns require the same data permissions and new transfer budgets. The tables, tests and plan generator are independently inspectable without fetching samples.
* [Downloads](s6/downloads.jsonl): 3,241,181,235 bytes of additional weights. DA3 hash matches the published LFS ID; Apple SHA recorded locally. [Data ledger](s6/data_bytes.jsonl): 583,598,871 bytes conservatively reserved including requests without known length. [First release](s6/released.json) and [closeout](s6/storage.json) removed **24,760,605,120 bytes cumulatively**, not a peak measurement. Scratch now holds the two verified pretrained files and inventory records only. No shared environment changes, remote training or push.

---

# Session 5 — A controlled test of two MoGe-2 architectures (historical)

**B. Credible architecture ready for controlled GPU screening, conditional on staging and preflight.** There is a reason to test denser features, but no evidence yet that the learned models beat a fixed ensemble. Start with short curves. Do not scale training based on these results.

Two paths ran end to end with official weights: **split spatial fusion** (MoGe-2 B global + L tiles), and **ordered metric transport** (MoGe-2 B, candidate C). Both take one RGB image. The first is a testable alternative to A/B using the checkpoints on disk. There is also an **unverified** DA3-Metric input branch for A. The previous DA3/MetricAnything scratch files were gone; there was no Depth Pro checkpoint. No Apple model was run or substituted under its name. No real data, locked partitions, historical evaluation images, remote compute or new weights were used.

## What changed

`model.py` reuses MoGe's named modules, native `infer`, and `models/moge_adapter.py` for encoding, neck injection and decoding. `branches.py` and `decoders.py` contain the interventions. Both augment rather than replace the pretrained point, normal, mask and exponential CLS scale heads. New output projections start at **zero**. The relative point map remains affine-ambiguous: optical depth in metres is `D = exp(MLP(c′)) · (P_z + t)`, with shift `t` and focal recovered by the original solver. No calibration or GT input. GT intrinsics enter only supervised training or separate K diagnostics.

### 1. Split spatial fusion

```text
one RGB ─┬─ B: full frame ─────────── X[768,h,w], c[768] ──────┐
         └─ L: 4 overlapping tiles → V[1024,2h,2w] → 2×2 cells │
                                     │                       ↓
                          within-cell contrast ← aligned context H
                                     │                 ├→ ΔX → neck level 0
                                     └→ centred Δfine → neck level 1 → points, mask, normals
                                                       └ H mean → Δc → scale head
```

Batch omitted. Resize once to `(28h,28w)`; split at patch boundaries with a one-sided halo of `max(1,floor(size/8))` tokens along internal borders. Discard halo outputs, stitch exact supports. Only internal features cross the tile boundary, never independently scaled patch depths. At 1,200 tokens, `h,w=30,40` for a 4:3 frame. `X` and `V` are the models' own projected sums of normalized DINOv2 taps (B: 5/11, L: 5/11/17/23, zero-based).

Project X and V to 96 channels by 1×1 conv, GroupNorm and GELU. At each global token, `q` sees exactly four denser vectors `v_j`. **Concat** mixes `[q,mean(v)]` by a 1×1 block. **Gate** multiplies this context by `sigmoid(W[q,mean(v)])`. **Attention** instead pools `Σ softmax_j(qᵀK v_j/√96) v_j` before mixing. All three write to both X and CLS. In gate and attention the finer branch computes

```text
r_j = (v_j − mean(v)) · sigmoid(mean_channels(v_j ⊙ H))
Δfine_j = W_f (r_j − mean(r))             # no bias; sum over four cells = 0
```

Inject into the 256-channel second neck stage before its residual blocks. Fine contrast cannot **directly** alter CLS; the nonlinear geometry stack and camera solve can still change metric depth. **Test:** against simple concat, interpolated single-stream and shared-weight tiling, does this routing improve true depth jumps without worsening raw scale? `coarse` removes the fine route, `no_scale` removes Δc. Comparing against concat alone confounds mixing with the extra route.

**DA3 option.** `source=da3` checks `RR_DA3_WEIGHTS` against session 2's official SHA-256, constructs the official [3d835ec configuration](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/3d835ec/src/depth_anything_3/configs/da3metric-large.yaml), loads the full model strictly, retains the backbone and averages pre-DPT patch maps from 4/11/17/23. Each tile is a single view with ImageNet normalization. It uses neither canonical depth nor `f/300`. This intentionally differs from native 504-side DA3 inference. Requires the pinned source and its dependencies plus the 1,336,734,448-byte checkpoint; validate the hook, shapes and parity before admission. Its canonical-camera training and aligned sharp teacher provide a plausible different signal; complementarity to MoGe under U is **unmeasured**. Standalone DA3-Metric with GT focal is not a U control.

### 2. Ordered metric transport

```text
X + broadcast CLS (projected) → conv + pixel shuffle → Y[96,2h,2w]
                                      ├→ 48 logits → p → depth & inverse moments
                                      └→ neighbour messages weighted by distance between CDFs
                            [messages, p, log moments] → mix → neck level 1 and CLS
```

At cell i, let `ℓ_k` be 48 uniformly spaced log metre values spanning 0.1–200 m, `z_k=exp(ℓ_k)` and `p_i=softmax(logits_i)`. Predict `Σ p_ik z_k` (m) and `Σ p_ik/z_k` (m⁻¹); these need not be reciprocals. Equal mass at 1 and 4 m gives 2.5 m and 0.625 m⁻¹. Both statistics and the full distribution feed the decoder; the point map remains the deployment readout.

For each four-connected neighbour j use `d_ij=Δℓ Σ_k |CDF_i(k)−CDF_j(k)|` (1D Wasserstein distance in log depth). Mix `Y_i` and `Y_j` by a normalized weighted sum with self weight 1 and edge weights `exp(−d_ij/0.15)`. The intent is to avoid blending distinct depth layers even when their means coincide. This operates in image space, before point decoding. A confident but incorrect distribution could also block useful context.

Add `0.05 × CE` with mass linearly split between adjacent log bins, accumulated per projected cell and normalized by valid labelled pixels per image. Clamp finite out-of-range labels to endpoints. Nonmetric, missing and infinite labels contribute zero. This is normalized categorical prediction, **not** a calibration claim or an unconstrained compatibility score. It retains the project's distance-conditioned idea on a shared discrete support. `plain_bins` has identical parameters and CE but bypasses message passing. `no_ce` and `no_moments` isolate supervision and explicit moment features. **Test:** lower raw U AbsRel and improve edge F1 over `plain_bins` at matched parameters; a CE-only improvement does not validate transport.

## What overlaps

* [MoGe-2](https://arxiv.org/abs/2507.02546), pinned `moge/model/v2.py`, `modules/dinov2_encoder.py`, `conv_stack.py`, `train/train_moge12.py` and `configs/upstream_moge2_train_v2.json`: affine-invariant global/local supervision, separate metric scale and refined real labels. Our pilot uses raw labels. Session 1's GLX rerouted existing features; these tiles resample the original RGB.
* [MetaDepth / HyDen-MoGeV2](https://github.com/facebookresearch/metadepth/blob/main/mogev2/moge_v2.py) and [HyDen](https://openreview.net/forum?id=2eL6yXLCh8) already combine global ViT and high-resolution CNN representations, including pooled features for scale, and train with global/crop self-distillation. [PatchFusion](https://arxiv.org/abs/2312.02284) already fuses global and tiled evidence. [Depth Pro](https://arxiv.org/abs/2410.02073) and its [encoder](https://github.com/apple/ml-depth-pro/blob/main/src/depth_pro/network/encoder.py) use overlapping multiscale patches and a separate global path; a synthetic sharpening stage targets accurate boundaries. A real Depth Pro branch could provide different pretraining beyond dense resampling.
* [DA3 §4.4](https://arxiv.org/abs/2511.10647) uses canonicalized metric labels and an aligned teacher. [FuseDepth](https://doi.org/10.1016/j.mlwa.2026.101010) (abstract/highlights) gates scale, contours and normals on a surface graph. Gating itself is not a contribution.
* [AdaBins](https://arxiv.org/abs/2011.14141), [ZoeDepth](https://arxiv.org/abs/2302.12288), [CSPN](https://doi.org/10.1007/978-3-030-01270-0_7) and [MoGe-3](https://arxiv.org/abs/2607.17967) cover distributions, affinity propagation and boundary-preserving geometry. The specific comparisons here are **centred subcell routing vs shared pooled features**, and **CDF-driven transport vs identical bin supervision**. No priority claim.

## Local evidence

**S5_01 · 3d5c2e2 · optimization feasibility.** Fresh ray-box renders, one image per scene, IDs 100–111 train and 200–207 dev. Four enclosed and four open dev scenes, not real indoor/outdoor data. One fixed seed (51), batch 1, 336×448, **192 tokens** (below the pretrained range), 12 AdamW updates per arm at 1e−4, clip 1, new parameters only. Cached B `[1,768,12,16]`, CLS `[1,768]`, L `[1,1024,24,32]`. Upstream global point alignment, edge and scale losses, plus CE for both bin models. No local patch, normal-map or mask loss in this short run. No scene reuse for tuning.

Common mask **U** (unknown intrinsics), planar metres, mean over images. AbsRel raw; aligned column uses oracle ratio of medians for shape only. F1 on raw log jumps >0.1, tolerance 2 pixels. All eight arms returned 8/8 images, zero exclusions/failures. Intersection 876,056/1,015,130 GT pixels (86.30%); native counts below are before intersection. The ensemble is `√(D_B D_L)` on jointly valid predictions.

| Arm | Raw AbsRel ↓ | Enclosed / open raw | Aligned ↓ | F1 ↑ | Native valid | New trainable |
|---|---:|---:|---:|---:|---:|---:|
| B pretrained | .27655 | .248 / .305 | .10456 | .68623 | 885,532 | 0 |
| L pretrained | .36646 | .601 / .132 | .08244 | .77446 | 955,012 | 0 |
| Fixed B/L | **.22085** | .254 / .188 | .08384 | .72131 | 876,077 | 0 |
| Concat | .27400 | .237 / .311 | .10428 | .68609 | 885,491 | 340,320 |
| Gate | .27529 | .243 / .308 | .10443 | .68617 | 885,515 | 383,424 |
| Attention | .27400 | .237 / .311 | .10427 | .68606 | 885,488 | 374,112 |
| Plain bins | .27409 | .237 / .312 | .10455 | .68633 | 885,543 | 598,480 |
| Ordered | .27380 | .235 / .312 | .10454 | .68632 | 885,542 | 598,480 |

L supplied better shape and boundaries here, but made large enclosed-scene metric errors. **No learned model beat the fixed ensemble.** Attention tied simple concat to displayed precision. Ordered differed little from equally supervised bins. Every learned variant worsened open-scene raw error vs B. These shifts cannot establish an architectural gain: too few scenes, one seed, unrealistic textures, insufficient training, no matched ordinary fine-tuning here. Even the apparent ensemble win is confined to these renders.

**S5_03 · 846229a · does the second encoder see anything useful?** Independent IDs 300–311, 672×896, no fitting. Raw U feature probe on a common 60×80 grid: cosine contrast between adjacent projected features for detecting GT log-z jumps >0.1 at the two cell centres. No GT input to encoders. Bilinear expansion of a 30×40 global map vs stitched dense features. Exclude tile joins for every arm, require both labels finite. 12/12 scenes, 88,827 pairs, 3,227 positives. Mean per-scene average precision:

| Encoder | Global | Tiled |
|---|---:|---:|
| B | .33850 | .42720 |
| L | .31135 | .43227 |

Dense L exceeded global B in 11/12 scenes but dense B in only 7/12. **Density and crop context explain most of the available signal.** The result motivates testing the fine route, not paying for L by default. This is feature separability, not decoded F1. NumPy issued BLAS warnings in the first AP reduction. An independent mean-over-positive-ranks implementation (`S5_03v`, 8f93fd3) reproduced all 48 values within 1.2e−16; one experiment, not two.

**S5_02 · 72cabee · production-grid gradient check.** One unseen procedural scene (96), 672×896, 1,200 tokens, batch 1, checkpointing, final four B blocks + norm/projections, neck and heads thawed; L frozen. Full upstream synthetic A loss, plus CE for ordered. One forward/backward per row; no optimizer, EMA or accumulation in this profile. Head outputs matched B1 exactly at initialization. Gradient L2 before clipping:

| Arm | Total / trainable parameters | Global norm | New geometry / CLS projection norms | Seconds | Sampled MPS driver GB |
|---|---:|---:|---:|---:|---:|
| Ordinary B1 | 104,743,592 / 46,522,280 | 12.3935 | — | 4.00 | 2.75 |
| Attention | 413,684,744 / 46,896,392 | 12.3936 | .0373 / .0312 | 5.52 | 3.84 |
| Ordered | 105,342,072 / 47,120,760 | 12.4423 | .0141 / .0420 | 3.57 | 2.77 |

Apple arm64, 32 GiB, torch 2.8.0, MPS fp32, CPU loss fallback per trainer (MPS multinomial issue). CPU/MPS max absolute difference on one B forward ≤8.68e−5 across outputs. S5_01: 69.56 s, all 60 steps finite, exact zero-start parity in all five models, peak process RSS 3.81 GB. S5_02: 19.18 s including construction, peak process RSS 5.47 GB. S5_03: 41.65 s, peak RSS 3.20 GB. Driver allocation is sampled, not peak VRAM; unified memory figures are not additive. No swap growth observed. No CUDA performance inference.

## Recommended GPU experiment

1. **Stage once, then preflight.** Use the [session 4 preparation](../DATASET_READINESS.md) with the published weights renormalized across Hypersim, TartanAir, ARKitScenes, Taskonomy and Argoverse 2; IRS excluded. About 47 GB to acquire, 15 GB prepared, 30k target frames. Reuse split manifests, visit/log exclusions, A/B/C supervision and upstream augmentation. Keep previously exposed families diagnostic. Freeze scene identities and provenance before training. No corpus is staged here. A fresh real dev set must be authorized separately.
2. **Short curves:** `screen.json` → `screen`: B1, concat, gate, attention, frozen B tiles, plain bins, ordered. Two paired seeds (0,1), 160 updates, global batch 16, 1,200 tokens, evaluate every 40 at 1,800 tokens on 12 fixed dev images/family. B0 at step 0. Same training stream, losses except explicit CE, pretrained heads 2.5e−5, backbone 2.5e−6, new modules at head rate, warm-up 16 then cosine, clip 1, EMA maintained; score live weights. Preflight measures complete steps per arm. At ≥40% of the schedule stop an arm >5% worse than same-seed B1; preserve failures. Compare raw U learning curves at native view, not zoom or K averages.
3. **Extend only a supported family:** rank by development-only matched raw U composite (geometric mean of family means). Require improvement over B1 in both seeds, no >3% family regression and a useful shape or boundary signal. At a tie prefer cheaper arms. A flat short run is a funding decision, not a rejection of the hypothesis. Restart matched arms for 600 steps with 40-step warm-up and evaluation every 150, retaining a common schedule. `fusion` permits gate or attention and adds the single-stream interpolated capacity control, frozen B tiles, shared trainable B tiling and route removals. The 768-channel controls repeat their first 256 channels to match 1,024 without extra information. `decoder` adds no-CE and no-moments. Both include `equal`: ordinary fine-tuning for `round(600 × measured_candidate_step_s / measured_B1_step_s)` steps. Check actual training seconds within 5%; otherwise treat compute attribution as unresolved. Count the frozen encoder: matched *trainable* capacity is not matched total pretraining.
4. **Attribution and transfer:** use `compare.py` per seed on a fixed list of completed arms, B, L and their fixed blend. Compare the same frame IDs and intersection pixels; publish coverage and all failed/aborted arms. Require no missing families or prediction failures; report native coverage changes, no pass for >1 percentage point loss. Use aligned U shape, raw edge F1 on dense labels only and raw U family means. Recheck on independently staged dev groups (e.g. TUM rooms and nuScenes locations with exposure and clone checks). Do not use confirmation to rank. Require the stronger of ordinary, equal-time, parameter-matched, simple fusion and ensemble controls to be beaten by ≥5% raw U, consistent seeds, paired scene-cluster bootstrap 95% CI excluding zero, improved geometry and boundaries, and no indoor/outdoor regression before a larger run. Target 10–20%, not a prediction. A ViT-L primary repeat would require a revised thaw mask and preflight.

**Sizing.** Prefer one 40–80 GB GPU for the first probe; actual fit unknown. Auto microbatch and checkpointing, 20% budget reserve. The short screen is 2,240 optimizer steps / 35,840 training images plus evaluations. Illustrative only: at 4 s/step and 45 s/evaluation, the runner's 72 evaluation allowances and 30 s/run overhead give ~3.51 h, ~4.38 h with reserve, excluding preflight and matched rescoring. Replace assumptions with timings before approval. Budget persistent space for the corpus plus ~1.65 GB per dual final state, ~3.7 GB per dual rolling state with EMA and Adam, and two rolling slots plus atomic-write headroom. Use a separate run root per stage. Linux/CUDA, mixed bf16, real-data execution, paired endpoint CLI at corpus scale and costs remain unverified.

## Reproduction and handoff

From repository root in the existing environment, `python -m research_reset.architecture_v1.local NEW_DIR mps`, `python -m research_reset.architecture_v1.profile` and `python -m research_reset.architecture_v1.feature_check` **at the revisions above**. After the local experiments, the screen added frozen B tiles and moved adapter initialization ahead of optional tower construction so matched controls start with identical adapter weights for each seed; this changes random draws relative to S5_01/02. Machine records: [S5_01 events](S5_01/events.jsonl), [per-image data](S5_01/per_image.json), [S5_02](S5_02.jsonl), [S5_03](S5_03.jsonl), [verification](S5_03v.jsonl). Both checkpoint hashes match [deploy/checksums.txt](../deploy/checksums.txt). The 12 architecture tests passed, including a real trainer/EMA update, cached/live parity after nonzero injection, sparse labels, tile registration and thaw. Two targeted existing trainer and budget tests passed. No new dependencies.

```python
from research_reset.architecture_v1.model import ma
from research_reset.training.trainer import build_model

cfg = {"research": {"init_checkpoint": str(ma.CHECKPOINTS["moge2_vitb"]),
                    "variant": "architecture_v1", "variant_kwargs": {"mode": "ordered"}}}
model, _ = build_model(cfg, "cpu")
depth_m = model.eval().infer(rgb_chw, num_tokens=1200, use_fp16=False)["depth"]
```

`rgb_chw` is float RGB in [0,1]. Use `mode="attention"` for L tiles. `cache(BCHW, tokens)` → `forward_features(cache)` is for identical frozen weights, crops and precision only; do not reuse across augmentations. `tune_blocks` and `tune_heads` opt into adaptation. The factory uses verified base initialization; load trained state strictly after construction.

For future staging, `python -m research_reset.architecture_v1.config screen /path/to/new.json` writes configuration only. Set `RR_CONFIG` to its absolute path, `RR_RUN` to a fresh directory, and `RR_CKPT_VITB`/`RR_CKPT_VITL` to staged files. The existing [deployment](../DEPLOYMENT.md) scripts now accept that configuration. Preflight is foreground; the capped training launcher detaches only after preflight. Use the runner's plan before any spend. `python -m research_reset.architecture_v1.compare RUN DATA cuda OUT.json B1_s0 ...` takes explicit completed arm directory names; repeat for seed 1. It uses prepared dev indices only. Independent-family evaluation requires a separate registered manifest. No training launch is authorized here.

**Conclusion B.** Screen the two mechanisms under controls. The fixed ensemble and dense-B control set a higher bar than initialization parity or a small frozen-feature gain.
