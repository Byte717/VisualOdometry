# Session 9 — What improves monocular metric geometry?

**Recommendation: no large-scale training.** On fresh indoor scenes a spatial oracle recovered **12.2%** beyond a nonlinear depth-only oracle; the outdoor point estimate was **7.4%**, with substantial uncertainty. Frozen-feature probes, matched direct and graph decoders, a frequency-separated two-resolution model, and paired decoder fine-tuning did not turn that headroom into a transferable accuracy gain. The strongest remaining opportunity is to identify which geometry constraints carry reliable supervision across datasets before changing the model again.

## Evidence and evaluation

- **Development diagnostics:** 191 previously evaluated V5 images, 84 recorded scene groups across DIODE indoor/outdoor, ETH3D, KITTI and NYU. NYU uses archive grouping proxies. All nine V6-locked ETH3D frames were excluded before loading samples. At 1,800 tokens we used the original ViT-L/B predictions, native-grid sampled labels, and a new 191-frame frozen ViT-L feature cache. The paired 3,600-token archive has 47 frames in 33 groups. Neither archive is a novel-family checkpoint test.
- **Fresh diagnostic:** seven physical scenes from [Middlebury 2021](https://vision.middlebury.edu/stereo/data/scenes2021/) and five routes from [Boreas Road Trip](https://arxiv.org/abs/2602.16870). No known MoGe-2 training exposure in [Table A.1](https://arxiv.org/html/2507.02546v1#A1.T1); undocumented and comparator exposure remain unknown. The fresh cohorts were fixed before inference and used for diagnostics, never training or model selection. Counts and hashes: [manifest](results/external_manifest.json). [InSpaceType](https://github.com/DepthComputation/InSpaceType_Benchmark#data), WideDepth pinhole views and WildScenes are reserve candidates; the latter two have limited independent sites and InSpaceType needs a scene-to-pair map. None was fetched.
- **Units and evaluation:** camera-axis metres. Compare raw AbsRel, RMSE in metres and δ1 (`max(p/g,g/p)<1.25`) on common valid support; report native coverage separately. **U** is RGB-only, **K** uses documented intrinsics. Median-log-aligned AbsRel diagnoses shape; the optimal scalar minimizes AbsRel and is an oracle. Boundary F1 uses >0.1 log-depth jumps with a two-pixel tolerance at matched raster, dense labels only. Long-range error is absolute log-depth-ratio error between supported regions at least half a normalized image apart; order inversions require a true log-depth gap >0.1. Average frames within groups, groups within domains, then take the geometric mean for error endpoints across domains. Paired group bootstrap intervals are descriptive and conditional on the tested training seeds. [Protocol](PROTOCOL.md) and [replay journal](RESEARCH_JOURNAL.md).

The staged labels passed independent checks: the correct Middlebury disparity warp cut median luma mismatch from **0.114 to 0.009** on 1.60 million overlapping pixels; reversing the disparity gave **0.157**. Boreas nearest scan/image differences were **10.5–27.9 ms** before motion compensation. Camera poses derived from LiDAR plus calibration differed from the supplied camera poses by roughly **8.5 cm and 0.93–0.97°**, so near objects, occlusions and motion remain limitations. The rejected first-pass PFM units were corrected before model scoring. [Label checks](results/external_label_checks.json).

## Failure modes and how much is correctable

![Scale, camera and depth-band effects on the exposed archive](figures/failure_modes.png)

**Scale dominates the archive's raw error, while details and long-range geometry still matter.** On the archive, ViT-L raw U AbsRel was **.12154**, median-aligned **.04262**, optimal-scale **.04245**: a global oracle removes **65.1%** of the composite raw error. K reduced raw AbsRel to **.10165** (16.4%) while median-aligned error rose to **.04544** and wide ratio error rose from **.07767 to .08304** log units. This is a camera/scale sensitivity result, not evidence for modifying a scale head. Outdoor residuals vary with depth, and the 80 m+ band has limited support. On the 47 matched resolution pairs, 3,600 tokens improved edge F1 from **.3159 to .3497**, raw AbsRel from **.13337 to .13092**, and long-range order inversions from **1.34% to 1.13%**; median-aligned AbsRel was nearly unchanged (**.04729/.04746**). Taking the better per-pixel prediction *using GT* scored **.11911** raw, an upper bound for a switch between the two outputs.

**The fresh cohorts show different absolute failures.** In the 3,600-token U model, a nonlinear depth-only oracle already beat a global scalar indoors. A 4×4 spatial term still lowered held-block error after fitting a 32-bin monotone depth function, while the depth-stratified shuffle did not reproduce it. All rows below fit on same-image labeled blocks and score on different blocks; none is an inference result. Brackets are descriptive paired 95% group bootstrap intervals on the relative reduction.

| Family | Global scale | Monotone depth-only | + spatial grid | + depth-stratified shuffle | Real grid gain vs depth-only |
|---|---:|---:|---:|---:|---:|
| Middlebury, 7 indoor scenes | .04347 | .02509 | .02202 | .02503 | 12.2% [7.9, 20.1] |
| Boreas-RT, 5 routes | .13504 | .12568 | .11640 | .12539 | 7.4% [−3.3, 18.7] |

On Middlebury, order inversions were only about **0.3%** for 3,600-token L despite high raw metric error; on Boreas, inversions were roughly **2.7%** and wide ratio errors were much larger. A monotone mapping preserves rank, so the spatial advantage is consistent with different magnitudes across regions. Neither the oracle nor rank scores identify the corrective RGB evidence. Adding known intrinsics helped or hurt depending on the cohort and checkpoint. Historical [E020](../../E020_AUDIT_REPORT.md) also found camera-change sensitivity across multiple model families even after pixel correspondence and interpolation controls.

## Learnability: controlled negative results

![Held-family probe and nonlinear decoder results versus unmodified MoGe-2](figures/learnability.png)

The ridge fits have no free image-wide log offset. RGB inputs cover colour and local texture; geometry includes relative depth, local variation and position; token projections include local features and their coarser context. Model disagreement uses aligned-grid MoGe-2 B and L predictions, not a larger tower fused into the encoder. DIODE indoor/outdoor were held out together in the family protocol. No arm chose a threshold using held-family scores.

| Held-family U readout | Raw AbsRel | Aligned AbsRel | Wide ratio error |
|---|---:|---:|---:|
| Untouched ViT-L | .12154 | .04262 | .07767 |
| Depth-only ridge | .12252 | .04318 | .07853 |
| RGB + geometry ridge | .12253 | .04463 | .08057 |
| Model-disagreement ridge | .12279 | .04447 | .08014 |
| Frozen tokens / multiscale ridge | .12396 / .12451 | .04844 / .04923 | .08618 / .08785 |
| Matched direct MLP | .12213 | .04399 | .08044 |
| Matched relational graph | .12172 | .04354 | .07987 |
| Graph + explicit pair loss | .12226 | .04359 | .07987 |
| Graph without tokens | .12136 | .04288 | .07867 |

**Why the relation hypothesis did not advance.** The direct and relational decoders had 2,977 and 2,929 trainable parameters, 64 updates and three shared seeds. Against untouched L, the graph's aligned AbsRel was worse by **2.16% [0.77, 3.68]** and wide ratio error by **2.84% [1.30, 4.41]**. Explicit pair loss did not rescue either representation. Removing token features made the graph nearly neutral in raw error and still gave no shape gain. Scene-disjoint fits also did not beat untouched L on aligned AbsRel. The graph reduced its regional residual target MAE **1.7%** in fit groups and increased it **2.7%** in held families; direct MLP was **1.8%** better in fit groups, **3.8%** worse in held families. This is a small predictive signal in training and a reversal under shift, not a failure of graph integration. These are tests of the selected inputs, readout and label diversity, not a claim that transformer features contain no information about depth error.

```mermaid
flowchart LR
    I[Single RGB] --> F[Frozen MoGe-2 ViT-L]
    F --> P[Pretrained metric depth]
    F --> T[Region tokens and base geometry]
    T --> D[Matched direct region decoder]
    T --> E[Antisymmetric log-ratio predictions on local and distant edges]
    E --> G[Graph integration with zero mean]
    D --> C[Zero-mean relative-depth change]
    G --> C
    P --> O[Metric depth output]
    C --> O
```

**Why the resolution hypothesis did not advance.** Keep 1,800-token coarse geometry and add only the Gaussian high-pass part of the high/low log-depth difference, with zero mean. At the primary σ, this raised edge F1 from **.3159 to .3474**, still below native 3,600-token **.3497** on the archive. It gave **.13351 raw / .04761 aligned** vs native 3,600 **.13092 / .04746**. Neither smaller/larger cutoffs nor reversing the donor found a joint improvement. On fresh images the split improved Middlebury edge F1 relative to 1,800, but native 3,600 retained better aligned accuracy on both families, and better raw accuracy on Boreas. It is a useful localization diagnostic; it does not justify running two passes to improve metric depth.

```mermaid
flowchart LR
    I[Single RGB] --> L[1800-token log depth]
    I --> H[3600-token log depth]
    H --> B[High-pass of difference]
    L --> B
    L --> O[Retain low-resolution coarse depth and scale]
    B --> O
```

**Was the frozen readout too restrictive?** Updated the actual ViT-L neck and point head (10.85M trainable parameters) with ordinary scale-invariant dense Huber loss versus the same fine-tuning with distant pair supervision. Same data order, 24 updates per arm, frozen encoder and CLS, 600 tokens. Each of 46 evaluation groups was held out by family (DIODE in one fold; NYU in another). This single-seed control leaves the architecture and input unchanged; it is not full-objective S7 fine-tuning.

| Matched decoder update, U | Raw AbsRel | Aligned AbsRel | Wide ratio error |
|---|---:|---:|---:|
| Untouched at 600 tokens | .16274 | .04229 | .09514 |
| Ordinary fine-tuning | .16252 | .04265 | .09603 |
| Fine-tuning + distant-pair loss | .16325 | .04303 | .09687 |

Pair supervision worsened aligned error by **0.88% [0.27, 3.13]** and wide ratio error by **0.88% [0.54, 2.00]** vs ordinary fine-tuning. Ordinary fine-tuning's raw change vs untouched was inconclusive. This rejects the tested objective at this budget; it does not establish what the same objective would do with stronger labels and end-to-end training.

## Contemporary comparisons and novelty

![External raw baselines and held-block oracle ablations](figures/external.png)

Frozen checkpoint comparisons below are common-input, U, on the same **114,688 indoor / 79,042 outdoor** sampled labeled pixels. All 12 images succeeded; average native coverage is 100% indoors and 96.7–100% outdoors. Depth Pro uses its official architecture and local official weights with the same common RGB input before its own internal resize.

| Model | Middlebury raw / aligned | Middlebury δ1 / edge F1 | Boreas raw / aligned | Boreas RMSE (m) / δ1 |
|---|---:|---:|---:|---:|
| MoGe-2 B 1800 | .4654 / .0627 | .274 / .753 | .2654 / .1553 | 16.44 / .489 |
| MoGe-2 L 1800 | .4883 / .0464 | .264 / .780 | .1940 / .1454 | 15.03 / .689 |
| MoGe-2 L 3600 | .4916 / .0436 | .283 / .838 | .1857 / .1366 | 14.21 / .709 |
| Depth Pro | .5525 / .0908 | .232 / .605 | .5759 / .3806 | 152.22 / .288 |
| Geometric mean L+B | .4752 / .0515 | .284 / .759 | .2140 / .1469 | 15.28 / .693 |
| Geometric mean L+Depth Pro | .5183 / .0648 | .234 / .715 | .2710 / .1645 | 23.57 / .458 |

Depth Pro also had a depth-only→spatial oracle gain indoors (25.1% [8.3, 37.6]) but the outdoor interval crossed zero. Its outdoor RMSE was dominated by one farm route (665 m); it remains in the aggregate. The committees offer no uniform gain. On fresh ViT-L 3,600, K improved Boreas raw AbsRel from **.1857 to .1777** but worsened Middlebury **.4916 to .5062**. Full-objective ordinary S7 fine-tuning reduced raw dev AbsRel from **.1283 to .1020**, and SUN from **.1098 to .1041**, with a much smaller aligned improvement. Different data/protocol; these numbers are context rather than paired S9 results. The W0411 archive point (raw **.12942**, aligned **.04259**) is an older exposure-unmatched comparison. Full per-model, per-regime and per-image numbers are in [external.json](results/external.json) and [external_per_image.csv](results/external_per_image.csv).

| Approach | Closest precedent | Assessment |
|---|---|---|
| Relative graph decoder | [Lee and Kim, CVPR 2019](https://openaccess.thecvf.com/content_CVPR_2019/html/Lee_Monocular_Depth_Estimation_Using_Relative_Depth_Maps_CVPR_2019_paper.html) predicts multiscale relative depth ratios and reconciles them; [FoundationGeo](https://arxiv.org/abs/2607.11588) already leverages spatial residuals with a scale and ray-direction field. | Frozen-model residual edges are a distinguishable test, not a convincing novelty claim. The controlled transfer result was negative. |
| Frequency-separated geometry | [Single Image Depth With Wavelet Decomposition](https://openaccess.thecvf.com/content/CVPR2021/html/Ramamonjisoa_Single_Image_Depth_Prediction_With_Wavelet_Decomposition_CVPR_2021_paper.html), PatchRefiner and [MoGe-3](https://arxiv.org/abs/2607.17967) already target coarse-to-fine, including sparse 3D refinement for thin structures. | A high-frequency transfer recovers sharpness but does not win on metric accuracy. A competitive new detail method should benchmark directly against MoGe-3. |
| More reliable geometry supervision | [MoGe-2](https://arxiv.org/abs/2507.02546) filters and inpaints noisy real geometry with a synthetic teacher; [DA3](https://arxiv.org/abs/2511.10647) distills synthetic-teacher detail into diverse imagery; [MetricAnything](https://arxiv.org/abs/2601.22054) trains a prompted teacher then RGB-only students. | Adopt filtering, known metric supervision and strong same-data baselines. The open question is whether verified cross-region relations improve generalizable metric shape **beyond** applying the same data cleaning to an ordinary model. Existing monocular priors and the GT oracle do not answer it. |

## Next decision and conditional training budget

**Do not train at scale on the strength of an oracle.** The most useful remaining test is supervision-first: on a wider set of calibrated dense/laser and synthetic scenes, quantify which distant region pairs have consistent metric ratios across depth sources and perturbations. Compare an ordinary same-data upstream MoGe decoder with and without a reliability-gated long-range ratio objective; include a same-clean-data control without the new loss. Rank on development families only. Reopen architecture work if the mechanism improves raw AbsRel and wide ratios across distinct fresh indoor **and** outdoor families without dropping boundary quality or coverage. Use new groups beyond the external diagnostic in this report, audit exposure for each comparator, and compare against FoundationGeo, MetricAnything, MoGe-3, MoGe-2 at native high resolution and fixed strong committees on identical masks. The 12 fresh cases here cannot make a publication claim.

If that gate passes, a **conditional** first training design is to initialize from official ViT-L and reuse the repository's 30k-image S4 balanced real/synthetic pilot and upstream losses, with Hypersim/TartanAir/ARKitScenes/Taskonomy/AV2 weights approximately **.139/.139/.239/.278/.206** (renormalized). Start at low resolution, then thaw late encoder blocks and fine-tune at mixed token counts up to the native 3,600 configuration. Use matched seeds and update counts for ordinary training, identical-data filtering, relation objective, and their combination; evaluate on untouched physical groups and hold the final split until methods are frozen. Upstream recipes and label types are documented; no new data preparation or paid job is implied.

The historical S4 estimate is **47 GB transfer / 15 GB prepared**; allow roughly **100 GB scratch** for simultaneous raw/prepared data, model states and logs. A 326M-parameter model needs roughly **5.2 GB** for FP32 parameters, gradients and Adam moments alone (16 bytes/parameter), excluding activations, workspaces and optional EMA. Provisioning a **40–80 GB class card** for a preflight is a planning bracket; peak CUDA memory and throughput are unmeasured. For orientation only, a 10k-step arm at an assumed **0.6–2 s/update** is **1.7–5.6 GPU-hours** on one card; four arms × two seeds gives **13–45 GPU-hours** plus staging, evaluation and retries. Cost is that measured GPU-hour total multiplied by the approved rate (e.g. an assumed $2/GPU-hour gives **$26–90** for the update scenario). Do not use these figures as a spending quote or an improvement forecast. There is no measured expected gain from large-scale training.

**Reproducibility:** [run ledger](results/replay.json), [logs](logs/), [per-image results and ablations](results/). The capsule includes measured CPU/MPS resource and failure records. Roughly 122 MB of public diagnostic data were charged, plus a small pinned source/dependency restore. No new model weights, GPU rental, historical overwrites or Git pushes.
