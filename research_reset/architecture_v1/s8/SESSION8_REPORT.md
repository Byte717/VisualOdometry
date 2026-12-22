# Session 8 — Independent research direction review

**Decision: do not proceed with an architecture or GPU campaign.** On the older archive, a regional oracle reduced residual error **15.4% beyond a nonlinear depth-only oracle**, but this does not show that RGB can predict the correction on new scenes. The literal cross-token scale swap scored worse than both native predictions. Both exact Session 7 diagnostics remain unmeasured.

## What could be measured

At `34247f8`, [Session 7's storage ledger](../s7/storage.json) records `cache/o3600`, `cache/o1728` and `data/` on its run host. The ignored `DepthModelMax_Research/.scratch/research_reset_s7/` is absent here; searches of local project copies, mounted storage and the research archive found no copy. The tracked [per-image scores](../s7/results/per_image.csv) have neither pixel locations nor the CLS scale values. Neither diagnostic can be reconstructed from those scores.

The [original S7 results](../s7/SESSION7_REPORT.md#results), common-mask unknown intrinsics (U), still establish the resolution tradeoff. Raw AbsRel for 3,600 vs 1,728 was **0.1283 vs 0.1152** on ARKitScenes/AV2 dev (160 frames, training families), **0.1212 vs 0.1100** on S6 dev (128 frames, same families), and **0.1098 vs 0.1122** on SUN RGB-D (218 frames, previously used by V6). Median-aligned dev AbsRel was **0.0620 vs 0.0615**, while indoor boundary F1 was **0.682 vs 0.635**. Historically, small scale heads repeatedly failed across families; S6's feature fusion lost to ordinary adaptation, and S7's dense consensus lost to the retrained CLS head on dev and SUN. Full-objective fine-tuning is the control to beat.

### New CPU diagnostics on the older V5 archive

Source: retained [D001](../../../DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/D001_main/) and [D004](../../../DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/D004_tokens_3600/) `samples/*.npz` and `records.jsonl`. These are **3,600 and 1,800 tokens**, with the same official ViT-L checkpoint as S7. The corrected paired test has **47 frames, 33 groups** (including NYU proxies), and **385,024** matched labeled samples in five exposed domains: DIODE indoor/outdoor, ETH3D, KITTI and NYU. Source records show zero failed predictions or invalid labeled pixels. Common-input, U; frames averaged within group, groups within domain, then geometric mean across domains.

**Split disclosure:** The initial archive pass inadvertently included nine previously evaluated [V6-locked ETH3D frames](../../manifests/LOCKED_PARTITION_DISCLOSURE.md), three in the paired subset. The independent reviewer identified the overlap. All affected aggregates were discarded; the corrected run filtered the nine IDs before loading predictions. No conclusion uses the discarded results.

**Regional oracle, 3,600 tokens.** Fit the AbsRel-minimizing scale: weighted median of `GT / prediction`, weights `prediction / GT`. Each cell with fewer than 32 fit pixels uses the global scale. For the held-block column, alternate 32×32-pixel checkerboard blocks on the original label raster, swap fit/score halves, and pool their errors. All scores use the same support; every oracle sees GT during fitting.

| Alignment | Same-pixel AbsRel | Held-block AbsRel | Held-block reduction vs global |
|---|---:|---:|---:|
| Global scale | .04732 | .04733 | — |
| 2×2 image grid | .03633 | .03642 | 23.1% |
| 4×4 image grid | .02864 | .02910 | 38.5% |
| GT depth bands | .03701 | .03724 | 21.3% |
| Predicted-depth bands | .03696 | .03707 | 21.7% |
| Shuffled 4×4 assignments, same cell sizes | — | .04740 | −0.2% |
| Global positive affine (`a·prediction + b`) | — | .03679 | 22.3% |
| Global affine, then 4×4 residual scales | — | .02746 | 42.0% |

Band boundaries: 2, 5, 10, 20, 40 and 80 m (935 samples ≥80 m). Affine plus grid reduced the remaining affine error **25.4% [22.5, 28.9]**. A stronger **monotone depth-only** control (GT medians weighted by inverse GT depth in 32 equal-count prediction bins, isotonic regression, linear interpolation) yielded **.02736**. Adding the same 4×4 residual fit yielded **.02314**, a **15.4% [13.0, 17.5]** reduction; shuffling grid assignments within prediction-depth strata and folds yielded **.02713**. At 1,800 tokens on 191 D001 frames, held-block global/grid-4×4/GT-bands were **.0425/.0249/.0313**. Same-image GT, label artifacts and spatial correlation still limit interpretation. DIODE outdoor has only three scenes.

**Cross-token swap, raw AbsRel.** If `P_t = s_t r_t`, recombine as `P_3600 × s_1800 / s_3600` using only the archived model outputs. Native 3,600 and 1,800 scored **.1309** and **.1334**; the swap scored **.1474**, worsening error by **12.6% [7.5, 20.4]** and **10.5% [6.2, 16.5]**, respectively. The exploratory reverse scored **.1205** (8.0% below native 3,600), with a large KITTI gain and an ETH3D loss. Each CLS scale was trained against its own relative map's magnitude; a literal transplant tests that coupling, and by construction leaves the recipient's scale-aligned geometry and log-jump F1 unchanged. Intervals: 4,000 paired within-domain group bootstrap draws (seed 8121).

## Independent review and novelty

The independent reviewer reaggregated S7's tracked scores: 1,728-token aligned dev error was **0.7% lower [−1.8, 3.0]**, while boundary F1 fell 4.73 points on ARKitScenes and 0.91 on SUN. After checking the corrected archive results, the reviewer also recommended **no-go**: spatial residuals survived the depth-only control, but their RGB predictability is untested and the reverse swap does not establish a reliable rule. The reviewer checked four primary papers:

- [FoundationGeo](https://arxiv.org/html/2607.11588v3#S4.SS2) already uses patchwise alignment as motivation and learns a pixelwise scale **and** a ray-direction field. Its controlled average AbsRel comparison (20.1 → 19.3) changes both fields together. Grid, hierarchical and uncertainty-weighted scale fields have weak novelty here.
- [MetricAnything](https://arxiv.org/html/2601.22054v2#S3.SS3) uses a sparse-metric-prompt teacher to train RGB-only students; its depth-map student changes decoder skips, and its point-map student fine-tunes MoGe-2. A better label pipeline or ordinary adaptation is a viable control.
- [UniMetric](https://arxiv.org/html/2610.16945v1#S3.SS2) recovers one sequence-wide scalar from confidence-weighted VLM object-height intervals. [PTC-Depth](https://arxiv.org/html/2604.01791v1#S3.SS4) updates a temporal pixelwise scale posterior using triangulation and a metric odometry/GPS baseline. Their metric evidence differs from single-RGB input.

**Architecture assessment:** a decoder that predicts and reconciles local and long-range log-depth ratios would directly change shape while retaining MoGe-2's metric anchor. [Lee and Kim (CVPR 2019)](https://openaccess.thecvf.com/content_CVPR_2019/html/Lee_Monocular_Depth_Estimation_Using_Relative_Depth_Maps_CVPR_2019_paper.html) already reconstruct depth from multiscale relative-depth ratios. These diagnostics do not isolate a new mechanism that would beat a matched direct decoder. No candidate advances.

## Fresh evaluation and cheapest decision

None of these candidates appears in [MoGe-2's 24-source training list](https://arxiv.org/html/2507.02546v1#A1.T1) or the project's evaluation records reviewed here. This is an exposure audit, not proof against upstream pretraining overlap. Audit each comparator separately.

| Candidate | Public access and usable label | Grouping and limitation |
|---|---|---|
| Indoor: [InSpaceType](https://github.com/DepthComputation/InSpaceType_Benchmark#data) | CC BY-SA 4.0; 167 MB sample and 11.5 GB RGB/PFM evaluation set linked; stereo-derived dense depth | 1,260 pairs across 88 physical scenes. Obtain the scene-to-pair mapping before splitting; wide-FOV sensor and stereo error increase with range. Use raw metres; published scores use alignment. |
| Indoor stress test: [WideDepth](https://ilyaind.github.io/WideDepth/) | [Ungated per-file access](https://huggingface.co/datasets/IlyaInd/WideDepth); 2026 release, pinhole RGB and laser-derived depth available | Use one pinhole view per scan position; cluster overlapping scans. Captures come from an office space, and reuse terms were not stated in the dataset card. |
| Outdoor: [Boreas Road Trip](https://github.com/utiasASRL/pyboreas/blob/master/DATA_RT_REFERENCE.md) | 2026 release; [anonymous CC BY 4.0 S3](https://registry.opendata.aws/boreas/) listings verified for RGB, LiDAR and calibration | Group by route across revisits. Project time-matched LiDAR to camera-axis metres; log sparse coverage and motion/occlusion exclusions. |
| Outdoor stress test: [WildScenes](https://github.com/csiro-robotics/WildScenes#dataset-setup) | Public CSIRO collection with RGB, poses, calibration and LiDAR point clouds | Only two forest sites; group by site, not revisit. Projection and label quality remain unverified. |

**Cheapest decisive experiment:** re-score S7 on CPU where the retained files exist. Dev and SUN need only 378 matched labels and their two untouched output caches. Score the native outputs and both swaps on one fixed pairwise mask, and repeat the held-block oracle with affine, monotone depth-only and depth-stratified shuffle controls. Keep ARKitScenes/AV2 separate from SUN. To reopen architecture work, first replicate a spatial advantage on fresh indoor and outdoor groups and identify a specific shape failure, such as cross-region depth-order errors that persist after monotone alignment. A learned candidate would then need to beat matched ordinary fine-tuning and a same-capacity direct decoder on both aligned and raw error without losing boundary accuracy or coverage. Compare against current RGB-only foundation models under the same raw-metric protocol before making a paper claim.

No model or dataset downloads, GPU work, architecture implementation, `FT_hi` recovery, or Git pushes were performed.

<!--
Original session brief:

# Session 8: Independent Research Direction Review

Read `research_reset/CURRENT_STATE.md` and `research_reset/architecture_v1/s7/SESSION7_REPORT.md`. Recover relevant historical context from the repository.

Session 7 rejected dense metric consensus. We need a genuinely defensible architectural improvement, not another variation of learned global scale correction.

Perform the following:

1. Using retained Session 7 predictions, measure the oracle improvement from regional scale alignment versus global scale alignment. Evaluate grid regions and depth bands.

2. Test combining relative geometry from the 3,600-token MoGe-2 predictions with global scale from the 1,728-token predictions. Compare against the original predictions.

3. Commission an independent research subagent to review these results and relevant literature, especially FoundationGeo, MetricAnything, UniMetric and PTC-Depth.

4. Identify accessible, fresh indoor and outdoor evaluation datasets without known MoGe-2 training exposure.

5. Recommend one genuinely distinct, falsifiable architectural hypothesis, supported by measured evidence and prior research, or recommend against proceeding.

Do not repeat historical scale-correction experiments. Do not recover FT_hi weights unless subsequently justified. No new downloads, GPU expenditure, architecture implementation or Git pushes.

Produce one concise report containing the diagnostics, independent review, proposed architecture, novelty assessment and cheapest decisive experiment.

Our ultimate objective remains outperforming contemporary monocular metric depth foundation models and publishing a research paper.
-->
