# Session 10 — Ordinary fine-tuning, label quality and long-range geometry

**Decision: make broader-data ordinary fine-tuning the next control.** Ordinary adaptation improved raw metric accuracy on development, largely through its depth magnitude. A readout swap showed that the adapted point-map branch accounted for much of that effect. Independently checked ratios improved their intended metric on AV2 development but worsened raw error on the family-disjoint Boreas diagnostic, and neither cleaning nor ratios produced a joint transfer gain. A tenfold lower encoder learning rate stabilized end-to-end adaptation for 160 updates; the result did not establish a joint metric-and-shape advantage.

## Why revisit the Session 9 result?

Session 9's decoder experiment had 24 batch-one updates at 600 tokens, with a frozen encoder and metric-scale head. Its negative outcome was valid for that configuration. A stronger ordinary control existed in Session 7: at 3,600 inference tokens, regime U/common mask, raw AbsRel improved from .1283 to .1020 on ARKitScenes/AV2 development and .1098 to .1041 on SUN RGB-D, with smaller aligned gains. Session 7 used 800 fitting images and batch-four updates; S10's isolated scene cohort is much smaller and cannot reproduce that data regime. S10 tests more optimization steps, trained metric scale and an additional physical check on target geometry. Neither project-exposed dataset family is a fresh benchmark.

## Evidence and design

- **Labels and partitions:** 32 training and 8 development frames in disjoint ARKitScenes visits/AV2 logs, one per group, 16 train and 4 dev per family. All 40 RGB and primary depth digests match the frozen S7 manifest. The model's original pretraining included both families. The existing S9 Middlebury and Boreas groups are excluded from fine-tuning and checkpoint choice; they provide family-disjoint diagnostic transfer, not a fresh independent project test. Neither is listed in MoGe-2 Table A.1; undocumented pretraining exposure is unknown. No locked V5/V6 arrays were accessed.
- **Conventional baseline:** official MoGe-2 ViT-L (SHA-256 `280741fd09bc3f403ccff9967784c2a391b52d2c0742ae3efdb21d9f90cc1a01`), the pinned B/C global, local, metric-scale and mask objectives and the B edge and normal objectives. Model structure and CLS scale inference are unchanged. MPS FP32 model and CPU FP32 loss avoid the known MPS local-loss sampling failure. Two fixed fitting views (original and photometrically perturbed mirror) allow exact frozen feature caching. This does not reproduce upstream mixture, perspective augmentation, mixed token schedule, EMA or global training batch. B normals come from calibrated depth, which is supervision, not an extra model input.
- **Contrasts:** original labels vs contradictions removed; cleaned labels vs the same labels with a verified region ratio objective; nested half-size vs full-size ordinary corpus at common updates; fixed weights at two inference resolutions; encoder adaptation vs frozen. The three matched supervision arms (`O1200`, `C1200`, `R1200`) have 22.33M trainable parameters, 32 fitting groups, seed 10117, the same RGB/augmentation order, and 320 batch-one updates at 1,200 tokens. The first 1,728-token trajectory is a distinct ordinary run; it began before correction of the upstream normal mask issue. Comparing these two trajectories is not a pure training-resolution ablation.
- **Metrics:** planar metres, U (no intrinsics supplied to inference), scene-mean raw AbsRel as primary (`mean |pred/gt−1|`), median-log-scale alignment as a shape diagnostic, δ1, RMSE in metres, coverage, boundary F1 on dense labels, and wide region log-ratio error. Equal pixel support within each comparison and report native coverage separately. One scene contributes one mean, irrespective of its population. Paired scene-resampled intervals express data variation, not training-seed variation.

## Sensor verification and target coverage

The primary expected z-depth comes from stationarily scanned geometry reprojected to the ARKit camera or the primary AV2 LiDAR sweep. The cross-check uses the ARKit mobile LiDAR in the paired image or a different AV2 sweep transformed into the same camera. The latter is temporal corroboration from the same instrument and shares calibration/motion bias. With a second measurement present, reject the primary label if `|log(z₁)−log(z₂)|` exceeds .07 (ARKit) or .10 (AV2). Geometry is checked on joint support only. Distant region pairs use mean log depth over common measured samples: a predicted ratio of 4 m to 2 m and an annotated ratio of 8 m to 4 m both have log gap `log(2)≈0.693`. This loss constrains relative geometry, so it cannot teach a scene-wide scale by itself.

| Training family | Primary valid pixels | Joint observations | Rejected contradictions | Accepted cross-region pairs | Scenes with pairs | Pairs after 5%-width misalignment |
|---|---:|---:|---:|---:|---:|---:|
| ARKitScenes | 1,493,133 | 1,493,133 | 33,455 | 17,732 | 15/16 | 13,012 |
| Argoverse 2 | 238,987 | 128,270 | 9,108 | 2,036 | 16/16 | 565 |

The median of per-image candidate-pair discrepancies, before the final gap filter but after endpoint agreement/homogeneity checks, was .0071 log units for ARKit and .0020 for AV2. Under deliberate misregistration it rose to .0181 and .0355. The large pair counts are correlated: there are only 32 scenes and the procedure prefers stable, supported coarse regions. Agreement does not verify truth at occlusions or on moving objects. The AV2 cross-check reproduced the staged geometry of 32 sweeps exactly using separately composed camera transforms and rasterization; largest camera/measurement time separation was 77.94 ms. This verifies coordinate handling, not the accuracy of timestamp/pose assumptions for dynamic objects. Correcting the upstream normal estimator's treatment of unknown depth recovered 37,888 valid normals on ARKit fitting frames without changing any previously finite normal.

Joint coverage is depth-dependent: 85% of ARKit primary labels are below 2 m, and just 37 are beyond 5 m; every one of those 37 was rejected. AV2 joint coverage ranged from 26% (2–5 m) to 69% (40–80 m). These training targets cannot establish whether cleaning or ratio supervision is reliable at every deployment distance.

[Sensor audit data and range counts](supervision_audit_with_range.json) · [training protocol](PROTOCOL.md) · [primary-source comparison](SUPERVISION_SOURCES.md)

## Learning curves and matched comparisons

The two-update synthetic check established finite backpropagation through the full B objective and optional ratio term. The completed 1,728-token ordinary trajectory (`O1728`) produced the following development scores (U, shared RGB input and paired support):

| Updates | ARKit raw / aligned AbsRel | AV2 raw / aligned AbsRel |
|---:|---:|---:|
| 0 | .07783 / .01621 | .08985 / .07242 |
| 16 | .06145 / .01811 | .07803 / .07348 |
| 64 | .05159 / .02079 | .07888 / .07128 |
| 160 | .04714 / .01865 | .07307 / .07025 |
| 320 | .03428 / .01662 | .07476 / .07421 |

**What more training bought.** At 320, raw U AbsRel was 56.0% lower for ARKitScenes and 16.8% lower for AV2 than untouched. The paired scene-resampled 95% intervals for the absolute raw changes were [−.08749, −.01464] and [−.02913, −.00154] on only four groups per domain. ARKit had 353,621 paired valid pixels (100%); AV2 had 62,181 of 62,571 (99.38%). Unsigned image-wise log-scale errors fell from .07622 to .02627 for ARKit and .04941 to .01288 for AV2. Aligned U AbsRel was slightly worse than untouched in both at 320, and AV2 wide log-ratio error increased from .05868 to .06695 (paired difference +.00827 [.00510, .01177]). The evidence supports scale-related gains on same-family development, but it does not establish transferable shape gains.

**Convergence.** Across the first and last 64-update segments, mean fitting global point loss declined from .01004 to .00717 on ARKit and .00635 to .00560 on AV2. The fixed fitting panels' U aligned AbsRel also declined (.01342→.00852 and .17060→.15020). ARKit development raw error improved from 160 to 320; AV2 raw and aligned error were lowest at 160 among the measured checkpoints. There is no single convergence point supported by these observations. O1728 took 19.2 minutes wall time, with 3.95 GB peak process RSS and 6.78 GB max sampled MPS driver allocation. No claims about CUDA throughput follow from those measurements.

![Ordinary fine-tuning learning curves](figures/learning_curves.png)

### Matched 1,200-token convergence

On in-family development with 1,200 inference tokens, `O1200` went from .05462 to .04009 to .03258 raw U AbsRel on ARKit and from .09677 to .08144 to .07951 on AV2 (updates 0, 160 and 320). Raw error kept improving at that inference resolution. At 3,600 inference tokens, more updates on the same images did not yield the same result: 160→320 increased raw development errors .04933→.05611 (ARKit) and .07392→.07781 (AV2); Middlebury .48944→.49829 and Boreas .18142→.18944 also rose. On the fitting panel, ordinary 1,200-token aligned error fell .01386→.00769 on ARKit and .17158→.15097 on AV2 (0→320). This is continued optimization of the seen groups and evidence of poor transfer with more repeats. It is not a finding that all longer training fails or that the converged solution has been reached. Training losses across different target masks/extra terms are not directly comparable.

### Label changes, metric scale and transfer

All rows below use the same 3,600-token inference budget, common RGB preprocessing within each cohort, unknown intrinsics (U), and paired score support. Entries are raw / median-log-aligned AbsRel; lower is better.

| Fitting arm / updates | ARKit dev (4 visits) | AV2 dev (4 logs) | Middlebury (7 scenes) | Boreas (5 routes) |
|---|---:|---:|---:|---:|
| Untouched ViT-L | .09750 / .02053 | .10165 / .06891 | .49142 / .04371 | .18596 / .13679 |
| Ordinary / 160 | .04933 / .02000 | .07392 / .07034 | .48944 / .04525 | .18142 / .13452 |
| Ordinary / 320 | .05611 / .01962 | .07781 / .06973 | .49829 / .04722 | .18944 / .13293 |
| Cleaned / 320 | .05372 / .02249 | .07957 / .06852 | .49744 / .04569 | .17899 / .13613 |
| Cleaned + verified ratios / 320 | .05554 / .02096 | .07695 / .06951 | .50169 / .04633 | .18458 / .13525 |
| Ordinary, 16 groups / 160 | .04316 / .02340 | .07652 / .06860 | .49762 / .04393 | .17851 / .13638 |

- **Cleaning contrast (cleaned minus ordinary):** Boreas raw U AbsRel improved by .01045 at 3,600, but the scene-paired interval [−.0255, +.0060] crosses zero and aligned/wide errors moved in the opposite direction. At 1,728 and 3,600 the Middlebury differences were small; there is no consistent joint gain. This contrast captures the effect of *removing disagreements*, which also changes label density. It does not separate label reliability from the effect of randomly losing the same number of measurements.
- **Additional ratios (cleaned + ratios minus cleaned):** On AV2 dev, 3,600-token wide log-ratio error .05681→.05308, a difference of −.00372 [−.00541, −.00161]; raw U AbsRel .07957→.07695. At 1,728, the wide error also improved, but raw was essentially unchanged and aligned error worsened. Boreas raw worsened at 3,600 by +.00559 [.00177, .00942] and at 1,728 by +.00603 [.00430, .00823]. Middlebury did not improve on raw, aligned, or wide-ratio scores relative to the same cleaned training at either resolution. AV2's gain is a same-family geometric signal with limited support, not a reason to scale this objective on its own.
- **What the ratio arm optimized:** On the AV2 fitting panel (1,200 tokens, U, paired support), adding ratios reduced wide error .11476→.09786 but increased aligned U AbsRel .14858→.18395. The weighted ratio term was about 61% of the sum of ordinary losses on the initial 32 AV2 updates and 38% on the last 32, versus 5.5% and 3.5% for ARKit. This suggests a real change in what the model optimized. It also justifies controlling relative loss weight by source in a follow-up, rather than assuming a common coefficient results in comparable supervision strength. The three matched arms covered the exact same 64 fitting view IDs across the 320 step/ID/view/LR sequence.
- **Data quantity at 160 updates:** 32 vs 16 scenes improved raw U AbsRel on Middlebury by −.00818 [−.01131, −.00472] at 3,600, but aligned shape was slightly worse and there was no consistent raw win on the other domains. Raw gains on ARKit favoured the 16-group arm, while aligned scores favoured 32. The contrast controls updates and image exposures, not the identity of additional scenes or repeat frequency. It does not establish a scaling law.
- **Inference resolution, exactly the same weights:** Untouched 1,728→3,600 lowered Boreas raw U AbsRel .20718→.18596 and aligned .14668→.13679. On Middlebury the same change raised boundary F1 .295→.407 on the fixed dense GT grid, but did not improve raw/scale-aligned error. For the 320-step ordinary checkpoint, 3,600 helped Boreas raw down from .20873 to .18944 and increased Middlebury boundary F1 .269→.383. Higher resolution raised same-family ARKit raw error and was not a uniform boost. Input RGB and output label grid are held fixed in each resolution pair; the metric differences are distinct from training compute.
- **Support and secondary metrics:** all expected 8 development and 12 diagnostic frames scored for every fixed variant. Common support at 1,728/3,600 was 353,621/353,621 ARKit pixels, 62,158/62,571 AV2, 12,838,827/12,838,827 Middlebury, and 162,883/168,714 Boreas. At 3,600 ordinary320→cleaned→ratios, Boreas δ1 was .724→.733→.721; RMSE 13.44→13.48→13.46 m. Middlebury boundary F1 .383→.361→.369. Edge metrics on this dense native GT grid are not comparable to S9's finer preprocessing and evaluation grid. The complete per-scene scored support and metric values are in [dev data](results/dev_per_frame.csv) and [external data](results/external_per_frame.csv).

All intervals above are descriptive paired bootstrap intervals with 4–7 independent groups, one seed and no multiplicity adjustment. A favourable effect on one dataset or one metric is insufficient for the study's generalization claim. Middlebury baseline raw error was already high (~.49) and the mean of the scene-wise median signed log-scale errors was −.785 at 3,600. All three 320-update arms retained much of this underprediction. Training ARKit scene-median labeled z spans 0.45–2.09 m; diagnostic Middlebury spans 0.75–13.29 m. The camera horizontal field-of-view proxy `2 atan(width / (2 fx))` spans 47.9–62.2° in ARKit vs 34.6–58.1° in Middlebury, while the training AV2 camera spans 62.5–62.9° vs 79.3° on all Boreas routes. This supports testing broader scale and camera coverage; these covariate measurements do not establish the cause of the accuracy gaps. [Per-scene camera and depth data](results/data_coverage.csv).

### What changed the metric depth?

MoGe-2 returns `D = s (z + t)`, with learned scalar `s`, the predicted point map's optical-axis coordinate `z`, and a model-derived shift `t`. A change in `z+t` can change scene-wide depth magnitude even when median-log-aligned shape barely changes. To distinguish that from the effect of `s`, the post-hoc swap recomputed both scale outputs from the same frozen RGB encoder at each resolution and exchanged the scalar between the untouched and 320-step ordinary checkpoints. The point-map branch retains its own recovered focal/shift and mask. No fitted calibration, ground truth, or known intrinsics were used to produce any of the four predictions.

| Weight/readout combination | ARKit dev | AV2 dev | Middlebury | Boreas |
|---|---:|---:|---:|---:|
| Untouched points and scale | .09750 | .10170 | .49142 | .18625 |
| Untouched points, adapted scale | .08662 | .11922 | .49570 | .18577 |
| Adapted points, untouched scale | .06365 | .07429 | .49250 | .18455 |
| Adapted points and scale | .05611 | .07792 | .49829 | .18975 |

This is **raw U AbsRel at 3,600 tokens on the swap-specific common mask** (same groups as above, with 62,211 AV2 and 163,158 Boreas pixels). The trained point map with original `s` improved ARKit and AV2 by .03385 and .02741 respectively; their descriptive paired intervals excluded zero. The trained scale with original points worsened AV2 by .01751 [.00952, .02551]. Neither branch alone established transfer: the small Boreas point-map raw gain had a broad interval [−.07146, +.06806], and neither swap improved Middlebury raw error. The 1,728-token analysis agrees that the gain in development is mainly carried by changes in the point readout and its depth magnitude. This does not establish that discarding scale training would help; the swap combines components originally optimized together. [Swap results](results/scale_swap.csv) · [per-scene paired contrasts](results/scale_swap_paired.csv).

### Encoder adaptation and resource limits

Synthetic and real full-backbone gradients ran in FP32 on MPS. The all-trainable recipes updated 330.90M parameters, including the metric-scale head, on the same image/view stream as ordinary. The conservative run changed only the encoder peak LR from `5e-6` to `5e-7` at the same decoder schedule. Development at 1,200-token inference, U, raw / aligned AbsRel:

| Recipe | Updates | ARKit dev | AV2 dev |
|---|---:|---:|---:|
| Ordinary frozen | 64 | .05039 / .01999 | .08513 / .07584 |
| Full, encoder LR `5e-6` | 64 | .14970 / .06129 | .19386 / .09136 |
| Full, encoder LR `5e-7` | 64 | .04231 / .02520 | .08486 / .07655 |
| Ordinary frozen | 160 | .04009 / .01797 | .08144 / .07955 |
| Full, encoder LR `5e-7` | 160 | .02774 / .02067 | .08062 / .07826 |

The apparent 64-step failure was strongly learning-rate-dependent, so it does not establish an architectural limit. At 160, conservative full tuning lowered raw ARKit error by .01235 against ordinary, but the paired interval [−.02751, +.00573] included zero; aligned error increased +.00270 [.00085, .00525]. AV2 raw improvement was only .00082 [.00008, .00143], with similarly small geometry changes. The lower-LR run is development-only and does not establish transfer. The 64-update original recipe took 4.56 min; the conservative 160-update run took 9.42 min. Both peaked at **13.33 GB sampled MPS driver allocation**. System-wide swap grew by a sampled maximum of 760 MiB during the latter, just below the preregistered 768 MiB stop; available memory never fell below 31% at the sampled checks. That pressure and the small reused scene pool limit additional all-backbone work locally.

![Conservative and original encoder learning-rate comparisons](figures/encoder_curves.png)

The three 320-step matched 1,200-token runs took 14.44, 12.96 and 16.64 min (ordinary, cleaned, relations; ~5.61 GB max sampled driver allocation each). Device/OS background load and cache warm-up were not controlled to benchmark throughput; equal update counts and RGB exposures define the training-budget comparison. The unlocked ordinary data-size control completed 160 updates in 8.36 min. The study completed **1,664 real optimizer updates across seven trajectories**, at most 320 per arm. Thousands of updates over the same 32 groups would not resolve the transfer and data-coverage questions. No latency was extrapolated to CUDA.

## Next decision

**Prioritize broader, ordinary upstream training as the next control.** The selected S9 architecture was never validated by its 24-step experiment, but S10 does not revive it: an unchanged model gains raw scale accuracy with >10× the updates and better geometric labels still fail to improve both diagnostic families. A same-data ordinary training control with stable encoder optimization and more diverse metric supervision is the next meaningful experiment. Keep cleaned and cleaned-plus-ratio arms as an additive supervision comparison, require held-family wide-ratio and raw gains together, and avoid allocating a large campaign to the current loss. No architecture prototype is justified by the S10 evidence.

The [bounded CUDA pilot](NEXT_EXPERIMENTS.md) specifies locked partitions, the matching and throughput gate. New data should target scene-level diversity across metric distances, cameras and families before adding more repeats or components. The consolidated proposed ceilings are **20 GB new downloads, 60 GB GPU-host scratch, and 12 GPU-hours/$30 total at ≤$2.50/hour**, including preflight. No GPU time or significant new acquisition has been authorized.

## Reproducibility

[Journal](RESEARCH_JOURNAL.md) · [frozen input plan](cohort_plan.json) · [staged manifest](dataset_manifest.json) · [update telemetry](results/updates.csv) · [command/configuration replay](results/replay.json) · [checkpoint retention](results/checkpoint_retention.json). The exact S10 staging, source snapshots, logs and retained checkpoints are under `DepthModelMax_Research/.scratch/research_reset_s10/`. Data transfers charged 116,407,928 bytes. Initial model weights were already local. Cleanup removed 2.04 GB of intermediate weights with preserved predictions and recorded hashes; retained scratch was 5.22 GB, including 3.18 GB of endpoint/checkpoint tensors supporting the comparisons. Tests: 11 selected checks passed in the shared environment. Historical S7/S9 measurements are reported separately. No model jobs remain.
