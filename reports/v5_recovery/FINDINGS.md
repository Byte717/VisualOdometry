# V5 recovery findings

## Did V5 improve its own initialization?

On the reserved iBims-1 and ETH3D benchmarks, the frozen V5 accuracy winner increased common-input, unknown-camera raw AbsRel by **58.2%** relative to the unmodified MoGe-2 ViT-L checkpoint. The paired 95% interval is **+31.5% to +91.2%**. Raw AbsRel rose from 0.1270 to 0.1612 on iBims-1 and from 0.1107 to 0.2180 on ETH3D. Median-aligned AbsRel increased by **3.0%** overall, with a paired interval of **+0.3% to +6.0%**. The gap between raw and aligned measurements indicates that metric scale accounts for much of the error increase.

On historical NYU and DIODE, the same winner increased composite raw AbsRel by **12.1%** [4.6%, 17.7%] while reducing median-aligned AbsRel by **5.3%** [2.2%, 6.4% reduction]. The raw errors improved on DIODE indoor and worsened on NYU and DIODE outdoor. The improvements support a narrower historical shape result. All 17 frozen trained entries with complete reserved common-input, unknown-camera coverage had higher raw AbsRel than their capacity-matched initialization.

The reserved comparisons pair all 100 iBims-1 images and all 454 ETH3D images. The composite is the geometric mean of the two domain means. The iBims-1 interval is conditional on the archive because it supplies no independent scene grouping. ETH3D has 13 scene groups. The intervals quantify evaluation sampling variability for the recorded checkpoints. Publisher pretraining overlap remains undetermined.

### Verified common-input, unknown-camera measurements

| Model | NYU | DIODE indoor | DIODE outdoor | iBims-1 | ETH3D |
|---|---:|---:|---:|---:|---:|
| Unmodified MoGe-2 ViT-L | 0.08622 | 0.21216 | 0.41880 | 0.12696 | 0.11068 |
| V5 accuracy and efficiency export | 0.10105 | 0.20125 | 0.53056 | 0.16125 | 0.21801 |
| V5 conventional G ViT-L | 0.48035 | 0.45225 | 0.48948 | 0.47982 | 0.49649 |
| Conventional fine-tuning B ViT-L | 0.21708 | 0.62482 | 0.91027 | 0.37710 | 0.41770 |
| V4 A1 | 0.08749 | 0.16946 | 0.48003 | 0.12781 | 0.29427 |
| MoGe-3 ViT-L | 0.08958 | 0.21424 | 0.41639 | 0.13004 | 0.10953 |
| MoGe-3 ViT-G | 0.10276 | 0.22532 | 0.43284 | 0.10785 | 0.13127 |

On the reserved composite, V5 had 57.1% higher raw AbsRel than MoGe-3 ViT-L [27.4%, 93.0%] and 57.6% higher than MoGe-3 ViT-G [24.2%, 99.7%]. The point estimate versus V4 A1 was 3.3% lower with an interval from 18.8% lower to 13.0% higher. The recovered UniDepthV2 ViT-L comparison increased V5 raw AbsRel by 40.2% [13.7%, 71.6%]. DA3 Metric Large and Metric3D appear in the known-camera tables. [All four benchmark modes](REPORT.md)

## LoRA and conventional fine-tuning

The LoRA arm reduced reserved raw AbsRel by **61.6%** [51.8%, 69.1% reduction] and median-aligned AbsRel by **64.5%** [61.6%, 67.7% reduction] relative to the matched conventional-backbone G arm. Both candidates ran 2,480 optimizer updates on 19,840 draws at effective batch 8 and microbatch 1. Both began backbone adaptation at step 620. The conventional arm trained 77.18M parameters, including 50.40M encoder parameters. The LoRA arm trained 26.92M parameters, including 131,072 LoRA parameters. Both used peak decoder and correction rates of 2e-5 and 2e-4. The configured encoder and LoRA peak rates were 4e-6 and 5e-5 respectively.

The logged median preclip gradient norm was 11.29 for conventional G and 8.07 for LoRA. Their logged maxima were 156.26 and 17.83. Every logged sample exceeded the clipping threshold of 1.0. Both recorded an initial development-probe score of 0.2023. At the matched endpoint, the score was 0.4666 for conventional G and 0.2375 for LoRA. Conventional G reached its best post-unfreeze validation at step 1,240. The equal-exposure protocol evaluated its final step 2,480. The last-quarter training metric loss had medians of 0.4522 and 0.1856, and the anchor loss had medians of 0.2674 and 0.0637. These measurements associate the LoRA result with much smaller optimization and geometry drift under a different parameterization and learning-rate schedule.

The conventional fine-tuning control B also degraded geometry. B ViT-L increased reserved raw AbsRel by **234.8%** [189.4%, 304.4%] and aligned AbsRel by **60.0%** [50.4%, 73.5%] relative to pretrained ViT-L. B ViT-B increased the same metrics by **128.4%** [90.6%, 175.2%] and **219.9%** [191.6%, 260.0%] relative to pretrained ViT-B.

## Frozen accuracy and efficiency roles

The accuracy role is G.vitl.s0.lora. The efficiency role is main.vitl, which continued from that same trajectory. It ran 3,720 additional updates on 29,760 additional draws, reached step 6,200, and terminated at the development plateau. Its retained best was still parent step 2,480. Both full-development selection scores equal 0.21290644572586026.

The checkpoint containers have different SHA-256 hashes. All 206 adaptation tensors match, all 541 exported tensors match, and both exported model files have the same SHA-256. Successful prediction records match in all 20 final benchmark cells. Development timing on the same physical GPU measured 66.9485 ms for the accuracy role and 66.9307 ms for the efficiency role. Their p90 timings were 67.36 and 67.55 ms respectively. The sub-0.03% median difference came from two measurements of the same exported weights.

## Missing predictions and ablation coverage

E.vitb.s0 completed all 3,230 scheduled updates and retains its matched final checkpoint. On ETH3D image kicker/DSC_6496, row 211, its unknown-camera prediction left 14,187 of 1,538,740 ground-truth pixels invalid at common input and 13,991 at native input. The common-input result contained 3,825 invalid base-depth pixels before reprojection to the GT grid and a finite corrected log-depth field. The benchmark emits a per-image measurement when every scored GT pixel has supported positive depth. Both strict ETH3D cells remain incomplete.

F versus E at ViT-B seed zero improved historical raw AbsRel by **41.7%** [35.2%, 52.5% reduction]. A retrospective invalid-pixel cost of 1.0 retains all 454 ETH3D images and gives a reserved seed-zero reduction of **34.2%** [20.1%, 45.0% reduction]. The strict reserved seed-zero comparison stays unavailable. The strict reserved raw results for seeds one and two are +4.8% [−8.1%, +18.8%] and −8.2% [−26.9%, +14.6%]. Across seeds the independent-supervision ablation has mixed raw metric-depth outcomes.

The original supervisor recorded a separate iBims-1 camera failure for lab_11. Its published normalized intrinsics contain a nonzero skew term. The image has legitimate unknown-camera scoring and is outside the known-camera cohort. The known-camera iBims-1 benchmark has 99 images. E.vitl.s0 completed matched training and failed the full development coverage requirement. Its evaluation is retrospective and its measurements cannot change either selection role.

The Lambda recovery completed all 750 benchmark cells. There are 707 complete metrics cells, 23 cells with documented failed predictions, and 20 camera-inapplicable cells. Both full-precision retries reproduced invalid geometry. E.vitb.s0 on ETH3D row 211 still had 14,134 invalid GT pixels in FP32, and F.vitb.s0 on DIODE row 362 still had 382. The recorded base-depth solver placed pixels at or behind the camera. [Coverage and failure records](image_failures.csv) · [Precision diagnostics](precision_diagnostic.json)

## Campaign accounting

The original scheduler elapsed 47.01 wall-clock hours against its 72-hour budget. The preflight recorded another 0.88 hours of preparation. Worker GPU accounting totals **35.73 GPU-hours**, including **25.13 training GPU-hours**. Sampled GPU utilization represents an estimated **29.05 fully utilized GPU-hours** during observed periods. These figures use recorded worker durations and observed allocation time for interrupted attempts. The total is distinct from reservation or billing hours.

Across 19 training jobs, the logs record **59,720 optimizer updates** and **477,760 fresh image draws** after subtracting inherited continuation exposure. The frozen training split included 686 NYU rows, 22,157 DIODE rows, 2,000 Hypersim rows, 2,590 Virtual KITTI 2 rows, and 3,224 TartanAir rows. Seventeen candidates reached their matched exposure limits. The two continuations stopped at their development plateaus. The campaign audit preserves individual step and image counts, checkpoint hashes, training and validation curves, and supervisor attempt history.
