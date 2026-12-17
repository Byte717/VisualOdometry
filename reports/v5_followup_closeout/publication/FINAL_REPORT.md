# V5 follow-up final report

Frozen accuracy model **vitl.decoder.w0411**. Frozen efficiency model **A.vitl**.
Best eligible pretrained-weight adaptation **vitl.decoder.w0411**.

## Held-out comparisons

The primary analysis uses common input and unknown camera. KITTI is resampled by scene. GSO contains one archived image per named object and is resampled by paired image, conditional on this archive. Lower error is better. The held-out archives were screened for exact image overlap against campaign data. Overlap with original model pretraining is unknown.

The publisher configures KITTI as metric and leaves GSO without a metric depth unit. GSO scale-aligned errors support shape comparisons. Its raw errors and the frozen equal-domain raw aggregate are retained as archive-scale diagnostics. [Pinned MoGe config](https://raw.githubusercontent.com/microsoft/MoGe/74fbce054ebed49800de42d0ad0e83495065719a/configs/eval/moge2.json) · [Official evaluation documentation](https://github.com/microsoft/MoGe/blob/main/docs/eval.md#configuration)

- Selected ViT-L adaptation vs pretrained ViT-L, kitti reserved. +30.52% (95% CI +25.40% to +35.68%, higher error).
- Selected ViT-L adaptation vs pretrained ViT-L, gso reserved (archive-scale). -1.82% (95% CI -1.85% to -1.80%, lower error).
- Selected ViT-L adaptation vs pretrained ViT-L, equal weight (archive-scale). +13.20% (95% CI +10.95% to +15.41%, higher error).
- Decoder vs calibration only, kitti reserved. +16.32% (95% CI +13.95% to +18.67%, higher error).
- Decoder vs calibration only, gso reserved (archive-scale). -0.78% (95% CI -0.80% to -0.76%, lower error).
- Decoder vs calibration only, equal weight (archive-scale). +7.43% (95% CI +6.34% to +8.51%, higher error).
- Decoder vs pretrained geometry, kitti reserved. +0.02% (95% CI -0.02% to +0.07%, interval spans zero).
- Decoder vs pretrained geometry, gso reserved. -0.02% (95% CI -0.05% to +0.01%, interval spans zero).
- Decoder vs pretrained geometry, equal weight. -0.00% (95% CI -0.03% to +0.03%, interval spans zero).
- Decoder vs calibration geometry, kitti reserved. +0.02% (95% CI -0.02% to +0.07%, interval spans zero).
- Decoder vs calibration geometry, gso reserved. -0.02% (95% CI -0.05% to +0.01%, interval spans zero).
- Decoder vs calibration geometry, equal weight. -0.00% (95% CI -0.03% to +0.03%, interval spans zero).
- kitti reserved median predicted-to-reference scale ratio changed from 0.908 to 0.864 after decoder adaptation.
- gso reserved median predicted-to-reference scale ratio changed from 6.495 to 6.402 after decoder adaptation.

The selected run updated 12,949,924 pretrained parameters and retained step 128. Its confirmation AbsRel changed by -4.39% against pretrained ViT-L.
Confirmation on Virtual KITTI 2 changed by -4.19%. The KITTI result above measures transfer to real held-out driving imagery.

## Frontier and efficiency

| Model | KITTI AbsRel | KITTI aligned | GSO aligned | GSO raw archive scale | Batch-one median ms | Images/s | Peak GiB | Parameters (M) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A.vitb | 0.1458 | 0.0565 | 0.0190 | 4.4611 | 42.79 | 23.37 | 1.12 | 104.74 |
| A.vitl | 0.1128 | 0.0489 | 0.0158 | 6.0999 | 66.20 | 15.10 | 2.38 | 330.90 |
| V5-calibration-reference | 0.1266 | 0.0489 | 0.0158 | 6.0357 | 66.40 | 15.05 | 1.75 | 331.04 |
| vitl.decoder.w0411 | 0.1472 | 0.0489 | 0.0158 | 5.9886 | 66.05 | 15.13 | 1.78 | 331.04 |
| vitl.joint.w0415 | 0.1423 | 0.0489 | 0.0158 | 6.0024 | 67.38 | 14.84 | 1.78 | 331.04 |
| vitl.lora.w0267 | 0.1410 | 0.0488 | 0.0158 | 5.9819 | 66.54 | 15.02 | 1.75 | 331.04 |
| moge3_vitl | 0.1189 | 0.0479 | 0.0154 | 6.8634 | 306.22 | 3.26 | 1.96 | 370.28 |
| da3_metric_large | not_applicable | not_applicable | not_applicable | not_applicable | — | — | — | — |
| unidepth_v2_vitl14 | 0.0977 | 0.0518 | 0.0341 | 2.6449 | 62.80 | 15.92 | 2.70 | 353.83 |
| metric3d_v2_vit_large | not_applicable | not_applicable | not_applicable | not_applicable | — | — | — | — |
| moge3_vitg | 0.1164 | 0.0436 | 0.0126 | 5.8735 | 613.97 | 1.63 | 5.91 | 1250.74 |
| V4-A1 | 0.0981 | 0.0565 | 0.0190 | 4.4831 | 42.53 | 23.48 | 1.13 | 104.85 |

The throughput column uses elapsed time for synchronized batch-one predictions on a common NYU input, including preprocessing and host outputs. Independent profiles ran on RTX 3090s. Same-card speed ratios require matching GPU UUID and comparable internal grids. Known-camera results and model-specific grids are reported in the companion tables.

- vitl.decoder.w0411 vs moge3_vitl, unknown camera. KITTI metric +23.79% (95% CI +19.79% to +27.87%, higher error). GSO aligned +2.72% (95% CI +1.28% to +4.10%, higher error).
- vitl.decoder.w0411 vs moge3_vitl, known camera. KITTI metric +19.45% (95% CI +15.77% to +23.44%, higher error). GSO aligned +5.30% (95% CI +3.93% to +6.64%, higher error).
- vitl.decoder.w0411 vs da3_metric_large, unknown camera. KITTI metric Unavailable under the matched full-coverage protocol. GSO aligned Unavailable under the matched full-coverage protocol.
- vitl.decoder.w0411 vs da3_metric_large, known camera. KITTI metric +32.62% (95% CI +22.08% to +44.19%, higher error). GSO aligned -59.29% (95% CI -60.79% to -57.71%, lower error).
- vitl.decoder.w0411 vs unidepth_v2_vitl14, unknown camera. KITTI metric +50.70% (95% CI +23.81% to +83.67%, higher error). GSO aligned -53.72% (95% CI -55.53% to -51.88%, lower error).
- vitl.decoder.w0411 vs unidepth_v2_vitl14, known camera. KITTI metric +104.63% (95% CI +89.73% to +120.84%, higher error). GSO aligned -61.00% (95% CI -62.61% to -59.41%, lower error).
- vitl.decoder.w0411 vs metric3d_v2_vit_large, unknown camera. KITTI metric Unavailable under the matched full-coverage protocol. GSO aligned Unavailable under the matched full-coverage protocol.
- vitl.decoder.w0411 vs metric3d_v2_vit_large, known camera. KITTI metric +151.29% (95% CI +124.06% to +178.30%, higher error). GSO aligned -43.96% (95% CI -46.16% to -41.71%, lower error).
- vitl.decoder.w0411 vs moge3_vitg, unknown camera. KITTI metric +26.43% (95% CI +16.92% to +37.60%, higher error). GSO aligned +24.98% (95% CI +21.31% to +28.63%, higher error).
- vitl.decoder.w0411 vs moge3_vitg, known camera. KITTI metric +76.79% (95% CI +60.88% to +92.83%, higher error). GSO aligned +33.17% (95% CI +30.11% to +36.26%, higher error).

## Coverage and ablations

Reserved receipt counts by status are `{'not_applicable': 4, 'ok': 44}`.
Invalid predictions are recorded against the full intended set. Strict comparisons require identical coverage. Invalid-pixel cost calculations are retrospective sensitivity analyses. The confidence intervals are marginal. Selected decoder, LoRA and joint variants differ in recipe and exposure, so the family comparisons are descriptive.


## Training and exports

42.17 hours elapsed, including 41.13 elapsed hours in the training phase. GPU workers used 80.36 GPU-hours across training, profiling and final evaluation.
Training workers used 78.47 GPU-hours including their development and confirmation inference. Development profiling used 0.01 GPU-hours and final workers used 1.88 GPU-hours including export parity. There were 328,064 optimizer updates and 1,312,440 sampled training-image draws.
Cohort sizes are `{'train': {'nyu': 567, 'diode_indoor': 4715, 'diode_outdoor': 9172, 'hypersim': 0, 'vkitti2': 0}, 'pilot': {'nyu': 50, 'diode_indoor': 36, 'diode_outdoor': 36, 'hypersim': 36, 'vkitti2': 36}, 'confirmation': {'nyu': 63, 'diode_indoor': 36, 'diode_outdoor': 36, 'hypersim': 36, 'vkitti2': 36}}`.
Standalone parity receipts report export verified True, efficiency export verified True, adapted export verified True.

## Scope of the scientific claims

Use the reserved paired intervals above for claims about these specific archives. The aligned metric measures relative depth after a global rescale. The frontier comparisons apply to the fixed masks, camera inputs and effective grids in this report. Confirmation results were used to select among hundreds of trials and are descriptive of the selection process.

The original V5 recovery measured substantial raw and aligned degradation for its conventional fine-tuning control on iBims-1 and ETH3D. That result comes from a different experiment and different reserves. The archived original V5 tables accompany this report for historical context.

Additional compute is most informative for a predeclared equal-exposure decoder-versus-calibration replication across seeds, followed by scene-disjoint validation on new indoor and outdoor datasets and a common effective-resolution efficiency study.
