# Dataset and evaluation protocols

## Reading the tables

- `accuracy.csv` retains each campaign, checkpoint, dataset, split role, camera mode and source receipt. Compare within those fields. V3 official native ranges, V3 ZoeDepth caps, V4 cached ranges, original V5 caches and follow-up archives are separate protocols.
- Raw AbsRel, RMSE and delta1 are metric when the ground truth is documented in meters. GSO raw values are separate archive-scale diagnostics. The GSO shape column is scale-aligned AbsRel.
- The aggregate metric-scale bias is `exp(mean(log(median(predicted Z) / median(reference Z)))) - 1`. The cross-domain scalar audit also lists the median predicted-to-reference scale ratio when per-image logs exist. A sign change and the same aligned error can coexist.
- Paired estimates require identical image IDs, split identity, valid scoring support and camera conventions, with scene-cluster resampling where independent groups exist. GSO uses paired named archive images conditionally. Combined original V5 intervals preserve their published equal-domain log weighting in the separate original table.
- `inference.csv` retains the measured batch-one median, p90 when available, physical GPU identity when available, parameters and VRAM. Sustained sample throughput is computed from mean measured batch-one samples when timings were saved. The reciprocal of median latency is a separately labeled statistic, not an additional measurement.
- `benchmark_coverage_matrix.csv`, `original_v5_image_failures.csv` and `campaign_job_status.csv` document missing records, incompatible inputs, halted jobs and invalid predictions. A camera-inapplicable cell differs from a failed prediction. Inferences without full coverage stay out of strict paired claims.
- Archived receipts and model checkpoints carry original paths for provenance. The portable execution commands resolve configurable local paths.

## Benchmarks

NYU Depth V2 and DIODE indoor/outdoor have V3, V4 and original V5 recorded protocols. The original V5 reserve covers iBims-1 and ETH3D. The first V5 follow-up covers HAMMER and DDAD. The second follow-up uses the publisher’s processed KITTI Eigen test split and the GSO render archive. Dataset archive identities, calibration conventions and depth ranges are bound in the portable manifests. V4 and V5 dev subsets were used for selection. Previous final results and all of these domains are now exposed to the research team. [Publisher dataset card](https://huggingface.co/datasets/Ruicheng/monocular-geometry-evaluation)

The primary follow-up condition supplies RGB with common 384-pixel short-side preprocessing and withheld intrinsics. In the known-camera condition, adapters receive documented pinhole calibration where representable. DA3 Metric Large and Metric3D v2 have measurements in known-camera mode. A nominal common external size is compatible for end-to-end cost comparison. Internal grids are separately tracked and may differ.

## Unresolved limitations

- A1’s KITTI improvement survives mapped-clone-drive removal, but neither exact-RGB checks nor published mappings establish full scene independence or upstream pretrained-data independence.
- DIODE outdoor has few scene clusters and no clear A1 gain. DDAD lacks sufficient grouping for a scene-resampled interval. The small number of independent datasets also limits global claims.
- Some legacy records saved summaries without paired pixels, runtime samples, exact GPU assignment or per-image metric-scale logs. The corresponding table cells remain empty or carry an explicit reason.
- Known-camera and unknown-camera scores, native and common input measurements, and different cutoffs are kept separate. The frontier tables are controlled public-checkpoint measurements, not an overall leaderboard.
- Original qualitative figures are historical research illustrations. The regenerated qualitative/failure figure uses only saved depth predictions, with provenance and color limits in `figure_data/`.

## Related work

- MoGe-2 provides the pretrained metric geometry backbone used by A1 and V5. [NeurIPS paper](https://proceedings.neurips.cc/paper_files/paper/2025/hash/336572db3e99930814d6b328d4220cb6-Abstract-Conference.html)
- MoGe-3 adds sparse volumetric refinement and provides the large geometry comparators. [Microsoft Research publication](https://www.microsoft.com/en-us/research/publication/moge-3-fine-detail-monocular-geometry-estimation-with-self-guided-sparse-volumetric-refinement/)
- UniDepthV2 is an independent metric-depth comparator. [UniDepthV2 paper](https://arxiv.org/abs/2502.20110)
- DA3 and Metric3D v2 supply the camera-aware frontier controls used in our evaluation. [Depth Anything 3](https://arxiv.org/abs/2511.10647) · [Metric3D v2](https://arxiv.org/abs/2404.15506)
