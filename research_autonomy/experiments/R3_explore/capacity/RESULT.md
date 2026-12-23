# Capacity extrapolation (shared-bias-1, error-model-1, other-fields-3): all three killed

**Question.** Does giving the small checkpoint of a model line a negative weight, new = base + k*(large - small), lower raw scale error on held-out dataset families?

**Method.** `PLAN.md`, `test.py`. Published per-image errors, no intrinsics, raw (no alignment). One k per held-out set, fitted on the dev half of the other six. Sets: NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER.
Scenes per half (same order): dev 327, 14, 6, 50, 500, 10, 4; judge 327, 14, 4, 50, 500, 10, 3. No image is missing in any model.

## Judge half (gain = % lower macro mean |e|, 95% scene bootstrap, k fixed)
| Arm | base | new | gain | dev gain |
|---|---:|---:|---:|---:|
| Frozen ensemble + k*Delta (shared-bias-1, error-model-1) | .1009 | .1002 | 0.8 [0.2, 1.2] | -0.7 [-3.4, 1.1] |
| Three large models + k*Delta (other-fields-3) | .1160 | .1152 | 0.7 [-0.4, 1.7] | -1.5 [-4.3, 0.7] |
| Ensemble, w = 0.5 | .1009 | .1139 | -12.9 [-18.1, -8.2] | -11.4 |

Single large model (pooled ensemble k / own k): MoGe-2 -1.5 / -2.4, UniDepthV2 1.6 / 0.3, UniK3D -0.4 / -0.2, Depth Pro 2 (own k only) -1.9. No lineage reaches 3%.

Controls on the ensemble (three-large comparator in brackets):

| Control | gain | fitted k |
|---|---:|---|
| Unrelated small model (Depth Pro 2 S) for each sibling | 1.9 [0.5, 3.6] (2.1) | negative, so it is added with positive weight |
| UniK3D-L minus UniDepthV2-L | 1.0 [-0.2, 2.3] (3.7 [1.6, 5.7]) | .12 to .24 |
| Constant shift | -1.7 [-3.0, -0.7] (-2.7) | about -.01 |
| Delta shuffled within set | -0.7 [-1.0, -0.4] | about .01 |
| Small siblings averaged in with positive weight | -20.9 [-26.7, -14.7] (-16.2) | equal weights |

Swapping small siblings between lineages (single models): MoGe-2 -5.0, UniDepthV2 -0.1, UniK3D -7.0. A swap leaves the three-lineage mean unchanged, so that control says nothing about the ensemble form.

## Per family, registered arms (judge gain %)
| | NYUv2 | KITTI | ETH3D | iBims-1 | DDAD | DIODE | HAMMER |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ensemble | -0.6 | -2.1 | 5.2 | 1.4 | -0.8 | 0.0 | -0.0 |
| Three large | -0.8 | -1.2 | 8.5 | -0.9 | -4.6 | 0.2 | 0.3 |

The small judge-half gain is ETH3D alone (4 scenes). Without ETH3D both arms are about 1% worse.

## Kill rules
| Idea | Rule outcomes | Verdict |
|---|---|---|
| shared-bias-1 | gain 0.8% < 5% (fail); interval above 0 and no set > 5% worse (ok); slope at k=0 favours extrapolation in 4 of 7 sets on judge, 3 on dev (< 5, fail). Cross-lineage control recovers more than the whole gain, so the shrinkage explanation is dropped | killed |
| error-model-1 | 0.8% < 4% (fail); k > 0 in 7/7 (ok); no set > 5% worse (ok); best control gains more than the method (fail); 0 of 4 lineages reach 3% | killed |
| other-fields-3 | k > 0 in 7/7 (ok); 0.7% < 6% and interval includes 0 (fail); 0 of 4 lineages reach 5%, so no trained form | killed |

Within-set error correlation between large and small (judge / dev): MoGe-2 .63 / .70, UniDepthV2 .59 / .48, UniK3D .51 / .46, Depth Pro 2 .73 / .79. Set biases agree in sign in 5 to 7 of 7 sets.

## Reading
The small sibling should not be averaged in (that costs 16 to 21%), but subtracting it buys almost nothing: the best k is near zero.

## Caveats
- All seven sets are exposed public benchmarks. Three ideas here count as one family (one method).
- Averaging published per-image errors approximates the median of the averaged depth map.
- HAMMER (3) and ETH3D (4) judge scenes are very few. NYUv2, iBims-1 and DDAD count each image as a scene, so intervals are probably too narrow.
- True intrinsics, dev only: ensemble -0.4 [-5.8, 3.2], three large -1.6 [-8.2, 3.2].
- The zero-gain-on-training-families prediction was not tested (no training lists).
- Judge looks: 3 registered calls plus 20 required-arm and control calls (`../judge_log.jsonl`, labels shared-bias-1, error-model-1, other-fields-3, capacity-family). Nothing was changed afterwards.
