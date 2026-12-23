# focal-gain: camera-3, driver-5, architecture-3 (exposed data)

**Question.** When a better focal arrives, how far should depth move, and how far do the models move it?
Method and kill rules: `PLAN.md` (written after dev, before judge). Code: `test.py`. All dev and judge numbers: `result_dev.json`, `result_judge.json`.
|e| = raw metric log-scale error, mean per scene, then family, then over families. Gain > 0 means new is better.

Judge scenes: pack ETH3D indoor 2, outdoor 2, ARKit 10, Argoverse 10 (938 images); DIMED NYUv2 327, KITTI 14, ETH3D 4, iBims 50, DDAD 500, DIODE 10, HAMMER 3.
Dev scenes: pack 3, 3, 10, 10 (1034 images); DIMED NYUv2 327, KITTI 14, ETH3D 6, iBims 50, DDAD 500, DIODE 10, HAMMER 4.

## How far the rerun moves depth, against what the supplied focal implies
Judge half. "did of should (slope)": mean change in e from the rerun, mean ln(f/f_model) (negated sign convention of a pure geometric shift), and slope through the origin; 1 = full response. K = true focal, S = SfM focal.

| model | ETH3D-in | ETH3D-out | ARKit | AV2 |
|---|---|---|---|---|
| metricanything_pointmap K | -0.047 of -0.064 (0.71) | -0.044 of -0.052 (0.83) | -0.070 of -0.082 (0.87) | +0.004 of +0.029 (0.14) |
| metricanything_pointmap S | -0.047 of -0.063 (0.71) | -0.044 of -0.052 (0.83) | -0.038 of -0.047 (0.89) | -0.006 of -0.129 (0.06) |
| foundationgeo K | -0.052 of -0.065 (0.81) | -0.042 of -0.049 (0.90) | -0.048 of -0.056 (0.86) | -0.001 of -0.003 (0.30) |
| foundationgeo S | -0.052 of -0.064 (0.81) | -0.042 of -0.049 (0.90) | -0.015 of -0.021 (0.89) | -0.031 of -0.159 (0.19) |
| unidepth_v2 K | -0.032 of -0.074 (0.45) | -0.003 of -0.008 (0.61) | +0.017 of +0.046 (0.43) | -0.024 of -0.039 (0.62) |
| unidepth_v2 S | -0.031 of -0.073 (0.45) | -0.003 of -0.007 (0.61) | +0.030 of +0.081 (0.39) | -0.131 of -0.198 (0.67) |
| unik3d K | -0.010 of -0.012 (0.71) | +0.017 of +0.031 (0.70) | -0.007 of +0.004 (0.55) | +0.048 of +0.086 (0.57) |
| unik3d S | -0.011 of -0.011 (0.71) | +0.017 of +0.031 (0.70) | +0.012 of +0.039 (0.52) | -0.054 of -0.072 (0.66) |
| moge2 K | +0.001 of -0.003 (0.80) | -0.012 of -0.015 (0.80) | +0.056 of +0.065 (0.84) | +0.029 of +0.122 (0.24) |

Outside Argoverse the reruns move depth by about 0.4 to 0.9 of the geometric amount (UniDepthV2 lowest). On Argoverse MetricAnything, FoundationGeo and MoGe-2 move only 0.06 to 0.3 of it, UniDepthV2 and UniK3D 0.57 to 0.67.

## camera-3: killed
g = slope of no-focal error on the model's own log focal error (how far depth *should* move, estimated across images):

| model | dev ETH3D / ARKit / AV2 | judge ETH3D / ARKit / AV2 |
|---|---|---|
| metricanything_pointmap | 1.16 / 1.09 / 1.02 | 1.02 / 0.64 / 0.99 |
| foundationgeo | 1.44 / 1.07 / 0.38 | -0.06 / 0.47 / 0.69 |
| unidepth_v2 | 0.85 / 1.01 / -0.09 | 1.05 / 0.54 / 1.29 |
| unik3d | 0.88 / 1.05 / 0.56 | 1.60 / 0.55 / 0.93 |
| moge2 | 0.93 / 0.99 / 0.91 | 0.65 / 0.59 / 0.93 |

| comparison (judge half) | base | new | gain % [95%] | per family, base>new |
|---|---:|---:|---|---|
| true f: gain rule vs frozen | 0.0864 | 0.0720 | 16.7 [11.1, 22.3] | ETH3D-outdoor 0.116>0.107; ETH3D-indoor 0.115>0.082; ARKit 0.092>0.075; AV2 0.023>0.024 |
| true f: rerun vs frozen | 0.0864 | 0.0729 | 15.6 [10.8, 20.3] | ETH3D-outdoor 0.116>0.106; ETH3D-indoor 0.115>0.089; ARKit 0.092>0.075; AV2 0.023>0.022 |
| true f: g=1 vs frozen | 0.0864 | 0.0722 | 16.4 [11.1, 21.6] | ETH3D-outdoor 0.116>0.107; ETH3D-indoor 0.115>0.079; ARKit 0.092>0.078; AV2 0.023>0.024 |
| true f: gain rule vs better of rerun, g=1 | 0.0722 | 0.0720 | 0.3 [-0.8, 1.5] | ETH3D-outdoor 0.107>0.107; ETH3D-indoor 0.079>0.082; ARKit 0.078>0.075; AV2 0.024>0.024 |
| consensus f: gain rule vs frozen | 0.0864 | 0.0846 | 2.1 [1.3, 2.8] | ETH3D-outdoor 0.116>0.116; ETH3D-indoor 0.115>0.115; ARKit 0.092>0.087; AV2 0.023>0.022 |
| SfM f: gain vs frozen | 0.0864 | 0.0745 | 13.8 [8.6, 19.0] | ETH3D-outdoor 0.116>0.107; ETH3D-indoor 0.115>0.082; ARKit 0.092>0.082; AV2 0.023>0.026 |
| SfM f: g1 vs frozen | 0.0864 | 0.0746 | 13.7 [8.9, 18.5] | ETH3D-outdoor 0.116>0.107; ETH3D-indoor 0.115>0.080; ARKit 0.092>0.086; AV2 0.023>0.025 |
| SfM f: rerun vs frozen | 0.0864 | 0.0748 | 13.4 [9.2, 17.8] | ETH3D-outdoor 0.116>0.107; ETH3D-indoor 0.115>0.089; ARKit 0.092>0.081; AV2 0.023>0.022 |

All three kill conditions fire: (1) dev g differs by 1.06 (FoundationGeo) and 1.10 (UniDepthV2) between sources; (2) 0.3% against a 3% bar; (3) 2.1% against 3%.
g is poorly identified (the same model changes sign or doubles between halves on ETH3D), so it is not a stable model property here. The leave-one-source-out gains are 0.8 to 1.4, and the plain g=1 shift ties the rerun on the ensemble.
SfM rows: scenes accepted within 10% of the ensemble focal, 658 of 938 images; the others keep the baseline. With g=1 and the consensus focal the rule is exactly the baseline.

## driver-5: written kill rule not triggered, but the idea (a fraction beats the full change) is refuted
DIMED, four members, TRUE focal (oracle; not available at deployment). Fraction fitted leaving one set out: DDAD 0.73, DIODE 0.90, ETH3D 0.73, HAMMER 0.96, KITTI 0.80, NYUv2 0.82, iBims-1 0.81.
Best fraction within each judge set (diagnostic): DDAD 1.07, DIODE 0.89, ETH3D 1.80, HAMMER -0.30, KITTI 0.93, NYUv2 1.04, iBims-1 1.48.

| comparison (judge half) | base | new | gain % [95%] | per family, base>new |
|---|---:|---:|---|---|
| partial vs frozen | 0.1009 | 0.0890 | 11.8 [7.6, 16.7] | DDAD 0.089>0.051; DIODE 0.143>0.098; ETH3D 0.112>0.101; HAMMER 0.161>0.227; KITTI 0.041>0.027; NYUv2 0.064>0.046; iBims-1 0.097>0.074 |
| full vs frozen | 0.1009 | 0.0878 | 13.0 [8.2, 18.4] | DDAD 0.089>0.044; DIODE 0.143>0.099; ETH3D 0.112>0.099; HAMMER 0.161>0.231; KITTI 0.041>0.027; NYUv2 0.064>0.045; iBims-1 0.097>0.070 |
| partial vs full | 0.0878 | 0.0890 | -1.4 [-2.5, -0.4] | DDAD 0.044>0.051; DIODE 0.099>0.098; ETH3D 0.099>0.101; HAMMER 0.231>0.227; KITTI 0.027>0.027; NYUv2 0.045>0.046; iBims-1 0.070>0.074 |

The 11.8% over the frozen ensemble comes from the true focal; applying all of it is better. HAMMER gets much worse with a true focal under either rule, and the fraction fitted on other sets does not protect it.
Excluded: 0; images without a K run: 0.

## architecture-3: killed
Pack rows are means over MoGe-2, MetricAnything, FoundationGeo of per-image values ("raw" = raw AbsRel, "aligned" = median-aligned AbsRel, "e" = mean |e| of the three, true focal throughout). Low-resolution maps at the truth samples; Argoverse masked (4.0% of points).

| comparison (judge half) | base | new | gain % [95%] | per family, base>new |
|---|---:|---:|---|---|
| 3 models raw: stretch vs shift | 0.1245 | 0.1226 | 1.6 [0.0, 3.0] | ETH3D-outdoor 0.190>0.189; ETH3D-indoor 0.115>0.113; ARKit 0.091>0.092; AV2 0.102>0.096 |
| 3 models e: stretch vs shift | 0.0985 | 0.0960 | 2.5 [-0.0, 4.9] | ETH3D-outdoor 0.174>0.175; ETH3D-indoor 0.104>0.107; ARKit 0.068>0.070; AV2 0.047>0.032 |
| 3 models aligned: stretch vs shift | 0.0573 | 0.0558 | 2.6 [1.8, 3.5] | ETH3D-outdoor 0.063>0.064; ETH3D-indoor 0.036>0.031; ARKit 0.043>0.043; AV2 0.087>0.085 |
| moge2 raw: stretch vs shift | 0.1164 | 0.1156 | 0.7 [-2.4, 3.9] | ETH3D-outdoor 0.188>0.188; ETH3D-indoor 0.086>0.087; ARKit 0.084>0.087; AV2 0.108>0.101 |
| metricanything_pointmap raw: stretch vs shift | 0.1127 | 0.1111 | 1.4 [-1.5, 3.7] | ETH3D-outdoor 0.159>0.156; ETH3D-indoor 0.104>0.111; ARKit 0.080>0.081; AV2 0.108>0.097 |
| foundationgeo raw: stretch vs shift | 0.1444 | 0.1410 | 2.4 [0.8, 4.3] | ETH3D-outdoor 0.224>0.224; ETH3D-indoor 0.153>0.143; ARKit 0.109>0.108; AV2 0.091>0.090 |
| ensemble (approx) e: stretch vs shift | 0.0729 | 0.0710 | 2.6 [-0.1, 5.1] | ETH3D-outdoor 0.106>0.107; ETH3D-indoor 0.089>0.083; ARKit 0.075>0.072; AV2 0.022>0.021 |
| bench moge2 e: stretch vs shift | 0.0759 | 0.0768 | -1.2 [-5.5, 2.4] | KITTI 0.036>0.036; DDAD 0.057>0.062; iBims-1 0.091>0.089; DIODE 0.120>0.119 |
| 3 models raw: lambda vs better of 0 and 1 | 0.1226 | 0.1230 | -0.4 [-1.5, 0.6] | ETH3D-outdoor 0.189>0.189; ETH3D-indoor 0.113>0.114; ARKit 0.092>0.091; AV2 0.096>0.098 |

Raw AbsRel gains 1.6% against a 5% bar, with the lower interval end at zero (dev: -0.3%). Benchmark |e| is 1.2% worse, inside the 2% allowance. lambda is dropped. The one large effect is |e| on Argoverse, a set these models trained on; DDAD gets worse.

## Caveats
- Both halves are exposed and were used before. Nothing here is evidence for new families.
- Before PLAN.md, a data check (record/map matching and response slopes) read records from both halves; no method was scored there and no setting came from it. The Argoverse mask was fixed from dev only.
- Judge looks (lines in ../judge_log.jsonl): camera-3 1 main + 8 control, driver-5 1 + 2, architecture-3 1 + 17. The dev-half results already showed the outcome of each verdict.
- architecture-3 was not tested as written: benchmark raw AbsRel needs per-pixel predictions (not stored), MetricAnything and FoundationGeo have no predicted focal on benchmarks, and lambda is a log-depth interpolation.
- DIMED ensemble e is the mean of members' median errors, not the median of the averaged map. The same approximation is used in "ensemble (approx)".
- UniDepthV2's stored fov is its own ray estimate even in K and S runs; the supplied SfM focal is read from MetricAnything's S run.
- Intervals are scene bootstraps; ETH3D has 2 judge scenes per family.
