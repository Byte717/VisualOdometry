# R2 Block A and parity

All sets here are exposed. |e| = mean |ln(pred/truth)|, no intrinsics, equal weight per set, scene-bootstrap intervals.

**Frozen ensemble:** MetricAnything PointMap, FoundationGeo-1.1, UniDepthV2-L, UniK3D-L, equal log weights. This does not change from here on.

| | macro abs e | gain vs MetricAnything, % |
|---|---:|---:|
| MetricAnything (best available single) | .115 | 0 |
| Frozen ensemble | **.101** | **12.3 [5.4, 18.1]** |
| MetricAnything size + UniK3D camera | .125 | -8.1 [-12.6, -3.4] |
| MoGe-2 size + UniK3D camera | .122 | -5.8 [-11.4, 0.4] |
| MoGe-2 | .146 | -26.6 [-37.4, -16.9] |

- **One better camera model does not explain the gain.** The two-model control is worse than MetricAnything alone.
- **The ensemble does not win everywhere.** It is worse than MetricAnything on ETH3D (.107 vs .101) and DDAD (.088 vs .069).
- **Lineage claim dropped.** Registered test: once error correlation is in the regression, the same-lineage coefficient is -1.1 [-3.6, 0.8] points per sd and correlation is -5.5 [-7.8, -2.5]. Labelling FoundationGeo as MoGe-derived gives -2.3 [-4.5, -0.3], so the answer depends on that label. Low error correlation is the supported description, not "independent lineage".
- **An arbitrary pair usually loses.** The mean pair gain is -9.6% against its better member. Averaging helps only for members of similar accuracy.
- **Averaging models shrinks the within-scene term** (MetricAnything to ensemble, sd): KITTI .063 to .044, DIODE .175 to .155, HAMMER .233 to .178; not ETH3D (.107 to .112).
- **Views add to models.** Eight views cut ensemble |e| by 28% KITTI, 26% ETH3D, 29% DIODE, 21% HAMMER. This uses true scene membership.

## Parity
TUM-Ref, 215 images, six models, both regimes: **all 12 pass**. Median difference from the published per-image error is .0002 to .0007, correlation .9998 or more (`parity.json`). MoGe-3 is not run: it needs FlexGEMM built from source.

First attempt failed for the MoGe-type models because raw frames were used. The benchmark recentres the optical axis (7.6 px vertically here) and turns off output masking.

**Side observation, not yet a finding.** That small change moved MoGe-2's error by .061 (median) and about .01 for MetricAnything and FoundationGeo. Framing and masking changed together, so the cause is not separated.

**Correction, 2026-12-23 13:41 EST (lead).** The mean pair gain is -9.5%, not -9.6%. The file `a_dimed.json` holds -9.607 for the 40 pairs of one family and -9.529 for the 131 others; over all 171 pairs that is -9.548. No conclusion changes.
