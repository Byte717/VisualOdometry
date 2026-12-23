# R1 protocol: is per-image metric scale error reducible from one RGB image?

Frozen 2026-12-22 before computing any quantity below. Directive: `../../context/driver/R1_directive.md`. Its thresholds stand unless amended here.

**Seen before freezing.** DIMED's published aggregates (via the literature review). An exploratory variance split on cached S7 predictions (4 views per scene, exposed): view share .83 ARKitScenes, .85 Argoverse 2, .59 SUN. Neither counts as a test.

**Notation.** `e = ln(prediction / truth)`, median over valid pixels; positive means too far. U = no intrinsics, K = supplied. Raw = no alignment.

## R1.0 Cross-model error structure (DIMED public per-image results, no inference)
Source: `hljiang/DIMED` at `4e0fb8cb`, CC BY 4.0. All seven sets are exposed, so this is diagnosis only. ETH3D scenes in V6 confirm/final buckets are dropped before any statistic. `e = -ln(metric_scale)`.

Eight no-K architectures, one checkpoint each: moge2, moge3, foundationgeo, metricanything_pointmap, depth_pro, depthpro2, unidepth_v2, unik3d. MoGe-2, MoGe-3 and MetricAnything share lineage, so a "distinct lineage" subset (moge2, foundationgeo, depthpro2, unidepth_v2, unik3d) is also reported.

Groups: KITTI drive, ETH3D scene, DIODE scan, HAMMER scene number. NYUv2, iBims-1 and DDAD have no usable scene names here and enter only the between-dataset and total parts.

1. Variance split of `e` within each set: scene and view components (one-way random effects).
2. Error correlation between architectures: total, within set, and within scene.
3. Shared part: mean pairwise covariance over mean variance. It is the floor for averaging many such models.
4. Combination: leave-one-dataset-out weights and offset against the best single model (chosen on the other sets) and against an equal log average. Metric: mean |e|, equal weight per set, scene bootstrap.
5. Consensus curve for MoGe-2: |median e| over N views of a scene.
6. K effect: `e_K - e_U` against `e_U`, per model.

Reading rule: if model-specific error is large and leave-one-out combination beats the best single model by at least 10% in mean |e| with an interval above 0, model diversity is a usable information source. If the shared part is at least 80% of variance within scenes, it is not.

## R1.1 to R1.4
Blocks A to D of the directive, with these amendments.
- **Frontier table (A2)** uses DIMED for exposed sets instead of repeating those runs. New inference is limited to MoGe-2, MoGe-3, MetricAnything-PointMap, FoundationGeo-1.1 and UniDepthV2 on families DIMED lacks. Depth Pro 2 needs the user to accept Apple's research licence; it is listed, not downloaded.
- **Added control:** a decoupled copy of the scale backbone trained on existing real metric data with geometry frozen. MAGE's ablation reports about half its gain from this alone, so any later method must beat it.
- **Families, exposures and counts** are fixed in `PANEL.md` before scoring.
