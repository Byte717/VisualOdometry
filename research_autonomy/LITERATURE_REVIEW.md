# Literature review
Raw notes: `literature/topic_reviews_raw.md`; adversarial reviews: `literature/adversarial_reviews.json`. Read 2026-12-22 through a fetch tool; no numbers reproduced by us unless stated.

- **DIMED** (arXiv 2611.20518): 79% of metric failures are pure scale. MoGe-2 raw AbsRel .157 without K, .136 with K. FoundationGeo-1.1 .135 and MetricAnything .138 lead without K, but the lead vanishes with K.
- **MAGE** (2612.17342): scale labels from known-size objects, frozen MoGe-3 geometry, separate scale backbone. 14.70 to 10.88 AbsRel; 12.64 of that path comes from retraining the scale backbone on existing data. No code or weights. It is the bar to beat and the retrained backbone is a required control.
- **Zsoldos** (2612.32398): a top against bottom crop moves MoGe-2's scale by 15.7% with depth unchanged.
- **Already published ideas:** object-size labels, pixel-wise scale fields, geotag and map scale, outpainting, per-image Gaussian scale uncertainty (Scalix).
- **Not found by the reviewers:** weight averaging of metric-depth descendants; gravity-timed labels for a single-image model; triple collocation of scale sources.

## Added 2026-12-23: camera, constants and shared errors (read for claim 2; details in `experiments/X6_claim1/CLAIM2_RULING.md`, part 3)
- https://arxiv.org/abs/2611.20518 (DIMED; v2 read in full with Appendices A-K; v1 compared by keyword only): Sec. 3.3, 4.1, 4.2, 5.2, 5.3, 6.2, 7, 9; Tables 3, G.1, H.1-H.7, K.1, K.3; App. B, C, D, F, J, K
- https://arxiv.org/abs/2507.02546 (MoGe-2): Tables 3 and B.4
- https://arxiv.org/abs/2601.22054 (MetricAnything): Tables 5 and 6
- https://arxiv.org/abs/2611.26603 (Depth Pro 2): Tables 2, 8, 14
- https://arxiv.org/abs/2606.02379 (MetricScenes / WildMoGe): Table 1
- https://arxiv.org/abs/2612.15290 (ContextDepth): App. C.1, Tables S2 and S8
- https://arxiv.org/abs/2612.03132 (H-MoGe): Table 2, global scaling baseline
- https://arxiv.org/abs/2605.20461 (polyp sizing): Table 1 and the scale passages only, one global factor from the training set
- https://arxiv.org/abs/2303.07662 (Dana et al.): one scalar moved between domains, Table 3 and ablation
- https://arxiv.org/abs/2610.16945 (UniMetric): one scale per sequence, not a fixed constant
- https://arxiv.org/abs/2612.32398 (Zsoldos): Eq. 1, Sec. 4.2-4.4, Table 1
- https://arxiv.org/abs/2611.17903 (Noor and Arifin): Table 2 and the same-network, true-camera section
- https://arxiv.org/abs/2607.11588 (FoundationGeo): Sec. 3.3, Fig. 4
- https://arxiv.org/abs/2610.12423 (PUMPIRE): Table 9, App. E; true camera only in back-projection worsens 47 of 56 pairs
- https://arxiv.org/abs/2610.35554 (Insta360 paper): Sec. 5.9, Table 4
- https://arxiv.org/abs/2612.17342 (MAGE): Table S5, strong retraining control, no constant and no true camera
- https://arxiv.org/abs/2609.01172 (survey by Liu et al.): aligns metric models before comparing, so size is not compared
