# Failed hypotheses inherited from earlier campaigns
Do not rerun without a materially different hypothesis. Sources are under `research_reset/` and `research_pmcn/`.

| Idea | Outcome | Source |
|---|---|---|
| Global-local exchange | 5.7% worse than plain fine-tuning | session 1 |
| Zoom-consistency loss | no accuracy change at useful strengths | session 1 |
| B/L fusion, DA3 or Depth Pro features | did not beat fine-tuning or higher resolution | S5, S6 |
| Dense metric consensus | SUN -33.2% [-60.1, -12.0] vs retrained scale head | S7 |
| Frozen-feature residual probes, graph decoder | no held-family gain | S9 |
| Verified depth ratios | helped AV2, hurt Boreas | S10 |
| PMCN spectral transport | .157 vs .118 untouched on real data | PMCN |
| Broader data alone (158 groups) | SPECTRA better, Booster flat, boundaries worse | S12 |
| Edge projection, relocation, charts, tree routing, recurrence | failed joint screens | extended E001-E034 |
| Line-based camera solver, pair readouts, crop fusion, normal integration | failed | extended E040-E056 |
- 2026-12-23 **"Pooling size over the views of a scene beats the single-image ensemble."** Holds on ETH3D (10 scenes), not on ARKit video (-1.6% [-10.7, 4.3]) or Argoverse (five times worse). Views share the same bias. Evidence: `experiments/R2/G2_RESULT.md`.
- 2026-12-23 **"Independent model lineage is what makes averaging work."** Vanishes once error correlation is controlled. Evidence: `experiments/R2/A_RESULT.md`.
- 2026-12-23 **Nineteen round 3 ideas** that recombine, reweight, rescale or self-calibrate existing predictions (smaller-sibling subtraction, de-shrinking, observability weights, truth-free weights, shape-only size, right-angle focal, size levelling and others). Table and numbers: `experiments/R3_explore/RESULTS.md`.
- 2026-12-23 **Separate scale backbone trained on 849 sites, 2 cameras (Block D control)**: -40.1% [-58.1, -22.6] on seven benchmark sets, 3 seeds. Fits training sites, loses on unseen ARKit scenes. Overfitting, not a scoring bug. Does not refute the method at larger scale. `experiments/R2/D_RESULT.md`.
- 2026-12-23 **Depth is systematically too far under narrow lenses when true focal is given**: 0 of 5 models pass on 709 exposed images. Neither view angle nor the models' own focal error explains the Gate 1 result. `experiments/R4_final/A_lens/RESULT.md`.
- 2026-12-23 **Seven GPU ideas** (pipeline averaging, zoom choice, framing average, stability weights, token extrapolation, vertical framing, normal-head focal): all killed. `experiments/R3_explore/gpu-sweep/RESULT.md`, `normal-head/result.json`.
- 2026-12-23 **Three RGB-only scale sources added to the four-model ensemble** (inserted person or door; photo comparisons by a vision-language model; real objects with size ranges): all stopped at Stage 1, confirmed by independent checkers. The first and third mostly repeat the ensemble's own errors (correlation .63 and .79); the second is 3.3 times noisier. As built only; not "no RGB cue can". `experiments/R4_final/B_sources/RESULT.md`.
- 2026-12-23 **Lens blur gives true scale when the aperture is known (X1.15, test K7)**: killed. Spread of the log scale .252 [.149, .328] against a limit of .20 on 23 ZEDD scenes; no gain over the ensemble. The blur itself is measured well (spread .088 with laser shape); the ensemble's shape is the weak part. One camera, one lens, focus at 3.08 m. `experiments/X1/K7/RESULT.md`.
- 2026-12-23 **A retrained size branch on open data learns size that travels (Block C1)**: failed its gate. +11.1% [7.3, 14.9] over MoGe-2 on seven exposed sets, but only +3.8% [-1.3, 8.4] over MoGe-2 plus one constant; 3.4% without KITTI. Corrections follow the needed ones within sets at home (slope .48) and hardly elsewhere (.11). `experiments/R4_final/C1/RESULT.md`.
- 2026-12-23 **Sharp pixels carry size (X1.14, test K6)**: killed. The extra pixels cut the spread of size votes by .9% [-.9, 3.2] on new families (mark 10%, kill below 5%), 2.3% at home. Only for frames up to 1,024 px and a frozen DINOv2. `experiments/X1/K6/RESULT.md`.
