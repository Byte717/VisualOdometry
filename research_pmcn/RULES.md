# PMCN research scope

Implement and experimentally investigate the Physical Metric Compatibility Network (PMCN) described in the supplied research proposal.

Keep all work isolated in `research_pmcn/`. Do not interfere with Session 11's baseline training campaign.

The central research question is whether metric spectral transport provides transferable physical-scale information beyond what conventional depth predictors already learn.

1. Implement and numerically validate the geometry and spectral transport mathematics.
2. Conduct synthetic experiments with controlled surface dimensions, orientations, distances and camera parameters.
3. Implement oracle-geometry scale recovery using existing metric datasets.
4. Train matched controls, including native-resolution RGB regression, geometry-aware regression, rectified texture regression and baseline-only recalibration.
5. Evaluate on scene-disjoint and dataset-disjoint partitions.
6. If the oracle experiment succeeds, immediately proceed to predicted-geometry evaluation and conditional evidence ablations.
7. Investigate robustness to unfamiliar materials, misleading textures, incorrect camera parameters, resampling and inaccurate geometry.
8. Refine the mechanism where justified by measured results.

Ensure that candidate-dependent spectral masks, ground-truth validity masks, dataset characteristics and camera metadata do not introduce unintended shortcuts.

Do not confuse verification of the mathematical identities with empirical evidence of improved depth estimation.

Compare against the simpler existing texture-ruler formulation to isolate PMCN's actual contribution.

Use local CPU and Apple MPS only. Zero expenditure. No cloud compute, new large checkpoints or substantial downloads without explicit approval. Target less than 1 GB of additional disk allocation initially.

Produce one comprehensive `PMCN_REPORT.md` containing measured results, learning curves, ablations, failure analysis and the recommended next step.

Do not stop after the synthetic experiment or repeatedly request intermediate decisions. Proceed through all feasible experiments autonomously.

Session 11 is already running independently through OpenCode on this Mac. Do not interrupt it, modify its files, or compete for intensive MPS resources. Perform CPU-based implementation and validation first, and coordinate heavier experiments around available memory and compute.

## Locked analysis choices

- All new work CPU-only, one low-priority experiment process with one numerical compute thread. Read stable historical data and cached outputs only. No downloads, no environment changes, no training or model inference outside this package. Work budget 12 minutes per stage, 2 GB process RSS, 750 MB allocated disk target, pause/stop if system free memory falls below 25%.
- E0 analytic tests precede RGB-D feature extraction. E0 renderer samples independent centre distance, focal lengths, principal point, plane slant, orientation, phase and reflectance. Test panels include paired nuisance interventions. Exact ambiguous pairs share both RGB and relative shape. Texture size in synthetic experiments is statistical evidence.
- RGB-D primary source is the 191-frame V5 diagnostic cohort with locked ETH3D scenes excluded. The historical NYU block and KITTI sequence proxies are retained. DIODE indoor and outdoor share one family split. Scene-disjoint three-fold and leave-one-dataset-family-out evaluation are fixed by IDs and salt before fitting. Report each family separately. S9's Middlebury and Boreas Route Trip are external diagnostics, never fitted. They and all V5 families have prior project exposure.
- All heads share a fixed 33-point candidate correction grid and a fixed log-squared point decision. Oracle candidates are anchored at the training-group mean log scale, and predicted candidates are anchored by the baseline's mean log depth over its own valid pixels. Never centre candidates or sample patches using the label. The held-group target uses mean log ratio on matched labeled support. Report out-of-grid targets; extend tail bins for discrete NLL and also report 90% coverage.
- Match image exposures, group weighting, grid, optimizer schedule, seeds and head widths. Core controls include a training prior, global RGB, native RGB, geometry-aware RGB, rectified texture, baseline recalibration, spectral transport with full tensor, area-only transport, untransported spectra and shuffled evidence. Conditional scoring is trained with a discrete proper log score; compare to the learned recalibration reference and describe what its ratio can identify. All headline numbers averaged by group within family, then equally across families.
- Held RGB-D methods are compared on raw axial-depth AbsRel and scale likelihood. Keep placement a fixed image grid, omit coverage/metadata fields from core model inputs, and quantify obvious leakage using metadata- and mask-only diagnostic models. Process ground-truth holes only for constructing oracle geometry. Run a dense external diagnostic and a mask perturbation, since oracle geometry completion can still expose GT characteristics indirectly.
- A positive transfer result must show lower scene- and family-disjoint raw AbsRel and NLL than both the rectified and geometry-aware controls, with paired uncertainty and no dependence on a single family. Run a bounded predicted-geometry and conditional pilot from existing cache regardless of this gate to quantify the practical ceiling. Reserve large backbone training, shape refinement and full unknown-camera inference for a supported signal.
