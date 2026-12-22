# Active research backlog

| Priority | Stage | Status and decision rule |
|---:|---|---|
| 1 | H63/H64 dense failure-driven adaptation | Pilot passed. H64 is running the matched uniform versus error-adaptive study with global scale and spatial residuals. |
| 2 | H65 dense endpoint replay | Queued behind H64. Compare the learned endpoints on all fixed panels. Replay the failure-driven global-scale and spatial corrections separately. |
| 3 | H66 road transfer validation | Queued. Measure warm Apple MPS latency and agreement with fixed CPU scores across all four DrivingStereo routes. |
| 4 | H67/H68 conditional focal reliability | Queued. Fit a camera-response weight only inside grouped development folds. Compare constant and learned weights on held families and scenes before any new confirmation. |
| 5 | New iterative actions | Pause policy-gradient repeats until a new action family demonstrates substantial room in a matched oracle and includes a differentiable control. |

## Completed screens and decisions

- Retain H14 calibrated inference and the RGB-only TUM result for measured conditions. H44 demonstrated transfer to a larger receiver on TUM, with regressions on the other three cohorts.
- Retain H31's DSEC scale effect and TUM regression. H43 synthetic material robustness and H47 adaptive coverage did not reliably transfer to real scenes.
- H38 showed no reproducible policy-gradient advantage. H39's line cue had low coverage. H40's lateral model explained part of the calibrated crop behavior and had little RGB-only effect.
- H46's fixed crop metric retained a small HOPE effect. H48 established CPU/MPS parity and measured latency. H49 did not support spending extra inference on moderate exposure averaging.
- H51 paired supervision improved relative to log fitting on development. H52 revealed a DSEC–DrivingStereo reversal. H53's ViT-L supplied camera gain on DrivingStereo was large across both measured routes, with a much smaller estimated-camera gain.
- H54 isolated cross-resolution CLS scale effects. Neither latent intervention advanced. H55 found no clear material-region gain over frozen. H57 showed modest robustness of the best H51 endpoint on controlled raster changes.
- H56 found target-fitted axial shift and global scale to be complementary. H59 produced small aligned gains with learned focal-induced shift. H60 preserved the strongest same-budget material result for the scale-only control and found no broad raw gain due to the learned axial correction.
- H61 extended the calibrated-gate gain to the two unused DrivingStereo routes. On both TransCG camera types the RGB-only receiver avoided a large positive scale error seen after supplying focal.
- H62 transferred frozen ViT-B's inferred camera to ViT-L and materially improved RGB-only depth on all four DrivingStereo test routes. Preserve the native-resolution arms and keep the independent-family regressions visible.

[Detailed measured record](PROGRESS.md).
