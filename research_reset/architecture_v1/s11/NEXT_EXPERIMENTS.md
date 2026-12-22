# Session 11 execution plan

**Current state:** The seven matched arms and the 384-update continuation finished successfully. `R50L11@256` was selected on development before its separate diagnostic inference. The 192-update checkpoint is preserved in `R50L11/matched.pt`; the full trajectory, all ablations, and their evaluations are indexed in `results/runs.csv` and `results/replay.json`. The 384-update results and the dev plateau do not justify extending the same pool. See [the report](SESSION11_REPORT.md) for the coverage study that would discriminate among the remaining hypotheses.

All runs use official MoGe-2 ViT-L weights, local MPS, and the shared Python environment. S10 replay is reused. `STAGE11` added the 18 train-only S7 groups in `extra_manifest.json`. No fresh independent evaluation cohort is available locally. Booster provides calibrated dense indoor stereo on labeled scenes, and DSEC provides calibrated outdoor driving stereo; both are metadata-only candidates pending a license/access, disjointness, asset-size, and planar-depth audit. Their listed family absence from the MoGe-2 paper does not establish image-level pretraining independence. No archives from either family were opened.

## Measured comparison sequence

1. Complete the infrastructure checks before selecting a longer recipe. Compare cold real views at 1,200 tokens, including MPS FP32 frozen/late/full, accumulation, and encoder BF16/checkpointing; measure a separate repeated-view pair for encoded-cache cost. A finite eight-update result is a systems check.
2. Primary trajectory: `R50L11`. Fifty real scenes, batch-one source-balanced training, conventional full A/B/C objective dispatch for available label types, initial frozen encoder and then final-block thaw. Alternate 1,200/1,728 token budgets after the prespecified transition. Checkpoint and score every 64 updates. Compare arms at 192, with a common 384-update LR horizon so continuing a justified trajectory preserves its schedule and optimizer state. The four-step replay preflight tests stopping and resuming into the same endpoint as an uninterrupted run.
3. Matched contrasts against the primary:

   | ID | Single change |
   |---|---|
   | `R32L11` | Original 32 nested scenes, limiting scene diversity within the same sources |
   | `M50L11` | Replace 25% of image draws with balanced indoor/outdoor procedural renders, equal steps and token budget |
   | `R50F11` | Leave the encoder frozen after the thaw point |
   | `R50LOW11` | Stay at 1,200 training tokens instead of alternating |
   | `R50C11` | Remove S10 sensor contradictions only where a second measurement is available; the 18 extra scenes stay unchanged |
   | `R50S011` | Set metric-scale loss weight to zero with the same capacity and input paths |
   | `R50G011` | Retain global affine point, mask, and metric-scale losses while removing local point, edge, and supervised normal terms |

   The label-quality contrast changes target density as well as reliability. A label-count-matched thinning control is warranted only if the cleaning arm shows a measurable gain. `R50S011` removes scalar supervision; once the encoder thaws the fixed scale head can still change its predictions through CLS changes. `R50G011` tests a bundle, not the isolated contribution of any one loss. Inference-resolution comparison uses exactly the same weights and image raster.
4. Use only ARKit/AV2 development for trajectory ranking and for deciding whether to extend the primary beyond the initial matched budget. Continue the same primary schedule to 384 only if its coverage-penalized dev objective improves by at least .002 from 128 to 192 and neither family's paired aligned AbsRel worsens by more than .002. This is a local resource decision, not a statistical claim. Diagnose the fixed endpoints on Middlebury/Boreas after the run list and endpoints are frozen. Export paired per-scene metrics, identify the best development checkpoint by its stated loss and coverage rule, and compare with S10 retained `O1728` at 320 and `O1200` at 160/320 where exact evaluation rasters match. Prior sessions' diagnostic outcomes warrant scrutiny of transfer; they cannot select hyperparameters.
5. Use observed raw/shape/coverage changes to decide whether longer optimization or a new assumption is worth testing. The current hypothesis is depth/camera supervision coverage; real-scene count and procedural render mixture are interventions on different aspects of it. Neither by itself establishes a causal focal-coverage effect. An architecture change requires a specific bottleneck surviving the ordinary controls. No additional distance-ratio loss is scheduled.
