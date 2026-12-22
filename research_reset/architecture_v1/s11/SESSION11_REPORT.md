# Session 11 — Ordinary metric-depth adaptation on Apple MPS

**Session 11 completed 1,728 optimizer updates across eight local trajectories. The best Session 11 development checkpoint was `R50L11@256`.** On the two project-exposed, family-disjoint panels at 3,600 inference tokens, it lowered raw U AbsRel from `.49142` to `.48826` on Middlebury and from `.18596` to `.17300` on Boreas. The Boreas interval was inconclusive, Middlebury boundary quality declined, and neither panel showed a reliable aligned-geometry gain. The seven matched ablations did not establish a joint raw and geometry improvement. The development objective flattened after 256 and the fixed 384 endpoint worsened on both diagnostics versus 192.

The strongest historical ordinary recipe is Session 7 `FT_hi@3600`, whose weights and fitting corpus are no longer present. The strongest retained S10 checkpoint on matched development is `O1728` at 320 updates. `O1200` at 160 and 320 remains a useful paired duration and resolution comparison.

## Recovery, provenance and study limits

| Prior evidence | Implication for this session |
|---|---|
| S1–2 pretrained-model diagnostics and port construction | Start from the official ViT-L checkpoint; keep camera and interpolation protocols explicit. |
| S3–4 label adapters and upstream trainer parity | Reuse the pinned objectives and perspective augmentation, including metre conversion, sparse masks, and label-specific losses. Earlier prepared synthetic samples were cleared. |
| S5–6 architecture and camera-consistency screens | Do not promote new branches without a matched ordinary control. |
| S7 ordinary tuning and metric consensus | Retrieve the recorded comparison, preserve the historical result, and do not repeat dense consensus without new evidence. |
| S8 oracle and S9 transfer probes | Spatial oracle headroom is not evidence that a local adapter can learn it. Middlebury and Boreas are already project-exposed. |
| S10 long ordinary control, cleaning, ratios, and scale swap | Introduce scene diversity and stable encoder adaptation before another novel loss. Distinguish point-map magnitude from the metric scalar. |

Among the retained S10 arms measured at common 1,728 and 3,600 inference tokens, `O1728@320` had the lowest equal-family, equal raw/aligned development average on paired support at both budgets. Its scene-mean raw/aligned U AbsRel was `.05451/.04540` at 1,728 and `.05915/.04523` at 3,600. This ranks the S10 development evidence only; the two full-encoder runs were evaluated at their training budget and cannot be ranked from those tables. Checkpoint: `DepthModelMax_Research/.scratch/research_reset_s10/runs/O1728/weights_0320.pt`, SHA-256 `f201f5fbff4ee9caca79b9b4c2a6e86be53338630898ab66023bff87bc91f42c`.

Resources: Apple M5 / 32 GiB, local MPS with PyTorch 2.8 and the shared Python environment. No cloud provisioning request, pending lease, or billable resource was created by this session. This is verified from the recorded actions and local processes; no provider account inventory was accessed. No money was spent. The additional S7 replay reserved 43,049,727 transfer bytes of a 72 MB ceiling; each of its nine ARKitScenes and nine Argoverse 2 inputs reproduced the reference RGB and primary depth digests.

The resulting real pool has 50 disjoint fitting groups (25 per family) and eight separately frozen development groups (four per family). Both real fitting families were listed in the MoGe-2 training mixture. The extra scenes do not substantially widen calibrated depth and camera coverage: ARKit fitting scene-median depth spans 0.45–2.09 m compared with 0.75–13.29 m on Middlebury, and AV2 front-left horizontal FoV spans 62.46–62.93° compared with 79.33° on all five Boreas routes. These are dataset measurements, not explanations of prediction error. [Per-scene coverage data](results/data_coverage.csv).

Local procedural renders provide exact planar depth and a distinct A-label source for the mixed arm; their limited realism is a constraint on interpretation. No locked labels enter fitting, development ranking, or diagnostic inference. The existing Middlebury 2021 and Boreas-RT cohorts remain fixed family-disjoint transfer diagnostics with unverified upstream exposure beyond public data lists. A fresh indoor/outdoor final panel is unavailable locally.

## Reference and controls

The unchanged model estimates `D(u) = exp(g(CLS)) × [z(u) + t]`, with `z(u)` from the point map and unknown-intrinsics shift `t` recovered by the upstream solver. Compile-time architecture and parameter counts are shared across objectives. Training uses calibrated labels for the geometric losses; inference requires only the input RGB. Aligned depth uses ground truth only after inference, as a geometry diagnostic.

Metrics are computed on common valid label and prediction pixels, then averaged by scene and family. AbsRel averages `|prediction/label − 1|`; RMSE is in planar metres; δ1 is the fraction within a factor of 1.25. Aligned metrics first remove each image's median log depth ratio. Wide error averages absolute differences in log-depth gaps between distant cells on an 8×12 grid, using at least 24 paired pixels in each cell. Boundary F1 uses dense labels only; sparse AV2 and Boreas boundary scores are unavailable. Native coverage counts valid predictions before the common-support intersection. Reported intervals resample scenes rather than pixels and do not account for retraining uncertainty.

[Protocol](PROTOCOL.md) · [training and ablation sequence](NEXT_EXPERIMENTS.md) · [persistent journal](RESEARCH_JOURNAL.md) · [global and per-label upstream loss recipe](../../configs/upstream_moge2_train_v2.json)

The primary control uses separate peak learning rates `5e-7` (encoder), `2.5e-5` (geometry and other dense heads) and `1e-5` (scale), seed `11117`, alternating indoor/outdoor draws and full upstream applicable A/B/C losses. On the Mac the model runs in FP32 on MPS; the pinned losses run in differentiable FP32 on CPU. Frozen prefix, final-two-block thaw, and mixed 1,200/1,728-token training are prespecified. A bounded two-view bank retains the original view and a deterministic upstream perspective/appearance view per image. This is a local ordinary training control with the original model and losses; the finite data, batch size, balancing, and lack of upstream EMA differ from upstream pretraining.

## Engineering preflight

The two synthetic FP32 updates at 900 tokens both produced finite A-label gradients and objective terms. Eight-update systems runs at 1,200 tokens include cold image loading and target augmentation. They do not measure learned accuracy. The first results favour batch-one and FP32. Encoder BF16 changed the first pre-clipping gradient norm substantially despite a similar loss; activation checkpointing reduced sampled allocation but also changed the first norm. Partial-unfreeze gradients require an additional correctness check: the first late-block norm (37.30) exceeded the full-encoder norm (1.08) on the same loss and samples. Full-backbone training exceeded the session's swap cap after eight updates (+1,336.5 MiB; 15.28 GB peak sampled driver allocation).

The initial gradient defect concentrated in the weights and bias of DINO's shared `LayerNorm` over frozen feature taps. A detached-input-gradient workaround passed the first real batch but failed a stopped/resumed trajectory. CPU FP32 for only the shared norm also failed: the resumed and uninterrupted first-moment states differed by 77% in relative L2 norm. The successful version used CPU FP32 autograd for the shared norm and the norms inside the two thawed blocks, with unchanged MPS inference. The corrected first-batch norm was `.33700` versus `.33694` for the same parameters in the full-backbone calculation. The LayerNorm regression passed. The stopped/resumed four-step run preserved optimizer step counters and prediction coverage; maximum adapted weight difference was `8.92×10⁻⁸`, first-moment relative L2 difference `4.67×10⁻⁵`, and maximum prediction difference `0.107 mm`. An initial per-element replay criterion rejected the small FP32 drift; the recorded comparison uses tight absolute and whole-state bounds and still rejects the earlier shared-norm-only failure. [Resume measurements](results/resume_check.json).

On the same repeated ARKit view at 1,200 tokens, cached versus uncached encoding had warm-step medians of 3.55 vs 3.79 s (five observations per setting, variable wall times). Cached preprocessing itself consumed roughly a tenth of a second over six draws, dominated by the first view construction. Memoization offers a modest local throughput benefit when input views repeat; there were no usable feature-cache hits in the all-new-view benchmark.

[Benchmark rows](results/benchmark.csv). These measurements are local; rates are not estimates of GPU-server throughput.

## Completed baseline and learning curves

`R50L11` ran batch-one updates with 50 eligible real training groups, two cached source views, the encoder frozen through update 64, late adaptation from update 65, and alternating 1,200/1,728 tokens from update 97. At step 192 it had processed 192 images and taken 520.4 s wall time (485.9 s in updates), with peak sampled MPS driver allocation 9.02 GB and process RSS 5.15 GB. Sampled swap did not rise above the 5,275 MiB starting level, and no invalid training view fell back. The 192-update checkpoint was ranked solely on the eight development groups. Its selection score improved `.05768 → .05307` from updates 128 to 192, and the paired aligned changes were `−.00338` on ARKit and `+.00164` on AV2. This passed the prespecified continuation rule before diagnostic evaluation.

| Updates | ARKitScenes raw / aligned AbsRel | Argoverse 2 raw / aligned AbsRel |
|---:|---:|---:|
| 0 | .07783 / .01621 | .08985 / .07242 |
| 64 | .05832 / .02034 | .07487 / .06884 |
| 128 | .05516 / .02366 | .08244 / .06817 |
| 192 | .04657 / .02028 | .07435 / .06981 |

These are common RGB, U, at 1,728 inference tokens on the mask intersection over the primary checkpoints. The groups are four visits and four logs. All eight scored: 353,621/353,621 ARKit pixels and 62,181/62,571 AV2 pixels. The equal-family raw/aligned macro changed `.08384/.04432 → .06046/.04504`. The improvement was concentrated in absolute depth; wider-region error increased in both families. This does not identify the scalar head as the source of the gain.

![Matched development learning curves](results/learning_curves.png)

[Per-scene learning curves and secondary metrics](results/development_per_scene.csv) · [training updates](results/updates.csv) · [run identities and resources](results/replay.json)

### Fixed diagnostic transfer at the matched 192-update endpoint

Common RGB, unknown intrinsics (U), 3,600 inference tokens and paired valid support:

| Checkpoint | Middlebury raw / aligned AbsRel | Boreas raw / aligned AbsRel | Equal-family raw / aligned AbsRel |
|---|---:|---:|---:|
| Untouched ViT-L | .49142 / .04371 | .18596 / .13679 | .33869 / .09025 |
| S10 `O1200@160` | .48944 / .04525 | .18142 / .13452 | .33543 / .08989 |
| S10 `O1728@320` | .49690 / .04654 | .19409 / .13513 | .34549 / .09083 |
| S11 `R50L11@192` | .48133 / .04325 | .17364 / .13303 | .32749 / .08814 |

Middlebury raw AbsRel changed `−.01009 [−.01407, −.00627]`; Boreas changed `−.01231 [−.03784, +.01367]`, with descriptive scene-bootstrap 95% intervals from seven and five groups, respectively, and one training seed. Both aligned intervals include zero. Middlebury boundary F1 fell `.407 → .346` while its wide log-ratio error was almost unchanged (`.05827 → .05742`). Boreas wide log-ratio error worsened `.18433 → .19453`. RMSE changed `5.42 → 5.33 m` on Middlebury and `14.28 → 13.91 m` on Boreas. Raw δ1 changed `.283 → .283` and `.709 → .721`, respectively. All 12 frames scored: 12,838,827 paired Middlebury pixels and 162,883/168,714 Boreas pixels. `R50L11@192` had 100% native prediction coverage on both measured panels. The unchanged benchmark families cannot establish fresh generalization.

At 1,728 tokens, `R50L11@192` also lowered raw error on both panels, with Middlebury aligned error and boundary F1 worsening. Increasing inference tokens from 1,728 to 3,600 at fixed `R50L11` weights improved Boreas raw U AbsRel `.19419 → .17364` and Middlebury boundary F1 `.214 → .346` at essentially unchanged Middlebury raw error. This is an inference-budget contrast, distinct from the training-resolution ablation. The S10 and S11 recipes differ in data, augmentation and schedule; those historical comparisons do not isolate a training change.

[External metrics at both inference budgets](results/primary_transfer_external.csv) · [scene-paired differences](results/primary_transfer_external_vs_initial.csv) · [development comparison with retained S10](results/primary_transfer_dev.csv)

## Matched ablations at 192 updates

All rows use common RGB, unknown intrinsics (U), 3,600 inference tokens and paired support across the full matrix. Entries are raw / median-log-aligned AbsRel. There was one training seed. Data arms match the number of updates and allowable token budgets; the extra views necessarily alter the RGB stream. Other arms reuse the exact source IDs, views, and loss seeds. The low-token arm also changes training compute by design.

| Arm | ARKit dev | AV2 dev | Middlebury diagnostic | Boreas diagnostic | External macro | Local wall min / peak MPS GB |
|---|---:|---:|---:|---:|---:|---:|
| `R50L11` ordinary | .05243 / .02397 | .07971 / .06737 | .48133 / .04325 | .17365 / .13303 | .32749 / .08814 | 8.67 / 9.02 |
| `R32L11` 32 scenes | .06331 / .02071 | .09095 / .06749 | .48627 / .04319 | .17663 / .13125 | .33145 / .08722 | 10.09 / 9.02 |
| `M50L11` 25% renders | .05070 / .02277 | .08175 / .06813 | .48426 / .04296 | .17844 / .13281 | .33135 / .08789 | 11.39 / 9.02 |
| `R50F11` frozen encoder | .05659 / .02384 | .08014 / .06721 | .48136 / .04334 | .17486 / .13599 | .32811 / .08966 | 13.24 / 7.95 |
| `R50LOW11` 1,200 train tokens | .05536 / .02357 | .07474 / .06742 | .48182 / .04341 | .17518 / .13455 | .32850 / .08898 | 12.21 / 6.78 |
| `R50C11` mask disagreements | .05566 / .02443 | .07863 / .06685 | .48253 / .04337 | .17470 / .13289 | .32862 / .08813 | 12.98 / 9.02 |
| `R50S011` no scale loss | .05201 / .02358 | .07531 / .06685 | .48049 / .04276 | .17386 / .13293 | .32717 / .08785 | 8.61 / 8.93 |
| `R50G011` global geometry | .05458 / .02420 | .07733 / .06681 | .48325 / .04319 | .17351 / .13404 | .32838 / .08861 | 7.06 / 9.01 |

- **Real scene diversity:** expanding 32→50 reduced AV2 dev raw AbsRel by `.01123` (descriptive paired interval `[−.01243, −.00993]`) and Middlebury raw by `.00494 [−.00991, −.00088]`. Boreas moved in the same raw direction, with an interval spanning zero. Middlebury aligned error was essentially unchanged; ARKit aligned error and Boreas wide error increased in point estimates. This supports adding distinct scenes for scale accuracy within this recipe, without isolating scene count from the identities and repeat rates of the samples.
- **Procedural diversity:** 48 of 192 draws were exact planar renders, 24 enclosed and 24 open. Middlebury boundary F1 improved `.346 → .373` versus real-only (paired difference `+.0270 [.0175, .0372]`), still below untouched `.407`. Raw error rose slightly on both diagnostics and neither interval excluded zero. The replacement keeps equal total draws and tokens but changes each source's exposure to higher token counts: among real draws, high-token counts were 12 ARKit and 24 AV2, versus 24 each in the real-only arm. This and the simplified renderer limit interpretation beyond this mixture.
- **Encoder adaptation:** thawing the last two blocks, their norms and output projections gave a small Boreas aligned improvement over frozen (`−.00296 [−.00664, +.00074]`) and negligible Middlebury raw and aligned differences. One-seed evidence does not establish a transfer advantage. The frozen arm and the ordinary arm used identical inputs/objectives through step 64, yet had a `.00063` difference in the development selection score there. Independent MPS trajectories are not bitwise identical; the ablation intervals do not account for this training-run variability.
- **Training resolution:** mixed training produced no clear raw or aligned advantage over fixed 1,200-token training when both were read at 3,600. Holding training at 1,200 improved Middlebury boundary F1 `.346 → .364` (`+.0182 [.0145, .0222]`) while saving peak driver memory. Higher **inference** resolution was beneficial for that boundary metric and Boreas raw error, even though higher **training** resolution did not reliably help them.
- **Label quality:** cross-check filtering removed 42,563 native labels across the 32 original fitting scenes; the 18 additional scenes kept primary labels. Cleaning did not reliably improve either diagnostic. The intervention changes target density as well as reliability, and AV2's corroborating measurement was from the same instrument at another time.
- **Explicit metric scale supervision:** `R50S011` had the best development score at the matched 192 endpoint (`.05254` versus ordinary `.05307`); its external point estimates were almost identical to ordinary and the paired intervals were inconclusive. Its scale-head weights stayed at the original values, but late encoder changes can still alter the scale predicted from CLS. The point readout `z+t` also carries depth magnitude, as demonstrated in S10's component swap. This ablation does not identify a causal advantage to discarding explicit metric supervision.
- **Local geometry supervision:** retaining only global point alignment plus mask and scale losses reduced runtime in this execution, but worsened Middlebury boundary F1 `.346 → .330` (`−.0158 [−.0232, −.0092]`) with no clear raw or aligned transfer gain. This supports retaining the local/edge/normal bundle as the ordinary control; it does not identify which term preserved boundaries.

All matched variants scored all eight dev and 12 diagnostic scenes. Scientific training took 95.2 minutes summed across the local invocations, excluding preflights and separate transfer inference. Of 1,728 draws, 1,680 were real and 48 procedural. No scientific run fell back to an unwarped view after an invalid augmentation. Wall times and sampled peaks describe sequential runs under variable Mac load; they are not a controlled profiling comparison of head costs. [Matched dev metrics](results/transfer_dev.csv) · [matched external metrics](results/transfer_external.csv) · [paired differences by family](results/transfer_external_vs_primary.csv) · [throughput, resources and run status](results/runs.csv).

## Duration and checkpoint selection

The resumed primary reached 384 updates after another 656.7 s and consumed 1,177.1 s end to end across both invocations. Its 1,728-token dev selection scores at steps 192, 256, 320 and 384 were `.05307`, `.05102`, `.05112` and `.05141`, respectively. The primary uses a 384-update schedule from the start; resume kept the optimizer state and the RNG/data schedule. The best 256 checkpoint's dev raw/aligned macro was `.05722/.04412` at 1,728, versus `.06046/.04504` at 192 and `.05791/.04416` at 384 (common U, paired support). Gains flattened after 256. At 3,600, dev raw AbsRel improved from 192→384, but both diagnostic panels got worse: Middlebury `.48133/.04325 → .48747/.04398` and Boreas `.17364/.13303 → .17617/.13570` in raw/aligned AbsRel. The paired raw intervals for the increases include zero. On Boreas, the mean scene-median signed log depth ratio moved toward zero (`−.08485 → −.04408`), yet the overall accuracy and wide log-ratio error worsened. Middlebury's bias barely changed after 192; at 384 the geometric mean of the scene-median predicted-to-label ratios was still about `.47`. Better scene-wide calibration alone cannot resolve these errors. The dev plateau and mixed transfer do not justify thousands more same-pool updates.

![Development curves for the longer ordinary trajectory](results/duration_learning_curves.png)

The development-only selection across S11 is `R50L11@256`: `DepthModelMax_Research/.scratch/research_reset_s11/runs/R50L11/best.pt`, SHA-256 `e6399a4a4e4f3e360f89815249085460035f2b16999f66b12208011abd90ad35`. It contains 51.73M adapted parameters and requires the official initial weights. The schedule comparison keeps the 192 optimizer checkpoint in `matched.pt` (SHA-256 `b3b6c7df361565425047d1e1db277b230127eb92e86839d20fb5fad032d66526`) and the 384 endpoint in `latest.pt` (SHA-256 `5945b71f27da5e79b64da6cbdac5328e67ab04444008630e9b763328cc3cfbf4`). [Duration dev curves](results/duration_development.csv) · [fixed duration transfer](results/duration_external.csv).

### Selected checkpoint: secondary metrics and coverage

Common RGB, U, 3,600 inference tokens. Values use the paired mask across the selected-checkpoint comparison. AbsRel, RMSE and δ1 show raw / aligned values. Coverage below is native; mask intersections are listed separately.

| Family | Scored scenes | AbsRel | RMSE (m) | δ1 | Boundary F1 | Wide log-ratio error | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| ARKitScenes dev | 4 | .05737 / .02334 | .093 / .050 | .9977 / .9981 | .642 | .04268 | 100% |
| Argoverse 2 dev | 4 | .08217 / .06663 | 5.373 / 5.116 | .9022 / .9081 | — | .06291 | 100% |
| Dev equal-family mean | 8 | .06977 / .04499 | 2.733 / 2.583 | .9500 / .9531 | — | .05279 | 100% |
| Middlebury diagnostic | 7 | .48826 / .04386 | 5.394 / .664 | .2812 / .9865 | .352 | .05842 | 100% |
| Boreas diagnostic | 5 | .17300 / .13590 | 14.138 / 11.784 | .7183 / .7915 | — | .20052 | 100% |
| Diagnostic equal-family mean | 12 | .33063 / .08988 | 9.766 / 6.224 | .4998 / .8890 | — | .12947 | 100% |

Paired support was 353,621/353,621 ARKit pixels, 62,158/62,571 AV2, 12,838,827/12,838,827 Middlebury and 162,883/168,714 Boreas. At 3,600 versus untouched, Middlebury raw changed `−.00317 [−.00551, −.00093]` and boundary F1 `−.05455 [−.06811, −.03964]`; Boreas raw changed `−.01296 [−.03522, +.01066]` and wide log-ratio error `+.01620 [−.01235, +.05185]`. Both aligned intervals included zero. At the preregistered 1,728-token selection budget, selected dev raw/aligned macro was `.05721/.04411` on this comparison mask, versus `.05451/.04540` for the retained S10 `O1728@320`. The earlier checkpoint still has the lower equal-weight dev average on this matched comparison. At 3,600 the S11 selected checkpoint also has higher raw dev error than the S11 matched 192 endpoint. Selection stands at 256 because it used the fixed 1,728-token S11 criterion; neither alternative budget nor diagnostic results re-rank it.

[Selected dev metrics](results/selected_dev.csv) · [selected diagnostic metrics](results/selected_external.csv) · [scene-paired diagnostic differences](results/selected_external_vs_initial.csv). The 300 s inference command timed out while scoring, after atomically saving all predictions. The external table was recovered from those files with complete ID and raster-shape checks and the unchanged scorer; no inference was repeated.

## Reproduce the local work

```sh
bash research_reset/architecture_v1/s11/campaign.sh snapshot
bash research_reset/architecture_v1/s11/campaign.sh preflight
export RR_S11_SOURCE="$PWD/DepthModelMax_Research/.scratch/research_reset_s11/campaign-replay.tar"
bash research_reset/architecture_v1/s11/campaign.sh snapshot
bash research_reset/architecture_v1/s11/campaign.sh sequence
bash research_reset/architecture_v1/s11/campaign.sh extend
```

The launcher activates the shared environment internally. The full replay assumes a fresh run workspace with the staged inputs and unused preflight IDs. It keeps stdout, exit codes, model/optimizer checkpoints, predictions, and source/data identities under `DepthModelMax_Research/.scratch/research_reset_s11/`; compact records are written under `research_reset/architecture_v1/s11/results/`. The sequence resumes incomplete arms from the last saved checkpoint and skips matched endpoints already reached. The launcher does not fetch datasets.

To evaluate the three retained ordinary checkpoints from the repository root, use the following local command. Allow several minutes for inference and scoring:

```sh
source /Users/Shared/Code/Globals/globalEnv/bin/activate &&
HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
python -m research_reset.architecture_v1.s11.analyze \
  transfer R50L11:best R50L11:matched R50L11 --historical --label selected
```

Checkpoint overlays reconstruct against the digested official weights. Verified files remaining in S11 scratch occupy about 11.8 GB on disk; six disposable preflight checkpoint files totaling 3.02 GB were removed after verification. Training and evaluation evidence, the successful resume-test pair and all scientific weights are retained. [Storage cleanup](results/cleanup.json).

## Contribution assessment

The measured gains are from ordinary adaptation. A useful result is the separation of effects: more real scenes helped raw error; procedural depth and the local geometry losses helped preserve dense boundaries; neither variation delivered a reliable joint improvement. For example, predicting exactly half the correct depth at every pixel gives raw AbsRel `.50` and aligned AbsRel `0`, while depth ratios are unchanged. Middlebury's large raw/aligned gap and scene-median underprediction point to an absolute-magnitude problem, while the boundary decrease independently shows that fine detail can get worse. Physically varied optics and scene coverage already appear in FoundationGeo and the other baselines reviewed in [S10's primary-source comparison](../s10/SUPERVISION_SOURCES.md). These results support an experimental reference for a future paper, not an original model contribution.

The next discriminating study would vary training depth range and camera focal range separately at fixed scene count, using calibrated capture or photorealistic renderings. Keep RGB/depth quality and token allocation matched per source. Prespecify the missing-range and missing-focal subgroups on a new indoor/outdoor evaluation cohort, hold model selection to development data, and require improvement in raw and aligned error without eroding boundaries or long-range ratios. Measure across several optimization seeds before crediting small ablation differences. The staged ARKit/AV2 data cannot fill either supervision gap, and the fixed diagnostics cannot serve as that final panel. The 384-step plateau and boundary tradeoffs do not support scaling up the same samples, repeating the ratio loss, or adding a novel head on this evidence.
