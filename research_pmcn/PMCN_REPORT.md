# Physical Metric Compatibility Network
## CPU pilot on synthetic surfaces and existing metric RGB-D

**Decision.** Keep metric spectral transport as a validated operator. This pilot did not establish transferable metric-scale gains from the learned PMCN head. With oracle relative geometry, PMCN was less accurate than rectified texture regression on dataset-family holdout (1.287 vs 1.175 raw AbsRel), even though its scale log score was better (6.13 vs 7.32 nats). With frozen MoGe-2 geometry, dataset-family holdout AbsRel was 0.157 with PMCN, 0.147 after recalibration, and 0.118 for the original predictions. The synthetic results show where the operator can help and where its learned material prior fails.

### What was implemented

A scale-only PMCN-0 tests the proposal's physical representation before expanding the model. Depth is axial $Z$ in metres. In relative coordinates $Q=Z/s$, the local point map is $P(p)=Q(p)K^{-1}[u,v,1]^T$. The implementation robustly fits a local inverse-depth plane, differentiates $P$ at the patch centre, and forms $G=J^TJ$. The area-derived magnification is $m=(\det G)^{1/4}$. An image frequency $k$ in cycles/pixel implies log physical frequency $\log \sqrt{k^TG^{-1}k}-\log s$, with physical frequency measured in cycles/metre. This follows from transforming the image phase covector into the surface tangent plane.

Each image supplies 27 fixed patches (a 3×3 grid at each of 32, 64 and 128 pixels). Windowed FFTs give 10 radial bands in four undirected orientations per patch. Centred spectral weights are projected onto 10 sine/cosine pairs in log frequency. A small appearance-conditioned network predicts a spectral template. Analytic phase rotation evaluates the same observations at every candidate scale, followed by a mean over patches. Relative depth and known intrinsics enter through the transport. The head receives neither a shifted physical-bin coverage mask nor an explicit view of focal length, resolution, dataset ID, or ground-truth support. Features extracted from RGB, geometry or camera-dependent transport can still carry indirect domain information.

PMCN adds candidate logits to a learned proposal and normalizes across the grid. The conditional pilot freezes the fitted recalibration logits and learns an additive update by minimizing cross-entropy on training targets. The normalized posterior divided by the proposal gives the implied density ratio on the discrete grid. The head averages patch scores, so duplicating a set of patches does not increase its total weight. The pilot uses scale supervision rather than a binary noise-contrastive objective and leaves explicit correlation modelling to a later study.

### Protocol and controls

- **Synthetic.** 216 training views and 42 held procedural surfaces, each rendered under the interventions below. The two familiar texture classes have nominal periods of 2 and 10 cm and distinct colour distributions. Distance, tilt, azimuth, in-plane texture orientation, phase and camera parameters vary independently of class. Training also includes scale-free angular textures. The rendered families provide controlled statistical rulers.
- **RGB-D.** 191 frames in 84 archived groups (NYU 40 groups, KITTI 28, ETH3D 10, DIODE six). Three folds hold out scene or sequence groups. The NYU blocks and some sequence groupings are archival proxies. Four additional folds hold out a whole dataset family, keeping DIODE indoor and outdoor together. The external replay fits on all 191 frames and tests on seven separate Middlebury 2021 scenes and five Boreas Route Trip routes. The nine previously locked ETH3D frames were excluded. Exact RGB digests were distinct across the 203 inputs. Project exposure predates this experiment and upstream pretraining exposure remains uncertain, so these are transfer diagnostics rather than fresh confirmation. [Split and provenance manifest](results/split_manifest.json) · [MoGe-2 published training sources](https://arxiv.org/html/2507.02546v1#A2).
- **Matching.** All trainable arms use the same fitting frames, weights, three seeds (19, 61, 103), 36 AdamW epochs, learning-rate schedule and candidate grid. The small direct heads have 4,898 nominal parameters and the spectral heads have 5,398. The conditional update also uses the shared frozen recalibrator. Native RGB regression uses local RGB samples and image-space spectral power from native-resolution patches. Geometry-aware regression adds local magnification, condition and relative depth. The rectified ruler resamples each patch with an area-preserving local affine rectification, then directly predicts scale from rectified appearance, the rectified spectrum and geometry. It is an implementation of the simpler mechanism for this comparison. Another direct head receives the transported spectrum as moments, isolating candidate compatibility from the representation. [Rectified Texture as a Metric Ruler for Single-Image 3D](https://lacuna.tiptreesystems.com/hypothesis/rectified-texture-as-a-metric-ruler-for-single-image-3d-3e6aff3b5c34d0ed).
- **Metrics.** All errors below are raw, with no post-prediction scale alignment. The fixed point readout exponentiates the posterior mean of log scale. Discrete NLL uses 33 hypotheses over ±2.8 in natural-log units. End bins absorb out-of-grid mass. No real targets overflowed. Oracle centres come from the training-group scale prior, and predicted-geometry centres come from the frozen model's own valid-depth geometric mean. The oracle scale target is the geometric mean of valid GT depth in metres. The predicted correction target is the mean log GT-to-baseline ratio on paired labeled pixels. Oracle AbsRel is exact for the global rescale. Predicted AbsRel uses 4,096 deterministic valid-pixel samples per frame and scores every method on identical support. Results average frames within groups, groups within families, families equally and seeds equally. Intervals are descriptive paired group bootstrap intervals within families, with no multiplicity correction or uncertainty across unseen families.

### E0 | Numerical and synthetic results

Nine tests passed, covering scale covariance, affine camera transport, central differences, the frequency example in the proposal, phase-shifted scoring, a flat-evidence null, grid tails, and the identical-render construction. Across 36 planar configurations spanning slants of 0–55°, three focal lengths and three texture periods, frequency computed from finite-differenced phase agreed with the analytic operator to at most $6.1\times 10^{-11}$ relative error. Estimating the frequency from rendered, sampled RGB gave **0.99% median**, **2.72% 90th percentile**, and **3.43% maximum** relative error for the dominant FFT peak. [Operator audit](results/operator_audit.json).

Synthetic known intrinsics and oracle shape, except for the indicated input perturbations. Values are **raw AbsRel** on 42 paired held surfaces per row.

| Intervention | Geometry-aware RGB | Rectified ruler | No transport | Scalar transport | PMCN |
|---|---:|---:|---:|---:|---:|
| Familiar material, ordinary view | .137 | .140 | .144 | .056 | **.048** |
| Same surfaces, larger focal lengths | .273 | .283 | .202 | .096 | **.093** |
| Same surfaces, 42–54° slant | .219 | .207 | .177 | .111 | **.056** |
| Camera moved 1.55× farther away | .216 | .213 | .146 | .060 | **.056** |
| Crop and interpolate, adjusted intrinsics | .165 | .174 | .145 | .082 | **.073** |
| Downsample 256→160, adjusted intrinsics | .464 | .472 | .536 | .075 | **.068** |
| Supplied focal length 28% high | **.137** | .140 | .144 | .278 | .267 |
| Principal point shifted +39/−26 px | .137 | .145 | .144 | .056 | **.051** |
| Relative log-depth variation reduced 45% | .139 | .145 | .144 | .063 | **.056** |
| Unfamiliar pattern and hue | **.162** | .162 | .262 | .445 | .422 |
| Familiar texture with period 1.8× larger | .372 | .375 | **.265** | .392 | .415 |
| Scale-free angular texture | **.277** | .279 | .286 | .284 | .293 |

On steep slant, PMCN beat the ruler by .151 AbsRel (paired 95% interval −.201 to −.105) and area-only transport by .055 (−.079 to −.031). Direct regression on transported moments matched PMCN on familiar views (.046 vs .048) and reached .075 on steep slant. The explicit tensor contributes under directional foreshortening. Candidate scoring itself contributed less consistently. Removing the local appearance conditioning was beneficial on the unfamiliar family (.109 vs .422), indicating that learned appearance priors can drive a large transfer penalty. The scale-free prior had .292 AbsRel and 2.04 nats, compared with PMCN's .293 and 2.45 nats.

For all 42 deliberately ambiguous pairs the RGB and relative shape were identical and true depths differed by exactly 2×. PMCN produced exactly the same point estimate for both members. Its 90% interval covered both labels in 0% of pairs, and mean worst-member AbsRel was .493. The theoretical best worst-member AbsRel for this construction is one third. Confident nominal scale recovery therefore did not imply uncertainty calibration.

### E1 | Oracle metric scale recovery

Full-resolution archived RGB, supplied intrinsics and normalized axial GT geometry. Values are **raw AbsRel / discrete NLL**. The external column includes both dense Middlebury and sparse Boreas.

| Method | Group-disjoint | Family-disjoint | External |
|---|---:|---:|---:|
| Training prior | .923 / 2.87 | 1.148 / 3.46 | 1.110 / 3.96 |
| Global RGB | .645 / 3.46 | .980 / 5.13 | .884 / 8.57 |
| Native RGB | .648 / 4.01 | 1.209 / 7.35 | 1.172 / 14.29 |
| Geometry-aware RGB | .643 / 4.01 | 1.222 / 7.41 | 1.173 / 14.01 |
| Rectified texture ruler | .642 / 3.96 | 1.175 / 7.32 | 1.186 / 13.90 |
| Transported moments, direct regression | .559 / 3.46 | 1.418 / 11.23 | 1.508 / 4.93 |
| No spectral transport | .639 / 3.25 | 1.230 / 4.97 | .977 / 8.40 |
| Area-only transport | .669 / 3.39 | 1.329 / 6.14 | 1.003 / 8.11 |
| PMCN | .667 / 3.38 | 1.287 / 6.13 | 1.054 / 8.04 |
| Shuffled evidence | .636 / 3.35 | 1.423 / 5.99 | 1.171 / 7.49 |
| Shuffled metric tensors | .664 / 3.52 | 1.392 / 6.39 | 1.202 / 7.97 |
| Camera-only shortcut probe | .584 / 2.56 | 1.122 / 5.53 | 1.878 / 5.22 |
| Validity-only shortcut probe | .546 / 2.89 | .670 / 3.48 | 1.900 / 8.48 |

PMCN's family-disjoint AbsRel penalty against the rectified ruler was **+.113** (paired 95% interval +.002 to +.222), with an NLL change of **−1.20 nats** (−2.02 to −.42). It was worse than the ruler in DIODE (.707 vs .683), KITTI (.723 vs .640) and ETH3D (1.619 vs 1.092), and better in NYU (2.100 vs 2.284). Against no transport it had worse held-family NLL by 1.16 nats (+.72 to +1.66). On dense Middlebury its AbsRel was 1.293 versus 1.096 without transport and .916 for global RGB. Individual families can favour transport, but the gain over matched controls did not transfer.

**Shortcut audit.** Label availability itself predicts metric scale on these cohorts. The probe trained on GT support fractions alone reached .670 family-disjoint AbsRel. The main heads omitted these fields, and the patch positions, counts and spectral support were fixed before scoring candidates. Oracle plane fits still depend on the available depth samples. The fallback rate averaged 31% across internal families and 62% across the two external families (23% Middlebury and 100% Boreas). Fallback shapes can carry indirect coverage information, and sparse Boreas contributes chiefly through the default frontoparallel patches. Adding blockwise GT holes changed external PMCN AbsRel 1.054→1.050. Replacing all oracle geometry with a frontoparallel unit-depth plane changed it to 1.104. Both perturbations retained the evaluated labels and scale targets.

### E2–E3 | Frozen prediction and incremental evidence

MoGe-2 ViT-L predictions were reused from the existing 1,800-token, unknown-intrinsics caches. PMCN received supplied calibration for spectral transport. Internal depth maps were saved at 192 pixels wide in the historic cache and interpolated to the label grid. The external predictions came from higher-resolution S9 caches. These are paired comparisons under the same cached geometry and evaluation masks. The experiment estimates residual value over the frozen depth predictor and its available features.

| Method | Group-disjoint | Family-disjoint | External |
|---|---:|---:|---:|
| Frozen MoGe-2 | .118 / 1.45 | .118 / 1.48 | .342 / 5.74 |
| Recalibration from baseline depth summaries | .116 / 1.35 | .127 / 1.44 | .344 / 8.01 |
| Recalibration plus global RGB context | .123 / 1.41 | .147 / 1.67 | .380 / 8.07 |
| Native RGB | .125 / 1.42 | .154 / 1.74 | .362 / 8.89 |
| Geometry-aware RGB | .125 / 1.42 | .154 / 1.74 | .362 / 8.89 |
| Rectified texture ruler | .125 / 1.42 | .153 / 1.73 | .362 / 9.02 |
| No spectral transport | .119 / 1.39 | .143 / 1.79 | .362 / 8.63 |
| Recalibration + PMCN update | .131 / 1.46 | .157 / 1.75 | .370 / 8.09 |
| Recalibration + shuffled PMCN update | .131 / 1.48 | .172 / 1.81 | .397 / 8.26 |

The no-update arm reproduced recalibration exactly. Shuffling uses a within-partition, within-family assignment matched on camera proxies, RGB context and relative-shape summaries, avoiding the same group where possible. On family holdout, correctly paired evidence beat shuffled evidence by .015 AbsRel (paired 95% interval −.029 to −.001), while **worsening** the recalibrated reference by .010 (+.001 to +.019) and the original prediction by .039 (+.017 to +.062). The corresponding PMCN-minus-recalibration log score difference was +.082 nats (+.023 to +.150). Pairing thus has a measurable effect that falls short of an accuracy gain. Raw MoGe-2 has a training-fit zero-centred Gaussian for the log-score diagnostic, while its AbsRel point readout is the unmodified depth.

A stronger conditional check replaced global RGB context with 48 train-fold PCA components of MoGe-2's cached 1,024-dimensional CLS token. The depth summaries were kept. On the internal group split, recalibration scored .120 / 1.415, PMCN .125 / 1.455 and shuffled PMCN .125 / 1.457. On family holdout these were .140 / 1.626, .144 / 1.656 and .145 / 1.668. This strengthens the negative comparison against the baseline information available locally. The internal cached geometry is spatially coarse and the PCA discards information. The pilot cannot determine how much signal a full-resolution backbone with stronger conditioning would retain. [CLS diagnostic data](results/cls_conditional_per_image.csv).

Internal oracle and predicted scores each covered all 191 images and 114,481,667 valid label pixels before deterministic subsampling. The 12 external images had 13,007,541 oracle label pixels and 13,003,614 on common predicted support. No frames failed. PMCN's nominal 90% scale interval had group-weighted coverage of 84% on the internal group split, 77% on family holdout and 39.5% on external replay.

### Robustness and refinements

- **Real camera and geometry.** On the 12 external images the predicted PMCN score was .370 / 8.09 with supplied $K$, .370 / 8.07 with focal length 25% high and .374 / 7.76 with reduced relative-depth variation. In the last case the recalibrator also saw the perturbed depth-shape summaries, and the original frozen-depth map remained the reconstruction base. Similar scores under corrupted inputs provide little evidence of accurate physical measurement on this cohort. The synthetic focal error shows the operator can be substantially biased when calibration is wrong and the texture prior is strong.
- **Real resampling.** Replayed the same external labels after reducing RGB and geometry input dimensions to 67%, updating the intrinsics with the pixel-centre transform. The seed-19 oracle PMCN score changed from 1.016 / 7.61 to 1.084 / 8.20. The predicted-geometry score changed from .351 / 7.45 to .373 / 7.52, eliminating its point advantage over the same seed's recalibration (.373). The coordinate identity does not preserve spectral observations after interpolation and changes in sampled patch footprints. [Paired resampling data](results/external_resampling_per_image.csv).
- **Bounded patch influence.** A smooth cap on each candidate's patch contribution reduced the cost of confident mistakes. Across three synthetic seeds, misleading-texture NLL fell from 9.60 to 2.71 and unfamiliar-material AbsRel from .422 to .226. Familiar AbsRel rose from .048 to .198 and steep-slant AbsRel rose from .056 to .212. Far-label coverage in the ambiguous pairs rose from 0% to 29%, so both confidence and accuracy remained compromised. [Refinement results](results/synthetic_robust_per_image.csv).
- **Prior mixture.** As a lighter calibration change, mixing 20% of the training-scale prior into the seed-19 posterior increased coverage of both labels in the ambiguous pairs from 0% to 24% and reduced far-member NLL from 18.50 to 7.56. Familiar AbsRel rose from .048 to .086. The prior helps with overconfidence in this synthetic diagnostic and does not recover the hidden scale. [Mixture results](results/prior_mixture_per_image.csv).

### Learning curves and failure analysis

![Training and held-group NLL curves](results/learning_curves.png)

The oracle training loss kept falling after held-group loss began to rise at about six epochs. Predicted-geometry spectral updates likewise lowered fitting NLL while held-group loss drifted up. The synthetic held panel aggregates familiar and stressed conditions, including identical-image ambiguity pairs. Its rising loss reflects sharper predictions on incompatible targets as well as ordinary transfer errors. All headline models use the same 36-epoch schedule. The plotted held groups did not select a checkpoint. [Synthetic curves](results/synthetic_curves.csv) · [Oracle curves](results/oracle_curves.csv) · [Predicted curves](results/predicted_curves.csv).

The strongest controlled effect is directional foreshortening correction. For real RGB-D, changes in material prevalence, unknown physical dimensions, sparse or noisy local geometry, and acquisition shortcuts all remain plausible explanations for the transfer gap. Oracle failure persists without the frozen model's shape errors, and replacing oracle geometry with predicted geometry changes the question to correction of an already strong metric estimate. The two absolute error levels therefore should not be read as an estimate of the cost of geometry noise. Neither the curvature of the score nor a better likelihood against a weak comparison establishes physical scale recovery.

### Recommended next step

Keep the tensor operator and the rectified ruler as paired research controls. Before further architecture or backbone training, run a preregistered dense multi-view same-surface experiment with measured pattern periods, independently varied camera distance and intrinsics, and held material and site groups. Include texture swaps and a fixed spatial evaluation support shared across views. Compare the frozen baseline, its recalibration, the rectified ruler, and PMCN on raw AbsRel and scale NLL, with selection confined to separate development groups. Advance to joint focal-length/scale estimation or shape refinement only if the paired transport gain survives that test. Equal-compute backbone fine-tuning was outside this CPU pilot and remains unmeasured.

### Reproduction and resources

The implementation and all new measurements are under `research_pmcn/`. CPU runs reused existing data and predictions. No new checkpoints were downloaded, no MPS jobs were launched, and no Session 11 files were edited. The largest process peak RSS was about 0.79 GB. The work used about 74 MB of additional disk and zero expenditure. The synthetic, oracle and predicted stages took about 51, 66 and 55 seconds, respectively, on this Mac for the recorded replay, including feature extraction. These times reflect concurrent background work.

Run from the repository root in the shared environment. The stage commands write run configurations and per-image CSVs under `results/`.

```sh
source /Users/Shared/Code/Globals/globalEnv/bin/activate
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR="$PWD/research_pmcn/.plot-cache"
python -m pytest -p no:cacheprovider -q research_pmcn
python -m research_pmcn.run synthetic
python -m research_pmcn.run oracle
python -m research_pmcn.run predicted
python -m research_pmcn.analysis.diagnostics cls
python -m research_pmcn.analysis.diagnostics resample
python -m research_pmcn.analysis.diagnostics mixture
python -m research_pmcn.run synthetic --refine
python -m research_pmcn.analysis.summarize
```

[Per-image synthetic data](results/synthetic_per_image.csv) · [Per-image oracle data](results/oracle_per_image.csv) · [Per-image predicted data](results/predicted_per_image.csv) · [Aggregates and paired intervals](results/summary.json) · [Oracle run configuration and source digest](results/oracle_run.json) · [Predicted run configuration and source digest](results/predicted_run.json) · [Source snapshot](results/source_f654a75a98289d36.tar.gz).
