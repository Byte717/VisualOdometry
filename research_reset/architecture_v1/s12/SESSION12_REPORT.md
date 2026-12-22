# Session 12 — Broader supervision for monocular metric depth

**The 158-group real-data mixture was the best of the four matched arms on development. It improved RGB-only depth on the two SPECTRA outdoor route blocks, but did not establish a joint accuracy and boundary gain.** Booster's final raw and aligned AbsRel were essentially unchanged versus untouched MoGe-2, and its depth-discontinuity F1 fell. Supplying horizontal focal helped SPECTRA's absolute depth substantially. For R158, the frozen metric-only camera response did not improve raw AbsRel over ordinary known focal on either final family at either inference budget.

## Data and execution

The four arms started from the same official MoGe-2 ViT-L weights and used the same ordinary metric/global/local/normal/mask objectives, with the metric scale head trainable. Each ran 384 updates with 536,832 actual patch tokens and equal view/resolution proportions within streams. The first 64 updates froze the encoder; the remainder adapted the final two blocks and shared norm. Training used 288×384 calibrated full-view rasters. All results use a single training seed.

All six staging phases completed within the approved limits: **2,637,550,355 charged bytes** including preflight; **978,028,127 scratch file bytes** at validation and **6,350,585,021** after the primary numerical sequence. The staged fitting and development union contains 400 digest-verified files. The 92-scene S7 replay includes 52 AV2 sweeps whose independent projection matched every one of 802,525 finite pixels. Source coverage increased beyond group count: the new Taskonomy buildings extend horizontal FoV to 74.61° and frame-median axial depth to 5.25 m; TartanAir contributes 90° horizontal FoV and frame medians reaching 59.34 m. Hypersim contributes indoor frame medians up to 44.89 m. AV2 side cameras diversify viewpoints at roughly the same FoV as front-left.

| Arm | Fitting groups | Distinct images actually drawn | Best development step / composite | Composite at equal step 384 |
|---|---:|---:|---:|---:|
| R50 | 50 | 50 | 320 / .05342 | .05466 |
| R130 | 130 | 130 | 128 / .05207 | .05626 |
| R158 | 158 | 190 | 320 / **.04950** | **.05146** |
| S164 | 164 | 226 | 128 / .05517 | .05871 |

The eight-scene development composite is common RGB, unknown intrinsics (U), 1,728 inference tokens, half raw and half median-log-aligned AbsRel with a missing-pixel penalty. The untouched composite is .06685. R158's best result is 7.3% lower than R50's at the same update. R130 peaked earlier and did not beat R50 at the matched endpoint. Synthetic substitution did not win on this development cohort: at the matched endpoint, S164 improved AV2 raw U AbsRel relative to R158 (.07344 vs .07754) while worsening ARKitScenes raw U AbsRel (.06847 vs .03838). It was not selected for the held panels.

All 1,536 updates and both held evaluations exited zero. Wall time summed across the four fits was 73.46 minutes on the local Mac (69.77 minutes inside optimizer updates); peak sampled MPS driver allocation was 9.02 GB and peak process RSS 4.86 GB. No training augmentation fell back. No paid compute, cloud service, or new model download was used.

![Development curves, Booster boundary precision and recall, and SPECTRA readouts](analysis/results/coverage_tradeoffs.png)

Diamonds mark the development-selected checkpoints and the primary 0.1-log prediction threshold, respectively. The right panel uses measured SPECTRA depth and R158's fixed weights. Source rows: [development](development_curves.csv), [edges](analysis/results/edges.csv), [routes](analysis/results/routes.csv).

## Frozen indoor and outdoor results

Common RGB at short side 384, **U at 1,728 tokens**, with identical paired support across all evaluated models, modes and resolutions. Family values first average frames in their group, then average groups. Aligned AbsRel removes each image's median log-scale discrepancy using GT in the scorer only.

| Family / checkpoint | Raw AbsRel | Aligned AbsRel | Raw RMSE (m) | Raw δ1 | Boundary F1 | Wide log-ratio error |
|---|---:|---:|---:|---:|---:|---:|
| Booster final, untouched | .22013 | .04472 | .2247 | .5204 | .5699 | .06665 |
| Booster final, R50@320 | .22501 | .04512 | .2309 | .4796 | .5326 | .06721 |
| Booster final, R158@320 | .22081 | .04440 | .2276 | .4946 | .4955 | .06525 |
| SPECTRA measured, untouched | .30066 | .15307 | 9.5817 | .2860 | — | .26762 |
| SPECTRA measured, R50@320 | .29591 | .14992 | 9.3118 | .2887 | — | .27027 |
| SPECTRA measured, R158@320 | .28157 | .14471 | 9.0806 | .3213 | — | .26163 |
| Equal-family mean, untouched | .26039 | .09889 | 4.9032 | .4032 | — | .16714 |
| Equal-family mean, R50@320 | .26046 | .09752 | 4.7714 | .3841 | — | .16874 |
| Equal-family mean, R158@320 | .25119 | .09456 | 4.6541 | .4079 | — | .16344 |

- **Booster confirmation:** R158 raw U AbsRel decreased from .12989 to .10113 versus untouched (paired scene-bootstrap difference −.02877 [−.05282, −.00984]). Aligned AbsRel changed by −.00136 [−.00442, +.00196] and boundary F1 by −.21955 [−.31326, −.12823]. This does not confirm a joint accuracy/boundary gain. Against R50, the raw change was −.00588 [−.01439, +.00308].
- **Booster final:** R158 minus untouched raw AbsRel was +.00068 [−.01536, +.01887], aligned −.00031 [−.00250, +.00212], and boundary F1 −.07445 [−.10015, −.04992]. R158 minus R50 boundary F1 was −.03719 [−.06593, −.01302]. All 10 confirmation and 14 final scenes had scoreable depth, covering all 7,260,610 and 10,271,945 reference pixels. There were enough reference discontinuities to score boundary F1 in nine and 13 scenes, respectively.
- **SPECTRA final:** 17 of 18 planned frames have measured depth; one reference is empty. There were no model-pass failures. Common support retained 1,622,535 of 1,625,963 measured pixels (99.79% pooled; group-macro frame coverage is 95.69% when the empty reference is assigned zero). Raw RGB-only improvement versus untouched appears in both route blocks: .24601→.23007 in the autumn corridor and .35530→.33307 in the summer city block. The two blocks share a city and rig, so no generalizable interval is reported. On the separate filled-depth diagnostic, outdoor boundary F1 also declined (.1643→.1223). Sparse measured LiDAR has no boundary F1 claim.
- **Inference resolution:** at fixed R158 weights, increasing from 1,728 to 3,600 inference tokens improved final Booster U boundary F1 (.4955→.5705) while raising raw AbsRel (.22081→.24377); SPECTRA measured U raw increased from .28157 to .30562. These are test-time effects with training held fixed.

## Supplied calibration and the frozen response

Same R158 weights, common RGB, 1,728 tokens and paired support. K uses the supplied horizontal focal with MoGe-2's centered-pinhole solver. `K_metric` applies the fixed H14 log-scale response to U, preserving U relative geometry on common support.

| Final family | U raw / aligned AbsRel | K raw / aligned AbsRel | K_metric raw / aligned AbsRel |
|---|---:|---:|---:|
| Booster | .22081 / .04440 | .24921 / .03030 | .25698 / .04440 |
| SPECTRA measured | .28157 / .14471 | .16990 / .14768 | .17125 / .14471 |

Known focal and broader real data complement one another descriptively on SPECTRA: K reduces raw R158 error by 39.7% against R158 U, and R158 K improves over R50 K (.17375→.16990) and untouched K (.19177→.16990). The metric-only readout improves on ordinary K for the autumn route block (.15123→.13259) but worsens it on the summer block (.18858→.20992). It also raises group-mean measured RMSE relative to ordinary K (7.35→7.75 m), although δ1 rises (.812→.853). It is not an established gain over K. Booster known focal improves aligned and wide relative geometry while worsening raw AbsRel versus U; `K_metric` does not correct that tradeoff. These modes require supplied calibration and are not RGB-only deployment claims.

## Follow-up diagnostics

- **Boundary loss is not explained by too few reported edges alone.** At the fixed 0.1 log jump and 2-pixel tolerance on Booster final, U at 1,728 tokens, R50 and R158 predict about 2,120 and 2,124 edge pixels per eligible scene. R158 precision falls .734→.674 and recall .448→.429. It has lower F1 than R50 at all seven tested thresholds (0.04–0.20) at both resolutions on each split. The sweep is descriptive; no threshold was selected. For transparent/mirror-class pixels in the twelve eligible final scenes, R158's aligned AbsRel improved against R50 (.06179→.05968), but stayed above untouched (.05702). Region error and edge localization tell different parts of the story.
- **The largest measured calibration win is distance-dependent.** In the 10–20 m SPECTRA bin at 1,728 tokens, R158 raw U→K AbsRel changes .31005→.14561 on 544,971 paired pixels from 17 frames. Whole-image alignment diagnostic error in that bin rises .14705→.16262. At 20–40 m raw changes .25963→.17094 and aligned .13921→.12451. This separates absolute correction from shape; the smallest 2–5 m bin has only 116 usable pixels across two frames and is not representative.
- **Matched exposure does not imply matched optimization pressure.** The full trace matches the frozen image-token/view allocation; R158 and S164 share all 288 core image/view/token draws and differ on the same 96 substitution draws. At 1,728 training tokens in the late phase, 14/18 TartanAir draws crossed the global norm-1 clipping threshold, compared with 3/18 AV2 side-camera draws; the indoor Hypersim and Taskonomy substitutes each crossed it on 12/18 draws. This observational audit does not isolate label density, depth range, or loss weighting as the cause.
- **The filled SPECTRA label is not an independent check.** All 1,625,963 measured pixels appear in the dense maps at zero support distance; no sparse/dense disagreement exceeds 10 cm there. The dense map extends the reference to another 9,927,928 pixels. Treat its edge and shape metrics as a completion diagnostic, not sensor-independent confirmation.

### Read-only project-exposed replay

The DSEC and TUM diagnostic used the existing Codex artifacts (three groups and nine frames per family, all scoreable). The same frozen weights, common RGB and paired support were used. At **1,728 inference tokens**:

| Diagnostic | Untouched U raw / aligned | R50 U raw / aligned | R158 U raw / aligned | R158 K raw / aligned | R158 K_metric raw / aligned |
|---|---:|---:|---:|---:|---:|
| DSEC | .09458 / .08076 | .09122 / .08067 | .09646 / .08188 | .09498 / .08090 | .09560 / .08188 |
| TUM | .18821 / .08128 | .15718 / .08022 | .14956 / .07462 | .11165 / .07042 | .11074 / .07462 |

The SPECTRA RGB-only advantage over R50 did not carry to DSEC at either inference budget. R158 did improve TUM raw and aligned U over R50 in each recording. Its 1,728-token boundary F1 was .2506 versus .2457 for R50 and .2623 for untouched; the severe Booster drop did not recur on this indoor sensor. The .00091 raw advantage of the fixed response over ordinary R158 K on TUM comes with worse aligned error; DSEC also did not show incremental raw gain. This read-only replay took 209 seconds on MPS and opened no additional remote dataset files. Common support contained 1,131,716 of 1,142,141 eligible DSEC pixels and all 2,179,768 eligible TUM pixels. [Diagnostic summary](analysis/results/exposed_summary.csv) · [By group](analysis/results/exposed_by_group.csv) · [Replay identity](analysis/results/exposed_done.json).

## Evidence and next decision

[Protocol](PROTOCOL.md) · [Data and exposure](DATA_PLAN.md) · [Coverage](training_coverage.json) · [Selection and checkpoint hashes](selection.json) · [Development curves](development_curves.csv) · [Held metrics](results/summary.csv) · [Per-image scores](results/per_image.csv) · [Paired changes](results/paired_changes.csv) · [Source and exit records](results/verified_runs.json) · [Diagnostic evidence](analysis/results/identity.json)

The full source tar, per-source manifests, predictions, original logs, and best plus resumable optimizer checkpoints are retained under `DepthModelMax_Research/.scratch/research_reset_s12/`, totaling about 7.29 GB after the follow-up. Fitting labels come from five named MoGe-2 families, so fitted-scene exposure to the upstream checkpoint is unknown. Booster and SPECTRA are absent by name from the disclosed MoGe-2 training table; scene-level and upstream frame exposure were not established. Booster intentionally emphasizes transparent and reflective objects.

Do not promote R158 as an RGB-only replacement under the joint raw/geometry/boundary criterion. Retain it as the broader real-data reference. Further claims need independent outdoor sites and a development-only intervention targeting actual edge localization or geometry preservation; another fitted scale gate is not supported by this evidence.
