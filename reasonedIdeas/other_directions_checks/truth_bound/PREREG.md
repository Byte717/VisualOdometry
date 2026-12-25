# TB1: a bound on truth error from all stored runs: rules written before computing

**Written:** 2026-12-24, 20:33 EST, before any bound below was computed.
**Repository commit:** 4884f93afe8d2eac636721048390113fdd9afb50.
**Owner's yes:** "Run direction 1", in this session, about 20:25 EST. The direction is direction 1 of `reasonedIdeas/OTHER_DIRECTIONS_2026-12-24.md`.
**Scope:** CPU only, stored files only. No model, GPU, cluster, download or online search.

**Not blind.** Before this file was written I had seen an agent's scratch table: the smallest place-level spreads of some runs on seven sets, in `../scratch_unreviewed/quick/ceiling_out.txt`. I had also seen the paper's Table 4 values. So the result is *exploratory*, and the rules below were written knowing roughly where the numbers lie.

## Question

On the ten sets of Table 4, how large can the place-to-place scatter of the measured depth's own error be, judged from all stored runs and not only from the two lines? The headline is the six sets whose place part lies above 0: DDAD, KITTI, NYUv2, iBims-1, HAMMER and ZEDD.

## Quantities (as in `research_autonomy/code/paper_numbers_3.py`, function `truth()`)

- Each run's error on photo i is e = ln(predicted / measured depth), the median over the photo.
- **Places** are the labels in `experiments/X6_claim1/odds_exposed_errors.json.gz`, which are Table 4's places.
- **Place mean** ē_{r,j} = the mean of e over run r's photos in place j. Photos count equally within a place.
- **SD_r** = the population standard deviation (ddof 0) of ē_{r,j} over places, with places counting equally.
- **S** = the paper's "truth scatter that alone gives c_place" = sqrt(max(cov(a, b), 0)) of the two lines' place means. V = (var a + var b)/2. c_place = cov(a, b)/V.
- **Assumption.** Write each run's error as e_r = g_r − t, where t is the truth's error at the place. If g_r is unrelated to t at the place level, then var(ē_r) = var(ḡ_r) + var(t̄) ≥ var(t̄). So SD_r is an upper bound on the truth scatter σ_t, and so is the smallest SD_r over eligible runs. The truth can then give at most σ_t²/V of c_place.

## Predictors

- **Single runs.** For the seven DIMED sets, the 44 runs of `results/dimed_errors/errors_44runs.npz`. Its rows are in the same order as the Table 4 file; this was checked on 2026-12-24, with a largest difference of 5e-7 from rounding. For ZEDD, RELLIS-3D and FIORD, the arms `<model>/U` and `<model>/K` of the five models in `experiments/R2/gate1_records/*.jsonl.gz`, matched to the Table 4 rows by their `moge2/U` values. The check of that match is part of the program; if it fails, the program stops. The derived arms (ensemble, "MA x ensemble scalar", "consensus focal + size", "MA with UniK3D focal") are not used.
- **Combinations,** from the Table 4 file. The MoGe line is the mean of moge2 and metricanything_pointmap. The Uni line is the mean of unidepth_v2 and unik3d. The four-model average is the mean of those four.
- **Camera groups.**
  - Camera unknown: every run without `_withK`, except `metric3d_v2` and `metricanything_depthmap`, which are true-camera runs (experiments/X6_claim1/LINES_RESULT.md, "Folder trap"). Also all the combinations, and the gate1 `/U` arms.
  - True camera: every `_withK` run, `metric3d_v2`, `metricanything_depthmap`, and the gate1 `/K` arms.

## Eligibility (a run is dropped on a set it may have trained on)

| Set | Excluded |
|---|---|
| DDAD | DepthVLM, all Metric3D v2 runs, DA3-metric, all MetricAnything runs (DIMED's list, LINES_RESULT.md line 290). This also drops the MoGe line and the four-model average, which contain MetricAnything. |
| KITTI | All MetricAnything runs, the MoGe line and the four-model average. MetricAnything is doubtful here because it lists Virtual KITTI (code/train_overlap.md). |
| ETH3D | All UniDepthV2 runs, the Uni line and the four-model average. UniDepthV2's shipped config names ETH3D (train_overlap.md, "not verified"). |
| Others | None listed. |

For the 39 runs outside the five models, the archive records training sets only for DDAD. Their exposure to NYUv2, KITTI, iBims-1, HAMMER and the rest is **not verified**.

So there is a second version, **"verified five"**. It uses only runs of the five models whose training lists were read (MoGe-2, MetricAnything, FoundationGeo, UniDepthV2 and UniK3D, at all sizes and in both camera forms) and the combinations, with the same exclusions. It is reported next to the headline.

## Bound and interval

- **Point:** B_s = min over the eligible camera-unknown predictors r of SD_r.
- **Upper 95% end, valid over the choice of run:** for each eligible r, redraw places with replacement 20,000 times (seed 20261224) and take the (1 − .05/R_s) quantile of SD_r, where R_s is the number of eligible predictors in that group on that set. Then U_s = min_r of these quantiles. This is a Bonferroni-type one-sided bound. If every SD_r is an upper bound on σ_t, then P(σ_t > U_s) ≤ .05, up to the accuracy of the bootstrap.
- **Reported per set,** each for camera unknown (the headline), true camera (second) and "verified five":
  - B_s and the run that gives it;
  - the second-smallest run;
  - U_s;
  - B_s²/V and U_s²/V against c_place;
  - S as printed.

## Marks (per set; headline = camera unknown)

- **PASS:** U_s < S. Print "a truth error unrelated to the runs can give at most U_s²/V of c_place".
- **KILL (the whole direction):** U_s ≥ S on both DDAD and NYUv2. Nothing new for the two sets where the paper says "all of it"; the question goes to direction 5, which has two kinds of truth.
- **Sets with fewer than 10 places** (HAMMER 7, FIORD 4): reported, but marked "too few places to read". No pass or fail.

## Positive control (must pass before a set's verdict is read)

- On each of the six headline sets, make 200 plants. Each plant draws δ_j ~ N(0, S_s²) independently per place and subtracts it from every predictor's error, as a truth error shared by all.
- Recompute U_s with 2,000 redraws per plant.
- **Control passes** if U_s ≥ the realised SD of δ in at least 190 of 200 plants.
- If it fails on a set, that set reads "bound not reliable", whatever its PASS or KILL.
- **Null control:** δ = 0 must reproduce B_s exactly.

## What this cannot show

- It holds only under the assumption that runs are unrelated to the truth's error at the place level.
  - A run that reproduces the truth's error, for example by training on those places, breaks it. So does any error that happens to move with the truth's error.
  - True-camera runs share the set's calibration with the truth, so for them the assumption is weaker. That is why they come second.
- It bounds a truth error that varies from place to place. A push common to a whole set does not enter c_place and is not seen.
- Exposed sets only.
