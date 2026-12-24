# Where every number comes from

One row per number in `FINAL_REPORT.md`; the last section holds numbers that only the paper draft uses. Paths start at `research_autonomy/`. `python reports/check_numbers.py` reads this table and compares it with the files.

- **Key:** a path inside a JSON file, with several joined by `;`. `cut a / b` means 100 * (1 - a / b), worked out from two paths. `text "..."` means the words stand in that file. `by hand` means a person or agent counted it, or read it on the cluster, as the row says.
- All |e| and gains are raw with unknown camera, unless a row says otherwise. "Gain a [b, c]" is the value from the full sample with its 95% interval. Two files print the middle of the resampled gains instead: 12.3 for the gain of the fixed ensemble (here 12.4) and 33.0 for the gain over MoGe-2 (here 33.3). See N017, N020, N190 and N191.
- Numbers added after the fact-check of 2026-12-23 start at N184. They stand next to the rows they belong to. The results of C1 start at N223.
- Labels: **REGISTERED, FRESH**; **REGISTERED, EXPOSED**; **EXPLORATORY**. They are defined in section 2 of the report.

## Published work (sections 3 and 4)

Label: Numbers of other authors, read through a reading tool. Not reproduced

| Id | Number | Value | File | Key |
|---|---|---|---|---|
| N001 | DIMED: share of failures that are pure size errors, 12 models, 7 benchmarks | 79.3% | `literature/topic_reviews_raw.md` | `text "79.3% of catastrophic metric-depth failures, across 12 models and 7 benchmarks, are pure scale failures"` |
| N002 | DIMED: MoGe-2 raw AbsRel, unknown and known camera | .157 and .136 | `LITERATURE_REVIEW.md` | `text "MoGe-2 raw AbsRel .157 without K, .136 with K"` |
| N184 | DIMED: correlation of failure flags between models within a scene (the paper, section 5 and Table G.1), **known camera** | .24 | `literature/topic_reviews_raw.md` | `text "Failure-flag correlation between architectures is phi about 0.24 (HAMMER, DIODE)"` |
| N185 | DIMED: images on which at least 6 of 12 models fail, data sets counted equally, **known camera** (the published flags match the known-camera runs) | 7.8% | `literature/topic_reviews_raw.md` | `text "Images failed by at least 6 of 12 models are 7.8% of data"` |
| N186 | DIMED: failing models that err in the same direction on shared failures, **known camera**; HAMMER, DIODE | 99.5% and 82% | `literature/adversarial_reviews.json` | `text "99.5% (HAMMER) and 82% (DIODE) of failing architectures err the same way"` |
| N003 | MAGE: AbsRel in percent, before, after, and after retraining the size branch on existing data | 14.70, 10.88, 12.64 | `LITERATURE_REVIEW.md` | `text "14.70 to 10.88 AbsRel; 12.64 of that path comes from retraining the scale backbone on existing data"` |
| N004 | MAGE: lead over the best public model on six shared sets, worked out by a checker | 8.5% | `NOVELTY_LEDGER.md` | `text "about 8.5% on six shared sets"` |
| N005 | Zsoldos: shift of MoGe-2 size between top and bottom crop | 15.7% | `LITERATURE_REVIEW.md` | `text "a top against bottom crop moves MoGe-2's scale by 15.7%"` |

## Averaging test, R1.0 (section 6.2)

Label: **REGISTERED, EXPOSED** for the gains; no models were run

| Id | Number | Value | File | Key |
|---|---|---|---|---|
| N006 | Images | 4,325 | `experiments/R1/r10_dimed.json` | `n` |
| N007 | MoGe-2, size error | .146 | `experiments/R1/r10c_camera_size.json` | `mean_abs > U > moge2` |
| N008 | Best single model of the fixed list of eight, chosen on the other sets, size error | .126 | `experiments/R1/r10_dimed.json` | `combine > best_single > macro` |
| N009 | Five models, equal weights, size error | .097 | `experiments/R1/r10_dimed.json` | `combine > equal5 > macro` |
| N010 | Eight models, equal weights, size error | .108 | `experiments/R1/r10_dimed.json` | `combine > equal8 > macro` |
| N011 | Learned weights, size error | .103 | `experiments/R1/r10_dimed.json` | `combine > lodo8 > macro` |
| N012 | Gain of the five-model average over the best single model of the fixed list | 22.7 [17.6, 27.1] | `experiments/R1/r10_dimed.json` | `gain_vs_best_single_pct > equal5 > point ; gain_vs_best_single_pct > equal5 > lo ; gain_vs_best_single_pct > equal5 > hi` |
| N296 | The same gain when the choice of the single model is repeated in every draw; recount of 2026-12-23, 1,000 draws | [10.1, 33.2] | `code/driver_x8/x8_recount.out.txt` | `text "22.7 [10.1, 33.2]"` |
| N013 | Gain of learned weights | 18.0 [12.1, 22.9] | `experiments/R1/r10_dimed.json` | `gain_vs_best_single_pct > lodo8 > point ; gain_vs_best_single_pct > lodo8 > lo ; gain_vs_best_single_pct > lodo8 > hi` |
| N014 | Bar for this test, in % | 10% | `experiments/R1/R1_0_RESULT.md` | `text "The bar was 10% with an interval above 0"` |
| N015 | Correlation of errors within sets; DIODE; HAMMER | .48; .25; .78 | `experiments/R1/r10_dimed.json` | `shared > all8 > within_set > 0 ; shared > all8 > within_DIODE > 0 ; shared > all8 > within_HAMMER > 0` |
| N016 | Gain against one fixed model: MetricAnything, Depth Pro 2 H. No interval was computed | 15.6% and 12.8% | `experiments/R1/R1_0_RESULT.md` | `text "15.6% over MetricAnything (.1153) and 12.8% over Depth Pro 2 H (.1116)"` |
| N187 | Depth Pro 2 H, best single model in the published results, not on the fixed list: size error | .112 | `experiments/R1/R1_0_RESULT.md` | `text "excludes Depth Pro 2 H (.112), which the protocol did not list"` |
| N188 | Comparison model chosen: MetricAnything for 6 sets, FoundationGeo for 1 (DDAD). Read from `lodo > ... > best` | 6; 1 | `experiments/R1/r10_dimed.json` | `by hand` |

## Camera part of the averaging gain (section 6.2)

Label: **EXPLORATORY**

| Id | Number | Value | File | Key |
|---|---|---|---|---|
| N017 | Gain over MoGe-2, unknown camera | 33.3 [27.2, 38.9] | `experiments/R1/r10c_camera_size.json` | `cut mean_abs > U > average / mean_abs > U > moge2 ; gain_avg5_pct > U vs moge2 > 1 ; gain_avg5_pct > U vs moge2 > 2` |
| N018 | Gain over MoGe-2, **known camera** | 10.0 [0.8, 17.4] | `experiments/R1/r10c_camera_size.json` | `cut mean_abs > size (K) > average / mean_abs > size (K) > moge2 ; gain_avg5_pct > K vs moge2 > 1 ; gain_avg5_pct > K vs moge2 > 2` |
| N190 | The gain of N017 as the files print it (middle of the resampled gains) | 33.0 | `experiments/R1/r10c_camera_size.json` | `gain_avg5_pct > U vs moge2 > 0` |

## Fixed ensemble on the seven sets, Block A (section 6.2)

Label: **REGISTERED, EXPOSED**. No pass bar. The members were picked on the same data

| Id | Number | Value | File | Key |
|---|---|---|---|---|
| N019 | Ensemble and MetricAnything, size error | .101 and .115 | `experiments/R2/a_dimed.json` | `table > ensemble > macro ; table > metricanything_pointmap > macro` |
| N020 | Gain over MetricAnything | 12.4 [5.4, 18.1] | `experiments/R2/a_dimed.json` | `cut table > ensemble > macro / table > metricanything_pointmap > macro ; gain_vs_MA > ensemble > 1 ; gain_vs_MA > ensemble > 2` |
| N191 | The same as the files print it (middle of the resampled gains) | 12.3 | `experiments/R2/a_dimed.json` | `gain_vs_MA > ensemble > 0` |
| N021 | ETH3D: ensemble, MetricAnything | .107 and .101 | `experiments/R2/a_dimed.json` | `table > ensemble > ETH3D ; table > metricanything_pointmap > ETH3D` |
| N022 | DDAD: ensemble, MetricAnything | .088 and .069 | `experiments/R2/a_dimed.json` | `table > ensemble > DDAD ; table > metricanything_pointmap > DDAD` |
| N023 | Average gain of a pair over its better member | -9.5 | `experiments/R2/A_RESULT.md` | `text "The mean pair gain is -9.5%, not -9.6%"` |
| N024 | Pairs | 171 | `experiments/R2/a_dimed.json` | `lineage_fg_separate > pairs` |
| N025 | Effect of shared origin once error correlation is counted, in points; FoundationGeo as its own family | -1.1 [-3.6, 0.8] | `experiments/R2/a_dimed.json` | `lineage_fg_separate > coef_pct_per_sd > same lineage, with rho` |
| N189 | The same with FoundationGeo counted as a MoGe model | -2.3 [-4.5, -0.3] | `experiments/R2/a_dimed.json` | `lineage_fg_in_moge > coef_pct_per_sd > same lineage, with rho` |

## Scoring (section 5.2)

Label: Method

| Id | Number | Value | File | Key |
|---|---|---|---|---|
| N026 | Resampling draws, fresh-data test. The multi-view, small-branch and lens scripts use the same number | 2,000 | `experiments/R2/GATE1_RESULT.md` | `text "Site bootstrap, 2,000 draws"` |
| N192 | Resampling draws, averaging test | 1,000 | `experiments/R1/r10_dimed.py` | `text "for _ in range(1000):"` |
| N193 | Resampling draws, fixed ensemble on the seven sets | 1,000 | `experiments/R2/a_dimed.py` | `text "for _ in range(1000):"` |
| N194 | Resampling draws of models, shared-origin question | 2,000 | `experiments/R2/a_dimed.py` | `text "for _ in range(2000):"` |
| N195 | Resampling draws, ideas of round 3 | 2,000 | `experiments/R3_explore/lib.py` | `text "draws=2000"` |
| N196 | Resampling draws, checks of the image-change ideas | 4,000 | `experiments/R3_explore/gpu-sweep/CHECK_A.md` | `text "95% scene bootstrap, 4,000 draws"` |
| N197 | Resampling draws of single images, first check of the size sources | 4,000 | `code/b_score.py` | `text "B = [g.choice(np.where(v)[0], v.sum()) for _ in range(4000)]"` |

## Setup check (section 5.2)

Label: **REGISTERED, EXPOSED**, TUM reference set, unknown and known camera

| Id | Number | Value | File | Key |
|---|---|---|---|---|
| N027 | Images | 215 | `experiments/R2/parity.json` | `foundationgeo/U > n` |
| N028 | Comparisons passed; median differences | 12; .0002 to .0007 | `experiments/R2/A_RESULT.md` | `text "**all 12 pass**. Median difference from the published per-image error is .0002 to .0007"` |

## Fresh-data test, Gate 1 (section 6.3)

Label: **REGISTERED, FRESH**. Scored once

| Id | Number | Value | File | Key |
|---|---|---|---|---|
| N029 | ZEDD: images / sites | 46 / 46 | `experiments/R2/gate1.json` | `table > ensemble/U > ZEDD > images ; table > ensemble/U > ZEDD > sites` |
| N030 | ZEDD: size error, MetricAnything and ensemble | .291, .251 | `experiments/R2/gate1.json` | `table > metricanything_pointmap/U > ZEDD > abs_e ; table > ensemble/U > ZEDD > abs_e` |
| N031 | ZEDD: gain | 13.6 [-2.3, 27.3] | `experiments/R2/gate1.json` | `table > ensemble/U > ZEDD > gain` |
| N032 | ZEDD: aligned AbsRel, MetricAnything and ensemble | .060, .051 | `experiments/R2/gate1.json` | `table > metricanything_pointmap/U > ZEDD > aligned ; table > ensemble/U > ZEDD > aligned` |
| N033 | RELLIS-3D: images / sites | 200 / 20 | `experiments/R2/gate1.json` | `table > ensemble/U > RELLIS-3D > images ; table > ensemble/U > RELLIS-3D > sites` |
| N034 | RELLIS-3D: size error, MetricAnything and ensemble | .171, .136 | `experiments/R2/gate1.json` | `table > metricanything_pointmap/U > RELLIS-3D > abs_e ; table > ensemble/U > RELLIS-3D > abs_e` |
| N035 | RELLIS-3D: gain | 20.5 [9.8, 32.6] | `experiments/R2/gate1.json` | `table > ensemble/U > RELLIS-3D > gain` |
| N036 | RELLIS-3D: aligned AbsRel, MetricAnything and ensemble | .125, .102 | `experiments/R2/gate1.json` | `table > metricanything_pointmap/U > RELLIS-3D > aligned ; table > ensemble/U > RELLIS-3D > aligned` |
| N037 | FIORD: images / sites | 92 / 4 | `experiments/R2/gate1.json` | `table > ensemble/U > FIORD > images ; table > ensemble/U > FIORD > sites` |
| N038 | FIORD: size error, MetricAnything and ensemble | .127, .105 | `experiments/R2/gate1.json` | `table > metricanything_pointmap/U > FIORD > abs_e ; table > ensemble/U > FIORD > abs_e` |
| N039 | FIORD: gain | 17.7 [-13.5, 51.9] | `experiments/R2/gate1.json` | `table > ensemble/U > FIORD > gain` |
| N040 | FIORD: aligned AbsRel, MetricAnything and ensemble | .062, .058 | `experiments/R2/gate1.json` | `table > metricanything_pointmap/U > FIORD > aligned ; table > ensemble/U > FIORD > aligned` |
| N041 | All: images / sites | 338 / 70 | `experiments/R2/GATE1_RESULT.md` | `text "\| **All** \| 338 / 70 \|"` |
| N042 | All: size error, MetricAnything and ensemble | .196, .164 | `experiments/R2/gate1.json` | `table > metricanything_pointmap/U > ALL abs_e > value ; table > ensemble/U > ALL abs_e > value` |
| N043 | All: gain | 16.5 [5.2, 27.6] | `experiments/R2/gate1.json` | `table > ensemble/U > ALL abs_e > gain` |
| N044 | All: raw AbsRel, MetricAnything and ensemble | .223, .190 | `experiments/R2/gate1.json` | `table > metricanything_pointmap/U > ALL rel > value ; table > ensemble/U > ALL rel > value` |
| N045 | All: gain in raw AbsRel | 15.2 [7.7, 22.5] | `experiments/R2/gate1.json` | `table > ensemble/U > ALL rel > gain` |
| N046 | MetricAnything given the focal length of UniK3D | -19.4 [-32.4, -7.5] | `experiments/R2/gate1.json` | `table > MA with UniK3D focal/U > ALL abs_e > gain` |
| N047 | Side analyses fixed beforehand: without RELLIS-3D (lowest) | 14.8 [-0.7, 29.3] | `experiments/R2/gate1_side.json` | `5 without RELLIS > arms > ensemble/U > ALL abs_e > gain` |
| N048 | Side analyses fixed beforehand: without ZEDD (highest) | 19.3 | `experiments/R2/gate1_side.json` | `5 without ZEDD > arms > ensemble/U > ALL abs_e > gain > 0` |
| N049 | Rule: at least 8%, no family more than 5% worse | 8%, 5% | `experiments/R2/GATE1_RESULT.md` | `text "gain of at least 8%, interval above 0, no family more than 5% worse"` |

## Fresh-data test, computed after scoring (sections 6.3 and 6.4)

Label: **EXPLORATORY**

| Id | Number | Value | File | Key |
|---|---|---|---|---|
| N050 | UniK3D size error, all three families | .178 | `experiments/R2/gate1.json` | `table > unik3d/U > ALL abs_e > value` |
| N051 | Ensemble against UniK3D | 8.1 [-8.2, 21.1] | `experiments/R2/gate1_post.json` | `ensemble vs unik3d > ALL abs_e` |
| N052 | Ensemble against MoGe-2 | 30.3 [17.9, 40.4] | `experiments/R2/gate1_post.json` | `ensemble vs moge2 > ALL abs_e` |
| N053 | Ensemble against FoundationGeo-1.1 | 17.3 [-0.6, 31.9] | `experiments/R2/gate1_post.json` | `ensemble vs foundationgeo > ALL abs_e` |
| N054 | Ensemble against UniDepthV2 | 27.3 [20.9, 32.9] | `experiments/R2/gate1_post.json` | `ensemble vs unidepth_v2 > ALL abs_e` |
| N055 | Best single model per family in hindsight, size error | .154 | `experiments/R2/gate1_post.json` | `best single per family, hindsight > macro` |
| N056 | FIORD: ensemble with the true focal length against without | 22.5 [8.1, 27.3] | `experiments/R2/gate1_post.json` | `true focal vs none, ensemble > FIORD` |
| N057 | ZEDD: ensemble with the true focal length against without | 18.1 [-14.3, 41.8] | `experiments/R2/gate1_post.json` | `true focal vs none, ensemble > ZEDD` |
| N058 | RELLIS-3D: ensemble with the true focal length against without | -152 [-180, -130] | `experiments/R2/gate1_post.json` | `true focal vs none, ensemble > RELLIS-3D` |
| N198 | All three fresh families: ensemble with the true focal length against without | -28.1 [-49.3, -11.4] | `experiments/R2/gate1_post.json` | `true focal vs none, ensemble > ALL abs_e` |

## Multi-view labels, Gate 2 (sections 6.4 and 6.5)

Label: **REGISTERED, EXPOSED**. Ruled not passed

| Id | Number | Value | File | Key |
|---|---|---|---|---|
| N059 | ETH3D-indoor: scenes / images | 5 / 161 | `experiments/R2/gate2_eth3d.json` | `table > L1 > ETH3D-indoor > sites ; table > L1 > ETH3D-indoor > images` |
| N060 | ETH3D-indoor: size error of ensemble, shared size, plus measured focal, plus true focal | .093, .066, .064, .064 | `experiments/R2/gate2_eth3d.json` | `table > L1 > ETH3D-indoor > abs_e ; table > L2 > ETH3D-indoor > abs_e ; table > L3 > ETH3D-indoor > abs_e ; table > L4 > ETH3D-indoor > abs_e` |
| N061 | ETH3D-indoor: gain of shared size plus measured focal | 30.8 [0.6, 49.5] | `experiments/R2/gate2_eth3d.json` | `table > L3 > ETH3D-indoor > gain` |
| N062 | ETH3D-outdoor: scenes / images | 5 / 212 | `experiments/R2/gate2_eth3d.json` | `table > L1 > ETH3D-outdoor > sites ; table > L1 > ETH3D-outdoor > images` |
| N063 | ETH3D-outdoor: size error of ensemble, shared size, plus measured focal, plus true focal | .136, .108, .073, .073 | `experiments/R2/gate2_eth3d.json` | `table > L1 > ETH3D-outdoor > abs_e ; table > L2 > ETH3D-outdoor > abs_e ; table > L3 > ETH3D-outdoor > abs_e ; table > L4 > ETH3D-outdoor > abs_e` |
| N064 | ETH3D-outdoor: gain of shared size plus measured focal | 46.6 [25.8, 58.5] | `experiments/R2/gate2_eth3d.json` | `table > L3 > ETH3D-outdoor > gain` |
| N065 | ARKitScenes-video: scenes / images | 20 / 800 | `experiments/R2/gate2_arkv.json` | `table > L1 > ARKitScenes-video > sites ; table > L1 > ARKitScenes-video > images` |
| N066 | ARKitScenes-video: size error of ensemble, shared size, plus measured focal, plus true focal | .109, .111, .097, .098 | `experiments/R2/gate2_arkv.json` | `table > L1 > ARKitScenes-video > abs_e ; table > L2 > ARKitScenes-video > abs_e ; table > L3 > ARKitScenes-video > abs_e ; table > L4 > ARKitScenes-video > abs_e` |
| N067 | ARKitScenes-video: gain of shared size plus measured focal | 11.2 [-0.8, 21.7] | `experiments/R2/gate2_arkv.json` | `table > L3 > ARKitScenes-video > gain` |
| N068 | Argoverse2: scenes / images | 20 / 799 | `experiments/R2/gate2_av2.json` | `table > L1 > Argoverse2 > sites ; table > L1 > Argoverse2 > images` |
| N069 | Argoverse2: size error of ensemble, shared size, plus measured focal, plus true focal | .026, .134, .141, .134 | `experiments/R2/gate2_av2.json` | `table > L1 > Argoverse2 > abs_e ; table > L2 > Argoverse2 > abs_e ; table > L3 > Argoverse2 > abs_e ; table > L4 > Argoverse2 > abs_e` |
| N070 | Argoverse2: gain of shared size plus measured focal | -439 [-1005, -53] | `experiments/R2/gate2_av2.json` | `table > L3 > Argoverse2 > gain` |
| N199 | Argoverse2: gain of shared size alone | -413.6 [-963.8, -45.4] | `experiments/R2/gate2_av2.json` | `table > L2 > Argoverse2 > gain` |
| N200 | Argoverse2: gain of shared size with the true focal length | -412.3 [-963.4, -45.7] | `experiments/R2/gate2_av2.json` | `table > L4 > Argoverse2 > gain` |
| N071 | All four parts: images; scenes (161 + 212 + 800 + 799; 5 + 5 + 20 + 20) | 1,972; 50 | `experiments/R2/G2_RESULT.md` | `by hand` |
| N072 | Bar | 15% | `experiments/R2/G2_RESULT.md` | `text "The registered bar (15%, interval above 0, one indoor and one outdoor family)"` |
| N073 | ARKit: gain of shared size alone | -1.6 [-10.7, 4.3] | `experiments/R2/gate2_arkv.json` | `table > L2 > ARKitScenes-video > gain` |
| N074 | Frames placed by reconstruction: ETH3D, Argoverse 2, ARKit | 359 of 373, 553 of 799, 418 of 800 | `experiments/R2/G2_RESULT.md` | `text "ETH3D 359/373 frames, Argoverse 553/799, ARKit video 418/800"` |
| N075 | ETH3D: ensemble given the true focal length | 25.3 [9.1, 37.7] | `experiments/R2/gate2_eth3d.json` | `table > K ensemble > ALL abs_e > gain` |
| N076 | ARKit: the same | 21.0 [15.0, 26.3] | `experiments/R2/gate2_arkv.json` | `table > K ensemble > ALL abs_e > gain` |
| N077 | Argoverse 2: the same | 11.2 [4.2, 18.4] | `experiments/R2/gate2_av2.json` | `table > K ensemble > ALL abs_e > gain` |

## Narrow-lens check (section 6.4)

Label: **REGISTERED, EXPOSED**, **known camera**

| Id | Number | Value | File | Key |
|---|---|---|---|---|
| N078 | Images | 709 | `experiments/R4_final/A_lens/result.json` | `moge2 > images` |
| N079 | Effect of cropping to half the view angle, five models | .075, .059, .074, .019, .043 | `experiments/R4_final/A_lens/result_repaired.json` | `moge2 > crop_effect > 0 ; metricanything_pointmap > crop_effect > 0 ; foundationgeo > crop_effect > 0 ; unidepth_v2 > crop_effect > 0 ; unik3d > crop_effect > 0` |
| N332 | The same for UniDepthV2 as first reported, before the repair | .018 | `experiments/R4_final/A_lens/result.json` | `unidepth_v2 > crop_effect > 0` |
| N080 | Bar | .10 | `experiments/R4_final/A_lens/RESULT.md` | `text "crop to half the view angle (bar .10)"` |
| N081 | Models passing | 0 of 5 | `experiments/R4_final/A_lens/RESULT.md` | `text "claim killed, 0 of 5 models pass"` |
| N201 | Rule: models that must pass | 4 of 5 | `experiments/R4_final/A_lens/PLAN.md` | `text "in at least 4 of 5 models"` |

## Small retrained size branch, Block D (section 6.6)

Label: **REGISTERED, EXPOSED**. Three seeds

| Id | Number | Value | File | Key |
|---|---|---|---|---|
| N082 | NYUv2: size error, MoGe-2 and retrained; gain | .059, .087; -48.5 [-60.0, -37.7] | `experiments/R2/block_d.json` | `NYUv2 > old ; NYUv2 > new ; NYUv2 > gain` |
| N083 | KITTI: size error, MoGe-2 and retrained; gain | .199, .073; 63.1 [56.8, 68.7] | `experiments/R2/block_d.json` | `KITTI > old ; KITTI > new ; KITTI > gain` |
| N084 | ETH3D: size error, MoGe-2 and retrained; gain | .095, .336; -253.9 [-386.7, -145.8] | `experiments/R2/block_d.json` | `ETH3D > old ; ETH3D > new ; ETH3D > gain` |
| N085 | iBims-1: size error, MoGe-2 and retrained; gain | .127, .216; -70.1 [-110.0, -34.8] | `experiments/R2/block_d.json` | `iBims-1 > old ; iBims-1 > new ; iBims-1 > gain` |
| N086 | DDAD: size error, MoGe-2 and retrained; gain | .122, .117; 3.8 [-0.6, 7.7] | `experiments/R2/block_d.json` | `DDAD > old ; DDAD > new ; DDAD > gain` |
| N087 | DIODE: size error, MoGe-2 and retrained; gain | .195, .437; -123.4 [-176.6, -60.7] | `experiments/R2/block_d.json` | `DIODE > old ; DIODE > new ; DIODE > gain` |
| N088 | HAMMER: size error, MoGe-2 and retrained; gain | .216, .153; 29.5 [12.4, 42.4] | `experiments/R2/block_d.json` | `HAMMER > old ; HAMMER > new ; HAMMER > gain` |
| N089 | All seven: size error, MoGe-2 and retrained | .145, .203 | `experiments/R2/block_d.json` | `macro > old ; macro > new` |
| N090 | All seven: gain | -40.1 [-58.1, -22.6] | `experiments/R2/block_d.json` | `macro > gain` |
| N091 | Per seed size error | .206, .202, .200 | `experiments/R2/block_d.json` | `macro > seeds` |
| N092 | Training views; sites | 16,540; 849 | `experiments/R2/D_RESULT.md` | `text "16,540 training views from 849 sites and **two camera types**"` |
| N093 | New ARKit scenes, same frame type (**EXPLORATORY**) | -17.8 [-34.3, -4.0] | `experiments/R2/D_RESULT.md` | `text "-17.8 [-34.3, -4.0]"` |
| N202 | ARKit video frames (**EXPLORATORY**) | -40.6 [-61.1, -21.8] | `experiments/R2/D_RESULT.md` | `text "-40.6 [-61.1, -21.8]"` |
| N094 | New Argoverse 2 drives (**EXPLORATORY**) | 13.7 [1.1, 23.5] | `experiments/R2/D_RESULT.md` | `text "13.7 [1.1, 23.5]"` |

## Three new sources of size, Block B (section 6.7)

Label: **REGISTERED, EXPOSED**. 100 images, 10 per family. Percent covered is 100 times the coverage in the file

| Id | Number | Value | File | Key |
|---|---|---|---|---|
| N095 | Inserted person or door: coverage | .55 | `results/r4_B/score/b1_stage1.json` | `coverage` |
| N096 | Inserted person or door: spread | 1.39 [0.98, 1.88] | `results/r4_B/score/b1_stage1.json` | `ratio ; ratio_ci` |
| N097 | Inserted person or door: correlation | .63 [.45, .75] | `results/r4_B/score/b1_stage1.json` | `corr ; corr_ci` |
| N098 | Comparing photos, Molmo3-4B: coverage | .98 | `results/r4_B/score/b2_stage1.json` | `coverage` |
| N099 | Comparing photos, Molmo3-4B: spread | 3.34 [2.55, 4.99] | `results/r4_B/score/b2_stage1.json` | `ratio ; ratio_ci` |
| N100 | Comparing photos, Molmo3-4B: correlation | .19 [-.08, .40] | `results/r4_B/score/b2_stage1.json` | `corr ; corr_ci` |
| N101 | Comparing photos, Qwen3.5-9B: coverage | 1.00 | `results/r4_B/score/b2_qwen_stage1.json` | `coverage` |
| N102 | Comparing photos, Qwen3.5-9B: spread | 3.85 [2.74, 5.88] | `results/r4_B/score/b2_qwen_stage1.json` | `ratio ; ratio_ci` |
| N103 | Comparing photos, Qwen3.5-9B: correlation | .19 [.05, .32] | `results/r4_B/score/b2_qwen_stage1.json` | `corr ; corr_ci` |
| N104 | Real objects: coverage | .32 | `results/r4_B/score/b3_stage1.json` | `coverage` |
| N105 | Real objects: spread | 1.82 [1.50, 2.42] | `results/r4_B/score/b3_stage1.json` | `ratio ; ratio_ci` |
| N106 | Real objects: correlation | .79 [.56, .89] | `results/r4_B/score/b3_stage1.json` | `corr ; corr_ci` |
| N203 | Inserted person or door, first version: spread; correlation | 1.76; .23 | `results/r4_B/score/first.json` | `ratio ; corr` |
| N204 | Inserted person or door, word-for-word rules: spread; correlation | 2.07; .10 | `results/r4_B/score/literal.json` | `ratio ; corr` |
| N205 | Inserted person or door, people only: spread; correlation (`RESULT.md` prints .96, a rounding slip) | .95; .84 | `results/r4_B/score/valid_person.json` | `ratio ; corr` |
| N206 | Real objects, first version: spread; correlation | 2.87; .56 | `experiments/R4_final/B_sources/RESULT.md` | `text "B3 version 1 2.87 / .56"` |
| N207 | Real objects with the true focal length (**EXPLORATORY**, known camera): spread; correlation | 1.31; .57 | `experiments/R4_final/B_sources/RESULT.md` | `text "With the true focal it still stops (1.31 / .57)"` |
| N208 | Real objects: height given for standing tables, in m | .70 to .75 | `experiments/R4_final/B_sources/RESULT.md` | `text "standing tables called .70 to .75 m"` |
| N107 | Images in the first check | 100 | `results/r4_B/score/b3_stage1.json` | `n` |
| N108 | Pairs ordered correctly: ensemble, Molmo, Qwen (**EXPLORATORY**) | 93.8% of 2,138; 88.8%; 85.3% | `experiments/R4_final/B_sources/RESULT.md` | `text "93.8% of 2,138 photo-reference pairs against 88.8% (Molmo) and 85.3% (Qwen)"` |
| N109 | Judging sites set aside and not scored | 197 | `experiments/R4_final/PROTOCOL.md` | `text "**197 judge sites**"` |
| N209 | Judging sites aimed for | 300 | `experiments/R4_final/PROTOCOL.md` | `text "short of the 300 hoped for"` |

## Larger retrained size branch, C1 (section 6.8)

Label: **REGISTERED, EXPOSED**. Scored once. Three seeds. Lines called "reported only" and the audit could not change the verdict

The last digits of the intervals come from the stored file. New draws move them a little

| Id | Number | Value | File | Key |
|---|---|---|---|---|
| N110 | Views before dropping | 41,068 | `reports/c1_training_data.csv` | `text "Total,41068,2538,2295,165,275"` |
| N111 | Views dropped; sites for training, stopping, gate. Read from the log of job c1_a0 on the cluster | 2,538; 2,295; 165; 275 | `reports/c1_training_data.csv` | `text "Total,41068,2538,2295,165,275"` |
| N112 | Bar: gain on the seven benchmarks | 8% | `experiments/R4_final/PROTOCOL.md` | `text "At least **8%** lower macro \|e\| on the seven benchmark sets"` |
| N113 | Bar: families | 5 of 6 | `experiments/R4_final/PROTOCOL.md` | `text "in at least **5 of 6** families"` |
| N210 | Earlier family bars: directive; Amendment 1 | 4 of 5; 6 of 7 | `experiments/R4_final/PROTOCOL.md` | `text "The directive said 4 of 5; 6 of 7 is the same share"` |
| N211 | Interim errors on the stopping sites, known before Amendment 4 | .164 to .116 | `context/driver/R4_rulings.md` | `text ".164 to .116 is on held-out sites of the training families"` |
| N114 | Projected GPU hours for five runs | 14 | `RESOURCE_LEDGER.md` | `text "Five runs: about 14 GPU hours"` |
| N223 | Seven benchmarks: gain over MoGe-2 | 11.1 [7.3, 14.9] | `results/r4_C1/verdict.json` | `macro > gain` |
| N224 | Seven benchmarks: size error, MoGe-2 and C1 | .141, .126 | `results/r4_C1/verdict.json` | `macro > old ; macro > new` |
| N225 | Gain over MoGe-2 plus the constant (third condition) | 3.8 [-1.3, 8.4] | `results/r4_C1/verdict.json` | `over_shift > gain` |
| N226 | The same with the constant fitted at the normal setting | 3.3 [-2.0, 8.1] | `results/r4_C1/verdict.json` | `over_shift_refitted > gain` |
| N227 | The two constants, in ln units | .0407, .0469 | `results/r4_C1/verdict.json` | `shift ; shift_refitted` |
| N228 | The constant alone, seven benchmarks | 7.6 [5.0, 10.4] | `results/r4_C1/verdict.json` | `shift_alone > gain` |
| N229 | Best constant in hindsight | .0612 | `results/r4_C1/verdict.json` | `best_constant` |
| N230 | Best constant in hindsight, alone | 8.5 [4.6, 12.5] | `results/r4_C1/verdict.json` | `best_constant_alone > gain` |
| N231 | Gain of each seed | 10.4, 10.4, 12.6 | `results/r4_C1/verdict.json` | `macro_per_seed` |
| N232 | NYUv2: sites; size error, MoGe-2 and C1; gain | 157; .058, .070; -21.7 [-30.9, -12.8] | `results/r4_C1/verdict.json` | `bench > NYUv2 > sites ; bench > NYUv2 > old ; bench > NYUv2 > new ; bench > NYUv2 > gain` |
| N233 | KITTI: sites; size error, MoGe-2 and C1; gain | 28; .199, .116; 41.6 [31.9, 51.0] | `results/r4_C1/verdict.json` | `bench > KITTI > sites ; bench > KITTI > old ; bench > KITTI > new ; bench > KITTI > gain` |
| N234 | ETH3D: sites; size error, MoGe-2 and C1; gain | 10; .095, .104; -9.4 [-34.1, 10.7] | `results/r4_C1/verdict.json` | `bench > ETH3D > sites ; bench > ETH3D > old ; bench > ETH3D > new ; bench > ETH3D > gain` |
| N235 | iBims-1: sites; size error, MoGe-2 and C1; gain | 100; .127, .110; 13.8 [5.6, 21.1] | `results/r4_C1/verdict.json` | `bench > iBims-1 > sites ; bench > iBims-1 > old ; bench > iBims-1 > new ; bench > iBims-1 > gain` |
| N236 | DDAD: sites; size error, MoGe-2 and C1; gain | 50; .122, .115; 5.6 [-1.4, 12.0] | `results/r4_C1/verdict.json` | `bench > DDAD > sites ; bench > DDAD > old ; bench > DDAD > new ; bench > DDAD > gain` |
| N237 | DIODE: sites; size error, MoGe-2 and C1; gain | 20; .183, .155; 15.4 [8.0, 21.9] | `results/r4_C1/verdict.json` | `bench > DIODE > sites ; bench > DIODE > old ; bench > DIODE > new ; bench > DIODE > gain` |
| N238 | HAMMER: sites; size error, MoGe-2 and C1; gain | 7; .205, .209; -2.0 [-12.4, 5.5] | `results/r4_C1/verdict.json` | `bench > HAMMER > sites ; bench > HAMMER > old ; bench > HAMMER > new ; bench > HAMMER > gain` |
| N239 | The constant alone on each benchmark, in the order of the rows above | -8.1, 19.7, -8.6, 12.3, -0.4, 11.4, 6.3 | `reports/figures/c1_sets.json` | `sets > NYUv2 > constant_alone > 0 ; sets > KITTI > constant_alone > 0 ; sets > ETH3D > constant_alone > 0 ; sets > iBims-1 > constant_alone > 0 ; sets > DDAD > constant_alone > 0 ; sets > DIODE > constant_alone > 0 ; sets > HAMMER > constant_alone > 0` |
| N240 | Without KITTI: gain of C1 | 3.4 [-0.9, 7.4] | `results/r4_C1/verdict.json` | `macro_without > KITTI` |
| N241 | Without KITTI: size error, MoGe-2 and C1; gain of the constant alone | .132, .127; 4.6 [1.4, 8.0] | `reports/figures/c1_sets.json` | `averages > Without KITTI > old ; averages > Without KITTI > new ; averages > Without KITTI > constant_alone` |
| N242 | Without any one other set: lowest (DIODE) and highest (HAMMER) gain | 10.1, 14.5 | `results/r4_C1/verdict.json` | `macro_without > DIODE > 0 ; macro_without > HAMMER > 0` |
| N243 | Sites of the seven benchmarks; without KITTI (sums of the rows above) | 372; 344 | `results/r4_C1/verdict.json` | `by hand` |
| N244 | Gate sites, ARKitScenes: sites; size error, MoGe-2 and C1; gain | 45; .083, .076; 8.2 [-5.2, 19.3] | `results/r4_C1/verdict.json` | `gate > ARKitScenes > sites ; gate > ARKitScenes > old ; gate > ARKitScenes > new ; gate > ARKitScenes > gain` |
| N245 | Gate sites, Argoverse2: sites; size error, MoGe-2 and C1; gain | 40; .076, .032; 57.1 [48.2, 64.2] | `results/r4_C1/verdict.json` | `gate > Argoverse2 > sites ; gate > Argoverse2 > old ; gate > Argoverse2 > new ; gate > Argoverse2 > gain` |
| N246 | Gate sites, CARLA: sites; size error, MoGe-2 and C1; gain | 1; .141, .086; 39.1 | `results/r4_C1/verdict.json` | `gate > CARLA > sites ; gate > CARLA > old ; gate > CARLA > new ; gate > CARLA > gain > 0` |
| N247 | Gate sites, Hypersim: sites; size error, MoGe-2 and C1; gain | 21; .048, .068; -41.9 [-75.3, -18.2] | `results/r4_C1/verdict.json` | `gate > Hypersim > sites ; gate > Hypersim > old ; gate > Hypersim > new ; gate > Hypersim > gain` |
| N248 | Gate sites, MetricScenes: sites; size error, MoGe-2 and C1; gain | 78; .282, .194; 31.1 [23.3, 38.2] | `results/r4_C1/verdict.json` | `gate > MetricScenes > sites ; gate > MetricScenes > old ; gate > MetricScenes > new ; gate > MetricScenes > gain` |
| N249 | Gate sites, PanoInfinigen: sites; size error, MoGe-2 and C1; gain | 83; .268, .174; 35.1 [23.4, 44.5] | `results/r4_C1/verdict.json` | `gate > PanoInfinigen > sites ; gate > PanoInfinigen > old ; gate > PanoInfinigen > new ; gate > PanoInfinigen > gain` |
| N250 | Gate sites, TartanAirV2: sites; size error, MoGe-2 and C1; gain | 6; .300, .168; 43.9 [27.3, 54.4] | `results/r4_C1/verdict.json` | `gate > TartanAirV2 > sites ; gate > TartanAirV2 > old ; gate > TartanAirV2 > new ; gate > TartanAirV2 > gain` |
| N251 | Gate sites, ARKitScenes, without the leaks: gain | 1.9 [-11.3, 13.3] | `results/r4_C1/verdict.json` | `gate_clean > ARKitScenes > gain` |
| N252 | Gate sites, Argoverse2, without the leaks: gain | 56.4 [38.5, 68.4] | `results/r4_C1/verdict.json` | `gate_clean > Argoverse2 > gain` |
| N253 | Families better than MoGe-2, CARLA not counted; the same without the leaks | 5 of 6 | `results/r4_C1/verdict.txt` | `text "families better without shared posters and streets: 5 of 6"` |
| N254 | Families that MoGe-2 trained on: gain | 31.9 [21.1, 39.8] | `results/r4_C1/verdict.json` | `gate_split > families MoGe-2 trained on > gain` |
| N255 | Other families, CARLA included: gain | 34.3 [28.9, 39.2] | `results/r4_C1/verdict.json` | `gate_split > other families > gain` |
| N256 | Gate sites with a full view, scored | 274 | `reports/c1_training_data.csv` | `text "Total,41068,2538,2295,165,275,274"` |
| N257 | All sites; held-out sites (2,295 + 165 + 275; 165 + 275) | 2,735; 440 | `reports/c1_training_data.csv` | `by hand` |
| N258 | Leaks: gate views and homes with a shared poster; gate drives near a training frame | 24 of 177; 17 of 45; 23 of 40; 30 | `experiments/R4_final/PROTOCOL.md` | `text "They are visible in 24 of 177 gate views (17 of 45 homes) and in training views, so a model could read size from them. - Argoverse 2: roles were split by drive, not by street. 23 of 40 gate drives pass within 30 m of a training frame"` |
| N259 | Automatic matches between our sites and the benchmark photos, all false | 13 | `experiments/R4_final/PROTOCOL.md` | `text "13 automatic matches, all looked at, all false"` |
| N260 | Stopping sites: size error of settings (b), (c), (a), MoGe-2 | .1036, .1053, .1059, .1641 | `experiments/R4_final/C1/WINNER.md` | `by hand` |
| N261 | Stopping sites: size error of seed 0 of (b), and of MoGe-2 | .1036, .1641 | `results/r4_C1/runs/b0/best.json` | `macro ; base` |
| N262 | Stopping sites: size error of seed 2, the lowest of the three seeds | .1020 | `results/r4_C1/runs/b2/best.json` | `macro` |
| N263 | ZEDD: gain (reported only) | 28.4 [20.8, 35.5] | `results/r4_C1/verdict.json` | `fresh > ZEDD > gain` |
| N264 | RELLIS-3D: gain (reported only) | 2.4 [-6.8, 11.3] | `results/r4_C1/verdict.json` | `fresh > RELLIS-3D > gain` |
| N265 | FIORD: gain (reported only) | -18.6 [-30.2, -0.7] | `results/r4_C1/verdict.json` | `fresh > FIORD > gain` |
| N266 | Ensemble plus C1 against the ensemble (reported only) | 3.2 [0.7, 5.8] | `results/r4_C1/verdict.json` | `practical > plus_c1 > gain` |
| N267 | Ensemble plus MoGe-2 against the ensemble (reported only) | 0.9 [-1.9, 3.7] | `results/r4_C1/verdict.json` | `practical > plus_moge2 > gain` |
| N268 | Ensemble plus C1 against ensemble plus MoGe-2 (reported only) | 2.3 [1.2, 3.4] | `results/r4_C1/verdict.json` | `practical > plus_c1_over_plus_moge2 > gain` |
| N269 | Mark for a candidate added to the ensemble (C2) | 5% | `experiments/R4_final/PROTOCOL.md` | `text "at least 5% better than the ensemble, interval above 0"` |
| N270 | Original photos: gain (reported only) | 10.5 [6.4, 14.3] | `results/r4_C1/verdict.json` | `original_photos_reported_only > macro > gain` |
| N271 | Original photos: gain over the constant (reported only) | 3.1 [-3.0, 8.4] | `results/r4_C1/verdict.json` | `original_photos_reported_only > over_shift > gain` |
| N272 | Correlation of size errors with the ensemble's: C1, MoGe-2 | .75, .77 | `results/r4_C1/corr.json` | `pooled > corr_c1_ens ; pooled > corr_moge2_ens` |
| N273 | Audit, seven benchmarks: slope between averages; slope inside | .40; .11 | `results/r4_C1/audit.json` | `bench > family_average > slope ; bench > within_family > slope` |
| N274 | Audit, seven benchmarks: size error of MoGe-2; full correction; averages only; the rest only | .141; .124; .126; .142 | `results/r4_C1/audit.json` | `bench > error > moge2 ; bench > error > full ; bench > error > family_average_only ; bench > error > within_family_only` |
| N275 | Audit, gate sites: slope between averages; slope inside | .76; .48 | `results/r4_C1/audit.json` | `gate > family_average > slope ; gate > within_family > slope` |
| N276 | Audit, gate sites: size error of MoGe-2; full correction; averages only; the rest only | .171; .113; .149; .139 | `results/r4_C1/audit.json` | `gate > error > moge2 ; gate > error > full ; gate > error > family_average_only ; gate > error > within_family_only` |
| N277 | Audit: average correction applied, ETH3D and KITTI | -.04, .09 | `results/r4_C1/audit.json` | `bench > sets > ETH3D > applied_mean ; bench > sets > KITTI > applied_mean` |
| N293 | Audit: slope inside a set, lowest (HAMMER) and highest (DIODE) | -.03, .30 | `results/r4_C1/audit.json` | `bench > sets > HAMMER > slope ; bench > sets > DIODE > slope` |
| N278 | Reading NOT allowed by the protocol, every photo as its own site: gain over the two constants | 2.7 [0.8, 4.6]; 2.1 [0.1, 4.0] | `reports/figures/c1_sets.json` | `other_readings > every photo as its own site > over_constant ; other_readings > every photo as its own site > over_refitted_constant` |
| N279 | Reading NOT allowed by the protocol, HAMMER left out: gain over the two constants | 7.1 [1.3, 12.3]; 6.7 [0.7, 12.1] | `reports/figures/c1_sets.json` | `other_readings > without HAMMER > over_constant ; other_readings > without HAMMER > over_refitted_constant` |
| N280 | Reading NOT allowed by the protocol: constants for which the interval stays above 0. Scanned by a checker, repeated with `code/c1_score.py` | below .03, above .11 | `results/r4_C1/runs` | `by hand` |
| N281 | Recount by a checker with its own code (its script is not in the repository): gain over MoGe-2; over the constant | 11.1 [7.3, 14.8]; 3.8 [-1.1, 8.2] | `results/r4_C1/runs` | `by hand` |
| N282 | Combinations tried by the same checker; passes with both constants; with the first one only | 2,304; 0; 29 | `results/r4_C1/runs` | `by hand` |
| N283 | Input shape of KITTI, DDAD and HAMMER, share of training samples | 1.4% | `experiments/R4_final/PROTOCOL.md` | `text "KITTI, DDAD and HAMMER use an input shape that is only 1.4% of the training samples"` |
| N284 | Gate sites: share of the worst views left out, three families | 7 to 11% | `experiments/R4_final/PROTOCOL.md` | `text "The gate sites leave out the views where MoGe-2 is worst (7 to 11% in three families)"` |
| N285 | Images per step, ours and published; tokens per image, ours and published | 96, 192; 1,200, 3,150 to 3,600 | `experiments/R4_final/PROTOCOL.md` | `text "effective batch 96, not 192; 1,200 tokens, not 3,150 to 3,600"` |
| N294 | Learning rate of the winning setting over the published one (4.5e-6 / 1.12e-6; the published one as read in `context/driver/R3_directive.md`) | 4 | `experiments/R4_final/PROTOCOL.md` | `by hand` |
| N286 | Resampling draws for C1 | 10,000 | `code/c1_score.py` | `text "N = 10000"` |
| N287 | Photos of the check that was not run (60 + 60) | 120 | not in the repository | `by hand` |
| N295 | (No longer in the report; the full hashes are there since 14:01.) Characters recorded of each checkpoint's SHA-256. Printed by the copy job between 11:24 and 11:43 on 2026-12-23, the same on both disks; the printout is in the lead's session log | 16 | not in the repository | `by hand` |
| N297 | Recheck of C1 from its trained files, 60 benchmark photos: largest difference of MoGe-2's own error; of the size corrections | .0004; .0000 | `results/r4_C1/recount/chk_c1_summary.json` | `bench_e_old_largest ; bench_same_path_largest` |
| N298 | The same, 60 gate photos: largest difference | .002 | `results/r4_C1/recount/chk_c1_summary.json` | `gate_largest` |
| N299 | The same with 32-bit computing: largest difference of one photo; of the mean | .010; .0001 | `results/r4_C1/recount/chk_c1_summary.json` | `bench_32bit_largest ; bench_32bit_mean_change` |
| N300 | Training, stopping and gate views compared by file content; shared files | 38530; 0 | `results/r4_C1/recount/chk_c1_summary.json` | `views ; shared_files` |
| N301 | Final Slurm seconds of C1's five trainings and three scoring jobs | 60379; 3609 | `results/r4_C1/recount/chk_c1_summary.json` | `training_seconds ; scoring_seconds` |
| N288 | ETH3D photos in the published results, locked scenes included (373 + 81) | 454 | `results/r4_C1/runs/b0/panel/ETH3D.jsonl` | `by hand` |

## Cheap idea tests, round 3 (section 7)

Label: **REGISTERED, EXPOSED**, screening. Judging half unless stated

| Id | Number | Value | File | Key |
|---|---|---|---|---|
| N115 | Ideas written down; tested; rejected; inconclusive; invalid; dropped | 51; 33; 26; 5; 1; 1 | `CURRENT_STATE.md` | `text "33 of 51 tested, 26 killed, 5 inconclusive, 1 invalid, 1 dropped after surviving"` |
| N116 | Not tested in round 3; taken up later; never tested (51 - 33; driver-3 and driver-13; the rest) | 18; 2; 16 | `experiments/R3_explore/ideas_agents.json` | `by hand` |
| N117 | Looks at the judging half | 279 | `experiments/R3_explore/judge_log.jsonl` | `lines` |
| N118 | of these, checks by a second AI agent (notes that start with "check") | 147 | `experiments/R3_explore/judge_log.jsonl` | `by hand` |
| N119 | shared-bias-1, error-model-1 | 0.75 [0.2, 1.2] | `experiments/R3_explore/judge_log.jsonl` | `line 14 > macro > gain_pct ; line 14 > macro > ci` |
| N120 | shared-bias-1: sites | 908 | `experiments/R3_explore/judge_log.jsonl` | `line 14 > macro > scenes` |
| N121 | other-fields-3 | 0.7 [-0.4, 1.7] | `experiments/R3_explore/judge_log.jsonl` | `line 17 > macro > gain_pct ; line 17 > macro > ci` |
| N122 | error-model-2 | 0.6 [-3.0, 3.6] | `experiments/R3_explore/judge_log.jsonl` | `line 165 > macro > gain_pct ; line 165 > macro > ci` |
| N123 | error-model-2: sites | 928 | `experiments/R3_explore/judge_log.jsonl` | `line 165 > macro > scenes` |
| N124 | contrarian-1 | -1.1 [-6.4, 3.2] | `experiments/R3_explore/judge_log.jsonl` | `line 169 > macro > gain_pct ; line 169 > macro > ci` |
| N125 | driver-16 | -2.7 [-8.7, 1.5] | `experiments/R3_explore/judge_log.jsonl` | `line 173 > macro > gain_pct ; line 173 > macro > ci` |
| N126 | weak-supervision-3, six unseen sets, computed by the checker (**EXPLORATORY**) | -5.8 [-20.8, 5.1] | `experiments/R3_explore/judge_log.jsonl` | `line 178 > macro > gain_pct ; line 178 > macro > ci` |
| N127 | weak-supervision-3: sites | 904 | `experiments/R3_explore/judge_log.jsonl` | `line 178 > macro > scenes` |
| N128 | camera-2 | -14.9 [-18.9, -10.9] | `experiments/R3_explore/judge_log.jsonl` | `line 120 > macro > gain_pct ; line 120 > macro > ci` |
| N129 | camera-2: sites | 24 | `experiments/R3_explore/judge_log.jsonl` | `line 120 > macro > scenes` |
| N130 | driver-11, MetricAnything | -0.1 [-7.8, 5.0] | `experiments/R3_explore/judge_log.jsonl` | `line 121 > macro > gain_pct ; line 121 > macro > ci` |
| N131 | camera-3 | 1.7 [1.1, 2.3] | `experiments/R3_explore/judge_log.jsonl` | `line 144 > macro > gain_pct ; line 144 > macro > ci` |
| N132 | driver-5, partial against full correction, **known camera** (the report turns the sign round) | -1.4 [-2.5, -0.3] | `experiments/R3_explore/judge_log.jsonl` | `line 146 > macro > gain_pct ; line 146 > macro > ci` |
| N133 | driver-5, as the report writes it, **known camera** | 1.4 [0.3, 2.5] | `experiments/R3_explore/RESULTS.md` | `text "full correction is better by 1.4% [0.3, 2.5]"` |
| N212 | driver-5 over the ensemble without focal length, **known camera** | 11.8 [7.5, 16.4] | `experiments/R3_explore/focal-gain/CHECK.md` | `text "+11.8% [7.5, 16.4] over frozen"` |
| N134 | camera-1, ceiling | 4.8 [-0.6, 9.6] | `experiments/R3_explore/RESULTS.md` | `text "4.8% [-0.6, 9.6], bar 5%"` |
| N135 | camera-1: sites (4 ETH3D and 10 ARKit) | 14 | `experiments/R3_explore/judge_log.jsonl` | `line 37 > macro > scenes` |
| N136 | error-model-4 | -1.9 [-4.3, 0.7] | `experiments/R3_explore/judge_log.jsonl` | `line 78 > macro > gain_pct ; line 78 > macro > ci` |
| N137 | error-model-3: cases covered, in % | 90.6 | `experiments/R3_explore/intervals/result.json` | `judge > cov_hier > value` |
| N138 | error-model-3: wider than a constant width, in % | 8 | `experiments/R3_explore/RESULTS.md` | `text "coverage 90.6% passes; width 8% worse than a constant width"` |
| N139 | test-time-1: scenes in the tuning half | 26 | `experiments/R3_explore/shift-crossing/result.json` | `dev > scenes` |
| N140 | test-time-1: focal error, limit | .049, .04 | `experiments/R3_explore/RESULTS.md` | `text "focal error .049 with truth as reference, limit .04"` |
| N141 | physics-1, the checker's corrected version | -8.1 [-14.9, -1.8] | `experiments/R3_explore/judge_log.jsonl` | `line 159 > macro > gain_pct ; line 159 > macro > ci` |
| N213 | physics-1, first version | -3.3 [-6.5, -1.0] | `experiments/R3_explore/shape-only/CHECK.md` | `text "-3.3% [-6.5, -1.0]"` |
| N142 | physics-2 | -2.5 [-3.6, -1.5] | `experiments/R3_explore/judge_log.jsonl` | `line 191 > macro > gain_pct ; line 191 > macro > ci` |
| N143 | other-fields-4, **known camera** | -0.1 [-2.0, 1.7] | `experiments/R3_explore/judge_log.jsonl` | `line 188 > macro > gain_pct ; line 188 > macro > ci` |
| N144 | driver-15, gain in raw AbsRel, the checker's corrected form | 0.5 [-1.9, 3.4] | `experiments/R3_explore/judge_log.jsonl` | `line 132 > macro > gain_pct ; line 132 > macro > ci` |
| N214 | driver-15, gain in raw AbsRel, first form | -9.3 [-34.2, 8.4] | `experiments/R3_explore/per-pixel-size/RESULT.md` | `text "-9.3 [-34.2, 8.4]"` |
| N145 | architecture-2, MoGe-2 | -12.3 [-19.6, -5.4] | `experiments/R3_explore/normal-head/result.json` | `main > three_families > gain` |
| N146 | shared-bias-3 | -23.5 [-29.7, -17.9] | `experiments/R3_explore/gpu-sweep/result.json` | `shared-bias-3 > ENSEMBLE > average > gain` |
| N147 | driver-9 | -8.7 [-18.6, 0.1] | `experiments/R3_explore/gpu-sweep/result.json` | `driver-9 > ENSEMBLE > chosen > gain` |
| N215 | driver-9, all 50 scenes (**EXPLORATORY**) | 6.7 [-4.4, 16.6] | `experiments/R3_explore/gpu-sweep/CHECK_A.md` | `text "6.7 [-4.4, 16.6]"` |
| N148 | driver-10 | 0.7 [-0.7, 2.1] | `experiments/R3_explore/gpu-sweep/result.json` | `driver-10 > ENSEMBLE > gain` |
| N149 | driver-12 | -18.0 [-43.4, 10.2] | `experiments/R3_explore/gpu-sweep/result.json` | `driver-12 > result > gain` |
| N216 | driver-12 without the scene `playground` (**EXPLORATORY**) | 1.3 [-7.7, 11.3] | `experiments/R3_explore/gpu-sweep/CHECK_A.md` | `text "Without it: 1.3 [-7.7, 11.3]"` |
| N150 | error-model-5, MoGe-2 | -1.1 [-7.2, 5.1] | `experiments/R3_explore/gpu-sweep/result.json` | `error-model-5 > moge2 > result > gain` |
| N151 | error-model-5, MetricAnything | -8.9 [-13.1, -5.3] | `experiments/R3_explore/gpu-sweep/result.json` | `error-model-5 > metricanything_pointmap > result > gain` |
| N152 | test-time-3, MoGe-2, **known camera**, against a constant correction | -4.2 [-6.5, -1.8] | `experiments/R3_explore/gpu-sweep/result.json` | `test-time-3 > moge2 > V > gain` |
| N153 | test-time-3, UniDepthV2, **known camera**, against a constant correction | -6.2 [-9.2, -2.4] | `experiments/R3_explore/gpu-sweep/result.json` | `test-time-3 > unidepth_v2 > V > gain` |
| N154 | driver-9 on the tuning half (**EXPLORATORY**) | 17.0 [4.5, 27.0] | `experiments/R3_explore/gpu-sweep/RESULT.md` | `text "+17.0% [4.5, 27.0]"` |
| N155 | contrarian-3 | 1.4 [-15.0, 11.1] | `experiments/R3_explore/judge_log.jsonl` | `line 12 > macro > gain_pct ; line 12 > macro > ci` |
| N156 | architecture-1, ceiling over MoGe-2, uses the true focal length | 19.9 [7.9, 30.3] | `experiments/R3_explore/RESULTS.md` | `text "true-focal ceiling 19.9% [7.9, 30.3] over MoGe-2"` |
| N157 | weak-supervision-1, **known camera**: label spread, limit | .0796, .08 | `experiments/R3_explore/RESULTS.md` | `text "label sd .0796 against .08"` |
| N217 | weak-supervision-1: margin of the pass | .0004 | `experiments/R3_explore/rangefinder/CHECK.md` | `text "The pass has a margin of .0004"` |
| N158 | distillation-2, half the focal error removed, ceiling | 10.3 [6.8, 13.7] | `experiments/R3_explore/judge_log.jsonl` | `line 37 > macro > gain_pct ; line 37 > macro > ci` |
| N218 | distillation-2 once a constant shift is removed (**EXPLORATORY**) | 5.7 [3.3, 8.5] | `experiments/R3_explore/privileged-focal/CHECK.md` | `text "rho = .5 gives 5.7% [3.3, 8.5] on judge"` |
| N159 | distillation-2: sites | 14 | `experiments/R3_explore/judge_log.jsonl` | `line 37 > macro > scenes` |

## Older failures (section 7.4)

Label: From earlier campaigns. Not repeated

| Id | Number | Value | File | Key |
|---|---|---|---|---|
| N160 | Global-local exchange | 5.7% | `FAILED_HYPOTHESES.md` | `text "5.7% worse than plain fine-tuning"` |
| N161 | Combined dense prediction against a retrained size head, SUN data | -33.2 [-60.1, -12.0] | `FAILED_HYPOTHESES.md` | `text "SUN -33.2% [-60.1, -12.0] vs retrained scale head"` |

## Separate exploration track (section 7.5)

Label: Counts only, at 13:00 on 2026-12-23

| Id | Number | Value | File | Key |
|---|---|---|---|---|
| N291 | Ideas written down | 65 | `context/driver/X6_ideas.md` | `text "65 proposed (63 + 2)"` |
| N292 | Ideas tested; rejected; left open. Ledger lines X1.K5, X1.K6 and X1.K7 | 3; 2; 1 | `EXPERIMENT_LEDGER.jsonl` | `by hand` |

## What limits progress (section 8)

Label: **EXPLORATORY**

| Id | Number | Value | File | Key |
|---|---|---|---|---|
| N162 | Gain with one number fitted on the scored data, unknown camera: subtracting a smaller model | 0.4% | `experiments/R3_explore/capacity/CHECK.md` | `text "\| one k (.06) \| 0.4% \|"` |
| N163 | The same, unknown camera: undoing the pull to a typical distance | 2.9 to 3.0% | `experiments/R3_explore/deshrink/CHECK.md` | `text "reach only +3.0 (dev) and +2.9 (judge)"` |
| N164 | Gain with four numbers (one per model) fitted on the scored data, over plain full correction, **known camera** | 3.7 [-1.2, 8.1] | `experiments/R3_explore/focal-gain/CHECK.md` | `text "gains only 3.7% [-1.2, 8.1] over g=1"` |
| N165 | Model weights fitted with truth from the same data set | 11.4 [6.0, 16.4] | `experiments/R3_explore/local-weights/CHECK.md` | `text "+11.4 [+6.0, +16.4]"` |
| N166 | Focal error must fall by at least | 25% | `experiments/R3_explore/RESULTS.md` | `text "by less than 25%"` |

## Sites needed (section 10)

Label: Power calculation. No label

| Id | Number | Value | File | Key |
|---|---|---|---|---|
| N167 | Sites for a 5% gain, assumed spread .15 and .40 | 71, 502 | `experiments/R4_final/power.json` | `assumed paired sd 0.15 > sites_for_5pct ; assumed paired sd 0.4 > sites_for_5pct` |
| N168 | The same with the spread measured on RELLIS-3D (UniK3D) and ZEDD (UniK3D) | 300, 2,983 | `experiments/R4_final/power.json` | `rellis: ensemble vs UniK3D > sites_for_5pct ; zedd: ensemble vs UniK3D > sites_for_5pct` |
| N169 | Crops in RealX3D and Holo360D | 50, 52 | `experiments/R4_final/PROTOCOL.md` | `text "50 and 52 crops"` |

## Known faults and departures from the plan (section 10)

Label: Found by the checkers or written in the protocol

| Id | Number | Value | File | Key |
|---|---|---|---|---|
| N219 | Map reader half a cell off: Argoverse, ETH3D, in ln units | .014 to .016; .005 | `experiments/R3_explore/relief/CHECK.md` | `text "every model comes out +.014 to +.016 too far on Argoverse, +.005 on ETH3D"` |
| N220 | architecture-1 ceiling from the full-size maps | 29.0 [18.6, 38.7] | `experiments/R3_explore/relief/CHECK.md` | `text "the judge ceiling gain is 29.0% [18.6, 38.7]"` |
| N221 | First ARKit frames placed by reconstruction | 30 of 391 | `experiments/R2/PROTOCOL.md` | `text "SfM registered only 30 of 391 frames"` |
| N222 | Seconds between commits `1955010` and `ee973a9` (Git times 23:45:56 and 23:46:09) | 13 | `experiments/R2/PROTOCOL.md` | `by hand` |

## Data (section 5)

Label: Counts

| Id | Number | Value | File | Key |
|---|---|---|---|---|
| N170 | Locked ETH3D images removed | 81 | `experiments/R1/R1_0_RESULT.md` | `text "81 images from locked ETH3D scenes dropped"` |

## Compute and storage (section 12)

Label: Read from the cluster on 2026-12-23. The two C1 rows (N181 and the one after it) are worked out from file times

| Id | Number | Value | File | Key |
|---|---|---|---|---|
| N171 | Setup checks: jobs; GPU hours | 23; 0.88 | `reports/compute_jobs.csv` | `text "Model parity and benchmark runs,23,4,0.88"` |
| N172 | Fresh-data test: jobs; GPU hours | 9; 0.73 | `reports/compute_jobs.csv` | `text "Gate 1 (fresh data),9,0,0.73"` |
| N173 | Multi-view labels: jobs; GPU hours | 49; 2.35 | `reports/compute_jobs.csv` | `text "Gate 2 (multi-view labels),49,8,2.35"` |
| N174 | Small size branch: jobs; GPU hours | 14; 4.26 | `reports/compute_jobs.csv` | `text "Block D (small training control),14,0,4.26"` |
| N175 | Image-change ideas: jobs; GPU hours | 6; 3.09 | `reports/compute_jobs.csv` | `text "Round 3 image-change sweep,6,0,3.09"` |
| N176 | Narrow-lens check: jobs; GPU hours | 10; 1.11 | `reports/compute_jobs.csv` | `text "Narrow-lens check,10,5,1.11"` |
| N177 | Three size sources: jobs; GPU hours | 62; 9.48 | `reports/compute_jobs.csv` | `text "Block B: three scale sources,62,16,9.48"` |
| N178 | C1 data and tests: jobs; GPU hours | 113; 2.95 | `reports/compute_jobs.csv` | `text "checks and tests",113,21,2.95"` |
| N179 | Shell tests: jobs; GPU hours | 2; 0.00 | `reports/compute_jobs.csv` | `text "Shell tests,2,1,0.00"` |
| N180 | Total without C1 training; failed or cancelled: jobs; GPU hours | 288; 24.86; 55 | `reports/compute_jobs.csv` | `text "Total without C1 training,288,55,24.86"` |
| N181 | C1 training: jobs; GPU hours. Final Slurm time, read at 13:57 on 2026-12-23: 12,415 + 12,499 + 12,197 + 11,661 + 11,607 s. Equal to the first estimate from file times | 5; 16.77 | `reports/compute_jobs.csv` | `text "final Slurm time 60379 s)",5,0,16.77"` |
| N289 | C1 scoring: jobs; GPU hours. Final Slurm time: 1,203 + 1,190 + 1,216 s | 3; 1.00 | `reports/compute_jobs.csv` | `text "final Slurm time 3609 s)",3,0,1.00"` |
| N290 | Total with C1: jobs; GPU hours | 296; 42.63 | `reports/compute_jobs.csv` | `text "Total with C1,296,55,42.63"` |
| N182 | Shared storage, GB used of quota | 47.6 of 100 | `reports/storage.csv` | `text "shared project storage,47.6,100"` |
| N183 | Training views on one node, GB | 33 | `reports/storage.csv` | `text "training views),33"` |

## Numbers used only in the paper draft (`PAPER_DRAFT.md`)

Label: **EXPLORATORY**, on photos seen before; N304 stands in the side file of the registered Gate 1. The files named here are the stored outputs of `code/paper_numbers.py`, `code/driver_x8/x8_odds.py` and `code/driver_x8/x8_recount.py`; N331 stands in the result file of K50.

| Id | Number | Value | File | Key |
|---|---|---|---|---|
| N302 | Average of five models over MetricAnything, seven sets, photos equal: gain and interval (computed later) | 15.6 [9.6, 20.3] | `code/driver_x8/x8_recount.out.txt` | `text "15.6 [9.6, 20.3]"` |
| N303 | Average of five models over Depth Pro 2 H, seven sets, photos equal: gain and interval (computed later) | 12.8 [2.9, 22.7] | `code/driver_x8/x8_recount.out.txt` | `text "12.8 [2.9, 22.7]"` |
| N304 | Gate 1 gain of the average of four without ZEDD | 19.3 [2.8, 36.2] | `experiments/R2/gate1_side.json` | `5 without ZEDD > arms > ensemble/U > ALL abs_e > gain` |
| N305 | Common origin: points per standard deviation of the label, line table fixed first, known camera; the second value is the one of the draft | -6.1 [-7.1, -4.9]; -4.2 [-5.6, -2.3] | `experiments/X6_claim1/LINES_RESULT.md` | `text "\| Lines as in LINES_SPEC \| -6.1 [-7.1, -4.9] \| -4.2 [-5.6, -2.3] \|"` |
| N306 | One size shared over the views of a scene, ten ETH3D scenes: gain | 23.8 [12.4, 35.8] | `experiments/R2/gate2_eth3d.json` | `table > L2 > ALL abs_e > gain` |
| N307 | Correlation of errors, models of different lines, unknown camera: encoder of the same family (pairs), of another family (pairs) | .44 (12), .47 (11) | `code/paper_numbers.out.txt` | `text "same encoder family .44 over 12 pairs, different .47 over 11 pairs"` |
| N308 | Cut below the pooled error for c = 0, .15, .25, .50 | 29.29%, 24.17%, 20.94%, 13.40% | `code/paper_numbers.out.txt` | `text "cut for c = 0, .15, .25, .50: 29.29%, 24.17%, 20.94%, 13.40%"` |
| N309 | Example of section 3.3: c, cut, pooled error, average, line a, line b, average against line b | .90, 2.4%, .117, .114, .132, .099, -15.3% | `code/paper_numbers.out.txt` | `text "c .90, cut 2.4%, pooled error .117, average .114, line a alone .132, line b alone .099, average against line b alone -15.3%"` |
| N310 | Conditions without ruler correction on the ten exposed sets, unknown camera: average better than the better line | 1 of 10 | `code/paper_numbers.out.txt` | `text "Average better than the better line on 1 of 10. hold: NYUv2, iBims-1, DDAD, ZEDD. refuted: KITTI, RELLIS-3D. open: ETH3D, DIODE, HAMMER, FIORD"` |
| N311 | Odds at a ruler bound of .02, 75 truck places in 55 cells: both hold, refuted somewhere, at least one holds | .18, .53, .69 | `code/driver_x8/x8_odds.out.txt` | `text "tau 0.020 trucks [0.34 0.5 0.16] foot [0.53 0.06 0.41] \| both hold 0.18 \| one holds, other open 0.22 \| one holds, other refuted 0.29 \| nothing holds, none refuted 0.07 \| nothing holds, some refuted 0.25 \| refuted somewhere 0.53 \| at least one holds 0.69"` |
| N312 | The same at a ruler bound of .025 | .09, .53, .58 | `code/driver_x8/x8_odds.out.txt` | `text "tau 0.025 trucks [0.2 0.5 0.3] foot [0.48 0.06 0.45] \| both hold 0.09 \| one holds, other open 0.24 \| one holds, other refuted 0.25 \| nothing holds, none refuted 0.14 \| nothing holds, some refuted 0.28 \| refuted somewhere 0.53 \| at least one holds 0.58"` |
| N313 | Average of four over MetricAnything plus the constant .0265, photos of Gate 1, unknown camera | 15.6 [3.7, 26.5] | `code/paper_numbers.out.txt` | `text "average over MetricAnything plus the constant .0265: 15.6 [3.7, 26.5]"` |
| N314 | Average of four over MetricAnything, true camera for both | 22.7 [17.3, 28.5] | `code/paper_numbers.out.txt` | `text "true camera, average over metricanything_pointmap: 22.7 [17.3, 28.5]"` |
| N315 | Average of four over UniDepthV2-L and over UniK3D-L, true camera for both | -26.7 [-39.4, -16.7]; -3.8 [-16.3, 7.0] | `code/paper_numbers.out.txt` | `text "true camera, average over unik3d: -3.8 [-16.3, 7.0]; without RELLIS-3D 22.7 [7.2, 36.7] true camera, average over unidepth_v2: -26.7 [-39.4, -16.7]; without RELLIS-3D 11.5 [-0.7, 20.9]"` |
| N316 | MetricAnything alone in the counting of Table 3 | .112 | `code/paper_numbers.out.txt` | `text "metricanything_pointmap alone .112"` |
| N317 | Root mean square error, mean over the ten exposed sets: MoGe line, Uni line, average | .145, .163, .131 | `code/paper_numbers.out.txt` | `text "MoGe line .145, Uni line .163, average .131."` |
| N318 | UniK3D-L over MoGe-2, true camera, photos of Gate 1; without RELLIS-3D | 23.7 [12.8, 35.0]; -17.2 [-46.1, 11.0] | `code/paper_numbers.out.txt` | `text "true camera 23.7 [12.8, 35.0]; true camera without RELLIS-3D -17.2 [-46.1, 11.0]"` |
| N319 | UniDepthV2-L over MoGe-2, true camera, photos of Gate 1; without RELLIS-3D | 37.5 [27.8, 46.5]; -2.4 [-28.5, 21.2] | `code/paper_numbers.out.txt` | `text "true camera 37.5 [27.8, 46.5]; true camera without RELLIS-3D -2.4 [-28.5, 21.2]"` |
| N320 | First count of lines (three lines), unknown camera: gain of the second and of the third line | 17.6 [14.7, 20.7]; 9.5 [7.2, 12.1] | `experiments/X6_claim1/LINES_RESULT.md` | `text "\| U, 2nd \| 17.6 [14.7, 20.7] \| 18.3 [15.7, 21.2] \| 12.5 [9.7, 15.1] \| 13.5 [10.9, 15.9] \| \| U, 3rd \| 9.5 [7.2, 12.1] \|"` |
| N321 | Two lines on NYUv2, unknown camera: averages, c_place, rank correlation, c, cut against pooled error, better line, MoGe line, Uni line | -.003, +.076, .77 [.69, .84], .74 [.63, .82], .40 [.24, .52], 16.4 [12.8, 21.3], -8.2 [-18.4, 1.5], -8.2 [-18.4, 1.5], 29.4 [24.3, 34.7] | `code/paper_numbers.out.txt` | `text "NYUv2 (157) \| -.003 \| +.076 \| .77 [.69, .84] \| .74 [.63, .82] \| .40 [.24, .52] \| 16.4 [12.8, 21.3] \| -8.2 [-18.4, 1.5] \| -8.2 [-18.4, 1.5] \| 29.4 [24.3, 34.7] \| hold"` |
| N322 | Two lines on KITTI, unknown camera: averages, c_place, rank correlation, c, cut against pooled error, better line, MoGe line, Uni line | -.128, +.047, .69 [.31, .81], .58 [.28, .78], -.32 [-.71, -.05], 41.6 [31.0, 61.9], -3.3 [-52.8, 46.3], 55.0 [48.3, 69.0], -3.3 [-52.8, 46.3] | `code/paper_numbers.out.txt` | `text "KITTI (28) \| -.128 \| +.047 \| .69 [.31, .81] \| .58 [.28, .78] \| -.32 [-.71, -.05] \| 41.6 [31.0, 61.9] \| -3.3 [-52.8, 46.3] \| 55.0 [48.3, 69.0] \| -3.3 [-52.8, 46.3] \| refuted"` |
| N323 | Two lines on ETH3D, unknown camera: averages, c_place, rank correlation, c, cut against pooled error, better line, MoGe line, Uni line | -.004, +.105, .20 [-.49, .68], .03 [-.69, .80], .09 [-.49, .67], 26.3 [8.7, 49.4], -16.8 [-91.3, 18.4], -16.8 [-91.3, 18.4], 41.8 [24.1, 60.7] | `code/paper_numbers.out.txt` | `text "ETH3D (10) \| -.004 \| +.105 \| .20 [-.49, .68] \| .03 [-.69, .80] \| .09 [-.49, .67] \| 26.3 [8.7, 49.4] \| -16.8 [-91.3, 18.4] \| -16.8 [-91.3, 18.4] \| 41.8 [24.1, 60.7] \| open"` |
| N324 | Two lines on iBims-1, unknown camera: averages, c_place, rank correlation, c, cut against pooled error, better line, MoGe line, Uni line | -.058, -.007, .73 [.46, .82], .62 [.47, .74], .69 [.45, .81], 7.9 [5.0, 15.0], -27.6 [-38.1, -15.4], 24.3 [20.5, 32.6], -27.6 [-38.1, -15.4] | `code/paper_numbers.out.txt` | `text "iBims-1 (100) \| -.058 \| -.007 \| .73 [.46, .82] \| .62 [.47, .74] \| .69 [.45, .81] \| 7.9 [5.0, 15.0] \| -27.6 [-38.1, -15.4] \| 24.3 [20.5, 32.6] \| -27.6 [-38.1, -15.4] \| hold"` |
| N325 | Two lines on DDAD, unknown camera: averages, c_place, rank correlation, c, cut against pooled error, better line, MoGe line, Uni line | -.024, -.045, .49 [.30, .63], .46 [.19, .67], .61 [.47, .72], 10.2 [7.2, 14.3], -8.5 [-26.6, 6.5], -8.5 [-26.6, 6.6], 21.7 [13.0, 28.3] | `code/paper_numbers.out.txt` | `text "DDAD (50) \| -.024 \| -.045 \| .49 [.30, .63] \| .46 [.19, .67] \| .61 [.47, .72] \| 10.2 [7.2, 14.3] \| -8.5 [-26.6, 6.5] \| -8.5 [-26.6, 6.6] \| 21.7 [13.0, 28.3] \| hold"` |
| N326 | Two lines on DIODE, unknown camera: averages, c_place, rank correlation, c, cut against pooled error, better line, MoGe line, Uni line | -.113, -.041, .14 [-.20, .46], .17 [-.32, .58], .30 [-.12, .69], 19.5 [8.1, 33.7], 13.1 [-7.4, 27.6], 13.1 [-7.4, 29.4], 24.6 [5.7, 41.2] | `code/paper_numbers.out.txt` | `text "DIODE (20) \| -.113 \| -.041 \| .14 [-.20, .46] \| .17 [-.32, .58] \| .30 [-.12, .69] \| 19.5 [8.1, 33.7] \| 13.1 [-7.4, 27.6] \| 13.1 [-7.4, 29.4] \| 24.6 [5.7, 41.2] \| open"` |
| N327 | Two lines on HAMMER, unknown camera: averages, c_place, rank correlation, c, cut against pooled error, better line, MoGe line, Uni line | +.051, +.228, .77 [.12, .94], .75 [-.12, 1.00], .60 [-.35, .88], 10.5 [3.0, 43.2], -16.2 [-50.7, 17.7], -16.2 [-50.7, 17.7], 24.5 [13.9, 54.4] | `code/paper_numbers.out.txt` | `text "HAMMER (7) \| +.051 \| +.228 \| .77 [.12, .94] \| .75 [-.12, 1.00] \| .60 [-.35, .88] \| 10.5 [3.0, 43.2] \| -16.2 [-50.7, 17.7] \| -16.2 [-50.7, 17.7] \| 24.5 [13.9, 54.4] \| open"` |
| N328 | Two lines on ZEDD, unknown camera: averages, c_place, rank correlation, c, cut against pooled error, better line, MoGe line, Uni line | -.295, -.016, .71 [.56, .86], .81 [.63, .90], .55 [.36, .72], 12.1 [7.3, 17.5], -2.0 [-28.9, 13.4], 21.5 [6.1, 31.2], -2.0 [-28.9, 18.7] | `code/paper_numbers.out.txt` | `text "ZEDD (46) \| -.295 \| -.016 \| .71 [.56, .86] \| .81 [.63, .90] \| .55 [.36, .72] \| 12.1 [7.3, 17.5] \| -2.0 [-28.9, 13.4] \| 21.5 [6.1, 31.2] \| -2.0 [-28.9, 18.7] \| hold"` |
| N329 | Two lines on RELLIS-3D, unknown camera: averages, c_place, rank correlation, c, cut against pooled error, better line, MoGe line, Uni line | -.036, +.151, .35 [-.15, .84], .46 [-.11, .87], -.24 [-.47, -.04], 38.2 [30.6, 48.3], -25.2 [-101.7, 18.6], -25.2 [-101.7, 18.6], 53.4 [48.4, 59.9] | `code/paper_numbers.out.txt` | `text "RELLIS-3D (20) \| -.036 \| +.151 \| .35 [-.15, .84] \| .46 [-.11, .87] \| -.24 [-.47, -.04] \| 38.2 [30.6, 48.3] \| -25.2 [-101.7, 18.6] \| -25.2 [-101.7, 18.6] \| 53.4 [48.4, 59.9] \| refuted"` |
| N330 | Two lines on FIORD, unknown camera: averages, c_place, rank correlation, c, cut against pooled error, better line, MoGe line, Uni line | -.079, -.082, .41 [-.85, .98], .40 [-1.00, 1.00], .60 [-.51, .73], 10.5 [7.0, 50.5], -31.5 [-68.0, 41.6], -31.5 [-63.5, 48.3], 27.8 [-29.9, 59.6] | `code/paper_numbers.out.txt` | `text "FIORD (4) \| -.079 \| -.082 \| .41 [-.85, .98] \| .40 [-1.00, 1.00] \| .60 [-.51, .73] \| 10.5 [7.0, 50.5] \| -31.5 [-68.0, 41.6] \| -31.5 [-63.5, 48.3] \| 27.8 [-29.9, 59.6] \| open"` |
| N331 | K50: a small head on SigLIP 2, trained only on sources that no member lists: share of the error of the average of four that it repeats inside sets; photos, places | .63 [.25, .97]; 330, 198 | `results/x8/K50/k50.json` | `all_sets > share > siglip2_B ; all_sets > photos ; all_sets > places` |
