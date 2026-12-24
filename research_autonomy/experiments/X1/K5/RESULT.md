# K5. Can size be learned without the dataset offset? (idea X1.11)

Scored once, 2026-12-23 11:36 to 11:38 EST. Marks: `context/driver/X1_ideas.md`, section 4, K5 (commit 7509483), unchanged. Script `code/x1_offset.py`, md5 `113d7cca...`.

## Verdict
**Not a pass. The first half of the kill mark is met (7 of 7 families without gain; 5 were enough). The second half needs the C1 audit, which does not exist yet.**

- Audit slope at or below .10: **KILL**. Audit slope above .10: BETWEEN. PASS is no longer possible.
- In every fold and for every arm, the penalty choice switched the features off. Arm (b) therefore predicts exactly 0 for every photo. Its gain of 0.0 with an interval of zero width comes from that. It is not a precise measurement of a small effect.
- The features do not just carry nothing: used at any strength on the list, they raised the average error on left-out families. (This was checked after the score, see below.)

## Question
Fit a linear model on frozen MoGe-2 features that predicts the correction each photo needs. Does it carry over to an unseen data set better when every data set's average is taken out first?

e = median ln(predicted depth / true depth) of a photo. Target = -e. p = predicted correction. New error = e + p.

## Data
- **Training views:** 16,455 full views on 2,280 sites with role `train`, seven families. No gate or stop site used. MoGe-2's error is the one stored for C1.
- **Dev half:** 330 photos of the exposed Block B panel, ten families, unknown camera, raw metric scale. Judge half not opened. In no mark.
- **Features:** class token and mean patch token of MoGe-2's last encoder layer, 2,048 numbers.
- **Statistics:** photos equal within a site, sites equal within a family, families equal; 2,000 draws of sites; 95% intervals. The families are fixed, so an interval says nothing about an eighth family.

## Marks
| Mark | Needed | Measured | Met |
|---|---|---|---|
| PASS 1: (b) lowers mean abs(e) | at least 3% | 0.0% | no |
| PASS 2: interval above 0 | yes | [0.0, 0.0] | no |
| PASS 3: (b) beats (a) | by at least 3 points | -0.5 points [-1.1, +0.1] | no |
| KILL 1: held-out families without gain from (b) | at least 5 of 7 | 7 of 7 | **yes** |
| KILL 2: C1 audit, within-family slope on the benchmark sets | at most .10 | not available | **pending** |

## Held-out families (each left out in turn)
Gain = how much mean abs(e) falls, in %. With the features off, (a) and (c) are the same thing: one constant, the mean correction of the other six families (+.010 to +.046).

| Family left out | Sites | Photos | mean abs(e) before | (a) plain = (c) means only = constant | (b) within |
|---|---|---|---|---|---|
| ARKitScenes | 381 | 1,513 | .0789 | +13.2 [+11.3, +15.2] | 0.0 |
| Argoverse 2 | 332 | 1,965 | .0791 | +26.0 [+24.8, +27.2] | 0.0 |
| CARLA | 6 | 1,486 | .1529 | -5.5 [-9.0, -1.6] | 0.0 |
| Hypersim | 175 | 870 | .0425 | -30.1 [-36.7, -23.3] | 0.0 |
| MetricScenes | 648 | 6,386 | .2897 | -2.2 [-3.1, -1.3] | 0.0 |
| PanoInfinigen | 692 | 2,575 | .2689 | -1.2 [-2.1, -0.4] | 0.0 |
| TartanAir | 46 | 1,660 | .2701 | +2.0 [+1.6, +2.4] | 0.0 |
| **All, families equal** | 2,280 | 16,455 | **.1689** | **+0.5 [-0.1, +1.1]** | **0.0** |

## Dev half (all seven families in training; in no mark)
| Family | Sites | Photos | mean abs(e) before | (a) = (c) = constant of +.034 | (b) within |
|---|---|---|---|---|---|
| DDAD | 25 | 50 | .1135 | +3.8 [-4.3, +11.8] | 0.0 |
| DIODE | 10 | 30 | .1796 | +10.7 [+6.6, +14.5] | 0.0 |
| ETH3D | 5 | 20 | .0821 | -21.7 [-40.8, +4.7] | 0.0 |
| FIORD | 2 | 20 | .1005 | +22.3 [+17.5, +24.4] | 0.0 |
| HAMMER | 4 | 24 | .2332 | +4.9 [-3.5, +24.9] | 0.0 |
| KITTI | 14 | 28 | .2089 | +15.3 [+11.9, +19.2] | 0.0 |
| NYUv2 | 55 | 55 | .0631 | +2.8 [-11.7, +15.7] | 0.0 |
| RELLIS-3D | 10 | 30 | .2055 | +16.7 [+14.8, +19.4] | 0.0 |
| ZEDD | 23 | 23 | .4040 | +6.3 [+4.2, +8.6] | 0.0 |
| iBims-1 | 50 | 50 | .1255 | +14.3 [+8.1, +20.4] | 0.0 |
| **All** | 198 | 330 | **.1716** | **+8.8 [+6.2, +11.4]** | **0.0** |

The +8.8% is a plain shift of 3.5% in all depths. It is not learned size. It repeats what Amendment 5 of C1 already says about a constant on the benchmarks.

## Is "features off" real, or a fault?
Every choice fell on the end of the list, so I checked it after the score. The check scored no new arm and cannot change the verdict. It prints the penalty-choice curves that the run computed but did not save (`choice_curves.json`).

Change of mean abs(e) on left-out families against "features off", all seven families, in %:

| Penalty | .01 | 1 | 10 | 100 | 1,000 | 10,000 | 1,000,000 |
|---|---|---|---|---|---|---|---|
| (a) plain | +67.0 | +51.5 | +34.9 | +11.6 | +1.8 | +0.2 | +0.0 |
| (b) within | +57.3 | +42.5 | +26.3 | +7.2 | +0.8 | +0.1 | +0.0 |
| (c) means only | +10.9 | +10.7 | +9.3 | +4.2 | +0.9 | +0.1 | +0.0 |

- For (b), every finite penalty was worse than "features off" in all eight choices (seven folds and the dev fit). The same holds for (a) and (c).
- Taking the offsets out reduced the harm but did not turn it into a gain.
- Separate code gives the same (b) values to six decimals at three penalties.
- e and site match the C1 index for all 16,455 photos. The class tokens reproduce C1's stored ln S (median gap .0002, correlation .99999). The largest gap is .23. All but one of the 216 gaps above .02 are CARLA photos in the widest input shape, a cause already explained in NOTES.md.
- The same script finds a planted size effect in the same kind of features (+32% on the pilot photos).

## Deviations
1. No mark, arm or fit was changed. The reviewer named no blocking point.
2. Changed after the review and before the score (NOTES.md): dev photos now go through C1's photo preparation (700 pixels, JPEG 95); `score` stops on incomplete features; one record per photo is saved. Only the dev half is touched by the first.
3. The reported extra "slope and correlation inside families" is empty (0 by construction), because the features are off. NOTES.md promised it as a help for reading (b); it gives none.
4. The check above was made after the score. It was not planned in NOTES.md.

## What it shows
- A **linear** readout of frozen MoGe-2 features does not give a size correction that carries over to an unseen family, with or without the family averages.
- The seven families need different shifts. One constant helps ARKitScenes and Argoverse 2 and hurts Hypersim and CARLA.

## What it does not show
- It does not show that size cannot be learned with throw-away offsets when the **encoder itself is trained**. That is why the kill mark also asks for the C1 audit.
- It does not say whether a common relation exists *inside* families. In arm (b) the unseen family's average feature shift stays in p (choice 9), and a relation could be hidden by it. This run cannot separate the two.
- MetricScenes photos and video count as one family, and so do PanoInfinigen indoor and nature. An offset between such parts stays inside arm (b).
- If the audit turns this into BETWEEN, that is not support for the idea. With no effect at all, made-up data end as BETWEEN about one time in three.
- CARLA has 6 sites and one seventh of the weight.

## To finish
After C1's own scoring, in `code/ra` on the cluster (V = the project folder). It computes nothing new:

    python x1_offset.py verdict $V/results/x1/K5/result.json <c1 audit json>

The slope is `bench.within_family.slope` from the `panel/` files of the C1 winner, seeds 0, 1 and 2.

## Files
`result.json`, `choice_curves.json`, `NOTES.md` here. On the cluster in `results/x1/K5`: `records.jsonl` (16,785 photos: e and every arm's prediction), `train.npz`, `dev.npz`, `features.json`, `score.log`, `check.log`, `k5_check.py`, `selftest2.log`, pilot files. Slurm: 2100978 (features, 5.5 minutes), 2100960 and 2100965 (pilot reruns, one minute each; the first still ran the old script). The arms are not yet in `EXPERIMENT_LEDGER.jsonl`; that is left to the lead.

## Final verdict, added by the lead 2026-12-23 12:15 EST after C1 was scored
C1's audit (`results/r4_C1/audit.json`, `bench.within_family.slope`) gives **.114**, above the .10 limit. So the second half of the kill mark is not met and the registered verdict is **BETWEEN**. It is close: .114 against .10. This is **not support** for the idea; made-up data with no effect end as BETWEEN about one time in three. X1.11 stays open only because the driver's table, written before C1 was scored, puts it first after "fails against the constant, family averages only".
