# Claim 1, part "score": choices written before any score
Script: `code/x6_score.py`. Rules: `PROTOCOL.md` as of commit 7fba1b9 (D62), sections 2, 3, 4 (last lines), 6 to 9a. **Nothing real has been scored.** It ran only on made-up data on the Mac, never on the cluster. No photo, laser or depth file was opened. **One earlier slip:** I printed the first lines of `groups/wanderland_groups60.json` (two scene names with capture times). Nothing in the script comes from it. All example numbers below are made up.

**Changed since then.** Where this file says something else, the list here and the script count.
- The plan is that of D85 and later. On foot there are 104 listed places, not 105. The levelling of quarter-size groups and the added sentence of section 8 are in.
- **The added sentence** stands once, directly after the result on foot. Only if both sets pass, that is the end of the text, because one sentence holds both results.
- **Seed:** the slot must say 20261223 (section 6). Any other number stops the run.
- **Predictions:** beside the file lies the `hashes.json` of `x6_predict.py join`, with the SHA-256 of `predictions.jsonl`. If it is missing, unfinished or names another hash, the run stops.
- **A value that is not a number** in a reported row is written as "cannot be computed". It can happen to `cut_smallest_c` of the motorway row if the motorway tau is large.
- **Who writes the files:** the photo table comes from `x6_table.py`, the predictions and the slots from `x6_predict.py`, the ruler file from `x6_tau.py`. More slots than in the example below: `table_sha256`, `tau_file`, `tau_sha256`, and for Wanderland `quarter_groups` and `day_blocks`. The usage lines of the scripts name every field.
- Points 8, 9 and 15 below are settled: the motorway row has its own ruler values, wide originals have truth of their own, and `endings_test.py` compares the endings with the script.

**Review.** The review of 2026-12-23 for the new plan found two blocking points. Both are repaired (next section), but **nobody else has checked the repair yet**. The fix from the review for the old plan (stop if places are left out of the table) is still in.

## Repair after the review
No mark, bar or formula changed. Old and new script give the same 4,185 values on six made-up runs, and the same table of made-up worlds.

| Point | Now |
|---|---|
| **Sentences** (sections 1 and 8, changed by D61 and D62) | They use the plan's words. No sentence says that averaging "lowers the error" or "gains x%". One "gains" is left: the name of half 2 (point 16) |
| Both sets pass | "The root mean square error of their average therefore lies only x to y% (Wanderland) and x to y% (TruckScenes) below the pooled error of the two lines, not the 29% expected from unrelated errors with zero mean." |
| One passes, the other is not shown or not judged | Both outcomes in one sentence, then: "The claim needed both sets, so it is not shown." |
| M1 and M2 hold, M3 fails or c is refuted | "the root mean square error of their average still lies x to y% below the pooled error" |
| One passes, the other is refuted | First the refutation. Then, for the passing set only, the same words as in the claim |
| Set not read | "not judged, because 5.1% of its places lacked a prediction", with the real share. No c, mark or cut of that set is computed |
| **Name** (section 6) | The gain of averaging is called "cut", on the screen and in the result file (`cut`, `cut_smallest_c`, `cut_around`; before: `gain`, ...) |
| **New row** (section 9) | `average against each line alone`: 1 - rms((a + b) / 2) / rms(a), and the same with b. Places and draws of the main result |

**Why the new row matters** (made-up example of the review, now in the selftest): MoGe line .0735, Uni line .1325, their average .0963, pooled error .1071. All marks hold and the sentence says "10 to 11% below the pooled error". The new row says: 31% worse than the MoGe line alone, 27% better than the Uni line alone.

## What changed for the new plan
| Plan | Change in the script |
|---|---|
| Lines (section 2) | FoundationGeo and Depth Pro 2 giant never remove a cell, photo or place from the marks. Their own rows use the photos they have |
| 5% rule, cell rule (7) | Look at the four mark models only |
| M3 (7) | Three parts, each with its own lower bound ≥ .15. τ_total is added to and taken from every error before anything is averaged |
| Refutation (7) | "refuted, half 1" (c_place), "refuted, half 2" (c), or "refuted, halves 1 and 2". It counts also when all marks hold |
| Section 8 | Every row has its text, with both cuts and the set averages |
| Cut (6) | Printed twice: from c, and from the smallest value in M3 |
| Section 9 | New: set averages and their gap, cut around the set averages, the average against each line alone, trucks without 40 to 80 m, motorway with its own ruler value, makers' straightened photos |
| Section 9a | New table `size_table`, no mark |
| Head of the plan (D56) | Stops if τ_total is above .025 in a set |
| Places without truth (3) | Must leave the list. The photo table now has a field `truth`; the script stops if a listed place has no photo with truth |

## Points where the plan is unclear
I did not change the plan. The right column is what the code does now.

| # | Point | What the code does |
|---|---|---|
| 1 | **"by __ to __%"** in the claim can mean the two cuts of section 6 or a 95% interval. Row 4 of section 8 has only one blank | The two cuts, in every sentence, in whole percent (so "5 to 5%" can appear). Intervals stand in the numbers |
| 2 | **"A ruler error raises c"** (section 6) is not always true. Averages -.06 and +.02, spread .1, c_place .5: a ruler that adds .02 lowers c from .32 to .29. The true cut is then smaller than both printed cuts | As written |
| 3 | *Settled by the plan (D62).* M1 and M2 can hold while half 1 is refuted | Row 4 is not printed if half 1 is refuted, as section 8 now says |
| 4 | **Section 9a, "photos and cells as in claim 1"** cannot hold if FoundationGeo or a camera run misses something | Photos: one list per model, where it and the four mark models have both runs. Cells: each run drops its own missing cells |
| 5 | **FoundationGeo misses some cells.** The plan does not say how it is then read | On the cells left by the four, minus its own; at least 173 |
| 6 | **Makers' straightened photos** (note D55): not in section 9, and no τ is named | Printed without marks |
| 7 | **Trucks without 40 to 80 m:** no τ is named | τ of the main result |
| 8 | **"Motorway ruler value":** the measured value or its upper bound? The plan has no SLOT for it | Two slots, `motorway_tau_total` and `motorway_tau_place`; no "marks changed" |
| 9 | **Wide originals:** `x6_truth.py` makes no truth for them | The run stops if their lines are missing. Build the truth or take the row out of the plan |
| 10 | **"Above zero"** (9a) is defined for the gains without and with camera | Same rule for the change and for the gain over MoGe-2 plus .0407. No word for average e |
| 11 | **10% of cells:** truth alone, or after cells missing in a mark model are dropped? | After. A place lost this way counts as lost under the 5% rule |
| 12 | **Candidate method in the same run** (section 10): no rule for its score | Not in the script |
| 13 | *Settled by the plan (D62): section 8 names the .025 rule under "No run".* It wants "the reason, one or more" | The script stops at the first reason it finds. The others must be looked up by hand |
| 14 | **"Every row of section 9 ... for both sets"** (8) against "none of its numbers is printed" for a set that is not read | Nothing of section 9 or 9a is made for that set. Only its counts of photos and places are shown |
| 15 | **`reports/PAPER_ENDINGS.md`** holds the paper's own wording for every outcome. The committed version (ac58916) still has the old words; a new version was being written while I worked | The script follows the plan. I only skimmed the new endings: compare both once more before they are frozen |
| 16 | **Half 2 is still called "averaging therefore gains less"** in section 1, though section 6 wants "cut" | The name of half 2 is printed as in section 1, only when half 2 is refuted |

## Formulas
a, b = errors of the MoGe and Uni line at a place. Means run over places, each place counts once. Example: τ .02 and both set averages +.03.

| Quantity | Formula | Example |
|---|---|---|
| Error of a photo | e = median over cells of ln(predicted / true) | predicted 2.2 m, true 2.0 m everywhere: +.095 |
| Error at a place | photos equal in a scene, scenes equal in a place | scene 1: .1 and .3, scene 2: .6. (.2 + .6) / 2 = .4 |
| V, σ² for M3 | (mean a² + mean b²) / 2 | .0100 |
| σ² for M1 | V - (ā² + b̄²) / 2 | .0100 - .0009 = .0091 |
| c | mean(ab) / V, the same as in section 6 | .0055 / .0100 = .55 |
| c_place | (mean(ab) - ā b̄) / σ² for M1 | (.0055 - .0009) / .0091 = .505 |
| M1 | (√c_place - τ_place / σ)², zero if the bracket or c_place is negative | (.711 - .210)² = .251 |
| M2 | Spearman rank correlation, equal values share the middle rank | |
| M3, part 1 | c - τ_total² / V | .55 - .04 = .51 |
| M3, truth nearer | c of a + τ_total and b + τ_total | (.0055 + .0012 + .0004) / (.0100 + .0012 + .0004) = .61 |
| M3, truth farther | c of a - τ_total and b - τ_total | (.0055 - .0012 + .0004) / (.0100 - .0012 + .0004) = .51 |
| Cut, twice: how far the average lies below the pooled error √V | 1 - √((1 + c) / 2), then with the smallest of the three | "12 to 13%" |
| Average against a line alone | 1 - rms((a + b) / 2) / rms(a), or / rms(b). Below zero: the average is worse | 1 - .0963 / .0735 = -31% |
| Size error (9a) | mean of the size of e per photo, then scenes, places, set | photos -.1 and +.1: size error .1, average 0 |

**Why M3 has three parts.** Averages -.09 and +.03, spread .08, c_place .6: the true c is .10. With the truth .02 too far everywhere we see c = .22. Part 1 gives .19, "truth nearer" gives .10.

A mark holds if its lower bound is ≥ .15, a half is refuted if the upper bound is < .25. The test uses unrounded numbers.

## Choices the plan leaves open
| Point | Choice |
|---|---|
| Interval | 2.5 and 97.5 percent points of 2,000 draws. As many draw units are drawn, with replacement, as there are. A drawn map cell brings all its places. Row order in the files does not matter |
| Seed | the same one for both sets and all tables |
| A photo missing in one mark model | dropped for all four. The place keeps its other photos |
| A place lacks a prediction | no photo with all four is left. Over 5% of the listed places: set not read, and nothing of it is computed. For 75 places: 3 lost is fine, 4 is not |
| Minimum | checked on the committed list, not on what is left after lost places |
| Without MoGe-2, FoundationGeo in the MoGe line, true camera, wide | full numbers with the main τ, plus "marks changed" |
| Pairs | the ten model pairs, plus FoundationGeo against each line |
| Average against each line alone, gain over a single model | 1 - rms of (a + b) / 2 over rms of that line or model. No ruler correction |
| Motorway | the draw unit in the table is the block of three neighbours; the script does not check the blocks |
| Indoor and outdoor | photos are chosen first, then place means are made. One group can be in both |
| Distance | two halves, cut at the median true distance of the photos used |
| Set, place, photo | one line's squared error = shared (set + place + photo) + not shared. The place part multiplies different photos of the same place. Places with one photo are left out |
| Fewer than 10 draw units, or no data | "not done" |

## Files
**Slots** (one JSON, to be committed with the registered plan). An empty value, a missing name or the word SLOT stops the run. `cut_bands` may be an empty list. Copy `places` and `draw_units` from the plan, never count them from the table.
```
{"registered": "date and commit", "seed": 20261223, "detector": "name", "depth_pro_2_giant": "run" or "left out", "hashes": {"moge2": "...", ... all five, and depthpro2_giant if it runs},
 "sets": {"Wanderland": {"tau_total": .02, "tau_place": .015, "places": 104, "draw_units": 104, "cut_bands": []},
          "TruckScenes": {... "places": 75, "draw_units": 55, "motorway_tau_total": .03, "motorway_tau_place": .02}}}
```
**Photo table**, one line per photo. `truth` = at least 10% of cells have truth (`ok` in `truth.jsonl` of `x6_truth.py`). A photo without truth may stay if its place has another one; its `e` is `null`. `indoor` and `distance` (metres) are optional.
```
{"photo": "id", "set": "Wanderland", "scene": "s1", "unit": "group 1", "draw": "group 1", "motorway": false, "truth": true, "indoor": true, "distance": 6.2}
{"photo": "id", "set": "TruckScenes", "unit": "place 1", "draw": "map cell 4", "motorway": false, "truth": true, "distance": 21.0}
```
**Predictions**, one line per photo, model and input. `null` = the model gave nothing.
```
{"photo": "id", "model": "moge2", "input": "main", "e": -0.081}
```
| Input | Photos |
|---|---|
| `main` (no camera) | all, also motorway |
| `camera`, `wide` | all without motorway |
| `straightened` | Wanderland |
| `to40` (truth without 40 to 80 m) | trucks without motorway |

- **All five inputs must be there** for all five models, because there is no second run. Depth Pro 2 giant needs only `main` and `camera`, without motorway.
- **Names:** `metricanything_pointmap`, `moge2`, `unidepth_v2`, `unik3d`, `foundationgeo`, `depthpro2_giant`.
- **Who writes `e`:** the prediction step must call `x6_score.photo_e` with all models of one photo and input together, or the cell rule is lost. It takes the 36 x 48 truth grid `d` of `x6_truth.py` and each model's depth at that grid's pixels.
- **Set names:** `x6_truth.py` says `wanderland` and `trucks`; the photo table must say `Wanderland` and `TruckScenes`.

**It also stops if:** a set is under 60 or 30 draw units, or the counts differ from the slots; the result file exists; a photo or line appears twice; a line is absent; an error is not a number, or belongs to a photo without truth; a scene lies in two places or a place in two draw units; a Wanderland row has no scene; Depth Pro 2 giant is "left out" but has lines.

**What it cannot check:** that no single photo is left out while its place stays (compare "photos used / listed" with the committed list); that the slots equal the plan; that the hashes are those of the models that ran; the rules of section 5, such as at least 20 ruler places (`x6_truth.py` does that); that nobody starts a second run with another result path. The result stores the SHA-256 of its three inputs and of the script.

## Selftest
`python code/x6_score.py selftest`: 27 seconds, 98 MB. 300 made-up runs per row, 1,000 draws each (the real run uses 2,000). Spread of a line .10 and τ .02 unless named. 105 places on foot, 75 on trucks. Shares are good to about ± .06.

| World | Both sets: pass / refuted / not shown | Foot: pass / refuted | Trucks: pass / refuted |
|---|---|---|---|
| Unrelated lines | **.00** / .89 / .11 | .00 / .73 | .00 / .63 |
| One common offset, .1 | **.00** / .92 / .08 | .00 / .74 | .00 / .59 |
| Opposite offsets, .1, true sharing .5 | **.00** / 1.00 / .00 | .00 / 1.00 | .00 / 1.00 |
| Five bad rulers (factor 2) in each set | **.00** / .00 / 1.00 | .01 / .00 | .03 / .00 |
| Neighbours: 75 truck places in 30 map cells, 80% of a line's own error shared inside a cell, lines unrelated | **.00** / .86 / .14 | .00 / .76 | .00 / .41 |
| True sharing .5, ruler error .02 | .20 / .00 / .80 | .53 / .00 | .40 / .00 |
| True sharing .5, ruler error .01, τ .01 | .62 / .00 / .38 | .84 / .00 | .74 / .00 |
| **Judge's world 1:** truth .02 too far everywhere (averages -.09 and +.03, spread .08, c_place .6, τ_place .012) | **.00** / .14 / .86 | .00 / .07 | .00 / .08 |
| **The same, .03 too far, τ_total .03** | **.00** / .03 / .97 | .00 / .02 | .00 / .01 |
| **Judge's world 2:** made-up KITTI (averages -.13 and +.05, spread .07, c_place .69, ruler error .01) | **.00** / 1.00 / .00 | .00 / 1.00 | .00 / 1.00 |

- **World 1 with the old M3:** passes in .06 (foot) and .03 (trucks) at .02, and in .13 and .16 at .03. The new parts bring this to .00.
- **If the ruler is .03 off but τ_total says .02:** passes in about .03 of runs per set (extra run, not in the selftest).
- **World 2** gives "refuted, half 2" in every run, never half 1. M1 holds in .72 of truck runs, M2 in 1.00, M3 never. The sentence says "half 1 held" exactly when M1 and M2 hold.
- **Old and new code on the same made-up data** (78 truck places): all pass and refuted shares of the eight old rows are the same. Only M3 changed: with one common offset it holds in .74 of truck runs, before in .95.
- **Map cells matter.** With neighbours, the interval of c holds the true value in .96 of runs. Drawn place by place it is .80.
- **Section 8:** 14 pairs of made-up sets cover every row that a finished run can give, from place errors to the sentence, with words that must and must not appear. The dropped words ("lowers", "gains", "not read", "over 5%") are searched for in every sentence.
- **Average against each line alone:** by hand, against tables with every draw written out, once directly and once in a whole run with map cells. Another camera run does not move it.
- **FoundationGeo missing** on 60% of all photos and on 30 whole truck places: marks, verdicts, sentence and all rows without it stay the same to the last digit. If it gives nothing at all, its rows say "not done".
- **Section 9a** by hand: size per photo and not per place, scenes with unequal photo numbers, both directions of the truth, a gain that is above zero in one version only ("open").
- **Other checks:** formulas by hand; every draw against a table with the drawn places written out, with τ added to every photo; planted set, place and photo shares; whole runs on made-up files with rows reversed; 25 stops.
- **Faults put in one at a time:** 91, the 67 of before and 24 for the repair. The selftest catches all. One of the new ones got through at first (the new row read the camera run); I added a check for it.

## Not done
- No run on the cluster. The file compiles under Python 3.9 and runs under 3.14; nothing between was tried.
- No test with real laser cells, real prediction files or the real photo table.
- Mark F and the candidate method of section 10 are not in this script.
- Not compared again with the judge's own scripts. The old version was, for c and its bounds.
