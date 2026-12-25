# Audit of silent assumptions: x6_table.py and x6_score.py (plan, sections 4 to 9)
2026-12-23, 21:22 EST. Made-up data, committed lists and exposed records only. No fresh photo, laser file, mask or table was opened. No code, plan or list was changed.

**Answer: no fault found that can change a mark or a verdict.** Sign, medians, weights, resampling, limits and missing photos do what the plan says. One small fault in a printed count (below). Three assumptions had no test, only part of one, or one that shares them with the code. I tested them now with made-up or exposed data: two do little harm. The third makes the truck intervals too narrow if errors are alike over 5 km or more; whether they are is not known.

## Assumptions that were not, or not fully, tested
**1. Truck places in different 5 km map cells count as unrelated.** This is a choice of the plan (section 3), not a fault of the code.
- The grid cuts neighbours apart: 51 of the 75 places have a neighbour under 5 km away in *another* cell (21 under 2 km). Of all pairs under 5 km, 24 share a cell and 44 do not.
- The project's made-up world "neighbours in one map cell" puts the likeness into exactly the cells that are then drawn. So it cannot see this.
- My test: real positions of the 75 places, made-up errors, unrelated lines. 80% of each line's error is alike nearby and fades with distance. 300 runs per row (shares good to about .02 to .05), tau .02.

| Alike over about | 95% interval of c holds the true value in | all marks hold on trucks, though nothing is shared |
|---|---:|---:|
| inside the 5 km cells (project's world) | .95 | .000 |
| 5 km | .90 | .000 |
| 10 km | .84 | .003 (1 run) |
| 30 km | .69 | .010 (3 runs) |

- **What would be seen:** nothing. The intervals are too narrow and look normal. A false pass stays rare, because both sets must pass.
- Larger cells hardly repair it. At 10 km: .84 with 5 km cells, .86 with 10 km (39 cells), .87 with 25 km (19 cells).
- On foot the plan prints a row with whole recording days drawn. For trucks there is no such row.
- **Cheapest test:** an exposed driving set with positions (KITTI has them): does the product of the two lines' errors at two places fall with distance, and how fast? How far errors are alike on real roads is not known.
- **For the owner:** one sentence in section 11 before registration would be honest. I changed nothing.

**2. "The average of the two lines" is the average of two photo errors, not the error of an averaged depth map.** The score takes medians first and averages after. The abstract also reports a fixed average of four models, and that one averages log depth at every pixel. The plan does not say that the two differ.
- They can differ: if two lines are wrong by +.3 on different 40% of the cells, both medians are 0, but the averaged map is off by +.15.
- On real exposed photos they hardly do. 338 photos of ZEDD, RELLIS-3D and FIORD, the fixed average of four models: median difference .001 to .002, 95% under .012, largest .048. Cut below the pooled error, averaged map / average of errors: 19.6 / 19.1%, 17.2 / 17.6%, 21.3 / 20.8%.
- **Verdict:** holds well enough. Half a sentence in the paper would settle it.

**3. M1 "guards against ruler errors tied to model errors" (section 7).** The self test has only ruler errors that are independent of the models. The ruler judge also tried errors tied to the part both lines *share* (`RULER_SCENES_RULING.md`). Nobody tried errors tied to each line's own part.
- Tied to the shared part: the guard works, as the judge found. M1 was never above the true value.
- Tied to the sum of both lines' errors (the worst case): M1 is too high. With a true c_place of 0 / .10 / .20, spread .10 and tau .025, M1 reads .11 / .16 / .21.
- **Harm: small.** All marks hold falsely on trucks in .000 / .023 / .053 of 300 runs at a true sharing of 0 / .10 / .15 (tied to the shared part: at most .007). Both sets must pass, and such a tie is far-fetched. No rule needs to move.

## One small reporting fault (no mark, no verdict)
`x6_score.py`, score(): the headline "draw units" is the number in the slot, not the number really drawn.
- **Example (made up, run through score()):** 24 truck places in 13 cells. One place, alone in its cell, gets no value from UniK3D. The script says places 23 of 24 and 13 draw units; 12 were drawn. Marks and intervals are right, they use the 12.
- **When:** only if a place drops out through the 10% rule on the common cells, because an empty map halts the run. Rare. The rows of section 9 print the right number.
- **Cure for the lead, if wanted:** print both numbers, or say in the paper "listed units".

## Checked and right
| Question | How | Result |
|---|---|---|
| Sign | depth maps in metres: 11 m said at 10 m true | e = +.0953, too far is above 0. Truth 1% nearer: +.0101, so "nearer" is e + tau |
| Common cells | 300 truth cells, 43 of them missing in one model | 257 left for all four, medians equal |
| Whole case by hand | 6 truck places, 3 cells, 11 of 12 photos, plain Python | c .735027, c_place .9, rank .867647 (with a tie), M1 .630061, M3 .700998 / .750321 / .736818: all equal |
| Pooled error | straight from the words of the claim, without c | 6.8596% below, equal |
| Resampling by cell | all 27 possible draws written out | limits of c -.0649 and .8845, the same as from 2,000 draws; so for the other nine values |
| Limits | plan and code | 95% intervals are two-sided (2.5 and 97.5% points); the two bounds of tau are one-sided 95%. As the plan says |
| On foot | 5 groups, 7 scenes, uneven photos | photos equal in a scene, scenes equal in a group; all five levelled values equal |
| Missing photos | own small world through `x6_table.py make` | one photo lost: the place stays with the other. All lost: the place leaves. A group whose larger scene has no truth counts as quarter size. The count line of runbook step 6 names the right places |
| Truck positions | [maker's schema](https://github.com/TUMFTM/truckscenes-devkit/blob/main/docs/schema_truckscenes.md) and the committed list | one map zone (U32), metres; the numbers fit only x = east, y = north. "Most western" is right |
| The constant +.0407 (9a) | source `x4_constant.py`; my recount on ten exposed sets | same sign, added to ln(predicted / true). Gains -8.2 to +19.7%, as the plan says |
| c and c_place of section 11 | my own recount from the exposed errors | all ten sets agree within .01; the order of the models in that file is right |

## Not checked
- Whether depth is along the axis for each model, and the truth cells themselves (other parts).
- The rows for wide, straightened and motorway photos: read, not recounted. Two earlier reviews did that.
- For the truth part: the maker's schema says z of the truck pose "is always 0"; in the committed list it runs from 338 to 698 m. The table uses x and y only.
- Whether two capture groups on foot show the same spot on different days. The row with whole days covers only part of this.

Scripts: `/private/tmp/claude-501/s/926784174036/scratchpad/audit_score/` (hand.py, near.py, near2.py, avg.py, tied.py, tied2.py, lost.py, real.py, grid.py, units.py). This is a scratch folder, not kept for good.
