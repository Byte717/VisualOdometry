# K40 notes, written before any real score (2026-12-23)

Rules: `AMENDMENT_1.md` (it rules), then the K40 part of `context/driver/X4_ideas.md`. Script: `code/x4_focal.py`.
**Status: built and self-tested on made-up data. No real number of this test has been computed.** Block B's truth file and blind index are only on the cluster, and its login is closed.

## How to run (one look)

```
python x4_focal.py score <B>/truth/truth.jsonl <B>/blind/index.jsonl <runs> <out>/result.json
```
`<B>` is the output folder of `b_panel.py pack`, on the cluster `/common/users/$USER/vo/data/r4/B`. `<runs>` is a folder with `depthpro2` and `depthpro2_withK`, seven files each, 9.2 MB in all. They are on the Mac, so copy them next to the script. The self test takes 9 s and 0.18 GB; the score is one pass of the same work.

## The formulas, with one example each

- **Focal error of Depth Pro 2:** q = ln(metric_scale with camera / metric_scale without). metric_scale is true depth over predicted depth, and predicted depth grows with the focal. So the ratio is own focal over true focal. Example: 1.10 and 1.05 give q = ln(1.10/1.05) = .047, a focal 4.8% too long. `ln_f` has the same sign: ensemble focal over true focal.
- **New error:** e + .5 (q - f). Example: e = .20, f = .10, q = -.04 gives .20 + .5 x (-.14) = .13.
- **True-focal arm:** the same with q = 0. Example: .20 - .05 = .15.
- **Gain:** 100 x (1 - new mean / old mean). Example: .10 to .09 is 10%.
- **Mean:** photos equal within a site, sites equal within a set, sets equal. Example: HAMMER has 4 sites with 6 photos each, so each photo weighs 1/24 in HAMMER and 1/168 in all.
- **Own constant:** for each set, minus the weighted median error of the other six sets. This is the constant that makes their mean |e| smallest. Example: median +.03, so the constant is -.03, and an error of .10 counts as .07.
- **Focal cut (X2.12):** from |f| to |.5 (f + q)|. Example: f = .10, q = -.04 goes from .10 to .03, a cut of 70%.

## Choices the text leaves open

**Photos and files**
1. A site is the `scene` field of the blind index, counted per set. The dev half must have exactly these sites and photos, or the run stops: iBims-1 50/50, NYUv2 55/55, DDAD 25/50, KITTI 14/28, DIODE 10/30, ETH3D 5/20, HAMMER 4/24. Sum: 163/257. These follow from the picking rule in `b_panel.py`.
2. Dev photos of the three other Block B sets (ZEDD, RELLIS-3D, FIORD) are left out: there are no published runs for them here. The `stage1` flag is not used.
3. Block B id = set name + `/` + `filename` of the published run.
4. "Skipped unread": the script cuts the half (index) or the id (truth, published runs) out of the text line. Only wanted lines are parsed.
5. "Missing" = no row, two rows, null, not a number, infinite, or a metric_scale of 0 or below. The run then stops before any number is computed. No photo is dropped and nothing is filled in. `b_panel.py` writes null for `e_ens` when a photo has fewer than 30 usable pixels; if that is so for a dev photo, the lead must decide first.

**Arms**
6. The true-focal arm puts q = 0 into the same formula, so it is a **half** step to the true focal: e - .5 f. The "31% worse" for HAMMER in the box is for the full step, so this arm should show a smaller change. The full step is not computed.
7. It is computed and printed first. All three PASS marks apply to it. If it fails one, the verdict can only be KILL or "not shown". KILL stays possible.

**Statistics**
8. A draw takes as many sites as the set has, with replacement, within each set. A drawn site keeps all its photos. The same draws serve both sides, both arms and the focal cut. Interval: 2.5 and 97.5 percentiles of 10,000 draws, seed 0.
9. Own constants: a tie in the weighted median takes the lower value, as in `b_score.py`. The six other sets weigh the same, also in every draw.
10. Marks are read on unrounded numbers. "Gain >= 5%" is the value on the data, not the interval end. "Interval above 0" means the lower end is above 0.
11. Mark 3 (no set more than 5% worse) and KILL use the plain errors without own constants. Mark 3 reads the value on the data, not an interval, as `b_score.py` does.
12. X2.12 uses the plain focal errors, without constants, and is read whatever the K40 verdict is. So X2.12 can close while K40 is "not shown", and the other way round.
13. One look: the script refuses to run if the result file exists. The result holds SHA-256 of all inputs and of the script.

## Checks

**Self test, made-up data, passed.** Made-up files have the same form and the same counts per set, but uneven photos per site. Lines that must not be read hold text that cannot be parsed.

| Case | Known answer | Got |
|---|---|---|
| q = f | gain exactly 0, KILL, closes X2.12 | same |
| q = -f | 70.1% by plain loops, PASS, focal cut 100% | 70.1%, PASS, 100% |
| Interval of that case, by the older `b_score.py` set to 95% | 66.03 to 73.76 | 65.98 to 73.77 |
| True focal hurts HAMMER, borrowed focal passes all marks | not shown | same |
| Only a constant is removed | plain gain is high (81.2%), 0 with own constants, not shown | same |
| One set worse | not shown | same |
| Own constants | as good as trying every value | same |
| Seven sets of numbers at and beside the marks | by hand | same |
| 13 files with a missing, bad or doubled value | stop, no result file | all stopped |
| Second look | refused | same |

**Would it notice a fault?** Eight faults were put into a copy, one at a time: runs swapped, wrong sign, photos equal instead of sites, constant fitted on the set itself too, constant not refitted, PASS not capped, all lines parsed, missing values allowed. The self test failed on all eight.

**Real files, only names, fields and counts:** the dev half was rebuilt from ids and hashes with the rule in `b_panel.py`: 257 photos, 163 sites, the numbers in point 1. All 257 are in both published runs, with a positive metric_scale. No ETH3D scene among them is locked. For the field check all rows of the 14 published files were parsed, also those of judge photos; only field names, ids and pixel counts were printed.

## Not done, not known

- Block B's two files were not opened. That all 257 rows have `e_ens` and `ln_f` is not checked by me.
- The formula assumes that the ensemble's depth moves one to one with its focal. This is the box's formula; it is not tested here.
- Not checked: whether the published runs saw exactly the same crop and size of each photo as Block B. q and f are both relative to the true focal, so the size cancels; another crop could still change what the model guesses.
- HAMMER has 4 sites and ETH3D 5. Intervals drawn from so few sites are rough and probably too narrow.
