# Silent assumptions of the main test: judgement on the 8 audits
2026-12-23. Every fault was rebuilt with my own made-up scenes (own ray caster) or read again at its source. No fresh photo, laser file, mask or table was opened. No code, plan or list was changed.

## Answer
**No other fault like "+y points up" was found. But the safety net has a hole: part (b), the only part that compares laser and photo, cannot say "badly wrong".** With the laser of another place on the photo, the truth was .36 off (ln depth, whole photo) and (b) said .015. This must be settled before the ruler step (runbook step 5), because (a) and (c) do not look at the photo.

**Two beliefs about the data are open and dangerous:** nobody who walked by was left in the walking cloud, and a wet road gives no mirrored points on trucks. If either is false, all models look wrong in the same direction, which is what the test calls a shared error.

**The rest is small** or concerns only the odds, the printed text and the dry-run questions. Cut, grid, depth along the axis, colour order, model input and score: the auditors found no fault that touches a mark. I did not repeat those checks.

**Before the test goes on**
| When | What | Who |
|---|---|---|
| Before the new dry run | Sign of `lean`, in code and in the made-up world together; say what "upright" means (fault 2) | lead, with review |
| Before the ruler step | What to do about (b) (fault 1) | **owner**: a choice of rule |
| Before the ruler step | Look for passers-by and wet roads (faults 3 and 4) | readers; if found, **owner** |
| Before the ruler step | What happens if the fault lies in the data of one set (fault 5) | **owner** |
| Before the odds are told | FIORD, and the real number of places (faults 6 and 7) | lead |
| Before the texts are frozen | Ending for a stop at the dry run (fault 8) | lead |

## Faults, doubles merged
| # | Fault | Judgement | Effect on the test | Repair first? |
|---|---|---|---|---|
| 1 | **(b) reports a nearby wrong spot.** `fit()` has a soft box of 15 cm, .6 degrees and 30 ms. It stands in the code and in NOTES_truth.md, not in the plan. `x6_tau.py` never asks if the fit is good | **confirmed** | **large**: a wrong placement can enter tau as a good value | **yes, owner** |
| 2 | `lean`: wrong sign, and it mixes "looks down" with "lies on its side" | **confirmed** | none on truth or score; false "no" in the dry run | yes, small |
| 3 | On foot: passers-by left in the cloud; no line asks for points in front | mechanism **confirmed**; how often: **not decidable** without the clouds | large if it happens | look first |
| 4 | Trucks: a wet road mirrors laser points to below the road | mechanism **confirmed**, also in the makers' paper; how often: **not decidable** here | large at such places | look first |
| 5 | No rule for a fault found in the data of one set; after a repair the dry run uses the same four scenes again; no minimum for a replacement set | **confirmed** by reading | none on numbers; a rule would be made after seeing data | yes, owner |
| 6 | FIORD counts as a truck set in the odds. It is one campus: three indoor places and a bridge | **confirmed** | odds only: both pass .14, not .18; refuted somewhere .68, not .52 (tau .02) | before the odds |
| 7 | `x6_odds.py` has 75 places and 104 groups built in | **confirmed** | odds only: with a third lost, both pass .11, not .18 (.07 with FIORD on foot) | before the odds |
| 8 | No ending for a stop at the dry run; ending E would say "We therefore measured it first" | **confirmed** by reading | a false sentence in the paper | before the freeze |
| 9 | The outline check may say "no" and stop nothing (plan section 5, runbook step 2) | **confirmed** by reading | belongs to fault 1 | owner, with 1 |
| 10 | Section 11 says that tau shows a shifted camera on foot | **confirmed**: it holds at 10 cm and not at 25 (15 is the auditor's number) | wording | with 1 |
| 11 | One bad truck camera of two is halved in the scene mean | **rejected** as a fault of its own: the score also averages the two photos. What remains is fault 1 | none beyond 1 | no |
| 12 | Tests of (b) use a car mask that no detector can make | fact **confirmed**; the harm is **not** reproduced: .0028 against .0022, 10 streets | small | no; better test welcome |
| 13 | `rate` cannot see a detector that masks too much | **confirmed** ("hit 1 of 1" with everything masked) | small; print the masked share | no |
| 14 | The detector enlarges photos itself: 2.81, 1.34 and 1.45 times | **confirmed** from its settings file | small; the 65-degree cuts are all alike | no |
| 15 | `front()`: "beside a straight edge one side is empty" is wrong for slanted edges | **confirmed** for gaps of 2 cells (all far cells called changed, upright none); from 3 cells on I got none, the auditor .84 to .10 | safe side: costs truth | no |
| 16 | Tilt of scored walking photos is not counted | gap **confirmed**; the size of the effect is **not decidable** without a GPU test | a common push of .05 would alone give c_place .20 | no; print the counts |
| 17 | Camera told to the two Uni models: half a pixel off; their rounding to 14 pixels leaves .45% across and 1.53% down untold | **confirmed** in the UniDepth code (the UniK3D rounding I did not read) | only rows "true camera given", no mark | no |
| 18 | `draw_units` prints the number of the slot | **confirmed**: 3 printed, 2 drawn | reporting only | no |
| 19 | `x6_tau.py` keeps the good set's number also at NO RUN | **confirmed**, and meant so | matters only if one set may run alone | with 5 |

## Fault 1 in numbers
Open square, 8 made-up scenes per row, cut 760 wide. Root mean square over scenes of the median ln error, true / as (b) says it. My walls and boxes are simple; real photos have more outlines and more clutter.
| Laser cloud | 2 to 4 m | 4 to 8 m | whole photo | outline check says yes |
|---|---|---|---|---|
| 25 cm too low | .055 / .039 | .079 / .047 | .000 / .011 | 0 of 8 |
| 25 cm ahead | .081 / .044 | .032 / .021 | .033 / .022 | **7 of 8** |
| of another place | .441 / .033 | .482 / .033 | .362 / .015 | 0 of 8 |

- **The box hides the answer.** Cloud 25 cm too low: the fit found 15, 8, 1, 2, 15, 15, -2 and 15 cm. In a box four times wider it found 22 to 25 cm in 6 or 7 of 8 scenes. At 10 cm it was right in all 8.
- **Smaller than reported in one point:** in my scenes (b) shows 54 to 71% of the true error at a 25 cm shift; the auditor's shows 18 to 42% at 2 to 4 m. In 14 of my 24 fits (down, ahead, sideways) a setting stood at its limit, against 6 of 78 there. So that warning sign works in part.
- **"The run is allowed" is not certain.** With the factor for 26 places, "another place" gives a tau_total of about .02, under the limit of .025, but the bands from 2 to 16 m would be cut, and that may stop the run. I estimated this by hand and did not run `x6_tau.py` on it.
- **The outline check is no full cure.** It sees shifts down and sideways and a foreign cloud. It does not see 25 cm ahead.
- **For the owner:** (i) name the box in the plan or search wider; (ii) print the outline check for all ruler photos and say now what share of "no" stops the run. No ruler number exists yet, so this can still be decided fairly.

## Faults 3, 4 and 5: what I add
- **Passers-by:** one person crossing at 3 m puts 56% of the cells over 10% too near and moves the photo's median by .24; at 6 m 27% and 0; walking ahead 10% and 0. (a) changes at most 3% of the cells, no band is lost, and the 50 mm rule passes.
- **Wet road:** silent beyond 10 m: 16 to 24% of the cells are over 5% too far; beyond 20 m: 7%. (a) changes 2 to 4%, as on a dry road.
- **Rain is not rare, and day counts too.** The makers name rainy nights. The laser brings its own light, so I expect the same by day (my inference). By our committed list, 17 of the 125 counted ruler scenes, in 6 of the 26 places, are tagged rain; none of these is tagged dark. If a scored place is a rainy night, the ruler has no scene like it.
- **Replacement on foot:** `oneset.md` names SYNS as the best fit, with 69 places. **Decision D41 counts 56 and says "reported only".** That is under the minimum of 60, so SYNS cannot replace the walking set as the rules stand.

## Untested assumptions, most dangerous first
| # | Assumption | Cheapest test |
|---|---|---|
| 1 | The laser lies in the right place after the repair | Dry-run scenes: outline score at shifts of -40 to 40 cm in steps of 10, each axis; the best must be 0. "Ahead" is seen badly |
| 2 | No passers-by and no carrier in the walking cloud | Dry-run drawings: readers look for person-high dots where the photo shows nobody |
| 3 | No mirrored points on wet roads | Count rain in the public tags of the scored scenes; on the dry-run trucks, count truth cells within 20 m that lie over .3 m under the road |
| 4 | Lens terms on foot are used as the makers did (the old check cannot see four missing terms) | Dry-run scene: lay our cut on the makers' straightened photo, shift per block; 0 expected |
| 5 | Pose and cloud on foot share one frame, and each photo has its own pose | Dry-run scene, files only: `transforms.json` against `images.bin` (D102: equal); `points3D.bin` against `raw_pcd.ply` |
| 6 | On foot the pose holds at the photo's moment | Ruler photos: turn found by (b) against the turning rate; a slope is a time error |
| 7 | What holds for one walking scene holds for all 11 lens sets (the auditor's count) | Drawings from free scenes with other lens sets; the download needs a yes |
| 8 | Laser noise on foot is small (nearest point = largest error towards the camera) | Dry-run scene: median of `change(P, r, G)` with the cloud not moved; 0 expected |
| 9 | Tilt does not push all models alike | Count tilt from the poses; then 50 exposed photos turned by 0 to 50 degrees (GPU, owner's yes) |
| 10 | Truck places in different 5 km cells are unrelated | Exposed driving set: likeness of errors against distance; one sentence in section 11 |
| 11 | The detector finds people and cars (D84 orders one measurement) | Run `rate` once on the exposed photos, with the masked share |
| 12 | Truck photo: one pose for all rows (rolling shutter) | Dry-run trucks: fit the time for the upper and lower half apart |
| 13 | Glass on foot; lens centre at small sizes; whole-number pixel centres on trucks | Readers note large windows; test 4 covers the lens centre in part |

## Limits of this judgement
- Few scenes: 8 per row in fault 1, 10 streets for the car mask, 4 or 5 for faults 3 and 4, 20 runs per exposed set for the odds (good to about .03).
- The makers' axis rule was read in copies of their scripts that lay on this Mac, not fetched again.
- Two of my runs took 32 and 40 seconds, over the 30 allowed, and some may have run side by side.
- My scripts are not in the repo: `/private/tmp/claude-501/s/926784174036/scratchpad/judge`.
