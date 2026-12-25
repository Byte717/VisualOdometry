# Review: could a way on make the wanted result more likely than it is?
2026-12-23. One reviewer, who wrote none of the advice. No scene, photo or laser file was opened, no depth model run, no rule, code or other file changed. My sums use the committed errors of the ten exposed sets and made-up errors; sources were read on the web.
**[M]** measured by me, **[Q]** quoted, **[C]** calculated, **[G]** guessed. "Too near" is about the filed truth. "Hold" = all three marks of the plan. c = shared part, c_place = its place part.

## 1. Answer
1. **I would accept the paper with ending E,** after two additions (section 5). I would not accept a "shown" that rests on way 1, 2a, 2b or 5 as written. Way 2b could become acceptable with the seven conditions of section 4.
2. **The fairness argument of `ways.md` for the repair is wrong as a general rule.** It says that on foot the repair works against the wanted result. On the exposed walking sets, taking out a truth that is too near lowers c in three (NYUv2, ETH3D, HAMMER) and **raises** it in four (DIODE, FIORD, ZEDD, and by .01 iBims-1) [M]. On average and in the odds the repair does make a pass harder, but nearly all of that is one set, NYUv2. The direction hangs on the sign of the lines' averages, which nobody knows for fresh photos.
3. **A cleaner form that nobody named: both truths must hold.** The marks count only if they hold with the makers' truth AND with the repaired truth. Then no repair can help. It costs almost nothing: on foot .55 instead of .56 of runs hold if the repair is right [M].
4. **Best way: ending E now.** Ask the makers, but without telling them our numbers first. Count the fault on the never-scored ruler scenes only as a finding for others, not as a door back into the test.

## 2. One line of algebra shows where a wrong truth enters
Let D be the gap between the two lines at a place, and V the mean square of the two lines' errors. Then **c = 1 - mean(D²) / (2V)** (exact, checked on all ten sets). The gap D does not contain the truth: a truth that moves both lines alike cancels. So a wrong truth acts only through V.
- **Any truth error that has nothing to do with the models makes V larger, and so raises c, raises c_place and shrinks the cut.** This is always the wanted direction. It holds for the fault, for noise in a repair, and for a bad scene that slips through a gate.
- **A common push** can raise or lower c (point 2 above). It leaves c_place alone.
- **Only the choice of cells or places changes D.** So ways 1, 2a and 4 have a second lever that the repair does not have.

| c on exposed sets [M] | as it is | filed truth too near by .024 | by .036 |
|---|---|---|---|
| NYUv2 / ETH3D / HAMMER | .40 / .09 / .60 | .55 / .25 / .65 | .62 / .32 / .67 |
| DIODE / FIORD / ZEDD / iBims-1 | .30 / .60 / .55 / .69 | .19 / .52 / .53 / .68 | .14 / .49 / .52 / .68 |

**"Two unrelated lines never held all marks" (`size.md`) is too weak a comfort.** Unrelated lines are far from the bar. The hard case is a claim that is only just false. I made 104 groups with c = .15, c_place = .5 and averages of opposite sign (400 runs per cell) [M]:

| Share of false "hold" at tau .015 / .020 / .025 | right truth | .024 too near, spread .026 (like 55 views of the open walk) | .036 too near, spread .022 |
|---|---|---|---|
| Lines spread .06 | .01 / .00 / .00 | **.30 / .13** / .01 | **.42 / .09** / .01 |
| Lines spread .10 | .01 / .01 / .00 | .07 / .04 / .03 | **.16 / .09** / .05 |

- With the two averages the other way round, false holds stay at .04 or less. If only half 1 is false (c_place .15), they stay at .00.
- A correct refutation vanishes too: from about .22 to .05 or less. So the fault does its harm when tau comes out too small, and part (b) is known to read too small (D110).

## 3. Way by way: the path to the wanted result
| Way | How it could help us without intent | Would I accept "shown"? |
|---|---|---|
| **1. Stable cells** | The one way that changes D itself: road and floors leave, facades and vehicles stay. Kept cells are chosen because a shift does not matter, so part (b) must read small and the .025 gate opens | No. As a second hurdle beside all cells: yes |
| **2a. Gate per scene** | A leftover of 20 mm passes as "fine" in .45 (`selfcal.md`), and leftovers raise c. The two limits (40 and 30 mm) decide whether 63 or under 60 groups live, so they decide whether there is a test at all. Slow, tidy scenes with far things stay | Only "for places where the laser fits", with the result on all places beside it |
| **2b. Repair** | Section 4: tau measured on the scenes that made the repair; trucks repaired on scored photos; the direction argument | Not as written |
| **3. Makers** | The draft questions tell them our shift (25, 46 to 60, 17 to 20 mm) and our delays. A friendly "yes, that is it" would then be our own fitted number with a maker's name on it | Yes, if the number comes back without having been told |
| **4. Other sets** | **The kind of place nearly decides the result, and we already know how.** Of the exposed walking sets, ZEDD, HAMMER and iBims-1 hold in .90 to 1.00, ETH3D and DIODE in .00; on roads DDAD .72, KITTI and RELLIS-3D .00 (`ODDS.md`). Whoever picks homes, forest or highway now picks odds | Yes, if the order was written before the misfit. One exists: Realsee3D, ZOD, SYNS (`DATASET_CANDIDATES.md` line 13, in Git since 12:57, dry run in the evening). It is older than the misfit, but not than the exposed numbers, and it begins with homes, the kind that holds most often. That must be printed |
| **5. Accept as ruler error** | Table above. And the bound drops photos without a value: walking photo 3 had none, 30 of 50 outlines (`size.md`) | No |
| **6. Ending E** | The only numbers left are those of the exposed sets, and **I found no check of their rulers** (section 5) | Yes, with section 5 |

**One more path, in all ways:** the pages to the owner print the chance of a pass beside each way. The owner's own rule forbids choosing by that. The page should give the chance that the test *runs*, and the odds of a pass once, for all ways alike.

## 4. The repair (2b): what is wrong, and seven conditions
**Three faults that `ways.md` does not name**
- **Tau is read on the scenes that made the repair.** The shift per scanner comes from the 50 ruler scenes, and tau is then measured on the same 50. If what is left differs from scene to scene, the ruler scenes show only .77 of what the scored scenes have, so a limit of .025 lets .032 pass [C, from the committed lens lists]. A scanner with one ruler scene shows no error at all.
- **On trucks the repair is fitted on the scored photos.** "Tried only on never-scored scenes" is true for the trial. But a time per scene must come from the scene's own two front photos, and both are scored. 30 of the 75 places have no ruler scene in their recording [M, lists]. The owner must be told this plainly.
- **The truck repair is added to tau_total only.** A time that differs from scene to scene is a place-to-place error, so it belongs into tau_place (mark M1) as well.

**Conditions**
1. Both truths must hold; a half counts as refuted if either truth refutes it.
2. Tau is read with one capture group left out at a time: its shift comes from the other groups of the scanner. Scanners without a second ruler group stay unrepaired, are counted, and their share is printed.
3. The sizes of all repairs go into tau_total and tau_place, on trucks and on foot.
4. Fairness may not be argued from the direction of the repair.
5. A frozen yes/no question (laser and photo only) is also asked of every scored scene by the program. A trial with 8 good walking scenes still allows 31% bad ones, 6 good truck recordings 39% [C, 95%].
6. The number of photos that may be called "wrong" is written down before. If all 36 trial photos must be "right" for both readers and each has a 95% chance, a perfect repair passes in .16 [C]. This is no gain for us, but it invites a second trial.
7. One trial, no change of limits after it, and its result is printed whatever it is.

**Effect of condition 1 [M]** (exposed sets redrawn, 150 runs each, tau .02, hold / refuted): right truth .56 / .05; filed truth as in the open walk .64 / .02; both must hold **.55 / .05**. On roads nothing moves (.26 to .28 / .66 to .67). The whole gain from the fault is gone.

## 5. Ending E: two additions I would ask for
1. **The exposed sets need the same doubt.** Table S5 says "without ruler correction", but section 6 speaks only of the two new rulers. A scatter of the truth from place to place of this size would by itself give the whole c_place [M]: DDAD .034, RELLIS-3D .039, ETH3D .041, KITTI .046, DIODE .047, NYUv2 .053, FIORD .076, iBims-1 .13, HAMMER .15, ZEDD .29. **So on the road sets the whole place part could come from a truth that is off by 3 to 5% from place to place. I found no text that says anybody has looked.** Print this row. Better: draw the laser on a fixed random sample of exposed photos and ask two readers. This can only weaken our case.
2. **Print the finding** itself: how it was seen, in how many scenes, and that the makers' paint shows it. It is useful to others.

E also needs the tenth reason and loses two false sentences, as `ways.md` says. I agree with that part.

## 6. Ways nobody named, or only half
| Way | For | Against | My view |
|---|---|---|---|
| **Both truths must hold** | no fitted number can help; one more scoring of stored predictions | needs a repair to compare with; the owner's yes | part of any repair |
| **Worst truth per place:** no repair; at every place the truth may lie within plus or minus w, and is put where it hurts us most | keeps all places, drops nothing, needs no knowledge of which scene is bad | w must be right. Hold at w = .015 / .025 / .035: on foot .56 / .39 / .28, on roads .24 / .10 / .02 [M]; plan today .58 and .26. For 0 to 50 ms on trucks `stable.md` gives .015 (perfect model) to .037 (cells scatter), on foot .056 and more | the strictest honest form, but it would hardly ever hold; good as a printed row |
| **Trucks alone, only to refute:** announced beforehand as a run that can never support us | a truth error unrelated to the models makes refuting harder, not easier. Chance to refute .67 [Q] | goes on after "wrong"; uses the set up; `oneset.md` has it as option B and advises against | honest, if the owner prefers an answer to a chance |
| **Ask the scanner's maker, not only the data's makers** | by the Wanderland paper the poses come out of the scanner maker's closed program, so the authors may not know | no promise | do it, same day |
| **Own photos and a hand-held laser distance meter,** five fixed points per photo, 60 places | no clock, no pose, no second device to misplace; surely unseen | about 10 hours of the owner's walking [G]; five points instead of hundreds of cells; new plan and new exposed check | simplest truth of all; for a later test |
| **Photos with a rod of known length** (196 UK digs, open) | no laser that can slip | a tilted rod reads 4.7% short on average (D74); size of one object, not depth | no |

Looked at and dropped: choosing the key frame where the truck stands. Most scored places are rural (50 of 75) and fast, so too few would be left [G].

## 7. Facts in `ways.md`, checked at the source
| Claim | Finding |
|---|---|
| TruckScenes: v1.2 of April 2026, last commit July, last answer 2026-01-29, two later questions open | **Right.** The two are about laser tables and a radar baseline, not about time |
| Wanderland: notice of known faults, end of May, then early June, then gone | **Right** (gone with commit fe66f614, 2026-06-30) |
| "Data unchanged since 2026-10-07" | **Half the story.** On that day the makers wiped the file history to drop old files. So files had been replaced or removed before, and what changed can no longer be seen. Our copy (2ef8b26) is the newest one, and it has the fault |
| v2 by the end of the year; 42 preview scenes with `info/` | **Right.** But the makers call v2 a newer pipeline, so its tables need not describe v1 |
| TruckDrive: middle of exposure, 5 ms, .015 degrees, 54 ms, 8 states | **Right** |
| TruckDrive "3,828 drives" | **Wrong word:** sequences of 15 to 25 seconds. The number of places is not known |
| TruckDrive's terms "behind the login" | **They can be read without one.** Academic research and benchmarking allowed, not commercial; the user must hold the maker harmless; it can end the right at any time without a reason. `ways.md` names such a clause only for Realsee3D |
| ZOD issue 80 as "wrong time stamps" | **Too strong.** The report is about files not found because the name holds another time than expected. It measures no misfit |
| ZOD "answers took 8 days or never came" | **Out of date.** One of July 2025 took 8 days; two of autumn 2026 took 1 day and at most 4 days; one shows no answer. No source for the torrents: right for the sequences |
| ZOD "carefully synchronised", no number; CC BY-SA 4.0 | **Right** |
| SYNS: about 1 arc minute, 5.8 mm | **Right** (5.8 mm is before the correction) |
| SYNS and New England "would" have 60 places, a printed fit and open access | **Wrong on two of three.** SYNS needs an account. New England has no printed fit of its own; the ETH test of such scanners found up to 2 mrad with the makers' programs and up to 5 with another. And 112 to 128 places is too many: the plots lie a median of 157 m apart, 37 are left at a distance of 300 m, all in two areas [Q, our list]. With SYNS that is 93 |
| SYNS as green and outdoor (`note_dataset_session.md`) | **Partly wrong.** The paper has 69 sites, 57 outdoor (built-up ones too) and 12 indoor |
| Realsee3D: signed agreement, by e-mail, academic use | **Right** |
| 45 of 75 truck places in 15 of 28 recordings with ruler scenes; 100 of 104 groups; .6 GB a scene | **Right,** counted again |
| Gate on trucks: 19 map cells, minimum met in 4% | **Right, but it hangs on a guess** (one recording in three is good). With two in three it is 38 cells and .91 |
| Left out | OctoSense (car, MIT, on our disk), set aside for training by D27 and D28. A page on replacements must say so |

## 8. Limits of this review
- c = 1 - D²/2V is exact if the truth moves both lines alike. Cell by cell this is only nearly so.
- The made-up worlds are bell-shaped and groups are drawn on their own. The spread .026 comes from views of one walk.
- The odds repeat ten exposed sets, some with 4 to 10 places. They compare cases and are no forecast. "Worst truth" was counted without the levelling of photo sizes.
- The factor .77 assumes that all scanners scatter alike.
- Not checked: the terms of SYNS behind the account, the page of the Vienna survey, the accuracy of a hand-held distance meter, and the scripts of the other advisers. The sizes I use from them are theirs.

**Programs and logs:** ilab3 `claim1/fault/review_fairness/` (`fair.py` A = section 2, B = false claims, C = worst truth; `fair2.py` D = section 5, E = both truths); copies, `calc.py` and the pages read in `/private/tmp/claude-501/s/926784174036/scratchpad/review_fairness/`.
**Pages:** github.com/TUMFTM/truckscenes-devkit (commits, issues 11, 17, 18, 27, 31), github.com/ai4ce/wanderland (commits cf0c12fc, b2da831f, fe66f614, 1104a806; issues 7, 8), the card and commit list of huggingface.co/datasets/ai4ce/wanderland, arxiv.org/abs/2511.20620, 2603.02413 and 2305.02008, github.com/zenseact/zod (issues 71, 80, 84, 90 to 92), huggingface.co/datasets/Torc-Robotics/TruckDrive, syns.soton.ac.uk/about, PMC5080654, dataset.realsee.ai, doi.org/10.60594/W4ZK56, ISPRS Annals X-1/W1-2023, 597.
