# Ways on after the misfit (D112): which are fair, and what does each cost?
2026-12-23. One adviser, alone; nobody has checked this. Only the four dry-run scenes were opened, no depth model was run, nothing was sent, no rule or code changed.
**[M]** measured today, **[Q]** quoted, **[E]** estimated, **[G]** guessed. "+" = a perfect model looks too far against the filed truth (ln depth).

## 1. Recommendation (one)
**Way 2 as a short trial with a hard stop, and way 6 if it stops.** The owner allows one new kind of repair: a calibration error in the makers' data, measured by a procedure that is frozen beforehand, without any depth model, and tried on scenes that are never scored. If one mark of section 5 is missed, the paper is finished with ending E and both sets stay closed. The two questions to the makers go out the same day (`QUESTIONS_TO_MAKERS.md`).
- **Why this one:** it is the only way that gives these two sets a real chance with all limits, readers and minimums as they are. On foot the repair works *against* the result we would like (section 2). It also shows whether other scenes are affected, which the paper needs in either case.
- **What it costs in strictness:** one rule changes (a measured number instead of a documented one), and on trucks part (b) is no longer independent of the repair (section 5, point 4).
- **Honest odds:** a run comes about in roughly 1 of 10 cases [G, 3 to 25%]. If it does, both sets pass in .13 and at least one is refuted in .68 (`ruler_check/ODDS.md`, tau .020) [Q]. So a pass is 1 or 2 in 100. **The paper should be planned with ending E now.**
- **If the owner does not want to change a rule: way 6 at once.** That is respectable and costs about 3 hours.

## 2. What the fault does to the truth [M]
My script takes the truth as filed and the truth with the judges' numbers put in, and gives the shift of the photo's median. First number plain, second for a model whose cells scatter by 10% (the kind the plan uses in part (a)). **A:** `change` of `x6_truth.py`, its own offset taken off. **B:** the nearest laser point of the same cell in both clouds.

| Photos | Repair put in | A: plain / with scatter | B: plain / with scatter |
|---|---|---|---|
| Truck 0044384a, left; right | 30 ms | .000 / +.006; +.003 / +.012 | -.004 / -.003; -.007 / -.004 |
| Truck 30b0fa9f, left; right | 20 ms | +.003 / .000; +.004 / +.005 | -.009 / -.009; -.011 / -.004 |
| Walk, photo 1 (at rest) | (25, -46, -17) mm; (25, -60, -20) mm | +.086 / +.107; +.114 / +.131 | +.038 / +.061; +.049 / +.075 |
| Walk, photo 2 | the same two | +.020 / +.017; +.028 / +.024 | +.019 / +.013; +.028 / +.019 |
| Walk, photo 3 | the same two | +.030 / +.012; +.031 / +.002 | +.030 / +.007; +.030 / .000 |

| 60 made-up streets per speed, straight, with scatter: mean / root mean square / largest | 8 m/s | 14 m/s | 22 m/s |
|---|---|---|---|
| photo 20 ms late | -.003 / .005 / .013 | -.006 / .008 / .020 | -.009 / .013 / .036 |
| photo 33 ms late | -.006 / .008 / .019 | -.009 / .014 / .036 | -.014 / .020 / .055 |

- **Which measure is better?** On 16 made-up streets with known truth, A came close (-.005 and -.010 against the true -.003 and -.008), B went too far (-.009 and -.014). In rooms neither was tested. A and B differ by up to .02 on trucks and .06 on foot, so read the tables that coarsely.
- **Trucks: about .01 or less on the four photos, sign not settled.** Without scatter the made-up median does not move at all when driving straight. With scatter it does, always the same way, and at speed it reaches the size of the limit for tau_total (.025).
- **On foot: never against the claim in any row.** The mean of the three photos is +.03 to +.06 plain and about +.03 to +.05 with scatter; the limit is .025. By hand: a lens 46 to 60 mm higher than filed, 1.2 m above the floor, puts every floor cell of the filed truth .038 to .049 too near.
- **Left in, it helps the claim on foot.** A common error of .05 alone turns c = 0 into .10 (own errors of the lines .15) or .15 (own errors .12), and .15 is the mark [by hand]. So leaving the fault in is the unfair direction there, taking it out the fair one.

## 3. The six ways
| Way | Fair? Could the choice help the wanted result? | What the paper could still claim | Chance of an answer [G] |
|---|---|---|---|
| **1. Stricter truth cells** | Fair in form, no use: the fault is not at outlines | the full claim | under 3% |
| **2a. Gate per scene** (drop misfits) | Laser and photo decide, not a model. But slow, straight scenes with far things stay | the claim for "places where the laser fits" | about 3% |
| **2b. Measured correction**, frozen, tried on never-scored scenes | **Yes, if frozen first.** On foot it takes away shared error, so a pass gets harder; on trucks the direction is not known | the full claim; repair and its size told | about 10% |
| **3. Ask the makers and wait** | Fully. A number from them may be used under today's rule | the full claim | under 5% within weeks |
| **4. Other sets** | Yes, if chosen from documents before a file is opened | the claim for other places (homes, highways) | about 10% |
| **5. Accept as ruler error** | **No on foot:** the error pushes towards the claim, and part (b) can miss it (D110). On trucks defensible only with a fixed addition to tau, .01 to .02 at speed | the full claim, wider tau | under 3% |
| **6. Give up the fresh test** | Fully | ending E: "a planned test we did not run"; [E] and [P] results stay | 0; the paper is certain |

| Way | Agent work [E] | Download [E] | What the owner must allow | Strongest objection |
|---|---|---|---|---|
| 1 | 4 h | 0 | a new cell rule | Cells with even neighbours (30%): walk still +.098 / +.019 / +.030; 3 of 6 truck photos fall under the 10% rule (.06, .08, .09 of cells) [M] |
| 2a | 10 h | none beyond the test's own photos | a gate, lower counts | If a third of the recordings is good, a median of 19 map cells is left; the minimum of 30 is met in 4% [M]. On foot perhaps nothing is left |
| 2b | trial 8 h, then 12 to 15 h (code, review, new dry run, ruler) | trial 5 to 15 GB | the new repair rule, new trial scenes, the download | "You fitted the truth to the photos." One place in photo 3 on foot stays about 50 px off after both repairs, unexplained (`walk_judge.md`) [Q]; new readers may say "wrong" again |
| 3 | under 1 h | 0 | sending in own name | No promise of an answer (section 4) |
| 4 | 20 to 30 h per pair of sets, plus the wait | 5 to 40 GB | accounts, terms, D41 point 3, place kind | New sets bring new faults; no driving set was found whose fit is proven |
| 5 | 6 h | 0 | going on after "wrong": a weakened check | tau must be .025 or less; the floor error on foot alone is larger |
| 6 | 3 h | 0 | a tenth reason in plan section 8 and ending E, two sentences out | The main question stays open at new places |

Hours: agent hours, judged from the log (code for both sets 12:47 to 19:07, fault hunt 20:42 to 22:26 with six agents). By the clock the trial is about one evening.

## 4. News from the makers (read today, nothing posted)
| Maker | Found |
|---|---|
| TruckScenes | No version after v1.2 (April 2026), last commit July 2026, nothing on camera time. Last answer of a maintainer in the issues: 2026-01-29. Two later questions (2026-08-12, 2026-11-06) have none. Issue 27: the makers call it their aim to publish raw data, faults included |
| Wanderland | "Known issues", a fixed version announced for end of May, then early June 2026; the notice is gone and says nowhere what was wrong. Data unchanged since 2026-10-07. A maker answered within an hour in October; the question of 2026-11-03 (blurred models) is open. **A v2 is promised by the end of the year**; its 42 preview scenes carry a folder `info/` with device and calibration data. No open correction found |

An answer that names the left-out step would be a **documented** number and needs no new rule. It would mend the walk only. I expect no number per scene for the trucks.

**Way 4, set by set** (`DATASET_CANDIDATES.md`, `oneset.md`, pages read today; **N** = from `note_dataset_session.md`, another session's reading, which I did not check)
| For | Set | Places | Licence, access | On disk / to fetch | Why its laser would fit better | Against |
|---|---|---|---|---|---|---|
| Walk | Realsee3D, real part | 1,000 homes | own agreement, signed, non-commercial, by e-mail | nothing / unknown | laser and camera are one device on a tripod, +-10 mm | photos small (65° is about 290 px), indoor only, indemnity and Hong Kong law; no figure for the fit, and a paper of the makers names camera calibration errors (N) |
| Walk | SYNS | 56 in the stereo product; 69 to 72 with panoramas (count not settled) | free account, own terms | nothing / 6 GB; panoramas up to 165 GB (N) | one tripod, 5.8 mm apart [Q]; printed fit of the panorama about 1 arc minute (N) | under 60 by D41; much foliage; photo minutes younger than the scan; within about 40 km (N) |
| Walk | New England forest scans | 56 plots, 2 areas | CC BY 4.0 | **on disk, 28 GB** / 0 | photo and scan from one device on one stand; figure for the scanner model only: up to about 2 mrad (N) | under 60, forest only, D41: reported only |
| Trucks | TruckDrive | 3,828 drives, 8 US states | login, non-commercial terms | nothing / a few GB of 28.8 TB | **the only one with a number:** stamp = middle of the exposure, laser within 5 ms, angles .015° [Q] | highways; rows spread over 54 ms (1.6 m at 30 m/s); its depth maps use depth models, only the raw laser would do; UniDepthV2 scores on it are published |
| Trucks | ZOD | over 500 | CC BY-SA 4.0, e-mail | nothing / about 1,000 frames | "carefully synchronised", **no number** [Q], so no better proof than TruckScenes had | an open report of wrong time stamps (issue 80); torrents without a source; answers took 8 days or never came |

No single set for foot has 60 places, a printed fit and open access at once. **SYNS and New England together** (112 to 128 places) would, but green outdoor places at rest are another question than people walking through buildings, and D41 would have to be lifted. For trucks only TruckDrive states what we need. Both halves must be replaced or repaired, because the plan needs both. Any new set needs the same test first: the fit measured on given-up scenes, mark fixed before.

## 5. The trial of way 2b (to be written as an amendment before any new scene is opened)
1. **Foot: one shift per scanner, from photos and poses alone, without the laser.** So part (b) stays a separate check. The never-scored ruler scenes cover 8 of the 11 lens sets, and these hold 100 of the 104 scored groups [M, committed lists]. Their clouds are on disk; photos: .6 GB a scene (median).
2. **Trucks: one time per scene from the laser outlines, found on the left camera and tested on the right.** All needed files are on disk: 45 of the 75 scored places lie in 15 recordings (of 28) that also have never-scored scenes [M].
3. **Marks, all needed:** falsified shifts and times come back within 10 mm and 5 ms; two scenes of one scanner agree within 10 mm (one lens set has a single ruler scene); left and right truck camera agree within 10 ms; two new readers say "right" for every photo of new scenes, one per lens set and at least six truck recordings. One miss stops everything.
4. **The size of the truck correction is added to tau_total,** because part (b) can no longer judge it on its own. This makes a pass harder.
5. The open point of D110, that part (b) cannot say "badly wrong", must be settled before the ruler step in any case.
6. No scored photo is opened by a person, no limit moves, no depth model runs. One trial, no second procedure.

The numbers in point 3 are proposals [G]; they should be tested on made-up scenes first.

## 6. For way 6: what must change in the texts
- Tenth reason: "in 7 of 9 trial photos, from 3 of 4 trial scenes, the laser points did not lie on the photographed things; the cause lies in the published data, and no document gives a number that repairs it".
- Two sentences of ending E would be false and must go: "We therefore measured it first ... (Table 2)" and the one on the see-through part. `endings_test.py` changes with them.
- Not lost: both sets stay fresh, because no model has seen them.

## 7. Not checked
- Section 2 rests on my own scripts, not reviewed; the repairs put in are themselves fitted numbers. Three truck scenes and one walking scene say nothing about the rest.
- My first run of A gave up to .012 more on single photos with scatter than the second; the table shows the second, which takes the method's offset off cell by cell. The third truck scene shows no delay; made 20 ms late on purpose it moves by +.004 to +.014 (A).
- Whether the shift on foot is the same for all scenes of a scanner, or the delay for a whole recording: exactly what the trial would show.
- The terms of TruckDrive (behind the login). The Vienna survey (one city, about 415 km², probably under 30 map cells [E]) was not followed up.

**Scripts:** ilab3 `claim1/fault/ways/` (w5 = first table of section 2 and the test of A and B, w4 = streets, w3 = stricter cells, w1 and w2 = first runs); copies and the pages read in `/private/tmp/claude-501/s/926784174036/scratchpad/after_misfit_ways/`.
**Pages:** github.com/TUMFTM/truckscenes-devkit (issues 11, 17, 18, 27, 31), github.com/ai4ce/wanderland (issues 7, 8; commits cf0c12fc, b2da831f, 28ae0628), huggingface.co/datasets/ai4ce/wanderland, arxiv.org/abs/2603.02413 (TruckDrive), arxiv.org/abs/2305.02008 and github.com/zenseact/zod (ZOD), pmc.ncbi.nlm.nih.gov/articles/PMC5080654 (SYNS).
