# The two review rounds of the main test's code (2026-12-23), as returned by the reviewers
Filed by the lead so that the numbers quoted in `PROTOCOL.md` (section 11) and in the rulings have a source. All numbers come from made-up data or exposed photos; no fresh photo was opened.

## Round 1, plan against code

### ready
False

### blocking
- The models do not run "with default settings", as section 2 of the plan says. ~/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/code/models.py sets `self.m.resolution_level = 9` (the highest) for UniDepthV2 and UniK3D; in the makers' code this is unset by default. For MoGe-2, MetricAnything and FoundationGeo it sets apply_mask=False and use_fp16=False; the defaults are True. I measured the effect on 32 exposed photos (16 DDAD, 16 Argoverse 2), camera unknown, e with the package default minus e with our setting:
- UniK3D: cut 380 px wide mean -.086, rms .099; 816 px mean -.012, rms .025; 1516 px 0.
- UniDepthV2: 380 px mean -.035, rms .063; 816 px mean +.002, rms .039; 1516 px 0.
- The three MoGe-type models: rms at most .0033, largest .0145, 1.5% fewer cells with the default mask.
So on quarter-size photos (50 scenes, 29 groups with nothing else) the Uni line moves by about .06, and on trucks single photos move by several hundredths. That can change a verdict. The setting is pinned by the hash but named nowhere in the plan. Level 9 has been in models.py since its first commit (f98820d), so runs on exposed photos made through it had level 9. The lead must settle it before registration: either section 2 names these settings, or the code goes back to the defaults. I do not say which.
- A truck laser point just under 80 m can stop the run for no reason. ~/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/code/x6_truth.py, cells(), lines 266-268, tests `z < hi` in float64 and then stores float32. Shown with a made-up point: 79.999998 m passes the test, is stored as 80.0, and x6_tau.py sound() (line 282) says "STOP, no tau: truth outside the range". The runbook then says: no run, ask the owner. For wide truck photos the same check stands in x6_table.py line 113 and comes after tau, when x6_truth.py may no longer change. The window is 3.8e-6 m. With 1.5 nearest-point cells per metre near 80 m (counted on DDAD and Argoverse 2) the chance is about .6% before tau (984 photos) and .09% after it (150 photos). Cure: turn z into float32 before the range test, and add this point to the self test. Wanderland is not affected in the main truth, because its points are float32 from the start.

### minor
- Part (c), second reading. The plan adds "every truth cell from 40 to 80 m". x6_tau.py lines 84-86 add them only if there are 20 or more; 1 to 19 far cells are left out even if a 20 to 40 m value exists. In 80 calm made-up truck worlds tau_total changed by -.00004 to +.00006, in the noisy ones by at most .00013; no cut band and no run decision changed. Say it in the plan or change the code.
- A wrong or empty depth map. The plan accepts up to 5% of places without a prediction; the code and runbook step 8 stop everything and ask the owner (D93). The plan says nothing about such a photo, although code/DEPTH_GUARD.md asks every protocol to do so. One sentence is needed before registration.
- Scored places whose files are all missing leave the list, as places without truth do (x6_table.py lines 86-90 and 117-125). I tested it: 3 truck places and 2 groups named as missing are not counted as lacking a prediction. The plan lets only places lost "through the truth rules" leave, and it sets no limit for missing scored scenes.
- photo_e() (x6_score.py line 48) asks the 10% rule a third time, on the cells where all four models have a value, and also for the row without 40 to 80 m. The plan does not say this.
- MIDROW_US = 0 (x6_truth.py line 42): the photo's time stamp is taken as the time of its middle row. The makers do not say so. The plan does not name this assumption.
- The 2,000 redraws of tau and of the score are multinomial counts from default_rng. The plan names the seed, not the way of drawing. One word in the plan would let others repeat the exact numbers.
- x6_score.py line 300 only asks that the seed is a whole number, not that it is 20261223. x6_predict.py slots writes the right one, so this is only a guard against editing the file by hand.
- The added sentence of section 8 should stand directly after the Wanderland result. The code prints it at the very end, after the TruckScenes text. The words are right.
- x6_table.py line 121 finds different photo names between the kinds of cut only after tau. Asking this once in "list", before tau, would avoid a late stop.
- The 50 mm rule is asked for each kind of cut separately, so the wide and the straightened rows can drop other scenes than the main cut. Levelling in these rows uses the quarter-only groups counted from the main cut's truth. Reported rows only.
- In the count of lost ruler places (x6_tau.py lines 301-302), a place with one incomplete scene and no measured photo counts as lost, even if its other scenes only lost their truth. This is stricter than the plan and rare.
- Ruling against plan, plan followed: outlines "at least 1.1 times" better (the ruling says over 1.1); cover and masked share by stored width are not printed, because Order step 3 allows only counts; hand case 13 of 100 cells gives .018839 / .025342 / .026000 by the formula, not .018856 / .025365 / .026022 as printed in the ruling.
- The rule for the motorway blocks (most western place, then its two nearest) is in x6_table.py but not in the plan. Indoor and outdoor will read "not done", because no list exists. NOTES_truth.md and NOTES_score.md describe older code. The word SLOT must also leave the head of the plan and line 9, or x6_predict.py stops.

### easier
- Scored places whose files are missing leave the list instead of counting towards the 5% rule. Section 11 names this only for places emptied by the truth rules.
- Resolution level 9 for both Uni models instead of the package default: direction unknown, but not named in the plan. See the first blocking point.
- Leaving out 1 to 19 far cells in the second reading of (c): either direction, below .0002 in tau in my worlds.

### checks
"Pass" below means that my own code and the project's code gave the same numbers. Nothing in the repo was changed. My files are in /private/tmp/claude-501/s/926784174036/scratchpad/x6_build/plan and in x6_build/plan on the cluster. No scored, ruler, motorway or dry-run photo, laser file, mask or truth was opened. The files under review had the md5 sums of the join report at the start and at my last check.

**Reading.** I read PROTOCOL.md sections 2 to 9a and 10, both rulings, x6_tau, x6_score, x6_truth, x6_table, x6_predict, x6_lists, x6_masks, models.py, depth_guard.py and the runbook. Every rule has a line of code, except the differences listed above. Both rulings' code changes are in, except the points under "minor".

**Recomputed with my own code, from the plan text and my own made-up inputs**
- **Tau, 320 worlds** (160 on foot, 160 trucks; half with small errors; 152 allowed a run): part (a), (b), both readings of (c), both bounds, cut bands, the 10% rule after the cut, n, the lift from scored photos, the half-of-the-truth floor and the run decision. Largest difference 4e-16. In 4 worlds only the reason's label differed (bound without a limit). My input there broke the see-through rule, so it cannot reach this step.
- **Score, 192 worlds** (2,000 draws each, ranks by scipy): c, c_place, rank, M1, M2, all three M3 values, each with and without levelling, refutation, "not read" and verdict. Also places used and listed, and whether the quarter-size sentence is printed. No difference; largest 1.2e-15. All outcomes occurred (pass, refuted, not shown, not read).
- **Rows of sections 9 and 9a, 24 worlds:** camera, wide, straightened, without 40 to 80 m, motorway, without quarter size and alone, recording days, largest tau, against each line, constant .0407. Largest difference 1.1e-13. The share for random groups, with my own draws: 5 cases, off by at most .03.
- **Counts after the truth rules:** 40 made-up worlds through x6_table.make, no difference.
- **Committed lists:** 166 scenes / 104 groups / 54 day blocks; stored sizes 45 / 71 / 50; 29 quarter-only groups; 116 scenes / 75 groups without quarter size, 50 / 31 alone; 75 truck places / 55 cells, nearest pair 1,001 m apart; 252 motorway scenes / 84 blocks, same blocks as my own rule. Ruler 125 / 26, 40 / 40, 50 / 31, 2 / 2; lens set 1191.57 in 9 of 31 and 28 of 104 groups; no overlap. All as in the plan.
- **Formulas:** (a) .0039 at 3%, .0188 at 13%; factors 1.300 and 1.334 (n = 26), 1.268 and 1.295 (n = 31); cut 29, 24 and 13%.
- **Sentences of section 8:** read for 14 kinds of outcome; they fit the plan's rows.

**Self tests on ilab1**
- x6_tau, 4 shares: ok, 32 of 32 faults caught in each.
- x6_score, 7 parts: ok.
- x6_truth: 77 checks, 0 failed.
- x6_table, x6_lists, x6_masks: ok.
- x6_predict failed the first time ("Resource temporarily unavailable") while I ran many programs at once; it passed when repeated.
- Chain test: 8 worlds, none wrong, 112 s.

**On exposed photos:** one Slurm job for the settings test (exit 0). In the builders' rehearsal files the true camera changes the maps of all five models, so the stop "camera run equals run without" will not fire by mistake there.

**Not checked:** the geometry of the fit in (b) with code of my own; x6_odds.py; endings_test.py and the paper draft; reading real files; the commands on ilab3; whether the hashes will match there.

## Round 1, trying to break it

### ready
True

### blocking

### minor
- RULING NEEDED BEFORE REGISTRATION (plan and code differ). Plan section 7 lets a set be read with up to 5% of its places without a prediction. The code cannot do that for an empty map. I let UniK3D give no usable value on 1 of 189 photos: the model stopped with BadDepth, stopped again on the second try, and `join` refused because 726 predictions were missing. RUNBOOK step 8 says halt and ask the owner, so nothing leaks and no false result comes out. But the one run would then stand still after registration with no written rule for going on. Write now what happens to one empty map (stop for good, or count the photo as lost).
- The registration gate does not cover the slots. `registered()` in x6_predict.py compares PROTOCOL.md and the code files with the commit, and the model hashes with the plan text. It does not compare slots.json, ruler_tau.json or the photo table with the commit. After registering I took one place out of the table and wrote the new hash and counts into slots.json, uncommitted: the model ran, exit 0. A plan that names another tau (.0100) than the ruler file also ran, exit 0. Only the second reader of step 7 and git would show it. Small repair: slots.json and ruler_tau.json must equal their version in the registering commit, and the table hash must stand in the plan text, as the model hashes do.
- `x6_table.py list` and `make`, and `x6_tau.py tau`, do not check which cut a folder holds. The wide truck photos handed in as the 65-degree cuts passed `list`, `tau` (RUN ALLOWED) and `make`, all exit 0. Truth of the cut together with photos of the wide form also passed `make`. I did not test whether `run` would then stop. The runbook builds these arguments in a loop, so only a hand-typed command can do this. Repair: compare the field `kind` of each file with the name on the command line.
- `npz_sha256` is written into truth.jsonl by x6_truth.py and never compared. I changed the laser distances of one ruler photo by 5% after its cells were made: hashes and tau accepted it (RUN ALLOWED). Tau itself comes from the cells and stayed consistent. A truth mask replaced after truth and cells were made also passed; replaced before truth, it is caught. Changes after `hashes` are caught.
- `truth` started again in a folder that is not empty and then killed leaves the old truth.jsonl beside 89 new npz files, and the next steps accept it. With the same code the content is the same. RUNBOOK step 3 (all again in an empty $B) covers it, if it is followed.
- The "once" rules hold for the fixed file name only. After ruler_tau.json was moved away, `tau` ran again. `score` with another output name ran a second time and gave PASS again. Same inputs give the same numbers, so no second chance arises, only a second look.
- `score` does not compare predictions.jsonl with the SHA-256 that `join` printed. Halving one model's errors between the two steps went through (PASS). The hash is stored in score.json, so somebody must compare it by hand with the committed one. Add that to step 9.
- A row can be printed as `nan`: `cut_smallest_c` of the motorway row, when its tau is large against the errors (2 of 60 made-up full-size worlds, motorway tau_total .06). It is report only and touches no mark or verdict. Write "cannot be computed" instead.
- Five of my code faults are not seen by the script's own self test: the side lasers swapped between left and right photo; blue and red swapped at the detector; an old masks.jsonl left in place; the comparison of the truth cells in `cells` taken out; tau shown before it is written. The delivered code is right in all five places by reading. The first is seen by x6_chain_test.py, but only in the world bad_ruler; the four other worlds that reach tau still came out as wanted. I did not run the other four through the chain. So step 0 must run the full chain test, and the two readers of the dry run should look at the colours of the drawings and at the side of the laser.
- The code stops at the first unreadable predictions file with a plain crash (JSONDecodeError, FileNotFoundError), not with a STOP line. It is loud and nothing is scored.
- Dry run: for a mirrored scan on foot the outline check says "cannot be asked", not "no". The runbook speaks only of yes and no. Treat "cannot be asked" as no.
- Section 10 of the plan makes the run wait for X5.2 or K44's STOP. K44 has stopped (D64), so this is met. The runbook does not mention it.

### easier
- Trucks: a scale error common to ALL lasers is mostly not seen, and the plan says this only for the sets on foot. With every laser 2% long the true error of each photo's median was +.0201, but tau_total was only .0118 (.0049 for the right scan), RUN ALLOWED, and all dry-run checks said yes. Section 11 says that on trucks an error common to all places "shows in tau_total"; this is not so for such a scale error. Moving the errors by tau_total in mark M3 would then not cover it. A true 2% error of all lasers is unlikely, so this needs one sentence in section 11, not a change of code.
- Trucks: the roof lasers cannot see a fault they share with the side laser. With all lasers 50 ms late at 15 m/s, part (c) stayed at 0 and the fitted time sat near its 30 ms limit (median 28 ms). Tau_total was .0067 and the run was allowed. The harm was small: true error .0019 rms, inside tau. Not named in section 11.
- Dry run: RUNBOOK step 2 lets the work go on if only a printed check says no and no fault is found. For a cloud on foot that is 2% long, or shifted by 10 cm, all outline checks said no while the ruler allowed the run (tau_total .0209 and .0065). There the check is the only warning. The going on is written in the runbook, not in section 11.

### checks
All work was on made-up data, on ilab1. No fresh photo, laser file, mask or truth was opened, no depth model was run, nothing in the repo was changed. The md5 of the ten scripts equal the join report at the start and at the end.

BASELINE, unchanged code: chain self test 8 of 8 worlds as wanted, 94 s. Self tests of table, lists, masks, predict, score, tau (128 of 128 inner faults) and truth all exit 0.

SCAN FAULTS, put into all ruler and dry-run scenes and run through the real command lines.
Trucks (right scan: tau_total .0049, run allowed):
- Side laser 2% long: .0282, NO RUN. Caught by the ruler; the dry run says yes.
- Mirrored: all bands cut, NO RUN. Caught; dry run says no for 6 of 6.
- Side laser 10 cm up: .0492, NO RUN. Caught.
- 10 cm sideways: .0083, allowed; true error .0012 rms.
- 30 cm ahead: .0057, allowed; true error .0003 rms.
- 50 ms late: .0067, allowed; true error .0019 rms. 50 ms early: .0062, allowed; true error .0024 rms. The dry run says no for 2 of 6 and 4 of 6 photos.
- All lasers 2% long: .0118, allowed; true error .0201. NOT caught.
On foot (right scan: .0059):
- Mirrored: NO RUN. Turned: NO RUN.
- Cloud alone 2% long: .0209, allowed, tau covers it; dry run says no for 3 of 3.
- Shifted 10 cm: .0065, allowed; dry run says no for 3 of 3.
- Cloud and path 2% long: .0062, not seen, as the plan says.

FAULTS IN THE CODE: 47 written, over all seven scripts. 43 ran in the main round, 38 seen by the script's own self test, 5 not (see minor). Two could not be made because the text occurs twice (code check of old cells files; rows of other cuts in tau). Two were not asked there; one of them, cells written in place, ran later and was seen. The other, truth along the ray instead of the axis, was not tested by me. Seen among others: quaternion order, middle row 50 ms late, wrong time sign, farthest point, u and v swapped, mask turned round or not applied, fisheye as ordinary lens, silently skipped photo or laser fault, map read one pixel off, camera given in every run, wrong map made to fit, gate opened by the word alone, tau_place for tau_total, places drawn instead of map cells, motorway in the main set, refutation at .15, levelling without effect.

FILES, ORDER AND HANDS, 26 cases through the real commands.
Caught: photo missing from scored or straightened truth; ruler scene never cut; run with a draft plan, with a SLOT left, with a plan or code not in the commit; run before tau; mask replaced before truth or before cells; photo or truth cells changed after the table; table changed after the slots; empty map; half-written or shortened predictions; doubled line; lines of other weights; score before join; copied model output (stopped, also when copied from the start); weights changed after the slots; rehearsal pointed at fresh photos; second tau or second score under the same name.
Killed jobs went on rightly: cells killed at 76 photos, then the same tau; a model killed twice at 98 and 219 lines, then PASS; half a line repaired with the same lines as before.
Not caught: the cases under minor.

SCORE: 60 made-up full-size worlds with the committed scene lists (lost places, cut bands, missing truth, missing FoundationGeo, unreadable motorway ruler, odd shares). No crash. 10 worlds ended PASS, others refuted, not shown or not read. My own recount, which imports nothing from x6, covers values, both interval ends, marks, levelling, refuted halves, section 9 rows, motorway row, split, pairs and table 9a. It compared 83,833 numbers, largest difference 3e-13. The only odd values were 2 `nan` in the motorway row. Control: 24 of 24 changes of 1e-6 in score.json were seen; a longer control of 40 was cut off by time.

NUMBER LEAKS: none found by reading or in the logs. Cuts, truth, cells, list, table, run and join print counts, names, sizes and hashes; BadDepth prints the shape and the share of usable values.

NOT CHECKED: the real detector and real models (only the rehearsal by others), real file formats of both sets, run time and memory on ilab3, x6_odds.py beyond a reading, the changed paper draft, the endings and endings_test.py, the 4 h limit of the mask job, the `same_by_chance` print, and whether `run` stops on a mixed-up kind of cut.

## Repair

### files
- CHANGED BY ME (nothing committed). All paths begin with ~/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy
- /code/x6_truth.py c9216afe0ae7b322b8b52a7d14694dca
- /code/x6_masks.py ed527c55c2cd5b75240fd68d96682cf7 (self test only)
- /code/x6_tau.py e89af39b016512ea966cead52c38a2b4
- /code/x6_table.py 87c6bb89b673b3bce9a94fa8ce4cb06e
- /code/x6_score.py e728ff6d2988f2a92140e72e93ee1115
- /code/x6_predict.py d71879c8062f1dae3caab69a6fe5fe4c
- /code/x6_chain_test.py 11f17cb41295b60c0e5d16d89b8c6cb0
- /experiments/X6_claim1/RUNBOOK.md 1c7494e6f6075b2350f077e07dbcdfb3
- /experiments/X6_claim1/NOTES_tau.md 24534f809e347f9d725c02ac0f76912e
- /experiments/X6_claim1/NOTES_truth.md d53ed0f0d6b5cd6b0ea1ecf6a5a72af9
- /experiments/X6_claim1/NOTES_score.md 3bb811c1f6b1d0cb7d838c69bcc53d7d
- NOT CHANGED
- /code/x6_lists.py aee0037a1eada2927befbc0d64907c81
- /code/x6_odds.py 82c6a261671d3ef4e8b9a815f9f7483d
- /code/models.py 2f354701c370f7705874b5406b68824f
- /code/depth_guard.py f70bc20016f38d4febc5305d6a13e14e
- /experiments/X6_claim1/PROTOCOL.md c03149369985b968ca84576127342e98
- Copies from before my edits: /private/tmp/claude-501/s/926784174036/scratchpad/x6_build/repair/before (scratch folder, not kept for good)

### done
- REVIEW 1, blocking 2 (laser point just under 80 m): true, repaired. x6_truth.py cells() turns the depth into float32 before the range test. 79.999998 m now has no truth and is never stored as 80. No limit changed. The point is in the self test.
- REVIEW 1, blocking 1 (model settings): no code change, because the lead ruled it (D97). models.py stays. The correction of the plan is still open, see not_done.
- REVIEW 1, part (c), second reading: true, code brought to the words of the plan. Every true cell beyond 40 m now enters with the 20 to 40 m value, also if there are only 1 to 19. If that value is missing, 20 or more far cells still take (c) away; fewer are left out.
- REVIEW 1, seed: x6_score.py accepts only 20261223. x6_predict.py and the self tests use the same constant.
- REVIEW 1, added sentence of section 8: now directly after the Wanderland result. The words are the same.
- REVIEW 1, photo names between the kinds of cut: x6_table.py list now takes all five kinds and asks this before tau. make asks it again.
- REVIEW 1, lost ruler places: a place counts as lost only if each of its scenes lacks a photo and no measured photo is left. A place with a complete but dark scene is not lost.
- REVIEW 1, old notes: outdated lines in NOTES_truth.md, NOTES_score.md and NOTES_tau.md corrected.
- REVIEW 2, registration gate: slots.json and the ruler file must equal their version in the registering commit. The table hash and the hash of the ruler file must stand in the plan text, like the model hashes.
- REVIEW 2, kinds of cut: x6_table.py list and make, and x6_tau.py cells and tau, compare the field kind in photos.jsonl and truth.jsonl and stop.
- REVIEW 2, npz_sha256 never compared: cells files now keep the hashes of the mask, the fit mask and the truth file. hashes compares every truth file and both masks of every photo with truth.jsonl. tau compares again. Old cells made with another truth or mask stop the script.
- REVIEW 2, truth cut off half way: an old truth.jsonl is removed before new truth is made. While testing this I found a gap: hashes passed over a folder that had masks but no truth.jsonl. It now stops there too.
- REVIEW 2, predictions changed between join and score: x6_score.py needs the hashes.json that join writes and compares the SHA-256 of predictions.jsonl. This also turns a cut-off or missing file into a clear STOP. The runbook adds a sha256sum against the committed hash.
- REVIEW 2, nan in a reported row: now 'cannot be computed'.
- REVIEW 2, five code faults no self test saw: all five are now seen (laser of the wrong side, blue and red swapped at the detector, old masks.jsonl left, truth cells not compared in cells, tau shown before it is written).
- REVIEW 2, runbook: step 0 has the full chain test and says that K44's STOP meets section 10. In step 2 the readers look at the colours, 'cannot be asked' counts as no, and a new line prints which laser file belongs to each side photo.
- ANSWER, no change: the 'once' rules hold for the fixed file name only. That is procedure; the committed files show it.
- ANSWER, no change: going on when only a check says no is already in section 5 of the plan.
- ANSWER, no change: copied model output, doubled lines, other weights and changed photos were already caught, and I saw them caught again.

### not_done
- OPEN BEFORE REGISTRATION, plan section 2: it still says the models run 'with default settings'. D97 keeps the code (level 9 for UniDepthV2 and UniK3D; no output mask and no half precision for the MoGe-type models). The lead must correct the sentence. I did not touch the plan.
- FINDING FOR THAT SENTENCE: 'same settings as on the exposed sets' is proven only for our own runs (ZEDD, RELLIS-3D, FIORD). The errors of the other seven sets (NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER) come from published results of the DIMED benchmark. The only check that these used the same settings is one parity test on 215 TUM photos (median differences up to .0007). It says little about small photos, where the setting matters most. The odds in section 11 rest on these errors.
- RULING NEEDED: a wrong or empty depth map. The plan accepts up to 5% of places without a prediction; code and runbook halt and ask the owner. Tested again: one empty map of UniK3D stops the model, join refuses. Proposed sentence: 'If a model gives a wrong or empty map, the run halts, nothing is scored, and the owner decides.'
- RULING NEEDED: scored places whose files are all missing leave the list, like places without truth. The plan names only the truth rules and sets no limit. Proposed: 'Places whose files are missing leave the list too; their number is printed.'
- SENTENCE NEEDED, section 11, trucks: a scale error common to all lasers is mostly not seen. In the review, all lasers 2% long gave tau_total .0118 against a true error of .0201. A time error shared by side and roof lasers is not seen either (50 ms late: tau_total .0067, true error .0019). The plan now says such an error shows in tau_total.
- SENTENCES NEEDED, no effect on a rule: the 10% rule is asked a third time on the cells common to the four models, also for the row without 40 to 80 m; the photo's time stamp is taken as the time of its middle row; the 2,000 redraws are multinomial counts from numpy default_rng; the 50 mm rule is asked per kind of cut (reported rows only); how the motorway blocks are formed; indoor and outdoor will read 'not done'.
- PLACE NEEDED IN THE PLAN for the table hash and the hash of ruler_tau.json, because step 8 now stops without them. The word SLOT must also leave line 9 before registration.
- NOT TESTED: real detector and real models with the new code, real file formats, time and memory on ilab3, any Slurm job by me. I ran no depth model and no GPU job.
- NOT RUN AGAIN: the reviewers' gone.py, and the rehearsal on exposed photos.
- Nothing was committed. The changed files must be committed before 'send'.

### differences
- Part (c), second reading. Old code: far cells added only if there are 20 or more. Plan: every true cell from 40 to 80 m. The code now follows the plan. This is the one repair that can move tau: at most .00013 in my made-up worlds, and no cut band or run decision changed. The lead should confirm it.
- Model settings. Plan: 'default settings'. Ruling D97 and code: the named settings of models.py. Plan not yet corrected.
- Wrong or empty map. Plan: up to 5% of places may lack a prediction. Code and runbook (D93): halt and ask the owner.
- Missing scored places. Plan: only places lost through the truth rules leave the list. Code: places without any file leave it too.
- Outline check. Ruling: over 1.1 times better. Plan and code: at least 1.1 times.
- Cover and masked share by stored width. The ruling asks for them. Plan, Order step 3, allows only counts, so they are not printed.
- Hand case 13 of 100 cells. The ruling prints .018856 / .025365 / .026022. The formula in the plan and the code give .018839 / .025342 / .026000.
- Seed, position of the added sentence, and count of lost ruler places: the code differed from the plan and now follows it.
- Stricter than the plan, on purpose and without touching a rule: stops for wrong kinds, changed hashes, uncommitted slots and predictions that join did not write.

### tests
FINAL CODE, on the cluster (ilab1), all made-up data. x6_truth: 80 checks ok, 0 failed (77 before), 45 s. x6_tau in 4 shares: rules, files and stops ok; 35+35+35+34 = 139 of 139 faults caught (128 before), 24 to 25 s each. x6_score ok, 39 s. x6_table ok, 2 s. x6_lists ok, under 1 s. x6_masks ok, 6 s. x6_predict ok, 2 s. x6_odds has no self test; it ran, 1 s. CHAIN TEST: 8 worlds, wrong: none, 90 s inside, 92 s in all (longer than the one minute asked for).
MAC, final code: x6_lists, x6_table, x6_masks, x6_score and x6_predict ok; endings_test.py ok, its output file unchanged. x6_predict took over 2 minutes there, because it makes many git calls and the Mac was under heavy load (load average 25 to 29); it ended with 'predictions: ok'.
RUNBOOK: the 7 changed and unchanged blocks were run from the final RUNBOOK.md on made-up scenes on ilab1, from dry run to score, 196 s, ended with OVERALL: PASS (made-up world). Stand-ins for Slurm, detector and models; the rehearsal block was left out. A first try stopped at tau because my own test script numbered the blocks wrongly after I had added a line; I repaired the test script and ran it again.
FAULTS PUT INTO THE CODE, reviewer's list plus 15 of mine: 62 faults, 58 seen. All five that review 2 found unseen are now seen. 2 could not be made because the text occurs twice (old cells file taken; scored photos of the wide form); the x6_tau self test has its own faults for both and catches them. For 2 no self test was asked: truth along the ray, and cells written in place. Truth along the ray was not tested by me.
FILE AND HAND CASES through the real commands, 28 cases. These stop now and passed before: wide photos handed in as the 65-degree cut, truth and photos of different cuts, table and slots changed after registration, plan with another tau, old cells beside new truth, mask changed after truth, predictions changed or cut off, join not finished, ruler file changed by hand. Two cases first broke in the test script itself, because the code now stops earlier; I adapted them. swapped_kinds then stops at every step. truth_crash_midway showed that hashes still exited 0; I repaired that. Still exit 0, as the reviews said: a second score under another file name, and a second tau after the file was moved away.
The faults and the 28 cases ran just before the last small edit (the stop in hashes for a folder without truth.jsonl, and comments). That edit is covered by the x6_tau self test and by the chain test, both run after it.
REVIEWER'S INDEPENDENT CODE against ours: section 5, set to 'every far cell', 140 made-up worlds, differ 0, largest difference 3e-16; four more shares gave no output, most likely my time limit, and are not counted. Sections 6 to 8, 32 worlds, differ 0, largest difference 1.5e-15. Counts after the truth rules, 40 worlds, differ 0. The 80 m script: 79.999998 is no longer stored and passes.
OLD TESTS CHANGED: 'laser cut off' expects 1 fault, not 2, because the two sides no longer share one made-up file. The check that the text ends with the added sentence was replaced, because the plan puts it after Wanderland. The fault 'places that only lost their truth count as missing' was replaced by one on a place with a dark scene. Tests with one mask shared by all photos were replaced by tests with one mask per photo. 'Score before join' expects the new message.
No fresh photo, laser file, mask or truth was opened. My two temporary folders on the cluster were removed; no process of mine is left there.

### interface
x6_truth.py truth: writes <base>/<folder>/truth.jsonl and <id>.npz (d, u, v, seen). Lines carry id, set, kind, scene, ok, cover, see_through, lost, code, detector, mask_sha256, fit_sha256, npz_sha256. Lines with a data fault have fault and both mask hashes, but no npz_sha256. An old truth.jsonl is removed at the start.
Masks of <folder> lie in <base>/masks_<folder>/<id>.png and <id>.fit.png.
x6_tau.py cells: one npz per photo in <base>/cells with photo, set, scene, ok, speed, masks, code, note, cover, see_through, lost, mask_sha256, fit_sha256 (new), npz_sha256 (new), detector, truth, a, b, c. Old cells files without the new hashes cannot be used.
x6_tau.py hashes <base>: now also stops if a truth file or mask is not the one its line names, or if a folder has masks but no truth.jsonl. Writes groups/ruler_files.sha256.
x6_table.py list <out> <kind>=<work dir>: now with ALL FIVE kinds (trucks, wide_trucks, wanderland, wide_wanderland, straight). Writes only the rows of the 65-degree cuts: photo, set, scene, unit, draw, motorway, area.
x6_predict.py slots writes slots.json: registered, seed (20261223), detector, depth_pro_2_giant, hashes, table_sha256, tau_file, tau_sha256, sets (tau_total, tau_place, cut_bands, places, draw_units, quarter_groups, day_blocks), motorway_tau_total, motorway_tau_place.
x6_predict.py run <commit> <slots> <table> <out> <model> ...: slots.json and the ruler file must lie in the repo and equal their version in <commit>. All model hashes, table_sha256 and tau_sha256 must stand in PROTOCOL.md in full.
x6_predict.py join writes predictions.jsonl (photo, input, model, e or null, hash) and hashes.json (table, models, files).
x6_score.py score <slots> <table> <predictions.jsonl> <out>: needs hashes.json beside the predictions; files['predictions.jsonl'] must be the SHA-256 of that file. Values that are not finite in reported rows are the text 'cannot be computed', so readers of score.json must accept a text there.
Order of the commands: RUNBOOK.md. New there: step 4 'list' with five kinds before 'hashes'; step 7 table hash and ruler hash in the plan, slots.json and ruler_tau.json committed; step 8 hashes.json of the predictions committed as hashes_predictions.json; step 9 sha256sum against it before the score.

## Round 2, plan against code

### ready
True

### blocking

### minor
- BEFORE REGISTRATION, plan text: section 2 (PROTOCOL.md line 28) still says 'with default settings'. The code follows D97 / LEAD_RULING_settings.md (level 9 for the Uni models, the settings used since the first run). The D97 sentence and the sentence for the limits are not in the plan yet, and no code gate asks for them. The lead must put them in by hand.
- BEFORE REGISTRATION, a rule is missing: what happens if a model gives one wrong or empty map. x6_predict.py one()/run() and the runbook halt and ask the owner. The plan knows only the 5% rule for places without a prediction. The lead ruling lists this as open. If it is settled only after a halt, it is settled after fresh photos were used.
- BEFORE REGISTRATION, plan text: the plan has no place for the SHA-256 of the photo table and of ruler_tau.json, but x6_predict.py run() stops if they are not in PROTOCOL.md. The word SLOT must also leave line 1 and line 9, and NOT REGISTERED must leave the head. I tried the two missing hashes, one SLOT left and NOT REGISTERED: each stops with a clear sentence before a checkpoint is read.
- Difference, code and plan: a scored place whose files are all missing leaves the list. The plan names only places emptied by the truth rules. The missing-file limit and the 60/30 minimum still guard it. One sentence in section 3 or 5 would do.
- Choices of the code that the plan does not name: tau's bound is drawn by multinomial counts of places (2,000 redraws, seed 0); motorway places are put in blocks of three, starting from the most western free place, for the interval; MIDROW_US = 0 for the photo's time; indoor/outdoor split is printed as 'not done'. None can change a mark after registration, but they should be named.
- x6_score.py photo_e() asks the 10% rule once more after the predictions, on cells where all four mark models gave a number. This is stricter than the truth rule alone. It can only lose a photo, and the 5% rule then counts the place. The plan should say it in one sentence.
- Second reading of part (c) on trucks, changed in the repair (x6_tau.py photo()): 1 to 19 far cells are now added to the lent 20 to 40 m value. This is what the plan says, and it moves tau slightly (the repair report says at most .00013). The lead should confirm it, because it was changed in this round.
- Rulings against the plan, the plan was followed: the edge check of the dry run is 'at least 1.1' (plan); cover and masked share by stored photo width are not printed (asked for by the ruling only); the ruling's hand case with 13 of 100 changed cells gives .018839 / .025342 / .026000 here against .018856 / .025365 / .026022 printed in the ruling; the ruling counts 105/40/26 groups, the committed lists hold 104/50/31.
- Small wording fault in the printed sentence: if both ends of the cut round to the same number, it reads 'only 15 to 15% below' (seen in two of my worlds). 'M2, M3 no longer holds' is also printed for two marks. Numbers and verdict are right.
- Section 11 does not yet say that on trucks a scale or time error common to all lasers is mostly not seen by tau (point of an earlier review). LEAD_RULING_settings.md also asks to check that the errors behind the odds were made with these settings. The repair report says seven sets come from published results, so for them this is not known.
- Cell files made before the repair have no hash keys and would end in a KeyError instead of a STOP line. It is loud and harmless, and as far as the notes say no such file exists.
- Left behind by me on the cluster: 1.6 GB of made-up test files in /freespace/local/$USER/tmp/pl2 (only made by my scripts). I had tried to empty this folder at a restart; the safety check refused that command, so nothing was removed. A person can delete it.

### easier
- Places whose files are all missing leave the list. The count for the 5% rule then has fewer lost places, so a set may be read that would otherwise be 'not read'. Section 11 names only places emptied by the truth rules as easier.
- Band 40 to 80 m on trucks: the first reading of part (c) gives the 20 to 40 m value also to photos with fewer than 20 cells beyond 40 m. So more places count for this band and it is cut less often for having under 10 places. I saw no case in my worlds where this changed the outcome.
- The model settings of D97 move the Uni line by about .06 on quarter-size photos. Whether this makes a pass easier or harder is not known. It is not in section 11 yet.

### checks
WHAT I LOOKED AT. Final code, md5 equal to the repair report, on the Mac and in my own copy on ilab1 (x6_truth c9216afe, x6_masks ed527c55, x6_tau e89af39b, x6_table 87c6bb89, x6_score e728ff6d, x6_predict d71879c8, x6_lists aee0037a, models 2f354701, PROTOCOL c0314936, RUNBOOK 1c7494e6). I changed nothing in the repo and nothing in code/ra. All data was made up by me, on the committed lists of names. I opened no fresh photo, laser file, mask or truth, ran no model and made no ruler number.

PLAN TO CODE, by reading. S2: x6_score.py LINES/MARKED/APART, hashes in x6_predict.py stamp()/run(). S3: x6_table.py COUNT/LEAST/lists()/make()/blocks(), 5 km cells xyz//5000. S4: x6_truth.py make_cuts(), points()/ego(), cells(), unclear()/clear(), one_scene() (50 mm), 10% rule; x6_masks.py; x6_predict.py one(); x6_score.py photo_e(). S5: x6_tau.py photo(), pull(), tau(), look(), scored(), lift(), rule(), beyond(), missing(), check(), hashes(), run(), bands(), slots(); dry run in x6_truth.py dry_names()/dry()/edge_score(). S6-7: x6_score.py stats(), level(), levelled(), holding(), verdict(), score(). S8: sentence(), size_words(), without_small(), overall(). S9/9a: report(), room(), split(), sizes(). S10: registered()/committed() and runbook steps. Only the differences listed under 'minor' were found. The points of both rulings were gone through one by one and are done, except where the plan rules otherwise (listed).

SELF TESTS (ilab1, my folder): truth, tau (4 parts), lists, table, predict, masks, score, odds and the chain test all end with exit 0; the longest single one took 52 s, the chain 113 s ('worlds 8, wrong: none').

RECOUNT WITH MY OWN CODE.
(1) tau: 192 made-up worlds, both sets. Compared: both bounds, tau_total and tau_place before and after the cut, n, cut bands, part (a), the lift from scored photos, share of truth cells left, motorway values, reasons for no run. Differences 0, largest gap 3.3e-16. Worlds with run, no band, n too small before and after the cut, tau above the limit, and under half left were all reached.
(2) Hand cases: only 40 to 80 m left; exactly half and just under half of the truth cells; all zero; 1, 19 and 20 far cells with and without a 20 to 40 m value; 13% changed cells in scored photos (.022890 / .023083) and in ruler photos (.024494 / .025130); 19 groups; just above the limit (.025094). All equal.
(3) Score: 72 full-size worlds, 141,413 numbers. Compared: c, c_place, rank, M1, M2, M3 with and without levelling, intervals, verdicts, refuted halves, places and photos counted, all rows of sections 9 and 9a, the quarter-size sentence. Differences 0, largest gap about 4e-13. Pass, not shown, refuted and not read were all reached on trucks; pass, not shown and refuted on foot.
(4) Whole path through the real commands (missing list, table list, hashes, tau, bands, make, slots, join, score) with my own made-up truth files, masks, laser changes, missing files and prediction maps: 3 full-size worlds, two of them with a cut band. tau, places and draw units (for example 101/101 on foot and 74/55 on trucks), quarter-size groups, recording days, every single photo error (gap 0) and 2,037 score numbers per world agree; largest gap 2e-13. My first tries of this script stopped because of two faults of mine (splitting scene names that end in '_', and extra predictions for places that had left the list). The code's stop in the second case was right.
(5) Truth rules: my own cell filling on 60 point clouds, 0 wrong, with 1,189 nearest points that float32 would lift onto the far limit; the see-through rule on 3,000 grids, 0 wrong; points moved by their own time stamp on 6 turning trucks, gap 0.000000 m.

REPAIRED STOPS, tried one by one on a finished made-up world: scored truth changed after 'hashes'; ruler or straightened truth 5% farther; a fit mask or truth mask changed; truth.jsonl gone; a truth file gone; wide photos given as the cut (tau and list); four kinds instead of five; tau a second time; one prediction changed; prediction file cut off; another seed; slots.json or ruler file changed after the commit; table hash or ruler hash not in the plan; a SLOT left; NOT REGISTERED. Every one stops with a clear sentence, and no score or prediction file is written. The unchanged case goes through and gives the same tau as before.

NOT CHECKED. The step from checkpoint to map with real weights: I read x6_predict.py and models.py and ran the self tests only. The check that a model's own hash stands in the plan was read, not reached in my test, because my test folder has no checkpoints. The detector on real photos. Whether real fresh files have the form the code expects; the dry run on four scenes is there for that. That raw and straightened Wanderland photos carry the same names was seen in the download script only; if not, 'list' stops before tau. The nine dry-run drawings must be judged by people. Slurm run times of the full run were not measured by me.

I would sign the one run with this code, provided the first three points under 'minor' (settings text, rule for a wrong map, hash places and SLOT words) are written into the plan before it is registered.

## Round 2, trying to break it

### ready
True

### blocking

### minor
- RUNBOOK steps 4 and 5: a killed share of `x6_tau.py cells` (for example out of memory) is noticed too late. I took one of eight shares away. `x6_lists.py missing`, `x6_table.py list` and `x6_tau.py hashes` all ended with exit 0. Only `tau` stopped: '3 ruler scenes lack photos and are not named as missing'. By then the hash list is committed, and the runbook says a STOP at tau means no run and ask the owner. No number is seen and no verdict can change, but the stop is avoidable. Fix: `hashes` asks that every ruler photo without a fault has a cells file. Or step 4 says that all 2 x J tail lines must read 'N photos: ...'.
- `list` and `hashes` do not ask that all five kinds have one version of x6_truth.py and one detector. With wide_trucks from another version, tau ran (RUN ALLOWED) and only `bands` stopped. By reading, a repaired wide truth would then no longer fit the committed hash list, so the owner must be asked. This needs a breach of the rule 'all of step 3 again in an empty folder'. One line in `list` would close it.
- `x6_score.py score` does not compare slots.json, ruler_tau.json or its own code with the registering commit; only `run` does. I set both tau to .0001 in both files after the predictions, and the score still came out (PASS). Only git shows it. Fix in step 9: `git diff --quiet $R` on the code folder, slots.json and ruler_tau.json before the score.
- predictions.jsonl and hashes.json changed together pass the script. Only the sha256sum in step 9 sees it, so that line must not be skipped. One changed error alone is caught.
- A cut photo replaced after tau and before `x6_table.py make` is not noticed by our code. `make` does not compare it with cut_sha256 in masks.jsonl. No step of the runbook does this by itself.
- `join` cut off between predictions.jsonl and hashes.json: score says 'join comes first' and join says 'exists'. A file must be removed by hand, and the runbook does not say so. By reading, a killed `bands` leaves a .part folder that must also be removed by hand.
- The gate accepts a plan that still says 'TBD', or another registration date than slots.json. Only the word SLOT, the seven hashes and the form of the date are asked. The second person in step 7 must look for this.
- RUNBOOK blocks with sbatch: pasted whole, the next command (dry, truth, join) starts before the job has ended and stops loudly. One sentence or `sbatch -W` helps.
- Threads: the runbook sets OMP and OPENBLAS to 1 but not OPENCV_FOR_THREADS_NUM. Each `cells` process then opened 64 threads. The limit on ilab1 is 2,000 threads per user. My tests filled it and one Slurm job of mine died of it (exit 130, loud). J = 12 gives about 770. Put OPENCV_FOR_THREADS_NUM=1 in the head block.
- Test gaps, the code itself is right: no self test sees 200 instead of 2,000 redraws in tau, library versions left out of the model hash, or own code left out of the model hash (own code is also compared with the commit). (c) read from the side laser itself, and the truck band cut used for both sets, are seen only by the chain test.
- `x6_masks.py pick` (a tool for exposed photos, not part of the run) crashes on data/mb/DDAD: 'the 65-degree cut leaves the photo'. It works on data/g2/av2.
- The chain test takes about 119 s, over the one-minute wish.
- Differences between plan and code or ruling that the lead must settle in PROTOCOL.md before registration, already known. Section 2 still says 'with default settings' (D97 names the settings). The plan has no place for the table hash and the ruler file hash, which the gate asks for. It has no sentence for a wrong or empty map. SLOT stands in line 1 and line 9 and must go.

### easier
- Trucks: a scale error common to all lasers is mostly not seen. All lasers 2% too long gave a true error of the truth of +.0201 at the ruler scenes, but tau_total was only .0118 and tau_place .0060. The run was allowed and the dry-run checks said yes. Section 11 says that an error common to all places shows in tau_total on trucks. That is true for one laser (side laser 2% long: tau_total .0282, NO RUN), not for all of them. It needs a sentence.
- A time error shared by all lasers is hardly seen by the numbers either. With all lasers 50 ms late, (c) stayed 0 and tau_total was .0067, so the run was allowed. The dry-run check said no on 2 of 6 photos. In my made-up streets the harm was small: the scene error was .0008. On real streets it is not measured. The two readers of the drawings are the guard.
- Scored places whose files are all missing leave the list and do not count for the 5% rule. I removed 3 of 36 truck places (8%) and named them in missing_cut.csv. The set was read as '33 of 33 places' and passed. Section 11 names this only for places emptied by the truth rules, not for missing files.

### checks
I changed nothing in the repo, committed nothing and opened no fresh photo, laser file, mask or truth. All scripts, PROTOCOL.md and RUNBOOK.md have the same md5 at the end as at the start.

SELF TESTS, final code, ilab1: truth, tau (4 parts), score, table, lists, masks and predict all exit 0. Chain test: 8 worlds, wrong: none.

FAULTS IN THE CODE: I put 54 of my own into the scripts. Self tests saw 46. The chain test saw 2 more: (c) from the side laser, and the truck band cut for both sets. Six stay unseen:
- 200 redraws, library versions, own code in the hash: see minor.
- Exactly 40 m counted as under 40 m: touches only a cell at exactly 40 m.
- Motorway photos of the wide form: filtered a second time.
- Quarter groups counted from all photos: by reading, the slot step counts them again and would stop.

FILES, ORDER, HANDS: 43 cases through the real commands.
Caught:
- masks of another kind; swapped masks; mask or fit mask changed after truth
- truth changed after the hashes; old cells; stray file
- scene or photo dropped without a name, also in one kind only; good scene named as missing; name taken out
- ruler scene among the scored; other photo names in one kind
- second tau; HEAD, wrong or earlier commit; other table; old predictions; other seed
- slots or ruler file changed before the run; table hash missing in the plan; one error changed
Not caught: the seven cases under minor (killed share and other version are caught late), the lost places under easier, and these harmless ones: two photos swapped together with their truth, a second score under another name (same result), a blank line added to a model file after join. A truth file and its hash changed together before the hash list also pass; that is a forgery nothing can see.

REAL KILLS of cut, truth, cells, predictions and bands: the next step stops, or the same step goes on. Truth and cells came out the same as without the kill. After a prediction line cut in half, join gave the same SHA-256 as an unbroken run. Not finished: a kill inside `make`.

SCANS (trucks right: tau_total .0049; on foot right: .0059):
- side laser 2% long: .0282, NO RUN
- all lasers 2% long: .0118, allowed
- all lasers mirrored: NO RUN, and the dry run says no 6 of 6
- all lasers 50 ms late: .0067; side laser 10 cm aside: .0083, true error .0008
- on foot, cloud 2% long: .0209, allowed, dry run says no 3 of 3
- on foot, mirrored: no truth, NO RUN
- on foot, shifted 10 cm: .0065, dry run says no 3 of 3

RECOUNTED WITH MY OWN CODE, nothing imported:
- Truth cells from the raw made-up files, 145 photos of 7 folders: trucks equal to 6e-8 in ln. On foot 94 cells differed; the ones I looked at were exact ties on a flat floor. One more cell lay on a cell border.
- Photo values of (a), (b) and both readings of (c): 20,820 random cases, 0 different.
- Tau per band and after the cut, before the scored places are added, in 3 small worlds and the full-size one: equal to all printed digits, same bands cut.
- c, c_place, rank, M1 to M3, levelling, intervals, marks and refutations, in 4 small worlds and the full-size one: largest difference 7e-16.
- Count of lost places: 300 random lists, 0 different.

FULL SIZE with the committed lists and unchanged scripts, made-up scenes: 104 groups, 75 places, 55 map cells, ruler places 26 and 31, PASS as planted. The base took 172 s, the world 65 s.

RUNBOOK blocks word for word on made-up scenes with stand-ins: 205 s, PASS, committed hash equal. I read the cut and truth logs, one cells log and what run and join print. There is no ruler value, share of changed cells or model error before its time, only counts of lost photos, which section 4 allows. The runbook's `send` works with a local stand-in for the cluster.

REAL MODEL AND DETECTOR, exposed photos only, through Slurm: `rehearse` with moge2 made 15 predictions, EXIT 0, no error printed. The detector ran on 20 AV2 photos at .8 s each, so about 45 minutes for the roughly 3,300 photos, inside the 4 hour limit.

NOT CHECKED: anything on real fresh files or on ilab3; the other four models; whether the real camera, time and mirror conventions are right (only the dry run can show it); x6_odds.py; decisions D49 to D85 against the code. My scratch data on the cluster are removed and my processes stopped.
