# Claim 1: what must be settled before registration
From the judge, 2026-12-23.

- [ ] Ruler error decides the test. Measure tau on 60 unpicked non-motorway truck scenes and 40 unpicked Wanderland scenes. This needs the cluster login and about 35 GB more (my estimate from the average scene size). Target: .02 or less. At .03, a Wanderland that behaves like iBims-1 passes M1 in only .17 of runs with 121 groups.
- [ ] Count the 60-minute groups among the 169 picked Wanderland scenes (121 is the count for the full set) and the 5 km map cells among the 78 truck places. With 60 groups the chance of a pass on foot is only .5 to .6 at tau .02. Under 60 groups or 30 cells: do not run; come back for a ruling.
- [ ] Finish the TruckScenes download. At least 885 of about 3,300 files were there when the login ended.
- [ ] Choose one plan. The driver has since written a second form (X6_ideas.md, section 2.3), which goes to another judge. It has a .10 bar, a 5% gain mark and the words 'however many such lines'. I advise keeping .15 and dropping those words, because two lines cannot show what further lines would do. Its gain mark (c below about .8) is not in my text, which is an easing against that form.
- [ ] Write the scoring code inside the repository. x5_claim.py imports from a scratch folder. Before registration the code must give 'no pass' on made-up data with unrelated lines, with one common offset, and with 5 bad rulers in 78 places. Then fix the hashes, the seed and the MoGe-2 checkpoint.
- [ ] Check the files on the cluster: are the three Wanderland photos per scene raw fisheye files with lens terms? How many pixels does a 65 degree cut have? Do the truck laser files hold a time stamp per point? Is the picked key frame fixed by a rule?
- [x] (named in D84) Name the detector for people and vehicles. The Wanderland card describes its masks only as 'valid pixel regions', so do not count on them for people.
- [ ] Decide before registration whether Ropedia joins as a third primary set (conditions in D41). SYNS with 56 places is reported only.
- [ ] Accept in advance that MoGe-2 matters a lot: on RELLIS-3D, c is .05 with it and .85 without it. The line stays as the driver set it. The version without MoGe-2 is reported and may not replace it later.
- [ ] Rewrite the prior-work text. 2611.20518 already splits signed size error (sequence 84%, model 7%, interaction 10%) and recounts shared failures by family (6.4% of images). Cite Knutti et al. 2010 and 2612.32263 as earlier uses of the averaging argument. Correct the DIMED row in FINAL_REPORT.md, which lists signed agreement as fully open.

# Judge's note

**Ruling: do not register yet.** The claim is worth testing in a narrower form. The slots need the cluster, and two versions of the plan exist. I used exposed place errors and made-up data only; no fresh file was opened. My scripts are j1.py to j6.py in /private/tmp/claude-501/s/926784174036/scratchpad/judge1/ .

**Checked and true**
- **The old marks can pass falsely.** With 78 places and no place-by-place sharing they pass in .87 to .91 of runs with one common offset (.7 of the spread), 1.00 with five bad rulers, and .27 to .46 with two unrelated families. With the new marks these are 0 (common offset), .04 (bad rulers) and 0 (two unrelated line averages).
- **Text and code define c differently.** On RELLIS-3D it is .61 with four models and -.02 with five.
- **Outside sources:** the 12 ms camera-laser gap, the numbers from 2611.20518, and A2D2 in the training lists of MoGe-2, UniDepthV2 and UniK3D. Five of A2D2's six cameras are the model TruckScenes uses, so I write "same camera maker". I did not open Knutti et al. The page of 2612.32263 does not say its errors are signed.

**New findings**
- **The lead's box shows the wrong lines.** Its numbers (.58, .58, .46, .50) belong to lines without MoGe-2. The proposed lines give .52, .54, .58, .51. The box leaves out KITTI (-.30) and RELLIS-3D (.05), where the claim fails.
- **"Judge only with set averages removed" is not harder, as its author says.** On KITTI-like roads it lifts that mark from 0 to .93. So I require both versions.
- **With only two lines, refutation at .15 is hard to reach.** Fully unrelated lines would be refuted in only .26 (78 places) to .46 (121) of runs. At .25 it is .63 and .82, with at most .01 false refutations at a true c of .3.

**On the .10 bar:** a bar chosen after seeing exposed numbers is lawful on fresh data. I keep .15 because even there averaging still brings 24 of the 29%.

**Changed or rejected**
- **Rank mark:** .15, not .25. With M1 in place, .25 only costs power.
- **Floor of 40 Wanderland groups:** it was computed for many model pairs. With two lines, 40 groups pass in only about .35 to .4 of runs at tau .02, so the floor is 60.
- **"Places within 5 km":** neighbours can chain along a road into one huge group. I use fixed map cells.
- **Growing see-through window:** not needed. One vote per grid cell already gives .015, against .013 with the window, in made-up rooms with points 50 mm apart. It can serve as the strict filter in 5(a).
- **16-pixel cells and at least 200 cells:** replaced by a 48 x 36 grid, which is the same share of the photo in both sets.
- **Removing labelled moving objects on trucks:** dropped. 12 ms at 25 m/s is .3 m.
- **Separate report for places near Munich and Ingolstadt:** dropped, too few places.
- **All fixes to the old mark A2:** void, because A2 is gone.

All easings are named in section 11 of the protocol.

# Summaries of the three attackers

**statistics.** The plan can be repaired before registration, but as written it can pass falsely. Two cases do it: one constant offset shared by all models (.90 of runs at .7 of the spread), and five bad rulers in 78 places (.91). An added mark on rank correlation between models over places brings both to .00 and costs almost no power on DDAD-, iBims-1- or ZEDD-like data. Text and code also define c differently (five models against four), which flips RELLIS-3D from pass to refuted. The estimators are nearly unbiased, and fewer than 85 Wanderland groups is fine down to about 40. The claimed power of .95 holds only if trucks behave like DDAD; if they behave like KITTI or RELLIS-3D it is about 0. The refutation rule, the truth correction and the words 'then stops' need small fixes.

**truth.** The plan is worth running, but ruler errors could fake a pass. The truth bound must be measured on never-scored scenes from the same devices, not on training data. A1 should be judged with each model's set average removed and a safer correction, and A2 needs a correction too. TruckScenes needs the same-side laser and per-point motion correction, because a 12 ms lag alone gives .03 to .05. Wanderland needs a see-through filter that widens for near surfaces and photos made from the raw fisheye files. Scoring an ordinary 65-degree cut stops one wide-lens mistake from counting as many. Four of the five models learned, directly or through starting weights, from A2D2, which uses the same camera model in the same region as TruckScenes, so the 'no model was tuned on' wording must go. With these changes A1 still passes on exposed-like driving places with chance .85 at ruler error .02 and .99 at .01, but only .47 at .03. A2, A3 and the full pass chance were not re-simulated.

**novelty.** Claim 1 should not be registered as worded. DIMED (2611.20518) already shows shared, signed size errors across model families, and Knutti et al. 2010 already ran the same averaging-saturates test on climate models. The plan covers two model lines, not five independent models, and never measures where averaging stops. One common camera offset would pass all its marks. What still looks new is narrower: signed size errors shared between two model lines, place by place, on fresh laser places, with the measured cost to averaging. I propose six amendments: reword the claim; compare line averages and keep the .15 bar; require a pass after removing the set mean; drop A2; fix the prior-work section; print the true-camera number and claim no cause.


# Added by the lead, 2026-12-23
- [x] CONFIRMED (D56). The last judge confirms or rejects the lines without FoundationGeo (D48). On exposed photos without camera this changes little (c: NYUv2 .57 to .47, KITTI -.33 to -.32, iBims-1 .73 to .69, DDAD .60 to .64), with the true camera it changes KITTI from .55 to -.28.
- [ ] `code/x6_score.py` was written for the old line table: change it before review ends.
- [x] Done in 9ca7b80. Correct FINAL_REPORT.md: the DIMED row, and every sentence that calls models independent.
- [x] 60-minute groups in Wanderland: 106 among the 169 picked scenes, counted by the dataset session from the public camera files and recounted by the lead (`groups/wanderland_groups60.json`). Group g008 (one scene) is dropped, because it was shot 12.6 minutes after the one scene we had opened: 168 scenes, 105 groups.
- [x] Third primary set: none (D49). Xperience 2 stays closed for later.
- [ ] Ruler error: only `code/x6_truth.py` fills the slots of section 5, and only on unpicked scenes chosen by its `pick` command (D51). A second script may check it on the same scenes.
- [ ] **Added 13:15 EST, needs a ruling before any ruler is measured. Truck ruler scenes.** The dataset session reports from the public tables: of the 60 unpicked non-motorway scenes chosen by hash, 36 lie at one spot (33 at one truck terminal), and the 60 cover only 14 places over 1 km apart. All unpicked non-motorway scenes together cover 26 places. A bound that treats 60 scenes as separate is too tight. Proposal: one scene per place, all 26, plus 34 unpicked motorway places (154 exist). Question for the judge: may motorway scenes stand in, although speed makes the time error between laser and camera larger there?
- [ ] **Added 13:15 EST, needs a ruling. Wanderland photos.** The three downloaded photos per scene are the makers' straightened ones (800 x 800, 90 degrees), not the raw fisheye files that section 4 names. A 65-degree cut of them has 510 x 382 pixels. Raw twins (3040 x 4032, four lens terms per photo) give about 1520 x 1140, with corners stretched about 1.6 times. Which one carries the marks, and is the other reported beside it?
- [ ] **Truck map cells:** 78 places lie in 57 cells of 5 x 5 km (grid from 0; other grid positions give 50 to 57). Minimum 30 met. The power was computed for 78 units.
- [ ] **Roof lasers** (Ouster OS0) are rated 35 m on dark targets, the side lasers 200 m. Part (c) of section 5 says little beyond about 35 m.
- [ ] The 40 Wanderland ruler scenes fall in 26 sixty-minute groups that also hold scored scenes. None is itself scored.
- **Lead's recount, 13:16 EST:** the figures above are right. Two more facts. (1) None of the 78 scored places is tagged "terminal", but 66 of the 125 unpicked non-motorway scenes are. (2) For bell-shaped errors the upper 95% bound is 1.18 times the measured value with 60 separate places, 1.30 with 26 and 1.46 with 14.
- **Lead's proposal for the truck ruler, sent to a judge before any measurement (D55):** use all 125 unpicked non-motorway scenes; squares averaged inside a place, the 26 places equal, bound from redraws of places; motorway places measured and printed apart, in no bound.
- **Settled by the lead (D55), no change of the plan's text needed in substance:** the raw fisheye twins of the three Wanderland photos carry the marks, because section 4 already says "made from the raw fisheye files". The makers' straightened photos (510 x 382 after the cut) are reported beside them.
- **After the last judge (13:21 EST, D56):** his open points stand in `CLAIM2_RULING.md`, section 1. `code/x6_score.py` must be changed for the new M3, four mark models, new rows of section 8 and the table of section 9a, then reviewed again.
- [ ] Depth Pro 2 giant in section 9a: it needs Apple's research licence, which only the owner can accept. Until then it is left out and the text says so.
- [x] **13:23 EST, D57. Three scored truck places are dropped** (`groups/truck_dropped.txt`): a format check of the dataset session had read their laser and compared it with photo edges at 12:06. No depth model was run and no rule was changed by it. Left: 75 places in 55 map cells (50 rural, 13 residential, 10 city, 1 parking, 1 other), recounted by the lead.
- [ ] **`pick` in `code/x6_truth.py` hashes the plain scene name; the plan's rule is sha256 of "x6ruler:" + name.** The Wanderland list that counts is `groups/wanderland_ruler40.json`, made with the right rule and committed before. `pick` must take the list from a file or use the same rule. It must never return the opened scene. For trucks the judge of D55 names the scenes.
- [ ] **For the reviewer of `code/x6_truth.py`:** make one laser 2% long in the made-up scenes and check that part (c) returns 2%. The dataset session's first script dropped the worst points there and looked too good. Read by the lead: `change` picks neighbours by pixel and compares depths only inside the same cloud, so this fault is not expected.
- [ ] The dataset session's second script (`truth_err.py`, sha256 05141fba...) reads only folders named `ruler_only`. It is reviewed together with `x6_truth.py` and may then serve as a second measure on the same scenes.
- **After the ruler judge (13:31 EST, D59).** `code/x6_truth.py` must change as listed in `RULER_SCENES_RULING.md`, part 1: scene -> place list; squares inside a place, places equal, places redrawn; larger of two bounds; stop under 20 places, cut bands under 10 or with an unreadable bound; part (c) up to 40 m; slots from the new part (a) only, the old form printed beside; no `pick`. Then a new review with a made-up case for each rule.
- [x] Roof laser rating checked in the dataset paper (2407.07462, Table 2 and section 3.1, read 13:32 EST through a page reader): four Ouster OS0, 64 layers, 35 m at 10%; two Hesai Pandar64 in the corner modules, 200 m at 10%; all 10 Hz. The revision of the OS0 and the range accuracy of both are not stated.
- [ ] The same paper says that the cabin's roof lasers are tilted down for blind spots, and (appendix A.2) that laser and photo match only in static scenes, because of small timing differences and the rolling shutter. So check for part (c) how many cells the roof lasers fill at 20 to 40 m, and for part (b) that moving vehicles do not drive the fit.
- Scene -> place list for the ruler scripts: `groups/ruler_places.csv` (125 truck scenes in 26 places, 40 motorway scenes printed beside, 40 Wanderland scenes in 26 groups). The first commit of this file (61e46dc) lacked the Wanderland rows.
- [x] **Wanderland groups checked (13:34 EST).** `groups/wanderland_times335.json` holds the photo times of all 335 scenes. The lead's own recount gives 121 groups in all, 168 scored scenes in 105, the 40 ruler scenes in 26; no group number differs from the committed files, and no scene is in both lists. All 26 ruler groups also hold scored scenes. Closest calls to the 60-minute rule: gaps of 59.8, 61.2 and 61.7 minutes.
- [x] D55's open question which truck scenes measure the ruler: all 125 non-motorway scenes, 26 places.
- [ ] **13:45 EST, D61.** `code/x6_score.py` must also print the average against each of the two lines alone (root mean square, 95% interval), and call the old "gain" a cut against the pooled error. To be added after the review that is running now, then a short check.
- [ ] `code/driver_x8/x8_odds.py` still draws 78 truck places; run again with 75 places in 55 cells before any odds are printed.
- [ ] **Added 14:08 EST (D69), before any photo is used.** `code/x6_truth.py` must also make the truth for the uncut photos (TruckScenes: published photo; Wanderland: the makers' 90 degree photo) for the row "wide originals". Section 9 gets one sentence that names them.
- [ ] **Added 14:08 EST (D68).** Three stops in `code/x6_score.py`: equal errors of two models, camera run equal to the run without camera, SHA-256 of the committed photo table in the slots.
- [ ] **Added 14:12 EST (D70), needs the ruling of `wf_9d7be8e7-915`.** Which photo carries the marks for the 51 scored scenes stored at quarter size; does the ruler error, measured on 1 such scene of 40, hold for them; which row of section 9 shows the effect.

- **(14:49 EST, D79) Shape check in the prediction step.** UniDepthV2 returns a map one pixel wide for some photo sizes. The planned cuts (4k x 3k pixels) are not hit, but the step that makes predictions must stop if any model's map has another shape than the photo, instead of stretching it. Add a self-test case.
- **(15:06 EST) The current list of what blocks registration is `BLOCKERS.md`.** Older boxes above are kept for the record.
