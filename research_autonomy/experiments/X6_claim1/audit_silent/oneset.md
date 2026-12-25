# If the laser of one of the two sets proves unusable
2026-12-23, 21:30 EST. Read only: no fresh photo, laser file, mask or table was opened; no code, plan or list was changed. Lines "l." are those of `PROTOCOL.md`. All odds come from exposed photos and are orientation only.

## Answer
- **The plan says: no run at all.** The good set may not be run alone (l.84, l.139; endings l.231). A third set may *join* before registration (l.40); nothing says that it may *replace* one. So every way on is a change of the plan, and only the owner can make it.
- **One set alone can refute the general claim, but never show it** (l.137, l.148).
- **Advice: replace the lost set and keep the claim (option C).** Leave the good set closed until then, do not run it alone. If no replacement passes its own trial drawings by a date the owner sets: stop (option A).
- **Do now, both are free:** (1) nothing trains on OctoSense until the trucks are judged. All four X13 design drafts plan to; so far no code or result names it. (2) The owner makes the SYNS account and sends the ZOD e-mail. Both stand under "not urgent" in `ACTIVE_JOBS.md`.
- **Today neither set has passed.** Trucks: 1 of 3 trial scenes right. Walk: 0 of 1. If both are lost, only A is left for now.

## What the texts say, and where they are silent
| Case | Text | Gap |
|---|---|---|
| Reader says "wrong", no fault found | nothing is measured, the owner is asked (l.104) | none |
| Fault found, and it lies in **our** code | repair, made-up test, review (l.104) | none |
| Fault found, and it lies in **the data** | nothing | **no rule** |
| How many scenes prove a set bad, or good | four trial scenes for both sets, one of them on foot | **no rule.** The 166 scored walk scenes have 11 lens sets (probably scanners); the trial saw one scene |
| A repair is tried on the same four scenes that showed the fault | D102: "a new dry run with new readers" | **no scene is left that the repair has not seen** |
| Near bands bad, far bands good | bands with a bad ruler bound are cut (l.77) | not reachable: after a "wrong" no bound is measured. By `tau.md` the bound may not even see such a misfit |
| Paper, ending E | nine reasons for "no run" (endings l.58; plan l.156) | **none fits.** And two sentences of 5.2 would be false: "We therefore measured it first (Table 2)" and "Its see-through part was also read from the laser of the places to be scored" |
| Ruler step | measures both sets in one look and keeps both numbers (`x6_tau.py` l.4, l.217) | whoever decides later already knows how good the good set is |

`endings_test.py` (l.153, l.246) demands exactly nine reasons and one of the false sentences. It must change together with the text.

## What the good set alone could test
The claim, marks and limits can stay word for word; only the reach shrinks to "on this set". The sentence exists already: "The claim needed both sets, so it is not shown." The lost set would be "not judged, because its laser did not lie on the photographed things".

| Good set alone, ruler bound .02 | All marks hold | Refuted | Weak point |
|---|---|---|---|
| Trucks, 75 places in 55 map cells | .23 to .35 | .50 to .67 | half 2 rests on one average per line, so on one camera rig |
| Walk, 104 groups | .51 to .55 | .05 | no second laser: a wrong scale is not seen (l.59) |

- The ranges: the exposed set FIORD counted on foot (trucks .23, walk .55) or on trucks as in the script (.35, .51). `odds.md` finds that it is no truck set. My runs and theirs agree within .02.
- **Half 1** (errors rise and fall together from place to place) rests on many places and can be tested honestly on one set. In made-up sets with unrelated errors it never held (0 of 200, for 56, 75 and 104 places). With five places whose laser is off by a factor of 2 it held in .10, .04 and .005: few places and a bad laser do not go together.
- **Half 2** (averaging gains less) is weak on the walk alone. Made-up example: half of the error shared, set averages -.07 and +.03. If the cloud is 3% too long, c rises from .22 to .33 and all marks hold in .31 of the runs instead of .07. Half 1 does not move.
- It would be the only run: "never in two runs" (D41). The lost set could not follow later.

## Sets already looked at that could take the place (`DATASET_CANDIDATES.md`)
| For | Set | Good | Against |
|---|---|---|---|
| Trucks | **OctoSense** (car, US East Coast), on ilab3, MIT | 371 drives, about 150 centres over 2 km and 76 over 5 km apart (before 20 drives are left out); a sample looked at by our dataset session fitted trees, kerbs and houses; two colour cameras: a second check of near distances without a depth model | "training for good" (D27, D28); accuracy not stated; 61 scans added up; no second laser; makers: "LiDAR noise can leak into the depth GT" |
| Trucks | **ZOD** (car, 14 European countries) | over 500 places, three lasers | the owner's e-mail, unknown wait; 120° fisheye; no file seen |
| Walk | **SYNS** panoramas (tripod, England) | survey laser, .4 to 9 mm; laser and camera on one tripod, on average 5.8 mm apart, about 3 px at 2 m (the walk photos were off by up to 150 px) | the owner's account; 69 sites, only 9 above the minimum of 60 and under D41's 70; D41 counts 56 and says "reported only"; much foliage; the pictures are the source of a public benchmark; no file seen |
| Walk | Xperience 2, on ilab3 | open, on disk | 56 groups, under the minimum; hand-held scanner, so the same risk; no accuracy; closed by D49 |

Too few places or no laser: forest scans (2 areas), GrandTour, MuSoHu, Rohbau3D, EgoDepth-Bench, InSpaceType. Realsee3D (1,000 homes) needs a signed agreement, and its photos are small (65° cut about 324 px).
**So: a lost truck set can be replaced from the disk. A lost walk set cannot be replaced by any open set.**

## Three options
| | Cost and time | What it can prove |
|---|---|---|
| **A. Stop** (ending E) | no GPU; one new reason, two sentences out, test changed, one review | nothing about new places. Loses nothing: the good set stays fresh |
| **B. Good set alone** | code of ruler, table, score and endings changed (all demand both sets) and reviewed; the last such round took about 4 hours (15:12 to 19:07). Uses up the good set | "holds on this set only" or "refuted". Never the claim |
| **C. Replace the lost set** (advice) | new list, cut, laser code, trial drawings, ruler, review. The present code for both sets took from 12:47 to 19:07 by the log, so expect a similar span with OctoSense. ZOD and SYNS: plus an unknown wait | the full claim, or its refutation. Both sets pass: about .13 to .17 with OctoSense, .12 to .16 with SYNS (now .14 to .18) |

Why not B: it spends the last good laser set on a test that cannot show the claim, and on trucks it is refuted more often than not. Asking only half 1 helps little (.27 to .38 on trucks).

## What the owner must decide
Best before the ruler step (runbook step 5), at the latest before "REGISTERED". Never after a score.
1. A, B or C, for each set that could be lost, and the last date for C.
2. What proves a set good or bad: laser and photo only, never a depth model. Proposal: today's rule (one "wrong" stops), but on scenes that nobody has opened and that are in no list. Walk: one scene per lens set, from the 71 free first-release scenes, about .9 GB each (our lists do not say which lens sets these cover; three of the 11 have only one or two scored scenes). Trucks: the 252 free scenes are all motorway, good enough for a check of geometry.
3. A lost set stays out of this run, also if it is repaired later.
4. Marks (.15, .25), ruler limit (.025) and minimums (60, 30) stay as they are.
5. The new reason, for plan section 8 and ending E. Proposal: "in {{n}} of {{m}} trial scenes of {{NAME}} the laser points did not lie on the photographed things, and we could not repair this".
6. For C: which older decision is lifted (D27 and D28 for OctoSense, D41 point 3 for SYNS). Places, photos, trial and ruler scenes are drawn by a fixed seed before any photo is opened.
7. Section 11 and the paper say openly that a set was replaced or dropped after the trial drawings, why, and that no depth model had seen a fresh photo.

## Not checked
Whether the fault lies in the data at all (the hunt still runs). OctoSense with two readers: near things, view angle, how many places keep enough truth. SYNS and ZOD: no file seen. Odds for replacements assume that they behave like the exposed sets.
Sources: OctoSense card https://huggingface.co/datasets/anthonytec2/OctoSense ; SYNS paper https://pmc.ncbi.nlm.nih.gov/articles/PMC5080654/ ; ZOD https://zod.zenseact.com/download/
