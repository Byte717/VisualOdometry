# Two fresh readers of the new sentences of draft 9 (2026-12-24, before 20:32 EST)

Word for word. All points taken over, some in other words. After these changes nobody but the lead has read the sentences again.

## Reader A

**A1 (too strong).** S8: "The test does not tell whether the missing sides, the shape of the photo or its larger picture inside the model does it."
- Fault: The run had one more cut that points against a simple reading of "the cut does it", and the paper never mentions it. The strip S36 is as wide as the cut photo but keeps only the middle 60% of the height. On the same pixels with the camera it leaves the error almost where the whole photo has it: -.086 whole, -.078 strip, -.031 cut (after.out.txt, "middle rows only"). My recount from the raw points gives strip minus whole +.008 [-.005, .023] with the camera and -.132 [-.152, -.110] without. So with the camera this other cut does not move the error the way the 2:1 cut does. RESULT.md says the strip settles nothing, because it also gets more tokens per pixel. That is fair, but a reader would feel misled if the run were left out.
- Proposed: What in the cut does it stays open: a flatter strip of the cut photo moves the error, on the same points, by −.132 without and by only +.008 with the camera.

**A2 (too strong).** S8: "This is .87 [.75, 1.03] and 1.00 [.90, 1.11] of the difference between the two ways; smaller effects of the other steps partly cancel."
- Fault: Two things are hidden. (1) Without the camera the step from 1,800 to 3,600 tokens is not small: -.028 [-.033, -.023], a third of the whole difference of -.082. It is masked by the turn (+.016). A reader takes .87 to mean that everything else makes up .13. Draft 8 gave a token effect (.016 and .007, 10 photos); draft 9 removed it and gives no new one. The numbers 1,800 and 3,600 appear nowhere in the paper. (2) The difference itself is not printed. A reader who takes it from Table S6 (photos equal) gets -.085 and +.079, so shares of .84 and 1.05, not .87 and 1.00.
- Proposed: This is .87 [.75, 1.03] of the whole difference of −.082 and 1.00 [.90, 1.11] of +.083; 3,600 instead of 1,800 tokens add −.028 and −.012, the turn +.016 and −.002.

**A3 (unclear).** S8: "(mean of four comparisons, each photo scored on all its measured points, drives counted equally)" and "on the same measured points, from the whole photo to its middle part, by −.079 [−.092, −.068] and +.081 [.071, .092], while the change of the scored points gives +.003 and +.002"
- Fault: The four comparisons are never named, so the reader cannot know what was averaged. The two parts then do not add up: -.079 + .003 = -.076, not the -.071 printed just before. The reason is that the parts come from only two of the four comparisons, those without the turn, and the text does not say so.
- Proposed: "(mean of four comparisons: with and without the turn, at 1,800 and at 3,600 tokens; all measured points, drives equal)" and "on the same measured points, in the two comparisons without the turn, by −.079 [−.092, −.068] and +.081 [.071, .092], while the change of the scored points gives +.003 and +.002"

**A4 (too strong).** S8: "On the cut photos the constant does its harm at points nearer than 12 m, about half of all; beyond 18 m it helps on most of the 40 photos there too."
- Fault: The fact behind this is missing. With the camera MoGe-2 is not right on the cut photos: points under 8 m come out too far (+.106 [.081, .131]) and points beyond 30 m too near (-.118 [-.151, -.086]). These cancel in the median. RESULT.md says this plainly ("MoGe-2 with the camera is not 'right' on the cut photo"), the paper does not. Section 5.5 still says "right on average on the cut photos (−.001)", so a reader will believe that the cut plus the camera gives correct depth.
- Proposed: On the cut photos points under 8 m come out too far (+.106) and those beyond 30 m too near (−.118): the constant harms points nearer than 12 m, about half of all, and helps beyond 18 m.

**A5 (unclear).** S8: "It holds for one model, one car and 40 photos that we had used before. For the other models we have no such run."
- Fault: 31 of the 40 photos are from one day (2011_09_26; I counted them in the file names). The narrow intervals cover only the choice among 28 drives, so the reader should know that most of these drives share day, light and calibration. RESULT.md says it, the paper does not. The last sentence repeats "one model" and can make room.
- Proposed: It holds for one model, one car and 40 photos that we had used before, 31 of them from one day.

**A6 (unclear).** S8: "A given camera changes the depth of every point of a photo by the same number of metres in MoGe-2, on average by +.37 m on the whole photos and by +2.09 m on the cut ones."
- Fault: The reader is not told why the camera adds so much more on the cut photos, although the run shows it. Without the camera MoGe-2 takes the lens of the cut photos for much too wide: middle photo 66.5 degrees for 54.9 true, too wide on 39 of 40. On the whole photos it is 84.4 for 81.4, too wide on 27 of 40. This is the most useful fact for someone who knows these models, and without it the 2.09 m looks arbitrary. It fits in the paragraph already marked as description.
- Proposed: Without the camera MoGe-2 takes the lens of the cut photos for too wide (middle photo 66.5 degrees for 54.9; whole 84.4 for 81.4). A given camera moves every point of a photo by the same metres, on average +2.09 on the cut and +.37 on the whole photos.

**A7 (unclear).** 5.5: "We ran MoGe-2 on these 40 photos again with one step changed at a time, by rules fixed first: most of this comes from the cut (S8)."
- Fault: Section 5.5 has not mentioned 40 photos before, only 191 photos from four benchmarks, so "these 40 photos" points to nothing. "Most of this" is also open: it could mean the harm of the constant, the leads of the other models, or the error of MoGe-2. The share was measured only for the error of MoGe-2.
- Proposed: We ran MoGe-2 again on the 40 photos of KITTI, one step changed at a time, by rules fixed first: most of the change in its error comes from the cut (S8).

**A8 (unclear).** S8: "With the true camera and our score, the constant helps on these whole photos (38.4% [30.7, 45.1]; ...)"
- Fault: "Our score" is ambiguous. A few lines above, "ours" is the older uncut run with the other score (ln of the ratio of medians). What is meant is the score of section 3.1. The setting of 3,600 tokens is missing too, so the reader cannot see why this says 38.4% and −50.2% where the text above says 36.5% and −50.1%.
- Proposed: With the true camera, 3,600 tokens and the score of section 3.1, the constant helps on these whole photos (38.4% [30.7, 45.1]; ...)

**A9 (small).** S8: "The error of all 40 photos moves in these directions."
- Fault: This count comes from after.py, which was written after the result was known. It stands in the paragraph of results by fixed rules without a mark. The next paragraph marks such things, this one does not.
- Proposed: The error of all 40 photos moves in these directions (counted afterwards).

**What reader A checked.** Read: the full diff; sections 3.1, 3.2, 5.4, 5.5, 6, 7, S4 (new text) and S8 of the draft; SPEC.md, judge.out.txt, after.out.txt, RESULT.md; rows N560 to N582 of NUMBERS.md; code/x17/after.py and the first part of steps.py; results/x17/log.txt and part of records.jsonl.

Every number in the new sentences of 5.5 and S8 agrees with judge.out.txt or after.out.txt.

Recounted from the 40 raw point files and records.jsonl with my own short script:
- 40 photos, 28 drives, 31 photos from 2011_09_26.
- Error on the cut photo with the camera: +.106 under 8 m, −.118 beyond 30 m.
- Effect of 3,600 instead of 1,800 tokens on the whole photo: −.028 and −.012.
- Strip against whole photo on the same points: −.132 [−.152, −.110] without, +.008 [−.005, .023] with the camera. The cut on those same rows: −.075 and +.055.
- Field of view without the camera: too wide on 39 of 40 cut photos and on 27 of 40 whole ones.
- Difference between the two ways with photos equal: −.086 and +.079; with drives equal −.082 and +.083.
The two strip differences and the counts of too-wide photos are not yet rows of NUMBERS.md. The strip levels themselves are in after.out.txt.

Found in order: rules fixed first is said, and that the two older results were known; the distance paragraph is marked as looked at afterwards; no claim is carried to other models or benchmarks; sections 3.1 and 3.2 have no new sentences and do not conflict with the new ones; the new sentences in S4 are clear.

Not checked: the rest of the draft, the interval of every printed number, and the older comparisons of S8 (N543 to N566). No depth model was run, nothing was searched online, no file was changed.

## Reader B

**B1 (wrong).** S8, "Were the published runs fed like this?": "With the true camera we checked KITTI only: there our run on the cut photos gives the published errors to within .0003 (middle photo of 40)."
- Fault: Not true. experiments/R2/parity.json, which is cited in the comment of this same paragraph, also holds the true-camera check on TUM-Ref (215 photos, cut by the loader). All five models of section 3.2 pass there, plus the MoGe-2 with normals. The middle differences are: moge2/K .0004, moge2_normal/K .0003, foundationgeo/K .0004, metricanything/K .0003, unidepth_v2/K .0002, unik3d/K .0002. A_RESULT.md says "both regimes: all 12 pass". The sentence therefore understates the evidence and contradicts its own source. The KITTI number (.0003, 40 photos) is right.
- Proposed: With the true camera, on 40 photos of KITTI and on TUM-Ref, our runs on the cut photos match the published errors to within .0005 (middle photo).

**B2 (unclear).** S8: "With the true camera and our score, the constant helps on these whole photos (38.4% [30.7, 45.1]; the mean size of the error falls from .089 to .055) and does harm on the cut ones (−50.2% [−88.1, −20.6]; it rises from .036 to .055)."
- Fault: The numbers are right, but a condition is missing: they hold for 3,600 image tokens only (W36, C36; row N574 says so). The paragraph before gives means over 1,800 and 3,600 tokens, so a reader will assume the same here. At 1,800 tokens the cut photo gives −35.7% [−70.1, −7.6] and the whole one 41.9% [33.0, 49.6]; the signs are the same. The metres and the values by distance later in the paragraph are at 3,600 tokens too. "Our score" is also ambiguous: S8 has just said that our older runs used another score (ln of the ratio of the two medians). The score of section 3.1 is meant.
- Proposed: With the true camera, 3,600 tokens and the score of section 3.1, the constant helps on the whole photos (38.4% [30.7, 45.1]; mean size of the error .089 to .055) and does harm on the cut ones (−50.2% [−88.1, −20.6]; .036 to .055).

**B3 (unclear).** S8: "So with the camera the cut moves near points most: by +.179 [.162, .195] under 8 m and by −.009 [−.022, .004] beyond 30 m."
- Fault: The unit is missing right after two values in metres (+.37 m, +2.09 m), and the sentence starts with "So". A reader will take +.179 and −.009 as metres. They are changes of the signed error in ln depth (after.out.txt, W36 to C36, same pixels).
- Proposed: So with the camera the cut moves near points most, in ln depth: +.179 [.162, .195] under 8 m, −.009 [−.022, .004] beyond 30 m.

**B4 (small).** Section 5.5: "We ran MoGe-2 on these 40 photos again with one step changed at a time, by rules fixed first: most of this comes from the cut (S8)."
- Fault: "These 40 photos" points to nothing. Section 5.5 has named only "191 of these photos, from four benchmarks" and KITTI; that KITTI has 40 of them is said only in S8.
- Proposed: We ran MoGe-2 on the 40 KITTI photos again, one step changed at a time, by rules fixed first: most of this comes from the cut (S8).

**B5 (small).** RESULT.md, Cost: "25 s of a GPU for the test with a made-up picture, 162 s for the photos: 3.1 minutes."
- Fault: The stored log (results/x17/log.txt) gives 21 s for the test (20:17:42 to 20:18:03) and 162 s for the photos (20:18:12 to 20:20:54). I found no stored source for 25 s. If it is Slurm's own time, the file should say so. The total stays 3.1 minutes (183 s).
- Proposed: 21 s of a GPU for the test with a made-up picture, 162 s for the photos: 3.1 minutes.

**What reader B checked.** **Programs run again**
- `judge.py` on `results/x17/records.jsonl` and `after.py` on the 40 raw point files give both stored outputs back, byte for byte.
- My own separate count from the records and raw points gives the same differences between the two ways (−.082 / +.083), effects of the cut (−.071 / +.083) and shares (.87 / 1.00).
- 40 of 40 photos and 28 of 28 drives move in the stated directions, for the mean of the four comparisons. In each single comparison it is 39 or 40 of 40.
- Leaving out one drive keeps the share at .82 to .89 and .98 to 1.04. A mean over points gives −.069 and +.080. 31 of the 40 photos are from one day.
- The added metres are +.37 and +2.09. The constant's harm on the cut photos sits under 12 m (share of points .51), is about zero at 12 to 18 m, and turns into help beyond 18 m (31 and 36 of 40 photos).
- Tokens per pixel: 1.65 to 1.66 on all photo sizes. Every measured point was scored in all settings. There are 960 records.

**Numbers in the text**
- Every number, sign and interval in the new sentences of 5.5 and S8, in RESULT.md and in rows N567 to N582 was compared with `judge.out.txt` and `after.out.txt`. Apart from the faults listed, all agree.
- One value is a hair off and not worth a change: RESULT.md gives \"−.073 to −.061\" without the camera, while the 8 to 12 m bin is −.074.
- I could not check the \"218 printed numbers compared\" or what the two reviewing agents did beyond what SPEC.md and RESULT.md say.

**Order of events in S4: right**
- By the commit times of 24 December: measured depth (S7) 14:47, DIODE 16:25 to 16:39, programs for the cut photos 19:10, HAMMER rules 19:13, recounts and two blind checkers 19:28, draft 8 19:36, X17 rules 20:17:34, X17 jobs 20:17:42 and 20:18:12, result 20:27.
- \"Last of all\", \"rules fixed before\" and the next point, \"Two checks came last before that\", all fit.

**Contradictions**
- I searched the draft for cut, uncut, fed, feeding, camera, last, afterwards, no depth model, never ran, not run, tokens, own runs and Table S6. I read the matching lines in the abstract, 1, 3.2, 4.1, 4.2, 5.1, 5.2, 5.4, 5.5, 6, 7, S2, S4, S5 and S8.
- The only contradiction is the \"KITTI only\" sentence against its own source, listed first.
- The statements that no depth model was run concern the two new sets, and they stay true. The S8 sentence with its KITTI exception is right.
- 38.4% and −50.2% beside 36.5% and −50.1% of the older comparison is no contradiction: the settings and weighting differ.

**Outside the paper's text**
- The draft's comments cite D145, but DECISIONS.md ends at D144.
- CURRENT_STATE.md still says the KITTI run waits for the owner's yes.
