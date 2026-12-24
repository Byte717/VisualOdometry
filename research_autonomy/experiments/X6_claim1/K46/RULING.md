# K46: ruling, filed 2026-12-23 13:21 EST
**K46: not built. X6.1 is closed on paper, never counted as tested. 0 GPU hours, no download. This rules over X7 section 3 and X6 sections 4.4 and 5 (X6.1).**

**Why: no outcome could be used.**

| Outcome | Would show | Would not show |
|---|---|---|
| R high ("missing") | reader and lines err together | that metres are missing. With real NYUv2 line errors and made-up readers (error .09, .12) lacking a picture cue, "missing" came out in every run, though nothing was |
| R low ("overlooked") | exact boxes avoid the lines' mistakes | that the photo holds the size |
| Lines' error falls by 5% or more with the reader | exact boxes hold size the lines do not use | that the photo holds it. In a made-up world where it does not, 10% jitter left 16.7 of 19.7 points of gain |
| No gain | nothing | that this knowledge is used up |

- A trained reader's error is a bound from **above**, like the lines' product. Two such bounds that agree prove nothing.
- At reader error .10 the 5% mark is reached in .96 of runs if its errors are unrelated to the lines', .11 at correlation .2, none at .4. Our nearest measurement (Block B, B3, 32 photos): .79.
- The labels state no licence (D51).

**Struck now**
1. X6 section 3: abstract sentence 5 and the row "Fig. 4".
2. X6 section 4.3: "If the room reader is no better than the models, class and proportions are used up".
3. X6 section 4.4: points 2 to 4.
4. X7 section 4: "A stronger one if K46 explains the cause".
5. X7 section 5: "K46 says 'overlooked'" as a reason to reopen the method search. The other two stay.

**The paper may say:** "If two lines do not misread in opposite ways, the part missing from the photo is at most the mean product of their errors. We cannot tell missing from misread alike." On NYUv2 its root is .067 without the camera, .056 with it. *(Lead, 13:28 EST, recounted: these are per photo, with each line's set average removed. As measured: .065 and .038. Per place: .053 and .044. The text must name the unit.)* **Not allowed:** "the metres are missing", "the metres are there".

**Return only as a new test, with new number and attack, if all hold:**
1. a written licence covers the labels;
2. every fact is read from the photo, none from measured boxes;
3. mark: adding the reader cuts the two-line average's root mean square error by at least 5%, lower end of the 95% interval. One weight, 0 to 1, fitted on other sites. NYUv2 site = file number divided by 8, rounded down (157 sites). Photos without an answer keep the lines';
4. simulated power is at least 70%, at error and correlation measured beforehand.

**Easing, named:** mark 3 is easier than the driver's "reader's error below the two-line average".

# Judge's note
**Verdict: do not build K46.** The attacker is right that it breaks. I go one step further: his repaired version cannot be used either.

**What I checked myself**
- I reran all six of his scripts. The numbers I compared with his report agree: shared part .056, two-line average .060, 34% and 16% false claims with 8 and 20 buildings, twin rise .0025.
- My own script uses the real NYUv2 line errors with the true camera and made-up readers. When the readers lack a picture cue, "missing" came out in 150 of 150 runs at reader error .091 and again at .119. Nothing was missing in that world.
- **His 10% jitter does not protect.** I put a size cue in one exact ratio that the photo does not show. Without jitter the gain is 19.7%. With 10% jitter it is still 16.7%, and the 5% mark is reached in .99 of runs. At 20% it is 11.2% and .78. His own test removed the cue fully, which is not what a 10% jitter does.
- **His 5% mark needs a reader whose errors are nearly unrelated to the lines'.** At reader error .10 it is reached in .96 of runs at correlation 0, .11 at .2 and .00 at .4 (80 runs each).
- Block B's B3 (real objects with size ranges) had a correlation of .79 with the ensemble. Its best weight, fitted on the same photos, gave +1.2%. That is a different reader, on 32 of 100 photos from several sets, so it is a hint and not a forecast.
- D51 says SUN RGB-D's labels state no licence. By the attacker's own seventh point that already means "drop".

**His amendments**

| No. | Ruling |
|---|---|
| 1 (delete "missing") | Accepted. The sentences are struck |
| 2 (5% mark) | Kept only as a condition for a new test. The easing is named |
| 3 (overlooked, blurred facts) | First half accepted: "overlooked" reopens nothing. Second half rejected: the 10% jitter does not do its job |
| 4, 5, 6 (fact lists, new checks, counts) | Rejected as work for a test that is not run. His facts on the twins and on buildings are right |
| 7 (out of the skeleton) | Accepted and made final |

**Useful elsewhere:** a planted change must enter before two tables are joined. Planted after the join, it also "passes" with photos joined off by one.

**Not checked:** the real labels, how much sizes vary within a class, boosted trees, building names in NYUv2, the licence itself, and closest work (no web search).

**One slip:** I first ran two of his scripts in his own folder. One rewrote his `nyu.npz`; the file is byte for byte the same as before. No repo file or git state was changed.

**Files:** /private/tmp/claude-501/s/926784174036/scratchpad/judge_k46/judge.py (my script). Copies of his scripts are in /private/tmp/claude-501/s/926784174036/scratchpad/judge_k46/copy

# Attacker's summary
K46 breaks as written. "Consistent with missing" came out in 200 of 200 runs in made-up worlds where nothing is missing, because a reader without pixels can lack the same cue that the lines underuse. "Overlooked" came out in every run where only the exact boxes, not the photo, held the size. The reader's error is an upper bound, so the two bounds can never meet. A flat learning curve also appears for readers 47 to 94% above the best possible error, and the twins check is mostly algebra. What survives is a one-sided check: does adding the reader to the two-line average cut its error by at least 5%, with box facts blurred to what a photo shows? Do it at most as an appendix check, after claim 1 and after the licence answer, and not as the paper's explanation. The real labels, the licence and closest work were not checked. Scripts: /private/tmp/claude-501/s/926784174036/scratchpad/attack_k46/cal.py, /private/tmp/claude-501/s/926784174036/scratchpad/attack_k46/worlds.py, /private/tmp/claude-501/s/926784174036/scratchpad/attack_k46/curve.py, /private/tmp/claude-501/s/926784174036/scratchpad/attack_k46/twins.py, /private/tmp/claude-501/s/926784174036/scratchpad/attack_k46/groups.py, /private/tmp/claude-501/s/926784174036/scratchpad/attack_k46/amended.py
