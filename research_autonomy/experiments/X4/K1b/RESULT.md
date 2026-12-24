# K1b, result (scored once, 2026-12-23 15:13 EST; explanation only, D44)
**One of five questions passes. An object pasted into another photo gets a wrong depth step against its background, far beyond the errors of the object and of the host alone (Q1 PASS). It is not shown that a size error travels with the object.** No method opens, and nothing further is run.

Setup: exposed training sites of C1; 368 hosts, 614 pictures, four families; no focal given; MoGe-2, UniDepthV2, UniK3D. K1's 40 pilot hosts left out (D75); with them no verdict changes. Script md5 `359f6ff11a96c78748195def55fd47f6`, reviewed before the score (`REVIEW.md`).

| Question | Number (95% interval) | Mark | Verdict |
|---|---|---|---|
| Q1: added step error X, MoGe-2 | .195 [.144, .255] | .03 | **PASS** |
| Q1 after the fit on the true step, X_R | .156 [.108, .214] | .03, also in 3 families with PanoInfinigen | holds in 3 of 4; TartanAirV2 .066 [-.003, .185] does not |
| Q2: models share the pasted object's step error, G5 | .731 [.631, .795] | .30 | reached |
| Q2: more than for the copy (R5 - R2) | .059 [-.071, .194] | .10 | missed, so **no PASS** |
| Q3: step error can be foreseen, R2 | -.180 | .10 | **no PASS** |
| Travel: the object's own error goes along, a_A | .004 [-.535, .943] | .30 | **not shown** |
| X1.7: random place, correlation with the host's error | .250 [.077, .395] | .30 | **killed** by its rule |

**What Q1 means.** The mean size of the step error is .261 for a foreign object, .049 for a copy in its own photo, .022 for the original and .033 for the host itself. By the fixed text: a foreign object adds depth-step error; wrong light may be the cause; it is never called a size error.

**Points the lead fixed before the score (`LEAD_NOTE.md`)**
1. Travel is not a YES, so that warning is not needed. Its interval is so wide that it says nothing in either direction.
2. No KILL.
3. **The false route to a Q1 PASS is ruled out:** the signed mean of the host's own step error G0 is -.000 (limit named before: .10). Gd +.003, G2 -.011, **G5 -.211**: pasted objects come out too near against their background.
4. The "smaller look gap" half reaches .129. It leans on 28 TartanAirV2 pictures.

**Recounted by the lead** from the rows with own code (`recount.py`, `results/x4/K1b/recount.txt`): X .195 and all four families agree to the third digit.

**Limits**
- **The effect is uneven.** The median of X is .041; 24% of the weight has a step error over .3. Without the largest 10% of the pictures X is .093 (looked at after the score).
- The validity check passes narrowly: copy minus original .028 [.019, .038], limit .03.
- X1.7: the upper end .395 lies above .30. "Killed" follows the rule for the point value; a correlation above .30 is not excluded.
- Light, shadow and sharpness are not matched. A pasted object is not a natural picture.
- Only photos with a visible level floor. Real photos rest on ARKitScenes alone (70 hosts).
- All data were seen before: a description, not a confirmation.

**What follows:** D5 stays closed (only a Travel YES opens it). The swapper is closed. "Dense gap loss kept" by the fixed text means only that it is not ruled out; no prototype starts (owner's rule on side tests, D83).

**Possible sentence for the paper** (slot OBJECT_SWAP, not inserted; the draft is being edited by the code change): "This is a description on photos seen before and does not show a cause. When an object is pasted into another photo at a consistent size and distance, MoGe-2's depth step between object and background is off by .26 on average, against .05 for a copy in its own photo."

Files: `results/x4/K1b/` (`result.json` with rows, `score.txt`, `recount.txt`). Cut pictures stay on ilab1.
