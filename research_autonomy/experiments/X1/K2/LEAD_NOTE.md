# K2, note of the lead after the score (15:23 EST, 2026-12-23)
**Verdict confirmed: PASS, at the smallest margin the mark allows.** I recounted all 20 values of beta_net and beta* from the stored rows with own code (`recount_lead.py`, `results/x1/K2/recount_lead.txt`): all agree with the result, three of five models are low in all four places, and three or more stay low in 62% of my own 1,000 redraws of the sites (the agent's 62%).

**How it may be told**
- Firm: an object pasted into another photo moves the scene's depth by 3 to 10% of the weight it deserves, in all five models.
- Not firm: the same for an object in its own photo (38 objects; UniDepthV2 below its limit by .2 standard errors).
- Never: "models ignore object size" or "more use of size would lower the error". The right-sized paste shows no gain.

**The three extra lines fixed before the score (`EXTRA_SLOPE.md`; report only).** Slope of the untouched photo's error on ln height minus class mean:

| Photos | MoGe-2 | MetricAnything | FoundationGeo | UniDepthV2 | UniK3D |
|---|---|---|---|---|---|
| 1. chairs and stools (104), ln Z | .02 [-.11, .08] | -.14 [-.23, -.02] | -.10 [-.32, .06] | -.16 [-.39, .04] | -.14 [-.41, .08] |
| 2. people outside MetricScenes | none exist: all 201 people are from MetricScenes video | | | | |
| 3. without lamps and potted plants (331), ln Z | -.19 [-.29, -.03] | -.24 [-.30, -.11] | -.15 [-.29, -.01] | -.16 [-.46, -.05] | -.14 [-.35, -.05] |
| 3. the same, ln(Z/f) | -.17 [-.26, -.09] | -.24 [-.31, -.16] | -.15 [-.28, -.07] | -.19 [-.37, -.14] | -.14 [-.31, -.09] |

Reading by the text: the interval of line 3 does not lie wholly above -.10 for any model, so X1.6 is **not** closed by it, and it opens nothing. (On all classes K2's own line gave -.04 to -.08; lamps and plants had hidden most of the slope.)

**What follows**
- By the mark, X1.4 (region votes for size, 8 GPU hours for its prototype) may go to its next stage.
- **It is not started.** It would be a new accuracy method, and whether that search ends is the owner's open question (D88). The driver last gave X1.4 about 1 chance in 100, it fell further after C1 failed its gate, and K1b closed the swapper that its training needs (Q2, Q3 and Travel not passed).
- The recommendation of D88 (end the search) stays the same. The owner is told about this PASS together with the question.
