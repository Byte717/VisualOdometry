**Lead, 2026-12-23:** accepted. Filed before K2 was scored. Built only after K41 passes.

**AMENDMENT 1 to K1b. Stands alone; replaces K1's arms, statistics and marks, and steps D2 to D5 where they differ. No mark is lowered.**

**Start** after K41's PASS and an independent code review. One scoring run.

**Data.** K41's hosts, objects and places, one object a picture. C1 training sites only, asserted. K1's canvas, no focal given. MoGe-2, UniDepthV2, UniK3D.

**Arms**
- **0:** untouched hosts and donor photos.
- **1:** object put back in place, same code (MoGe-2, code check only).
- **2, copy:** a second copy elsewhere in its own photo. Controls cut, missing shadow, object difficulty.
- **5, main:** object in the foreign host.
- **8, CutMix:** arm 5's patch, same size and new depth, at a random place in that host, painted in front (first object, MoGe-2).

Not read: tile sizes, arms 3, 4, 6, 7, 9, "full against border", K20.

**Measures.** r = ln(prediction/truth), medians over known pixels.
- *in*: shrunken mask. *band*: 7 to 42 px outside the mask, above the object's lowest 20%, original object left out. *foot*: host pixels within 42 px of the foot point and within 5% of Z_T. *out*: at least 7 px from the object.
- Gd, G2, G5: r in minus r band in arms 0, 2, 5. **G0: r foot minus r band in the untouched host**, same band as arm 5. This is the host's own error across that step.
- R: G minus a cubic fit on its true step, per model; one fit for Gd, G2, G5 together, a separate one for G0.
- X = |G5| − max(|G2|, |G0|) per picture; X_R the same with R.
- Average within host site, sites equal, families equal; only families with 40 hosts. 95% intervals: 2,000 draws over host sites and donor places.

**Not read** (nothing opens, no repair): arm 1 shifts *out* by more than .003 (median); or mean|G2| − mean|Gd| ≥ .03.

**Q1, MoGe-2**
- PASS: X and X_R ≥ .03, intervals above 0, on average and in each of 3 families, PanoInfinigen among them (MoGe-2 trained on most others). Also X_R ≥ .03 in the half with the smaller look gap (mean over channels of |ln(mean donor colour / mean host colour)|).
- KILL: mean|R5| − max(mean|R2|, mean|R0|) has its upper end below .03.
- Else "not shown".
- Without 40 ARKitScenes hosts, or with their X_R below .03: every result is labelled "rendered photos only".

**Q2, shared.** Mean rank correlation of the three model pairs, within family. PASS: G5 ≥ .30, R5 ≥ .15, R5 at least .10 above both R2 and R0; all intervals above 0.

**Q3, foreseeable.** K1's trees predict MoGe-2's G5 from true step, covered share, object height in pixels, Z_T, Z_T/Z_A, host median depth, row, relief, focal ratio, look gap. Five folds; no place on both sides. PASS: R² ≥ .10 and ≥ .05 above the true step alone.

**Travel, MoGe-2.** Regress r in (arm 5) on r in of the object in its untouched photo (a_A), r out of the untouched host (a_B), ln Z_T, ln Z_A, constants per host and donor family. YES: a_A ≥ .30, interval above 0. NO: a_A ≤ .10, upper end below .30. Else "not shown".

**X1.7.** Arm 8: correlation of r in with r out of the untouched host, within family. Below .30: killed.

**What opens**
- Only Travel YES opens D5. The lead decides first if the label is "rendered photos only", or if six objects cover under 10% of K41's median host.
- D5's CutMix arm: same objects, number, sizes and new depths; only the place is random.
- Q1 PASS keeps only the dense gap loss (shape, not size).
- A swapper needs Q1, Q2, Q3 and D5 passed.
- No Travel YES, no Q1 PASS: all swap ideas stop. "Killed" needs Q1 KILL and Travel NO, else "not shown". No second try.

**Meaning**
- Q1 PASS: a foreign object adds depth-step error beyond the object's and host's own. Wrong light may be the cause; never call it a size error.
- Q1 KILL: an added spread above about .08 is unlikely; smaller stays possible.
- Travel YES: size error goes with the object, not that swap training helps.
- Nothing covers photos without a visible level floor.

## Judge's note

**Build: yes, but only after K41 passes.** About 1,200 pictures for three models and 600 more for MoGe-2 take about .15 h at K2's speeds; I give .3 h with loading.

**How it was checked:** the cluster login is closed and the Mac is overloaded, so I ran no simulation. I read the attacker's scripts and checked the main claims with closed formulas. Not re-run: his Q3 and travel false-pass rates.

**Accepted from the attacker:** the old tile text passes with no real effect; the seam control does not control for a foreign object; the copy arm; the step fit; distance in the travel fit; a KILL rule of its own; only travel opens D5.

**One flaw in his text, repaired.** His host control compared covered background with nearby background. If a host's far wall is off by 15% against its floor, that error cancels in his control but not in the main arm. By formula X would then be .059 with no object effect, a false PASS. The control now compares the floor at the object's foot with the background, and X becomes −.010.

**Other changes:**
- **Separate step fit for the host control.** The object fit does not cover its range.
- **Three models, not five.** The other two decide nothing.
- **CutMix uses the same patch and the same new depth.** Only the place differs. CutMix decides nothing in K1b except X1.7; its real use is as D5's control.

**Why X uses the larger control in each picture:** it averages to zero when the main error is just the object's own error and the host's own error added together. So X is a fair but strict measure.

**Power for Q1, by formula:** true added spread .10: about 0%. At .12: 23 to 47%. At .13: 50 to 83%. At .15: 87 to 99%. KILL comes in 63 to 96% of cases at .06 and in 2 to 14% at .08.

**What the lead should expect:**
- The likely label is "rendered photos only".
- Six objects will probably cover under 10% of the picture, so D5 will probably not start by itself. The main use of K1b is then the cause behind claim 3.
- File this box before K2 is scored. If K2 was scored first, the report must say so.
- X2.13 (swap twins) loses its free test K20 and stops with the other swap ideas if neither Travel nor Q1 passes.
