# The draft as a strict reviewer would read it
2026-12-23. Read whole: `PAPER_DRAFT.md` (draft 2, with ending B) and `PAPER_ENDINGS.md`. The main test has not run, and no fresh photo was used here.
"Recount" = my own code on stored errors of photos seen before. Commit a script before such a number is printed.
Draft and endings freeze when the plan is registered, so every repair is due before that.

## A. Faults to repair first
Points 1 to 3 touch the main test itself.

1. **The state we are in has no text.** In the dry run the laser lay in the wrong place on 7 of 9 photos (D102). If no fault is found, the plan forbids every measurement (section 5). None of the nine causes in the endings (slot WHY, line 58) says this, nor does the row "No run" in section 8 of the plan. Ending E would even print something untrue: "We therefore measured it first, on scenes that would never be scored (Table 2)." Write the cause, and a form of ending E without Table 2. `code/endings_test.py` expects exactly nine causes.
2. **The 75 truck places come from only 28 recordings,** up to 8 from one. The intervals redraw 55 map cells as if they were separate, but these cells come from the same 28 recordings, and the plan's own minimum is 30 units. (Found by the methods checker, counted again by me in `groups/truck_scored.json`.) The draft names the 75 and the 55, not the 28. For Wanderland the plan prints a row "whole recording days drawn"; for the trucks it has no such row. Adding one, "whole recordings drawn", needs a ruling of the lead.
3. **Only the abstract of ending A warns the reader:** "This does not say that averaging beats the better line." The abstracts of B and C and the conclusions of A and B give the cut without this warning. No abstract says what the "pooled error" is.
4. **Line 59 leaves out the part of [1] that is closest to us.** [1] merges its 12 models into six families, and our two lines are parts of two of them. Counted by family, shared failures fall only from 7.8% to 6.4% of the photos (its section 5.1, true camera; read today). The draft prints the 7.8% alone. `OPEN_POINTS.md` had asked for this.
5. **Line 67 and contribution 3 claim too much for the constant.** RSA (arXiv 2410.02924, not cited) has a row "Global": one scale and shift for all photos, fitted on NYUv2 and tested on SUN RGB-D, or fitted on KITTI and tested on DDAD. Its models have no metric size, so "for models that already predict metric size" may still stand. (Found by the related-work checker, read again by me.)
6. **Lines 275 and 309, "two still did against MoGe-2 plus the constant":** true only because the rivals get no constant. If every model gets its own constant from the other six sets, three do. UniK3D then leads by 10.2% [.4, 19.3] (`experiments/X4/K42/RESULT.md`, column C).
7. **Line 239** calls the place part open on DIODE and RELLIS-3D. By Table 4 it is also open on ETH3D (.20 [-.49, .68]) and FIORD (.41 [-.85, .98]).
8. **Line 182 gives the gain as a number and the loss in words.** With the true camera the average gains 22.7% over MetricAnything, but it is 26.7% [16.7, 39.4] worse than UniDepthV2 alone (N315).
9. **Not in the draft at all:** the settings of the Uni models, which are not the makers' (D97); our repair of UniDepthV2's code (D79); the dry run and what was opened after it (D102); the licence of MoGe-2 itself, CC BY-NC-SA 4.0 (D9). S7 speaks only of the average of four models.

## B. The five strongest reasons to reject

### 1. The general question is answered before the test starts, and the test cannot change the answer
**Place:** 4.2 "What we knew before", Table 4, all endings.
**Attack:** In Table 4 c runs from -.32 to .69; four sets hold and two refute. So "it depends on the data set" is known. What a new set shows depends on which old set it resembles. At a ruler bound of .02, redraws of ZEDD hold in 100% of runs, KITTI and RELLIS-3D are refuted in 100%, and ETH3D and DIODE never hold (`code/driver_x8/x8_odds.out.txt`). That errors are shared across model families is known too (A4).
The paper asks others to show the true camera as well, but prints Table 4 without it. The missing half is on file (`code/paper_numbers.out.txt`, part 1) and is less friendly: three sets hold (iBims-1, ZEDD, RELLIS-3D) and four refute (NYUv2, KITTI, DDAD, DIODE).
**Honest answer:** Print both halves. Lead with what depends least on set and camera: c_place is above 0 on all ten sets without the camera (mean .53) and on nine of ten with it (mean .54; DIODE has -.52 [-.78, -.13]). Call the new sets rows 11 and 12 of this table, measured by a rule fixed first. Give the reason for the bar of .25, which stands only in `OPEN_POINTS.md`: at .15, lines that share nothing would be refuted in only 26 to 46% of runs, at .25 in 63 to 82%.

### 2. A "line" is our own choice, and one member can turn the verdict
**Place:** 3.2, 3.3, Table 4 (RELLIS-3D).
**Attack:** On RELLIS-3D MoGe-2 has an average error of -.23 and MetricAnything +.16. The value of the line, -.04, is the error of neither. With MetricAnything alone as the MoGe line, c is .90 [.76, .98]; with MoGe-2 alone it is -.78 [-.89, -.64]. The paper prints -.24, "would refute" (recount). `OPEN_POINTS.md` says that MoGe-2 decides this; the draft does not. The sentence that clears the shared encoder (.44 against .47) has no interval, and it turns with the true camera (.47 against .43, same file, part 3, not printed).
**Honest answer:** Print a yardstick: c_place is .82 between the two members of a line and .48 between members of different lines, and it is higher inside on all ten sets (recount). This gives c_place a meaning and supports the two lines. Cite the families of [1], which put the same models together. Say that RELLIS-3D depends on MoGe-2, and point under Table 2 to the planned rows "lines without MoGe-2" and "all ten model pairs". Print both encoder comparisons or delete the sentence.

### 3. The truth may be wrong in just the way that looks like the finding
**Place:** 3.4, Limits (line 289), S6, S7.
**Attack:** The draft says "Our bounds miss an error that is common to all filters, fits and lasers." The plan is plainer (sections 5 and 11). On foot nothing shows a wrong scale. In made-up trucks with all lasers 2% too long the bound was .012 for a true error of .020, and the run was allowed. That is not small: moving the truth by 2% moves c by .12 to .19 on five of the ten sets (NYUv2, KITTI, ETH3D, DDAD, RELLIS-3D; recount), and the bar is .15. In the first look at real photos the laser lay wrong on 7 of 9, for near things by up to about 31 of 816 and 150 of 1,520 pixels (D102).
**Honest answer:** Say which half is safe: an error of scale that is the same everywhere cannot change c_place or the rank correlation, only c and the cut. Put the two sentences of the plan into 3.4. Tell the dry run in S6: what was wrong, what was repaired, which photos were opened. Put the largest ruler error at which each condition still holds under Table 2; the plan has it only for the supplement.

### 4. The headline number is measured against something nobody uses, and where the claim holds the average is worse than the better line
**Place:** abstract, 3.3, 5.2, Table 2, line 241.
**Attack:** The cut is a formula of c, so the two are one finding told twice. The first review said so (point 13, accepted), but its sentence is in neither file. On the four old sets where the conditions hold, the average lies 8 to 16% below the pooled error and 2 to 28% above the better line (clearly only on iBims-1).
The bold sentence "Averaging protects a user who does not know which line is better" is thin. On six of ten sets the MoGe line alone is better, by point value. The average's lead over it, 9.8% [2.3, 19.3], falls to 4.8% [-4.0, 15.1] without KITTI and to 4.6% [-3.7, 17.5] without ZEDD (recount).
**Honest answer:** Repair A3. Add "The cut follows from c and is not a separate finding." Print the 9.8% with the two smaller values and take the bold type away.

### 5. What remains without the test is small, and the controls are shown from their better side
**Place:** Table 1, 5.1, 5.4, 5.5, abstract, conclusion.
**Attack on the 16.5%:** It is a lead over a model that was not the best one there, and with the true camera one model clearly beats the average (A8). The "70 other places" of the abstract are 46 scenes, 20 time blocks from five drives on one campus, and four scenes on another. One drive carries half of the RELLIS-3D gain: 20.5% with it, 9.6% without (recount).
**Attack on the constant:** Only the old model gets it (A6). Fitted on the other six benchmarks it brings 4.2% [.8, 8.7], not 7.9%. With a constant for every model the two leads shrink by 3 to 4 points, not by 7 (K42, sections 1 and 2). The draft says only that .0407 comes from "photos outside the seven benchmarks"; these are the 165 sites used to stop the training of the network that then failed.
**Honest answer:** Print these numbers, and suggest the constant for both models. In the abstract write "338 photos from 46 scenes and two campuses". Say what holds up: redrawing the five drives instead of the 20 blocks gives 16.5% [4.1, 28.4] (recount). Tell one story, the two lines, and move 5.4 and most of 5.5 to the supplement. A track for evaluation or negative results fits better than the main one.

## C. Trust and smaller points
- **Nobody outside can check that the rule came first.** No remote branch known here holds a file of the plan. Put the hash of plan, endings and code in a dated public place before the run. This needs the owner's yes.
- **Settings:** on photos 380 pixels wide the makers' defaults make UniK3D .086 and UniDepthV2 .035 nearer, and 29 of the 104 Wanderland groups have only quarter-size photos. The text is ready in `LEAD_RULING_settings.md`.
- **"Checked by a separate agent":** by the paper's own argument, related checkers can err alike. Name the language models, and let one person repeat Tables 1 and 2.
- **c has an older name,** the identity coefficient of Zegers and ten Berge (1985). I read the formula in Zegers 1991, p. 323, eq. 2. The draft lists this as open. The related-work checker found the formula of the cut in [2].
- **Hard to read:** 92 intervals in the main text and no drawn figure. One figure from stored data could carry 5.3: c and c_place per set, for both cameras.

## D. Counted
**Right by my own count:** Table 1 and the comparisons in line 182; all point values of Table 4; .131, .145, .163; 166 scenes in 104 groups; 75 truck places in 55 cells. Interval ends of Table 4 agree within .03, except HAMMER's c_place (.12 printed, .00 in my draws; exact .04 by the results checker).
**Only compared with the record:** 133 cited rows of `NUMBERS.md`, no different digit; `check_numbers.py`, 332 rows, 0 wrong; Table 5. This does not show that a record measures what the sentence says. For the 9.5% in line 219 it does not (`results.md`, point 1).
**Not checked:** Table 3 and S1 to S6 beyond their record rows; the odds were read, not simulated again; other papers except [1] and RSA, and these through a reading tool.
