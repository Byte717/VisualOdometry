# Reviews of `code/x6_score.py` after D59 to D62
Filed by the lead 2026-12-23 14:07 EST. Made-up data only. Reviewed version: md5 dd87edc7b053556364efb68cbe8f9505.

# First review

## blocking
- The printed sentences no longer follow the plan. The plan changed at 13:45 (D61) and 13:49 (D62, commit 7fba1b9), after the builder's version. The builder followed D59 correctly, but `sentence()` in code/x6_score.py now prints wording the plan has dropped.
(1) Both pass: the code says 'Averaging the two lines therefore lowers the root mean square error by x to y%'. Sections 1 and 6 now say that the error of the average lies x to y% below the POOLED error of the two lines, 'not the 29% expected from unrelated errors with zero mean'.
Made-up example that passes: MoGe line .0735, Uni line .1325, average .0963, pooled .1071. The code prints 'lowers the root mean square error by 10 to 11%', but the average is 31% WORSE than the MoGe line alone.
(2) One set passes, the other is not shown or not read: the sentence 'The claim needed both sets, so it is not shown.' is missing.
(3) M1 and M2 hold, M3 fails or c is refuted: the code says 'averaging still gains x%'. The plan now says 'the root mean square error of their average still lies x% below the pooled error'.
(4) Set not read: the plan wants 'not judged, because __% of its places lacked a prediction', with the real share. The code only says 'over 5%'.
(5) One set passes, the other is refuted: the same old 'lowers the root mean square error' text.
(6) Section 6 says the gain is called 'cut' in print. The code prints 'gain from c' and 'gain around them'.
Fix the texts and their self tests. No mark and no formula has to change.
- A row that section 9 now requires is missing: the average of the two lines against EACH LINE ALONE, in root mean square, with intervals. The code has 'gain over single model' for the five models, but nothing for the MoGe line or the Uni line. The plan says elsewhere that the claim does not mean averaging beats the better line, and points to this row as the proof. There is only one run, so the row must be in before registration. The formula is 1 - rms((a+b)/2) / rms(a), and the same with b, on the same draws.

## other
- I got a false pass with a file mix-up. The lines were unrelated and gave 'refuted' and 'not shown'. When the `unidepth_v2` lines were a copy of `moge2`, both sets passed (c .67 and .70). With all four models equal, c was 1.00 and it passed. The code gives no warning. Cheap guard: stop if two models have the same e on more than a few photos of one input. The scripts that run the models do not exist yet, so this mistake is possible.
- The same guard is needed for the true camera. If the camera run is a copy of the run without camera, section 9a prints 'change 0.0 [0.0, 0.0]' and nothing stops.
- Photos can disappear while their place stays. In a made-up world with sharing .25, I kept only the best-agreeing photo per place. Wanderland went from 'not shown' to 'pass' (c .35 to .60). If the photos are missing from both files, the printout says 'photos 105 / 105' and looks perfect. The builder names this limit, but it can be closed: put the photo count and the number with truth, or the SHA-256 of the committed photo table, into the slots and stop if they differ.
- Values close to a bar are hard to read. A lower bound of .1497 is printed as '0.15' next to 'marks that hold: none'. The prepared sentence in reports/PAPER_ENDINGS.md would then read 'the lower bound was .15, and .15 was needed'. Print the bounds of M1, M2, M3, c and c_place with three decimals.
- The range can print as '4 to 4%' (seen in a made-up world with c .86). One decimal would help.
- The tau values are neither printed nor stored in the result file, only the SHA-256 of the slots file. Please print them. The plan also wants the motorway ruler value printed.
- `indoor` and `distance` are optional in the photo table. Without them the run goes through, and indoor, outdoor, near and far say 'not done: no such data', although section 9 requires these rows. Better: stop if they are missing on a photo with truth where the plan needs them.
- Lines with `null` for all wide photos are accepted, and the row then says 'not done: no such data'. So the missing truth for wide photos does not technically block the run, but the row would be lost without a stop.
- The code accepts an `e` for one mark model when another mark model of the same photo has none. `photo_e` never gives that, so it proves the cell rule was skipped. It could be a stop.
- If truck rows carry a `scene`, their photos are averaged by scene first. Section 4 asks for the plain mean over a place's photos. In my test c moved from .80 to .79. The notes show truck rows without a scene; keep it that way or let the code ignore it.
- The slots are only checked for being filled. 'registered': 'no', hashes '?' and tau_place 1e-9 were all accepted. Truck map cells with wrong names but the right count also pass. The lead must read the slots file by eye.
- A blank line in the photo table, or a tau written as text, ends in a Python error instead of a clear message. In both cases nothing is scored and no result file is made.
- Draws that hold one place only do no harm. Called directly, 25 of 120 such draws gave a c_place made of rounding, the rest gave 'not a number'. 'Not a number' leads to 'not shown', never to a pass. With at least 30 map cells or 60 groups such a draw practically never happens.

## plan_problems
- The plan changed twice while this review ran (D61, D62). I compared the code with the text of commit 7fba1b9 (md5 30f5e1392244762f19650dc5cdf9818b). Freeze sections 1 and 6 to 9a before the code is changed again, or the next review will also be out of date. The slots could hold the SHA-256 of PROTOCOL.md.
- Section 8, row 4 has one blank ('still lies __% below'), but section 6 prints the value twice. The code prints 'x to y%'. PAPER_ENDINGS.md says the same: from c, and from the lowest value of M3. Write this into row 4.
- Section 6, 'A ruler error raises c and makes the gain look too small', is not always true. I recomputed the builder's example (averages -.06 and +.02, spread .1, c_place .5, ruler +.02): c falls from .32 to .29. The true gain (18.9%) is then smaller than both printed values. No mark is affected. The sentence should say 'usually'.
- Wide originals (section 9): code/x6_truth.py still makes no truth for them. Build it or take the row out before registration.
- The builder's point about rows 3 and 4 of section 8 is settled: D62 now says 'half 1 is not refuted', and the code already does this. 'Only M3 holds, refuted or not' also matches the code.
- Section 8, 'No run' names 'the ruler checked at fewer than 20 places' as a reason. The scorer cannot stop for this, because no slot holds that number. Add a slot, or say that only the ruler script checks it.
- reports/PAPER_ENDINGS.md still has the old words ('averaging still gains', 'lowers the root mean square error by'). D62 says it will be revised. The scorer and that file must use the same sentences.
- Still open from the builder's list, and I agree with what the code does: how FoundationGeo is read when it misses cells, one photo list per model in 9a, no tau named for trucks without 40 to 80 m, motorway value or bound, and no rule for scoring the candidate method of section 10.

## summary
**Verdict: not ready to register, but only words and one reported row are missing.** The marks, intervals, verdicts and tables are computed correctly. The plan changed after the builder finished (D61, D62), so the printed sentences are now wrong and one row of section 9 is absent.

**What I compared (made-up data only)**
- **My own scorer:** I wrote its core from the plan's text before opening the code. Four messy worlds went through the real command line: uneven photos and scenes, missing predictions, several places in one map cell, motorway blocks. All 6,655 stored numbers match; the largest difference is about 1e-13. One truck set was rightly 'not read' (7 of 75 places lost).
- **Printout:** 1,224 printed numbers in one world, no line differs.
- **My own random draws:** the bounds move by at most .021, and the verdicts stay the same.
- **`photo_e`:** 825 values against plain loops, all equal.
- **Section 8:** all 1,089 pairs of outcomes behave as the D59 text asked. Only the newer wording is missing.
- **5% rule:** right for every set size up to 399 places.
- **Is my comparison sharp enough?** I put 7 faults into a copy of the code, and it noticed all 7.
- **Self test:** passes here in 30 s with 96 MB.

**Trying to force a false pass**
- **Bad worlds:** nine kinds, 200 runs each: heavy tails, 20 places in one map cell, 8 to 15 bad rulers, a common offset, a ruler worse than tau says, shared photo noise, and a true value exactly at .15. One set passed in at most .02 of runs, both sets never.
- **Wrong files:** this did work. One model saved under another model's name gives a false PASS in both sets. Dropping single photos turned Wanderland from 'not shown' to 'pass'. Neither is a fault against the plan, but both can be stopped with a small check, and I advise adding both.

**Not checked:** real files, the cluster, `x6_truth.py` together with this script, Python 3.9, the judge's own scripts, the builder's 67 faults, and his old-against-new comparison. No photo, laser or depth file was opened, no depth model was run, and I changed no repo file.

Reviewed: code md5 6a463c967fbbf106d72811a94cceee8d. My scripts are in /private/tmp/claude-501/s/926784174036/scratchpad/score_review (`mine.py`, `cmp.py`, `printed.py`, `small.py`, `tamper.py`, `worlds.py`, `mutants.py`, `pooled.py`).

# Second review

## blocking


## other
- **False pass by file mix-up: still open.** The first review advised a guard, and the repair report does not mention it. I ran that review's test on the new code. With unrelated lines the result is 'refuted' and 'not shown'. When the `unidepth_v2` lines are a copy of `moge2`, both sets PASS (c .67 and .70). With all four models equal, c is 1.00 and it passes. There is no warning. There is only one run, so I strongly advise a stop before registration if two models have the same e on more than a few photos.
- **Camera run equal to the run without camera: still accepted.** Section 9a then prints 'change 0.0 [0.0, 0.0]'. A guard should not compare `to40` with `main`: if the 40 to 80 m band is cut before registration, these two are rightly equal.
- **Single photos can still disappear while their place stays.** In the made-up world with sharing .25, keeping only the best-agreeing photo per place turns Wanderland from 'not shown' to 'pass' (c .35 to .60). NOTES_score.md names this limit. The SHA-256 of the committed photo table in the slots would close it.
- **Values near a bar are still shown with two decimals**, on the screen and in the sentence. A lower bound of .1497 would read '0.15' beside 'marks that hold: none'. The result file has all digits. `PAPER_ENDINGS.md` wants three digits near .15 and .25, so the paper must take its numbers from the file, not from the screen.
- **'6 to 6%', '7 to 7%', '4 to 4%' and '2 to 2%'** appeared in three of my four made-up worlds. One decimal would help. The plan does not forbid it.
- **Other small points of the first review that are still open (tested again):**
- Missing `indoor` and `distance` only gives 'not done'.
- Wide lines that are all `null` pass without a stop.
- 'registered': 'no', hashes '?' and tau_place 1e-9 are accepted.
- Wrong map cell names with the right count are accepted.
- A tau written as text, or a blank line in the table, ends in a Python error. No result file was made after the blank line.
- The tau values are not on the screen.
- **The reviewed code is not committed yet.** Commit exactly md5 dd87edc7b053556364efb68cbe8f9505. NOTES_score.md (md5 a27ef517d8ebd75889887c5967c7ec9a) still says that nobody else has checked the repair. That line can now be updated.

## plan_problems
- **`PAPER_ENDINGS.md`, slot WIDENOTE, cannot be filled from the result file.** It wants to say whether a condition 'would change' on the makers' straightened photos. The scorer prints that row without marks, because the plan names no tau for it. The plan asks for this remark on the *wide originals* (section 9), and the endings do not mention those. Decide which photos are meant, then change the endings or give the straightened row a tau.
- **The endings allow a run that the plan and the scorer forbid.** Slot OVERRIDE covers the case that the owner allows the run although a ruler bound is above .025. Section 8 says 'No run' for that case, and the scorer stops without a switch. An override would need a code change after the review. Drop OVERRIDE, or write the exception into the plan now.
- **`PAPER_ENDINGS.md` was changed at least twice while I worked.** It now uses the same words for the cut, the pooled error and 'The claim needed both sets, so it is not shown.' I read it by eye and did not test it line by line. It names `code/endings_test.py`, which did not exist when I looked.
- **Section 8, row 4 still has one blank for the percentage**, while section 6 wants the cut printed twice. The code prints 'x to y%', which is sensible. Write it into the row.
- **Half 2 is still named 'averaging therefore gains less' in section 1**, while section 6 wants the word 'cut'. The code prints the plan's name, only when half 2 is refuted.
- **Still open from before:**
- By the builder's notes, `x6_truth.py` makes no truth for the wide originals. I did not check this myself.
- No slot holds the motorway ruler value in the plan.
- There is no scoring rule for the candidate method of section 10.
- The scorer stops at the first reason for 'no run' and cannot see the rule of 20 ruler places.
- 'A ruler error raises c' (section 6) is not always true.

## summary
**Verdict: both blocking points are repaired. I found no new fault and no change in a mark, bar, formula or verdict.** The script now follows the plan as of D62 (PROTOCOL.md, md5 30f5e139..., unchanged while I worked). Before registration I still strongly advise a guard against mixed-up model files. The gap was there before the repair, and it can still give a false PASS in both sets.

**What I checked (made-up data only)**
- **Self test:** passes, exit code 0, 30 s, 99 MB. Its table of made-up worlds is identical to that of the version before the repair.
- **Texts:** I took the wording from PROTOCOL.md itself and compared it with the script's sentence for all 1,089 pairs of outcomes. All fit:
  - the claim, word for word
  - 'The claim needed both sets, so it is not shown.' only when one set passes and the other is not shown or not judged
  - the row for 'M1 and M2 hold'
  - the real share of lost places
  - the refutation first
  - none of the dropped words, except in the plan's own name for half 2
- **First review's example:** the script now says '10 to 11%' below the pooled error for Wanderland. The new row says -31.0% against the MoGe line and +27.3% against the Uni line.
- **New row (average against each line alone):** I recomputed it with plain loops from the raw lines of four messy worlds. All 42 values agree, with a largest difference of about 4e-16. With my own random draws the bounds move by at most .007. The screen shows the same numbers as the file.
- **Nothing else changed:** old and new script agree exactly on 7,208 values from the same four worlds. I also read every changed line. Only names (`gain` is now `cut`), texts, the new row and tests changed.
- **Set not read:** the result file holds only its counts and the verdict, no c, mark or cut.
- **Are the checks sharp?** I put 12 faults into copies of the script. My checks caught all 12, and so did the script's own quick tests.

**Not checked:** real files, the cluster, a run together with `x6_truth.py`, a run under Python 3.9 (it only compiles there), the builder's own 91 faults, and the judge's scripts. No photo, laser or depth file was opened, no depth model was run, and I changed no repo file.

My scripts are in /private/tmp/claude-501/s/926784174036/scratchpad/score_review2 (`check_words.py`, `check_runs.py`, `mut2.py`; `tamper.py` is the first review's test, run again on the new code).
