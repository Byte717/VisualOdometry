# recheck_v2_fixes (workflow wf_92f456fd-5e5); agents' returns verbatim, made-up data only


## recheck step 2

Most of the step2_pnp.py rework is right, but two parts of the two-scene and 2b marks don't match RULES 3.2/3.3. Both can turn CANNOT SAY into AGREE, and I confirmed both with made-up checks.

All checks used made-up data and stubs. The code checked: one(), robust_se, control_summary, the floor and per-reading SE in scene_marks, step2_mark, run_summary and jobs_of. matches() and pnp_dist() were stubbed with numpy (no OpenCV on the Mac).

What is right:
- one() has the run field, a per-subset forward-backward check, and B's own depth check. Pixels with the placeholder depth 1 never reach the backward solve. With a focal eps, both K's are scaled before PB is lifted. A |t_robot| under 2 cm gives ln_s None. normal_world appears only when the reader has camera_rotation.
- control_summary: the 5-of-7 consistency rule. The mechanics line uses 342 as denominator, and None counts as a miss (60 missing pairs of 342 gave 282 hits, 82%).
- scene_marks: the 20/4 floor, the per-reading SE from the same pairs and subset, the TOO FAR description, and assert len(carry)==2.
- step2_mark: void on a failed check, and the shared-scale rule turns only AGREE into CANNOT SAY. A single 2b TOO NEAR gives CANNOT SAY; two give TOO NEAR. Off-plane stays out of the mark.
- run_summary: world-frame normals when rotations are given (0 deg spread where camera-frame normals spread about 20 deg), the camera frame otherwise.
- jobs_of: focal and desc selection. X16's 'few points' rows carry n < 60, so desc gets only pairs with at least 60 depth matches.
- main: asks for X28_COMMIT, prints the manifest, and LENS_SHA matches the committed hammer_lens.py (9d5b55dc…59db3).
- The RULES section 1 arithmetic checks out: 30-76 mm, 7.1 and 13.4 mm, and tau 3.0 cm.

Requiring X28_COMMIT in step1_zmed.py and step1b_contact.py breaks nothing. No test calls their main() (test_step1b only imports the module), and no launcher in the repo calls them. test_step1.py still passes on the Mac: ALL TESTS PASS, exit 0, 5.6 s.

Not checked: test_step2.py and test_step1b.py need OpenCV. The iLab copy of hammer_lens.py can't be checked from here.


- **[S2-TWO-SCENE-UNREAD] (major)** step2_pnp.py scene_marks, two_scene branch (line 141)
  - Issue: RULES 3.3 two-scene mode says each fetched scene needs at least 20 values, and 'AGREE (fetched scenes only)' needs every fetched scene to read within ±.03. The code checks only scenes that were read (the `for s in med` loop), so a fetched scene with fewer than 20 values, or none, is skipped. Made-up check: scene5 and scene10 have 25 frames near 0, scene2 has 10 frames. scene_marks(..., two_scene=True) returns 'AGREE (fetched scenes only)'; with scene2 missing entirely it gives the same. The rules give CANNOT SAY. If 2b runs alone, or 2a under C5 where scene4 (33 photos, one recording) may have fewer than 20 usable pairs, this AGREE becomes step 2's mark.
  - Fix: Pass the list of fetched scenes in explicitly, e.g. scene_marks(..., fetched=[...]). In two-scene mode, AGREE should need every fetched scene to be read, precise for AGREE and within ±.03, e.g. all(s in ag and abs(ag[s]) <= .03 for s in fetched). Add a test where a fetched scene has 10 values.

- **[S2-2B-SE-BLOCK] (major)** step2_pnp.py robust_se / scene_marks (lines 108-110, 137) vs RULES 3.2
  - Issue: The S2-2B fix says 2b has its own precision, SE_j = 1.2533 x 1.4826 x MAD / √(n_frames/5). The code doesn't implement it. scene_marks always uses robust_se with √n and has no block-length parameter. The docstring says to pass '(or frames)', so 2b's per-frame values would get an SE √5 ≈ 2.24 times smaller than the rule, and the frozen .015/.03 gates would be that much looser. Made-up check: 3 scenes of 40 frames, sd .045, medians 0. The code's SE is .0066-.0082, so every scene is precise. The rule's SE is .0148, .0151 and .0183, so two scenes fail the .015 bar. The code reads 'AGREE (fetched scenes only)' where the rules give CANNOT SAY.
  - Fix: Add a block argument to robust_se and scene_marks (SE uses √(n/block); block=5 for 2b, 1 for 2a). Do it now, while the marks are frozen, not in the reader amendment. Add a test where 2b frames are precise at block 1 but not at block 5.

- **[S2-C11-INCOMPLETE] (minor)** RULES.md 7 C11 vs 3.1/3.4 and step2_mark/run_summary
  - Issue: C11 lists the precision gate as a departure because it can remove scenes from the brief's counts. Three rules that can change step 2's mark even more are labelled only 'added' and are missing from C11, so the lead's OK doesn't cover them: (1) a failed forward-backward check voids both 2a readings; it replaces the brief's 'positive control, which must pass first' as the gate, and the plant's 80% line no longer gates anything. (2) The 30° normal filter drops pairs from the table reading. (3) A 2a AGREE becomes CANNOT SAY when the poses may share the truth's scale. Also, C11 says 'the program prints what is needed for both', which fails for item (d). Under the brief's literal plant (planted ln s against |t_robot|, 80% within −.105 ± .02), run mode computes no planted value and prints no such count. It equals the share of pairs with |ln s_pair| <= .02, but only the jsonl has that. The table reading without the 30° filter isn't printed either.
  - Fix: Add (1)-(3) to C11. In run_summary, print the brief's literal plant line: the number of the 342 usable pairs with |ln s_pair| <= .02, all matches and table, None as a miss. Also print the table reading without the 30° filter, so both versions can be read.

- **[S2-2B-LABEL] (minor)** step2_pnp.py step2_mark line 155
  - Issue: RULES 3.3 says the TOO NEAR mark is named with which reading, which reference, and per-scene or not. A 2b TOO NEAR is printed as 'TOO NEAR (2b: dtof, itof)', with the sensors' own words dropped. 2b always runs in two-scene mode, so every 2b TOO NEAR is per-scene, but the label doesn't say so. Made-up check: two sensors reading 'TOO NEAR (per-scene)' give 'TOO NEAR (2b: dtof, itof)'.
  - Fix: Name each sensor with its word, as the 2a branch does, e.g. ', '.join(f'2b {k}: {w2b[k]}' for k in near_b).

## recheck step 1

The fixes in my part are right. I found two minor wording and withholding gaps and nothing that changes a mark or crashes. test_step1.py passes, and all my checks below used made-up data (scripts in /private/tmp/claude-501/s/906172175133/scratchpad/x28/recheck/chk/).

- **split4 is exact.** I used the real layout from list.json: 29 recordings, 14 twins, scene2 with 8 recordings, scene4 with 1, the other scenes with 4. The four parts add back to e within 1e-16.
  - bb matches a count-weighted fit on recording means.
  - V is constant inside each recording and has zero count-weighted slope per scene.
  - U has zero mean per recording, and its sum with dxi is 0 per scene.
  - D's slope in each scene equals that scene's own slope minus the common one (within 1e-10).
- **scene4 (one recording):** bb = 0, V = 0, D = (bw - b)(x - mean x).
- **Scene where x does not vary** (x set constant in scene4): no NaN, still exact, and C2 recovers exactly -.150.
- **C2** keeps each scene's slope as its own slope minus the common one minus .15, and keeps the scene means (1e-16).
  - With recording offsets at different mean distances, the median recovered b is -.149 to -.151 for every model, and the unplanted background's slope is 0 ± .001.
  - Twins share their shift (checked).
- **N2** gives each scene a slope of ±(its own slope minus the common one) and keeps the scene means. It does not depend on any planted common slope (two cases that differ only in that slope gave the same counts).
  - With recording offsets and AR(1) noise along each path, but no slope: across 20 datasets N2 read SLOPE 0 to 23 times of 200, mean 12.4 (6.2%). The positive and negative readings are balanced, and the mean null slope is about 0.
  - That rate matches the SLOPE reading's own false-alarm rate on 400 such datasets: 5.8%. So the old leak (up to 48 of 200) is gone, and N2 is calibrated.
  - Calibrated still means it crosses the 10-of-200 bar in about 60% of those datasets. That is the limit RULES 2.4 already states, not a bug.
  - With slopes that differ by scene (sd .25), N2 reads SLOPE 9.8% of the time against a true rate of 12.2%, so it voids SLOPE as it should.
- **C2-SLOPE power** tracks the true power: 159 to 200 of 200 when the true power is 81%, and 4 to 160 when it is 41%. It depends on each scene's real slope spread, as designed.
- **Finiteness check:** it covers exactly 15,290 rows. It will not stop the run on real inputs: X22's judge.out.txt reports no photo lost of 3,554.
- **D9:** a made-up rigid offset in scene5 and scene10 gives rho of about 1.3 for all five models and reads RIGID-OFFSET SIGNATURE. A made-up constant offset gives rho near 0 and reads SCALE-LIKE.
- **run():** a wrong records hash, run as a subprocess, writes the full traceback into the output file and exits with 1.
- **C3(a)** does withhold the STEP 1 MARK.

The two minor gaps are below.


- **[SLOPE-VOID-WHEN-NOT-MET] (minor)** code/step1_join.py l.285 (the SLOPE description line, fix P4)
  - Issue: The line prints the void clause whenever N2 holds more than 10, even when the SLOPE criteria are not met. RULES 2.5 says void applies only when the criteria are met; when they are not met, the line should only report C2-SLOPE. Made-up data with slopes that differ by scene printed: 'criteria met False; void: its null N2 read SLOPE more than 10 times; C2-SLOPE power fails (so "not met" is not powered); SLOPE reads: False'. So a reading that was never met is called both void and not powered, which is the mixing of two rules P4 was meant to remove. s_ok is still right.
  - Fix: Print the void clause only when the criteria are met, for example ('' if not q['slope'] or K['n2s'] else '; void: its null N2 read SLOPE more than 10 times').

- **[C3-WITHHOLD-INCOMPLETE] (minor)** code/step1_join.py l.270, 276, 283, 279/310 (fix P5)
  - Issue: ok3 is combined with the C3(a) result (ok3 = ok3 and not bad) before the C3(b) line prints. Made-up run with one z_med_x110 off by 0.1%: the C3(b) line says 'largest error 6.9e-17 ... FAILS: program error' even though C3(b) held. Only the STEP 1 MARK line is withheld, too. In the same run, the line 'by the brief's literal rule ...: OPEN' and D7's 'without sceneX: ... mark OPEN' still print marks under 'STEP 1 MARK: not given, C3 failed'. RULES 2.4 says the mark is withheld when C3(a) or C3(b) fails.
  - Fix: Keep the C3(b) result separate for its own line, and use the combined flag only for withholding. Gate the literal-rule line and D7's per-scene 'mark' field on that flag, printing 'withheld (C3 failed)' instead.
