# check_rules_v2 (workflow wf_cb20af59-7f2); agents' returns verbatim, made-up data only


## check steps 0 and 2

Checker for X28 steps 0 and 2: RULES v2 sections 1 and 3, step2_pnp.py and test_step2.py. I computed nothing from real data. All checks used made-up data, with scripts in /private/tmp/claude-501/s/906172175133/scratchpad/x28/check/s2/. test_step2.py was not run because OpenCV is not on the Mac.

What is correct:
- matches() reproduces hammer_lens.pair exactly: SIFT 6000, ratio .75 both ways, MAGSAC 2 px, the 3x3 depth check within 2% using the same in-bounds test and banker's rounding, the 60-point floors, and the file focal.
- depth_ok is X16's check. B's depth is read through the same read_depth as X22's loader, so step 2 uses the same ruler as W.
- The backward solve lifts B's truth at B's own pixels after B's own 3x3 check and solves for A with Ka.
- |t| = norm(t) is the camera-centre distance.
- The control pass rule is coded as written: median within -.105 +- .02 in at least 5 scenes, at least 5 pairs each.
- SE_j = 1.2533·sd/√n (code uses ddof 0).
- The scene_marks gates are as written: AGREE needs SE <= .015 in both carrying scenes and 5 counted scenes; TOO NEAR scenes need SE <= .03.
- The per-scene flag, TOO FAR and the coverage lines are as written.
- plane() points its normal toward the camera: a frontal wall gives [0,0,-1], distance .6.
- In section 1, the arithmetic (30-76 mm, 7.1 and 13.4 mm, τ >= 3.0 cm) is right. C5 and C6 are labelled and listed in section 7.

Judgement on the forward-backward control:
- It can fail, but not because of the plant. Scaling the points by .9 scales t by .9 exactly: a numpy DLT check gave a ln ratio of -.105361 against ln .9 of -.105361. So fb_planted = fb + ln .9 for each pair, and the control reduces to |median ln(|t_AB|/|t_BA|)| <= .02 in at least 5 scenes with at least 5 pairs.
- It fails only through noise, too few pairs, or forward-backward asymmetry (for example, ground truth that is inconsistent from frame to frame). It can never fail for reasons on the pose side (reader units, hand-eye, sync), and it cannot see the file-focal bias, which cancels in it.
- It is a precision and consistency check of the PnP machinery, not a power test of the estimand.

Judgement on SE_j as a stand-in for the noise of ln s against robot poses:
- Write ln s_p = λ_j + u_p + ε^f_p − η_p, where λ_j is the scene's truth scale, u_p is pair-to-pair variation in the effective truth scale (which surfaces the pair sees), ε^f_p is the forward PnP error and η_p is the robot or hand-eye error. Then fb_p = ε^f_p − ε^b_p.
- SE_j from fb is a fair stand-in only under five assumptions:
  1. Forward and backward PnP errors are independent with equal variance. Then Var(fb) = 2σ², a √2 safety margin. But they share the matches and the geometry, so positive correlation shrinks fb.
  2. η is negligible (±.1 mm over 2 cm is under .005) and u_p is negligible. Yet u_p is exactly the table-versus-object difference that the hypothesis predicts.
  3. Pairs are independent. They are not: the pairs are (i, i+1) and (i, i+2) along a path, and naked twins repeat the path.
  4. The fb pairs and subset are the same as the reading's.
  5. sd is a sound spread measure (1.2533 is the normal-theory factor).
- Assumption 1's margin roughly offsets assumption 3. Assumptions 2, 4 and 5 fail in the code as written. So SE_j is acceptable as a floor for PnP noise, but not as the SE of the reading's own median.


- **[S2-SE] (major)** step2_pnp.py:110 and :127; RULES.md:255-256
  - Issue: The precision gate is not robust and is computed on the wrong pairs. SE_j uses np.std, which one outlier can blow up, over all fb pairs of the scene, using all matches and all baselines. It is then applied to readings with different pairs and different noise: the |t_robot| >= 2 cm subset, the table subset after the 30-degree rule, and 2b. Two made-up checks confirm this. (1) Seven scenes of 49 pairs with sd .03, plus one fb = .7 in scene5: the SE of scene5 becomes .0183 (other scenes about .005). A run with ln s = 0 in every scene then reads CANNOT SAY, while the control itself prints 'passes'. A MAD-based SE would be .0053. (2) A scene median from 5 pairs passes with the SE of the 49-pair control (.005); the implied SE for 5 pairs is .0157, which would fail the AGREE gate. Also, ddof is not stated: ddof 0 versus 1 differs by 11% at n = 5, which matters for a blind recount near .015.
  - Fix: Fix the rule now, before any pose is read: SE_j per reading and per scene, computed from the fb values of the same pairs and the same subset (all or table) that enter the reading's median. Use a robust sd (1.4826·MAD) and state ddof. Alternatively, rescale by √(n_control/n_reading) at read time. A recording-level bootstrap of the reading's own median is another sound choice.

- **[S2-FLOOR] (major)** RULES.md:225, :259; step2_pnp.py:125-126
  - Issue: The floor reading departs from the brief without a label. The brief (and X16's SPEC) says 'fewer than 20 usable pairs in at least 4 scenes', most naturally a requirement of at least 20 pairs in each of at least 4 scenes. RULES uses 20 in total and at least 4 scenes, plus 5 pairs per scene. Made-up check: 4 scenes with 5 pairs each at -.1, with the control's SE of .005, read TOO NEAR. Together with S2-SE, a scene median from 5 pairs can carry a mark. X16's usable pairs per scene are 32-65, but the 2 cm filter and the table subset can cut them well below 20.
  - Fix: Either require at least 20 pairs per scene for a scene to be read (the brief's reading), or label the looser reading as a departure and list it in section 7 for the lead. Either way, give the precision gate the reading's own n (see S2-SE).

- **[S2-2B] (major)** RULES.md:251-259, :271, :285, :344; step2_pnp.py:125
  - Issue: 2b can never give a mark as written, and it is gated by quantities from the PnP pipeline that it does not use. (a) The download rule fetches sensor depth for only 3 scenes (scene5, scene10 and one low-offset scene), but the floor 'usable ones in fewer than 4 scenes', extended to 2b by '(or frames, for 2b)', fires first. Made-up check: 3 scenes of 40 frames, carrying scenes at -.12, gives 'CANNOT SAY (floor)'; all at 0 gives the same. So the per-scene TOO NEAR branch, the very purpose of the 3-scene fetch, is unreachable, and AGREE (5 of 7) is impossible too. C5's 'step 2 may then run on those scenes' is blocked the same way if only those scenes are read. (b) Section 3.3 applies the precision gate built from PnP forward-backward noise to '2b per sensor', and 3.4 voids all of step 2 if the PnP control fails. Neither measures the noise of a sensor reading, which conflicts with the brief's 'voids only the verdict it protects'.
  - Fix: For 2b and for a C5 two-scene run, state a per-scene floor (for example at least N frames in each scene read) and let the per-scene branch be read without the 4-scene floor. Say what AGREE means on 3 scenes, or that it is not available. Give 2b its own precision measure (SE of the per-frame medians, bootstrapped by recording) and exempt it from the PnP control gate.

- **[S2-DEPART] (major)** RULES.md:255-258, :271-278, :259, :249, :237, and section 7 (:342-349)
  - Issue: Several changes to the brief's step-2 marks and controls are not listed in section 7, and some are not labelled at all:
- The precision gate removes scenes from the brief's AGREE and TOO NEAR counts. It is labelled 'added', but it changes the outcomes.
- The per-scene TOO NEAR branch is gated by step 1's PER-SCENE criteria or the .1 gap. The brief has no such gate; labelled 'added, m4'.
- The brief's must-pass positive control (plant .90, read against |t_robot|, at least 80% of usable pairs within ±.02) is demoted to 'mechanics, cannot fail'. Its reference is changed, which is labelled 'departs' but not listed. Its 80% pass line is dropped: control_summary prints counts but never applies 80%. With the brief's denominator of 342 usable pairs, the table plant could fail it.
- The floor reading (S2-FLOOR) is unlabelled.
- 2b's per-frame then per-scene median, against the brief's per-scene median over pixels, is unlabelled.
- The off-plane reading demoted to a description is unlabelled.
  - Fix: Label each change as a departure and add it to section 7 for the lead's OK. Restore the brief's 80% line as a printed pass/fail next to the mechanics counts, or ask the lead to drop it.

- **[S2-FB] (minor)** step2_pnp.py:89, :110; RULES.md:268-272 and section 8 (M4, P4)
  - Issue: The 'planted' part of the forward-backward control is fixed by construction: PnP is scale-equivariant, so fb_planted − fb = ln .9 per pair (DLT check: -.105361 against ln .9 = -.105361). The pass rule is therefore exactly |median fb_j| <= .02 in at least 5 scenes with at least 5 pairs. It can fail only through noise or forward-backward asymmetry. It cannot fail on the plant or on anything on the pose side (reader units, hand-eye, sync), and the focal bias cancels in it. Calling it a positive control that answers M4 ('the plant cannot fail') overstates what it does.
  - Fix: Describe it as a forward-backward consistency and precision check. If a real power test against the robot is wanted, plant on the pose side as well, for example a check of the pose reader's metre scale once the reader exists.

- **[S2-TESTCLAIM] (minor)** RULES.md:336 and :390 (P16); test_step2.py:38
  - Issue: Section 6 says the tests show that the forward-backward control can fail, and section 8 P16 says 'Taken: tests where C1, C2-SLOPE and the forward-backward control fail'. test_step2.py asserts only a passing case ('7 of 7'), and test_step1.py has no step-2 case. The claimed fix is not there. Section 6's 'every step-2 mark' is also only partly covered: scene_marks words are tested, but no combined step-2 mark exists (see S2-RUN).
  - Fix: Add a made-up case where fb has a median of +.04 (or fewer than 5 pairs) in 3 scenes and assert 'FAILS'. Add a case where a TOO NEAR scene is dropped because SE > .03.

- **[S2-EPS0] (minor)** step2_pnp.py:138, :147; RULES.md:241
  - Issue: run_summary tells the main run from the focal description by whether eps is nonzero. X16's per-scene median focal (lens_hammer.out.txt l.3) is +0.00 for scene2, scene5, scene9 and scene10, which includes both expected carrying scenes. Their description records would carry eps = 0. Made-up check: they are merged into the main readings with pair counts doubled (20 instead of 10), so the 20-pair and 5-pair floors are met with half the pairs, and those scenes disappear from the focal description. The medians stay the same only because the duplicated records are identical.
  - Fix: Tag each record with an explicit run field ('main' or 'focal') and select on it. Alternatively, skip eps = 0 jobs and print 'same as main' for those scenes.

- **[S2-RUN] (minor)** step2_pnp.py:2-3, :128-129, :135-155; RULES.md:228, :246, :261-264, :271
  - Issue: Run mode still lacks several rule elements, while the docstring and section 3.1 say the amendment adds only the pose reader. Missing:
- the step-2 mark combiner (any 2a reading TOO NEAR; AGREE only if every reading reads AGREE; the off-plane description excluded, although run_summary puts it in words);
- the gate by the forward-backward control (control_summary's pass/fail is printed but not returned);
- the 'may share the GT's scale' label, which bars AGREE;
- the 1,463-pair description;
- the generation of eps jobs.
scene_marks also accepts carry=[] and then reads vacuously: made-up check, ln s = +.05 everywhere gives 'TOO NEAR (per-scene)', and AGREE needs no carrying scene.
  - Fix: Implement these now with a stub pose reader and test them, so that the amendment really is only the reader. Assert len(carry) == 2 in scene_marks.

- **[S2-FOCAL] (minor)** RULES.md:240
  - Issue: 'Lifting at the file focal biases ln s by up to +ε ... toward AGREE and away from TOO NEAR' holds only if the true ln s is negative. If the ruler is right, the bias of 0 to +.02 (scenes 3, 4 and 8 are +.02 in X16) pushes the medians toward the +.03 edge, away from AGREE. The forward-backward control cannot see it, because it cancels there.
  - Fix: Correct the wording: the bias is positive, narrows AGREE's window on its upper side, and is not caught by the control. Optionally print, next to the mark, whether the focal description would change it.

- **[S2-30DEG] (minor)** step2_pnp.py:139-140; RULES.md:236
  - Issue: The 30-degree table rule compares each pair's normal in camera A's frame with the componentwise median over the scene. The camera tilts along a robot path, so a real table's normal changes in camera coordinates. Genuine table pairs can be dropped (walls stay excluded, at about 90 degrees), which shrinks the table reading's n. This interacts with S2-SE and S2-FLOOR. The normal orientation itself is correct.
  - Fix: In run mode, rotate the normals into the robot base frame with the poses before comparing them. Also print each scene's spread of angles to the median normal.

- **[S0-DILUTE] (minor)** RULES.md:47-55
  - Issue: Two of section 1's bounds are not sound as written. (a) A whole-frame error counts as qualifying, but an error confined to the table or background is diluted by the share of object pixels o. At .39 m a .08 error is 30 mm, so for o >= 17% a whole-frame MAE under 25 mm does not exclude it. 'More than any of these bounds' is false at the near end. (b) Coverage clause (b) accepts a pooled |bias| < 25·f. A signed bias can cancel across scenes: +30 mm in 2/7 of the frames and -12 mm of sensor bias in the other 5/7 pools to 0. Only MAE and RMSE support the dilution bound.
  - Fix: Remove |bias| from clause (b). Add a region label: a whole-frame figure covers a table- or background-only error only if MAE < 25·(1 − o) mm (o stated or bounded). Otherwise label it 'table/background-only error not covered'.

- **[S2-PROV] (minor)** step2_pnp.py:157-159
  - Issue: Provenance gaps against the brief. Process 3 asks each program to print the sha256 of every input and the git HEAD. step2 hashes only itself, the X16 pairs file and hammer_lens.py. It does not hash the 775 depth.png, image.jpg and meta.json files (or a manifest of them), and it does not assert hammer_lens.py's hash, so 'exactly as X16' is not verified. It prints X28_COMMIT and continues silently when that reads 'NOT GIVEN'. Truth maps go through hammer_lens.load's shape check rather than require_saved (brief, DEPTH_GUARD). That check is equivalent in effect, but this is not stated.
  - Fix: Hash a sorted manifest of the HAMMER input files, pin and assert hammer_lens.py's sha256, and refuse to run without X28_COMMIT. State in RULES 3 that load()'s equal-shape check stands in for require_saved.

## check step 1

I checked step 1 (step1_join.py and test_step1.py) against RULES v2 sections 2.1 to 2.7 and section 8. test_step1.py passes (about 3 s). I also ran my own made-up-data checks; the scripts are in /private/tmp/claude-501/s/906172175133/scratchpad/x28/check/chk/. No statistic was computed from real data. From the real PMCN CSVs I read only the headers, the split and arm labels with row counts, and whether log_bias parses; no log_bias value was computed or shown.

**What matches RULES:**
- Input order: hashes first (records, PMCN, DIMED), then C3(a), D6, the pairing check and the gate, and only then the records.
- Input checks: n_valid == n_truth and the places agree on all 15,290 rows; exactly 3,875 rows per camera with no duplicate; cam X rows are excluded.
- Statistics: B_m, W_m, S, b_m with 1/n_j weights, the shared 10,000-draw scene bootstrap, the exact 7^7 interval, the LOSO range, r, c_j with the gap and the 2/7 + 5/7 split.
- Gating: mark() and mark_literal() follow 2.3 and C6. C1 is on the background without the shared scene offset; twins share their shift; N2 flips signs per scene. FRAGILE is LOSO-based. C3(b) is in place.
- D1 to D10: all present. D9's rho works as written: a made-up rigid offset gives rho 1.15 to 1.23, a made-up scale error gives about 0. D10 uses recording intercepts with 1/n_j weights. The seeds are those in RULES.
- Cross-set part: the gate is computed before any e; Δ is places-equal, with separate resampling and a five-scene version.
- PMCN and D8: the columns and labels exist in the real files. DIMED has no missing values (a printed line elsewhere says '4325 photos with a value in all 44 runs, 0 left out'), its fn order equals list.json (asserted in the A2 mapcheck), and the five `_withK` run names exist.
- Output is streamed line by line.
- Section 8's answers for step 1 are all present. The one gap is that D9's reading is not computed (point 3).

**Problems found:** two major ones in how the C2 and N2 backgrounds are built, and four minor ones. The step-1 mark itself (most likely PER-SCENE) does not depend on C2 or N2. What they affect is SLOPE, the 'not powered' and 'void' labels, and OPEN or DISTANCE if those ever come into play.

**Is N2 a sound null for SLOPE with 7 scenes?** In principle, yes. Flipping the sign of each scene's slope deviation, the same flip for all five models, is a reasonable way to estimate how often the SLOPE reading fires by chance across scenes.
- On made-up data without recording-level structure, SLOPE fired falsely in 0% (no scene-to-scene slope spread), 4.2% (spread .1), 2.5% (.3) and 5.8% (.6) of null datasets. With N2 applied, at most 4.2% got through.
- But N2 checks the reading's overall false-alarm rate; it does not catch the individual false alarms. Its counts in the datasets where SLOPE fired falsely looked like its counts elsewhere: it voided 0 of 17, 1 of 5 and 9 of 23 of them.
- With 7 scenes there are only 2^7 = 128 sign patterns.
- The bar of 10 of 200 sits at the nominal 5%. If the true rate is 5%, chance alone pushes N2 above the bar 42% of the time, so a void near the bar says little.
- As coded, N2 is not sound when recordings within a scene differ in both mean distance and mean error (point 2).


- **[P1] (major)** code/step1_join.py c2_background (l.108-111) and controls (l.134-136); RULES 2.4 C2
  - Issue: C2 shifts the whole background E - b_m(x - mean x_j). That includes each scene's own slope deviation (b_mj - b_m)(x - mean x_j), so most of the real scene-to-scene spread of slopes is shuffled away. That spread is what widens the 7-scene bootstrap interval, so C2 overstates power for SLOPE and DISTANCE. N2, by contrast, keeps those deviations. Made-up check (c2_het.py; common slope 0, scene slopes with sd tau shared by the models):
- tau .1: the median interval width in C2's plants is .107, while the same -.15 added to the data itself gives .192.
- tau .2: .187 against .386. C2-SLOPE reads 138 of 200, while a background that keeps the deviations gives 0 of 200.
A SLOPE reading that does not hold can therefore be wrongly counted as 'powered'.
  - Fix: Build C2 like N2 but without the sign flip: scene means + (b_mj - b_m)(x - mean x_j), left unshifted, + shifted residuals of each scene's own line, - .15x. On made-up data this gives the same interval widths as adding the plant to the data itself (.205 vs .192, .395 vs .386). Better still, use the two-level split in P2.

- **[P2] (major)** code/step1_join.py shift_within / c2_background / n2_background / controls (l.108-141); RULES 2.4 ('break their tie to distance', N2 'gives a common slope of 0')
  - Issue: A circular shift inside a recording keeps the recording's mean residual. Each scene has 2 trajectories, plus twins, at different mean distances, so any recording-level error offset becomes a between-recording slope that survives every shift.
- N2's null therefore does not have a common slope of 0.
- C2's recovered slope is biased up or down.
Made-up checks (rec_level.py, rec_random.py):
- Trajectory error offsets uncorrelated with distance in the population (sd .05) and trajectory mean ln-distance sd .15, with no dependence of e on x at all: across 8 datasets, C2's recovered b ranges from -.07 to -.23 for a planted -.15, and N2 reads SLOPE 3 to 48 of 200.
- A between-recording slope of +-.3 to .4: N2 reads 25 to 33 of 200 (SLOPE void by artefact), and C2 recovers -.004 to -.25.
  - Fix: Split e per scene into four parts: scene mean + D (the scene's structured slope at both levels, between-recording and within-recording, minus the common b_m(x - mean x_j)) + V (recording means net of their within-scene line on recording-mean x) + U (within-recording residuals net of the scene's within-recording slope). Shift only U, with twins sharing the shift. N2 flips D per scene; C2 keeps D. On the same 8 made-up datasets C2's recovered b came back at -.150 +- .002 every time (fix_try2.py). Also print the mean common slope of the unplanted C2 background and of the N2 nulls.

- **[P3] (minor)** code/step1_join.py l.293-303 (D9); RULES 2.5 D9 and 2.7
  - Issue: D9's fixed reading ('rigid-offset signature' / 'scale-like' / 'unclear', by counting models with rho >= .5 or <= .2 in both carrying scenes) is never computed. The output only repeats the rule text (confirmed in the made-up end-to-end runs). RULES 2.7 lists D1-D10 as outputs, and section 8 A-M2 says the reading was written for this.
  - Fix: Count the models with rho >= .5 in both carrying scenes and with rho <= .2 in both, and print the reading, optionally also on the LORO extremes.

- **[P4] (minor)** code/step1_join.py l.266-267 (SLOPE line); RULES 2.5 SLOPE and 2.3/C6
  - Issue: When SLOPE is met, N2 holds and C2-SLOPE fails, the code prints 'SLOPE description (no mark): True; readable and met: False' with no reason. Confirmed on made-up data (e2e_edges.py). In the same run, 'STEP 1 MARK: DISTANCE' stands with a failed power control under C6. The line fits neither C6 (a failed power control voids only negative readings) nor the literal RULES 2.5, which would print 'not powered'.
  - Fix: Pick one rule and print it. Under C6: s_ok = slope and n2s. Otherwise print ' - not powered' whenever C2-SLOPE fails, also when the reading is met.

- **[P5] (minor)** code/step1_join.py l.218-219 and l.264; RULES 2.4 C3
  - Issue: Only C3(b) withholds the mark; a failure of C3(a) is printed and then ignored. Made-up check: one bad z_med_x110 printed '1528 of 1529 photos FAILS' and was followed by 'STEP 1 MARK: PER-SCENE'. RULES treats any C3 failure as a program error.
  - Fix: Withhold the mark when C3(a) fails too, e.g. ok3 = ok3 and not bad, or stop as the other input checks do.

- **[P6] (minor)** code/step1_join.py hammer_e (l.172) vs the cross-set part (l.315-323); say() and main; RULES 2.1 'Every e must be finite' and streaming
  - Issue: Two gaps:
- Only the HAMMER e values are checked for finiteness. A NYUv2 or iBims-1 e that is None (X22 writes e=None when no pixel scores) crashes the cross-set part with a TypeError. Confirmed in a made-up run; the mark is already printed by then.
- Assertion and crash messages (duplicate rows, non-finite e, the D8 asserts, a TypeError) go only to stderr, never into step1.out.txt.
  - Fix: Check that every e in W3 (both cameras, all three sets) is finite before any e is used. Wrap main so that the traceback is also appended to the output file.
