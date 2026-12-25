# X23 review, round 2 (rules and repaired programs, before the rules are frozen)

Written 2026-12-24 by a fresh reviewer agent. I read RULES.md, NOTES.md, `review_r1/REVIEW.md`, every `x23_*.py`, X17's SPEC, RESULT
and code (`steps.py`, `judge.py`, `kitti40.json`), `models.py`, `depth_guard.py`, and MoGe's pinned `v2.py` (forward, infer),
`geometry_torch.py` and `geometry_numpy.py`. I read X17's stored records only for realistic sizes. No model, no weights, no cluster,
no internet. I changed no builder file and not RULES.md. The sha256 of every program, RULES.md and NOTES.md is in
`SHA256SUMS_programs_reviewed.txt`. They were unchanged at the end. RULES.md is still `ceea2b59...`.

**Summary.** The four round-1 blocking issues are fixed in the programs. Nothing that worked before broke. But two rule-level
problems remain, and both can make the printed answer wrong. (1) The mark "low" is one-sided, so a fill that moves v strongly the
*other* way counts as "about 0". (2) Verdict 2's label "aspect-driven", and its veto, assume that the height cut removes no view cues.
A content fake shows that it can. Both fixes are small: two lines in `mark`/`verdict1`, and `V2_VETO = False` with a neutral label.
The rules still have to be rewritten with R1 to R8 (as amended below) before freezing.

## What I ran
- `x23_selftest.py` on verbatim copies in `review_r2/sandbox/` (same sha256; the environment points them at the read-only code):
  119 of 119 checks pass, exit 0, 137 s. The output equals the builder's log apart from clock times (`selftest_rerun.log`). I used
  copies so that the builder's `selftest_out/` stays untouched.
- The round-1 reviewer's tests, a verbatim copy (`r1_tests_copy.py`, log `r1_tests_rerun.log`): 16 as expected, 1 issue,
  20 descriptions, 151 s. This is the same as the builder's rerun. The one issue is step 0's stored-point bias, which is now
  description only.
- My own tests: `r2_tests.py`, log `r2_tests.log`: 14 as expected, 6 issues, 8 descriptions, 53 s. Dry-run logs are in
  `r2_out/dry_bottom_veto_{on,off}.log`.

## Round-1 blocking issues: status
- **B1 (verdict 2 said "content-like" for content-blind models).** Fixed as R1 asked. The constant-diagonal, width-proportional and
  aspect-law fakes all answer "shape" now. But R1's own premise is incomplete; see the new B2.
- **B2 (step 0's mark on biased stored points).** Fixed. The mark is applied in step 1 on the full map (`ident` of T and L). It gives
  "identity holds" in every dry run. Planted cases give all three outcomes. Step 0 prints its stored-point reading as description.
- **B3 (G4 could not fail).** Fixed. G4 now compares with what infer() returned. It fails on a 5 degree fov fault, a 20% depth fault
  and a .2% K-depth fault on one photo. In my stub run of `one_pass` the G4 fields were 0 degrees and 6e-8 / 1.5e-7.
- **B4 (G6 failed for an aspect-law model).** Fixed. RL is T resampled onto L's exact grid. The aspect fake passes G6 (0.000 degrees).
- R5 (G2), R6 (verify), R7, R8 and round-1 notes 1, 2, 3 and 8 are implemented as described in NOTES.md. I confirmed note 2 myself:
  with the mask switched off 40 px inside the window edges, v moved by +.0039, and the T-mask line gave T's v back exactly.

## BLOCKING

### B1. The mark "low" is one-sided, so verdict 1 can say "shape" or "camera level" when a fill moves v strongly the other way
- RULES section 3: "low" = share <= .2 with CI upper < .35. A share of -1 is "low".
- But H-shape predicts that all three shares are about 0. H-content-camera predicts that Share_SW is about 0.
- A share far below 0 means the fill moves the view guess the opposite way, as far as the cut moves it. What the sides show then
  matters a great deal. "Shape" says the opposite.
- Verified through `x23_analyze.run` on the 40 cohort photos (28 drives, X17-like cut -.17, sd .029; `r2_tests.py marks`):
  - MI -.81 [-.84, -.78], GR -.79, SW -.01: answer **"shape"**.
  - MI -1.01, GR +.81, SW -.01: answer **"shape"**.
  - SW -1.01 [-1.05, -.97], MI +.99, GR +1.01: answer **"content, camera level"**.
- A related point: with GR +1.01 [+.98, +1.04] and MI and SW at 0, the answer is also "shape". The rules exempt GR on purpose
  ("it may move for its own reasons"). But then the shape verdict contradicts H-shape's own written prediction. This needs an explicit
  decision; see RC1.
- Cost of the fix: with SW's true share 0, the two-sided rule still marks SW "low" in 200/200, 200/200 and 176/200 runs at fill
  noise .03, .06 and .10. The one-sided rule gives 200, 200 and 191 (`r2_tests.py lowsim`).
- Whether real fills give large negative shares is not known. The rule must still read them correctly.

### B2. "Aspect-driven" can come from content in the rows the height cut removes, and the veto then withholds a correct answer
- R1 (as implemented) says: "rho near -1 is expected only if the error v itself moves linearly with ln(aspect)". That is not so.
- HC drops T's top 74 rows (sky, tree tops) and bottom 75 rows (the near road, 5 to 8 m ahead). The near road's converging edges are
  classic view cues of the camera. If losing them moves v the other way, rho is negative with no aspect effect at all.
- Verified end to end through the builder's own dry run (`r2_tests.py bottom`). The fake is the builder's "camera" fake (side stripes)
  plus one more cue of the same camera: period-5 stripes in the bottom rows of the photo, in the middle columns. All the arms keep
  this cue except HC. This is content at camera level in both cuts.
  - All six gates hold. Shares SW .00, MI +1.00, GR +1.00. Verdict 1 is "content, camera level", which is correct.
  - D_W -.120, D_H +.120, rho -1.00. Verdict 2 says **"aspect-driven"**, which is wrong: no aspect effect was planted.
  - With the default `V2_VETO = True` the ANSWER is **"not decided: the two verdicts disagree"**. The correct answer is withheld.
  - With `V2_VETO = False` the ANSWER is "content, camera level", but verdict 2 still prints the wrong cause.
- The height cut changes the shape and the content together, so verdict 2 cannot name a cause. Fix: verdict 2 description only,
  with a label that names the pattern, not the cause (RC2). The code switch already exists and is tested.

## Changes the RULES need before freezing (proposed wording)
RULES.md is unchanged; the programs follow the review-round-1 texts R1 to R8. Write these into RULES.md, as amended here.

**RC1 (B1), section 3, the mark bullet and the shape bullet.** Replace with:
> "high" = share >= .5 with CI lower > .3; "low" = |share| <= .2 with CI inside (-.35, .35); otherwise "middle". A share far below
> 0 (the fill moves v the opposite way to the cut) is "middle", never "low".
> **shape**: MI low, SW low and GR not high.

- If the author wants GR to stay free, write instead: "**shape**: MI low and SW low. If GR is high, the answer is **not decided** and
  the text says that grey sides move the guess as far as the cut does." Then also change H-shape's prediction to "Share_MI and
  Share_SW about 0".
- Code: the "low" line of `x23_analyze.mark`, and the shape line of `verdict1`. Add planted negative-share and GR-high cases to the
  self-test.

**RC2 (B2), replaces R1 in section 2 and section 3, and changes section 6.**
Section 2:
> **Height cut vs width cut (description only; it never changes the answer).** D_W = v_L - v_T (L's window pixels), D_H = v_HC - v_T
> (HC's pixels), rho = drive-equal mean D_H / drive-equal mean D_W. rho is also printed in the network's own units:
> g = ln(f_window / half diagonal of the frame fed), D' = D + ln(f_true,arm / n_arm) - ln(f_true,T / n_T). The height cut changes the
> frame's shape and also removes the top and bottom rows (sky, near road), which may carry view cues of their own. So rho near -1 fits
> an error that follows ln(aspect), and it also fits content in the removed rows. rho near 0 fits content in the sides, a guess tied to
> the frame's size, or a constant focal in MoGe's half-diagonal unit. Expected on the 2011_09_26 camera for a cut of -.16, rho in v |
> in g: aspect law in MoGe's units +1.87 | -1.00; v linear in ln(aspect) -1.00 | +.69; content in the sides only 0 | +.10; focal
> proportional to the frame width 0 | -.40; constant focal in MoGe's units +.06 | not defined.

Section 3, the verdict-2 bullet:
> **Height vs width (description only):** no label if the interval of D_W holds 0; **opposite direction** if rho <= -.5 with CI
> upper < -.2; otherwise **not opposite**. The label names a pattern, not a cause: "opposite direction" fits an aspect law and also
> content in the rows the height cut removes. It never changes the answer.

- Section 6: add "Verdict 2 is a description." Replace the forecast "height vs width content-like 55%, shape-like 15%, not decided
  30%" with the author's own numbers for "opposite direction / not opposite / no label".
- Code: `V2_VETO = False`; in `verdict2` rename 'aspect-driven' to 'opposite direction' and 'no conclusion on the aspect' to 'not
  opposite'; the predictions line should say "content in the sides only", not "content at camera level".

**RC3, section 1 (a), the mark.** Use R2's text and add:
> The mark is also printed on 2011_09_26 alone and with each recording day left out. It is day-dependent by the rule of section 5.
> T's D is small (X17: about +.37 m on the whole photo), so R_T's interval may be wide and "not decided" is more likely.

**RC4, G4.** Use R3's text and add "(inside infer()'s own mask: the depth that infer() returns with apply_mask=True)". This is what
the code does.

**RC5, G6 and the section-2 table.** Use R4's text. Add the table row:
> | RL (gate G6) | T resampled onto L's exact 750 x 375 grid along L's rays (L's K, tokens and truth; the rows of L's view outside T take
> T's edge row; float32) | as L |

Change "about 340 passes" to "440 passes (11 frames per photo)".

**RC6, stored outputs.** Use R6's text. See non-blocking note 1 on verify's own bias.

**RC7.** Use R7's text with "11 frames per photo (RL added for G6), so 440 passes" in place of "10 frames ... 400 passes".

**RC8, day-dependent.** Use R8's text and add: "A subset's verdict is its answer by sections 3 and 4." (With RC2, verdict 2 does not
enter.)

**RC9, section 3, the description list.** Add the builder's three new lines: the shares with T's mask on L's window in every fill
arm; pixels per token for every arm, noting that P2 and P43 mix padding with a change of resolution; and the shares without the
4 photos whose SW donor comes from another day.

## Non-blocking notes
1. **`--verify` has its own bias.** It scales K and the window by one factor, rows / rows, for both axes. But 375 rows halve to 188
   (scale .50133), while 750 and 1242 columns halve exactly (.5). On exact pinhole maps, where v must not change, verify's repeat
   moved v by .0017 on T and .0023 on L. That is about half of the .005 allowed (`r2_tests.py verify`). The dry runs' .0024 to .0025
   is mostly this. Fix: separate x and y scales, or store at an exact half size. Also, HC's maps are never solved by verify,
   because HC has no L window.
2. **G6 with a real network.** RL has one bilinear resampling more than L (L: photo, Lanczos, bilinear; RL: that, then T, then bilinear
   again). A network whose guess reads fine texture may move by a fraction of a degree from this blur alone. The .1 degree mean limit is
   not calibrated for it. A failing G6 would then remove verdicts more often when the network reads content. This cannot be measured
   without the model. One option: a blur control (L resampled bilinearly at RL's sub-pixel offsets; 40 more passes) against which
   RL - L is judged.
3. **The seam.** SW, MI and GR all put a discontinuity exactly at the window's edge. If the network treats a strong seam like the
   frame's edge, all three shares come out high and the answer is "content, scene level". The design cannot tell these apart. The result
   text for "scene level" should name this reading.
4. **G2 on X17's GPU needs every photo within .0005.** A change of the software stack since X17 could fail one photo and void the run.
   Check that the torch and CUDA versions match X17's log before the run, or judge the median photo and print the largest.
5. **Wall-clock time is not bounded.** The hard stop counts the network passes only. Per pass, the CPU also runs 12 window solves,
   3 MoGe solves, the identity solve, 3 X17 lines and a compressed save. Put a wall-clock limit in the job script as well.
6. **Tiny secondary cuts get verdicts.** In the camera dry run, the e_U cut is -0.000 with a tight interval. It prints verdict 1
   "shape" and rho -11 "aspect-driven" (secondary). This is harmless, but a minimum |cut| (for example .01) before secondary marks would
   read better.
7. **Description, geometry checked.** On exact pinhole maps at a planted kappa, the window solve gives v = kappa to within 2e-7 on every
   window of all 11 arms, on both camera sizes (375 x 1242 and 370 x 1226). The implied view on L's window agrees across arms to within
   4e-6 degrees. With planted principal-point offsets, the true centre recovers the focal exactly. Assuming the frame centre with KITTI's
   raw offset (-11.4, -14.6) px would bias v on L's window by +.040. X23 avoids that: T and L are turned and centred, and HC and P43
   carry their half-pixel offsets in K.
8. **Description, fills.** Fills that change the map only outside L's window (junk xyz with the mask off, another focal, negative z)
   leave v, e_U, e_K and e_X on the window exactly unchanged in `one_pass` (difference 0). v on HC's rows, which include the sides,
   does move, as it should.

## Checked and found faithful
- The 11 arms, their shapes, windows and K. Tokens: T 3600, L 2174, HC 2170, RL 2174 (2011_09_26); 2232 / 2228 on the 1226 x 370
  camera. All are at the same tokens per pixel as T.
- v = ln(f_window / f_true) with rays from the frame's true principal point. The sign: v < 0 is a wider view. ln m, e_U, and e_K with
  the K shift solved on the window.
- Shares are ratios of drive-equal means. rho, D' and rho' are computed as R1 states.
- The bootstrap: 28 drives, multinomial, 10,000 draws, seed 20261225, paired by photo. 2011_09_26 alone, the set without other-day
  donors, and leave-one-day-out are all printed. R8 is coded as written. A planted no-day-effect run gives "day-dependent" in 0 of 60.
- G1 and G3 are as stated. G2 is per R5: fov in U only, every photo on the A6000, the median photo elsewhere. G4 per R3, G5 per X17,
  G6 per R4.
- The step-1 identity mark is per R2. Step 0 is description only.
- The device helper: torch.cuda is called only through `is_available`, or when the device is cuda. depth_guard.check runs on every
  infer() map, and require_saved on the stored maps. The weight sha256 is asserted. A real run is refused under the cv2 stand-in.
- The hard stop leaves no orphan map, and `--verify` runs after it.
- No program writes outside its output folder. My runs wrote only into `review_r2/`, with no bytecode. The other files that changed
  in `research_autonomy/` during this review are markdown and X20 scripts written by other sessions.

## Files (all in `review_r2/`)
`REVIEW.md`; `r2_tests.py`, `r2_tests.log`, `r2_out/dry_bottom_veto_on.log`, `r2_out/dry_bottom_veto_off.log`; `selftest_rerun.log` and
`sandbox/` (verbatim program copies and their self-test output); `r1_tests_copy.py`, `r1_tests_rerun.log`, and its `dry_*.log`;
`SHA256SUMS_programs_reviewed.txt`.
