# ML-2 step 0, review 2 (fresh agent, design), 2026-12-25, before any data run

Saved word for word. Answers: RULES.md section 7.

---

ML-2 step 0 design review (reviewer 2). I read RULES.md, code/ml2_step0.py, DOWNLOAD_LOG.md, STEP0_STATUS.md and the ML-2 spec, plus c1_score.py, X6 CLAIM2_RULING.md, the truth_bound PREREG and the X19 RESULT for where the bar comes from. I ran `selftest` and `sim` (both exit 0; sim gives .572/.770 and .975/.991). All other numbers below come from my scripts on made-up data that import the program's functions: /private/tmp/ml2rev2/simcheck.py, simcheck2.py, geo.py, geo2.py. I wrote nothing in the repo.

FINDINGS

1. BLOCKER: the noise σ_n is not the noise of a ruler compared between rooms, so the GO/NO-GO can come out wrong in either direction. (RULES §3–§4; code lines 158–179, 93–98)
   - In step 1 a room's value is roughly y_r = t_r + a_r + m_r:
     - t_r is the truth error;
     - a_r is how far that room's item naturally sits from the class/type mean (tables .70–.78 m is about .03 ln);
     - m_r is measurement error.
   - σ_obj (two items of one class in one photo) holds var(m) plus var(a)(1−ρ), where ρ is how alike items in one room are. It leaves out the shared a_r and the error of the photo's floor fit, which both items share.
   - σ_photo holds only m, and is a lower bound.
   - Neither estimates var(a) between rooms. The sim's model (u_r ~ N(0, σ_n²)) leaves that term out entirely.
   - **Failing case, σ too small (false GO):** matched sets (identical desks, one counter split into two instances by a sink) give σ_obj ≈ .007. The program then marks GO with P = 1.00. But with a natural spread between rooms of σ_a = .03 that is not subtracted, the real P(PASS | σ_T = 0) is .39–.65; at σ_a = .04 it is .02 (N 80, df 62, M 30).
   - **Failing case, σ too large (false NO-GO):** a dining table (.75) and a coffee table (.45), both labelled 'table' in one photo, give d = .51 (measured with the program's functions). One such pair among 30 matched pairs raises σ_obj from .0064 to .066 (the robust value stays at .007), and P(PASS) falls from 1.00 to .125, so NO-GO.
   - **Effect on step 1:** if step 1 subtracts an inflated σ_obj², it passes too easily. The printed "literal reading impossible" line also assumes σ_n is a lower bound, which σ_obj is not.
   - **Fix, before the run:**
     - (a) Pre-register the simulation with non-truth variance σ_m² + σ_a². Take σ_m from σ_photo. Fix σ_a in advance from published furniture and door standards (Q-ML2 has been routed; for example .01, .02 and .03 per class).
     - (b) GO only if P ≥ .80 at the pre-registered σ_a, and print the σ_a at which GO flips.
     - (c) Never let step 1 subtract more than a lower bound (σ_photo), so the subtraction stays conservative.
     - (d) Consider doors as a ruler of their own (small natural spread), and keep the literal reading (no subtraction) as the companion that needs no assumption.

2. BLOCKER: the bar .0375 is measured on a different unit from the ruler. (RULES §4 "TB1 / X19"; code BAR)
   - S = .053 and c_place .77 come from places = photo number // 8. That is 157 blocks of neighbouring index numbers (code/c1_score.py:27–28; X6 CLAIM2_RULING.md:63; X19 "NYUv2 (157)"). They are not the 215 official scenes the ruler calls rooms.
   - A truth error that varies by scene shows up at block level averaged over the scenes in each block, so S per scene can be larger or smaller than .053.
   - The GO is sensitive to this. At N 80, σ_n .035, M 30: P(PASS) is .68 at a bar of .030, .97 at .0375 and 1.00 at .045.
   - Also, step 1 removes room-type means, so a truth error shared by a whole room type cannot be seen. The bar, however, comes from the full block-level scatter.
   - **Fix:** before the go/no-go, recompute S and c_place with the official `scenes` as places, from the stored per-photo errors. This is bookkeeping on model errors, not ruler values. Also use the version with room-type means removed. If that is not done, print P(PASS) for bars of .030–.045 and the bar at which GO flips.

3. MAJOR: M counts near-duplicate pairs. (code 159–160, 176; RULES §3)
   - The same two counters seen in 3 photos of a room give 3 almost identical pairs. A split counter gives d ≈ 0.
   - The 15-pair gate can therefore be met by 5 rooms, and s_n² is treated as more certain than it is.
   - At N 100, σ_n .04: P(PASS | 0) is .934 with M 45 but .676 with an effective M of 15. At N 80, σ_n .035 it is .982 against .913.
   - **Fix:** take one pair per (room, class), from the photo with the most measured pixels, and set M to the number of rooms that contribute. Or derive the effective M from the room bootstrap variance.

4. MAJOR: the step-1 room value is not defined, and "conservative" holds only for the GO/NO-GO. (RULES §3 last bullet, §4; code 172–174)
   - If step 1 averages k objects per room but subtracts the per-object σ_n², it passes too easily. The false PASS rate at σ_T = .0375 is .285 for k = 2 and .514 for k = 3 (nominal .025; N 80, df 62, σ_n .04, M 30). With matched sets the sign of this bias reverses, because a_r is not averaged away.
   - Rooms with several classes count in several (class, type) groups, so df = N − G fits none of the possible step-1 designs.
   - **Fix:** pre-register one object per room (a fixed class priority, then the most measured pixels). The per-object noise model and df = N − G are then exact, and the sim matches step 1.

5. MAJOR: the normal-theory standard error and the chi-square sim are optimistic under heavy tails. (RULES §4; code 95–97)
   - Mixed table types and occluded tops will give heavy tails.
   - If 10% of rooms have 3× the SD (same total variance), the step-1 false PASS rate is .177 instead of .038, and P(PASS | 0) is .965 instead of .999.
   - Even with normal data, the Wald bound's size at the bar is .031–.067 with estimated noise and .055–.083 with known noise, against a nominal .025. That is roughly a one-sided 95% bound and should be described as such.
   - **Fix:** in step 1, use a room bootstrap or a kurtosis-adjusted SE. In step 0, add a sim row using the kurtosis of the within-room d (allowed, since it compares no rooms).

6. MAJOR: the printed "P(FLAG)" is not the spec's FLAG. (RULES §4 "power to flag"; code 97, 105)
   - The spec flags on the second reading: the covariance of the ruler with the shared model error. The program prints how often the lower end of σ_T² from the first reading exceeds the bar, which would also fire on natural item spread that was not subtracted.
   - The covariance reading has a confound step 0 cannot see. Models use known object sizes, so a taller-than-standard table makes the model shrink the scene. That gives cov(ruler, model error) = −w·var(a), the same sign as a truth error (−var(t)). A FLAG could therefore remove NYUv2 wrongly.
   - **Fix:** rename the printed line, or simulate the covariance reading itself. Add the size-cue confound and a control for it to step 1's plan.

7. MAJOR: thresholds that depend on scale preferentially drop rooms whose truth reads low. (RULES §2; code 47, 52)
   - Coffee tables sit at the .40 bound: a .42 m table under a truth error of e^−.053 measures .398 and is dropped (made-up check).
   - The door lower bound 1.80 sits only .10 ln below the usual measured 98th percentile (about 1.99 for a 2.03 m door). The top set's .04 m cut is absolute.
   - Truncating one tail shrinks the scatter between rooms, which pushes toward PASS. The floor RMS and tilt gates are not a concern (see the checks at the end).
   - The spec's positive control ("planted truth errors of .053 between rooms") is done only on Gaussian made-up numbers, never through the real selection rules.
   - **Fix:**
     - widen the bounds by at least 3×.053 beyond each class's natural range (for example tops .30–1.40 m, doors 1.60–2.80 m);
     - scale every one of the 654 photos by e^t, t ∈ {±.053, ±.10}, and print how many objects and rooms change usable status. These are counts only, with no ruler values compared between rooms.

8. MAJOR: the ruler sees only per-room scale errors in measured pixels. (RULES §1 "Measured pixels")
   - The benchmark truth and the shared model error also include filled pixels (windows, black or shiny surfaces), where the colorization fill can err room by room. The ruler is blind there.
   - For an error mode other than scale (a Kinect disparity offset with ln z error .053 at 3 m), the ruler reads .037, .054 and .072 for tables at 1.5, 2.5 and 3.5 m, while the photo's median depth error is .050–.055. The ruler is not 1:1 with the truth error, and nearby tables under-read it.
   - **Fix:**
     - state that a PASS bounds only the per-room scale error of the measured part;
     - in step 0, print the share of filled pixels per usable room (median and IQR);
     - add a disparity-offset plant to the selftest;
     - in step 1, also compute the model error on measured pixels only.

9. MAJOR: the iBims-1 control is dropped without a substitute. (RULES §3 (iii))
   - I could not verify "not possible from disk" (cluster not accessed); the reason given (instance numbers without class names) is plausible. A download of the original masks would need its own yes.
   - It is the only control in the spec that measures spread between rooms with a laser truth, which is exactly the σ_a term missing in finding 1. Dropping it is acceptable only with the literature prior of finding 1(a), and with GO stated as conditional on it.
   - iBims-1 would in any case be small, and its furniture is not US furniture.

10. MAJOR: the rules say `names` is read; the code never reads it. (RULES §1 fields; code line 17)
    - The ids 7, 11, 19, 28, 36 and 456 are hard-coded and never checked against `names`. Nothing shows whether other raw label names (table or door variants) hold usable rulers.
    - A wrong or missing id gives a wrong count N.
    - **Fix:** assert names[c−1] equals the expected string for each id, and print the test-set instance counts of every raw class whose name contains table, counter, desk, island or door before counting.

11. MINOR: the spec's anchors. Its second anchor is wrong, the rules' model is right, and the go/no-go differs from the spec at both anchors.
    - Under the rules' model, P(PASS) = .80 needs N ≈ 103 rooms (estimated noise) or 63 (known noise) at σ_n .05, and N ≈ 18 or 15 at σ_n .03.
    - "60 at .05" matches the known-noise variant. "35 at .03" matches no variant; it equals 60 × .03/.05, a linear scaling, whereas for this test the required N grows roughly as σ⁴.
    - The go/no-go (estimated noise) is therefore stricter than the spec at .05 (.57 at N 60) and more lenient at .03. Say so in one line so a NO-GO at about 60 rooms and .05 does not surprise the team lead.

12. MINOR: wording, selftest and coverage.
    - The floor refit drops by |residual − median| and lets dropped points back in; RULES says "distance exceeds". Harmless, but align the wording.
    - The door's 98th percentile reads about 2% low (selftest 1.989 against 2.03; the .06 tolerance hides it), and this varies with view and occlusion.
    - The selftest covers only a level camera with no noise and a pure scale plant. Add a pitched camera, Kinect-like noise, a disparity offset and a mixed pair.
    - Print coverage (usable rooms out of 215, test photos and blocks covered), because a PASS bounds only those rooms.
    - STEP0_STATUS.md still headlines "nothing downloaded"; add a line saying it is superseded.

CHECKED AND FOUND CORRECT
- Step 0 compares no ruler values between rooms. The noise comes only from pairs within a photo or within a room, and G comes from counts only.
- Geometry:
  - back-projection with pixel centres is right, and the floor normal is oriented correctly;
  - tables come out at exactly .75 m with camera pitch 0, 15 and 30°;
  - with Kinect-like noise σ = .0015 z² plus 1/8-px disparity quantization, H stays within .7498–.7507 for tables up to 4 m;
  - floor RMS is .005–.006 m with the floor reaching 8 m, so the .020 m gate does not select rooms by size;
  - a disparity offset of the planted size, or 3× it, keeps RMS at .007–.008.
- A pure scale e^.053 moves ln H by exactly .053. So a per-photo scale cancels in (i) and a per-room scale cancels in (ii), as the rules claim.
- One set of intrinsics for all photos is fine: a 2% focal error shifts ln H by −.020 to −.015 over pitch 0–30°. The shared part is removed by class means and the part that varies is ≤ .005.
- Using the filled `depths` at raw > 0 pixels is the right choice for "the benchmark's own truth". Gate A, the h5py transposes and the scene check (215 / 0) are sound.
- The bar .0375 = S/√2, with S = √cov of the two lines' place means (truth_bound PREREG line 20), is correctly half the shared variance, apart from the unit problem in finding 2.
- The sim implements the rules' formula exactly; the anchor outputs reproduce.
- The literal reading's dependence on σ_n is stated correctly, given a valid lower bound. With no subtraction, a total spread between rooms of SD .03 at N 80 would pass 81% of the time.