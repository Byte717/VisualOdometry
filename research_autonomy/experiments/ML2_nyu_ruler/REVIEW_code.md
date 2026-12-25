# ML-2 step 0, review 1 (fresh agent, code against rules), 2026-12-25, before any data run

Saved word for word. Answers: RULES.md section 7.

---

ML-2 step 0, reviewer 1 (code against rules). I ran only `selftest`, `sim` and my own scripts on made-up data. The scripts are in /private/tmp/ml2rev1/ (edge.py, edge2.py, door.py, pipe.py, simchk.py, wald.py). Nothing was written into the repo.

FINDINGS

1. BLOCKER: the "upper 95% end" is anti-conservative, so P(PASS) and the go/no-go are inflated.
   - Location: R§4 formula, `sim()` lines 95-98.
   - The code matches the rules. The flaw is in the formula itself: a Wald bound with the plug-in S⁴ has the wrong coverage at these df.
   - Failing case (known noise, df = N−5, 200k draws), coded rule against an exact χ² upper end S²·df/χ²_{df,.025} − σ_n²:
     - At the boundary σ_T = .0375, it passes 6.4% at (N 60, σ_n .05), 8.3% at (35, .03) and 5.7% at (80, .04). The nominal rate is 2.5%; the exact bound gives 2.4-2.5%.
     - At σ_T = 0 and (60, .05), P(PASS) is .773 against .594 with the exact bound. The verdict flips around the .80 mark.
   - The estimated-noise variant is also off: .037-.066 at the boundary.
   - Fix: before the run, replace the Wald end with a calibrated one. Options: exact χ² for S² with known noise; Graybill-Wang/MLS or a parametric bootstrap for S² − s_n². Re-derive the anchors with it, and state in RULES that "upper 95% end" is one-sided 97.5%.

2. MAJOR: the GO rule departs from the spec's approved mark, and M (noise pairs) decides it, not the number of rooms.
   - Location: R§4 "GO if P(PASS) ≥ .80" with the estimated-noise variant; `run()` line 181 / `sim_report` line 106.
   - The `sim` output:
     - (60, .05): estimated noise .572, known noise .770.
     - (35, .03): .975 / .991.
   - The spec's "about 80% at 60 rooms and .05" is reproduced only with known noise. The rule decides on estimated noise.
   - At N 60, σ_n .05, P(PASS|0) by M = 15/20/30/40/60/100: .16/.28/.41/.49/.58/.66. The forecast M for (i) is 10-40, so GO is effectively set by M.
   - (35, .03) matches the spec's "about 80%" under no variant tried (.59 literal to .996). Known noise reaches .80 at N 15 (σ .03), 35 (σ .04) and 70 (σ .05).
   - Fix: before the run, have the team lead fix which variant governs. Print the verdict under both, and print P(PASS) against M so the reader sees what drives it.

3. MAJOR: M counts pairs, not independent rooms, so σ_n and its precision can rest on a few rooms.
   - Location: R§3 "≥ 15 pairs", lines 176-177; M = len(P) is passed to `sim`.
   - Failing case: one classroom or office with 8 identical desks seen in 3 photos gives 12 pairs from one room. That passes the 15-pair gate with 2 rooms, and σ_obj is then about the measurement noise of identical desks. `sim` then treats M = 15+ as independent χ² df. The room bootstrap CI that would expose this is printed but not used.
   - Fix: require ≥ 15 rooms contributing pairs, or average d² per room first. Set M = rooms with pairs, or M_eff = 2σ⁴/Var_boot(σ²).

4. MAJOR: subtracting σ_obj² can over-subtract, so the step-1 PASS (and the sim's "wrongly pass" rates) are not protected.
   - Location: R§3/R§4 design; `sim` assumes s_n² is unbiased for the between-room non-truth variance.
   - σ_obj mixes item kinds within a photo. Class 19 covers coffee, side and dining tables, and the H window .40-1.30 admits all of them. It can also miss differences between furniture sets. The sign of its bias is unknown.
   - Arithmetic: 19 pairs at σ .03 plus one coffee/side-table pair (d = ln(.60/.45) = .29) give σ_obj ≈ .054. In my made-up run, one such pair moved σ from .050 to .067.
   - If the true non-truth noise is .03, a truth scatter of .045 gives S² ≈ .0029, which σ_obj² ≈ .0029 cancels: a false PASS of a truth error above the bar.
   - The decision uses the non-robust mean(d²).
   - Fix: subtract only a lower-bound noise (σ_photo, measurement only), or none, for PASS. Keep σ_obj as description. At least report P(PASS) at σ_n × {0.5, 1.5}, and use the robust value as a check.

5. MAJOR: class ids are never checked against `names`, which R§1 lists as a used field.
   - Location: line 17 (7, 11, 19, 28, 36, 456); `names` is never read.
   - Failing case: if 456 is not 'kitchen island', or any id is off, the counts are silently wrong. The ids for 7/11/19/28/36 match my memory of the 894-name list; 456 I cannot confirm.
   - Fix: read `names` and stop unless names[c−1] equals the expected string for every class used.

6. MAJOR: the door rule checks the labelled top row, not that the door's top is measured.
   - Location: R§2 doors; line 68 (`np.nonzero(obj)`), `door_height` line 52.
   - Failing cases, calling `door_height` directly:
     - A 2.03 m door with its top 13 cm unmeasured (raw = 0 band at the border, or a Kinect hole on the frame), labelled top row 20: accepted with H 1.862 (ln −.066 against the full door's 1.989).
     - A door cut by the image top whose label starts at crop row 8 (an unlabelled border ≥ 14 px in the original): accepted with H 1.911.
     - The 2nd-percentile check has no lower bound: 2,000 points .5 m below the floor still pass (H 1.985).
   - Fix: require the topmost measured row to be within about 3 px of the labelled top row (per column, or overall). Measure the label border from the data rather than assuming 6. Use |p2| ≤ .15.

7. MINOR: the top-set height is biased upward by height noise and tilt.
   - Location: `top_height` line 43.
   - Made-up .75 m top:
     - height noise sd .02 / .03 gives ln bias +.012 / +.034 (none at ≤ .01);
     - a tilt of 5° / 7.9° gives +.008 / +.024; both tilts are accepted.
   - Realistic Kinect height noise on tops is probably ≤ 1 cm, so the noise part is likely small. The tilt part is not.
   - Fix: re-centre: H = median of h within ±max(.02, 3·1.4826·MAD) of the first median, or of the fitted top plane. Consider a tighter tilt bound.

8. MINOR: door H = p98 carries a systematic −2% that varies with occlusion.
   - Location: `door_height`.
   - A fully visible 2.03 m door gives 1.989 (ln −.020). With its .10-1.0 m part unmeasured it gives 2.013 (ln −.009). That is about .011 ln of non-truth spread between rooms.
   - The selftest's .06 m door tolerance hides the offset.
   - Fix: take the per-column top edge (max h per column, median over columns), or a higher percentile with a trimmed top. Tighten the selftest tolerance.

9. MINOR: the H windows select on the measured value, which contains the truth error.
   - Location: R§2 bounds .40-1.30 and 1.80-2.60.
   - Failing case: a coffee table at .42 or a 1.98 m door (p98 1.94) with a negative truth error falls out of the window. Only negative-error rooms are lost, which shrinks step 1's scatter toward PASS.
   - Fix: widen the windows (e.g. .30-1.40 and 1.60-2.80) and print the count of objects within .05 ln of a bound.

10. MINOR: Gate A passes silently when the official depth is NaN.
    - Location: line 142. Python's `max(worst, nan)` returns `worst`, and one NaN makes `np.max` NaN for the whole photo.
    - Failing case: a 5e-4 mismatch elsewhere in a photo with one NaN in `dep` gives worst 0.0, "holds".
    - Fix: if any ratio is not finite, set worst = inf.
    - Related: `meas` is not intersected with `isfinite(bench)`, so pixels outside the benchmark's truth could be used. Add that.

11. MINOR: the decoder differs from `moge/utils/io.py::read_depth`, which R§1 says is the decoder.
    - Location: `read_moge_depth`.
    - MoGe multiplies by the legacy 'unit' text field when it is present; the program ignores it. A unit ≠ 1 would trip Gate A, a false STOP of the one run.
    - Fix: apply the unit, or assert that it is absent or 1.

12. MINOR: small rules/code mismatches.
    - The decision RNG is `default_rng([SEED,2,0,0])`; R§4 says `[20261225, 2]`.
    - "df < 5 → NO-GO" (line 179) is not in RULES.
    - σ_photo needs ≥ 15 pairs in the code; R§3 gives no minimum for it.
    - Floor trimming uses |r − median r|, while R§2 says "distance". No practical effect, but state it.
    - len(test) == 654 is not asserted, and the Gate A message hard-codes 654.
    - Fix: align the text or the code before the commit.

13. MINOR: the selftest does not test what R§5 says it tests.
    - The (ii) "per-room scale must cancel" check pairs two identical values; no scale is planted.
    - Instance 0, tilt rejection, the door rule, outlier floors and the grouping code (inline in `run()`, so not testable) are not exercised.
    - I tested all of these on made-up data; they behave as stated in the checked list below.
    - Fix: move the grouping into a function and add these cases, including a planted per-room scale across two photos.

14. MINOR: df = N − G assumes one value per room.
    - Rooms with several classes give more (room, class) observations, which share t_r. Example: N 21 rooms, 31 observations, G 5, df 16.
    - Step 1's per-room combination is not fixed, so the sim's df is an approximation.
    - Fix: define step 1's per-room value now (e.g. the mean of class×type-centred residuals) and derive df from it.

CHECKED AND FOUND CORRECT
- **Layout and crop.** HDF5 layout of MATLAB v7.3: [i] gives 640×480, `.T` gives 480×640, then [8:472, 8:632] (R0/C0 8, HH 464, WW 624). The same applies to rawDepths, labels and instances. Folder number = 0-based official index (consistent with ANSWERS.md Q-NYU-scenes). Gate A checks this mapping per photo.
- **Back-projection.** It matches the pinned utils3d `uv_map` (pixel centres at (u+.5)/W). K rows are scaled by 624 and 464.
- **Gate A tolerance.** MoGe's write_depth uses max_range 1e5, so the largest quantisation error is exp(ln 1e5/131066) − 1 = 8.8e-5 < 1e-4. Quantisation alone cannot trip Gate A (about 12% margin).
- **Floor.** Least-squares SVD fit, two MAD refits, ≥ 3000 measured, ≥ 2000 kept, RMS ≤ .020. Orientation d > 0 puts the camera on the positive side, heights up positive.
  - Outliers of 5% or 15% at +.3 m or −.5 m are recovered exactly (d 1.5000, heights exact).
  - 30% outliers make the floor unusable, which is conservative.
- **Tops.** ≥ 400 measured, top set p95 − .04 with ≥ 200 points. Tilt 0°, 5° and 7.9° accepted; 8.5° and 12° rejected. H window as written.
- **Doors.** ≥ 800 measured, p98, p2 ≤ .15, top row ≥ 6 (labelled rows 0 and 3 rejected), H window as written.
- **Edge cases.** Instance 0 is skipped. Measured means raw > 0 (also finite and > 0). Empty classes give (True, []); all-NaN depth and all-zero raw give (False, []).
- **Pairing (i)/(ii).** Consecutive, non-overlapping, after sorting by instance id or photo number. In a pipeline test:
  - a per-photo scale cancels in (i) (2e-16);
  - a per-room scale cancels in both (i) and (ii) (≤ 2e-16);
  - a per-photo scale enters (ii) (.14), as R§3's wording implies.
- **σ estimates.** σ = √(mean d²/2); robust 1.4826·MAD/√2; room-cluster bootstrap with 2,000 draws, seed [20261225, 1]. One pair in one room gives a degenerate interval and no crash.
- **σ_n and G.** σ_n is taken from (i) at ≥ 15 pairs, else (ii). G = (class, type) groups with ≥ 3 rooms + one per class for the rest, from counts only.
- **Simulation (R§4).** The formula matches R§4 term by term: S² = (σ_T² + σ_n²)χ²_df/df; s_n² = σ_n²χ²_M/M or known; U and L with z 1.96. PASS is U < .0375², which equals √max(U,0) < .0375; FLAG is L > .0375². 20,000 reps; known variant; anchors with M = N and df = N − 5.
- **Program runs.** `selftest` holds (tables .75 and .90, door 1.9894). `sim` exits 0.
- **Stops.** The sha is checked before anything is read; then the scene check (215, 0); Gate A ≤ 1e-4 returns 1 before any count is printed.
- **Nothing between rooms.** Only counts, differences within a photo or a room, and the count-only G are computed. No room's H is compared with another's, and no class or room-type mean is formed.
- **Process.** RULES.md and code/ are still untracked; R§5 requires committing them before the run.