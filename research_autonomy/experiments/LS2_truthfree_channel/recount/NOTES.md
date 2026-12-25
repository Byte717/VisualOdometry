# LS2 blind recount: how I read what RULES.md leaves open

Written before the one run on stored data. Only source: `../RULES.md`, plus the loader calls the task named (`judge.py`, `errors_44runs.npz`, `results/x22`). I did not open `ls2.py`, `ls2.out.txt`, `ls2.json` or `RESULT.md`.

Before writing this I looked only at the data's structure (no LS2 quantity): run names, place counts, record keys, missing records, agreement of `fov_true` across members, and agreement of the records' `place` with the loader's places.

## Readings

1. **Places.** `read_public()` returns `(P, ds, block, pl, lost)`. The task unpacks it as `P, ds, pl, scene, lost`, so "pl" is the third item. That item gives NYUv2 157 places and DDAD 50 places, as RULES section 1 says. The fourth item equals `fn` (the photo id); the program asserts this as its alignment check. The x22 records' `place` field equals the third item for every photo used; this is also asserted.
2. **Missing photos.** In the cut feeding a photo is missing if any of the 8 values (4 members, U and K) is not finite. In the whole feeding it is missing if a record (frame W, cam U or K) is absent, or `e` is None or not finite. X22's 99%-coverage rule (`J.value`) is not in RULES, so it is not applied; the program counts how many values it would remove. Drops are counted per feeding. The structure check found 0 drops in both feedings, so whether "dropped from all" spans both feedings does not matter.
3. **Calibration group.** The camera id is the last part of the DDAD photo id (`CAMERA_xx`). NYUv2 has one camera, labelled `NYU`. The true field of view comes from the frame-W, cam-K record, and the four members must agree at .01 degrees (they did in the structure check). The group is (camera id, fov_true rounded to .01). The run stops if any photo lacks fov_true.
4. **Centrings.**
   - **Group or camera.** At photo level, subtract the group's mean from each line's U and K (photos equal within the group). Then take place means (photos equal) and centre them over places (places equal). That gives the "centred place means".
   - **Set.** Place means centred over places (places equal), with no photo-level step.
   - **Camera id.** The same as the group centring, with the camera as the group. It is DDAD only.
5. **Redraws.** Places are redrawn with replacement as multinomial counts. Each redraw is recentred with the redraw-weighted mean at place level. Photo-level group centring is done once on the full data and is not redone inside a redraw.
6. **Seed.** As the task instructs, I use my own seed, 314159, not 20261225. Every interval and control is therefore a different Monte Carlo draw from the original's. The points do not depend on the seed.
7. **Ratios.** F = Ncc/N or (Ncc+Nx)/N. A redraw with N = 0, or a non-finite ratio, gives NaN, and the percentiles ignore NaN (`nanpercentile`, linear interpolation). c_place,cam = 2·Ncc / (mean a² + mean b²), where a and b are the lines' centred place means of U.
8. **Power control.** Run in each primary cell.
   - The null version keeps everything and permutes the Uni line's camera part c_b across places. K_b stays in place. Each plant uses a fresh permutation.
   - δ ~ N(0, variance .25·N), with N the cell's real point N. δ is centred over places (equal weights).
   - δ is added at place level, after centring, to U of both lines. K is unchanged, so c_a and c_b both gain δ.
   - Ncc null is the point Ncc of the same permuted version without δ.
   - Recovered share = (Ncc planted − Ncc null) / mean(δ²), with δ centred.
   - The lower end uses 2,000 fresh redraws per plant.
   - Pass: the share of plants with Ncc lower end > 0 is ≥ .80, AND the median recovered share is in [0.8, 1.2].
9. **Truth-path control.** Run in each primary cell.
   - t ~ N(0, S²) per place, where S is the standard deviation (.053 NYUv2, .034 DDAD).
   - t is added at photo level, before any centring, to e_U and e_K of all four members. Through the line means, it adds t to U_a, K_a, U_b and K_b. It then passes through the same calibration-group centring a real truth error would. c is unchanged exactly.
   - Redraws: 2,000 fresh per plant. RULES does not give a number; I used the power control's.
   - The planted upper end is the 97.5th percentile of planted F_id over those redraws.
   - The predicted upper end uses the same redraws. It is the 97.5th percentile of (Ncc* + Nx*) / (N* + var*(t)), where * is the unplanted data under that redraw and var*(t) is the redraw-weighted, recentred variance of the raw place values t.
   - Pass: the median over plants of (planted upper / predicted upper) is in [0.8, 1.2].
   - Point ratio, reported beside it: the median of planted point F_id / ((Ncc+Nx)/(N + var t)).
   - For information only, not used for the pass: the same ratio when var*(t) is taken from t after it passes through the centring (t_eff). It differs only on DDAD, where 16 groups absorb part of t.
10. **Negative control.** Run in each primary cell. 200 fresh permutations of c_b across places, with 2,000 redraws each (RULES gives no number). "Covers 0" means lower end ≤ 0 ≤ upper end. Pass if this holds in ≥ 90% of permutations.
11. **Readable.** A set is readable if N > 0 and all three controls pass in both of its primary cells (cut and whole).
12. **DDAD exemption.** DDAD is exempt only if:
    - N > 0 in both cells;
    - the truth-path and negative controls pass in both cells;
    - the power control fails in at least one cell.
    Any other DDAD failure makes PASS impossible.
13. **Marks.** Each condition is checked per cell.
    - **PASS** needs every required cell (NYUv2 cut and whole, plus DDAD cut and whole unless DDAD is exempt) to have Ncc lower end > 0 AND point F_id ≥ .25. NYUv2 must be readable, and DDAD must be readable or exempt.
    - **KILL** needs both sets readable and every one of the four cells to have (F_id upper end < .10) OR (Ncc upper end < .05·N), with N the cell's point N.
    - Otherwise **NOT SHOWN**, with the reasons. If NYUv2 is not readable, the word is NOT SHOWN ("NYUv2 not readable").
    - If PASS and KILL both held, which should be impossible, the program prints a conflict.
14. **Unit tests, printed first.**
    - **Synthetic data:** a random per-photo truth error added to e_U and e_K of all four members leaves Ncc unchanged (to 1e-12), and N computed directly as mean(x_a·x_b) equals Ncc + Nx + Nkk.
    - **Real cells:** the same identity, pass or fail only.
    - **Verdict rules:** hand-made cases.
15. **Program check.** A `--dry` mode runs the whole program on made-up errors to find program errors. The single run on stored data is the recorded one.

## Run log

- **Attempt 1.** Stopped by a program error before any LS2 value was computed. The output is kept as `attempt1_program_error.*`.
  - Cause: the alignment assert compared the loader's fourth item with `fn` over all seven sets. That item is the photo id only in NYUv2 and DDAD, which the structure check had looked at.
  - Fix: assert it on those two sets only.
  - The repeat is allowed by RULES section 5 for a program error. Nothing else changed.
- **Attempt 2.** Exit 0, with an empty stderr. Its output is `recount.out.txt`.

## Written after the run: where the word hinges on a reading

- **DDAD power control fails in both cells.** The lower end of Ncc is above 0 in only .335 (cut) and .43 (whole) of plants.
- **DDAD truth-path control also fails in both cells.**
  - Median upper-end ratio: 1.344 (cut) and 1.306 (whole).
  - With the t_eff variant it is 1.306 and 1.254, so it still fails.
  - This reading inserts t at photo level, before the 16-group centring.
  - If the original program inserts t some other way and its DDAD truth-path control passes, DDAD becomes exempt (power alone failing). NYUv2 then meets the PASS rule in both feedings (Ncc lower end > 0, F_id .309 and .298), and the word would be "PASS at Table 4's places, PU1 units pending".
- **NYUv2 whole, negative control.** It covers 0 in .905 of permutations, against a threshold of .90. That margin is within Monte Carlo noise for another seed.
