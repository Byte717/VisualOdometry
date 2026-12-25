# X29d review 1 (one fresh reviewer; read RULES v1 and the program, no numbers on real data), verbatim

X29d review: one fresh reviewer, read-only. The selftest passes: a planted +6 was called "within" in 3 of 200 and a planted 0 in 193 of 200. I computed nothing on real data and wrote nothing in the repo.

The TOST arithmetic is correct. "Within 5%" means the 5th and 95th percentiles of the draws lie strictly inside (−5, +5), in % for gains and in points for the five change rows; change draws are paired (whole minus cut on the same draws). The code matches the rules on:
- cells and SAME_AS dedup (23 rows);
- the L07-without-HAMMER cell (six sets, the same path as X29's axis b);
- the parsing of ledger.csv (it picks out exactly one L07/L07 "without HAMMER" row; `L04/L04` becomes `L04`);
- classes, the EDGE logic, the reading logic, and outputs opened with 'x'.

L20's 95% upper end stays above 0 in all 20 of X29's seeds (lowest .107), so EDGE on L20 cannot be caused by a 95% flip.

1. **major** — R§4 and `control()` l.60–68. The positive control is not a fair test of the TOST's error rates. Each g* is drawn from the same bootstrap distribution whose percentiles form the interval, so coverage is exact by construction; the control cannot detect undercoverage of the place bootstrap in small sets (HAMMER has 7 places, ETH3D 10), which is the real risk. The +6 plant is also lenient: at L20's σ≈1.33 the expected "within" rate is about 0.8%, and an 80% interval used by mistake would still pass (about 2%). **Fix:** plant at the margin (δ=±5, a pass of ≤17 of 200 allows for binomial noise) inside a nested place bootstrap: resample places with the shift planted, then take the full inner 90% interval. L20 needs no refit, so this costs only matrix products. Or relabel it "a logic check" and add the undercoverage caveat to R§8. Either change departs from the brief's fixed control, so it needs a team-lead note.

2. **major** — R§2, R§5 and `STATED` l.23. The only leave-one-out cell is L07 without HAMMER, but the 5.5 bullets also state these as not shown, all printed and all in X29's CELLS and ledger.csv:
   - L16 without DDAD and without KITTI (l.274)
   - L21 without DIODE (l.274)
   - L14 without HAMMER (l.268)
   - L01 UK, FG and DP without KITTI (l.268)
   - L23 without KITTI, ".5 points [−.3, 1.4] only" (l.276), almost surely within 5 points
   - L05 without DIODE ("hanging on single sets", abstract)

   The abstract's count sentences "5 of 18" (L01) and "two still do" (L02) also state not-ahead members, yet only the "none" counts (L03, L11) are in STATED. **Fix:** take every X29 CELLS interval that spans 0 and is stated in the four parts as a named cell (checked against ledger.csv axes b and c), or justify the narrower choice in R§2 before the commit.

3. **minor** — R§5 count line, code l.126. L03's count covers only 17 members, because depthpro2_h is deduplicated into L14. The sentence "none with the true camera" covers all 18. **Fix:** count L14 as L03's 18th member in that line.

4. **minor** — R§5 and code l.128. The reading says "unsettled only" even when some cells are within 5% but none is a stated, non-EDGE verdict. **Fix:** rename that outcome "no stated word changes" and list any within-5% cells.

5. **minor** — R§3 and R§5 against the brief:
   - The brief takes the margin from "X15's and R3's bars"; the rules cite X15 only.
   - "C1 left out (it is on PA1's list)" is not recorded.
   - The pass is widened from "abstract or 5.5" to all four parts.

   **Fix:** cite R3, add a line noting C1 is not an X29 row, and align the pass or say why it is wider. R§8 should also say the margin is a resolution limit, not a smallest gain of interest.

6. **minor** — `deps` l.84. The check's reference, X29's `ledger.csv`, is hashed but not part of the committed-and-unchanged check. **Fix:** add X29CSV to `deps`.

7. **minor** — seed loop, code l.108–113. All 20 seeds' draws and means stay cached until the end (my rough estimate is about 1–1.5 GB; X29 freed each seed after use, per its R§9). There is no `cpu_check` inside the seed loop or the control, so the 6-minute stop, which burns the one run, is checked only between cells. **Fix:** loop seeds outermost, drop each seed after its pass, and call `cpu_check` per seed.

8. **minor** — outputs, code l.116–123. Neither equiv.csv nor the printed cells carry a per-number protocol tag ([E, P_cut], [E, P_whole] or [E, P_whole − P_cut]), which AGENTS.md §10 requires, and equiv.csv has no post hoc label. **Fix:** add a tag column and a post hoc header line.

**Overall:** no blocker. Fix findings 1 and 2 (or record why not) and the minor ones in RULES v2 and the program before the commit.
