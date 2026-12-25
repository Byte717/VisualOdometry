# A2 for the main lead: paper edits from the code audit (draft 10)

Every item below has its evidence, reproduction script and corrected value in RESULT.md, under the item id given here. A2 changed no code and no paper text.

## Must fix: a verdict or a stated claim is wrong
1. **B01, HAMMER.** S8 "All 23 ... come out too far (+.104 at least)" (N558, N566) and the 5.5 bullet "all runs with the true camera come out too far" are wrong.
   - Write instead: 25 runs, 24 too far. `metricanything_depthmap` is too near on all 7 scenes; the smallest value is −.144. The middle value, +.242, is unchanged.
   - S8's "four that we have only with the true camera" becomes six.
   - Cause: the `_withK` suffix filter in `code/x16/same_photos.py:43`.
   - The same trap is in A1's `G11_cameras/hammer_runs.py:6`.
2. **B14, S6 "Stays".** The sentence "Stays: the sign and the verdict of all else that we counted again" (PAPER_DRAFT.md:540) is false for X16. The committed `same_photos.out.txt:21-26,66` shows the arm without DIODE. Without DIODE:
   - the constant over MoGe-2, cut, U, is **not shown**: 6.6 [−.4, 12.8], against the printed 9.3 [4.5, 13.7];
   - the average of three over MetricAnything, uncut, U, **is shown**: 21.3 [9.0, 31.7], against the printed 10.0 [−1.1, 19.7];
   - two Table S6 signs flip: 3.8 becomes −1.4, and −4.0 becomes 9.8.
   Add these to S6's lists, or limit "counted again" to the E28 rows. S8's "helps in both ways" with unknown camera also needs "(not shown without DIODE in the cut way)".
3. **B03, S8 NYUv2.** "Shown to do harm on NYUv2 (uncut, K) −30.5% [−69.9, −.3]" (N563) rests on one seed. The limit is [−69.2, .3] (10M draws: [−69.2, .4]). Write "on the border, not shown".

## Edges to disclose (no flip)
- **S5, without ETH3D.** "Not shown without KITTI, iBims-1 or DIODE" (N517) is right in the exact limit, by .0004 points; 17 of 40 seeds would say otherwise. Add "ETH3D: on the edge". This was B04, withdrawn after the skeptics.
- **"1 of 3 rerun leads is clear" (abstract, section 1).** It hangs on the X22 frozen seed: UniK3D 9.5 [−.0, 18.1], with the limit at [.1, 18.0]. The paper says so in 5.5; the abstract and section 1 do not.

## Number fixes (no verdict change)
- **B05:** 17.6% [13.0, 22.7] (N627) becomes [11.5, 26.3], with the constants refitted in each draw (`code/x22/after.py:31-34`).
- **B13:** use .0407, not .04074357 (e28:20, x16). Changes:
  - N381 [−23.0, −12.8] becomes [−22.9, −12.7];
  - Table S6 [6.6, 18.5] becomes [6.6, 18.4], and [−30.3, −8.6] becomes [−30.2, −8.6];
  - S8 50.1 [20.4, 88.2] becomes 50.0 [20.4, 88.0];
  - the other last digits are listed in RESULT.md.
- **B07:** Table S5 iBims-1 90 becomes 91. DDAD 81 becomes about 84, also in section 3.2.
- **B08:** Table S6 KITTI row −.182 / −.097 / −.001 / −.080 becomes −.179 / −.097 / +.005 / −.079, with drives counted equally.
- **B09:** S1 (N403) 1.1 [.7, 1.7] becomes 1.2 [.8, 1.7], and 2.3 [1.5, 3.2] becomes 2.3 [1.6, 3.3].
- **B10:** S1, with Depth Pro and Depth Pro 2 as one line (as the paper says):
  - N025 −1.1 [−3.6, .8] becomes −1.5 [−3.6, .5];
  - N189 −2.3 [−4.5, −.3] becomes −2.5 [−4.5, −.8].
  Alternatively, say that the two are split.
- **B11:** 5.3 FIORD ".22 of its .41" becomes .23 (exact .2254; N436).
- **B12:** Table 2 Wanderland "to .16 too near" becomes .17 (N438).
- **B15:** 5.6 power audit "43 ... 31 ... 72% ... 17 ... 14". The audit broke its own frozen rules in four places, and each correction alone gives 39–44 tests and 70–73% (combined, about 27 of 40, 68%). The verdict (under 80%) stands. Suggested wording: "about 70% (68 to 73% by how the rules are read)".
- **B16:** Table 6 row 1 (N115), "1 passed its first test". By the written kill rules it is 3 (26 / 3 / 1 / 3; strictly 26 / 2 / 1 / 4). Otherwise, say that the counts are the checkers' verdicts, which overrule four written rules.
- **B17:** 5.6 "We looked 279 times; 147 checks". Write "at least 279 (the log holds 279; records name at least 5 more)".
- **NYUv2 in Table 5:** −8.2 [−15.4, −1.1] against N620 [−15.4, −1.2]. Align the paper and NUMBERS.

## Text and provenance (optional but recommended)
- **B06:** S3 hindsight 8.5% [4.6, 12.5] holds .0612 fixed. Say so, or print [5.1, 12.9] (refit in each draw). The panel was split on this one.
- **Places and splits:**
  - RELLIS-3D places are 20 time blocks within 5 drives; say so in 3.1 and in Table 4.
  - 5.6 "split by scene": NYUv2 and DDAD were split photo by photo.
  - S6 "of all wall pairs" means the 499 of 562 that give an answer.
- **5.2 "about 1.5%":** this is a two-seed mean; the limit is 1.7%. Table 6 row 9 could add that K1b also killed X1.7.
- **Move into `code/`:**
  - the out-of-repo scripts now preserved in `audits/A2_code_audit/preserved/` (recount.py for Table 5 columns 1, 2 and 4, and the abstract's 7.9 and −15.3; judge_x7; lines_A for Table 3);
  - a writer for `odds_exposed_errors.json.gz`;
  - a derivation of .0469.
- **About 100 source-tag gaps:** `data/map_mismatches.md`.

## Addendum, round 4 (final)
No new defects. Table 6 rows 2–8 and 10, Table 7, the X14 scripts and the hand-kept numbers all check out (37 cleared checks).
- Nit: S4's "written after the halt" list (line 510) could name the 43-test audit of 5.6.
- Already filed by you as D182: the locked-photo disclosure has four cases, two with all 81 photos, not three and one (lines 505 and 359).
