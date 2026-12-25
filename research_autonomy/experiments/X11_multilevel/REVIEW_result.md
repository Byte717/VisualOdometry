# Review of RESULT.md
2026-12-24. Own script on the 245 raw rows; `recheck/` not read. Limits are one-sided 95%, four seeds.

**Verdict: the three words and the table numbers are right. The page may go out after points 1 to 5.**

**Words.** Speed FAILS is right: coupled groups (CP) miss the target on all four seeds in every version; in those 12 runs the halves agree at all 48 measurements (other/own at least .92, needed .80), none left out. Grouping UNCLEAR and the one word FAILS follow from SPEC 9.6 and 12.

**Numbers that hold:** 470, 511, 1,455, 2,869, 2,901; 1.1, 3.1, 6.1, 6.2; 0 of 50, 50, 46; 24 of 49; 580 and 998; 1.2 times and three of four; 4.7 hours; 19 runs, 40 enough. "Best setting" is fair: no setting dropped after seed 1 was faster at the lower target.

**To correct**
1. **Coupled against random is stated too surely, and findings for the idea are missing.** Random / CP best against best .99, limits .63 to 1.56. At CP's best setting 1.22 (.77 to 1.94), at random's best .83 (.55 to 1.25); SPEC 9.7 asks for this. CP reached the lower target in time on all four seeds in 4 of 6 settings, random in 0 of 7. Measuring cost CP about 7%; without it 1.06. The fixed sentence "The test could not decide, because ..." is missing.
2. **Speed was never timed.** "1.5 times slower" and "six times" are counted compute, not seconds. Small batches cost more seconds per unit (4.1 against 2.4 ms on the same GPU type); a rough sum from stored run times: about 1.3 and 3. Unsaid: by the same sum layer groups come to 0.8 of ordinary training.
3. **Budget sentence wrong for ordinary training:** it had 3,900 u (2.7 times), not 5 times. It held the target in 14 of 50 runs, and at its best setting in three of four; not said.
4. **Recommendation too harsh.** "No sign of where that could come from" contradicts SPEC 15 and `LATER.md`, which list untried forms. `PLAN.md` promised that list and that "fails" means this version on this test. Stopping is a fair judgement, no proof.
5. **"Saved nothing" in the made-up network** is -3.7% with limits -31 to +18%, and up to 18% was saved at equal settings. Unsaid: in the real network coupled groups hold about twice the coupling of random ones.
6. **Missing limits:** one level of leaders only; 512 images per step fixed for groups only.
7. "Levelled off at 90 to 90.5%": best settings average 90.3 to 90.4%, ordinary 91.1%; about 0.2 points or less gained in the second half.
8. "Not the reason" (batches): "not the main reason".
9. Leader factors: 10 to 30% is Stage 1; in the best coupled runs .30 early, .05 late.

**Reader:** the title of column 3 cannot be understood; column 2 counts the whole search, not the best setting.

**Not checked:** the training code, Stage 1 rows, job records.
