# Stage 1a: why did no group run reach ordinary training's accuracy?

**2026-12-24, by the lead. Looked at after the `gain` results were known. No rule, limit or setting was changed because of it.**

**What was seen** (planted net, real images, code 487ba6d78afb20ad, job 2104564). Ordinary training (OR) reaches .8929 on dev-A; the target .8899 takes it 935 to 1,706 u. None of the 84 group runs counts as having reached .8899 within 5,000 u, neither with coupling groups (CP) nor with random groups (R1). (The rule asks for two scorings in a row.)

| Best dev-A accuracy, seeds 202 to 205, rate 3e-3, 300 u average | H 8 | H 32 | H 128 |
|---|---|---|---|
| V1 (exact step), CP | .872 to .874 | .883 to .886 | .887 to .891 |
| V1, R1 | .871 to .874 | .882 to .883 | .885 to .887 |
| V2 (cut step), CP | .867 to .871 | .876 to .877 | .884 to .886 |
| V2, R1 | .857 to .859 | .862 to .866 | .877 to .881 |

One run, CP V1 H 128 seed 203, touched it (.8909) but did not hold it for two scorings in a row.

**What the curves show.**
- At H 8 the accuracy stands still from about 2,000 to 3,000 u on, and the leader factors of the last round are 0 in nearly every run: the groups go on training, but almost nothing of it is passed down.
- At H 32 and 128 most curves still rise at 5,000 u, but not those of random groups in V1 at H 128, their most accurate setting: there 3 of 4 end lower at about 5,040 u than at 3,900 u (by .0025, .0006 and .0002).
  (Five table edges were .001 too high in the first version; corrected on 2026-12-24 after `REVIEW_stage1_report.md`.)
- The best of the three rates is the largest one (3e-3) for all arms, ordinary training too. Whether a larger rate would help the groups more was not tested.

**Is it a fault of the code?** None found; that is not proof that there is none.
- The code checks of Stage 0 passed, and all 87 planted faults were noticed.
- Does the number of a group matter? Made-up images, width 128, 600 u, 6 seeds, random groups: the mean factors of groups 1 to 4 agree within their errors (planted V1 .396 .387 .374 .382; V2 .093 .097 .106 .089; plain V1 .168 .170 .169 .167; V2 .139 .138 .140 .125).
- On the real images group 4 does get the smallest factor (V1 H 128, CP, last round, mean of four seeds: .28 .26 .28 .16). A likely reason, not proven: **the leader's images are not fresh in long rounds.** They come next in the same stream, and one round of V1 H 128 uses 262,144 of 50,000 different images. Share of the leader's images that groups 1 to 4 have already used in the same round (counted from the image order): V1 H 8 .02 .02 .01 .00; V1 H 32 and V2 H 128 .32 .28 .17 .06; V1 H 128 .95 .95 .95 .78; V2 H 32 .03 .02 .01 .01.
  SPEC 5.6 says "new training images", so for H 128 the text and the code differ in meaning, though the code follows the image order as built (`NOTES_build.md`, point 6). It is the same for CP and R1. **It stays as it is** (no change after seeing results) and goes into the report as a known weakness.
- Is it the leader step? Made-up images, width 128, 600 u, 3 seeds, random groups: with one fixed factor for all groups (1/4, 1/2 or 1) they stay behind ordinary training too (best .262 against .270; with leaders at most .251). So leaving the leaders out does not close the gap there. These runs are short and small and do not show the standstill, so they say nothing about its cause.

**What follows.**
- The marks of Stage 1a are met as they were written: at the lower target the found groups save up to 18.2% against random groups.
- It is a warning for the speed question. If CP misses the target in Stage 2 in every version, there is no race and the speed question ends as FAILS or UNCLEAR (SPEC 9.6). The owner hears this in the Stage 1 report.
