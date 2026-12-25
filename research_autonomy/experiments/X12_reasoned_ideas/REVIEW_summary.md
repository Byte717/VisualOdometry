# Review of `SUMMARY.md` (X12)
2026-12-23, by an agent who wrote none of it. Every number was traced to its source file; "recounted" = I got it again with my own or the stored script. No new score, no depth map, no web page reopened. X6 and X11 not opened. Only `SUMMARY.md` was changed (sha256 before: 7b06383995bd); a copy of the old page is not kept in the repository, so each old text stands below.

## Verdict
**The advice holds: close X12.** No number on the page was wrong. Four sentences made things look firmer or better than they are (1 to 4), the rest are gaps. The lens test is right as the only step left, but it is worth little: it cannot improve a model, and by the page's own guesses the 10.0% survives in only .80 x (.50 to .65) = 40 to 52% of cases. So "nothing deserves more work" is the honest end *for better depth*; the page now says that first.

## Changed: made to look better or firmer than the source
1. **"Who wins".** Stood: "On our seven sets, a leader by 10% or more won the left-out set in 43 to 60% of cases, near a coin toss (measured)". Missing: this is without Depth Pro, which was left out *after the numbers were seen* (`IDEAS.md`, weak points). With it 66 and 70% (author), 62 and 70% (recounted). Both are now given.
2. **Lens test, cost and odds.** Stood: "One to two hours (a guess). A clear answer: 80% (my guess)". The hours come from `FULL_FILE_CHECK.md` part 4, for 80 small photos on this Mac, not for 675 pairs on the cluster. The 80% has no data behind it. Now "all guesses", "guessed for a smaller version".
3. **"What it changes".** Stood: "1321: the 10.0% stands, as far as the lens goes. 887: it falls. It does not show how the files store distance". Easy to misread: at 1321 the gain still rests on DIODE alone (5.9% [-5.8, 14.7] without it), and by the page's stop mark an unclear end removes it too. Now said, with the 4 to 5 chances in 10 and the second "if".
4. **E01.** Stood: "Some models get worse on some sets". Our own counter-evidence was left out: the average of four with the true lens, ten sets, -2.6% [-14.5, 7.3] (measured, `X10/K53/RESULT.md`; the harm comes from RELLIS-3D and HAMMER). Added.

## Changed: gaps and wording
5. **E12.** Stood: "112% in NYU but 62% in DIODE indoor". The 62% has a range of 24 to 99% (3 scenes). Now KITTI, 67% [63, 71], 28 scenes. "Break your 1% limit" is now "each breaks". "E45 falls too" now leaves out its form with a known crop, never tested (`RESULTS.md`, correction 4).
6. **N3.** Stood: "The answer flips with DIODE's true lens" and, for FoundationGeo, "ruled out". At 1321 a conflict is only *not shown*; that proves no pull. Now both cases are spelled out.
7. **E76.** Added "is not shown": the range holds 0.
8. **Lens test, "How".** Stood: two lenses only. The ideas file (l.1764, 2598) names a third case, evenly spaced angles, 341 px (calculated), only 18 px from 887. A test with two choices would call it 887. Added.
9. **675 pairs.** Stood: "reported on the cluster (not checked by us)". Recounted from the 771 file names in `errors_44runs.npz`: 425 turned sideways, 250 up or down, in all six scenes. The photos themselves were not seen. The 481 and 323 px hold for a turn straight across the view; pairs turned sideways while tilted shift less, so the test needs the full turn, not one number.
10. **E53.** Stood: "a fall from 14.7 to 10.9%". Now says 14.7 is MAGE's own base (MoGe-3, whose public weights have an open fault, `LITERATURE.md`), and gives the 8.5% the owner asked to have checked; the 24% is over MoGe-2.
11. **DIODE list.** Stood: "5 of 20 rows wrong". Added "at least 3 missing".
12. **Metric3D.** Added that the wrong lens is our inference and that the paper says it used the official one. Merged with E13 and E59 to save space.
13. **Owner's yes.** Stood: "The other session reports that you agreed". The reported words, "Yes, after those", were for its whole benchmark check (`ACTIVE_JOBS.md:94`). Now said so.
14. **Decision 1.** Added Middlebury to the downloads not wanted; the task lists it (Stage D).
15. Title of the recommendation, first lines and "What this does not show" shortened; no content dropped except "You asked which ideas in your file hold up".

## Checked and right
E12: 2 to 19% (recounted from both json files: .0025 to .0199 of .103), all five less steady beyond chance. E76: .0174 [-.0004, .0353]. 10.0 and 5.9%, also in the paper draft (S4 and section 6). E53: 54%. E01: .146 to .094, and .134 to .085 without DIODE. 14 places against 70, 2.8 times, 16 ideas (2 kept, 14 dropped), 50 to 65% (l.1997), 6 to 8 hours, 1 in 3 (.50 x .70). 43 and 58% recounted.

## Left open
- The page has about 960 words (843 before, 700 wished); it fits one page only in small print. I judged the added cautions worth it.
- The stop mark (30 pairs, 5 of 6 scenes) is a proposal without a calculation. Whoever runs the test must fix it, with the third case, before looking.
- The lens test shows the lens of MoGe's copy. That the published runs used this copy with 1321 is LIKELY, not settled (`RESULTS.md`, section 3).
- Not checked: the web sources, the cluster, the owner's own words.

## After the review, by the lead (23:00 EST)
The page was shortened from 963 to about 800 words and the results put into a table. No number was changed or added. Left out: the split of the 887 and 1321 cases for N3, Metric3D's .357 (`RESULTS.md`, section 3), the count of 675 pairs, the proposed "30 pairs, 5 of 6 scenes" (whoever runs the test fixes the marks). The second question to the owner is gone: the lens test belongs to the dataset session's benchmark check, for which that session reports the owner's "Yes, after those".
