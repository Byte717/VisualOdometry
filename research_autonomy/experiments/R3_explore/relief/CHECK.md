# Check of architecture-1 (offline part)

**Verdict: inconclusive, as the tester said. The head was never run, so the idea is neither supported nor killed.** Code: `check.py` (independent; does not import `test.py`). |e| = |median ln(pred/truth)|, no intrinsics, raw metric, scene then dataset mean; [95% scene bootstrap].

**Reproduced.** `test.py` rerun without writing gives identical numbers on both halves. My own version gives the same: judge .0905 to .0725, +19.9% [7.8, 30.9]. Signs, horizontal field of view to focal (agrees with K to 1e-15), portrait images, id matching and averaging are right. No images dropped. PLAN.md predates the judge look; 7 judge calls, as reported. No leakage: only the true-focal row uses truth, and it is labelled.

**Problems**
1. **The "ceiling" is not a ceiling.** Size errors after full correction lean positive, so a smaller move does better. 75% of the true-focal correction (fraction fixed on dev) beats the full correction on judge: seven benchmarks 4.3% [1.2, 7.8] (.0942 to .0901); pack 10.8% [4.9, 16.4] (.0725 to .0647; part of this is problem 2). This also uses truth. It would have mattered if the full correction had failed the threshold; it did not.
2. **Pack lookup bias on Argoverse, in `lib.py`, not in this test.** Depth maps were subsampled from the top-left of each cell and are read half a cell off: every model comes out +.014 to +.016 too far on Argoverse, +.005 on ETH3D, 0 on ARKit (dev). With the saved full-resolution errors the judge ceiling gain is 29.0% [18.6, 38.7], and the ceiling against the ensemble on Argoverse is -4%, not -85%. **The report's "much worse than the ensemble on Argoverse" is mostly this artefact.** Other pack tests share it.
3. **Missing control: consensus focal.** Mean ln f of the four ensemble members plus MoGe-2, RGB only, no training. Judge: focal error .039, |e| .0739 (+18.3% [5.9, 32.8]). That meets both numeric marks set for the trained head. It fails the "no dataset more than 5% worse" rule (ETH3D -10%; dev -42%). Against the ensemble: +3.7% [-23.6, 25.5], a tie.
4. **The focal mark (.060) and the depth mark (.081) disagree.** If a head's focal errors are independent of MoGe-2's own, .060 gives |e| .092 on dev and meets .081 in 1% of draws; about .040 is needed. If it only shrinks MoGe-2's own error, .060 gives .068.

**Does it matter against the baseline?** Seven benchmarks, true focal, against the frozen ensemble: +3.8% [-11, 18] dev, +6.7% [-3.6, 18.4] judge. With 75% of the correction: +10.7% [0.7, 22.1] judge. These are perfect-focal numbers. A simulated head with independent focal error .030 gives .098 on dev, against .097 for the ensemble; at .060 it gives .118, which fails the idea's own full-run limit of .110. Best guess: a trained head ties the ensemble at most. Its appeal is one model instead of four, not lower error.

**One dataset carries the pack result.** Argoverse gives most of the gain; ETH3D and ARKit intervals include zero. On the seven benchmarks the gain is wider (6 of 7 sets on judge, 5 of 7 on dev).

My logged judge looks: 7, all marked "check". The same runs also printed unlogged variants of those comparisons (full-resolution errors, consensus without MoGe-2), and `test.py` was rerun on judge without logging. All data is exposed, and this is one of about 51 ideas.
