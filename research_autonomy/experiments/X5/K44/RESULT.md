# K44: did C1 learn to undo the part of the size error that comes from the focal length?
**Verdict: STOP. X5.2 is not run.** Read once, 2026-12-23 13:58 EST, with the committed and twice reviewed script (`code/x5_lens.py`, md5 9fddb596a5c9296ca3abda6622252a14). No mark or line of code was changed.

**Words.** L = MoGe-2's error with its own focal minus its error with the true focal. b_lens = the share of L that C1's saved corrections take away; b_size = the same for the rest of the error.

**Protocol:** 673 home photos of C1's stop sites (147 sites, five training families), mean of three seeds, 90% interval from 2,000 draws of sites. No test photo was used.

| Quantity | Value | Needed for GO | Met |
|---|---:|---|---|
| Mean abs(L), families equal | .074 | >= .03 | yes |
| **b_lens** | **.40 [-.16, .73]** | **interval above 0** | **no** |
| b_size (decides nothing) | .31 [.13, .59] | | |

## What this does and does not say
- The focal part of the error is there (.074), but it is not shown that C1 learned to take it away. The interval is wide, so it is not shown to be absent either.
- STOP closes X5.2 only. It says nothing about size, and nothing against X1.11, X2.8, X2.9, X3.3, X3.12 or X3.13, which keep their own tests. K16 stays on hold until the lead decides in writing.
- About 4 GPU hours were not spent.

## Checks
With its own focal, MoGe-2 repeated the stored error on every stop view of all eight folders; largest difference .002. Job 2101296, 4.6 minutes.
