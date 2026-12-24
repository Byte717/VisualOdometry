# K40: does the focal length borrowed from Depth Pro 2 lower the ensemble's size error?
**Verdict: NOT SHOWN.** Scored once, 2026-12-23 13:53 EST, with the committed and reviewed script (`code/x4_focal.py`, md5 8087bd7d62fd994efe4161a402c29e31). No mark, setting or line of code was changed. The self-test passed on the cluster just before.

**Protocol:** exposed dev half of the Block B panel, seven published sets, 257 photos, 163 sites, no missing value. One RGB photo, camera not given to the ensemble, raw metres, no alignment. Mean |e|, sites equal within a set, sets equal, 95% site bootstrap with 10,000 draws. Screening only: these photos were seen before.

| Arm | Gain | Gain with own constants | Mark 1: >= 5%, interval above 0 | Mark 2: same with own constants | Mark 3: no set more than 5% worse |
|---|---:|---:|---|---|---|
| True focal, half weight | 14.7% [8.3, 22.7] | 14.5% [7.5, 23.2] | met | met | **fails: HAMMER 14.3% worse** |
| **Borrowed focal, half weight** | **4.3% [-1.8, 10.2]** | 4.4% [-4.7, 12.2] | **fails** | **fails** | **fails: ETH3D 27.0% and iBims-1 14.5% worse** |

Gain per set, true / borrowed focal: iBims-1 24.1 / -14.5, NYUv2 29.3 / 6.7, DDAD 41.6 / 16.1, KITTI 19.2 / 10.1, DIODE 26.8 / 20.3, ETH3D 6.2 / -27.0, HAMMER -14.3 / 4.5.

- **By the fixed order** the true-focal arm is held against the marks first. It fails mark 3, so K40 could not return PASS, whatever the borrowed focal did.
- **KILL** needs a gain below 2% and an upper end below 5%. Neither holds.
- **X2.12 is not closed:** its mean focal error falls by 18.4% [12.0, 24.1]. Closing needed a cut below 10%.

## What this does and does not say
- The vote stays out of Full-1, and there is no second look.
- After a failed true-focal arm, "not shown" says nothing about the borrowed focal itself. Its own numbers above fail all three marks.
- The true-focal arm uses the answer for the camera. It is a diagnostic, not a method.
- HAMMER has 4 sites and ETH3D 5. Their numbers are rough.
