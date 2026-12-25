# Method card for draft 11 (A1-I1): ten sentences that fix every recorded admissible reading

Each field lists:
- **Sentence:** a proposed method sentence. The main lead edits the wording.
- **Matters:** where the alternative readings change a printed digit (digit) or a verdict (verdict). These are paper line numbers.

The counts are admissible readings that change a digit, out of all admissible readings in that field.

**F1 Weighting (37 of 71)**
- **Sentence:** "Unless a sentence names another rule, photos count equally within a place, places within a set (section 3.1 blocks), and sets equally. S5 lists every exception: photos as places, drives in X17 and Table S6, and families equal in the slopes of S3."
- **Matters (digit):** lines 171, 315, 335–341 (Table 7), 455, 457, 499, 520, 604, 613, 645.

**F2 Aggregation across sets (34 of 45)**
- **Sentence:** "A summary over sets is the mean of per-set values. Pooled errors are not used. A lead over sets is the ratio of these means."
- **Matters (digit):** lines 16, 39, 163, 509, 524, 590, 621. **(Verdict):** line 257, the lead 9.8 [2.0, 18.9].

**F3 Run set and camera (24 of 34)**
- **Sentence:** "True-camera runs are those of section 3.2, chosen by model and not by file name. Every sentence names the camera. The sizes in each line are: …"
- **Matters (digit):** Table 3, lines 261, 294, 609, 621, 645, 649. **(Verdict):** line 647 (harm of constants of .02 and .06; FoundationGeo's change without KITTI); line 651 (HAMMER).

**F4 Kind of average (60 of 69)**
- **Sentence:** "An average of models is the averaged log-depth map in Table 1, and the mean of the members' signed errors in 5.1, TUM-Ref and S8. A mean of gains over pairs or choices is a mean of per-pair gains. The three starts of the network are combined as the mean of |e|."
- **Matters (digit):** lines 99, 169, Table 3, 225, 263, 315, 354, 453, 475–484 (S3), 534, 566, 572, 585, 592, 594, 609, 613, 621, 645, 647.

**F5 Geometry and measure (45 of 93)**
- **Sentence:** "Shares of a photo are shares of the stored photo's pixels inside the cut. Depth is along the axis. Mask: … The S7 shifts move all points alike (turn clean, up–down)."
- **Matters (digit):** lines 75, 99, 169, 251, 300, Table S4 (554–563), Table S5, 613, 617, 645.

**F6 Fitting and interpolation rule (34 of 53)**
- **Sentence:** "A fitted constant minimises the mean |e + k| (a weighted median), with places and sets counted as for the gain. Between grid points we interpolate linearly in log scatter and log pixels. The S1 regression has these covariates: …"
- **Matters (digit):** Table 5 own constants (278–283, 287), lines 171, 261, 374, 534, 647. **(Verdict):** UniK3D-L's own-constant lead, 10.2 [.1, 19.0], at lines 280 and 291; S1, line 455.

**F7 Resampling (27 of 210)**
- **Sentence:** "Intervals are percentile intervals from 4,000 or 10,000 redraws of places within each set. Differences between two feedings or models use the same redraw for both (paired). 'Exact' means all nⁿ equally likely redraws, weighted as multinomial draws."
- **Matters (digit):** Table S7, last column; Table 4, exact rows. **(Verdict):** all ten "whole minus cut" intervals of Table S7 and line 298; Table 4, HAMMER c_place .77 [.04, .94], on which the abstract's "five of seven" rests.

**F8 Refit inside each draw (4 of 25)**
- **Sentence:** "Fitted constants, and the choice of the better line, are fitted again in every draw."
- **Matters (digit):** lines 236, 237, 287.

**F9 Sensitivity and share rule (15 of 20)**
- **Sentence:** "In S6 every model follows the width correction by a share of its own (MoGe-2 and the mean of the other four at 0, .25, .5, .75 and 1), in the direction that lengthens the focal length."
- **Matters (digit):** line 536.

**F10 Comparison definition (86 of 124)**
- **Sentence:** state, at each comparison, its reference or denominator (for example, the 5% of S5 is a gain over the average), which steps are compared (X17: the chain W18 → W36 → C36 → L36), the bands (S8: 0–8, 8–12, 12–18, 18–30 m, beyond), and what is counted (a border case counted or not).
- **Matters (digit):** 68 rows across sections 1, 5.1, 5.3, 5.5, 5.6, S3, S4, S5, S7 and S8 (see `i1_result.json`). No verdict flips beyond the edge.

**X (1)** L300.w1: a ratio taken from two rounded values. It needs no method sentence.
