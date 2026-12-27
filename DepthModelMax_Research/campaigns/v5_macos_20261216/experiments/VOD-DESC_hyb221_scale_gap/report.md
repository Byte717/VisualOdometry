# HYB221 per-image scale gap to vitl (descriptive, not a registered hypothesis)

Dev cohort is exposed: diagnostic only, no generalisation claims. lp = 100 x natural log. U protocol: unknown focal,
raw AbsRel, common mask, E024 rows. dl = l_student - l_teacher (scale-head log metric scale).
Script: analyze.py (numpy only). All numbers, incl. per-frame and per-group tables: results.json.

## Bottom line
- The dev scale error is **not larger than on train**. Signed dl, view 0, frozen heads: dev mean +0.94 / sd 2.31 /
  RMS 2.48 (104 frames, 26 groups); train +1.02 / 2.27 / 2.48 (132 frames, 33 groups). ARKitScenes: dev +0.79 /
  2.81 / 2.88, train +0.75 / 2.65 / 2.73.
- E028's 2.55 lp is a different quantity (bias removed, nested LOGO, 8 views) but the raw view-0 numbers agree.
- What differs is how much U reacts to it. ARKit U (13.5 lp = ln of 0.0893 / 0.0780 AbsRel) falls to 4.5 with the
  teacher l, and **4 of 32 frames account for more than all of that drop** (114 percent).

## 1. Signed dl on dev (lp)
| family | frames/groups | mean | sd | min | max | frames > 0 | group means min..max | within-group RMS |
|---|---|---|---|---|---|---|---|---|
| ARKitScenes | 32/8 | +0.79 | 2.81 | -3.75 | +9.45 | 17 | -1.11..+2.13 | 2.46 |
| Argoverse2 | 36/9 | +1.49 | 2.46 | -3.65 | +7.65 | 28 | -0.93..+3.46 | 1.94 |
| Taskonomy | 36/9 | +0.52 | 1.44 | -3.54 | +3.00 | 26 | -1.30..+1.84 | 1.10 |

Train (view 0, 44 frames / 11 groups per family): ARKit +0.75 sd 2.65 [-5.42, +10.24]; AV2 +1.64 sd 2.19
[-4.12, +7.59]; Taskonomy +0.66 sd 1.82 [-4.00, +4.97].

ARKit is neither a consistent shift (median +0.27) nor mainly a between-group effect. It is a spread with a heavy
positive tail. Removing only the family-mean dl moves ARKit U 13.5 -> 10.9; removing only the per-image deviations
moves it to 7.4; removing both (teacher l) to 4.5.

ARKit groups (dl mean / U / U with teacher l): 422148 +2.1/29/15; 422195 0.0/12/8; 423980 +1.0/-8/-7;
438102 -1.1/28/15; 466637 -1.0/-11/-4; 471685 +2.1/51/21; 483297 +2.1/24/6; 484715 +1.0/-40/-23 (4 frames each).
Leave-one-group-out ARKit U ranges 9.7..18.1, with teacher l 2.9..6.7: no single group explains it, although
483297 (52 percent) and 471685 (33 percent) give most of the swap gain.

The four frames (dl; AbsRel teacher -> student -> student with teacher l):
7c6a12bd (483297) +9.5; .488 -> .690 -> .538. 836108f1 (471685) +6.5; .096 -> .206 -> .130.
83b02bd3 (422148) +6.2; .020 -> .052 -> .023. f19f2b93 (422148) +3.7; .033 -> .054 -> .030.
Without these four, ARKit U with the student's own l is -0.3 lp (and +1.5 with teacher l). This exclusion is post
hoc and chosen on the outcome; it shows concentration and is not an estimate of anything.

## 2. How much of the per-image U log-ratio does dl explain?
Per-image U = 100 ln(AbsRel_student / AbsRel_teacher); 4 frames per group.

| set (frames/groups) | r(U, dl) | R2 | r on group means | R2, dl signed along other error | share of var(U) removed by teacher l |
|---|---|---|---|---|---|
| all (104/26) | +0.13 | 0.02 | -0.13 | 0.09 | 0.38 |
| ARKit (32/8) | +0.27 | 0.08 | +0.10 | 0.11 | 0.47 |
| AV2 (36/9) | +0.26 | 0.07 | -0.13 | 0.03 | 0.58 |
| Taskonomy (36/9) | -0.19 | 0.04 | -0.50 | 0.19 | 0.21 |

A linear fit on dl explains little (2 to 8 percent), because AbsRel depends on whether dl adds to or cancels the
error already there. "Other error" = sign(student mean_log - dl). The exact nonlinear test is the swap itself
(variance column; it is not an additive decomposition).

The student also has a non-scale offset: student minus teacher mean log error minus dl (geometry/focal/shift) is
ARKit +2.0 (sd 2.0, 28/32 > 0), AV2 +5.5 (36/36 > 0), Taskonomy +2.2 (30/36 > 0). On AV2 the teacher under-predicts
(mean_log -11.9) so this offset helps; on ARKit the teacher is near zero or positive (+1.3) so it hurts. This is
why ARKit keeps +4.5 after the swap.

Small teacher AbsRel on ARKit (0.078, AV2 0.160) also makes a given absolute change a larger lp ratio:
ARKit family gap is 0.0113 AbsRel, of which the l swap removes 0.0077.

## 3. ARKit train vs dev
Train 44 frames / 11 groups, dev 32 / 8, no shared group ids.
| teacher or GT quantity | train mean [min, max] | dev mean | dev outside train range |
|---|---|---|---|
| teacher l (natural log) | -0.02 [-0.84, +0.50] | -0.21 | 4/32 |
| teacher phi = ln pred_fx_n | -0.10 [-0.29, +0.17] | -0.07 | 1/32 |
| GT median depth, m (diagnostic) | 1.41 [0.42, 2.49] | 1.18 | 2/32 |
| GT p95 depth, m | 2.07 | 1.70 | 1/32 |

Dev is moderately closer-range (teacher l -0.63 train sd) but mostly inside the train range. Of the four frames
above, 836108f1 (teacher l -0.97) and 83b02bd3 (+0.51, just above train max +0.50) are outside; the other two are
inside. Image sizes are the same two shapes (portrait share 12/44 train, 12/32 dev). Predicted depth range: not in
records.

## 4. GT-free student quantities against dl (hint only)
No consistent predictor. Student l: r +0.18 train (132/33), +0.13 dev (104/26); ARKit +0.19 train, 0.00 dev;
AV2 -0.27 / -0.30 (group means +0.05 / -0.23); Taskonomy +0.13 / +0.37 (group means -0.45 / +0.08).
Image aspect on ARKit flips sign (train +0.21, dev -0.22). Student shift on ARKit dev r +0.43 (group means -0.05),
dev only. Student phi dev r about 0 overall (ARKit -0.05). Student phi and shift on train frames: not in records.
E028 already found that a ridge on the 1024-d student features does not beat bias-only (2.533 vs 2.553 lp).
