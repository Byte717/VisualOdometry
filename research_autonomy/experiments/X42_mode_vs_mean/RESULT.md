# X42: mode vs mean of the teachers' size errors (idea 4 pre-check) and same-camera focal pooling (idea 2(b) Stage 0) [E]

2026-12-28, CPU only, stored records, no model run, not committed. Marks: `RULES.md` (written before any number; Amendment 1, made after the first run, replaces one mis-specified check and changes no mark). `analyze.py` → `analyze.out.txt` (whole output, input SHA-256). Data: X37's 3,554 whole photos (NYUv2, KITTI, ETH3D, iBims-1, DDAD, HAMMER), none lost. Counting as X37: places equal, sets equal, 10,000 place redraws. Gain % = 100·(1 − candidate/mean); positive = candidate better. **All data are exposed [E]: this can only describe or reject.**

## Part A: mode vs mean (photo error = |estimate|, ln units)
| Teachers, camera | mean | median | mode β=4 (gain) | mark |
|---|---|---|---|---|
| **(a) 6, U (primary)** | .083 | .084 (−1.7 [−5.4, 2.0]) | .089 (**−8.2 [−14.2, −1.7]**) | **KILL** |
| (a) 6, K | .074 | .075 (−1.9) | .078 (−5.4 [−10.7, −0.6]) | KILL |
| (b) 5, U | .089 | .090 (−1.4) | .092 (−3.3 [−8.0, 1.2]) | TIE |
| (b) 5, K | .082 | .083 (−0.6) | .083 (−1.0 [−3.6, 1.3]) | TIE |

- **No cell favours the mode.** Its point estimate is worse in all four cells. β = 16 is worse again ((a) U −14.3 [−21.4, −7.1]). β = 1 behaves like the median: the summed kernel's maximum always falls on one teacher's value. With 5 teachers that is the median itself. With 6 it is one of the two middle values, so (a) U scores −8.3.
- **The compatibility decode (iv), as IDEAS §4 writes it, is not a mode-seeker.** The β cancels out of the decode: Σ_k(β ln m_k + β|u_k−u|)² = β²Σ_k(ln m_k + |u_k−u|)². So the decode is the same for every β (max difference 0.0000).
  - Outside the teachers' range, ln m is a tent. Its centres are c_R = ln mean e^{e} on the right and c_L = −ln mean e^{−e} on the left. A tent with fixed height lands near (c_L+c_R)/2 ≈ mean + κ₃/6, where κ₃ is the third cumulant (skew) of the teachers' values. Per photo, the decode is within a median .0016 of this midpoint.
  - Result: (iv) = .083, −0.0 [−0.7, 0.6] against the mean.
  - In the noiseless case (all e_t equal) every estimator returns u* exactly. A target [m]^β has the same argmax as m whatever β is. Putting β inside the kernel moves the decode only at β = 16 (−2.4 [−4.9, 0.2]).
  - This decode reads a **compatibility score**: unnormalised and fitted with a curve. No probability distribution is involved.
- **Shared failures F** (at least 4 teachers on one side beyond ±.2):
  - Size: (a) U 248 photos (7.0%; 6.0% when places and sets are weighted equally). 164 of them are HAMMER. (a) K 195 (5.5%).
  - On F, every teacher fails in the same direction (median share 1.00). The mode does not help there; it hurts: (a) U −11.9 [−15.7, −8.4], (a) K −8.3 [−13.5, −3.2]. (b) is within ±1.
  - The mode picks an extreme teacher, where the mean at least averages in the less-wrong ones.

## Part B: focal pooling over same-camera groups (U, |ln f_label/f_true|)
- **Records that exist.** There are no local per-photo, per-teacher fov records for ARKitScenes, Argoverse 2 or OctoSense; R2's `gate2_*.json` hold aggregates only. X37's records do qualify: each has fov, fov_true and the fed size per teacher and photo. Groups = one set, one X37 place, one true fov and size: 556 groups, median 3 photos, iBims-1 all single photos.
- **Primary, ensemble (a), photo included in its own group: per-photo .070 → pooled .067, gain 4.4 [1.8, 7.0] → KILL** (mark: < 5%). (b): 4.0 [1.2, 6.7]. Leaving the photo out of its own group gives 4.1.
- The focal error is mostly shared within a group: the mean |group median| is .077, while the mean |photo − group median| is .028.
- Change in focal error per set (point values): NYUv2 −22%, ETH3D −13%, KITTI −7%, iBims-1 and DDAD 0, HAMMER +3% (worse).
- Sensitivity, no mark: pooling over a whole set per true fov (fixed-lens grouping) gives 14.0 [9.1, 19.1]. Its interval ignores that every place in the set shares one pooled value. X10/K53 already tested fixed-lens pooling; it reported size error, not this label error.
- **For the unseen-family Stage 0** (not run): run 5–6 teachers in U mode on about 1,000 whole photos in about 100 groups of 8 or more with a true K (OctoSense sequences, Infinigen2 clips, ARKitScenes visits). Scaled from the X22/X36 logs, that is about 0.5 A6000 GPU-h. Given this kill, I do not recommend it.
