# ML-2 step 0: result (2026-12-25, run 00:18 EST)

**Verdict by the rules: NO-GO.** P(PASS | σ_T 0, σ_a .02) = .055, against the GO mark of .80.

- **What decides it:** the ruler's noise where a truth error cannot enter. σ_m (two photos of one room) is .111 [.048, .160] from 67 rooms, far above the bar .0375.
- **There are enough rooms:** N = 125 of 215, df 110.
- **Run:** rules RULES.md v2 (sha256 9ebdf4f5…, commit a6f59ee), program `code/ml2_step0.py` (sha256 a540bfec…, the same hash on ilab3). One run on ilab3: 80 s, 91 CPU s, 0.24 GB. Output `out_step0.txt`.
- **Data:** [E], NYUv2 test photos, the benchmark's own truth.

## Gates (all held)
- File sha256 as logged; the class ids match `names`.
- 654 photos, 215 scenes, 0 shared (the scene order is settled; sent to the directions-review session).
- Gate A: largest relative difference between the benchmark depth and the official depths (crop) over all 654 photos 6.8e-5 (≤ 1e-4).

## Counts
- **Floors and objects:** 503 of 654 photos have a usable floor; 339 usable objects.
- **Rooms:** 125 of 215 usable, with 418 test photos; they touch 116 of Table 5's 157 blocks.
- **By class (objects / rooms):** table 146 / 78, counter 95 / 40, desk 83 / 28, door 13 / 11, kitchen island 2 / 2.
- **Step-1 room values,** one per room: counter 40, desk 27, door 9, table 49. 11 (class, room type) groups with ≥ 3 rooms plus 4 classes give G 15, df 110.
- **By room type:** bedroom 22, living room 22, kitchen 21, dining room 16, bathroom 12, classroom 10, other 22.
- **Selection under a planted truth scale** (e^t on every photo, t = ±.053, ±.10): 2-5 objects lost and 2-5 gained, rooms 124-126. The windows do not select rooms by their truth error.
- **Filled share:** the truth is filled (not measured) in a median 22% of a usable room's pixels (IQR 19-25%). A step-1 PASS would bound only the measured part.

## The ruler's noise
| | Pairs (rooms) | σ = √(mean d²/2) [95%] | Robust 1.4826 MAD/√2 | Kurtosis of d |
|---|---:|---:|---:|---:|
| (i) two objects, one photo | 34 (33) | .1145 [.0629, .1603] | .0291 | 7.1 |
| (ii) two photos, one room (σ_m) | 67 (67) | .1115 [.0483, .1596] | .0283 | 17.3 |

## The simulation (rules §4)
- P(PASS | σ_T 0) at bar .0375 is .076 / .071 / .055 / .038 for σ_a 0 / .01 / .02 / .03.
- At bar .045 it is at most .117. With σ_m known, .076. With heavy tails at kurtosis 17.3, .151.
- The literal reading of the spec (nothing subtracted) gives .000.
- Coverage of the bound at the boundary: .028 / .024 against nominal .025.

## Described afterwards (not a verdict; chosen after the noise was seen)
- **The mean square is driven by a few gross pairs.** The robust noise is about .028, a quarter of σ_m, and the kurtosis is 17. Most pairs agree to about 3%, while a few differ by 20-50%: likely a different item or a partly seen top in the other photo.
- **Simulation at the robust value .0283** (M 67, df 110): P(PASS | 0) is 1.000 / 1.000 / .984 / .403 for σ_a 0 / .01 / .02 / .03.
- **So the ruler is good where it works, and the frozen mean-square rule cannot use it.** A step 0' with a robust noise and a robust step-1 estimator, fixed in advance, would probably GO at σ_a ≤ .02.
- **That would not be blind.** The noise values are now seen, so a step 0' needs the team lead's yes and should say so. Separately, a look at the gross pairs (which items, which photos) would tell whether they are a fixable selection problem (e.g. requiring the same instance outline across photos) or real.

## Decision (team lead, 2026-12-25 ~00:45 EST)
**ML-2 stops here, NO-GO.** It was a clean run of a frozen rule. No step 0' on NYUv2, for three reasons:
- the noise values are now seen;
- even the robust version swings from .98 to .40 between σ_a .02 and .03, a prior nobody has pinned;
- the expected value is low.

A robust-noise, robust-estimator design is worth freezing only on a **fresh** set with object labels, before its noise is seen. The gross pairs are not inspected further. The NYU file stays on ilab3; deleting it is the owner's call.

## Kept
- `nyu_depth_v2_labeled.mat` stays on ilab3: `/freespace/local/$USER/ml2_nyu/`, 2,972,037,809 bytes, sha256 2d724b0c…86aa.
- The program copy and its outputs are in `~/ml2/` on iLab (home).
- Cite Silberman et al., ECCV 2012.

## Cost
0 GPU h; 91 CPU s for the run, plus seconds for the checks; 2.97 GB downloaded (approved); about 1.5 agent h (two reviews and one check).
