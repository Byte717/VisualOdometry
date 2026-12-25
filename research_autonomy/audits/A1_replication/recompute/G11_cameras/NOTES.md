# G11_cameras: blind recomputation notes (audit A1, paper draft 10)

Readings were fixed in `readings_before_computing.md` before any value was computed. Results are in `recomputed.json`: 35 rows, 31 computed and 4 cannot. No row in this group has an interval, so no bootstrap was run.

## Method
**DIODE (S6; L534.*, L351.2/.3/.5, L75.4, L512.2).** The checkout has only one per-pair DIODE file, X15 `lens_result.json`. It also holds aggregates (I checked only its key names and types, no values), so I did not use it. Instead I recomputed the check from the 771 photos of the MoGe benchmark copy on iLab (`/common/users/$USER/vo/data/moge_eval/DIODE/val`). The method follows X15 `RULES.md` Part A:
- `pairs_from_names.py` forms the 675 pairs from the file names: 425 sideways and 250 tilt.
- `run_match.py` with `match_remote_body.py` runs on iLab through stdin and writes nothing there. It uses grey SIFT (nfeatures 8000, OpenCV 5.1.0), a forward ratio test of .75 plus a mutual nearest-neighbour check, and a RANSAC homography (3 px, 10,000 iterations, confidence .99999, seed 20261224). A pair is usable if it has at least 50 inliers, at least 40% of its matches are inliers, and the inliers fall in at least 6 of the 48 cells of 128 px. The inlier points are stored in `match/`.
- `fit_local.py`, run locally with scipy:
  - For each lens it finds the best factor s in [0.4, 2.5], using the turn and tilt in the names. Signs and the level code are chosen by rule A4; the choice is turn sign -1, tilt sign +1 and level code 10 for both lenses.
  - It also runs a free fit of f (fx = fy, centre 512, 384) together with a rotation: soft_l1 loss with scale 1 px, five starts taken from the homography, lowest cost kept.
- `diode_aggregate.py` computes the row quantities.
  - fx is the median free-fit f over usable sideways pairs, and fy the same over usable tilt pairs (rule A5).
  - The turn is the median free-fit angle over all usable pairs.
  - The width misfit is 100·(fx/1321.38 − 1).

**HAMMER/ETH3D (S8; L651.5–.16, L651.w2).** These come from X16 `lens_hammer.jsonl.gz` and `lens_eth3d.jsonl.gz`, one record per pair, with definitions from `SPEC_hammer.md` (`hammer_eth3d.py`):
- "Within 5%" means |ln s| ≤ .05.
- The scene of a HAMMER record is the part of its name before `_traj`.
- 582 is the 0-based file position of the only `no epipolar fit` record. That class was added after the crash, according to the change note in the SPEC.

**Correction, 2026-12-25 (A1 lead).** The selection below used the `_withK` suffix and so shared the paper's own error (A2 #2): it misses `metric3d_v2` and `metricanything_depthmap`, which are true-camera runs (sections 3.2 and S1). L651.1/.3/.4/.w1 were recomputed in `fix_selector/` and are classed by that recompute (see RESULT.md and COMPARE_FINAL.json, pass 3).

**23 runs (L651.1/.3/.4/.w1).** These come from `results/dimed_errors/errors_44runs.npz`, using the `_withK` runs (`hammer_runs.py`). The mean signed e on HAMMER counts the 7 scenes equally, with photos equal within a scene. The npz place labels give HAMMER 7, ETH3D 10 and DIODE 20 places, as in Table 4.

## Values (primary reading)
| Row | Value |
|---|---|
| L534.1 pairs | 675 |
| L534.3 usable | 607 |
| L534.6 failed | 68 |
| L534.4 scans | 20 |
| L534.5 scenes | 6 |
| L534.w1 failed indoors | 68 of 68 |
| L534.w2 failed with fewer than 50 points | 64 |
| L534.w3 s(L1321) within 5% | 607 |
| L534.w4 s(L887) within 5% | 0 |
| L534.10 / L351.2 fx | 1336.34 px |
| L534.11 / L351.3 fy | 1320.86 px |
| L534.12 turn | 20.006° |
| L75.4 / L512.2 width misfit | 1.132% |
| L351.5 (kind A) | 1.136% |
| L651.1 runs | 23 |
| L651.w1 runs only with true camera | 4 |
| L651.3 min | +.1044 |
| L651.4 median | +.2418 |
| L651.5 | 582 |
| L651.w2 | 1 |
| L651.6 ETH3D usable | 158 |
| L651.7 ETH3D scenes | 9 |
| L651.9 HAMMER usable | 342 |
| L651.10 HAMMER pairs | 1463 |
| L651.11 HAMMER scenes | 7 |
| L651.12 HAMMER within 5% | 88.89% |
| L651.14 / L651.16 | 2.0% |

Cannot: L532.w1 (a claim from the authors' own literature search) and L538.1–3 (a synthetic simulation whose inputs are not stated; its program and output are forbidden).

## Ambiguities (alternatives in recomputed.json)
- **Ratio test.** Applied in both directions, 606 pairs are usable instead of 607.
- **fx and fy.** Taking the median best s × the stated focal gives 1336.74 and 1321.09.
- **Width misfit.** The s-based value is 1.16%; measured against 1321 instead of 1321.38 it is also 1.16%.
- **Turn.** The median per kind is 20.008 (sideways) and 20.004 (tilt); the mean is 23.5 because a few fits are outliers.
- **HAMMER mean.** With photos equal instead of scenes, the values are .1034 and .2559.
- **2% bound.** Read as |s − 1| instead of |ln s|, it is 2.02%.

## Disclosures
- The listing of the moge_eval folder on iLab showed the ETH3D folder names, including the three locked scenes. None was opened.
- The iLab login lapsed once during the run. The last 4 scans were fetched after it came back; everything was then refitted on all 20 scans.

## Files read
See `files_read` in `recomputed.json`.
