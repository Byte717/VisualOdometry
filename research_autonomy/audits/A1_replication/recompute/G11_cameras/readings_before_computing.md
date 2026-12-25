# G11_cameras: primary readings, fixed before any value was computed (2026-12-24)

DIODE (S6), method from paper S6 + X15 RULES.md Part A (pre-run rules), recomputed from the 771 photos on iLab
(/common/users/$USER/vo/data/moge_eval/DIODE/val, the MoGe benchmark copy), because the only per-pair file in the
checkout (X15 lens_result.json) also holds aggregates and is therefore forbidden by the task's blindness rule.
- L534.1 pairs: sideways (same scan, same tilt code, turns 20 deg apart incl. across 360) + tilt (same scan, same turn, tilt codes 20 apart), from file names.
- L534.3 usable: RULES A3 (SIFT <=8000, mutual NN + ratio .75, homography RANSAC 3 px, 10000 iters, conf .99999, seed 20261224; >=50 inliers, >=40% of matches, >=6 of 48 cells of photo 1).
- L534.4/.5: distinct scans/scenes among usable pairs. L534.6: 675 - usable. L534.w1: failed pairs from indoor scans.
- L534.w2: failed pairs whose inlier count < 50 ("too few matching points"); alt: first-failing reason classification.
- L534.w3/.w4 primary: per-pair best factor s (names used, signs chosen per RULES A4) of L1321 / L887 within [0.95, 1.05]; alt: free-fit f within 5% of 1321.38 / of 886.81 or 927.06.
- L534.10 fx primary: median free-fit f over usable sideways pairs (RULES A5 'best values'); alt: median s_side(L1321) x 1321.38.
- L534.11 fy primary: median free-fit f over usable tilt pairs; alt: median s_tilt(L1321) x 1321.74.
- L534.12 turn primary: median free-fit turn (deg) over all usable pairs; alt: per kind.
- L75.4 / L512.2: 100*(fx_primary/1321.38 - 1) in %.  L351.5 (kind A): 100*(1336-1321)/1321 from printed numbers.
- L351.2/.3: reuse L534.10/.11.
- L532.w1, L538.1-3: cannot (literature claim; simulation inputs not stated).

HAMMER / ETH3D (S8), from X16 lens_hammer.jsonl.gz and lens_eth3d.jsonl.gz (per pair), definitions from SPEC_hammer.md:
- L651.10 = number of HAMMER pair records; L651.9 = usable==true; L651.11 = distinct scenes (prefix before '_traj') among usable.
- L651.6 = ETH3D usable; L651.7 = distinct ETH3D scenes (prefix before '/') among usable.
- L651.12 = 100 * share of usable HAMMER pairs with |ln s| <= .05 (SPEC definition of 'within 5%').
- L651.14/.16 = max over the 7 scenes of |median over usable pairs of ln s| x 100 (SPEC uses |ln s| for 'within x%'), np.median; alts: |exp(median)-1|, lower/upper middle.
- L651.5: 0-based index of the first pair recorded as 'no epipolar fit' in file order (= pairs completed before the crash), plus SPEC change note. L651.w2: from SPEC change note (record).
- L651.1/.w1: count of '_withK' runs in results/dimed_errors/errors_44runs.npz; 4 = withK runs without a no-suffix twin.
- L651.3/.4 primary: mean signed e on HAMMER with places (7 scenes) equal and photos equal within a place (paper 3.1 convention); min and median (12th of 23) over the 23 withK runs. alt: photos equal.
