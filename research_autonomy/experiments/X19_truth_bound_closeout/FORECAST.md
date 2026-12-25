# X19 forecast, written after my recount printed and before any TB1 output was opened

**Written:** 2026-12-24, about 21:05 EST.

## Run record

`recount.py` ran once, at 21:00:26 EST.
- Exit status 0; `recount.err.txt` is empty.
- Wall time 5.9 s, CPU 5.9 s, peak memory 153 MB.
- Outputs: `recount.out.txt`, `recount_per_run_sd.csv` (838 rows) and `recount_controls.csv` (1,200 rows).
- No repeat.

## Controls

- **Table 4.** All ten sets reproduce the printed n, c, c_place, S and steadier line.
- **Matches within 1e-6.** The npz columns match the Table 4 file to 5.0e-7. The gate1 arms match one to one, also to 5.0e-7.
- **Plants.** 200 of 200 on DDAD, KITTI, NYUv2, iBims-1 and ZEDD. HAMMER has **187 of 200, so the control fails**.
- **Null control.** It gives B exactly on all six sets.

## My recount, camera unknown (the headline)

| Set | R | B (run) | U | S | Mark |
|---|---:|---|---:|---:|---|
| DDAD | 19 | .038 (depthpro2_h) | .050 | .034 | no pass |
| NYUv2 | 22 | .051 (moge2_vitl_normal) | .063 | .053 | no pass |
| KITTI | 19 | .034 (unidepth_v2_vitb) | .044 | .046 | PASS, at most .62 of .69 |
| iBims-1 | 22 | .096 (foundationgeo) | .114 | .129 | PASS, at most .57 of .73 |
| ZEDD | 8 | .212 (foundationgeo/U) | .273 | .286 | PASS, at most .65 of .71 |
| HAMMER | 22 | .077 | .115 | .149 | too few places, and its control fails |

KILL line: **yes**.

## Forecast for the comparison with TB1

The brief already quoted TB1's headline values: DDAD U .050, NYUv2 U .062, KITTI U .043, ZEDD .64 of .71, KITTI .61 of .69, HAMMER 184 of 200. So this forecast is not blind to them. It is blind only to TB1's code and per-run values.

1. **The KILL holds in both.**
   - DDAD U is .050 against S .034, a margin of .016.
   - NYUv2 U is .063 against .053, a margin of .010.
   - Both margins are far outside the ±.002 that a different random stream can move U.
2. **KITTI's pass is the line most likely to move.**
   - My U is .044 against S .046: a margin of .002, equal to the tolerance.
   - TB1's quoted .043 lies within ±.002 of mine.
   - Another random stream could put U at .046 or above and turn the pass into no pass.
   - So the KITTI pass is not robust to Monte Carlo noise at 20,000 redraws.
3. **ZEDD and iBims-1 will agree on PASS.** Their margins are .013 and .015. ZEDD's U²/V should differ from TB1's .64 by no more than .01 to .02.
4. **HAMMER's plant count will agree within ±3.** Mine is 187 and TB1's quoted value is 184, exactly at the tolerance. Both fail the 190 mark.
5. **Point SD_r and eligible counts should be identical.** Any mismatch would come from one of these:
   - the camera group of `metric3d_v2` and `metricanything_depthmap`;
   - whether the combinations enter the true-camera group (I put them in camera unknown only);
   - how "verified five" is read. I print three readings and expect TB1 to have used one of them;
   - whether `metricanything_depthmap` counts as one of the five (I count it as MetricAnything).
