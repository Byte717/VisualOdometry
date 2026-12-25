# DS-I1: one moment, two calibrations. Result
2026-12-25. Rules: `DS_I1_RULES.md` with amendment 1 (written before any number). Program `ds_i1.py`, one run, 40 seconds. No recount, because no sentence of the paper changes.

**Word: "not measured".** Control 1 failed. Points of the first depth file of the double photo, moved by the difference of the two calibration files, hit the second file in 57% of the cases (80% needed). **Without moving them it is 94%.** So the depth files do not contain the difference that the calibration files show. Control 2 (planted tilt) passed (1.002 to 1.008).

## Looked at afterwards (`ds_i1_after.py`; cannot change the word)
| Pair | Camera mounts differ by at most | Laser file earlier or later by | Speed x that time |
|---|---:|---:|---:|
| 000151+000172 | .13 m, .05 degrees | 10 ms | .13 m |
| 000152+000168 | .19 m, .09 degrees | 20 ms | .24 m |
| 000165+000185 | .12 m, .03 degrees | 11 ms | .15 m |
| 000170+000180 | .10 m, .02 degrees | 15 ms | .22 m |

- **The files differ mostly by the car's own movement.** The shift lies along the car, and the time between laser and photo explains its size roughly, in the first pair exactly. It is not a second calibration.
- **The double photo has practically the same depth in both scenes:** at the 36,545 pixels measured in both files, the median difference is .001%, and 99% agree within .1%. So these two scenes use the same laser-to-photo fit.

## What this means
- The overlap says nothing about how good DDAD's calibration is. The idea is closed. TB1 stays open for DDAD.
- Warning for others: the camera mounts in DDAD's calibration files are not fixed mounts. They change from scene to scene by 10 to 20 cm. For laser-to-photo work use the poses of the scene file. X20 uses only the camera poses, so it is not affected.
- The double photo is one photo with one truth. In our 1,000 it counts twice.
