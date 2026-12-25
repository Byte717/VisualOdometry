# X22, second reading: do the two lines share error from place to place on whole photos too? Rules written before counting (2026-12-24)

**Why.** The paper's second main statement (Table 4, [E]) is that the size errors of the MoGe line (MoGe-2, MetricAnything) and the Uni line (UniDepthV2-L, UniK3D-L) rise and fall together from place to place on five of the seven benchmarks. Its errors come from the loader's cut photos. X22's records hold the same four models on whole photos. No model is run; CPU only.

**What I have seen before writing this.** The verdicts and `after.out.txt` of X22, among them the mean signed error of each model per set. No correlation, c or place part on whole photos of these records. From D144: on 40 photos of NYUv2 the shared part stood in both ways; on KITTI, ETH3D and DIODE neither way showed it with so few photos.

**Counting** (`code/x22/shared.py`). As in Table 4: error of a line = mean of its two models at a place; c = 1 − mean(D²)/(2V); c_place the same after each line's mean over the places is taken away; 95% intervals from 10,000 redraws of places, the same draws for cut and whole. Camera unknown is the main reading, the true camera is description. DIODE is not run again.

The cut column must give c and c_place of Table 4 back (point values within .01); if not, nothing is read. The average of models is the mean of their signed errors, which is close to, not the same as, the error of the averaged map.

**Reading.**
1. On each of the five sets where the place part is shown on cut photos (NYUv2, KITTI, iBims-1, DDAD, HAMMER): "shown on whole photos" if the interval of c_place lies above 0, else "not shown". The paper gets the count of the five, whatever it is, and the names. ETH3D is given too.
2. The feeding changes a set's place part only if the interval of the paired difference excludes 0.
3. Averages in ln depth, over seven sets as in Table 5: the average of the four models of Table 1 (MetricAnything, FoundationGeo-1.1, UniDepthV2-L, UniK3D-L) and the average of all five models run, over MoGe-2 and over MetricAnything: "shown" if the interval lies above 0.

**Forecast.** Shown on at least four of the five: 70%; on KITTI 60%, on HAMMER 50%. Averages over MetricAnything shown: 90%.

**Limits.** [E]. Same photos, places and measured depth as before, so a wrong truth can look the same here too: it does not depend on how a photo is fed.
