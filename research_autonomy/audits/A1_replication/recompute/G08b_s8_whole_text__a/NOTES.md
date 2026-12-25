# G08b_s8_whole_text__a: blind recomputation notes

42 rows, all computed (none "cannot"). The values are in `recomputed.json`. The programs are `recompute.py` (per-photo to per-place), `boot.py` (place redraws, c_place, exact enumeration) and `assemble.py` (rows). Each ran under `~/.venvs/orin/bin/python -I` on the CPU.

## Data
- Cut photos (published): `results/dimed_errors/errors_44runs.npz`. MoGe-2 = `moge2` / `moge2_withK`, MetricAnything = `metricanything_pointmap`, FoundationGeo-1.1 = `foundationgeo`, UniK3D-L = `unik3d`, UniDepthV2-L = `unidepth_v2` (each with its `_withK` twin).
- Whole photos (ours): `results/x22/records.jsonl.gz`, frame W, camera U (unknown) or K (true). The cut-photo parity check uses frame L, which covers 179 photos (every 20th). The meaning of W/L/R and U/K/X comes from `experiments/X22_table5_uncut/SPEC.md`, written before the run. The paper does not give these codes.
- DIODE was not run again. Its published errors are used for every model in the "whole photos, seven sets" averages.
- Places are NYUv2 int(photo number)//8, DDAD int(frame)//80, KITTI drive, ETH3D scene, HAMMER scene, DIODE scan and iBims-1 photo. This gives 157/28/10/100/50/20/7 places, the same counts as Table 4. On all 3,554 whole photos the X22 place labels equal these derived labels, and no record is missing.

## Method (paper section 3)
- e is the stored per-photo value. Mean |e| counts photos equally within a place, places equally within a set and sets equally. Gain = 100(1 − M_model/M_ref). The constant: e + .0407 on MoGe-2.
- Intervals: places are redrawn with replacement within each set (multinomial counts), and every series in a comparison uses the same draw. Paired whole-minus-cut differences also use one draw for both. Percentiles use the linear method at 2.5 and 97.5. There are 10 seeds (0–9) of B = 1000. I report the mean of each end over seeds, with its sd over seeds.
- c_place: a = place mean of (e_MoGe-2 + e_MetricAnything)/2 and b = place mean of (e_UniDepthV2-L + e_UniK3D-L)/2, with unknown camera. Each line is centred on its mean over places, and c_place = 2 mean(a0b0)/(mean(a0²)+mean(b0²)). Sets with 10 places or fewer (ETH3D, HAMMER) get exact intervals by enumerating all P^P draws as multisets with multinomial weights. The P draws that put all their weight on one place leave c_place undefined, so I dropped them. All five numpy percentile definitions give the same ends there.
- Counts that depend on intervals ("shown", "ahead") use the mean-over-seeds ends. That rule was fixed before any comparison.

## Readings and ambiguities
- L16.8 / L353.w2 (count of clear rerun leads, unknown camera, whole): the result is **2**, not 1. UniK3D-L's lower end is +0.10 (sd 0.60 at B=1000, 5 of 10 seeds above 0). At B=10000 over 200 seeds it is +0.093 (sd 0.134), above 0 in 73.5% of seeds. So the count is 1 or 2 by draw noise. The alternatives are listed with the row.
- L298.9 (repeats with lower end > 0): **15 of 20** at B=10000, with seeds 1000–1019. I took B=10000 from the X22 SPEC; the paper does not give B. At B=1000 the count is 14. The expected counts are 14.7 (B=10000) and 12.1 (B=1000).
- L354.8: I read "middle photo" as the median over photos of |e_ours − e_pub|, as in SPEC control C1. Its largest value is **.000515** (MetricAnything U and FoundationGeo-1.1 U). The other reading, |median − median|, gives at most .0025 (MoGe-2 U).
- L296.w1: I counted 5 models at printed precision (< .00055). Under a strict ≤ .0005 the count is 3, and under the pre-registered C1 bound (.002) it is 5.
- L296.1: 18 = the published runs that have both an unknown-camera and a true-camera run, without MoGe-2. The 4 rerun models are those with W records on all six sets. moge2_normal (= moge2_vitl_normal) ran on 40 KITTI photos only and is not counted; counting it gives 13.
- L16.13/14 and L245.4/5: c_place minimum and maximum among the (set, feeding) pairs whose interval is above 0. The abstract range is ambiguous: it could cover both feedings or whole photos only. Both readings give .459 (DDAD, whole) and .778 (HAMMER, whole). On cut photos alone the range is .495 to .772.
- L16.w3 / L353.w1: the number of single sets whose omission makes the interval of the whole-photo true-camera harm include 0. Only HAMMER does, so the count is 1.
- L353.w4: I read "hangs on one set" as "without that set both FoundationGeo-1.1 and UniK3D-L are ahead". Only ETH3D does that, so the count is 1. Other readings give 4: four sets make at least one of the two shown, and four sets change the shown set relative to our all-set result.
- L300.6: Table S7 sign (whole gain minus cut gain) gives +0.52 [−0.27, 1.36]. In harm terms it is the negative.
- L297.3 and L302.1 are reported as harm (positive = more error), with ends swapped from the gain.
- L298.12/13: I assumed the two values are in the order FoundationGeo-1.1, then UniK3D-L.
- L300.9 / L511.1: the 40 photos are counted from the X22 control records (moge2_normal, KITTI), not from X17's own records.
- L300.w1 is arithmetic on the printed numbers: −4.1/−7.7 = .532.

## Files read
See `files_read` in recomputed.json. I opened no file under code/, no *.out.txt, no NUMBERS.md and no RESULT/judge/summary file. I saw the names RESULT.md, judge.out.txt and similar in a directory listing of experiments/X22_table5_uncut/ and did not open them.
