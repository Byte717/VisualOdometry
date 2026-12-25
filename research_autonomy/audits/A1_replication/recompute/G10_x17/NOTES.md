# G10_x17: blind recomputation notes (audit A1, paper draft 10)

Group: S8 "What does it", X17 feeding steps, MoGe-2 (normal) on 40 KITTI photos. 43 rows, all computed (none "cannot").

## Data
- `research_autonomy/results/x17/records.jsonl`: 960 records = 40 photos x settings (A0, W18, W36, T18, T36, C18, C36, L18, L36, Lp, S36) x camera (U, K, X). Fields used: `new` (median over all measured points of ln(pred/truth), no mask), `old` (A0 only: own mask, truth .1 to 80 m, ln of ratio of medians), `window` (W on the pixels that C shows), `fov`, `fov_true`, `hw`.
- Per-point files `results/x17/points/NN.npz` on iLab (`/common/users/$USER/vo/results/x17/points/`), fetched read-only with `ilab get` into the session scratchpad (252 MB, not kept in the repository). Their sha256 values match the cluster copies, and the cluster `records.jsonl` matches the checkout. From these files I recomputed `new`, `window` and A0 `old` with 0 difference (old: < 1e-15). They were needed for the same-point strip comparison, the depth shift in metres, the depth bands and the constant-by-depth rows.
- Stored old errors (L609.2): `DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/D001_main/per_image.csv`, model A.vitl (sha256 280741fd..., the model file named in the X17 SPEC), KITTI, 1,800 tokens, input 384 px, field `log_ratio_median_of_medians`.
- Published errors (L609.3, and the alternative gap): `results/dimed_errors/errors_44runs.npz`, runs `moge2_vitl_normal` and `moge2_vitl_normal_withK`.
- Places: the 40 photos fall in 28 drives, which matches KITTI (28) in Table 4. Photos count equally within a drive and drives count equally.

## Method
- Bootstrap: redraw the 28 drives with replacement, using the same draws for every quantity in a comparison (ratios and gains are recomputed in each draw). 10 seeds (1 to 10), B = 1,000 each, numpy linear percentiles 2.5 and 97.5. lo/hi are the means over seeds; lo_sd/hi_sd are the standard deviations over seeds. No exact intervals (28 places).
- Constant: e_c = e + .0407 exactly, because adding a constant shifts the median by that constant.
- Mapping C to W: offset ((W−C)//2, 0 rows). S to C: rows offset (hC−hS)//2. Both checked against the truth maps for all 40 photos.

## Readings (primary, fixed before comparing with the printed values)
- L609.2 / L609.3: median over the 40 photos of |X17 − stored|. Reported value is the larger of the two cameras. Alternatives give each camera separately, the difference of the two medians, the maximum and the mean.
- L611.1/2: per photo, the mean of C18−W18, C36−W36, L18−T18 and L36−T36 (the paper's own definition).
- L611.6/8 (whole difference): X17 L36 new score minus X17 A0 old score (the SPEC "Gap"). Alternative: stored published minus stored old.
- L611.11–14 (tokens, turn): the mean of the four factorial comparisons of each step, parallel to the cut. The paper does not define these. The SPEC chain (tokens W36−W18; turn L36−C36) is given as an alternative.
- L611.15: per photo, the 4-comparison cut effect is < 0 with U and > 0 with K.
- L611.16–19: "same points" means C's measured points; the records field `window` is used.
- L611.21/22: Lp − T36 (SPEC "T to L with 2,174"). Alternative: Lp − W36.
- L613.2–7: K, 3,600 tokens, no turn: W36_K (whole) and C36_K (cut).
- L613.8–11: median `fov` / `fov_true`, unknown camera, C36 and W36. The FOV is horizontal (fov_true = 2 atan(1242/(2·721.5)) = 81.43).
- L613.12/13: per photo mean of d_K − d_U (metres) at the measured points, with drives counted equally. Within each photo the shift is constant: SD at most 1.6e-6 m.
- L613.14/16: per photo band median of ln(d̂/d) on C36_K minus that of W36_K at the same (C) points, with drives counted equally.
- L613.19/21: per photo band median of ln(d̂/d) on C36_K, with drives counted equally.
- L613.22: lower edge of the first 1-m bin (from near) where the drives-equal band harm |e+.0407| − |e| ≤ 0 → 14 m.
- L613.23: smallest D for which the band of points beyond D is helped on more than 20 of the 40 photos → 8 m. The alternatives include a check with bands whose edges come from the text (8/12/18/30 m). It is circular (edges taken from the text): 12–18 m is neutral (20/40 photos helped), and 18–30 m is helped on 31/40 photos.
- L613.w1: pooled share of points of the cut photos with true depth < 12 m.
- L615.2/3: S36 minus W36 on the strip's points.
- L615.5: the most frequent date prefix of the photo ids.
- L609.w1: SPEC "Before the run": "Two fresh agents reviewed rules and programs".
- L611.20 (A): 1242/750.

## Files read
TASKS.json; LIST.json; LIST.md (header, Tolerances, Blindness, G10_x17 rows); PAPER_DRAFT.md (lines 60–127, 229–243, 259–268, 505–530, 576–625); experiments/X17_feeding_steps/SPEC.md; results/x17/records.jsonl; iLab results/x17/points/*.npz (and remote sha256 lists); results/dimed_errors/README.md and errors_44runs.npz; DepthModelMax_Research v5 campaign: manifests/cohort_v1.json, experiments/D001_main/{per_image.csv, records.jsonl, models.json}, D001_pilot/records.jsonl (domain counts), VOD-E003_teacher_baselines/*/per_image.csv (headers and family counts only, not used). Not opened: RESULT.md, judge.out.txt, after.out.txt, results/x17/log.txt, any code, NUMBERS.md.

## Outputs
compute.py, compute_alt.py, make_output.py, per_photo.csv, stage1.json, alt_thresholds.json, recomputed.json.
