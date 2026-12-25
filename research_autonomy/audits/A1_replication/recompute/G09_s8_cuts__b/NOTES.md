# G09_s8_cuts__b: blind recomputation notes

57 rows (lines 594, 596, 600 to 604, 607, 617, 645). All have status computed. Values are in `recomputed.json`.

## Data (raw, per photo)
- Published runs of [1]: `research_autonomy/results/dimed_errors/errors_44runs.npz`. Runs used: `moge2_vitl_normal(_withK)`, `metricanything_pointmap(_withK)`, `foundationgeo(_withK)`, `unidepth_v2(_withK)`, plus `moge2` for one alternative.
- Our older uncut runs: `research_reset/experiments/E020_camera_consistency/records_{moge2_vitl,metricanything,foundationgeo,unidepthv2}.jsonl`. Each file has 191 photos. `full_U.log_scale` is the unknown camera and `full_K.log_scale` the true camera. The stored value is ln(median pred / median true) on the model's own mask. Its sign matches e: the correlation with the published e is positive on every set.
- The E020 `moge2_vitl` weights hash to `moge-2-vitl-normal`, the version with normals (checked with sha256 of the local checkpoint).
- Matching: `DepthModelMax_Research/campaigns/v5_macos_20261216/manifests/cohort_v1.json` maps each sample_id to its source file. All 191 photos are found in the npz: NYUv2 40, KITTI 40, ETH3D 31, DIODE 80.
- Places come from the npz labels: NYUv2 uses blocks of 8 photo numbers (int(file)//8). The full sets give the place counts of Table 4 (157, 28, 10, 20). Within the 191 photos there are 40 NYUv2 blocks (one photo each), 28 KITTI drives, 10 ETH3D scenes and 19 DIODE scans.

## Method
- M = mean |e|, with photos equal within a place, places equal within a set, and sets equal. Gain = 100·(1 − M_new/M_ref). "Plus the constant" means e + .0407.
- Intervals: whole places are redrawn with replacement within each set, with the sets fixed. Every quantity in a comparison uses the same draws. Percentile 2.5/97.5 (numpy linear), 10 seeds × B = 1000. The reported ends are the means over seeds, with the s.d. over seeds.
- L607.2 is printed as "worse", so it is reported as −gain with the interval ends swapped.
- L607.1 is uncut gain minus cut gain, computed on the same draws.
- The counts L607.w1 to w4 and L617.w1 are taken from the recomputed points and intervals.

## Readings and ambiguities
- **L594.9/10:** the "middle photo" is read as the median over the 80 DIODE photos of |e_ours − e_pub|. Alternatives given: |median Δ| and mean |Δ|.
- **L594.w2:** 1800 tokens (E020 model json) divided by 3600 tokens. The 3600 comes from our X22 runs that reproduce the published errors; the token count of [1] itself is not stored.
- **L604:** the weighting is not stated. The primary reading has drives equal (the default in section 3.1). The photos-equal mean and the median are given as alternatives.
- **L607.7:** ETH3D has 10 places, but the paper does not call this interval exact. The primary is the bootstrap. Exact enumeration (all 10^10 draws, 92,378 multisets) is given as an alternative. All five percentile methods give the same ends.
- **L617.1/2:** "correlation" is read as the Pearson r of the NYUv2 place errors. The MoGe line error is the mean of MoGe-2 (normals) and MetricAnything; UniDepthV2-L stands alone. The camera is unknown. c_place, Spearman, and (for cut) plain MoGe-2 in the MoGe line are given as alternatives.
- **L617.3–6:** the three-model average is the mean of the signed per-photo e, because no per-pixel maps are stored.
- **L645.11:** no raw per-photo loader-geometry records exist. The X16 cutouts results exist only as `*.out.txt`, which are forbidden, and iLab `results/x16` holds only the lens files. The value is therefore a reconstruction from:
  - the NYUv2 camera and stored size (`cohort_v1.json`), which are identical for all photos;
  - the loader-cut frame size and field of view from `results/x22/records.jsonl.gz`, frame L, which are identical for all 33 photos that have one.
  
  The turn (1.56°) is the minimal rotation onto the ray through the middle of the photo. The share is the pixel area of the cut, mapped back into the stored photo, divided by the stored area: 95.48%. The solid-angle share is given as an alternative: 96.36%.

## Files read
See `files_read` in `recomputed.json`. I did not open NUMBERS.md, any code of the repository, any `*.out.txt`, or any RESULT, summary or judge file. Exception: iLab `~/ilab1`, a script in the iLab home directory, printed 5 lines through a `cat`; it was not used.

## Scripts
`build.py` builds the per-photo table (`photos.npz`). `compute.py` computes all rows (`raw_results.json`). `nyu_cut_share.py` computes L645.11 (`nyu_cut_share.json`). `assemble.py` writes `recomputed.json`.
