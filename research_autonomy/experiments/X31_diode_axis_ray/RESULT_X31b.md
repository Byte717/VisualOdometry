# X31b result: the makers' own DIODE depth files also hold depth along the axis (AXIS) [E]
2026-12-25. Amendment: `AMENDMENT_X31b.md` (commit 13e3047, frozen in `FROZEN_b.sha256`), under X31's `RULES.md`. One run on ilab3, 01:31–01:40 EST, **.42 CPU h** of the .7 approved. No download: the photos and depth files were extracted from LS1's archive (md5 5c895d…, the devkit's value) into this run's own scratch, deleted at the end. All data are exposed [E].

## Answer
**AXIS.** The makers' `*_depth.npy` of DIODE val holds depth along the camera axis, exactly like MoGe's copy.

| | Indoor val (verdict) | Outdoor val (secondary, no vote) |
|---|---:|---:|
| Photos / decisive pairs / usable by X15's rules | 325 / 291 / 225 | 446 / 384 / 384 |
| Pairs with truth (dropped: under 30 matches / x spread) | 218 (4 / 3) | 374 (10 / 0) |
| γ, median [95% range, 3 scenes redrawn] | **.0007 [.0005, .0009]** | .0007 [.00065, .0007] |
| Per scene | 00019 .0005, 00020 .0009, 00021 .0007 | 00022 .0007, 00023 .0007, 00024 .0007 |
| Sideways / tilt; side − tilt | .0010 / .0001; .0009 | .0008 / .0003; .0005 |
| All pairs lie in | [−.006, .009] | [−.005, .029] (99.5% within ±.01) |
| Median residual; intercept | .0002; .000 | .0002; .000 |

Protocol for every number: the makers' val files as stored (`*_depth.npy`, valid = `*_depth_mask.npy` > 0), the makers' PNG photos, X15's turn pairs and matching, lens 1336 / 1321.

## Controls
- **Made-up gate (npy reader), passed:**
  - γ = 0 / 1 / −1 came out AXIS / RAY / MISCODED on 96 pairs each, 100% within .1;
  - the makers'-lens plant gave −1.094 with side − tilt −.207;
  - the copies passed at 100%;
  - the lens rule chose the measured lens.
- **Copies ×(1+ρ²)^(±1/2):** γ moved by ±1.000 in 100% of pairs, indoor and outdoor. **×.9:** unchanged in 100%.
- **The photos' own lens:** X15's free fit on the makers' photos gives 1336.0 (sideways) / 1320.0 (tilt) indoors and 1336.4 / 1321.0 outdoors, with turns of 20.0°. So the measured lens applies. **The makers' stated camera (886.81 / 927.06) does not fit the makers' own photos.**
- **Lens printed both ways** (indoor):
  - with MoGe's stored lens 1321.38 / 1321.74: γ = .020 (AXIS);
  - with the makers' 886.81 / 927.06: γ = .52 (UNCLEAR). Under the makers' camera the same truth would look half way to range.

## The makers' files against MoGe's copy (printed, no vote; every photo)
- **Same pictures:** the median grey difference is 1 level on all 771 photos (maximum 1). MoGe re-encoded the photos as JPEG; it did not re-cut them.
- **Same depth values:** on pixels valid in both, ln(npy / png) has a median of at most 9e-5 for every photo. Its slope against ½ ln(1+ρ²) is at most 4e-4. MoGe converted nothing: its `depth.png` is the makers' depth, log-encoded. The consistency check agrees: the npy's γ (.0007) equals X31's .0008 plus the slope (≈ 0).
- **Different masks:** MoGe's copy keeps no pixel that the makers mark invalid (0 on every photo). It drops part of the makers' valid pixels: a median of 7.8% per indoor photo (1–28%) and 38% per outdoor photo (2–94%). This matches its card's "edge depth removed".

## What this changes
- **The open item (CK §4 #6) is closed:**
  - the makers' files and MoGe's copy hold the same axis depth;
  - the makers' files = MoGe's copy, up to MoGe's removal of pixels and the JPEG photos.
- **Code that reads the makers' npy as z-depth is right on this point:** the V2–V5 archive and other groups' loaders. What is wrong in such code is the makers' camera file (X15, LS1), not the depth.
- **Benchmark-practice notes** for the team lead and LS1, not paper numbers:
  - **Mask:** a score on the makers' files and a score on MoGe's copy use different pixels, especially outdoors (a median of 38% of valid pixels removed). Numbers from the two are not comparable without the same mask.
  - **Lens:** the makers' stated camera misfits their own photos. Under that camera, axis depth would look like a mix of axis and range (γ ≈ .52).

## How far to trust this
- One run, as frozen. No rule, mark or program changed after it.
- No blind recount: per the team lead's rule, recounts are only for RAY, MISCODED or the makers'-lens signature.
- The verdict is far from every boundary, and three independent views agree: the turn pairs on the makers' files, the turn pairs on MoGe's copy (X31) and the direct per-pixel ratio.
- Departure: the minimum was 3 scenes instead of 4, because indoor val has 3, declared before the run.

## Files
- `out_b/`:
  - `verdict.json`, `verdict_outdoor.json`, `gate.json`;
  - `indoor_judge.json`, `outdoor_judge.json` (judgements without rows);
  - `indoor_pairs.csv`, `outdoor_pairs.csv` (per pair: free-fit lens, γ, copies, lens variants);
  - `indoor_vs_moge.csv`, `outdoor_vs_moge.csv` (per photo: grey difference, pixel counts, ln ratio, slope);
  - the logs, which git ignores.
- Kept on the cluster only: `/common/users/$USER/x31/experiments/X31_diode_axis_ray/out_b/`, holding `indoor.json` (3f8a1805…), `outdoor.json` (1cd804d8…), `indoor_points.npz` (adef4f0e…) and `outdoor_points.npz` (2f75feef…).
- All outputs were scrubbed of the cluster login name before the commit.
