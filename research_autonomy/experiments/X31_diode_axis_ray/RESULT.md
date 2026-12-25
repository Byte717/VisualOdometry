# X31 result: DIODE's scored truth is depth along the axis (AXIS) [E]
2026-12-25. Rules: `RULES.md` (sha256 f89443805e92…4367, commit d5f5771), reviewed before the freeze (`REVIEW.md`). One run on iLab ilab1, 00:55–01:08 EST, .69 CPU h of the 1.0 approved by the team lead. No GPU, no download, no model. All data are exposed benchmarks [E]. This is a check of how the truth is stored, not of a method.

## Answer
**AXIS.** MoGe's copy of the 771 DIODE validation photos, as the pinned MoGe loader delivers it (1024 x 768, the whole photo, axis in the middle), holds depth along the camera axis.

- Model: stored = z_axis · (1+ρ²)^(γ/2).
- γ = **.0008** [.0006, .0009] on the loader reader; 551 turn pairs from all 6 scenes. The range is 95% over 10,000 scene redraws.
- γ = **.0007** [.0006, .0008] on the raw PNG decode; 550 pairs.
- The bands were fixed beforehand: AXIS needs a median in [−.1, .1] with its range inside [−.2, .2]; range along the ray would be 1, a wrong-way conversion −1.
- All gate cases and controls passed. The raw and loader readers agree pair by pair: median |difference| .0003, 100% within .02. So there is no fault to locate.

The caveat open since E28 ("axis or ray: NOT SETTLED") is dropped for MoGe's copy. No DIODE number of the paper shifts on this point.

## Numbers
Protocol for every number: DIODE validation, MoGe's benchmark copy; truth at SIFT matches of X15's turn pairs; lens fx 1336, fy 1321 (measured, X15); pure geometry, no model.

| | Loader reader (verdict) | Raw reader |
|---|---:|---:|
| Usable pairs (of X15's 607 usable; 675 decisive) | 551 | 550 |
| Dropped: under 30 matches with truth (mostly sky) / x spread under .02 / parallax | 52 / 4 / 0 | 53 / 4 / 0 |
| γ, all pairs: median [95% range] | .0008 [.0006, .0009] | .0007 [.0006, .0008] |
| Median of the 6 scene medians (printed, no vote) | .0008 [.0007, .0010] | .0008 [.0006, .0008] |
| Sideways pairs (354) / tilt pairs (196–197) | .0010 / .0001 | .0009 / .0002 |
| Side − tilt (makers'-lens signature would be about −.21) | .0009 | .0007 |
| Indoors / outdoor | .0008 / .0007 | .0006 / .0007 |
| Median intercept, both kinds | .000 | .000 |
| Median residual / matches with truth per pair | .0002 / 258 | .0002 / 259 |

**Per scene** (loader; raw within .0003 of it): 00019 .0007 (56 pairs), 00020 .0008 (79), 00021 .0010 (55), 00022 .0006 (227), 00023 .0009 (74), 00024 .0009 (60). Every one of the 550 raw pairs lies between −.010 and +.017; 99.8% lie within ±.01 (`out/pairs.csv`).

**Lens sensitivity** (raw reader, printed, no vote):
- With the lens stored in the copy (1321.38 / 1321.74): γ = .020.
- With the makers' lens (886.81 / 927.06): γ = .52.

So the result also confirms X15's measured lens. Under the makers' lens the truth would look half way to range.

## Controls and gate
- **Made-up gate, before the real truth was opened.** Three scans, 96 pairs per case, all passed on both readers:
  - γ = 0, 1 and −1 came out AXIS, RAY and MISCODED, with 100% of pairs within .1 of the planted value and side − tilt ≤ .001;
  - planted k1 = ±.05 with γ = 0 stayed AXIS, 100% within .1;
  - the makers'-lens plant gave −1.096 pooled with side − tilt = −.209, the signature RULES §3 names.
- **Copies ×(1+ρ²)^(±1/2)** on the real pairs: γ moved by +1.000 / −1.000 (raw) and +1.0004 / −1.0004 (loader) in 100% of 550 / 551 pairs, and no pair was lost. These are mechanics checks: they can fail only through a fault in the code.
- **Blind spot ×.9:** γ unchanged in 100% of pairs (max shift .0001). This test cannot see errors that depend on range alone: a global scale, a range-dependent bias, or a scale on one photo of a pair.
- **Decode:** this program's own PNG decode equals MoGe's `read_depth` on 771 of 771 files. Loader mapping check: median grey difference 0.

## Plane rows (secondary, no vote on DIODE)
The validation rule passes: the DIODE plane row gives −.008 against the turn result's .001, both AXIS. Raw reader, 30 photos per set:

| Set | Usable photos (places) | γ median [95% range] | Mark | Made-up check |
|---|---:|---:|---|---|
| HAMMER | 30 (7) | −.021 [−.067, −.002] | AXIS | passed |
| ETH3D | 19 (9) | .017 [.003, .032] | AXIS | passed |
| iBims-1 | 27 (27) | .004 [−.064, .034] | AXIS | passed |
| DIODE (cross-check) | 18 (6) | −.008 [−.155, .176] | AXIS | passed |

- The loader's plane rows (printed only) read AXIS for HAMMER, ETH3D and DIODE, and UNCLEAR for iBims-1 (19 photos, range down to −.23).
- **Not as sharp as the turn test.** The ±1 copies moved the plane γ by 1 ± .1 in only 68–93% of photos (print-only in the rules). So a single plane photo's γ is loose, though the set medians are clearly near 0.
- HAMMER is not MISCODED, so nothing goes to X28's TOO NEAR branch from here.

## What this changes
- **Paper, truth card, X15's doubt table:** the "axis or ray" doubt on DIODE is gone for MoGe's copy, the truth behind all our newer DIODE numbers (cohort, Block B panel, DIMED-protocol runs). No DIODE e needs the −.037 correction. The paper's constant (.0407), the K 5-model gain and Table 4's DIODE row stand on this point.
- **Not covered:**
  - the makers' own `*_depth.npy`, which the V2–V5 archive used and which is not on the cluster. Whether those files are axis or range, and whether they equal MoGe's copy, stays NOT SETTLED;
  - any error that depends on range alone (units, a global scale);
  - a depth map shifted against its photo, which would bias γ with a small residual (REVIEW.md). Nothing here suggests one: the residuals are .0002.
- **HAMMER, ETH3D, iBims-1:** their stored truth reads as axis depth on flat patches, with looser precision.

## How far to trust this
- One run, as frozen. No rule, mark or program changed after it.
- **No blind recount:** under the team lead's rule, recounts are only for RAY, MISCODED or the makers'-lens signature. The verdict is far from every boundary (.0008 against a band of ±.1), the raw and loader readers agree, and the gate showed the program finds each convention it was given.
- **Departures from the spec:**
  - CPU budget .69 h, against the spec's .5 and the approved 1.0;
  - two reviewers instead of one (launched before the token rule);
  - an added mechanism rule and a makers'-lens plant, both declared before the freeze.
- The online questions (do the makers state z or range; did MoGe convert) were routed by the team lead and not read before this result was written.

## Files
- `RULES.md`, `REVIEW.md`, `axray.py`, `run.sh`, `FROZEN.sha256`.
- `out/`:
  - `verdict.json` (sha256 11a2128d…);
  - `gate.json` (bb29d58c…);
  - `real_judge.json` (the judgement without rows, 9dee2d19…);
  - `pairs.csv` (one row per decisive pair: γ on both readers and copies, lens variants; 3f30273b…);
  - `planes.json` (6970c922…);
  - the logs `out/*.log`, which git ignores; they are on this Mac and on the cluster.
- Kept on the cluster only: `/common/users/$USER/x31/experiments/X31_diode_axis_ray/out/real.json` (all fits, fa5c3ede…) and `real_points.npz` (the inlier positions used, 7df4c420…), enough for a recount if one is ever asked for. The made-up files were deleted by the run.
