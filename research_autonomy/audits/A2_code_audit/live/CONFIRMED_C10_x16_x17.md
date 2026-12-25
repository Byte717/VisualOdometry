# Confirmed items, script group C10_x16_x17 (verifier)

## 1. Table S5 "What is left": the code divides the cut's field on the turned camera's plane by the photo's field on the original plane
- File: `code/x16/cutouts.py:26` (`return ..., w*h/(H*V)`). The docstring at line 3 says "kept: share of the photo's area that is left". Table S5 (PAPER_DRAFT.md:580) says "share of the field of the stored photo, after turn and cut". Section 3.2 (line 99) says "The cut leaves 59% of a photo of KITTI, 81% on DDAD and 87% or more elsewhere".
- `view()` builds the loader's target rectangle correctly (checked against `moge/test/dataloader.py:150-177`). But it measures w*h on the plane at depth 1 of the TURNED camera and divides by H*V, which is on the plane of the ORIGINAL camera. When a set is turned, the code therefore counts the change of projection as lost photo.
- Printed -> corrected. "Corrected" means any measure that uses one plane for both areas: share of the stored photo's pixels, area on the turned plane, or solid angle.
  - Table S5, iBims-1: 90 -> 91. The code gives .9027. The pixel share is .9136, both as a polygon and with the authors' own `code/x22/run.py:55-59` `inside()`. The turned-plane share is .9071 and the solid-angle share .9241. The camera with fx 559.6 holds 61 of the 100 photos (X22 records), so it is the middle photo under every measure.
  - Table S5 and section 3.2 (line 99), DDAD: 81 -> about 84. The authors' own real-loader check (`experiments/X16_benchmark_cutouts/CHECKS.md:182`) gives a median share of raw pixels kept of .8397. The code's median is .8072. The per-photo DDAD cameras are not on this Mac, so this was not recomputed.
  - Unchanged: KITTI 59 (.5883), NYUv2 95, ETH3D 99, DIODE 100, HAMMER 87, ZEDD 99, RELLIS-3D 97, FIORD 100. "87% or more elsewhere" (line 99) and "97% or more" (line 169) still hold.
- Verdict change: none. Descriptive numbers in the supplement and in section 3.2. The alternative fix is wording: name the quantity as the ratio of the fields at depth 1 of the two cameras, not as a share of the photo.
- Repro: `repro/C10_x16_x17_1.py`, output `repro/C10_x16_x17_1.out.txt`.

## 2. Table S6, last row: KITTI mean signed error of MoGe-2 counts photos equally, against the paper's stated counting
- File: `code/x16/same_photos.py:27` (`e[...][s == q].mean()`, a plain mean over the 40 photos). Section 3.1 (PAPER_DRAFT.md:79) says photos count equally within a place and places equally within a set, and that "exceptions are named". Table S6 names no exception. Section S8, beside the table, gives the same gap with drives equal (X17: −.082, +.083).
- Printed -> corrected, with photos equal within a drive and the 28 drives equal (same keys and runs; part (a) reproduces the stored line exactly):
  - Table S6 last row: −.182 | −.097 | −.001 | −.080 -> −.179 | −.097 | +.005 | −.079 (N543, N544). The median +.087 is unchanged.
  - Read with photos equal, the row gives gaps of −.085 and +.079. The S8 text gives −.082 and +.083. The values with drives equal match X17's `judge.out.txt` (−.179 / −.097 and +.005 / −.079).
- Verdict change: the true-camera cut value changes sign (−.001 -> +.005). The text draws no conclusion from it. The alternative fix is to label the row "photos equal".
- Repro: `repro/C10_x16_x17_2.py`, output `repro/C10_x16_x17_2.out.txt`.
