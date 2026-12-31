# UniK3D (unik3d, U mode) "no valid pixel" failures — diagnosis (2026-12-29)

**Verdict: this is how the model behaves. It is not a bug in the labeler.** On these photos, UniK3D ViT-L puts every pixel at 1 km or more, including near trees and buildings. `label.make_label` uses the rule for teachers without their own mask: valid = finite, > 0, and < `shards.FAR_M` = 1000 m. That rule leaves no valid pixel. The map has no valid pixel even at the photo size, so resizing to the label size loses nothing.

**Counts.** Read on ilab3 at 06:12, while unik3d_U was still running. A failure counts only if its run matches the shard's done line. Results by source:
- Open Images: 322 of 59,448 photos failed. 306 had no valid pixel (0.51%), and 16 had a field of view above 180°, which the labeler rejects. The brief's figure of 319 is presumably an earlier tally.
- Commons: 71 of 39,552 failed (0.18%).
- Dev shards (c1): 0 of 12,394 failed.

**Step 1: the failing photos compared with a random sample of passing ones.** The passing sample has 1,152 photos (12 per shard; `a1_rows.jsonl.gz`).
- **Image properties.** All are RGB JPEGs, and 99% of the failing photos have a long side of 1024 px.
  - Aspect (w/h), median: 1.5 for failing photos vs 1.33 for passing ones. Portrait: 13% vs 27%.
  - Grayscale: 4.1% vs 3.0%.
  - EXIF orientation tag: absent on every photo checked. The shards store pixels as they are.
  - Mean luma, median: 118 vs 114.
- **Where the failures fall.** They are spread over all shards 0–95, 1–10 per shard.
- **Failure rate by stratum** (Open Images): urban 1.31%, nature 0.79%, other 0.18%, indoor 0.01%.
- **Failure rate by EXIF field of view:** <15°: 1.11%; 15–30°: 0.72%; 30–50°: 0.11%; ≥50°: 0.03%. The failures are telephoto and distant scenes (`unik3d_failures/a3_rates.out.txt`).
- **What the other teachers predict for the failing photos** (median of per-photo medians, [p10–p90]):

| teacher | depth, failing | fov, failing | depth, passing | fov, passing |
|---|---|---|---|---|
| moge2 | 45 m [4.6–254] | 37° | 4.6 m | 56° |
| foundationgeo | 33 m | 44° | 4.3 m | 51° |
| metricanything_pointmap | 40 m | 30° | 4.5 m | 49° |
| moge2_vitb | 33 m | 42° | 4.2 m | 55° |
| unidepth_v2 | 660 m [205–668] | 23° | 5.5 m | 49° |

**Step 2: UniK3D re-run on 17 photos.**
- **Setup.** 10 photos that failed with "no valid pixel", 2 that failed on the field of view, and 5 that passed.
  - `models.load('unik3d')` at `resolution_level` 9, fp32.
  - Idle desktop `assembly` (RTX 4060).
  - The code has the same sha256 as `done.jsonl` (label, models, shards, depth_guard).
  - Per-photo output: `unik3d_failures/a2_out.jsonl`.
- **All 10 failures reproduce.** `make_label` gives the labeler's exact message for each.
- **Raw axial depth z at the photo size:**
  - 0% NaN or infinite, and 0% z ≤ 0.
  - Minimum z is 1,017–7,411 m, the median 1,177–11,742 m and the maximum 1,662–16,198 m.
  - 0% of pixels are below 1000 m, at the photo size and on the nearest-sampled label grid alike.
  - The network's radius tops out at 1.7–16.4 km. That is below its exp(10) = 22 km clip, so the clip is not involved.
  - Predicted fov is 13–50° (median 19.5°).
- **Variants**, as the share of pixels below 1000 m:
  - `resolution_level` 0: 0% on 9 of 10 photos.
  - Photo shrunk to a long side of 512 px: 0% on 10 of 10.
  - MoGe-2's fov given as the camera K: 0% on 8 of 10. The other two gave 28% and 2%.
  - The wrong scale therefore holds across input size and camera; it does not come from the fov estimate alone.
- **The 5 passing photos:** z is 0.26–1,120 m, at least 99.99% of pixels valid, fov 22–67°.
- **The 2 fov failures reproduce:** 189.9° and 237.7°, with z ≤ 0 on 25–29% of pixels. One is a tiny-planet 360° panorama, the other a very wide shot. This is also the model's behaviour: UniK3D can predict cameras wider than 180°, and the labeler requires 0 < fov < 180.
- **What the 10 failing photos show** (contact sheet, not kept):
  - 7 are distant scenes: skylines (one is a print with a white border and a caption), a mountain range, hillside towns and an aerial city view.
  - 2 are not photographs: an illustration and an album cover.
  - 1 is a sign seen behind trees.
  - Other teachers put these at 3–45 m (MoGe-2 median), except 2 at 356 m and 1,118 m.

**Why it is not a labeler bug.**
- The map has 0 valid pixels at the photo size, so the label-size resize cannot be the cause.
- Portrait and landscape photos both fail.
- The units are right: passing photos come out at sensible metric depths.
- The failures reproduce on a different GPU.

**Recommendation.** Keep the 1000 m rule: a foreground at 1 km or more would be wrong supervision.
- **Coverage bias.** Distant urban and telephoto scenes lose this teacher's label. The other teachers still label them.
- **Flag: unidepth_v2 on the same photos.** unidepth_v2 is from the same authors. On these photos its medians sit at 600–670 m, and 85% of its per-photo medians are ≥ 300 m (about 2% on passing photos). Those values pass the < 1000 m rule, so unidepth_v2 labels on these photos may be far-biased without being filtered. This is worth a check before weighting teachers.
- **Optional wording fix in `label.py` (not a bug fix).** When `v` is already empty at the photo size, the message should say so instead of "after resizing", for example: `no valid pixel at the photo size: N finite > 0, all >= 1000 m (min X m)`.
  - Test: `make_label(np.full((4, 6), 1500, np.float32), None, 50., (4, 6), 'unik3d', 'U', 9)[1]` contains "at the photo size".
  - A map whose only valid pixel is missed by nearest sampling still gets the "after resizing" message.

Scripts and data are in `unik3d_failures/`. The temporary copy on /common/users/$USER/tmp_unik3d was deleted.
