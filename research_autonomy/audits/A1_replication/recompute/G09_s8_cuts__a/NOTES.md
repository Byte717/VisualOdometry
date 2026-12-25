# G09_s8_cuts__a: notes of the blind replicator

The task covers 50 rows (lines 99, 144, 169, 300, 578, 584, 585, 587, 590 and 592). 48 were recomputed. 2 could not be (L590.8 and L590.w3). No row has an interval, so no bootstrap was run. The return value is in `recomputed.json`.

## Method
- **Table S5 (L584.*, L585.*, and the restatements L99.1-6, L99.w1, L169.1-4 and L300.1).** I did not read the loader: no `*.py` file of the repository was opened. I rebuilt it from the description in S8 (`geom.py`):
  - The intrinsics are normalized by width and height. For the seven benchmarks they come from the MoGe benchmark `meta.json` files on iLab. For ZEDD, RELLIS-3D and FIORD, the stored panel K is divided by width and height.
  - Turn = the angle between the optical axis and the ray K⁻¹[0.5, 0.5, 1].
  - The minimal rotation takes that ray onto the axis.
  - Cut = the largest centred rectangle of the set's shape that fits inside the turned field.
  - Set shapes: NYUv2 640x480, KITTI 750x375, ETH3D 2048x1365, iBims-1 640x480, DDAD 1400x700, DIODE 1024x768, HAMMER 1664x832, ZEDD 1024x683, RELLIS-3D 1024x640, FIORD 1024x768. They were read from the X22 cut-photo records and from the stored loader outputs.
- **Validation of the geometry.** The cut field width (W_out/f_out) matches the stored loader outputs on every photo to a relative 1e-6 (iLab `data/mb` for the seven benchmarks, `data/g1` for the three later sets). ETH3D differs by up to 7e-4 because `data/mb` used 1024x683.
- **Photos.** The 4,325 photos of `errors_44runs.npz` (ETH3D without the three locked scenes), plus 46, 200 and 92 photos of ZEDD, RELLIS-3D and FIORD.
- **Middle photo.** The median over the set's photos, taken for each quantity separately.
- **Parity (L590.1, L590.2).** Our older MoGe-2 runs on the loader's cut photos: iLab `results/mb/<set>/moge2.jsonl`, camera unknown, `e_med`, the version without normals. They are compared with the published `moge2`. For each set I take the median over photos of |e_ours − e_pub|. The bound is the largest of these per-set medians.
- **L590.3.** The older uncut run of MoGe-2 with normals (`research_reset/.../E020_camera_consistency/records_moge2_vitl.jsonl`, `full_U.log_scale`) on the 40 KITTI photos of `cohort_v1.json`. The sample ids were mapped by index, and the scenes were checked. They are compared with the published `moge2_vitl_normal`. On DIODE these two correlate at .95, which confirms that the signs match.
- **L590.5.** X17 records, setting L36, camera K, score `new`, compared with the published `moge2_vitl_normal_withK`.
- **L99.w2 and L590.w1.** X22 records, frame L (179 photos). For each model and camera I take the median of |e − e_pub|.
- **L592.1-3.** Our TUM-Ref runs, uncut (iLab `results/tumref`) against cut (`results/tumref_eval`; R2 PROTOCOL says the parity run used the eval loader, and `fov_gt` confirms it). Camera unknown, `e_med`, median over 215 photos of the absolute differences.
- **L587.2 and L587.3.** Width of the arrays in the `data/mb` loader outputs: ETH3D 1024, DDAD 1022, HAMMER 1022.
- **L578.w1 and L578.w2.** Run dates in logs and records:
  - E020: 20 Dec.
  - TUM-Ref: 22 Dec.
  - mb: 23 Dec.
  - X17: 24 Dec, 20:18.
  - X22: 24 Dec, 21:08 to 22:10.
  - The HAMMER camera check (24 Dec) ran no depth model, according to its SPEC.
- **TUM-Ref places.** All records carry one scene label, `fr3_long_office`, and the manifest lists one sequence with 215 photos.

## Readings and ambiguities
- **Share.** The primary reading is the share of the stored photo's pixel area that lies inside the cut. Each cell also lists these alternatives:
  - own_plane: the cut area in the turned plane over the stored area in its own plane.
  - turned.
  - solid angle.
  - width only.

  The readings differ most on KITTI (solid angle 68.9 against 58.8) and on DDAD (80.7 to 87.2).
- **Middle photo.** The alternative reading, the photo with the median turn, changes only DDAD's share (87.19).
- **Pixel convention of the later sets.** With a +0.5 px convention the turns would be: FIORD .000, RELLIS-3D 1.723, ZEDD .623.
- **Counts from printed bounds.** These are compared at the printed precision. A strict comparison gives:
  - L99.w1: 7 (RELLIS-3D's turn is 1.735).
  - L99.w2: 3 and L590.w1: 2 (MetricAnything and FoundationGeo-1.1 without camera are at .000515).
- **TUM-Ref.** The cut errors are ours. The published ones are not available.

## Cannot
L590.8 and L590.w3 need the published per-photo TUM-Ref errors of [1]. They are not in `errors_44runs.npz` (which has the seven sets only) or in `dimed_ensemble.tgz`. They are not on iLab either: I grepped every json/jsonl under `/common/users/$USER` for `metric_scale`, searched for TUM-Ref names, and listed the archives. They are also not in any HF cache. `experiments/R2/parity.json` is an aggregate file and was not opened.

## Place labels against Table 4
`errors_44runs.npz` matches Table 4 for KITTI 28, ETH3D 10, HAMMER 7, DIODE 20 and iBims-1 100. NYUv2 and DDAD are stored with one label per photo (654 and 1000). Grouped into blocks as section 3.1 says (8 photo numbers for NYUv2, 80 frame numbers for DDAD), they give 157 and 50, as in Table 4. ZEDD 46, RELLIS-3D 20 and FIORD 4 also match.

## Files written
- Scripts: `geom.py`, `table_s5.py`, `parity.py`, `build.py`, `finalize.py`.
- Outputs: `geom_per_photo.jsonl`, `table_s5.json`, `parity.json`, `items.json`, `recomputed.json`.
- Raw copies from iLab: `ilab/`.
- Files read: the full list is in `recomputed.json` → `files_read`.
