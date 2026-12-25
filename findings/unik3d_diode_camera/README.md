# UniK3D's DIODE-Indoor camera metric is scored against a camera file that does not fit DIODE's photos

## Summary

UniK3D's released evaluation code (commit [`29f7862`](https://github.com/lpiccinelli-eth/UniK3D/tree/29f7862f3c3ee79c53ef0153dfc901ce511df575)) scores predicted cameras on DIODE Indoor against DIODE's published camera file: fx 886.81 px, fy 927.06 px, which is a 60° × 45° view. That file does not fit DIODE's own photos. Pairs of photos rotated about the camera centre give a focal length of about 1320–1336 px, a view of about 42° × 32°, in line with an earlier report (DIODE devkit issue #20). Under that code, a camera with the fitted lens scores ρA of about 60.8 on DIODE Indoor using the makers' validity masks. That is below every model in UniK3D's Table 22 (70.2–96.1).

This note is about a calibration file and the code that reads it. It is offered so the numbers can be checked and, if the authors agree, corrected. Every number below can be re-derived with `reproduce/` or read from `results/`.

## What we found (facts about released code and data)

1. **The code builds its ground-truth rays from DIODE's published camera.** The class `DiodeIndoor` hard-codes K = [[886.81, 0, 512], [0, 927.06, 384]] for every image. The evaluation reconstructs ground-truth points with that K and scores predicted rays against them (ρA). See the evidence table below.
2. **That camera does not fit DIODE's photos.** Two independent estimates agree on a focal of about 1320–1336 px.
   - **Our rotation fit.** DIODE val indoor holds photos from the same scan that differ only by a 20° pan or tilt of the camera. Matched points between such a pair must obey a pure rotation, x₂ ~ K R K⁻¹ x₁.
     - Per pair we fitted one focal length (fx = fy), with the principal point fixed at the image centre, and the turn angle, all freely.
     - Pan pairs: median 1336.05 px (150 pairs, range 1298–1363).
     - Tilt pairs: median 1320.03 px (75 pairs, range 1306–1329).
     - The fitted turn is 20.01° / 20.02°, without using the angle in the file names.

     We report the pan and tilt medians as fx and fy. That split is an assumption, because the per-pair ranges overlap. All pairs come from the 3 indoor val scenes (10 scans). Data: `results/lens_fit_indoor_pairs.csv`, `results/lens_fit_summary.json`.

     Our first fit gave 1336 × 1321 px. It used MoGe's re-encoded copy of the same photos. We use it below as "the fitted lens"; the refit on the makers' own photos gives 1336.05 × 1320.03, and the ρA differs by 0.03 (table in point 3).
   - **DIODE devkit issue #20.** [Issue #20](https://github.com/diode-dataset/diode-devkit/issues/20) (2024-07-11, open) fits 42.3° × 32.4° by making obviously orthogonal surfaces orthogonal, which implies 1323.4 × 1321.7 px. The issue was opened by a MoGe author.
   - **MoGe's evaluation data applies that correction.** Its [card](https://huggingface.co/datasets/Ruicheng/monocular-geometry-evaluation) (revision `574610d`) says its DIODE copy is "FOV corrected as addressed in" issue #20. The copy stores 1321.4 × 1321.7 px.

   By contrast, the published camera implies a 60° × 45° view, while the fitted lens gives about 41.9° × 32.4°.
3. **Consequence for ρA under the released code.** Suppose a model predicted the fitted lens exactly (centred principal point). Its ρA on DIODE val indoor would be:

   | Pixels scored | Lens | Mean ρA | Range over images | Images reaching 70.2 |
   |---|---|---:|---|---:|
   | Makers' validity mask and 0 < depth < 25 m | 1336 × 1321 | **60.85** | 57.45–62.26 | 0 of 325 |
   | 0 < depth < 25 m only | 1336 × 1321 | 60.84 | 59.89–61.22 | 0 of 325 |
   | Full frame, every pixel | 1336 × 1321 | 60.84 | — | — |
   | Full frame, every pixel | 1336.05 × 1320.03 (refit) | 60.87 | — | — |
   | Full frame, every pixel | 1321.38 × 1321.74 (MoGe's copy) | 61.48 | — | — |

   For comparison, Table 22 of the UniK3D paper (arXiv 2503.16591v1, p. 18) reports on DIODE Indoor: UniDepth 96.1, UniK3D-S 92.5, UniK3D-B 91.2, UniK3D-L 79.5, DepthPro 71.5 and MASt3R 70.2 (`results/unik3d_table22_diode_indoor.json`). A model whose camera matched DIODE's photos would therefore rank below all six.

   The choice of valid pixels changes this little. The masks cover 99% of the frame on average (lowest image 73.7%) and are spread evenly: 55.0% of valid pixels lie in the central ellipse that covers 55% of the frame. The per-image values range only from 57.45 to 62.26. Data: `results/mask_check_per_image.csv`, `results/mask_check_summary.json`, `results/full_frame.json`.

## What is NOT claimed

- **That the ranking in Table 22 is inverted.** If a model's error were one isotropic focal scale, its published ρA would be consistent with a guess either narrower or wider than 886.81 px. Against the fitted lens, the order would be kept if all models sat on the narrow side, reversed if all sat on the wide side, and mixed otherwise. We could not determine each model's side (a check from stored depth errors was undecidable), so the order against the true lens is unknown.
- **Anything about intent.** The constant is DIODE's own published value (devkit `intrinsics.txt`).
- **The size of the effect on other metrics.** The 3D metric FA also uses ground-truth points built with the same camera; we did not quantify its effect. We did not check other benchmarks.
- **That Table 22 was produced by exactly this released code and camera file.** The paper does not say so; we infer it from the released code.
- **The exact data UniK3D used.** UniK3D's HDF5 files are not public, so we assume:
  - its DIODE Indoor split is the official val indoor split (325 images);
  - it stores DIODE at 1024 × 768, which the file's cx = 512, cy = 384 imply;
  - its depth conversion keeps the makers' validity mask. The second row of the table covers the case where it does not.
- **That the fx/fy split of the fitted lens is resolved.** See point 2.

## Evidence in UniK3D's code (commit 29f7862; links only, no UniK3D code is copied here)

| Step | File and lines |
|---|---|
| `DiodeIndoor.CAM_INTRINSIC` = [[886.81, 0, 512], [0, 927.06, 384]]; min/max depth 0.01 / 25 m | [`unik3d/datasets/diode.py` L12-L18](https://github.com/lpiccinelli-eth/UniK3D/blob/29f7862f3c3ee79c53ef0153dfc901ce511df575/unik3d/datasets/diode.py#L12-L18) |
| `get_intrinsics()` returns it for every image | [`diode.py` L75-L76](https://github.com/lpiccinelli-eth/UniK3D/blob/29f7862f3c3ee79c53ef0153dfc901ce511df575/unik3d/datasets/diode.py#L75-L76) |
| The intrinsics become the sample's `Pinhole` camera | [`unik3d/datasets/image_dataset.py` L96-L107](https://github.com/lpiccinelli-eth/UniK3D/blob/29f7862f3c3ee79c53ef0153dfc901ce511df575/unik3d/datasets/image_dataset.py#L96-L107) |
| The camera is kept as `camera_original` before any resize | [`unik3d/datasets/pipelines/transforms.py` L1768-L1772](https://github.com/lpiccinelli-eth/UniK3D/blob/29f7862f3c3ee79c53ef0153dfc901ce511df575/unik3d/datasets/pipelines/transforms.py#L1768-L1772) |
| Ground-truth points = `camera_original.reconstruct(depth)` | [`unik3d/datasets/base_dataset.py` L181-L185](https://github.com/lpiccinelli-eth/UniK3D/blob/29f7862f3c3ee79c53ef0153dfc901ce511df575/unik3d/datasets/base_dataset.py#L181-L185) |
| Valid pixels: depth > 0 and < `max_depth` (test mode) | [`base_dataset.py` L72-L76](https://github.com/lpiccinelli-eth/UniK3D/blob/29f7862f3c3ee79c53ef0153dfc901ce511df575/unik3d/datasets/base_dataset.py#L72-L76), [`unik3d/datasets/pipelines/formating.py` L83-L91](https://github.com/lpiccinelli-eth/UniK3D/blob/29f7862f3c3ee79c53ef0153dfc901ce511df575/unik3d/datasets/pipelines/formating.py#L83-L91) |
| Points metrics use those valid pixels | [`base_dataset.py` L170-L179, L236-L257](https://github.com/lpiccinelli-eth/UniK3D/blob/29f7862f3c3ee79c53ef0153dfc901ce511df575/unik3d/datasets/base_dataset.py#L170-L257) |
| `eval_3d`: nearest-exact downsample to ≤ 75,000 valid pixels, then the metrics | [`unik3d/utils/evaluation_depth.py` L246-L266](https://github.com/lpiccinelli-eth/UniK3D/blob/29f7862f3c3ee79c53ef0153dfc901ce511df575/unik3d/utils/evaluation_depth.py#L246-L266) |
| `rays` → `rho`: per-pixel angle, AUC from 0.5° to 15° | [`evaluation_depth.py` L57-L92, L206-L208](https://github.com/lpiccinelli-eth/UniK3D/blob/29f7862f3c3ee79c53ef0153dfc901ce511df575/unik3d/utils/evaluation_depth.py#L57-L208) |
| DIODE Indoor is in the evaluation set | [`configs/eval/vitl.json` L76](https://github.com/lpiccinelli-eth/UniK3D/blob/29f7862f3c3ee79c53ef0153dfc901ce511df575/configs/eval/vitl.json#L76) |
| `--camera-gt` (off by default) feeds GT rays to the decoder; with it on, ρA would not measure the predicted camera | [`scripts/eval.py` L70, L183](https://github.com/lpiccinelli-eth/UniK3D/blob/29f7862f3c3ee79c53ef0153dfc901ce511df575/scripts/eval.py#L70-L183) |

Commit 29f7862 (2025-09-14) was still the head of `main` when we checked (2026-12-25). The same constant also appears in UniDepth's loader ([`unidepth/datasets/diode.py` L14 @ 8d8cfe4](https://github.com/lpiccinelli-eth/UniDepth/blob/8d8cfe4c7ee15297099983607febf0d4f32eb3d6/unidepth/datasets/diode.py#L14)); we did not trace UniDepth's evaluation path.

## Controls

| Check | Result |
|---|---|
| DIODE's camera file scored against itself | ρA 100.00 |
| A generic 640×480 pinhole against itself | ρA 100.00 |
| The same pinhole with a planted 10% focal error | 91.67 through the code path; 91.67 by an independent closed-form integral |
| Fitted lens, full frame: code path vs closed form | 60.84 / 60.84 |

The scripts in `reproduce/` take `rho()` and the DIODE camera directly from a UniK3D checkout at run time. A second implementation, written separately without seeing our numbers, also obtained 60.84 (1336 × 1321) and 100.00 (self), and read the same Table 22 values. It got 61.49 for MoGe's lens rounded to 1321 × 1322; the unrounded lens gives 61.48.

## Two side facts about DIODE's depth files

- **The depth is axis depth (z), not range along the ray.** We modelled the makers' `*_depth.npy` (val indoor) as z·(1+ρ²)^(γ/2), with ρ the normalised image radius, and fitted γ over the rotation pairs:
  - γ = 0.0007 indoors (95% range 0.0005–0.0009), and 0.0007 outdoors;
  - γ = 0 means axis depth and γ = 1 means range.

  Data: `results/axis_depth_summary.json`. So the depth convention is not the issue.
- **MoGe's evaluation copy drops part of the makers' valid pixels:**
  - a median of 7.8% per indoor photo (range 1.0–28.2%);
  - a median of 37.9% per outdoor photo (range 1.8–94.0%).

  This is consistent with its card's "Boundary artifacts filtered". It never adds pixels the makers mark invalid. On pixels valid in both, the depth values agree within about 0.01% (median |ln ratio| ≤ 9e-5). So scores computed on the makers' files and on MoGe's copy use different pixels. Data: `results/moge_copy_vs_makers_masks_{indoor,outdoor}.csv`.

## Reproduce

See `reproduce/README.md`. You need a UniK3D checkout and DIODE's official val split ([`val.tar.gz`](http://diode-dataset.s3.amazonaws.com/val.tar.gz): MIT licence, 2,774,625,282 bytes, md5 `5c895d09201b88973c8fe4552a67dd85`). No DIODE data are included here.

## Files

- `README.md`: this note.
- `reproduce/`: scripts and exact commands.
- `results/`:
  - `full_frame.json`: full-frame ρA and the controls;
  - `mask_check_per_image.csv`, `mask_check_summary.json`: per-image ρA on the valid masks;
  - `unik3d_table22_diode_indoor.json`: the published values;
  - `lens_fit_indoor_pairs.csv`, `lens_fit_summary.json`: the rotation fit;
  - `axis_depth_summary.json`;
  - `moge_copy_vs_makers_masks_indoor.csv`, `moge_copy_vs_makers_masks_outdoor.csv`.
- `DRAFT_NOTE_TO_MAKERS.md`: an unsent draft.

## Provenance

- Produced on 2026-12-25 within a monocular metric-depth research project.
- No model was run: every number comes from released code, the paper and DIODE's public files.
- The rotation fit and the depth-file checks were run with separate code of ours that is not included here. Their per-pair and per-photo outputs are in `results/`.
