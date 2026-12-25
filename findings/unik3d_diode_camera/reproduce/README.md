# Reproduce

Two scripts that need only numpy and torch (`pip install -r requirements.txt`). We ran them with Python 3.11 and torch 2.11, on CPU. Neither script imports or installs UniK3D. `common.py` reads two things from your UniK3D checkout at run time:
- the function `rho()` from `unik3d/utils/evaluation_depth.py`, extracted with Python's `ast`;
- `DiodeIndoor.CAM_INTRINSIC` from `unik3d/datasets/diode.py`.

So the metric and the camera are UniK3D's own. The pixel selection re-implements `eval_3d`: valid pixels, then a nearest-exact downsample to ≤ 75,000.

Below, `/path/to/UniK3D` and `/path/to/diode` are wherever you put the inputs. Run the scripts from this `reproduce/` folder.

## 1. Get the inputs

```bash
git clone https://github.com/lpiccinelli-eth/UniK3D.git /path/to/UniK3D
```

```bash
git -C /path/to/UniK3D checkout 29f7862f3c3ee79c53ef0153dfc901ce511df575
```

For step 3 only, get DIODE val. The DIODE dataset is released under the MIT licence (https://diode-dataset.org/); the archive is 2,774,625,282 bytes.

```bash
curl -O http://diode-dataset.s3.amazonaws.com/val.tar.gz
```

```bash
md5sum val.tar.gz
```

Expected: `5c895d09201b88973c8fe4552a67dd85` (as in the DIODE devkit README; on macOS use `md5 val.tar.gz`). Then extract the indoor depth files only (about 0.9 GB). With GNU tar (Linux):

```bash
mkdir -p /path/to/diode && tar -xzf val.tar.gz -C /path/to/diode --wildcards "val/indoors/*_depth.npy" "val/indoors/*_depth_mask.npy"
```

With bsdtar (macOS), the same command without `--wildcards`:

```bash
mkdir -p /path/to/diode && tar -xzf val.tar.gz -C /path/to/diode "val/indoors/*_depth.npy" "val/indoors/*_depth_mask.npy"
```

## 2. Full frame and controls (seconds, no data needed)

```bash
python full_frame.py --unik3d /path/to/UniK3D --out ../results/full_frame.json
```

Expected (`results/full_frame.json`):
- `gt_camera_fx_fy_cx_cy` = [886.81, 927.06, 512, 384], read from `diode.py` L13;
- the dataset file against itself: 100.0;
- fitted lens 1336 × 1321: **60.84** by code path and by closed form;
- the refit 1336.05 × 1320.03: 60.87;
- MoGe's lens 1321.38 × 1321.74: 61.48;
- controls: a generic pinhole against itself 100.0; with a planted +10% focal error, 91.67 by both methods.

## 3. On DIODE's validity masks (325 images, a few minutes on CPU)

```bash
python mask_check.py --unik3d /path/to/UniK3D --diode-val /path/to/diode --out-csv ../results/mask_check_per_image.csv --out-json ../results/mask_check_summary.json
```

Expected (`results/mask_check_summary.json`), fitted lens:
- `S1` (official mask and 0 < depth < 25 m): mean **60.85**, min 57.45, max 62.26, 0 of 325 at or above 70.2;
- `S2` (0 < depth < 25 m only): mean 60.84;
- valid fraction mean 0.9895 (S1); share of valid pixels in the central-55% ellipse 0.5497.

Other torch versions may change the last printed digit of a few per-image values. An independent check with torch 2.14 reproduced `full_frame.json` exactly.

## Notes

- `rho()` sets its threshold range from the largest ground-truth ray angle. DIODE's camera gives 35.3°, so the range is 0.5°–15°.
- The closed form in `common.rho_closed_form` is the exact integral that `rho()`'s 100-step trapezoid approximates: ρA = mean over pixels of clip((15 − max(e, 0.5)) / 14.5, 0, 1), with e the ray angle in degrees.
- The rotation fit and the depth-file checks behind `results/lens_fit_*` and `results/axis_depth_summary.json` used separate code that is not included here. The per-pair and per-photo outputs are.
