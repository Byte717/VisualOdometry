# Two blind checks (2026-12-24, D144)
Answers of two fresh agents, word for word. They did not see the first answer (one saw one line of it by a slip, see its doubts). Their "moge2" in the recount is the version without normals; the paper uses the version with normals, as the first of them advised.

## A. The same photos in two ways

**(a) Number of photos and places per set**

All 191 photos of the older runs are in the published file, with finite values for all 5 models, both cameras and both ways. Nothing was left out.

| Set | Photos | Places |
|---|---:|---:|
| NYUv2 | 40 | 40 |
| KITTI | 40 | 28 |
| ETH3D | 31 | 10 |
| DIODE | 80 | 19 |

**Place labels.** On these 191 photos, `pl` and the labels of `read_public()` give the same grouping. They differ in the whole file only for NYUv2 (654 labels in `pl`, 157 blocks) and DDAD (1000 against 50). I used the `read_public()` labels.

**Locked scenes.** The program stops if one of the three locked ETH3D scenes turns up in either error file. None did.

**(b) Mean signed e of moge2 per set, both ways, both cameras**

Way 1 = published runs, way 2 = older runs. Places count equally; the mean over photos is in brackets.

| Set | Unknown, way 1 | Unknown, way 2 | True camera, way 1 | True camera, way 2 |
|---|---|---|---|---|
| NYUv2 | +0.0162 (+0.0162) | -0.0316 (-0.0316) | +0.0142 (+0.0142) | -0.0038 (-0.0038) |
| KITTI | -0.1858 (-0.1890) | -0.0974 (-0.0966) | +0.0092 (+0.0030) | -0.0786 (-0.0798) |
| ETH3D | -0.0068 (-0.0110) | -0.0285 (-0.0344) | +0.0184 (+0.0173) | -0.0081 (-0.0095) |
| DIODE | -0.1419 (-0.1549) | -0.1373 (-0.1431) | +0.0208 (+0.0096) | -0.0078 (-0.0134) |

On KITTI, way 2 is farther than way 1 by +0.0883 [+0.0716, +0.1051] with the camera unknown, and nearer by -0.0878 [-0.1014, -0.0742] with the true camera. The sign flips.

**(c) Gains over MoGe-2 in %, way 1 | way 2 | way 2 minus way 1, 95% intervals**

10,000 draws, seed 4242. The same draws are used for both ways, both cameras and all models.

**CAMERA UNKNOWN, four sets**
- MoGe-2 + .0407: 9.0 [4.7, 13.3] | 12.7 [6.8, 18.4] | 3.7 [0.1, 7.2]
- metricanything_pointmap: 21.3 [13.6, 28.7] | 3.8 [-8.0, 14.1] | -17.5 [-27.9, -8.2]
- foundationgeo: 22.4 [8.0, 34.9] | -6.6 [-25.8, 10.1] | -29.0 [-43.7, -16.8]
- unidepth_v2: 1.2 [-18.6, 17.9] | -58.3 [-81.5, -38.4] | -59.5 [-80.6, -38.8]
- moge2_vitb: -10.9 [-23.4, 0.2] | -18.0 [-33.9, -3.0] | -7.1 [-19.2, 3.0]

**CAMERA UNKNOWN, without KITTI**
- MoGe-2 + .0407: 2.9 [-3.8, 9.4] | 8.8 [1.2, 15.7] | 5.9 [1.9, 10.1]
- metricanything_pointmap: 1.0 [-8.2, 9.4] | -5.3 [-18.9, 6.5] | -6.3 [-19.9, 6.1]
- foundationgeo: -6.3 [-28.0, 11.4] | -17.2 [-39.4, 2.0] | -10.9 [-29.5, 5.6]
- unidepth_v2: -35.6 [-67.4, -9.5] | -44.5 [-72.0, -21.8] | -8.9 [-36.0, 20.3]
- moge2_vitb: -5.0 [-22.3, 10.2] | -11.8 [-31.0, 6.0] | -6.9 [-21.8, 5.5]

**CAMERA UNKNOWN, KITTI alone**
- MoGe-2 + .0407: 20.9 [17.8, 24.8] | 26.2 [17.7, 35.2] | 5.4 [-3.1, 12.5]
- metricanything_pointmap: 60.7 [50.3, 70.1] | 35.0 [7.5, 52.5] | -25.7 [-47.0, -12.1]
- foundationgeo: 78.1 [69.2, 85.0] | 29.7 [-9.7, 54.5] | -48.4 [-84.8, -25.6]
- unidepth_v2: 72.4 [63.5, 79.4] | -105.7 [-163.1, -66.7] | -178.1 [-229.8, -143.9]
- moge2_vitb: -22.4 [-39.3, -9.1] | -39.1 [-71.6, -16.1] | -16.7 [-36.9, -3.4]

**TRUE CAMERA, four sets**
- MoGe-2 + .0407: -18.4 [-27.3, -9.9] | 2.5 [-5.5, 10.0] | 20.9 [14.5, 28.3]
- metricanything_pointmap: -14.7 [-31.5, -0.3] | -28.8 [-43.9, -16.0] | -14.1 [-31.8, 4.6]
- foundationgeo: -16.6 [-37.3, 0.6] | -3.4 [-17.8, 9.0] | 13.2 [-1.7, 30.2]
- unidepth_v2: -21.5 [-54.7, 4.1] | -18.1 [-45.2, 4.2] | 3.4 [-17.9, 31.0]
- moge2_vitb: -36.1 [-55.3, -20.8] | -26.1 [-41.7, -11.6] | 10.1 [-6.7, 26.7]

**TRUE CAMERA, without KITTI**
- MoGe-2 + .0407: -13.3 [-22.4, -4.4] | -9.1 [-20.9, 1.1] | 4.2 [-3.2, 11.3]
- metricanything_pointmap: -14.9 [-33.3, 0.4] | -36.5 [-56.9, -19.8] | -21.6 [-44.2, 0.0] (the program counts this difference as including 0)
- foundationgeo: -7.2 [-29.0, 11.0] | -19.3 [-40.0, -2.9] | -12.0 [-31.1, 6.9]
- unidepth_v2: -25.8 [-64.4, 3.0] | -34.0 [-73.0, -3.9] | -8.2 [-36.1, 25.2]
- moge2_vitb: -29.6 [-50.1, -13.1] | -35.2 [-56.1, -16.8] | -5.6 [-27.2, 12.8]

**TRUE CAMERA, KITTI alone**
- MoGe-2 + .0407: -54.5 [-88.8, -27.0] | 36.5 [28.0, 44.8] | 91.0 [58.5, 129.5]
- metricanything_pointmap: -13.5 [-69.1, 25.2] | -6.3 [-21.8, 6.5] | 7.2 [-33.0, 63.4]
- foundationgeo: -82.6 [-150.8, -34.7] | 43.1 [28.8, 55.6] | 125.7 [78.5, 193.3]
- unidepth_v2: 8.4 [-33.7, 36.4] | 28.6 [16.3, 39.2] | 20.2 [-12.0, 66.1]
- moge2_vitb: -82.4 [-135.9, -40.2] | 0.7 [-19.8, 18.3] | 83.1 [39.6, 138.9]

**Size error behind the KITTI rows** (order: moge2, + constant, metricanything, foundationgeo, unidepth_v2, moge2_vitb)
- Unknown, way 1: 0.1858 0.1470 0.0731 0.0407 0.0513 0.2273
- Unknown, way 2: 0.1002 0.0739 0.0651 0.0704 0.2061 0.1394
- True camera, way 1: 0.0384 0.0593 0.0436 0.0701 0.0352 0.0700
- True camera, way 2: 0.0842 0.0535 0.0895 0.0479 0.0601 0.0837

**(d1) Every way in which the two protocols differ, with file and line**

**What way 1 is.** DIMED's own code is not on this Mac. I take its protocol from MoGe's evaluation loader plus one check. Our later MoGe-2 run on photos prepared for that loader (`results/r4_C1/runs/b0/panel_orig/KITTI.jsonl`, `e_old`) agrees with the published `moge2`, camera unknown, on 652 KITTI photos: mean difference -0.0000, median |difference| 0.0006, correlation 0.9999. The same run differs from way 2 by -0.0926 on the 40 shared photos. So the settings of that run (`code/prep_mogeeval.py`, `models.py`, `predict.py`) stand for way 1.

Short names: E020 = `research_reset/experiments/E020_camera_consistency.py`; FA = `research_reset/models/foundation_adapters.py`; MA = `research_reset/models/moge_adapter.py`; DI = `research_reset/data/interface.py`; LOADER = `research_reset/third_party/moge_pinned/moge/test/dataloader.py`.

1. **Model weights (not in your list).** Way 2's `moge2_vitl` is the checkpoint moge-2-vitl-NORMAL (MA:34-35). Published `moge2` is moge-2-vitl without normals (`code/models.py:93`, and the match above). The published twin of way 2 is the run `moge2_vitl_normal`.
2. **Cut of the photo.** Way 2 feeds the whole photo (E020:82-85). Way 1 cuts to a fixed shape and turns the view so that the axis passes through the middle (LOADER:157-158, 162-163, 171-177, 181, 198-204). On KITTI that means 1242x375 (3.31:1, field of view 81.43 to 81.85 degrees) against 750x375 (2:1, 54.29 to 54.91 degrees, `results/x10/K53/cameras.txt:11`). For NYUv2, ETH3D and DIODE the shape hardly changes.
3. **Size of the fed photo.** Way 2: short side 384, bilinear with antialiasing, rounded to 8 bit (E020:39, 84; DI:112-117, 155-161). KITTI is enlarged by 2.4%; the other sets are shrunk. Way 1: target size of the benchmark, LANCZOS and then a linear remap (LOADER:185-187, 204).
4. **Size inside the network.** Way 2: 1800 tokens for MoGe-2 L and B and MetricAnything (FA:40, 47), 1378 tokens of 16 px for FoundationGeo (FA:29, 59, 77). Way 1: highest level, 3600 tokens for MoGe-2 (`moge/model/v2.py:240, 273-275`; `num_tokens_range` 1200 to 3600 stored in E001's `model_moge2_vitl.json`). On KITTI the network sees 322x1078 px for 81 degrees against 588x1190 px for 54 degrees. UniDepthV2: way 2 sets no level (FA:178-187); our match of way 1 sets level 9 and bilinear (`models.py:54-56`).
5. **Padding, UniDepthV2 only.** By our notes (DECISIONS.md D79) it accepts shapes from .5 to 2.5, so a whole KITTI photo of 3.31:1 gets padded and the 2:1 cut does not. Its source is not on this Mac.
6. **Masks.** Way 2 scores only where the model's own mask is on, with a strict edge rule after resizing (MA:177, 188; FA:79, 89; `evaluation/metrics.py:35-43, 60`), and only true depth inside a range: KITTI .1 to 80 m, NYUv2 .001 to 10, DIODE .1 to 50 indoors and .1 to 300 outdoors, ETH3D .1 to 100 (DI:220-223, 265). Way 1: no model mask (`models.py:43`), true mask only, very far points dropped by a quantile rule (LOADER:232-233).
7. **Scored pixels.** Way 2: the whole photo at native size. Way 1: only the cut, at the cut's size.
8. **True depth.** Way 2: stored planar depth. Way 1: turned into distance and back along the new axis (LOADER:190, 205-208).
9. **Scoring rule.** Way 2: ln(median predicted) - ln(median true) (`metrics.py:68`). Way 1: median of ln(predicted / true) (`code/predict.py:25-28`).
10. **Precision and machine.** Way 2: fp32 on the Mac's GPU (E020:67, 76). Our match of way 1: fp32 on CUDA (`models.py:43`). DIMED's own precision is unknown to me; MoGe's default is fp16 (`v2.py:240`).
11. **Focal length given.** Unknown camera: none in either way. True camera: the same lens in both, but as another angle, because the cut differs. Way 2 passes 2 atan(w / 2fx) of the whole photo (E020:52-53, 89; MA:192-195). MoGe-type models then assume the axis is in the middle, while on KITTI it is 7.4 to 18.1 px off sideways and 1.4 to 14.1 px off vertically. UniDepth gets the full K (FA:186). Way 1 passes the cut's camera, axis exactly in the middle (LOADER:181; MoGe's evaluator: `eval_baseline.py:74-77`). DIODE uses fx 1321.4 px in way 2; for DIMED our notes call that only LIKELY.

**(d2) Which differences CANNOT alone explain the gaps on KITTI, and why**

**What has to be explained.** Way 2 minus way 1 in signed error on KITTI, places equal:

| Model | Camera unknown | True camera |
|---|---|---|
| moge2 | +0.0883 | -0.0878 |
| metricanything | +0.0335 | -0.0452 |
| foundationgeo | +0.0769 | -0.0771 |
| unidepth_v2 | -0.2512 | -0.0894 |
| moge2_vitb | +0.0897 | -0.1202 |

All ten intervals exclude 0. For four of the five models the sign flips with the camera setting. Anything that acts alike in both settings cannot do that.

**Cannot alone explain it:**
- **Weights.** Published `moge2_vitl_normal` minus published `moge2` on the same KITTI photos: +0.0067 unknown, -0.0047 true camera. With equal weights the gap stays +0.0816 and -0.0831. The other models show gaps too.
- **Scoring rule.** Both rules were stored for the same whole-photo maps (V5 campaign, D001). On KITTI they differ on average by +0.0004 / +0.0010 (ViT-L, unknown / true) and +0.0024 / +0.0073 (ViT-B). Single photos reach 0.1293. Measured for MoGe-2 L and B only.
- **Masks.** In E001, which uses the same scoring code as way 2, MoGe-2's own mask kept a mean share of 1.0000 of the true KITTI pixels (lowest photo 0.9997). So the model mask removes almost nothing. For the other three models I have no such record.
- **Scored pixels.** The same older map scored on a central 1/1.5 window instead of the whole photo moves moge2 by +0.0039 (unknown) and -0.0001 (true). The largest move among the five models is +0.0349 (MetricAnything, true camera).
- **Precision and machine.** Our fp32 runs give the published values within a median of .0007 on 215 TUM photos (`experiments/R2/A_RESULT.md`), and within 0.0006 on 652 KITTI photos for moge2, unknown camera.
- **Focal length given.** With the camera unknown no focal is given, and the gaps are there. With the true camera both get the same lens. The off-centre axis is a turn of at most about 1.5 degrees sideways, which by my hand calculation changes depth by about 1 to 2% at most, not 9%.
- **Input size, for MoGe-2 only.** Whole KITTI photos were run at 1800 and at 3600 tokens (V5 campaign, D004, 10 photos). Going to 3600 moves the error by -0.0161 (unknown) and -0.0072 (true) for ViT-L, and by -0.0351 and +0.0144 for ViT-B. On the same 10 photos way 1 minus way 2 is -0.1034, +0.0665, -0.0993 and +0.1051. So it covers about a sixth to a third with the camera unknown; with the true camera it has the wrong sign (L) or covers about a seventh (B). Loss of pixels is no reason either: KITTI was enlarged by 2.4%. For MetricAnything, FoundationGeo and UniDepthV2 I have no such test, so input size is NOT excluded there.

**What is left: the cut.** It changes two things at once, the angle of view and the shape.
- **A narrower view at unchanged shape** was stored in E020 (centre window, 1.5x). With the camera unknown it moves moge2 by -0.1193, metricanything -0.0576, foundationgeo -0.1565 and moge2_vitb -0.1287. That is the right direction (way 1 is nearer).
- **It fails for UniDepthV2:** -0.2547, while way 1 is FARTHER by 0.2512.
- **It also fails for the true camera:** -0.0036, -0.0501, -0.0357, -0.0732 (unidepth_v2) and +0.0066, while way 1 is farther by 0.045 to 0.120 for all five.
- So the narrower angle alone does not explain everything either. The change of shape from 3.31:1 to 2:1 (for UniDepthV2 with padding) is the main suspect. That is by exclusion; I found no stored run that tests the shape alone.

**(e) Which verdicts differ between the two ways**

16 of 30 differ (way 1 -> way 2):

**Camera unknown**
- Four sets: metricanything_pointmap above 0 -> includes 0; foundationgeo above 0 -> includes 0; unidepth_v2 includes 0 -> below 0; moge2_vitb includes 0 -> below 0
- Without KITTI: MoGe-2 + constant includes 0 -> above 0
- KITTI alone: foundationgeo above 0 -> includes 0; unidepth_v2 above 0 -> BELOW 0

**True camera**
- Four sets: MoGe-2 + constant below 0 -> includes 0
- Without KITTI: MoGe-2 + constant below 0 -> includes 0; metricanything_pointmap, foundationgeo and unidepth_v2 each includes 0 -> below 0
- KITTI alone: MoGe-2 + constant below 0 -> ABOVE 0; foundationgeo below 0 -> ABOVE 0; unidepth_v2 includes 0 -> above 0; moge2_vitb below 0 -> includes 0

**Full reversals:** three, all on KITTI alone: unidepth_v2 (unknown), MoGe-2 + constant (true), foundationgeo (true).

**Do they hang on the random draws?** With 12 other seeds, 15 of the 16 differ every time. moge2_vitb (unknown, four sets) differs in 10 of 12. One more, metricanything_pointmap (true camera, four sets), differs in 3 of 12.

**With equal MoGe-2 weights** (way 1 based on `moge2_vitl_normal`), 14 of 30 differ. The three reversals stay. moge2_vitb (unknown, four sets) no longer differs, nor do the three models without KITTI at the true camera. Two new ones appear at the true camera on four sets: foundationgeo and unidepth_v2, both below 0 -> includes 0.

**Doubts**

- Rule slip: one line of a forbidden file came onto my screen. A search over research_autonomy did not skip code/x16/ as intended (zsh did not split my exclude options) and printed line 13 of code/x16/cutouts.py, the table of cut sizes per set. A second search of .md files had the same fault, but printed nothing from the forbidden folders. I opened none of those files and used nothing from that line: the KITTI size 750x375 is cited from results/x10/K53/cameras.txt. So on the cut sizes I am not fully blind to the first answer.
- The task pairs way 2's moge2_vitl with published moge2, but they are different checkpoints (with and without the normal head). I followed the task for (c) and (e); the count with equal weights is given in (e). Any text that calls them the same model needs a correction.
- DIMED's own code is not on this Mac. That the published runs used MoGe's cut is shown only for moge2 with the camera unknown (match on 652 KITTI photos). For the other models and for the true-camera runs it is inferred. That our KITTI photos went through the loader at 750x375 comes from the stored camera list (28 photos), not from the command that was run.
- The TUM check does not test the cut: code/prep_dimed_tum.py feeds those photos as they are, although experiments/R2/PROTOCOL.md Amendment 1 can be read as if they went through the loader.
- Nothing here measures the change of shape (3.31:1 to 2:1) alone. It is the main suspect by exclusion only. A direct test would run the same model on the whole photo and on the 2:1 cut with all else equal; I ran no model.
- The token test rests on 10 KITTI photos and MoGe-2 L and B only. The scoring-rule and mask checks also cover only MoGe-2 L and B. For MetricAnything, FoundationGeo and UniDepthV2, input size stays possible.
- UniDepthV2's shape limit (.5 to 2.5) and its behaviour without a resolution level come from our notes; its source is not on this Mac. The fault that gives maps one pixel wide does not hit any of E020's whole-photo sizes, by my calculation from those notes.
- Few places: ETH3D 10, DIODE 19 scans from few scenes. Their intervals are probably too narrow. All photos are exposed ones, and the 191 are a small part of the published file, so gains here need not equal those in the paper.
- In the V5 campaign tables (D001, D004) I dropped the ETH3D lines by their first word before parsing, because they mix in locked scenes. From E001 I used only KITTI lines. The cohort manifest was read whole, but it holds only names, sizes, cameras and hashes.
- I changed nothing in the repository. While I worked, git showed changes in code/x16/same_photos.py, experiments/X16_benchmark_cutouts/SPEC_hammer.md and same_photos.out.txt that are not mine; I did not open them.

## B. Where the true camera enters

**(a) Every step of the loader that uses the true camera, and what each lets the model learn**

SHORT: The true camera changes the photo even when the model is told no camera. The model can then rely on one thing: the optical axis lies in the middle of the photo and the pixels are square. It is never shown the focal length. The size of the cut, in pixels of the raw photo, depends only on the shape of the photo if the axis is already in the middle. If the axis is off the middle, the cut also depends a little on the focal length, because the turn is atan(offset / focal length).

Steps in dataloader.py, _process_instance:
1. Lines 151-158, field of view and shape. raw field = 1/fx by 1/fy; it is cut to the target shape (e.g. 2:1). CHANGES THE PHOTO. The focal length cancels out in raw pixels; only photo shape, target shape and fx/fy count. Teaches nothing about the focal length.
2. Lines 161-163, the turn. The ray through the MIDDLE OF THE RAW PHOTO is computed with K, and the camera is turned so that this ray becomes the new axis. So the cut is not moved to the old axis: the middle stays the middle and the photo is warped as if the camera had looked there. CHANGES THE PHOTO if the axis was off the middle. The strength is atan(offset in pixels / focal length), so the focal length enters here. The model sees only the result, not the offset or the angle, so it cannot read the focal length from it.
3. Lines 165-177, largest rectangle of the target shape inside the turned photo. CHANGES THE PHOTO (narrower field). Depends on the angle of step 2, so weakly on the focal length, and only if the axis is off the middle.
4. Lines 179-181, new camera: focal length of the cut-out, axis at .5/.5. Not in the photo. It is handed to the model only in the setting 'true camera'.
5. Lines 184-187, shrinking or enlarging before the warp. The focal length cancels except through step 3; fx/fy makes the pixels square (largest fx/fy gap in the ten sets: 0.01189, DDAD). CHANGES THE PHOTO.
6. Lines 198-204, the warp itself, with raw camera, turn and new camera. CHANGES THE PHOTO.
7. Lines 190, 205-208, depth: turned into distance with the raw camera and back into depth along the NEW axis. Changes only the TRUTH. A flat wall at 5 m becomes 4.746 to 5.415 m at the largest DDAD angle, median 5.059.
The output size in pixels comes from the configuration, never from the camera.

Test with the real loader on a made-up picture (mean change in grey levels, largest-angle photo of each set). Axis in the middle, focal length x1.25 or x.5: 0.0000 to 0.0002, i.e. the same photo. Axis at its true place, focal length x1.25: DDAD 30.16, iBims-1 16.99, NYUv2 7.27, KITTI 5.03, DIODE 0.00. Share of raw pixels kept with the focal length x.8 / true / x1.25 (medians): DDAD 0.7856 / 0.8397 / 0.8920; iBims-1 0.8738 / 0.9137 / 0.9417; KITTI 0.5798 / 0.5882 / 0.5938; DIODE 0.9997 all three.

Our wrappers: prep_mogeeval.py calls the loader unchanged, with our own sizes; recenter.py calls it with the size of the photo itself. predict.py: setting U passes None, setting K passes the camera of the cut-out. models.py: the MoGe-type models get only the horizontal field of view, and v2.py uses it after the network, to find the depth shift; they always assume the axis in the middle, also in U. UniDepthV2 and UniK3D get the whole matrix. So on these cut-outs, U against K compares only 'focal length told or not'; the axis is given in both.

**(b) Angle between the ray through the middle of the raw photo and the optical axis, and share of the raw field left**

'Raw photo' = the photo as stored in the MoGe benchmark or in our panel. My own geometry gives the camera that is stored with our cut-outs, for every photo of the ten sets (largest gap 3.7e-07 of the width or height).

Set | photos | angle median, largest (degrees) | field left at depth 1, median, smallest | what a plain centre cut to the same shape would leave (median, smallest)
NYUv2 | 654 | 1.635, 1.635 | 0.9534, 0.9534 | 0.9903, 0.9903
KITTI | 652 | 1.420, 1.498 | 0.5876, 0.5859 | 0.6039, 0.6036
ETH3D (without delivery_area, pipes, terrace) | 373 | 0.255, 0.432 | 0.9906, 0.9843 | 0.9995, 0.9985
iBims-1 | 100 | 4.338, 4.338 | 0.9028, 0.9028 | 0.9973, 0.9963
DDAD | 1000 | 6.844, 8.751 | 0.8072, 0.6785 | 0.9896, 0.7918
DIODE | 771 | 0.000, 0.000 | 0.9997, 0.9997 | 0.9997, 0.9997
HAMMER | 775 | 1.305, 1.305 | 0.8707, 0.8707 | 0.8997, 0.8997
ZEDD | 46 | 0.612, 0.612 | 0.9889, 0.9889 | 0.9977, 0.9977
RELLIS-3D | 200 | 1.735, 1.735 | 0.9720, 0.9720 | 0.9972, 0.9972
FIORD | 92 | 0.055, 0.055 | 0.9983, 0.9983 | 1.0000, 1.0000

Reading it: KITTI loses about 41% of its field, almost all of it to the 2:1 shape and not to the camera. DDAD and iBims-1 lose most to the turn (share lost to the axis alone: DDAD median 0.1457, largest 0.1893; iBims-1 0.0948). DIODE is not turned at all.

Three notes. (1) ZEDD: 46 of the 50 photos in data/zedd/panel, those that were scored. (2) FIORD's 'raw' photos were already views of 70 degrees that we had cut out of a fisheye photo with its calibration (R2/PANEL.md; all 92 have a focal length of 731.2 pixels at 1024 wide). So for FIORD the true camera made the whole photo, although the table shows almost no change. (3) Our other panels did NOT go through the loader (prep_video.py: 'no recentring'). Angles there, median and largest: ARKitScenes video 0.431, 1.004; Argoverse 2 0.137, 0.615; the ETH3D scenes of the many-view tests 0.255, 0.432.

**(c) Do our own MoGe-2 runs on the cut-outs (camera unknown) agree with the published run 'moge2'? What does it say about how the published runs were fed?**

All 4,325 photos have a partner. Absolute difference of the size error, median and largest:
NYUv2 0.000509, 0.007942
KITTI 0.000622, 0.010281
iBims-1 0.000886, 0.007087
DIODE 0.000447, 0.036691
DDAD 0.006509, 0.041520
HAMMER 0.008200, 0.103399
ETH3D 0.013566, 0.073103
All together 0.001538, 0.103399.

The four close sets are those where our cut-outs have the benchmark's pixel size. On the other three ours are smaller: ETH3D 1024x683 instead of 2048x1365, DDAD 1022x511 instead of 1400x700, HAMMER 1022x511 instead of 1664x832. The cut is the same. The smaller size is the likely reason for the larger differences; I did not test it.

What it says: the published run of MoGe-2 'without camera' got the same turned and cut photos as ours, so it was not camera-free either. This is strong on KITTI and iBims-1, where the cut changes much. DIODE cannot tell, because nothing is turned there. ETH3D cannot tell either: our runs on its photos as they are (not turned, 1024 wide) are about as close to the published run (median 0.014518, largest 0.095696).

A test that can tell exists on an eighth set, TUM-Ref (215 photos, not one of the ten). Our runs on the raw photos differ from our runs on the cut-outs, camera unknown, by a median of 0.0696 (MoGe-2), 0.0158 (MetricAnything), 0.0115 (FoundationGeo), 0.0089 (UniDepthV2) and 0.0135 (UniK3D). Our cut-out runs agree with the published ones to 0.0003 to 0.0007 for all six models, with camera unknown (experiments/R2/parity.json, read, not recomputed). R2/A_RESULT.md says that masking changed together with the framing for the MoGe-type models, so the 0.0696 is not the effect of the cut alone.

Limits: for the seven sets this is shown for MoGe-2 only. For the other published runs it is likely, from TUM-Ref, not shown.

**(d1) PAPER_DRAFT.md: sentences that are FALSE as they stand**

1. Line 75 (section 3.1, the definition; everything else hangs on it): "*Unknown camera* means that the model gets only the photo; *true camera* means that it also gets the true focal length, which says how strongly the lens magnifies."
False: the photo was prepared with the true camera.
Correction: "*Unknown camera* means that the model is not told the camera. But the photo was prepared with the true one. On all ten sets of Table 4 it went through the program of the MoGe benchmark, which turns it so that the optical axis lies in the middle (by 0 to 8.8 degrees), makes the pixels square and cuts it to a fixed shape. The model can therefore rely on the axis being in the middle; the focal length is not shown to it. *True camera* means that it is also given the focal length of this cut-out. Depth is measured along the axis of the turned photo. Only the photos of ARKitScenes video, Argoverse 2 and the ten ETH3D scenes in sections 5.6 and S2 were used as they are."

2. Line 340 (section 6): "For the published errors on the seven benchmarks we do not know the settings."
Too strong, and out of date for MoGe-2.
Correction: "For the published errors on the seven benchmarks we did not read the settings. Our own run of MoGe-2 gives nearly the same errors on the four sets where our photos had the size of the benchmark (median difference .0004 to .0009), so there photos and settings agree. On DDAD, HAMMER and ETH3D, where our photos were smaller, it is .007 to .014. For the other models we checked this only on another set, TUM-Ref."

**(d2) PAPER_DRAFT.md: sentences that are INCOMPLETE OR MISLEADING, with the smallest correction**

3. Line 16 (abstract): "This constant alone cuts MoGe-2's size error by 7.9% [5.4, 10.7] with unknown camera (...) and raises it by 15.3% [11.7, 19.7] with the true one." Correction: write "with unknown focal length" and "with the true one", and add once: "All photos had been turned and cut with the true camera beforehand, as the benchmark does." In the sentence before it, "when both get the true camera" becomes "when both get the true focal length".

4. Line 139 (4.2): "**Seven public benchmarks:** NYUv2 [37], KITTI [38], ETH3D [39], iBims-1 [36], DDAD [41], DIODE [40] and HAMMER [42], 4,325 photos, with the per-photo results published with [1], and our own runs where we trained a model." Add: "The models saw cut-outs, not the whole photos: after the turn and the cut, 59% of the field of a KITTI photo is left, 81% on DDAD, 87% on HAMMER, 90% on iBims-1 and 95% or more on the others (medians). In our own runs the photos of ETH3D, DDAD and HAMMER were 1,022 to 1,024 pixels wide, where the benchmark's setting is 2,048, 1,400 and 1,664."

5. Line 140 (4.2): "**Three later sets:** ZEDD [43], RELLIS-3D [44] and FIORD [45], 338 photos from 70 units (...)." Add: "We passed them through the same program with their true cameras (turned by .6, 1.7 and .1 degrees). The photos of FIORD are views of 70 degrees that we cut from fisheye photos with their calibration."

6. Line 141 (4.2): "**Two more sets,** ARKitScenes video [46] and Argoverse 2 [47]: scored in sections 5.6 and S2, ..." Add: "There, and for the ten ETH3D scenes of the same tests, the photos were not turned or cut."

7. Line 153 (Table 1): "**Table 1. Fixed average of four models against MetricAnything, unknown camera.** [F]" Add under the table: "Both sides got the same photos, turned and cut with the true camera (section 3.1). So the gain holds for photos with the axis in the middle; for photos as they come from a camera we did not measure it."

8. Line 97 (3.2, Settings): "In our own runs UniDepthV2 and UniK3D work at their highest resolution level, the other three in full precision and without their own masks." Nothing here says how the photos were prepared. Add: "How the photos were prepared is in sections 3.1 and 4.2."

9. Lines 266 and 268 (Table 5): "... and with the true camera for both." and the column heads "Unknown camera" / "True camera for both". The columns differ only in whether the focal length was told. Add to the note under the table: "In all columns the photos had been turned and cut with the true camera; 'true camera' adds only the focal length."

10. Line 280 (note of Table 5): "Section 5.4 uses our own run of MoGe-2 unless it says otherwise, this table the published one, so the same constant gives 7.6% there and 7.9% here." Add: "The two runs differ mainly on ETH3D (−8.6 against −6.7%), where our photos had half the width." (My recount gives 7.61 and 7.88.)

11. Line 287 (5.5): "**The camera.** With the true camera, none of the 18 beats MoGe-2 with an interval above 0, with or without DIODE." True, but it is about the focal length only. "With the true focal length, ..." is enough.

12. Lines 336 to 343 (section 6): a limit is missing. Add: "**'Unknown camera' is not a photo from an unknown camera.** The photos were turned and cut with the true camera first (section 3.1), in our runs and, at least for MoGe-2, in the published ones. A user without the camera cannot do this. An error in a camera file therefore reaches both settings. On another set, TUM-Ref, leaving this step out moved the errors of our four averaged models by .009 to .016 per photo (median); on the sets of this paper we did not measure it."

13. Line 360 (conclusion): "When reporting progress in size, show the baseline with one constant fitted elsewhere, and both models with the true camera." Add: "Say also whether the photos were prepared with the true camera; ours were."

14. Line 447 (S2): "On the seven benchmarks the unknown camera accounts for part of the error: with the true camera MoGe-2's size error falls from .141 to .092, ..." Correction: "... the unknown focal length accounts for part of the error ...". What the unknown axis costs is not in this number.

15. Line 449 (S2): "Giving the true focal length to the average of four models cuts its size error by 25.3% [9.1, 37.7] on ten ETH3D scenes, 21.0% [15.0, 26.3] on ARKitScenes video and 11.2% [4.2, 18.4] on Argoverse 2; ..." These three used photos as they are, while the next sentence ("Over the three sets of Table 1 ...") used turned ones. Add: "(photos not turned; UniDepthV2 and UniK3D were also given the place of the axis)".

16. Line 131 (4.1): "On 23 December 2026 we wrote a plan to measure c and c_place, camera unknown, at new places: ..." The plan cuts every photo to a field of 65 degrees, which needs the true camera (X6 PROTOCOL.md, section 4). Add: "from photos cut to a field of 65 degrees with their true camera, which the models are not told".

**(d3) PAPER_DRAFT.md: what I checked and would leave**

- The heads of Table 3 (line 207), Table 4 (224), Table S2 (466) and Table S3 (475), and 'unknown camera' in lines 38, 39, 166, 168, 252, 288, 289, 354, 358, 505 and 507, are right once line 75 is right.
- Line 97, "No photo of the seven benchmarks or of Table 1 had such a size in our own runs": the sizes I found are 640x480, 750x375, 1024x683, 1022x511, 1024x768 and 1024x640. I did not test them against the UniDepthV2 fault.
- Line 521, "The runs of ours in this paper used 1,321 for both directions": agrees with the benchmark's camera file. The axis is given exactly in the middle there, so the photos of DIODE are not turned, and their focal length does not touch the results without camera.
- Line 535 (Table S4), "640 (NYUv2, iBims-1), 750 (KITTI) or 1,022 to 1,024 wide": agrees.
- The comparisons between models stay fair: in our own runs both sides got the same photos, and I found the published MoGe-2 run on the same ones. What changes is the meaning of 'unknown camera', not the order of the models, as far as I can see without new runs.

**Doubts**

- I ran no depth model. So I cannot say how much the size errors on the ten sets would change with the raw photos. The only measured hint is TUM-Ref, where our stored raw runs and cut-out runs differ; I did not check whether other settings (masks, resolution level) also differed between those two.
- For the seven benchmarks I compared only MoGe-2 with camera unknown, because results/mb holds only that. That the other published runs, and those with the true camera, got the same photos is likely (TUM-Ref, parity.json), not shown.
- The published TUM-Ref results are not in errors_44runs.npz, so I read their agreement from experiments/R2/parity.json and did not compute it again.
- That the larger differences on ETH3D, DDAD and HAMMER come from our smaller photos is my reading; it is not tested.
- All angles and shares take the camera files as right. If a file is wrong (the focal length of HAMMER seems to be under test now), its angle is wrong too. DIODE's file puts the axis exactly in the middle, which may be an assumption of the benchmark and not a measurement.
- 'Raw photo' means the photo as stored in the benchmark. DDAD comes in three heights (973, 790 and 1216 at width 1936) and NYUv2 at 624x464, so cuts were probably made before the loader; I did not count them.
- scale_targets.py cuts training views around the true axis (function view). I did not trace whether the 2,295-place training and the 165 places behind the constant .0407 used the same step; if so, sections 5.4 and S3 need one sentence too.
- Line numbers are those of reports/PAPER_DRAFT.md as it was when I read it (575 lines by wc).
- I changed nothing in the repository. At the end git status showed three changed files under code/x16 and experiments/X16_benchmark_cutouts; these changes are not mine, and I saw only the names.
- My first scratch folder, check_b on the Mac, was not new: it already held data.json, framing.json, shared.json and token.json from 23 December. I did not open or change them, and none of my files replaced an older one. I copied my work into the new folder camera_trace_b. On the cluster I wrote only into tmp/check_b.
