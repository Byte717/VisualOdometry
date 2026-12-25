# E29, Middlebury far rooms: what is published about the label scale (2026-12-23)

**Answer in five lines**
1. No paper, page or issue that we found states the error of the absolute scale, reports a fault, or gives a correction. The maker's page only says: baseline in mm.
2. The published calibration alone does not settle it. `Z = baseline x focal / disparity` gives back our labels exactly, but a wrong unit in the baseline would not show.
3. The makers' own code points to a likely fault: in 2019 they typed the size of the calibration markers in **points** (1/72 inch), not mm, and we found no conversion. If those baselines were published as "mm", the far rooms are 72/25.4 = **2.835 times too large**.
4. With that factor the far medians of 8.64 to 13.29 m become 3.05 to 4.69 m (estimated). The strongest support is one near-exact match of a baseline (C7). This is likely, **not proven**.
5. The full download (404 MB) is not needed. What is missing is one real length: an answer from the makers, or a known object measured in both views.

**Reading rule.** "Measured here" = our stored records (exposed data). "Published" = maker or third party. "Estimated" = our arithmetic.
All sources were opened on 2026-12-23. No data set file was opened, also not the small `calib.txt` files on the maker's site or the copies in course repositories.

## Claims

| # | Claim | Source, place, read in full? | Verdict |
|---|---|---|---|
| C1 | 24 sets, 11 scenes; iPod touch 6G on a UR5 robot arm; made 2019 to 2021; `Z = baseline*f/(d+doffs)`, baseline "in mm", doffs always 0 | [maker's page](https://vision.middlebury.edu/stereo/data/scenes2021/), last changed 2021-11-22; full | CONFIRMED |
| C2 | The page gives no accuracy of the scale, no known fault, no correction | same page and the [data index](https://vision.middlebury.edu/stereo/data/) (2021-11-21); full | CONFIRMED (nothing there) |
| C3 | The paper to cite describes the 2014 cameras, not the robot. It claims 0.2 px disparity accuracy. Its refinement works on image matches only and holds the baseline length fixed, so the scale comes only from the calibration board | [GCPR 2014 paper](http://www.cs.middlebury.edu/~schar/papers/datasets-gcpr2014.pdf), abstract and "Calibration refinement"; those parts read, rest searched | CONFIRMED for 2014. That the 2021 sets used the same refinement: NOT CONFIRMED |
| C4 | 2019 calibration code: marker length is "in points"; sample `[108, 72, 72]`; the README equates 108 with 1.5 inch and 72 with 1 inch | [calibration repository](https://github.com/tianshengs/Camera_Calibration_MobileLighting2019), last commit 9786b99e (2019-08-02), `misc/input/settings/extrinsicsSettings.yml` and README "Stereo Calibration"; README read in the relevant parts | CONFIRMED |
| C5 | The marker length goes straight into the 3D board points; no factor 25.4 or 72 in the code. So the baseline comes out in points | same, `src/calibration.cpp` lines 508 to 552 and 1490 to 1500; code searched, not read line by line | CONFIRMED for this code. The script that wrote `calib.txt` was not found |
| C6 | The printed board fits this: 8 x 7 markers of 108 with gaps of 108 = 1728 x 1512, and the PDF page is 1728 x 1512 points (24 x 21 inch) | same, `board_516-613.pdf`, page size | CONFIRMED (if printed at 100%) |
| C7 | The makers' output of 2019-07-17 ("Drone Scene", views 0-1), **in points**: baseline 221.75, f 1738.74, cx 804.48, cy 538.71. The published octogons calibration, **"in mm"**: 221.76, f 1742.11, cx 804.90, cy 541.22 | same, `Calibration_Real/07.16.2019 Drone Scene/stereo/extrinsics01.yml`; octogons as typed in two course scripts ([1](https://github.com/bharadwaj-chukkala/Stereo-Vision-to-estimate-depth-in-an-image/blob/master/stereo_vision.py), [2](https://github.com/jpittma1/ENPM673_Proj3_StereoVision/blob/main/jpittma1_project3.py)) | CONFIRMED as numbers. That it is the same robot move or scene: our inference |
| C8 | Weaker: output of 2019-06-21 has baseline 537.53 points; published pendulum 537.75 "mm", artroom1 536.62 "mm". Here the principal points do not match | same, `06.21.2019/extrinsics01.yml`; scripts as in C7 and C9 | CONFIRMED as numbers; may be chance |
| C9 | artroom1 f 1733.74, B 536.62; ladder1 f 1734.16, B 228.38; chess1 f 1758.23, B 97.99; pendulum f 1729.05, B 537.75; curule f 1758.23, B 88.39 | second-hand: three course scripts agree on the first three ([1](https://github.com/brendanneal12/ENPM673_Project_4), [2](https://github.com/kalavagunta-vamshi/Stereo-Vision-for-3D-Reconstruction), [3](https://github.com/rohithvikram123/Stereo-Vision-System)); two on the last two (as in C7) | CONFIRMED for artroom1 (see arithmetic). Others second-hand |
| C10 | The capture app shipped mixed units in August 2019: markers `[108, 144]`, chessboard squares `25.4`. Its last version uses `square_size_mm` and `marker_size_mm` (30 and 22.5) | [MobileLighting](https://github.com/tobyweed/MobileLighting), `SettingsManager.swift` at 213e196c19 (2019-08-02) and c17070d3 (2020-11-28); parts read | CONFIRMED |
| C11 | Another paper reports odd scale on the 2021 scenes | web searches; [ARStereo](https://arxiv.org/html/2612.21621v1) Table 2 and [VPP](https://arxiv.org/html/2309.12315) use the 2021 sets for disparity errors in pixels, where a wrong baseline has no effect; both searched, not read in full | NOT CONFIRMED (none found) |
| C12 | [SSI Depth](https://arxiv.org/html/2406.09374v1) Table 2 shows large metric errors on Middlebury and blames focal length mismatch | text around every "Middlebury" read; it is the **2014** set | CONFIRMED, but says nothing about 2021 |
| C13 | [Depth Pro](https://arxiv.org/html/2410.02073) and [MetricAnything](https://arxiv.org/html/2601.22054) (Tables 3 and 4) test metric depth on "Middlebury" | Depth Pro searched; MetricAnything read by a tool for its first half only. Depth Pro cites the 2014 paper, which the makers also ask for with the 2021 sets | Which version was used: NOT CONFIRMED. No remark on label scale found |

## Arithmetic with published numbers

- **Our labels were converted correctly.** artroom1: 1733.74 x 536.62 / 1000 = 930.4 px·m. Our stored range is 6.557 to 16.916 m (measured here), so 141.9 to 55.0 px.
  pendulum: 929.8 px·m; stored range 5.950 to 35.643 m gives 156.3 to 26.1 px. One script quotes 150 and 25, so this is close, not exact (perhaps the other pendulum view).
- **If the baselines are in points:** 536.62 → 189.3 mm, 537.75 → 189.7 mm, 228.38 → 80.6 mm, 221.76 → 78.2 mm. The makers advise about twice the distance between human eyes (C4 source), near 130 mm (estimated). The robot can probably reach 537 mm too, so this decides nothing.
- **The near scenes look right in mm.** chess1 and curule have B 98 and 88 and share f = 1758.23, unlike artroom, ladder, octogons and pendulum (1729 to 1742). Read as points they would be 35 and 31 mm. This fits two calibration periods, one in points and one in mm. We found no dates per scene.

**Check against stored errors** (measured here, `s9/results/external_per_image.csv`, MoGe-2 ViT-L, 3,600 tokens, true focal given, raw; the last column is estimated):

| Scene | prediction / label | the same if labels are 2.835 times too large |
|---|---|---|
| artroom | 0.32 | 0.91 |
| bandsaw | 0.30 | 0.84 |
| ladder | 0.32 | 0.92 |
| pendulum | 0.35 | 0.99 |
| traproom | 0.58 | **1.66, does not fit** |
| chess, skates (near) | 1.21, 1.20 | not applied |

The factor comes from the makers' files, not from the models. Still, agreement with a model is no proof that a label is wrong. For traproom, Depth Pro with its own focal gives 0.37, then 1.06, so the two models disagree there.
The lower bounds in the ideas file (1.8, 2.6 and 2.4 times) all lie below 2.835 and so fit it. How they were made is not in the excerpts.

## What this means for E29

- Do not use the five far scenes as evidence that models squeeze far rooms. Until the unit is settled, keep far and near scenes apart, and do not rescale any label.
- **Cheapest way to settle it, no download of the set:** the maker's page shows the left and right views at 20% size. For a flat object facing the camera, `real width = baseline x (width in px / disparity in px)`; the focal length cancels.
  A door or a stool gives the baseline directly. The two readings for artroom are 537 mm and 189 mm, a factor of 2.8, so an error of 10% in reading does not matter. Not done here; it needs a short rule set first.
- **Or ask the makers** which unit the 2019 baselines have. That is a message in the owner's name, so it needs the owner's yes.

## What stayed unconfirmed

- That the published far-scene baselines really are in points. No source says so.
- Which scenes were calibrated with the 2019 code. Traproom may not be one of them.
- Baselines of bandsaw, traproom and skates: no source found outside the data set's own `calib.txt`.
- Whether octogons is the "Drone Scene". The match in C7 is our reading of the numbers.
- The makers' slides (`tobyweed.github.io/pics/vision_prez.pdf`) are offline (404), so scene dates and view spacing could not be read. The README's example, two views "about a foot apart", names no scene and fits neither reading.
