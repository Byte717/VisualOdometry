# Audit of silent assumptions: `x6_predict.py`, `models.py`, `depth_guard.py`
2026-12-23. Read only. No model was run and no fresh photo, laser file, mask or table was opened. "Exposed" numbers come from maps that earlier runs of `models.py` stored for old, exposed photos.

## Answer
- **No fault found in the three files that touches a mark.** Colour order, photo size, metres, depth along the axis and the pixel that is read are right for all five models.
- **The plan is silent on tilt.** It asks once whether a photo is upright: in the dry run, for three photos. Nothing is asked, counted or printed for the scored photos. The three files never use "up", so no code breaks. How much tilt changes the size the models read is **not measured**.
- **The "upright" check has a second fault beside its sign:** it cannot tell looking down from lying on the side. So the 50 and 36 degrees of D102 do not yet show that those photos lie on their side.
- **Two small errors in the rows "true camera given",** which are in no mark.
- **`x6_predict.py` itself has never read a real photo.** The planned rehearsal would not show a wrong value, because it prints only counts.

## Faults
**1. The check "upright within 20 degrees" mixes two things** (`code/x6_truth.py` lines 179 and 487; plan section 5, "Dry run"). Own made-up cameras, with the sign already put right:

| Camera | Value of the check | Turned sideways | Looks down |
|---|---|---|---|
| level | 0 | 0 | 0 |
| looks down 36, not turned | **36, so "no"** | 0 | 36 |
| turned sideways 50 | 50 | 50 | 0 |
| looks down 30 and turned 20 | 35.5 | 20 | 30 |

- Effect: false "no". On exposed hand-held photos the value is over 20 for all 215 of TUM and for 88% of 392 of ARKit. Turned sideways by over 20 are none of TUM and at most 3% of ARKit (my estimate from the floor in the depth).
- A "no" stops nothing by itself, but it allows opening that photo's values.
- Repair, for the lead: two numbers, from R alone. With +y down: looks down = asin(R[2,1]), turned sideways = atan2(R[0,1], R[1,1]).

**2. "Photos are upright" (`NOTES_truth.md` W6) is wrong** for two of the three walking trial photos (D102, by the mixed number of fault 1). What tilt could do:
- One photo goes to both lines. If tilt pushes both the same way, it looks like an error shared by place, though it comes from the hand that holds the scanner. Own sum, no data: a common push with a spread of .03 / .05 / .07 between groups, beside own errors of .10, gives a c_place of .08 / .20 / .32. M1 asks for a lower bound of .15.
- On trucks the cameras are fixed to the cabin, so tilt should hardly differ from place to place.
- I found no sideways turning of photos in the public training code of UniK3D, UniDepthV2, FoundationGeo and MoGe. MetricAnything's repository holds no training code.
- Published (arXiv 2608.00678; four other models; shape after alignment, not size): the mean relative error of Depth Anything V2 rises from .096 upright to .119 for turns between 0 and 45 degrees.
- **My own try to measure it failed.** On exposed ARKit photos, 12 seemed turned by over 20 degrees, and both lines were about three times as far off as in chance draws from the same scenes. But the picture's edges confirm the turn for only 3 of the 12 (for level photos: 29 of 36). This is no evidence for or against an effect.

**3. The camera told to UniDepthV2 and UniK3D is half a pixel off** (`models.py` line 66, K from the cut). We count the middle of the first pixel as 0, they as .5.
- Failing example, 380 x 285: centre told 189.5, their grid needs 190. That is .096 degrees.
- Effect: at most .0011 in ln(depth) at a corner, 0 in the median. Only the rows "true camera given".

**4. The same two models round the photo but not the camera** (the makers' code, not ours). The photo goes to a multiple of 14 pixels, the camera is scaled by the unrounded factor.
- At 760 x 570, 380 x 285 and 816 x 612 the focal length told is too short by .45% across and 1.53% down; at 1516 x 1137 by .18%.
- Effect: the told rays alone move ln(depth) by -.0012 in the median and by at most .0076 (380 x 285, half pixel included). The size read may move by about 1%; not measured. Same rows as in 3. Nothing to repair; one sentence if these rows are printed.

## Untested, with the cheapest test
1. **Tilt and size.** (a) No photo, no model: from R, count the scored walking photos that are turned sideways, and that look down, by over 20 degrees, before any error is known. The makers' script knows a left and a right camera. If they look to the sides, a scanner held forward turns their photos in opposite directions, and the count shows it. (b) About 50 exposed photos turned about the lens axis by 0, 20, 35 and 50 degrees, all cut to the same narrower view, five models. A few GPU minutes; needs the owner's yes.
2. **`x6_predict.py` on real photos.** Its self test uses one-colour photos and a made-up model. Test without extra GPU: after the planned rehearsal, ask for a correlation over .9 between ln(prediction) and ln(laser) over the cells, and compare its errors with the stored ones of the same exposed photos (close, not equal, because the rehearsal cuts the photo).
3. **Straightened and wide photos** are in no dry run (runbook step 1 cuts only `trucks` and `wanderland`). By the makers' script the straightened ones fit our code: no turn, lens centre at half the width. Test: draw the laser on them too. This would need a word in section 5.
4. **Lens centre of the wide truck photos** (1980 x 943, not cut, reported only). The three MoGe-type models take it as the photo's middle. Test: print the largest distance between the two from `photos.jsonl`.
5. **Turn flag in the photo file (EXIF).** Our reader ignores it (`x6_truth.py` line 139), the walking set's makers apply it. Made-up file with flag 3: ours keeps the red stripe at the top, theirs has it at the bottom. The one scene rebuilt so far (`cut.md`) fits without a turn. Test for the others: count the flag in the file headers.

For the detector on turned photos see `masks.md`.

## For the owner (no rule is changed here)
Decide before registration whether the counts of 1(a) are printed beside the walking result, and whether 1(b) is worth its GPU minutes. Without them, a pass on foot leaves one question open: is the error shared by the place, or by the way the scanner was held?

## Checked and fine
- **Colour:** a made-up file with red 200, green 20, blue 10 reaches the model as 200, 20, 10. MoGe-type models get 0 to 1, the Uni models 0 to 255, as their makers ask.
- **Size and turn:** the cut goes in at full size, as it lies. None of our shapes makes the Uni models pad (ratios 1.0, 1.33, 2.10; allowed .5 to 2.5).
- **Depth along the axis, not along the ray:** read in all five codes, and measured on 100 exposed photos (54 TUM, 46 FIORD), with and without camera. ln(map / truth) against ln(1 / cos of the angle) has a median slope of -.10 to +.09. Distance along the ray would give about 1.
- **Right pixel:** on the same photos the correlation with the truth is .96 to .98 as read, .17 to .64 mirrored, .05 to .36 upside down.
- **Metres:** median error -.16 to +.06 there. Millimetres would give 6.9, feet 1.2.
- **Camera for the MoGe-type models:** they take only the horizontal angle, and assume square pixels and a centred lens. Both hold for the 65 degree cut (centre within .5 pixel).
- **The axis that the Uni models guess without a camera:** 265 exposed photos, .4 to 1.5 degrees off in the median, 4.4 at most. A photo's median error moves by .001 to .006 rms, .021 at most. This is the model's own error, as in published tests.
- **`depth_guard.py`:** a map of the wrong shape, or without a usable value, stops the run. Nothing is resized. The UniDepthV2 repair acts only where no padding is meant.

## How checked
Makers' code read, not run, at the cluster's versions: UniDepth 8d8cfe4, UniK3D 29f7862, FoundationGeo 66cf258, metric-anything 616a5e6, the pinned MoGe copy, and the walking set's straightening script. My small scripts are in `/private/tmp/claude-501/s/926784174036/scratchpad/audit_predict` (a temporary folder).
