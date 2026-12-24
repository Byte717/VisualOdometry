# K13, amendment 1 (2026-12-23, judge's ruling accepted by the lead before any code or score)

**AMENDMENT 1 to K13. Written before any code was built and before anything was scored; it is part of the specification.** The original text is unchanged; where the two differ, this box rules. All logs are natural logs, sd uses n - 1. The marks .04, .08, .12, 60 signs, 15% and 60 camera models stay. No mark becomes easier.

**Order.** Part A (supply, CPU) runs first. If it fails, part B is not run and X2.4 is parked.

**Part A: supply**
- **Ten Commons categories, 300 files each:** Stop signs in the United States; License plates of the United States; Computer keyboards; Basketballs; Association football balls; Tennis balls; Baseballs; Volleyballs; Shipping containers; Table tennis tables.
- **List of a category:** search `deepcat:"<name>" filetype:bitmap`, oldest upload first, at most the first 10,000 files. Sample = the 300 smallest sha256 of `x2:<file title>`. Leave at least 5 s between requests.
- **A file passes the metadata check if** (a) it names a camera model; (b) its focal can be turned into pixels: 35 mm equivalent on record, or focal in mm plus the sensor size of that model from one public table whose sha256 is written down before any metadata is read; (c) its shape is within 1% of 4:3, 3:2 or 16:9, upright or lying. Other shapes count as cropped. Files by the same uploader taken on the same day count once.
- **Look at 150:** in each category the first 15 passing files in hash order, 640 px wide, by eye, no model. Usable = the named object is there, whole, and at least 40 px on its longer side when the picture is 1,024 px wide. Never write down plate text.
- **PASS A, all three:** at least 15% of the 3,000 files pass the metadata check; at least 60 camera models among them; at least 400 usable photos projected. Projected = sum over categories of (files in the list, at most 10,000) x (share passing) x (share usable among those looked at).
- Known limit: a crop that keeps the camera's shape is not seen. If 10% of files are unseen crops, the label spread grows by about .12.

**Part B: chain test, stop signs in Argoverse 2**
- **Signs.** The 332 training-role drives only; assert that no gate or stop site is read. The stored front-camera frames hold too few signs (13 fronts, 17 backs within 30 m), so all seven ring cameras and all labelled moments are used. Signs are found from the data set's own STOP_SIGN boxes: position, facing and point count only. **The box size is never read.**
- **Fronts and backs both count,** since the plate is the same. Before losses there are 61 fronts, 253 backs, and 300 signs with either side. Take all signs with a front view, then 120 signs with only a back view, in sha256 order of `x2:<track id>`.
- **One view per sign:** the nearest one with the box centre 8 to 30 m away along the camera axis, plate turned at most 40 degrees, at least 8 laser points, centre at least 1 m (projected) from the picture edge, photo and laser at most 40 ms apart. No second view if it fails. Signs within 5 m of each other in city coordinates are one sign, also across drives; the first in hash order stays.
- **Mask:** SAM 2.1 on the original 2,048 px picture, two positive points .15 m left and right of the box centre in the plane of the plate. Fit an octagon with a flat top to each of its three masks (free centre, height, tilt up to 10 degrees, width / height from .70 to 1.05). Use the largest mask with overlap (intersection over union) of at least .90 that stays 3 px off the picture edge. No such mask: the sign is not usable.
- **Size** = height of the fitted octagon in px x laser distance / focal in px. The white border belongs to the plate; an ALL WAY plate does not. Laser distance is depth along the camera axis, with the laser points moved to the photo's time by the car's poses as in `prep_video.av2`: take the points in the inner 80% of the octagon, find the nearest .5 m depth window that holds at least 8 points, use its median. Fewer than 8 points: not usable.
- **S from the sign** = .762 x focal / (octagon height in px x median map depth in the inner 80% of the octagon). **Every sign is taken as .762 m.** The size class may not come from laser or from any model's depth.
- **Laser S** = median of laser depth / map depth over the whole photo, without the octagon enlarged 1.2 times. Both come from the same MoGe-2 run at its normal setting with the true focal given. S at the sign itself is report only: it only repeats the size mark.
- **Count first.** Count the usable signs before MoGe-2 is run. Under 60 signs, or under 20 fronts: **not read**, no MoGe-2 run, no prototype. The count is of signs, never of views. Report how many signs each rule removes. No sign may be dropped because of its size.

**Marks of part B**
- **Size mark:** at least 80% of all usable signs have ln size within .06 of ln .762 or ln .914. In each pile (signs within .091 of the nearer standard) with at least 5 signs, the sd of ln size is <= .04 and the median is within .03 of the standard.
- **S mark,** on r = ln(S from the sign / laser S): sd <= .08 over all usable signs, sd <= .10 over the fronts alone, and |median r| <= .05.
- **PASS:** size mark and S mark both met.
- **Size class needed:** the S mark fails, but the size mark holds and the S mark is met when each sign gets the nearer standard by its laser size. X2.4 is parked, not killed, and there is no prototype. This laser version never gives a PASS.
- **KILL:** sd of r > .12 over all usable signs, and the line above does not apply.
- Anything else: inconclusive. One look, no second try.
- **Report only:** r for fronts and backs apart; the version with the class from laser; the spread of MoGe-2's own scale error on the same photos, beside the spread of r.

**What a PASS opens.** It speaks for US stop signs only. Every other class needs its size from an official document that was opened and named, and its own check with marks frozen beforehand, before its photos become labels. The prototype starts only when the cleared classes together project to at least 400 usable photos. US stop signs alone have 2,902 files on Commons, about 435 at the 15% mark before losses.

**Limit that no mark can fix.** MoGe-2 was trained on Argoverse 2, and the focal there is exact. A PASS says nothing about focal lengths read from photo files.

**Cost.** Part A: CPU, under 50 MB. Part B: about .1 GPU h and about 300 MB of new public files (some 180 photos of .4 MB, 180 laser sweeps of 1.1 MB, poses); stop at 500 MB and enter it in the storage list.

**Why.** Made-up numbers, 60 signs. If the laser picks the class and 35% of signs are 36 in, the old marks pass in 100% of draws at spread .052; with the class unknown, as on open photos, the spread is .101 and PASS is 0%. Sizes that follow no standard (one blob around .83 m) pass the old marks in 54% of draws and the new size mark in 0%. A focal 15% off in every photo passes the old marks. With the new marks, true 30 in signs pass in 100% of draws, 10% of 36 in signs in 66%, 20% in 12%, and a map error of .10 at the sign in 1%.
- **HOLD:** both parts must be built and checked by an independent reviewer before the one scoring run.
