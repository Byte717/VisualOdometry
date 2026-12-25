# X22: do the five models of Table 5 that we can run keep their places on whole photos? (2026-12-24)

**Question.** Table 5 of the paper sets published models beside MoGe-2 on seven benchmarks. Their photos had first been turned and cut with the true camera. X17 shows for MoGe-2 on KITTI that the cut turns the gain of the constant from +38% to −50%. Do the leads, and the harm of the constant with the true camera, hold on whole photos?

**Allowed by.** The team lead, for the owner (D146, D147): at most 4 GPU hours, at most 4 GPUs at once, iLab, no download, after two fresh reviews.

## Run (`code/x22/run.py`)
- Models, as in `code/models.py`: `moge2`, `metricanything_pointmap`, `foundationgeo`, `unik3d`, `unidepth_v2`; for control C2 also `moge2_normal`. SHA-256 of the weights as in `reports/weights.csv`, and the folder of the code that runs, checked at the start (MetricAnything has a package of the same name as MoGe's).
- Photos: the list behind Table 5 (`results/dimed_errors/errors_44runs.npz`), from `data/moge_eval`: NYUv2 654, KITTI 652, ETH3D 373 (10 scenes; delivery_area, pipes, terrace refused by name), iBims-1 100, DDAD 1,000, HAMMER 775: 3,554. DIODE (771) keeps its published errors, because the loader changes nothing there.
- Frames. **W** the whole photo as the benchmark stores it. That may be a maker's own crop: NYUv2 is stored as 624 x 464, DDAD as 1936 x 1216, 973 or 790. **L** the loader's cut photo, on every 20th photo of a set (179). **R** the whole photo made smaller to the pixel count of the cut one, KITTI, Uni models only.
- Cameras. **U** none, **K** the true one, **X** a focal length 1.10 times too long (on W of the 179). The MoGe-like models take an angle of view only and assume an axis through the middle; the Uni models take the whole matrix. On whole photos the axis lies 6.8 degrees from the middle on DDAD, 4.3 on iBims-1, 1.7 or less elsewhere.
- Image tokens of the MoGe-like models: the most each allows (level 9, as in the published runs; 3,600 for MoGe-2), the same on every frame; written into each line. So the cut photo gets more tokens per pixel (KITTI 1.66 times).
- Truth: the stored depth of the benchmark on the stored photo. Score: median of ln(pred / truth) over all measured points, no mask (section 3.1). Also over the points inside the part that the loader keeps (its own geometry), as description.
- One line per photo, frame and camera: set, file, place, model, error, spread, angle of view.

## Order
Stage 1: all of KITTI, and every 20th photo of the other sets, with L and X. Then `judge.py --controls`. Stage 2, the rest, only if every control holds.

## Controls (one fails: no second stage, no verdict)
- **C1 cut photos.** On L our error equals the published one: for each model, U and K, middle |difference| at most .002 over the 179 and at most .005 in each set. This also checks truth, units and photo list.
- **C2 whole photos.** MoGe-2 with normals on the 40 photos of X17 gives its W36 errors, middle |difference| at most .001.
- **C3 camera.** X moves the depth farther by .02 to .13 (middle photo) for the MoGe-like models, by .005 to .13 for the Uni models, for which we have no older value.
- **C4 nothing lost.** Every photo has an error for each model, U and K. A photo is lost if a model gives no usable map or covers less than 99% of the measured points. It is reported and left out for all; more than 1% of a set is a failure.

## Counting (`code/x22/judge.py`)
As in Table 5: places equal in a set, sets equal, 10,000 redraws of places, functions and seeds of `code/x12/e28_without_diode.py`. The published errors in the same program give 14 point values of Table 5 back (checked); ends of intervals differ from the printed table by up to .5, because the draws differ. The paper sets whole beside cut from this one program. The constant is .0407, as in the paper; it was fitted on cut photos.

## Verdicts, on average over the seven sets
1. **The constant with the true camera** (published −15.3 [−19.7, −11.7]): "harm holds" if the interval lies below 0, "turns to help" if above, else "not shown". Always with the single sets beside it that have an interval without 0, in either direction.
2. **Each of the four models without the camera**, over MoGe-2 (published: MetricAnything 20.6, UniK3D-L 11.9, FoundationGeo-1.1 11.3, UniDepthV2-L −11.9) and over MoGe-2 plus the constant (published: only MetricAnything ahead): "ahead", "behind" or "not shown" by the same rule.
3. **With the true camera for both** (published: none of the four ahead): the names of those shown ahead, or "none shown ahead".

Rules for the wording:
- Beside each verdict stands the same for the **six sets really run** (without DIODE). If the two differ, the paper gives both and says that the first rests on a set that was not run again.
- Verdicts 1 and 3 also without DDAD and iBims-1. If that differs, the verdict "hangs on DDAD and iBims-1", and both values are given. The axis is named as a possible reason, not as the reason.
- Where a verdict differs from Table 5, the change from cut to whole stands beside it with its interval. Only if that interval excludes 0 may the paper say that the feeding changes it; otherwise "not shown on whole photos, and no change shown either".
- "Not shown" never becomes "no gain" or "harmless".

Description only: the constant without the camera, own constants from the other sets, set by set, without KITTI, the part that the cut keeps, frame R, signed errors.

**What the paper gets.** All verdicts, whatever they are, in 5.5 beside Table 5; every sentence in the abstract, 1, 5.5, 6 and 7 that they touch is changed, also the sentence that the constant raises MoGe-2's error with the true camera on all ten sets, if a set disagrees. [E] only: these photos were used before, so the test can limit a claim, not establish one. The paper never says that the count of Table 5 (five of 18, two, none) was redone: 14 of the 18 runs were not run, Depth Pro 2 among them.

**Not covered.** What in the cut does it. Photos from an unknown camera. Other models. Whole KITTI photos are 3.3 times as wide as high; the Uni models' own code pads such shapes, and no control of ours tests that step.

**Forecast of the lead, before any run.** Verdict 1: harm holds 55%, not shown 40%, help 5%. Verdict 2 over MoGe-2: MetricAnything ahead 65%, UniK3D-L 40%, FoundationGeo-1.1 30%, UniDepthV2-L behind 80%. Verdict 3: none 75%.

**Limits of the run.** Hard stop at 4 GPU hours in all, tries included. Each job gets its own time limit; first stage together at most 1.75 hours; the limits of the second stage are set from the measured speed so that the sum stays under 4. One run; repeated only for a fault in the program, which is then named.

## Before the run
- On the cluster, no model: 179 photos read; sizes, truth and the part that the loader keeps agree with the loader's own cut photos (`run.py --dry`).
- `test_judge.py`: 14 made-up cases with a known answer, all right.
- Two fresh agents reviewed rules and programs while the lead was changing them, and then again on the new version: 13 points, all taken over. The weighty ones: MetricAnything would have run with MoGe's code; "harm holds" could have hidden a help on KITTI; a verdict could rest on DIODE unseen. One of them counted 486 printed values again with a program of its own.
- A third fresh agent checked the committed version (03b762c): no fault in `run.py`; two in `judge.py`, repaired after the first stage was started and before any of its lines was read: the change from cut to whole is now also printed over MoGe-2 plus the constant, and a photo that was never run fails C4 (it would have counted as lost by the model). The values of the first were counted again with plain loops.
- Tests with a made-up picture on the cluster passed for all six models. FoundationGeo-1.1 runs at its own maximum of 2,500 tokens, the other MoGe-like models at 3,600.
