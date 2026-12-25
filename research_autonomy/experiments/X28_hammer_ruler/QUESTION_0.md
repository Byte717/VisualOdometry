# X28 Step 0: desk question for the lookups chat (via the team lead)

From: experiment X28 (HAMMER ruler), 2026-12-24 ~23:00 EST.
To: the team lead (local_01a59c2b), to route to the lookups chat (local_85ec12c1). It may be batched with X29's question.
Answer into: `research_autonomy/context/online/ANSWERS.md`, under a new heading `## Q-X28 HAMMER ruler`.
X28 will not open that answer until its RULES.md is committed.

## Why we ask
On HAMMER (the MoGe benchmark copy: 775 photos, 1856x832, one camera file, scenes 2, 3, 4, 5, 8, 9, 10), every depth model we ran is +.17 to +.26 ln too far when given the true camera. We need to know whether the benchmark's ground-truth depth itself can carry a metric scale error, globally or only on the hand-placed tables and background. The makers' own sensor-vs-GT tables are the cheapest independent check. Nobody has copied them yet (D149).

## Sources
- arXiv 2205.04565: main text AND supplementary material.
- arXiv 2303.14840: main text AND supplementary material.
- (We think both are the HAMMER makers' papers; please give each one's exact title, authors and venue, since we did not check them.)
- If either paper points to a project page, GitHub README or dataset card for the release layout (question ii, iii), that page too.

Please quote VERBATIM, with page, section, table and figure numbers. Where something is not stated, write "not stated" rather than inferring it.

## (i) Sensor depth against the rendered GT
For EVERY table or figure in which a sensor's depth (I-ToF, D-ToF, active stereo, passive stereo, or any other) is compared with the rendered ground truth:
1. Copy the table in full (all rows and columns), with its caption.
2. For each reported number say:
   - the metric (signed bias / mean error, MAE, RMSE, AbsRel, delta thresholds, other) and its unit (mm, m, %, none);
   - whether it was computed BEFORE or AFTER any per-frame (or per-sequence) scale and/or shift alignment of the sensor depth to the GT, quoting the sentence that says so; if unstated, say "not stated";
   - the region it covers: objects only, table/background only, whole frame, or a named class (e.g. transparent, specular, diffuse);
   - the distance range of the frames (min/max or typical metres), if stated.
3. Whether the sign of any error is reported (sensor nearer or farther than GT), and quote it.
4. Was any sensor's depth used to fit, place, align or refine the meshes or the scene (objects, tables, large objects, background), or to calibrate the camera poses? Name the sensor and quote the sentence. A sensor used in that way is not independent of the GT, so this matters.

## (ii) Which camera, and the scene mapping
1. Which physical camera / sensor produces the RGB and the rendered depth at 1856x832 (or what resolution the makers' release gives; quote it)? Is the benchmark's 1856x832 the polarisation camera, the RGB of a D-ToF/I-ToF unit, or something else?
2. How do the makers' scenes and recordings (sequences, trajectories) map to the benchmark copy's 7 scenes named scene2, scene3, scene4, scene5, scene8, scene9, scene10, with 29 recordings in total? Give the makers' scene list (names, count, number of trajectories each) and anything that ties them to these numbers.
3. How many distinct physical table set-ups or backgrounds are there, and are any shared between scenes?

## (iii) What the release contains, sizes, URLs and licence
For each item below, say whether the public release includes it, and give per-scene (or per-recording) file sizes, the download URL(s), the file format, and the licence or access terms (open direct download, or click-through / registration / request form / login):
1. Per-frame robot (end-effector) or camera poses, in METRES (quote the unit statement), and the hand-eye calibration that maps them to the camera.
2. Raw sensor depth (I-ToF, D-ToF, active stereo) registered or registrable to the benchmark camera, with the extrinsics and intrinsics needed to do so.
3. The object meshes and the table / background meshes, and the object masks (per frame).
4. Any "empty table" frames (the same robot pose without objects), if mentioned.

## What we will do with it (so you know what matters most)
- Only UNALIGNED errors can tell us about scale: an aligned error cannot see a scale error, by construction. So the before/after-alignment statement in (i)2 is the most important single fact.
- Table/background or whole-frame errors matter more than object-only errors.
- Sizes and licence terms in (iii) decide whether a small, byte-capped fetch (at most 4 GB, team lead's written OK) is possible. Please do not download anything yourself.

## Not wanted
No re-interpretation of our results, and no search beyond these two papers, their supplements and the makers' own release pages.
