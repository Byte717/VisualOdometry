# X28 step 1b rules: does HAMMER's hand-placed table meet the robot-placed objects where the photo shows they meet? (idea X28-I2)

**Version 2**, 2026-12-25 about 00:30 EST. Version 1 was written at about 00:05 EST. Both were written by the X28 session, and both versions came before step 1 was run and before any HAMMER photo or truth was opened for this step.
- **Approval.** The team lead approved this as X28's step 1b (message of 2026-12-24 about 23:58 EST): "Run it right after your step 1, in your session, before any step-2 download request … as its own frozen rules file RULES_I2.md with your gates and marks, then commit."
- **Labels.** [E]: HAMMER is exposed. Frame W: whole photo. Places: scenes.
- `RULES.md` governs everything not said here.

## 1. Question and why
- **Question.** HAMMER has 371 photos with objects that have an empty-table ("naked") twin from the same robot pose. In those photos, does the object-table contact line of the rendered truth match the photo's? The tolerance is a raise h of the table in the truth that moves table pixels by at most .02 ln.
- **Why this test.**
  - The makers placed the objects with a robot arm. The tables, large objects and background were fitted to a hand scan and moved "until they looked right" (D149). A misplaced table is the most plausible truth fault, and the one X28 can otherwise see only with a download.
  - A check on the truth alone cannot see a table placed too near. In a rendered (z-buffered) truth, the raised table hides the sunk bottoms of the objects, so the lowest visible object point always sits on the table. Only the photo shows the true contact.
- **Sign.** Raise the truth's table by h, towards the camera along its normal:
  - Every table pixel is then too near by Δln = −ln(1 − h/d⊥), where d⊥ is the camera's distance from the table plane.
  - A model's e on those pixels rises by Δln. That is the direction of HAMMER's "too far".
  - In the truth, each object loses its lowest h, so the truth's contact line sits higher than the photo's.
- **Size** (at f ≈ 1,320 px, .6 m and 45° elevation; a reviewer's estimate): 1 cm of raise ≈ 15.6 px at the contact ≈ .024 ln on table pixels. So .02 ln ≈ .85 cm (13 px), .08 ln ≈ 3.4 cm, and scene5's +.41 would need about 17 cm.
- **One-sided.** A table placed too far (objects floating in the truth) reads h ≈ 0, because the objects' own bottoms are then visible in the truth. That is the opposite sign to HAMMER's offset.

## 2. Inputs
- HAMMER's whole photos and truth, read exactly as `step1_zmed.py` reads them: the pinned MoGe loader `_load_instance`, truth = depth where `depth_mask` and finite, else 0, and `require_saved` (DEPTH_GUARD). The photo list is `code/x22/list.json`.
- **Twin pairs:** every with-objects photo `sceneX_trajY_Z/NNNNNN` whose `sceneX_trajY_naked_Z/NNNNNN` is in the list. There are 371 pairs in 6 scenes; scene4 has none.
- **Carrying scenes:** the two that step 1 names (`step1.out.txt`, line "OFFSET-CARRYING SCENES"). They are passed to the program as arguments. Expected, not blind: scene5 and scene10.

## 3. Method (code: `code/step1b_contact.py`, function `measure`; version-2 changes from the reviews are marked "v2")
**Twin gate, per pair.** A pair that fails is not usable.
- Objects: pixels where the with-objects truth is at least 1 mm nearer than the naked truth.
- Truth: outside those objects dilated by 10 px, the median |ln(z_with/z_naked)| must be at most .002 (the same table placement in both renders).
- Photo: the translation between the two photos, found by ECC, must be at most .5 px. It is measured on pixels away from the objects by 40 px and where the twins' brightness differs by less than 15 grey levels, so that shadows are left out. At least 1,000 such pixels are needed.
- By-product (a description): the spread of the truth ratio, which measures hand-placement repeatability between the twin recordings.

**Table plane** (v2: vectorised, then refit).
- RANSAC on the naked truth: 2,000 triples (seed 7), scored on 10,000 sampled valid pixels, inliers within 2 mm. Then a least-squares refit on the inliers.
- The plane must hold at least 30% of the sample, or the pair reads "no table plane".
- Table pixels: pixels within 2 mm of the plane.

**Photo colour.**
- D = the difference in rg chromaticity between the twin photos, after subtracting the twins' global colour offset (the median over the alignment pixels; v2, white balance).
- The table's own level and noise are the median and the 95th percentile of D on those pixels (v2).
- "Undecided" pixels are not object: those much darker than the empty table (sum of RGB below half the naked twin's) or near black (v2: shadows and dark pixels, whose chromaticity is noise).

**Objects.**
- Connected parts of the object pixels, after a 1-px opening.
- Kept only if they are at least 300 px, at most 5% of the image (v2: large things are hand-placed and could imitate a raised table), and coloured clearly above the table's noise: median D at least max(.02, 4 x the table's 95th percentile) (v2).
- In the photo, a pixel is object if D lies above the midpoint between the table's level and the object's median D, and it is not undecided (v2).

**Bottom contacts.** Boundary pixels of an object that meet all of these:
- The neighbour 2 px "down" is an empty-table pixel in the naked truth.
- The truth point at the pixel lies within 5 mm of the table plane (v2: drops rounded limbs, handles and lips, which are not contacts).
- The truth object continues for 5 px inward (v2: drops pseudo-contacts).
- "Down" is the image direction of −n at that pixel's table point, where n is the table normal pointing to the camera. px per cm = the image length of 1 cm along n there; a pixel with less than 1 px/cm is skipped.

**Photo contact.**
- Walk from 5 px inside the truth's edge outward along "down", up to 12 cm x px per cm, and stop at the image edge (v2: the reach is in cm, so it does not depend on range).
- The photo's edge lies before the first run of 3 non-object pixels that follows the first object pixel. The offset is edge to edge: the first table pixel − 1 px (v2: removes a half-pixel bias).
- A walk with no object pixel just inside is skipped. A walk with no table run within reach is "censored": it counts as h = 12 cm, a lower bound (v2: it used to be dropped silently).

**Top-edge reference** (v2, for misregistration).
- Boundary pixels whose neighbour 2 px "up" is not object, and whose truth point is at least 1.5 cm above the plane, form the top edge.
- Their photo offset is walked outward along "up", up to 3 cm.
- A misregistration (or a focal error) moves top and bottom edges alike, but a raise does not move the top edge. So h = (bottom offset + top offset) / (px per cm), with the top offset as its median over the object.
- An object with fewer than 5 top-edge pixels gets no correction, and that is printed.

**Per object.**
- h = the median over its bottom contacts, in cm. Positive means the truth's table is raised. An object with fewer than 10 bottom contacts is skipped.
- An object with more than 20% censored contacts is "beyond reach" (printed).
- Also per object: h on the left and right halves (split at its median x) and above and below the principal row (v2: a radial focal error has opposite signs there), its contrast, and its hue (the angle of its mean rg chromaticity).

**Per photo:** h_photo = the median over its objects, and Δln = −ln(1 − h_photo/d⊥).

**Per scene.**
- The median of Δln over usable pairs.
- Interval: a block bootstrap, blocks of 5 consecutive photos within each path (frame number // 50), 10,000 draws, seed 28101, percentile 2.5 and 97.5.
- The interval covers the photos of the scene's own objects. It is conditional on those objects, not a sample of objects (v2).
- Halves, each converted to Δln at the scene's median d⊥: left and right, the two hue halves (split at the scene's median hue), and above and below the principal row. Two halves agree if they differ by at most 30% of the larger.

## 4. Marks (step 1b)
- **RAISED:** in both carrying scenes, the interval's lower end is at least .03, and both the left/right halves and the two hue halves agree.
- **AGREES:** in at least 5 of the 6 twin scenes, including both carrying scenes, the interval lies inside [−.02, +.02] AND the left, right and two hue halves each lie inside [−.02, +.02] (v2: AGREES needs the same consistency as RAISED).
- **CANNOT SAY:** anything else. It is also CANNOT SAY if either carrying scene, or 3 or more scenes, have fewer than 20 usable objects or fewer than 10 blocks (v2).
- A reading is the mark only if the positive control passes (5); otherwise the mark is VOID.

## 5. Controls
- **Positive (must pass, or the mark is VOID; v2: stratified and counted).**
  - The plants are drawn among the usable pairs after the unplanted pass, seed 28102:
    - 40 plants of 1 cm and 40 of 4 cm in each carrying scene;
    - 40 of each size in the other scenes together.
    - That is 240 plants in all.
  - Each plant re-renders both twins' truth with the table plane moved h towards the camera, by exact ray-plane intersection (`raise_plane`):
    - empty-table pixels get the moved plane;
    - object pixels behind the moved plane become plane (buried);
    - other pixels are unchanged.
  - Recovered raise = h measured on the planted truth − h measured on the unplanted truth of the same pair.
  - It must lie within ±30% of the plant in at least 80% of the plants, for each size: in each carrying scene (at least 40 plants) and over all scenes (at least 80). A plant without a reading (for example, every object buried) counts as a miss.
  - It can fail through reach, burying, rounded silhouettes and pixel quantisation on the truth side.
  - **It cannot see a bias on the photo side** (shadow colour, colour bleeding, the threshold, white balance, registration), because such a bias cancels in planted − unplanted (v2, review point). Those are handled by:
    - the colour offset, the noise-scaled thresholds and the undecided pixels;
    - the top-edge reference;
    - the halves (left/right, hue, above/below the principal row);
    - the made-up tests below.
- **Mechanics (cannot fail for correct code).** `raise_plane` with h = 0 returns the truth unchanged on table pixels.
- **Tests before the run, made-up data only** (`code/test_step1b.py`, iLab). A rendered tabletop with coloured boxes, face shading and contact shadows.
  - Readings: a truth raised 0, 1 and 3 cm reads within ±.3 cm (it reads +.18, +1.06 and +2.92). 1 cm and 4 cm plants come back within 30%.
  - Cases from the reviews, all passing:
    - close range (d⊥ .30 m, a truth raised 1.3 cm, 4 cm plant: +1.27 cm, plants +.94 and +3.45);
    - far (d⊥ .90 m);
    - a dark contact shadow x .2 (+.18, unchanged);
    - faint objects with dark shadows (dropped as faint, no false reading);
    - a 4% white-balance difference between the twins (+.18);
    - a truth shifted down by 2 rows (+.18, corrected by the top edge).
  - The summary's marks, the stratified control and its failure are checked on made-up rows.
  - Known bias on the made-up scene: a truth at its true height reads +.18 cm (about +.003 ln at .6 m), from the 1 mm object threshold and edge sampling.

## 6. What it means (for the team lead)
- **RAISED:** HAMMER's per-scene offset carries a hand-placement truth error.
  - This supplies the second independent reference that X28's step 2b requires (RULES.md 3.2).
  - The share of the scene offset it explains is printed: Δln x the share of table pixels / c_j.
- **AGREES:** the table is not raised by more than about .02 ln in the carrying scenes. The "hand-placed table" branch closes without a download, and step 2 needs only the global reading (2a) or the copy check (C4).
- **CANNOT SAY or VOID:** nothing changes, and step 2 goes ahead as in RULES.md.

## 7. Limits (carried into RESULT.md)
- It sees only a table that is raised, not one that is lowered (one-sided, as in 1).
- It sees the table, not the background or the large objects. Objects over 5% of the image are left out.
- It assumes that each object's lower walls stand roughly upright. Rounded or overhanging bottoms are left out by the 5 mm rule. A sloped wall makes the contact move less than h, so h is underestimated, toward AGREES.
- Shadows, colour bleeding and white balance are handled as in 3. A remaining photo-side bias is not seen by the plant control, only by the halves and the made-up tests.
- The top-edge reference assumes the photo's object is not dilated relative to the truth's; JPEG halves the chroma resolution.
- It reads the hand-placed table in the twin scenes only, not scene4.
- 6 scenes, exposed: [E].

## 8. Budget and run
- iLab CPU, 4 processes under `nice -n 15`, with BLAS and OpenCV threads at 1. Estimate: 371 pairs + 240 plants at about 3-6 s each, so 10-20 min. At most .5 h (the brief's step-1 hour is shared with step 1). No GPU, no download.
- One run, after `step1.out.txt` exists and before step 1's marks are reported to the lead, with the carrying scenes named there. A repeat happens only for a program error and is recorded.
- Outputs, in this folder:
  - `step1b.out.txt`, with the input hashes and the commit;
  - `step1b_pairs.jsonl`;
  - `step1b_plants.jsonl`.
- Blind recount: a fresh agent recomputes the marks from the two jsonl files and these rules, without X28's code or output text.

## 9. Reviews
- **Version 1** had two fresh reviews (workflow wf_43b40c3c-9bd; a geometry lens and a code lens) and an adversarial checker. Version 2 takes in:
  - *Blockers.* The fixed 80-px walk turned large raises into readings near 0, and the plants failed at close range. The made-up test's boxes were out of view; this was fixed before the review ended.
  - *Majors.*
    - Plants on unusable pairs were dropped silently, and the carrying scenes were never checked on their own.
    - Dark shadows and faint objects biased toward RAISED.
    - White balance and registration were unseen by the control.
    - AGREES had no consistency check, and the object floor was trivial.
    - Rounded limbs and handles passed as contacts.
    - Large hand-placed objects could imitate a raised table.
    - The cost estimate was too optimistic.
  - *Minors:* a half-pixel edge bias and the 1 mm threshold bias (the latter stated in 5).
- The minors not taken are listed in the review file; none changes a mark.
- Per the team's token rule (RULES §10, 2026-12-25), version 2 gets no further review round. Its tests cover every review case.

## 10. Forecast (not blind: X22's per-scene means are known)
- AGREES 40%, CANNOT SAY 35%, RAISED 7%, VOID 18% (more plants and a stricter control).
