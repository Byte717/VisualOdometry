# Ideas from X28 (HAMMER ruler). Lens: sensor physics and truth error

## Cycle 1: 2026-12-24 23:53 EST
How these were made: four sub-agents, one sub-angle each (near range; ToF and stereo truths; mesh-rendered truths; transparent and reflective surfaces), produced 13 candidates. One adversarial filter then killed 10 and tightened the 3 below. No agent opened the X28 step-0 answer, and nothing here was computed. The kill list is at the end.

### X28-I1. A tape-measured ruler at HAMMER's field of view: is "too far with the true camera" the models' own? (Pumpire-6k, already on ilab3)
- **Question:** on Pumpire-6k, is the length between the two sticker centres of each set-up at least .10 ln too long when the five X22 models get the true D435 camera, at a camera range of 1.2 m or less?
  - The truth is one tape-measured length per set-up, 22.0 to 148.9 cm, which no depth maker's pipeline touches.
  - The camera is 1280x720, fx 905.47, a horizontal field of view of 70.5°; HAMMER's is 70.1°.
- **Why new:**
  - HAMMER is our protocol's only near-range evidence: one rendered-mesh pipeline and 7 places, and X28 tests its ruler, not the models.
  - The older close-range cases use other protocols: TransCG has 12 frames and T-LESS 20 frames at 256 px (PMCN H62); Booster's 12.9% is a retrained model; Middlebury probably has a unit fault (E29).
  - No open laser or scanner set at 0.1-3 m has 70 or more places (DATASET_CANDIDATES l.12).
  - Pumpire is free and already fetched (527.6 MB, sha256-checked, `ilab3 fresh_test/pumpire6k`). Its own paper uses the lens only to unproject depth predicted without it (Table 9, arXiv 2610.12423, read in X12 lit_E01.md l.51); no run with the camera given exists.
  - Physics: with the camera given, a model's scale error s multiplies every length by s. So ln(L_pred/L_tape) reads the size error directly: about +.2 if HAMMER's excess is the models', about 0 if it is HAMMER's truth.
- **Decision it would change:** paper S8 ("we do not know why").
  - PASS: "too far at ≤1.2 m on a tape-measured set with the same field of view". HAMMER's whole-photo verdicts then read as model behaviour, and X28 step 2 drops in priority.
  - KILL: not seen on a tape-measured set. The excess then points to HAMMER's truth or content: flag the two verdicts that hang on HAMMER, and X28's download gains priority.
  - VO-Depth (via FOR_VO_DEPTH.md): is metric scale biased at manipulation range when the camera is known?
- **Cheapest decisive test.**
  - Step 0, iLab CPU, no model, frozen before any model runs:
    - From the D435 depth at the stickers: L_D435, the range z_s and |dz|/L.
    - Site clusters, assigned by an agent from thumbnails, blind to any model output. Drop the 24 set-ups the paper flags.
    - Gate: the near (z_s ≤ 1.2 m), lateral (|dz|/L ≤ .3) subset must have at least 25 set-ups from at least 4 clusters. Otherwise only an all-range mark is given.
  - Step 1, one GPU job (X22's runner, DEPTH_GUARD, whole 1280x720 photos):
    - 5 models, K and U, on frame 0 of 100 set-ups.
    - MoGe-2 also on frames 1-2 as repeats, and K with focal ×1.10 (C3).
    - Estimand: the cluster-equal mean of ln(L_pred/L_tape) with K on the near-lateral subset; 10,000 cluster redraws.
  - Marks (K), in at least 4 of 5 models:
    - PASS: mean ≥ +.10 and lower end > 0.
    - KILL: |mean| ≤ .05 and the interval inside [−.10, +.10].
    - Otherwise OPEN.
  - Controls, each of which can fail:
    - C1: D435 against the tape, median |ln| ≤ .03 per range band.
    - C2: a +.15 plant on the real cluster structure must read PASS in at least 160 of 200; a 0 plant must read KILL in at least 160 of 200, or KILL is "power-limited".
    - C3: focal ×1.10 moves MoGe-2's K lengths by +.06 to +.10.
    - C4: the runner reproduces X22's stored e on 20 HAMMER photos within .002.
  - ONLINE: does Pumpire's paper report signed, camera-unknown length errors by distance? What are the tape error and the method for sticker centres?
- **Cost:** about .1 GPU h, .5 iLab CPU h, 0 GB new, about 6 agent h. Needs:
  - the lead's GPU yes;
  - a ruling on Pumpire's group under D57 (an owner rule; the lead routes it): either register this as Pumpire's single scored fresh use, keeping [F] for the 85 set-ups never viewed, or move the set to diagnostic.
- **Odds:** PASS 35%, KILL 25%, OPEN or void 40%. EV: the only independent near-range truth at HAMMER's field of view; either mark rewrites S8, for about .1 GPU h.

### X28-I2. Does the hand-placed table meet the robot-placed objects where the photo shows they meet? (HAMMER contact lines, twin pairs, no download)
- **Question:** in HAMMER photos with objects that have an empty-table ("naked") twin from the same robot pose, does the object-table contact line of the rendered truth match the photo's? The tolerance is a table raise h that moves table pixels by at most .02 ln.
- **Why new:**
  - The tables, large objects and background were placed by hand "until they looked right" (D149). This is the most plausible truth-error mode.
  - X28 sees it only through the makers' tables, a pose or sensor download, D5 (which mixes in the models' response to the objects), or the relative-only fallback.
  - A truth-only contact check is blind to it: in a z-buffered render, a raised table hides the objects' sunk bottoms. Only the photo shows the true contact.
  - 371 of the 775 HAMMER photos are naked, with twins in 6 scenes, including scene5 (61 pairs) and scene10 (60 pairs).
  - Geometry, at f ≈ 1,320 px, r ≈ .6 m and 45° elevation: 1 cm of raise ≈ 15.6 px at the contact ≈ .024 ln on table pixels. .02 ln ≈ .85 cm (13 px); .08 ln ≈ 3.4 cm (52 px); scene5's +.41 would need about 17 cm.
- **Decision it would change:** X28 and paper S8.
  - RAISED in both offset scenes: the per-scene offset carries a hand-placement truth error. This also supplies the second independent reference that X28's step 2b requires.
  - AGREES: the hand-placed-table branch closes without any download.
- **Cheapest decisive test** (iLab CPU, frame W, [E]):
  - Per-pair gate: RGB shift ≤ .5 px on shared table pixels; the twins' truth on shared table and background has median |ln ratio| ≤ .002. The spread of that ratio is a free measure of hand-placement repeatability.
  - Method:
    - Object mask: ln z_naked − ln z_with ≥ .01, opaque objects only. Table plane: RANSAC on the naked truth.
    - Truth contact: mask boundary next to the table. Photo contact: the last chromaticity change along the table normal (±80 px); shadow-only changes are excluded.
    - h per object, then Δln on table pixels per photo, then the median per scene, with a recording-block bootstrap (10,000 draws).
  - Marks:
    - RAISED: lower end ≥ .03 in both offset scenes, and h agrees within 30% between the left and right halves and between at least 2 object colours.
    - AGREES: upper end of |Δln| ≤ .02 in at least 5 of the 6 twin scenes, including both offset scenes.
    - Otherwise CANNOT SAY, or if there are fewer than 20 usable contacts.
  - Controls, which must pass first:
    - Re-render the truth with the table raised by 1 cm and by 4 cm, by exact ray-plane intersection (object pixels behind the raised plane become plane). h must come back ±30% in at least 80% of 200 plants.
    - h = 0 must read |Δln| ≤ .01 in at least 80%.
  - Stated risk: shadows pull toward RAISED, so AGREES is conservative.
  - ONLINE: does the release give per-instance material labels? Is the lighting overhead?
- **Cost:** ≤ .5 iLab CPU h, 0 GPU, 0 GB, about 6 agent h. Nothing owner-only. It could run as an X28 amendment, committed before any reading, since step 1 already loads these maps.
- **Odds:** RAISED 8%, AGREES 50%, CANNOT SAY 42%. EV: for half a CPU hour and no download, it removes or confirms the most plausible HAMMER truth fault in exactly the two scenes that carry the offset.

### X28-I3. Axis or ray? One exponent γ for DIODE's stored truth from X15's turn pairs, with plane rows for HAMMER, ETH3D and iBims-1
- **Question:** does DIODE's scored truth, as the pinned MoGe loader delivers it, hold depth along the axis (γ = 0), range along the ray (γ = 1), or axis depth wrongly "converted" (γ = −1)? The model is stored = z_axis·(1+ρ²)^(γ/2).
- **Why new:**
  - This has been open since E28 (CK §4 #6; E28_trace l.57 "NOT SETTLED"). The plane code (research_reset/training/real_adapters.py:156) was never run on DIODE.
  - New here: under a pure turn the range does not change, so ln(stored_B/stored_A) = (1−γ)·ln(cos φ_B / cos φ_A).
    - The regressor comes from pixel positions and the measured lens alone (fx 1336, fy 1321).
    - X15's 607 usable pairs carry hundreds of laser matches each, so axis and ray are about 50 standard errors apart.
    - No plane segmentation is needed.
  - Read on both the raw PNG decode and the loader output: the loader converts to ray and back (E28_trace l.37), so a fault can be located.
- **Decision it would change:** the paper, the truth card, and X15's doubt table.
  - If ray: every DIODE e is biased by about −.037 ln (−.105 in the corners), about the size of the paper's constant (.0407). Re-read the K 5-model gain "on the edge", the constant fitted elsewhere (lost without DIODE), and Table 4's DIODE row.
  - If axis: drop the caveat.
  - HAMMER "miscoded" would be X28's global TOO NEAR branch.
- **Cheapest decisive test** (iLab CPU, [E]):
  - Per X15 pair: the GT at the matches (3x3 within 2%), a Theil-Sen slope b, and γ = 1 − b. A pair is dropped if its median residual exceeds .005 (parallax). Per scene: the median; a scene bootstrap of 10,000 draws.
  - Plane rows: γ by a 1-D search with a radial k1 nuisance.
  - Marks:
    - AXIS: median in [−.1, .1] and CI inside [−.2, .2].
    - RAY: median in [.9, 1.1] and CI inside [.8, 1.2].
    - MISCODED: median in [−1.1, −.9].
    - Otherwise UNCLEAR.
  - Controls:
    - Copies multiplied by (1+ρ²)^(±1/2) must move γ by ±1 (±.1) in at least 95% of pairs.
    - A planted k1 with γ = 0 must stay AXIS in at least 95%.
    - Documented blind spot: a global ×.9 leaves γ unchanged.
  - ONLINE: do DIODE's makers state whether depth.npy holds z or range? Did MoGe's builders convert DIODE depth?
- **Cost:** ≤ .5 iLab CPU h, 0 GPU, 0 GB, about 4 agent h. Needs the lead's ruling to open DIODE depth (the E28 / X12 SPEC 4 restriction). Nothing owner-only.
- **Odds:** DIODE ray 20%, axis 70%, unclear 10%; HAMMER miscoded 2%. EV: for half a CPU hour it settles an item open since E28, with a 1-in-5 chance of a .037 correction to every DIODE number.

### Killed by the filter (one line each)
- **Indoor range law predicting HAMMER's excess:** I1 dominates it. It extrapolates 1.4 ln units beyond its data, and NYUv2's slope is confounded by the Kinect (X21). X28's D1/D4 is a free pre-kill.
- **Truth-only contact gap:** blind to the sign that matters (z-buffer); I2 measures it against the photo.
- **Right angles in NYUv2 (Kinect disparity offset):** it is X21's question and cannot see gain; route it to X21 as an optional add-on.
- **KITTI/NYUv2 edge parallax:** this is CK §4 #11 and belongs to the scout; forward it as the design for #11, KITTI only.
- **ToF multipath and stereo triangulation for step 2b:** circular until the ONLINE magnitudes are known; a note to X28 if step 2b runs.
- **Axial-offset audit:** merged with edge parallax. On HAMMER it needs a ~22 cm offset, which X16 makes implausible.
- **Copy-fidelity spot check against the makers' originals:** this is X28's point C4 (with the lead). If taken up, the cheapest form is HAMMER-only by HTTP byte ranges (≤ 300 MB, the lead's written OK).
- **Glossy table as a mirror:** needs mirror-grade surfaces over half the frame; 33% unreadable.
- **Glass surface vs behind:** already X28 D5.
- **Through-glass laser truth on ETH3D/iBims-1:** caps itself below X15's resolvable gap.

---
**Team lead triage (2026-12-24 23:57 EST):**
- **X28-I3: APPROVED → new session X31** (local_acc60679, research_autonomy/experiments/X31_diode_axis_ray/; ≤0.5 CPU h; the E28/X12 SPEC 4 restriction on DIODE depth lifted for this convention check only).
- **X28-I2: APPROVED as X28 step 1b** (CPU, no download; rules amended before step 1 is read).
- **X28-I1: APPROVED conditional on X28 step 1** leaving model-vs-truth open. Ruling on D57: Pumpire's SINGLE scored fresh use is assigned to I1 ([F] kept for unviewed set-ups); the scout's tape-vs-D435 audit becomes I1's C1, not run separately. GPU ≈0.1 h (Slurm or an idle desktop).
- Kill list: accepted.
