# review_rules_I2_v1 (workflow wf_43b40c3c-9bd); agents' returns verbatim, made-up data only


## review code

I reviewed step1b_contact.py and test_step1b.py line by line against RULES_I2.md. I did not open any real photo, depth map or record. I ran the pure-numpy parts of measure, raise_plane, table_plane and summary on made-up tabletops at 1856x832, f about 1323. OpenCV is not installed on the Mac, so a small stand-in for cv2 returned zero shift for the ECC step. Scratch files are in /private/tmp/claude-501/s/906172175133/scratchpad/x28/i2/ (harness.py, check2.py, check3.py, check7.py, stub/cv2.py).

These parts are correct:
- rays() uses pixel centres (x+.5), consistent with the reprojection in measure and with X22's inside().
- table_plane's normal points to the camera and dp > 0 (made-up scene: dp .601, and .591 after a 1 cm raise).
- raise_plane moves the naked table pixels and the with-objects table pixels, buries object pixels behind the moved plane, and leaves the rest alone.
- The 'down' direction and the sign of h are right. A truth raised 0, 1 and 3 cm reads +.11, +1.05 and +2.98 cm. Plants of 1 cm come back as .88 to .97, and plants of 4 cm as about 3.73 to 3.77 when inside the window.
- The marks, the bootstrap blocks and the VOID rule in summary() follow the rules.
- The output is JSON-safe, and nothing crashes on pairs without objects, on components touching the border, or on scene4.

Two blockers:
- The made-up test cannot pass, because its boxes are outside the frame.
- The fixed 80-px search window turns raises of about .1 ln or more into readings near zero (the AGREES direction). It also makes the 4-cm plant fail at close range.

Three major points:
- Plants drawn onto unusable pairs are silently dropped.
- Dark, brightness-only contact shadows behind low-contrast objects bias the photo contact by up to +.03 ln. Neither the plant control nor the halves checks catch this.
- The run time is tight against the 30 min limit, because table_plane is called about 940 times at about 2.2 s each.


- **[B1] (blocker)** code/test_step1b.py l.13-17 (K, P0, BOXES) and render()
  - Issue: The made-up test has no visible object. Its table point P0=(0,.30,.55) projects to y=567 in a frame 416 rows tall. The three boxes project to rows 454-608, 454-580 and 617-717, all below the image. So the truth has no object pixel (M has 0 pixels), measure() returns 'no usable contact', and the first assert (l.48) fails. The pre-run validation that RULES_I2 §5 requires therefore cannot pass. The test also runs at half resolution (928x416, f 661), so every pixel constant (SEARCH 80, 10 px above, 2 px down, MIN_AREA 300, 10-px dilation) covers twice the physical size it covers on HAMMER's 1856x832 photos. That hides B2: a 3-cm truth plus a 4-cm plant passes at half resolution but reads -3.23 cm at full resolution.
  - Fix: Put the scene in view, for example P0=(0,0,.70), which puts the boxes at rows about 377-532 at full resolution. Render at 1856x832 with f about 1323. Add cases at close range (P0 z about .45-.50), with a truth raised by 4-6 cm, and with low-contrast objects that cast dark shadows (see M2). With these changes, my numpy version reads 0/1/3 cm as +.11/+1.05/+2.98 cm.

- **[B2] (blocker)** step1b_contact.py measure() l.102-110 (ts = arange(-10, SEARCH+1), SEARCH=80 px; 'if not run.any(): continue'; the 10-contact floor)
  - Issue: The walk is fixed at 80 px, but px per cm (ppc) is about 14.6 at Z .64 m and about 22-24 at .4-.5 m. A walk that finds no table run is silently dropped. The leftover pseudo-contacts (side-edge pixels whose 2-px neighbour falls outside the object because of perspective; 12-43 per object, above the floor of 10) then decide the reading, and they read about 0.
- Truth raised 4 cm at a table distance d⊥ of .354 m (true Δln .12): reads h +.07 cm, Δln +.002.
- Same scene, raised 5 cm: reads +.07 cm.
- d⊥ .495 m, raised 6 cm (Δln .13): reads -.55 cm.
So raises of about .1 ln or more are reported as near 0 (AGREES side) instead of missing. The 4-cm plant also fails wherever (truth raise + 4 cm) x ppc is more than about 78 px. At P0 z .50 with an exact truth it was recovered as -.01 cm. With a truth already raised 3 cm at P0 z .70 it was recovered as -3.23 cm. That is close range (Z under about .5 m at 45°, inside HAMMER's .39-.99 m), or any pair whose truth is already raised by more than about 1 cm. The control is therefore most likely to VOID exactly when a raise exists. The rules' own estimate that scene5 would need about 17 cm is far outside the window.
  - Fix: Set the window in cm, for example from -1 cm x ppc up to +10 cm x ppc, capped by the image.
- Record a walk with an object above but no table run as censored ('at or beyond the window'), not dropped. An object with mostly censored walks reports 'at least the window', which counts toward a raise.
- Reject pseudo-contacts: require the truth object to continue up the walk (C at t=-1..-5), and the boundary to run across the down direction.
- Also count objects visible in the photo but absent from the truth (fully buried) as evidence of a raise.
- Freeze these changes in RULES_I2 §3.

- **[M1] (major)** one() l.122-123 (r['plants']=[] then return when 'why' in r); summary() l.157-162
  - Issue: Plants drawn onto pairs that fail the plane gate, the twin gate or the contact step are never run and never counted. RULES_I2 §5 says that 200 plants are drawn from all twin pairs and that a plant without a reading is a miss.
- The denominator printed is only the plants that ran, so the 200 is not met and the shortfall is not reported.
- The sizes come from the plants that ran (sorted({...})). If every 4-cm plant lands on unusable pairs, only 1 cm is checked and ctl stays True.
- The jsonl does not record the planned plants for unusable pairs, so the blind recount cannot rebuild the control from step1b_pairs.jsonl and the rules.
  - Fix: Either draw the 200 plants (seed 28102) among usable pairs after the unplanted pass, and say so in the rules, or keep the draw and write every planned plant to the jsonl with got=None and why='pair not usable', counting it as a miss. Check sizes (1., 4.) explicitly with a minimum count each (for example 80), and print 'drawn / run / read' per size.

- **[M2] (major)** chroma() l.70-71 and measure() l.88 and l.105 (O = D > .5*cd); RULES_I2 §3 'Brightness-only changes ... do not count' and §5 'It can fail through ... shadow'
  - Issue: The rg chromaticity of dark pixels is dominated by noise. Low-contrast objects pass the .02 gate, and their threshold of .5*cd is only .01-.025.
- Test case: boxes with cd .03-.05, a 1.5 cm brightness-only contact shadow, per-channel noise sd 2-3, and a correct truth (h0=0).
- Shadow at x1 or x.6: reads +.11 cm.
- Shadow at x.35: reads +.26 cm.
- Shadow at x.2: reads +1.44 cm (sd 2) and +1.72 cm (sd 3), which is about +.03 ln at d⊥ .495 m, the RAISED threshold.

The plant cannot see this, because it is a difference and a constant photo-contact bias cancels (2-cm raise recovered as 1.42 and 1.79 cm). The left/right and hue checks cannot see it either, because a contact shadow is the same on both sides and for every hue. The same holds for chroma bleeding (colour reflected onto the table) and for a white-balance offset between the twin photos, which the code never corrects.
  - Fix: Mark pixels darker than a floor (for example R+G+B under half of the naked twin's value at that pixel, or an absolute floor) as undecided: they are neither object nor table, so they do not end the run and are not counted as object. Alternatively, scale D by its noise, which depends on brightness. Subtract the twins' global chroma offset (median of cA-cN over shared table pixels) before thresholding. Add a test with low-contrast objects and dark shadows that must read 0 ± .3 cm. For RAISED, also require the two contrast halves to agree, or require the carrying scenes to exceed the other twin scenes. Correct the two sentences in the rules.

- **[M3] (major)** table_plane() l.48-56; one() l.124 (second table_plane call); main() worker setup
  - Issue: table_plane runs 2,000 Python iterations over 96,512 points (1856x832/16) and takes 2.1-2.5 s per call on this Mac, almost all of measure()'s 2.3-2.9 s.
- Calls: 371 in measure, about 370 repeated in one() for usable pairs, and 200 in the plants, about 940 in all.
- That is about 2,000 s CPU here, or about 8-9 min on 4 processes for this function alone.
- iLab cores are probably 1.5-2.5 times slower. Add ECC at full resolution, 742 photo/PNG loads, and thread oversubscription (4 processes, each with multi-threaded BLAS and OpenCV, under nice 15).
- Estimated total: 15-30 min. That is not well under 30 min, and the .5 h is shared with step 1.
  - Fix: Return tab from measure() and drop the second call in one(). Score the RANSAC hypotheses in chunks (P @ N.T over 250 normals at a time: 0.48 s for all 2,000 here, against 1.18 s for the looped scoring alone), or score on a fixed 10K-point subset and refit by least squares on the inliers (this also fixes m8). In init(), set OMP/OPENBLAS/MKL_NUM_THREADS=1 and cv2.setNumThreads(1). Print the elapsed time every 50 pairs.

- **[m1] (minor)** measure() l.109 (tstar = ts[...] - .5) and l.81 (CONTACT_MM)
  - Issue: The truth contact sits at t=0, the centre of the last object pixel, but the photo contact is an edge at (first table pixel - .5). That puts in a +.5 px offset. The 1-mm object threshold also drops about .8 mm of wall at 45°. A correct truth therefore reads +.11 cm at full resolution (about +.002 ln), always in the RAISED direction.
  - Fix: Use tstar = ts[i0+j] - 1, which compares last object pixels, and/or state and subtract the known bias. Small next to .02/.03, but it adds to M2.

- **[m2] (minor)** measure() l.117 (dln = -log(1 - h/dp))
  - Issue: dp is the distance of the truth's plane, which is the raised one. The model's e then rises by ln(dp_true/dp_truth) = ln(1 + h/dp), not -ln(1 - h/dp). At 4 cm and dp .455: .0887 against .0843, 5% too high; at the .02-.03 thresholds, 2-3% too high.
  - Fix: dln = np.log1p(h/dp). Say in RULES_I2 §1 which plane d⊥ refers to.

- **[m3] (minor)** measure() l.101 ('C[yb, xb] or not tab[yb, xb]')
  - Issue: Only the object's own part C is excluded. A pixel of another object in M counts as empty table: one dropped for being under 300 px or below the contrast gate, or removed by the opening. Objects that overlap in the image merge into one component under 8-connectivity, so the main occlusion case is already safe. But merged components mix the colours of several objects into one hue value, which blurs the hue split.
  - Fix: Require ~M[yb, xb] & tab[yb, xb], and stop or skip a walk that enters M outside C at t>0. Record each object's area and centroid in the jsonl.

- **[m4] (minor)** measure() l.81-83 (twin truth gate)
  - Issue: If the with-objects truth's table is 1 mm or more nearer than the naked one, those pixels count as 'objects' (M) and are left out of the gap. So the gate cannot see that case, although the rules say it 'means the same table placement in both renders'. In practice this mostly loses contacts rather than biasing them.
  - Fix: Also fit the plane on dA's table pixels and require |dp_A - dp_N| ≤ 1 mm and a small angle between the normals. Alternatively, compute the gap on tab pixels outside a dilated mask of objects at least 5 mm above the table.

- **[m5] (minor)** RULES_I2 §5 Mechanics; raise_plane(); test l.53
  - Issue: The mechanics check (h=0 leaves the truth unchanged) never runs on real pairs. Also, h=0 does not leave the truth unchanged: table pixels are replaced by the fitted plane, which can differ by up to PLANE_MM/|n·r̂| (about 2.8 mm at 45°). The test's atol of 2e-3 passes only because the made-up table is exactly flat, and could fail on a scanned table with correct code.
  - Fix: Run the h=0 check in one() for each usable pair, with the tolerance PLANE_MM/|n·r̂| plus a small float margin, and print the count. Or reword the rule.

- **[m6] (minor)** one()/summary() against RULES_I2 §6 and §3 by-product
  - Issue: Two outputs the rules ask for are missing. First, the share of the scene offset that a raise explains ('Δln x share of table pixels / c_j'): no table-pixel share is stored and c_j is not an input. Second, the twin-truth spread is printed only as a global median, not per scene.
  - Fix: Store tab.mean() over valid pixels in each pair row. Take c_j for the carrying scenes as arguments, or let the recount compute them, and print both values.

- **[m7] (minor)** main() l.168-172
  - Issue: Inputs are not checked.
- The program does not assert 371 pairs in 6 scenes.
- The carrying scenes are not checked against the twin scenes or for being distinct. Naming scene4, or a typo, silently gives CANNOT SAY with an empty 'few' list in the message.
- No exception is caught per pair: one bad photo (BadDepth, or a NaN direction when r·n = 0 making int(round(nan)) fail) ends the single run without a summary.
- moge/utils/io.py, which holds read_depth, is not hashed, unlike step1_zmed.
- No per-photo input hashes are recorded.
  - Fix: Assert len(A)==371 and the 6 scenes, and that c1 != c2 and both are twin scenes. Wrap one() in try/except and record why='error: ...'. Hash io.py. Optionally store sha_depth and sha_image per pair.

- **[m8] (minor)** table_plane() l.47-56
  - Issue: The plane is the best triple's plane, never refit on its inliers. On a scanned table with about 1 mm of roughness, the triple plane can tilt by about 2 mm across the table, so tab loses coverage at the far side. The docstring says 'every 4th valid pixel' while the code and rules say every 16th. With width 1856 = 16 x 116, every 16th valid pixel samples fixed columns.
  - Fix: Refit by least squares on all inliers (one SVD), then build tab from the refit plane. Fix the docstring.

- **[m9] (minor)** summary() l.134-149
  - Issue: Three statistical details:
- One bootstrap generator is shared by the scenes in numeric order. A blind recount that seeds each scene separately gets different (though close) limits, and the rules do not say which.
- The hue median split ignores the wrap-around at ±180°.
- The floor of '20 usable objects' counts object appearances across photos, which are the same few physical objects. Duplicate plants (same pair and size, about 25 expected among 200) give identical results and are counted as independent.
  - Fix: State the generator scheme in the rules, or use default_rng([28101, scene number]). Split hue on the circle, around the circular mean. Count distinct physical objects (or report them), and run each duplicate plant once with a weight, or draw without duplicates.

- **[m10] (minor)** measure() l.89-92; l.82
  - Issue: Performance and shape details: `lab == c` and `C.sum()` run over the full 1.5 MP image for every label, so many speckle components would cost seconds. The 10-iteration dilation with the default cross gives a diamond of L1 radius 10, not a 10-px disk. Objects whose contact lies within the walk length of the bottom edge are skipped entirely (ok.all()), which biases which objects are sampled.
  - Fix: Use ndimage.find_objects and bincount for areas and per-label crops. Use a disk structuring element or say 'L1' in the rules. Cut the walk short at the border instead of skipping it.

- **[m11] (minor)** test_step1b.py l.54-61
  - Issue: The summary tests cover AGREES, RAISED and VOID only. They do not cover CANNOT SAY from too few objects (a carrying scene or 3 or more scenes), a missing carrying scene, plants dropped on unusable pairs, or a missing plant size.
  - Fix: Add made-up rows for each of these paths, with the expected marks.

## review geometry

Geometry and physics review of X28 step 1b (RULES_I2.md, step1b_contact.py as re-read after the 00:08 edit, test_step1b.py). I opened no HAMMER photo, depth or record. The only data file I touched was code/x22/list.json, for pair counts and frame spacing: 371 pairs, 14 paths, a 10-frame grid, about 13 blocks of 5 per scene.

I ran the pure-numpy parts, and measure() itself through a two-call cv2 stub on parameterised synthetic tabletops. Scripts are in /private/tmp/claude-501/s/906172175133/scratchpad/x28/i2/geo/ (geom.py, sim.py, run1.py, run2.py, run3.py).

**What holds**
- **Sign.** A raised truth table puts the truth contact higher, gives a positive h, makes table pixels too near, and so models read too far. Synthetic truth raised 0.5, 1.0 and 1.3 cm read +0.63, +1.15 and +1.34 cm.
- **Δln per table pixel.** For a plane moved along n, Δln is exactly the same on every table pixel: .024098 everywhere for 1 cm at d⊥ .42 m, at 30°, 45° and 70°. One correction: the code puts the truth plane's distance into a formula meant for the true distance (m2).
- **'Down' at the front-bottom contact.** It is right for upright walls: the walk follows the image of the 3D vertical line through the true contact.
- **Back and side contours.** Back contours are excluded by the 2-px rule. Side and limb contours, handles, lips and rounded heels are not real contacts and read about 0 (M5).

**Biases, with numbers**
- **1 mm object mask.** It puts the truth contact 1 mm × sin e (0.3 to 1 mm) above the true base. That is about 1.1 px at 45° and .6 m, and about +1 mm / range in ln (+.001 to +.0026).
- **Half-pixel convention.** It adds 0.5 px more, so the two together give about +.002 to +.004 ln. Synthetic reads were +0.09 cm at true 0 (+.0015 ln) and +0.11 cm at full resolution, d⊥ .30 m (+.0038 ln).
- **Photo-side biases.** Achromatic bottom bands pull h down (−0.27 cm in synthetic). Registration error moves it ±δ/ppc, and a 2% focal error alone gives about ±.01 ln. Weakly coloured objects with a white-balance change between twins pull it up (+1.99 cm from a true 0).
- **The positive control does not cancel these, it shares them.** It moves only the truth, so every photo-side bias drops out of planted minus unplanted and the control cannot see it.

**Control and reach**
- **Blocker: the walk length is fixed at 80 px.** At f ≈ 1,320 px and 45°, that limits the readable raise to h/d⊥ ≈ .116 (.123 ln) at any distance. The 4 cm plant therefore fails wherever d⊥ < 34 cm + 8.6 × h0 (in cm).
  - At d⊥ .30 m in synthetic, the plant recovered 0.52 cm at true 0 and 0.27 cm at a true 1.3 cm.
  - In the RAISED world, the mark is therefore likely VOID. The 12% VOID forecast is too low.
  - A real 4.5 cm raise read as 1.03 cm, and 6 cm as 1.65 cm.

**Are the marks reachable?**
- **AGREES:** reachable, probably too easily.
  - Its window has no protection against biases toward zero or below.
  - The block bootstrap resamples views of the same few physical objects.
  - The floor of 20 objects counts object-instances, which about 60 pairs times a few objects meet trivially.
- **RAISED:** reachable in practice only after the walk-length fix. Its left/right and hue checks do not cover the symmetric biases above: registration, white balance and threshold.

**Smaller defects (minor points)**
- **Overlapping objects:** the 2-px contact test does not check the with-objects truth, so a separate object 2 px below can pass as table and be read as a contact.
- **Plant baseline:** it is the raw truth rather than the h = 0 re-render.
- **Plane choice:** nothing stops a wall from being taken as the table plane.
- **Twin gate:** it can exclude its own pixels and pass on the background alone.
- **Wording:** the §7 sloped-wall text has the inward-lean direction wrong, and AGREES should be named NOT RAISED.
- **Test:** it runs at a pixel scale where the 80 px limit never binds.


- **[B1] (blocker)** step1b_contact.py SEARCH=80 (l.15, l.103-109); RULES_I2 §5 positive control (1 and 4 cm plants), §9 forecast
  - Issue: The walk length is fixed in pixels. ppc = f·.01·cos e / Z, so the readable raise is h/d⊥ ≤ (80−3.5)/(f·sin e·cos e). At the rules' f ≈ 1,320 px that is .116 (.123 ln) at 45° and .134 at 30° or 60°, the same at every distance. A 4 cm plant on top of a true raise h0 is read only if d⊥ ≥ (4 + h0)/.116 cm: 34 cm at h0 = 0, and 46 cm at h0 = 1.3 cm (the RAISED floor, .03 ln at d⊥ .42). So in the world where RAISED is true, most 4 cm plants miss and the mark goes VOID. Synthetic check (full resolution, f 1320, d⊥ .30 m, 45°, ppc ≈ 22): the 4 cm plant recovered +0.52 cm at h0 = 0 and +0.27 cm at h0 = 1.3 cm (misses); the 1 cm plants passed. Real raises past the reach do not give 'no reading'. They give understated readings from a biased leftover subset of contacts: a true 4.5 cm read +1.03 cm (35 contacts left of about 600), and 6 cm read +1.65 cm. The 12% VOID forecast and the reachability of RAISED both rest on this.
  - Fix: Set the walk length in cm, not pixels: t up to ceil(H_MAX·ppc), with H_MAX ≥ largest plant + plausible h0 + margin (for example 12 cm, or .25·d⊥). Truncate the walk at the image edge instead of dropping the contact. Per object, print the share of contacts with no table run within reach, and treat an object with more than 20% such contacts as beyond reach, not as a reading. Alternatively define the plants in ln (for example .03 and .08) so they are comparable across distances. Add a full-resolution test with d⊥ .30 m, h0 = 1.3 cm and a 4 cm plant. Re-forecast VOID.

- **[M1] (major)** RULES_I2 §5 ('It can fail through the contour, shadow or twin-alignment steps'); one() l.122-128
  - Issue: The plant moves only the truth. Every photo-side bias at or below the photo contact therefore drops out of planted − unplanted: shadow chroma, colour bleeding, achromatic bottom bands, the chroma threshold, white balance, and photo-truth registration. The twin gate and ECC give the same result in both runs. Synthetic: a box with a 4 mm table-coloured bottom band read −0.27 cm at a true 0 and +0.79 cm at a true 1 cm. Yet its 1 cm plants recovered +1.06 and +0.87 cm, so the control passes. The control can only fail through truth-side geometry: walk reach, burying, rounded silhouettes, low-ppc quantisation, and object texture lying between the two truth contacts. It gives no protection for the absolute value of h that AGREES and RAISED read.
  - Fix: Correct §5's text. Add a photo-side zero reference. For example, measure the photo-minus-truth outward silhouette offset on outline parts that no raise up to H_MAX can move (the top silhouette, and side silhouettes above H_MAX). From the left and right edges get the photo dilation b; from the top edge the vertical registration. Then either gate on them (scene median within ±1 px) or correct the bottom reading: h·ppc = o_bottom + o_top − 2b.

- **[M2] (major)** measure() photo contact vs truth contact (l.96-111); RULES_I2 §3, §4 (RAISED checks only left/right and hue)
  - Issue: Any vertical misregistration δ between the rendered truth and the photo adds δ/ppc cm to h. Synthetic: ±2 rows changed the reading from +0.09 to +0.45 and −0.27 cm (ppc 5.5). X16 allows the true focal to be up to 2% longer than the file's. Since the truth was rendered with the file intrinsics, the photo is radially displaced by up to 2% of the radius: 6 px for a contact 300 px below cy, which is +0.4 cm at ppc 15, or +.01 ln. Contacts above cy get the opposite sign. A 0.2° hand-eye rotation error gives about 4.6 px. Neither the left/right split nor the hue split can see either error, and the control shares them (M1). This is half the AGREES window and a third of the RAISED floor.
  - Fix: Estimate registration per pair from the parts of each object's outline that a raise cannot move (see M1), and gate or subtract it. Add an upper/lower split of contacts at the principal point's row (y < cy vs y > cy) with the same 30% agreement rule. Apply it to RAISED and also to AGREES, where each half must be inside the window. Print X16's per-scene focal next to each scene's reading.

- **[M3] (major)** measure(): MIN_CONTRAST = .02, O = D > .5·cd (l.94-95, 106); RULES_I2 §3 Objects and Photo contact
  - Issue: The half-contrast threshold assumes D = 0 on the empty table. In practice the table's D is raised by JPEG chroma noise, noise in dark contact shadows, and any white-balance or exposure difference between the twin recordings. Synthetic objects with contrast .020-.041 (which pass MIN_CONTRAST) read +0.36 cm with a 2% white-balance difference and +1.99 cm with 4% (+.033 ln at d⊥ .6), from a true raise of 0. Even with no white-balance difference, one object moved from +0.27 to +0.45 cm. Saturated objects (contrast .27-.41) were unaffected. The bias is symmetric, so the left/right and hue checks can pass while RAISED reads falsely. The control shares it (M1).
  - Fix: Per pair, measure the table's D level, for example the median and 95th percentile of D on the `align` mask. Require cd ≥ max(.02, 4 × the 95th percentile). Put the object threshold at the midpoint between the table level and cd. Optionally remove a global chroma offset or 2×2 chroma map fitted on `align` before computing D. Treat pixels with very low R+G+B as unknown rather than as object. Print the table D level per scene.

- **[M4] (major)** summary() l.139-156; RULES_I2 §3 Per scene, §4 AGREES and the 20-object floor
  - Issue: (a) AGREES has no consistency checks. Downward biases make it easier to reach: achromatic bands (−0.27 cm in synthetic), rounded or overhanging objects (M5), walls that widen upward, and upward misregistration. (b) The 5-photo block bootstrap resamples views of the same few physical objects. In each scene, about 60 pairs on 2 paths (4 in scene2) give about 13 blocks, and every photo sees the same objects. Object-specific biases persist across the whole scene, so the intervals cover view noise only and will be narrow. (c) The floor of 20 'usable objects' counts object-instances: about 60 pairs × 2-5 objects, so it is met trivially and is no independence floor.
  - Fix: Require the hue-half, left/right and upper/lower agreement (each half inside [−.02, .02]) for AGREES as well. Count distinct objects, for example by hue clusters, and require at least 4 per carrying scene; or require at least 10 blocks with a reading. State that the interval is conditional on the scene's objects. Add the known bias budget (m1, M2) beside the window. Print per-object-group readings.

- **[M5] (major)** measure() contact test (l.98-102); RULES_I2 §7 (upright walls)
  - Issue: Several boundaries pass the contact test (2 px below is table) without being contacts: sphere and rounded-heel limbs, overhanging bodies (bowls, flared cups), handles, spouts and lips. They do not move with a raise until the raise exceeds their height above the table. For a sphere of radius R seen at elevation e, that height is R(1 − cos e): .29R at 45°. Synthetic spheres (R = 3 and 4 cm) read +0.09 cm at true raises of 0 and 1 cm and +0.26 at 2 cm, and their 1 cm plants recovered 0.00 and +0.17 cm. A photo whose median object is of this kind reads near 0 (toward AGREES). The control will catch it at the photo level only where such objects are the majority.
  - Fix: Keep a contact only if the with-objects truth's 3D point at the boundary pixel lies within a few mm of the fitted plane: height ≤ 1 mm·|n·r̂|/r̂_z + 1/ppc cm + about 1 mm. True contacts pass, because they sit on the truth table whether or not it is raised. Limbs, handles and lips are cm above the plane and drop out. Print per object the share of contacts removed by this filter.

- **[M6] (major)** RULES_I2 §1 and §3 Objects (object = 1 mm nearer than the naked truth); §7 limits
  - Issue: The makers hand-placed the tables, the large objects and the background. Any hand-placed large object present only in the with-objects recording enters M as an 'object'. If it is sunk into the truth table, it reads exactly like a raised table (its buried bottom puts the truth contact above the photo's). If it floats, it reads 0. Nothing separates robot-placed from hand-placed objects. A large object is also likely to dominate its hue half, so the hue check gives little protection.
  - Fix: Exclude components whose truth height or footprint exceeds a fixed bound written in the rules now (for example a footprint over 15 cm, or a share of image area). Or report the mark with and without the largest object per photo, and require RAISED to hold in the small-object stratum. List this in §7.

- **[M7] (major)** main() l.174-176, one() l.123-124, summary() l.158-164; RULES_I2 §5
  - Issue: The 200 plants are drawn over all 371 pairs and pooled across all 6 scenes. Plants that land on an unusable pair are silently dropped rather than counted as misses, so the denominator is below 100 per size and is not stated in the rules. The carrying scenes (about 2/6 of the plants, so about 15 per size per scene after losses) are never checked on their own. Yet they are the scenes RAISED and AGREES rest on, and they may differ in range (B1) and in object shapes (M5).
  - Fix: Stratify: at least 40 plants per size in each carrying scene, plus the rest. Require the 80% pass in each carrying scene separately. State that plants on unusable pairs are excluded, and print how many there were.

- **[m1] (minor)** measure() l.81 (CONTACT_MM) and l.110 (tstar = first table pixel − .5)
  - Issue: (a) The truth contact is the boundary pixel's centre (t = 0), but the photo contact is an edge (first table pixel − .5). An identical photo and truth therefore give tstar = +.5: a +0.5 px bias, worth .5/(f·sin e·cos e) ≈ +.0008 ln at 45°. (b) The 1 mm mask puts the truth contact s* = 1 mm·|n·r̂|/r̂_z above the base: 0.34-0.97 mm, about 1.1 px at 45° and .6 m, ≈ +1 mm/range in ln (+.0010 at .99 m to +.0026 at .39 m). Together they give +.002 to +.004 ln. Synthetic: +0.09 cm (+.0015 ln) at the test geometry and +0.11 cm (+.0038 ln) at d⊥ .30. The bias cancels in the control, so the control cannot show it.
  - Fix: Use tstar − .5, or place the truth edge at t = +.5. Subtract the known s* per contact, or lower CONTACT_MM to about .2 mm (the log-coded PNG resolves about .04 mm at .5 m). Print the residual. Tighten the test at h0 = 0 to ±.15 cm.

- **[m2] (minor)** measure() l.118: dln = −log(1 − h/dp); RULES_I2 §1 and §3
  - Issue: dp is the distance of the truth's (possibly raised) plane, which is d_true − h. The model error on table pixels is ln(d_true/dp) = ln(1 + h/dp). The code's −ln(1 − h/dp) overstates it by about (h/dp)²: +.0006 at 1 cm and dp .41, +.003 at 2 cm and dp .3, +.01 at 3 cm and dp .3. The plant's −ln(1 − h/dp) is correct, because there dp is the pre-plant plane.
  - Fix: In measure use dln = log1p(h_cm/100/dp), and in the rules say which d⊥ is meant.

- **[m3] (minor)** RULES_I2 §7 ('For a sloped wall, the contact moves less than h … underestimated')
  - Issue: The direction depends on the lean, for a wall at angle φ from horizontal seen at elevation e:
- Walls leaning inward (narrower at the top): the contact moves (1 + cot φ·tan e) × h·ppc along the walk, so h is overestimated (×1.36 at φ = 70°, e = 45°).
- Walls leaning outward (wider at the top): ×(1 − cot φ·tan e), an underestimate.
- Overhangs and rounded heels: no response at all below a threshold (M5).
The ±30% band lets the response factor lie anywhere in .7-1.3 without detection.
  - Fix: Correct the text. Print each object's h next to its truth height and width, and give the plants' recovered/planted ratio per scene.

- **[m4] (minor)** measure() l.102 (C[yb,xb] or not tab[yb,xb])
  - Issue: The 2-px 'down' test checks only the component C and the naked-truth table. After binary_opening, two touching objects (or a thin handle) can be split by a 1-2 px gap. Then 2 px below the back object lies the front object, which is table in the naked truth. The pixel is accepted as a contact, and the walk crosses the front object in the photo, giving a large positive t*.
  - Fix: Also require ~M[yb, xb] (empty table in both truths), and better, no M pixel anywhere along the first 2-3 px of the walk.

- **[m5] (minor)** one() l.125-127; raise_plane l.62-65; RULES_I2 §5 Mechanics
  - Issue: The plant baseline is the raw truth. raise_plane replaces the table inliers (up to ±2 mm from the RANSAC plane) with an exact plane, so if the table mesh is a noisy hand scan, planted − unplanted includes a flattening change of up to 2 mm (20% of a 1 cm plant). The h = 0 mechanics check runs only on the synthetic plane in the test, not on real pairs.
  - Fix: Use recovered = reading(raise_plane(h)) − reading(raise_plane(0)). Run raise_plane(0) on every planted pair, and print its reading minus the raw reading.

- **[m6] (minor)** table_plane() l.46-56; measure() l.79-80
  - Issue: The only plane gate is a share of at least 30% of samples. In low-elevation views a wall or background plane can win. Its contacts are then object/wall occlusion edges, which read about 0 (toward AGREES). The plant would also read 0, so the control catches this only in bulk. Step 2 has a 30° normal guard; step 1b does not.
  - Fix: Require most object pixels to lie on the camera side of the plane, and the normal to be within 30° of the scene's median normal. Otherwise return 'no table plane'.

- **[m7] (minor)** measure() l.81-83, 88 (GAP_TRUTH = .002)
  - Issue: .002 ln is about 1 mm at .5 m, the same size as the object threshold. If the twins' tables differ by ≥ about .7 mm along n, the whole table becomes 'object'. Those pixels are then removed from the gate's own pixel set (shared excludes the dilated M), so the gate can pass on the background alone. A uniform difference is mostly a loss of pairs (one giant low-contrast component is dropped). A tilted difference can merge objects with strips of table.
  - Fix: Compute the gap on naked-table inliers outside a mask built with a larger threshold (for example 5 mm). Also fit the plane on the with-objects truth's table pixels and require agreement with the naked plane: offset ≤ .3 mm, angle ≤ .1°.

- **[m8] (minor)** RULES_I2 §1 Size, §4 AGREES, §6, §7
  - Issue: (a) The test is one-sided. AGREES cannot see a lowered table, a camera offset along its axis (τ, which moves objects and table together), or a global truth scale; it says only 'not raised relative to the robot-placed objects'. (b) The method's reach is about .12 ln at 45° (B1), so the size line's '+.41 would need about 17 cm' is outside what it can read. (c) The share formula Δln × table share / c_j treats X22's per-photo median e as a mean; for a table share above .5 the median moves by up to the full Δln.
  - Fix: Rename AGREES to NOT RAISED. Add τ, the global scale and the reach to §7. Label the explained share as an approximation of a median, or give a bound (share-weighted value up to the full Δln).

- **[m9] (minor)** test_step1b.py
  - Issue: The test runs at half resolution (f 661, range .85 m, ppc ≈ 5.5 px/cm). The 4 cm plant is only 22 px there, so the 80 px limit never binds. There is no achromatic band, white-balance difference, misregistration, rounded object or overlap. The ±.3 cm tolerance at h0 = 0 would accept a .005 ln bias at d⊥ .6. The docstring of table_plane says every 4th pixel, while the code and rules use every 16th. The CANNOT SAY message says 'contacts' but counts objects.
  - Fix: Add cases: full resolution at d⊥ .30 with h0 = 1.3 cm and a 4 cm plant; low-contrast objects with a 3% white-balance difference (must give no reading or within ±.15 cm); a 2-row photo shift that must move the reading by 2/ppc (or be removed by the M2 correction); a sphere (must give no contact, after M5). Tighten the h0 = 0 tolerance. Fix the docstring and the message.

## verify (adversarial checker, finished after version 2 was written)
- [GB1] real: I checked this against the 00:08:31 code, loaded from its cached bytecode with a cv2 stub (the repo file was edited again at 00:23 during the review). The walk is a fixed 80 px and ppc = f·.01·cos e/Z, so the reach is h/d⊥ ≤ ~76.5/(f sin e cos e) = .116 at 45° for f 1320. I used the test's own renderer at full resolution (1856x832, f 1322.8). At d⊥ .30 a 4 cm plant gave +0.56 cm at h0 = 0 and +0.23 cm at h0 = 1.3 cm (both misses); the 1 cm plants passed. True raises of 4.5 and 6 cm read +0.81 cm (41 contacts) and +2.06 cm (14 contacts). At d⊥ .42, 5 cm read +0.83 cm (.023 ln against a true .127), and h0 = 2 cm plus a 4 cm plant gave −0.48 (miss). At d⊥ .60, h0 = 3 plus 4 cm gave no reading (miss). Beyond the reach, readings are understated, not missing.
- [CB2] real: This is the same defect as GB1, and I reproduced it with the old code at full resolution. Walks with no table run inside 80 px are dropped. The leftover side-edge contacts (staircase pixels on the slanted vertical edges) give understated readings: d⊥ .42 and 5 cm (.127 ln) read .023 ln; d⊥ .30 and 4.5 cm (.163) read .032; 6 cm (.223) read .090. The 4 cm plant fails at close range or on top of an existing raise. I did not reproduce the exact numbers (+.07 cm at d⊥ .354), and 'near 0' overstates some cases. The direction (toward AGREES or VOID) and the mechanism hold.
- [CB1] partly: The blocker part is not real for the test file I read (00:03:06). Its P0 is (0, 0, .6·√2), on the optical axis, not (0, .30, .55). The boxes project to rows 137-267 of 416 and are visible. Run with a cv2 stub (ECC = identity), the test passes: 0/1/3 cm read +0.27/+1.15/+3.01 cm, all plants are within 30%, and it prints ALL TESTS PASS. Only the second part holds: the test runs at half resolution (f 661, ppc ≈ 5.5), so the 80 px reach (about 14 cm there) never binds. At full resolution with the same geometry, h0 = 3 cm plus a 4 cm plant gave no reading (a miss). That duplicates GB1 and Gm9 and is not a blocker.
- [GM1] real: The plant changes only the truth. Any photo-side offset along the walk (band, threshold, misregistration, white balance) is the same in both runs and cancels in planted minus unplanted. Reproduced with the old code: boxes with a 4 mm table-coloured bottom band read −0.27 cm at a true 0 and +0.79 cm at a true 1 cm, yet their 1 cm plants recovered +1.06 and +1.02. The claim in §5 that the control 'can fail through the contour, shadow or twin-alignment steps' therefore overstates it. The twin gate and ECC give the same result in both runs.
- [GM2] real: Nothing compares the photo with the rendered truth. ECC aligns photo to photo, and the gap check compares truth to truth. Reproduced: a ±2-row photo shift moved the reading from +0.27 to +0.63 and −0.09 cm (±2/5.5 px per cm). A uniform shift moves every contact equally, so the left/right and hue splits cannot see it, and it cancels in the control. The size depends on whether the real focal is up to 2% off (X16 has only a .02 grid) or on hand-eye error (0.2° ≈ 4.6 px at f 1322). It can reach about .01 ln.
- [GM3] real: The threshold .5·cd assumes D ≈ 0 on the empty table. Nothing measures the table's D level or corrects a chroma or white-balance offset between the twins. Reproduced with the old code on weak-colour boxes (contrast .03-.04, passing the .02 gate) at a true raise of 0. With a 2% white-balance difference the photo read +0.27 cm, but one object moved to +0.81. With 4% it read +2.00 cm (one object +4.04). Saturated boxes were unaffected (+0.27). The bias is the same for left/right and for hue, and it cancels in the plant.
- [GM4] real: (a) The AGREES branch (l.155) checks only the interval, not the left/right or hue agreement, and the band, sphere and misregistration checks show downward biases exist. (b) The bootstrap resamples photo blocks, but every photo in a scene sees the same physical objects, so biases specific to an object are not in the interval. (c) nobj sums object detections across photos (l.140), so the floor of 20 is met almost automatically. All three hold as stated.
- [GM5] real: The geometry holds. For a resting sphere the silhouette's bottom is the limb, at height R(1 − cos e) = .29R at 45°, and the true contact is hidden (the ray passes through the sphere for s < 2R sin e). Truth and photo silhouettes therefore coincide until the raise passes that height. Reproduced with the old code (R = 4 and 3 cm): +0.09, +0.09 and +0.26 cm at true raises of 0, 1 and 2 cm, with 1 cm plants recovered as −0.00 and +0.17. The 2 px contact test accepts limbs, so these objects pull a photo's median toward 0.
- [GM6] real: Objects are any pixel at least 1 mm nearer than the naked truth (l.81). Nothing separates robot-placed objects from the hand-placed large ones that the brief names. A hand-placed object missing from the empty-table twin would enter M, and its own placement error would read as a table raise or as 0. It depends on whether such objects are absent from the naked recordings, which I did not check (no data read). The risk is not addressed in the reviewed version. The 00:23 edit adds a 'large' skip, which suggests the author accepts it.
- [GM7] real: main() draws plants over all twin pairs (l.174-176). one() returns early with plants = [] for unusable pairs (l.123-124). summary() counts only plants on usable pairs (l.158). So dropped plants are neither run nor counted as misses. Neither the denominator nor the carrying-scene subset is stated or checked separately. This is the same defect as CM1.
- [CM1] real: Confirmed in the code. Plants on pairs that fail a gate are discarded with plants = [] and are not in the denominator. The sizes checked come from the plants that ran (l.159). The jsonl rows for unusable pairs record no planned plants, and the rules do not fix the order of the pair list. A blind recount therefore cannot rebuild the draw. §5 says a plant without a reading is a miss, but the code applies that only on usable pairs.
- [CM2] real: Reproduced with the old code on weak-colour boxes (contrast .032-.043) at a true raise of 0. With brightness-only contact shadows and noise sd 2: shadow ×.6 read +0.27 cm, ×.35 +0.63, ×.2 +1.71, and ×.2 with sd 3 +1.89. In dark pixels the rg chromaticity is dominated by noise, which crosses the .5·cd threshold and delays the table run. The plant cancels this, and so do the left/right and hue splits, so the rules' statements that brightness-only changes do not count, and that the control can fail through shadows, are wrong.
- [CM3] real: Timed on this Mac with the old code at full resolution: table_plane takes 2.26-2.36 s and measure 2.8-3.6 s. table_plane runs in every measure and again in one() (l.125, redundant), and each plant runs measure, so there are about 940 calls. That is about 2,500 s of CPU before loading and the real ECC, or about 11 min on 4 processes here. The 15-30 min on iLab is an estimate (core speed, threads under nice) that I cannot check. Since the .5 h budget is shared with step 1, the risk is real, and the fix is cheap.
- [Gm1] real: (a) For an identical photo and truth, the first table pixel is at t = 1, so tstar = +.5 px. That is .5/(f sin e cos e) ≈ .0008 ln. (b) The 1 mm depth threshold puts the truth contact s* = 1 mm·|n·r̂|/r̂_z above the base, about .7 mm at the image centre at 45°. My old-code runs at a true 0 read +0.13 cm (d⊥ .60, full resolution, .0022 ln), +0.07 (d⊥ .30), +0.13 (d⊥ .42) and +0.27 at the test's half resolution (.0045 ln). These are not exactly the stated +0.09/+0.11, but the bias is always positive and cancels in the control.
- [Gm2] real: dp is measured on the truth's naked table, which is the raised plane, so the model's error is ln(1 + h/dp). The code's −ln(1 − h/dp) overstates it by about (h/dp)². At 2 cm and .3 m that is .0690 against .0645 (+.0045, slightly more than the stated .003); at 3 cm and .3 m, +.010. The plant's own formula is correct.
- [Gm3] real: For a front wall at angle φ seen at elevation e, the image moves cos e·f/Z per cm along n and sin e·f/Z per cm horizontally away from the camera. The raised contact therefore moves h(1 ± cot φ·tan e) in units of the code's ppc. Inward-leaning walls (narrower at the top) give an overestimate (×1.36 at 70°, 45°), and outward-leaning ones an underestimate. The rules' 'sloped wall → underestimated' is right for only one of the two.
- [Gm4] real: The down test (l.102) excludes only the object's own component C. Pixels of another M object that was split off by the opening, dropped as smaller than 300 px, or below the contrast gate count as empty table. A walk can then cross a coloured neighbour in the photo and give a large positive tstar. Overlapping objects usually merge under 8-connectivity, so this is an edge case. Minor.
- [Gm5] real: The plant baseline is the raw truth. raise_plane(0) replaces table inliers (up to 2 mm from the RANSAC plane, about 2.8 mm along the ray at 45°) with the exact plane, so on a noisy scanned table the flattening enters planted minus unplanted. The h = 0 mechanics check runs only on the synthetic flat plane in the test, never on real pairs. The 2 mm is a worst-case bound, and the real size depends on the mesh, which I did not check.
- [Gm6] real: table_plane's only gate is a share of at least 30%. Unlike step 2's 30° guard, there is no check on the normal or on which side of the plane the objects lie. If a wall wins, 'down' and the contacts refer to the wall. The silhouettes there do not move with a raise, so readings and plants go toward 0, and the control would catch this only in bulk. How often it happens on HAMMER is unknown.
- [Gm7] real: M includes any pixel at least 1 mm nearer in the with-objects truth, and the gap is computed only outside the dilated M (l.82-83). If the with-objects table is nearer by about .7 mm or more along n, the table joins M, is left out of the gate, and the gate can pass on the background alone. A table farther away is caught, so the gate is one-sided. Usually the merged low-contrast component is just dropped and the pair is lost, as the item says.
- [Gm8] real: (b) and (c) hold. The reach is about .12 ln, so the '+.41 needs about 17 cm' line describes a raise the method cannot read. Δln × share/c_j treats a per-photo median as a mean. In (a), the lowered-table blind spot is already stated (§1 One-sided, §7 first bullet). The camera offset τ, the global scale and the reach are not in §7. AGREES says only 'not raised relative to the objects'.
- [Gm9] real: Confirmed. The test uses 928x416 with f 661.4 at a range of .849 m, so ppc ≈ 5.5 and a 4 cm plant is 22 px. There are no band, white-balance, shift, sphere or overlap cases. A ±.3 cm tolerance at d⊥ .6 accepts .005 ln, and the test's own h0 = 0 reads +0.27 cm. The table_plane docstring says every 4th pixel while the code uses [::16]. The CANNOT SAY text says 'contacts' while ok() counts objects.
- [Cm1] real: This is Gm1. A +.5 px edge-versus-centre offset plus the 1 mm mask threshold give a positive bias at a true 0: +0.07 to +0.13 cm at full resolution in my runs (about +.002 ln). It always points toward RAISED and cancels in the plant.
- [Cm2] real: This is Gm2, and the direction is right. The example numbers are slightly off: at 4 cm and dp .455, the code's −ln(1 − .0879) = .0920 against the correct ln(1.0879) = .0843, which is 9% high, not 5%. The conclusion holds.
- [Cm3] real: The down test excludes only C (l.102), so pixels of dropped or split-off M parts count as table. As the item says, overlapping objects mostly merge under 8-connectivity. The hue is the mean rg over the merged component (l.115), which mixes colours and blurs the hue split. Minor.
- [Cm4] real: This is Gm7. A nearer with-objects table goes into M and is left out of the gap set, so the gate cannot see it. A plane fit on the with-objects table is not compared with the naked plane. The main effect is lost pairs.
- [Cm5] real: raise_plane(h = 0) writes the fitted plane over every table inlier (|dist| ≤ 2 mm), so it does not return the truth unchanged on a non-flat scanned table. The rule's 'cannot fail for correct code' holds only for an exactly flat table. The test's atol of 2e-3 passes only on the synthetic plane, and nothing runs the check on real pairs.
- [Cm6] partly: The §6 explained share (Δln × table-pixel share / c_j) is indeed missing: no table share is stored and c_j is not an input. The twin-truth spread, however, is printed as a global median of the per-pair median |ln|, and §3 does not ask for it per scene. Only one of the two 'missing outputs' is actually missing.
- [Cm7] real: Confirmed. There is no assertion of 371 pairs or 6 scenes, and the carrying scenes are not checked (scene4 or a typo gives CANNOT SAY with an empty list). ex.map has no per-pair try/except, so one exception ends the run without a summary. moge/utils/io.py is not hashed, and there are no per-photo sha_depth or sha_image, while step1_zmed.py hashes io.py and records both. The NaN crash case is unlikely, but the rest stands.
- [Cm8] real: The plane is the best triple's plane, never refit by least squares on its inliers (l.47-56). On a rough table that can tilt the plane within the 2 mm band and thin out tab at the far side; the size depends on the mesh roughness and was not measured. The docstring says every 4th pixel while the code uses [::16]. The fixed-column sampling is true (1856 = 16 × 116 when all pixels are valid) but harmless.
- [Cm9] partly: Real: one generator is shared across scenes in sorted order and the rules do not say so, so a recount seeding per scene gets slightly different limits. Duplicate (pair, size) plants (about 13 per size expected) give identical results and are counted as independent. Object detections are counted, not physical objects. Weak: a linear median split of angles in (−180, 180] still gives two contiguous arcs on the circle. The only flaw is that one cut is fixed at ±180°, which can split blue-cyan objects.
- [Cm10] real: lab == c and C.sum() run over the full image for every label, so many speckle components would be slow. ten iterations of the default cross dilation give an L1 diamond, not a disk. Walks leaving the image are skipped (ok.all()); this is per contact, which in effect drops objects near the bottom edge and biases which objects are sampled. Minor.
- [Cm11] real: The summary tests in the reviewed test cover only AGREES, RAISED and VOID. CANNOT SAY from the object floor, a missing carrying scene, plants dropped on unusable pairs and a missing plant size are not exercised.
