# X28 result: HAMMER's ruler. The frozen marks read CANNOT SAY; every measurement of the ruler agrees with it to within 3%

2026-12-25, about 01:40 EST. The rules were committed before each step:
- `RULES.md` and `RULES_I2.md` at b550c9f, before step 0 was read and before step 1 ran;
- `RULES_STEP2.md` at e5ebacb, after one fresh review, before any pose, truth map or sensor depth of the makers' release was compared.

Every step was run once. One 2b run stopped on missing calibration files (an input error) and was repeated after the 3.7 KB were fetched; see section 6.

**Labels.** All numbers are [E], because HAMMER is exposed. They are for frame W (whole photos) and K (the true camera) unless marked U, raw (unaligned), with places = HAMMER's 7 scenes. "Description" marks a number that is fixed in the rules but carries no mark. [P] marks a number computed after the run.

**Stated whatever the marks say** (the team lead's C10): even a −.08 truth error would explain only a third to a half of the +.17 to +.26 offset. The models carry most of it in any case.

## 1. Marks
| Step | Mark | Why |
|---|---|---|
| 0: desk, the makers' papers | **CANNOT SAY** | No table compares a raw sensor with the rendered truth. There are only colour error maps, with alignment not stated, and the scenes they show are not in the benchmark. |
| 1: where the offset sits | **no mark**, by the approved rule C6 and by the brief's literal rule alike | The spread within scenes is large (W .025-.053). Both positive controls fail: C1 0/200 and C2 0/200. |
| 1b: contact lines | **VOID** | The positive control failed. Only 29 of 371 twin pairs were usable, because the twin photos are not pixel-aligned (shift median .66 px, against a .5 px gate). |
| C4: is the copy the makers' truth? (description, added with the lead's yes) | **SAME METRES** | Over 775 of 775 frames, the median of ln(makers / copy) is +.00001, and 100% of pixels lie within ±.005. |
| 2: the deciding step | **CANNOT SAY** | 2a's global reading is AGREE. 2a's table reading is CANNOT SAY: only 17-19 pairs remain in scene3, scene5 and scene10 after the 30° rule, under the floor of 20. And the poses "may share the truth's scale" while C8 is unanswered, so a 2a AGREE does not count (RULES 3.1). 2b is not shown to be independent, so it is a description only. |

## 2. What the descriptions show (they are not marks)
Every independent look at the ruler agrees with it.

| | scene2 | scene3 | scene4 | scene5 | scene8 | scene9 | scene10 |
|---|---|---|---|---|---|---|---|
| Offset c_j (step 1; K; median of 5 models) | +.030 | +.280 | +.054 | **+.423** | +.132 | +.111 | **+.406** |
| 2a global: ln(PnP on the copy's truth / robot motion), median (pairs) | −.007 (38) | −.030 (24) | −.019 (22) | **−.001 (37)** | −.010 (33) | −.001 (35) | **−.007 (44)** |
| SE of that median from the ln s spread itself, robot noise included [P] | .006 | .006 | .004 | .002 | .006 | .002 | .002 |
| 2a table plane, without the 30° rule (description) | −.004 | −.034 | −.020 | +.000 | +.014 | −.003 | −.002 |
| 2b: ln(copy truth / L515 D-ToF), table/wall/chair pixels in the benchmark camera's view (frames) | −.011 (110) | | | **+.000 (122)** | | | **−.014 (120)** |
| 2b in the sensor's own view (makers' truth / D-ToF) | −.010 | | | +.000 | | | −.010 |

- **The copy (C4).** MoGe's benchmark copy is the makers' rendered truth for the L515 RGB camera, frame for frame. A shift of 1 px moves the median by .0000. Against the next frame's truth (the negative control), only 17% of pixels agree within .005. A conversion error in the copy is ruled out.
- **The truth against the robot (2a, global).** The truth's metres match the robot's camera motion to within 3% in every scene, and to within 1% in the two scenes that carry +.41 to +.42.
  - A truth too near by .08 would read −.08 here. A truth error large enough to make the offset would read −.3 to −.4.
  - The forward-backward consistency check passes in 7 of 7 scenes, and the precision gate passes (SE <= .0011).
  - The pose convention (camera-to-world, OpenCV axes) agreed with PnP's rotations in 342 of 342 pairs (100%), and the unit is metres (median step 2.8 cm).
- **The truth against the D-ToF (2b).** On the table, wall and chair pixels of scene5 and scene10, the copy's truth and the L515 sensor agree to within 1.4%.
  - This holds although the makers say ToF sensors read table tops too far through multipath.
  - It is a description: the sensor is "not shown independent", because the makers adjusted the hand-placed meshes on camera images without saying whether depth images were among them.
- **Where the offset is (step 1, D5).** The empty-table ("naked") photos carry it. At the same robot poses, median over the 5 models with K:
  - scene5: naked +.689, with objects +.069;
  - scene10: naked +.508, with objects +.305;
  - scene3: naked +.383, with objects +.176.
  - With objects minus naked: −.11 to −.19, with the interval below 0 in 4 of 5 models.
  - The twins' truth agrees exactly on shared table pixels (median |ln| .00000, step 1b). So this gap belongs to the models, not to the truth.
- **The published runs (D8; cut photos, 25 runs with the true camera).** Every run lifts scene5 and scene10 above the rest, by +.089 (Depth Pro 2 H) to +.618.
  - metricanything_depthmap, too near on average (−.144), still lifts them by +.098.
  - If no run's own lift is below 0, a truth error confined to those two scenes would be at most about .09. 2a and 2b measure it directly at about .00 to .01.
- **Distance.** Within a recording, nearer photos read farther: the slope is −.29 to −.47, with the interval below 0 in 5 of 5 models (D10; a description with no null control). The common within-scene slope is negative in 5 of 5 models (−.18 to −.35), but no interval excludes 0 (N2: the 7-scene bootstrap is too liberal here, 43/200).
- **Another protocol.** MoGe-2 with the true camera reads too far at close range on T-LESS too (+.55, 20 of 20 frames) and on TransCG (+.31, 11 of 12). These are stored PMCN records from another loader.
- **The cross-set comparison** cannot be read: NYUv2 and iBims-1 have 13 photos in [0.7, 1.2] m.

## 3. What it means (the brief's "What it means", applied)
- **By the marks:**
  - Step 0 and step 2 read CANNOT SAY. So, by the brief, the paper keeps "hanging on one set … we do not know why", and HAMMER goes first on the dataset scout's two-truth list.
  - The two verdicts that hang on HAMMER keep their present wording:
    - the constant with K: −6.7 [−9.7, −4.0], and −1.9 [−5.4, 1.7] without HAMMER;
    - none ahead with K: UniK3D-L 17.7 [11.0, 23.8] without HAMMER.
- **What the descriptions add, for the leads to weigh:**
  - Every measurement of HAMMER's ruler agrees with it: the copy equals the makers' truth; the robot's motion agrees within 3% (within 1% in the two carrying scenes); the D-ToF agrees within 1.4% there.
  - The offset sits in the models' readings, above all on photos of the empty table: +.69 against +.07 at the same pose with objects, in scene5.
  - A ruler error of .08 or more is seen nowhere. Two things keep the mark from saying so:
    - a table reading that the 30° rule left without enough pairs;
    - the open question C8 (whether the camera poses were refined against the scans). If the answer is "no", 2a's global AGREE counts, but step 2 still needs every reading to agree.
- **A possible sentence for S8** (the main lead decides; this is a description, not a mark): "The measured depth of HAMMER is the makers' rendering, frame for frame. It agrees with the robot's camera motion to within 3% in every scene, and with the L515 sensor to within 1.4% on tables and walls of the two scenes that carry the offset. The offset sits in the models: on photos of the empty table they read up to .6 farther than at the same pose with objects."
- **For the two-truth list:** HAMMER now has its second truth (robot poses and the L515 sensor), downloaded and measured. The step-2 machinery and the files on iLab can be reused.

## 4. Controls and checks
- **Step 1.**
  - C1 0/200 (fails: W far above the ~.008 that a +.3 plant needs).
  - C2-DISTANCE 0/200 and C2-SLOPE 0/200 (fail). N2 43/200 for both readings (DISTANCE and SLOPE void).
  - C3(a) 1,529/1,529; C3(b) holds. n_valid = n_truth in 15,290/15,290 rows.
- **Step 1b.** Positive control: 1 cm plants within 30% in 12% overall and 0% in scene5 and scene10; 4 cm plants 20% (fails, so VOID).
- **C4.** Mechanics x .95 holds in 775/775 frames. Negative control: share of pixels within .005 falls from 1.000 to .172.
- **Step 2a.**
  - Forward-backward check: medians −.0007 to +.0004 in all 7 scenes (passes).
  - Mechanics plants: 340/342 within ±.02.
  - The brief's literal plant line against the robot: 160/342 (all matches) and 113/342 (table) pairs within ±.02 (80% line not met; departure C11, approved). Per pair, the robot comparison scatters more (interquartile range up to .04); the medians of the scenes are precise.
- **Step 2b.**
  - Extrinsic direction: truth against truth .0004 as given, against .055-.118 inverted, in all three scenes.
  - Sensor unit gate: −.008, .000 and −.010 (passes).
  - Instance codes 180, 200 and 220 are present.

## 5. Recounts
- **Step 1:** a blind recount with its own program agrees on both marks and on every value to 3 decimals: S, r, B_m, W_m, b_m with exact and Monte Carlo intervals, c_j, C1/C2/N2 counts, D5, D8, D10, PMCN and the gate (`recount/`). One exception: C2's median recovered slope comes from the draws and differs by up to .012 (−.138 here, −.150 there); its count, 0/200, is the same.
- **Step 2:** a blind recount from the jsonl files and the rules, with its own program (`recount2/`), agrees on:
  - every mark: C4 SAME METRES; the forward-backward check passes 7/7; 2a global AGREE (does not count) and table CANNOT SAY; 2b AGREE on the fetched scenes (description); step 2 CANNOT SAY;
  - every value to 4 decimals: the scene medians, the SEs, the pair counts, the table scenes left unread (scene3 19, scene5 18 and scene10 17 pairs), the angles, and the focal and "desc" descriptions.
  - It also found a stale line in RULES_STEP2.md 5.3: "shares_scale = no (section 2)". Section 2 (after the review) says yes while C8 is open, and the run used yes. The mark is CANNOT SAY either way, because the table reading is not AGREE.

## 6. Runs and repeats
- The z_med run, step 1, step 1b, C4 and 2a each ran once from committed code.
- 2b's first run stopped while reading the third scene's calibration (a missing `l515_depth/intrinsics.txt`). The first fetch list had been stopped after its first 101 members, and the second list assumed them all. It had printed only the first scene's two gate lines.
  - The 24 missing calibration files (3,696 bytes) were fetched under fetch 2's yes, and 2b was run again in full.
  - The stopped output is kept: `step2/2b_first_stopped.out.txt`.

## 7. What this test cannot show
- **Step 1** cannot see a truth error that is the same in all scenes, and it cannot separate a truth error from model error the runs share (TB1/D148). DISTANCE and SLOPE have no side.
- **The makers' tables (step 0)** see only what they compare: two scenes not in the benchmark, alignment unknown.
- **Step 2a** sees SIFT-textured surfaces, mostly the objects and the textured parts of the scene, in X16's 342 usable pairs. All of them come from with-objects recordings; the naked recordings gave no usable pair.
  - Its precision gate is a floor: the robot's own error is not in it. The post hoc SE from the ln s spread itself is .002-.006.
  - If the poses had been refined against the scans (C8), they would share the truth's scale.
- **Step 2b** uses one sensor whose independence is not shown. The makers attribute a multipath bias to it on table tops.
- **C4** shows the copy equals the makers' rendering. It says nothing about whether the rendering itself is right; 2a and 2b speak to that.
- **Exposure:** 7 places, exposed: [E].

## 8. Files
- **Rules and amendments:** `RULES.md`, `RULES_I2.md`, `RULES_STEP2.md`, `QUESTION_0.md`, `BRIEF.md`. Reviews in `reviews/`.
- **Code:** `code/`.
- **Outputs:**
  - step 1: `step1_zmed.jsonl`, `step1_zmed.out.txt`, `step1.out.txt`;
  - step 1b: `step1b.out.txt`, `step1b_pairs.jsonl`, `step1b_plants.jsonl`;
  - step 2: `step2/` (c4, 2a, 2b, mark).
- **Recounts:** `recount/` (step 1), `recount2/` (step 2).
- **Downloads:** `DOWNLOADS.md`. 274.2 MB in all, on iLab under `/common/users/$USER/x28/downloads/`, never deleted.
