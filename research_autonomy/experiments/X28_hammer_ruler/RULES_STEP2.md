# X28 step 2 amendment: the readers of the makers' release, and the copy check C4

Written 2026-12-25 about 00:50 EST. It comes after step 0 (CANNOT SAY), step 1 (no mark) and step 1b (VOID) were read, and after the release's file list (60 MB) and 33 small calibration files (24 KB) were fetched. No pose, truth map or sensor depth of the release has been opened. It is committed, after one fresh review, before any of them is compared with anything. RULES.md section 3 governs the marks, which are unchanged; this file fixes only what RULES.md 3.1 and 3.2 left to the amendment, and the copy check C4, which the team lead approved with fetch 2 (2026-12-25 about 00:40 EST).
- Approval for C4, verbatim in part: "C4's rule must be in the same reviewed amendment, committed before any _gt is compared … the frame matching, the statistic …, the tolerance that counts as 'same metres', and what a mismatch would mean for the paper."
- Labels: [E] (HAMMER is exposed); frame W; places = scenes.

## 1. What was learned from the file list and the calibration files (facts, no data values)
- **The benchmark's camera is the L515's RGB camera**, not the polarization camera named in the papers.
  - `l515_rgb/` exists for exactly the benchmark's 29 recordings, and all 775 benchmark frames have `l515_rgb/_gt`, `_pose` and `_instance` members of the same name.
  - Its `intrinsics.txt` (the same in all 29 recordings) is fx 1322.78, fy 1318.22, cx 951.93, cy 433.10. That is the copy's meta.json exactly: .7127 x 1856 = 1322.8; .5132 x 1856 − .5 = 951.9; .5211 x 832 − .5 = 433.1, half-pixel centre.
  - The polarization camera is 1088 x 832 with f ≈ 707, so it is not the copy's camera.
- **The makers' D-ToF** (L515 depth) lives in its own view: `l515_depth/depth`, with intrinsics fx 732.3, fy 734.0, cx 481.0, cy 418.6, and its own rendered truth `l515_depth/_gt`.
  - `extrinsics/l515_depth_to_rgb.txt` holds a 4x4 transform with a translation of (−.0005, .0140, −.0026), in metres by its size (a 14 mm baseline).
  - No sensor depth is stored in the RGB camera's view. The I-ToF and the stereo are stored only in the polarization view, so they are not used.
- **Fetch 2, as swapped** (team lead's yes requested 2026-12-25 about 00:45 EST; see DOWNLOADS.md):
  - `l515_rgb/_pose` and `l515_rgb/_gt` for all 775 frames;
  - for scene2, scene5 and scene10: `l515_depth/depth`, `l515_depth/_gt`, `l515_depth/_pose` and `l515_rgb/_instance`.

## 2. 2a: the pose reader (code: `step2_readers.Poses`, run by `step2_run.py 2a`)
- **File.** Each `l515_rgb/_pose/<frame>.txt` holds a 4x4 matrix. Rotation is the upper-left 3x3; translation is the last column.
- **Checks on every pose file.** The bottom row must be [0, 0, 0, 1], R must be orthonormal, and det R = +1. Otherwise 2a reads CANNOT SAY (reader). This also catches a transposed (column-major) file.
- **Convention, decided scale-free.** For each X16 usable pair, PnP gives the rotation from camera A to camera B, solved on the copy's truth exactly as 2a solves it.
  - The candidates are camera-to-world or world-to-camera, each with OpenCV camera axes or OpenGL axes (y up, z back: camera rotation x diag(1, −1, −1)) (review point 1).
  - The convention is the candidate whose predicted relative rotation agrees with PnP's within 1° in at least half of the pairs, and in at least 20 points more pairs than the runner-up.
  - Otherwise 2a reads CANNOT SAY (reader).
  - Rotations carry no scale, so this choice cannot see or bend the estimand.
- **Unit, decided by order of magnitude only.** Take the median distance between the camera centres of the X16 usable pairs, in file units, under the chosen convention.
  - If it lies in [.002, 1.5], the unit is metres. If it lies in [2, 1500], the unit is millimetres. Otherwise 2a reads CANNOT SAY (reader). (The bands were widened after review point 11.)
  - The two cases are a factor of 1,000 apart; the question is a few tens of percent.
- **Independence (RULES 3.1).** The lookup (ANSWERS.md, Q-X28 (i)5) says the camera poses come from the robot arm and its calibration, and no depth sensor is mentioned. The papers' "manually adjusted … on each camera's image" concerns the hand-placed meshes (tables, chairs, background), not the camera poses.
  - Whether the makers refined the hand-eye calibration against the scans is not stated (C8, open).
  - **So, by RULES.md 3.1's own rule, the reading is labelled "may share the truth's scale"** (corrected after review point 2): a 2a AGREE does not count, while a TOO NEAR does.
    - The final mark is computed with shares_scale = yes, unless C8's answer arrives first and says "robot kinematics plus calibration, not refined against the scans or sensor depth".
    - The runner takes this as X28_SHARES_SCALE=no, set only on that answer, which is quoted in RESULT.md.
- **The world-frame table normal** (RULES 3.1's 30° rule) uses camera A's rotation from this reader.
- **Order** (review point 3):
  - The pinned X16 pairs and code are asserted, and the manifest of the HAMMER files is printed.
  - Then the forward-backward check runs. No pose file is opened until it has passed; if it fails, 2a is VOID without reading a pose.
  - Then the convention and the unit are decided, then the main run.
- **Everything else is as RULES.md 3.1-3.4:** X16's usable pairs, |t_robot| >= 2 cm, the three subsets, the forward-backward check, the precision gate, the floors, the marks, and the focal and "desc" descriptions.

## 3. 2b: the D-ToF in the benchmark camera's view (code: `step2_readers.tof_in_rgb`, run by `step2_run.py 2b`)
- **Sensor depth.** `l515_depth/depth/<frame>.png`: 16-bit, 1 step = 1 mm (issue 5), 0 = no value.
- **Moving it into the RGB view.**
  - Lift each valid depth pixel with the release's depth intrinsics, whose pixel centres are whole numbers (review point 8). Apply the recording's own 4x4 (review point 9), and project with the copy's RGB intrinsics (pixel centres at +.5).
  - Round to the nearest pixel; where several land on one pixel, the nearest depth wins.
- **The direction of the 4x4** (depth to RGB, or its inverse) is decided on the first frame of the three scenes, by moving the makers' depth-view truth `l515_depth/_gt` onto their RGB-view truth `l515_rgb/_gt`.
  - This compares truth with truth, so no sensor value is used.
  - The direction with the smaller median |ln| is used. It is decided on the first frame of each of the three scenes: all three must agree, and each median must be at most .005; otherwise 2b reads CANNOT SAY (registration).
- **Sensor unit gate** (review point 6). The L515's native unit is .25 mm. On the same three frames, in the sensor's own view, |median ln(makers' depth-view truth / D-ToF)| must be under ln 2; otherwise 2b reads CANNOT SAY (sensor unit). This is far coarser than the question, and a factor of 4 fails it.
- **Pixels.** Pixels of `l515_rgb/_instance` (read with palette indices kept, 2-D, the same shape as the copy) with codes 180 (table), 200 (wall) or 220 (chair), per issue 8. The mask is eroded by 6 px against parallax at edges (review points 7 and 8). Both the copy's truth and the moved sensor depth must exist there.
  - A frame with fewer than 1,000 such pixels is skipped.
  - The instance codes actually seen are printed with their pixel counts. If 180 and 200 never occur, 2b reads CANNOT SAY (masks).
- **Per frame:** the median of ln(copy truth / sensor). **Per scene:** the median of those per-frame values (C11).
- **Precision.** 1.2533 x 1.4826 x MAD / √(n/5) (block 5).
- **Two-scene mode** over the fetched scenes (scene2, scene5, scene10): RULES.md 3.3. The truth is the copy's truth, which is what the models were scored against.
- **Only one sensor is registered to this camera.** By RULES.md 3.2, a 2b TOO NEAR therefore counts only if 2a reads TOO NEAR too.
- **Independence of the D-ToF from the makers' truth** (added at the team lead's request, 2026-12-25 about 00:52 EST). Section 1 of RULES.md decides it; the lookup (ANSWERS.md, Q-X28 (i)5) gives the facts:
  - No rig sensor is named as used to place the meshes. Objects were placed with a tool tip on the robot arm. Tables, chairs and background came from a handheld Artec scan, a device that is not on the rig.
  - Those poses were then "manually adjusted" until the rendering fitted "on each camera's image". Whether depth images were among those images is not stated.
  - By RULES.md section 1, a sensor counts as independent only if the described pipeline uses no sensor depth at all. Here that is not shown.
  - **So the L515 D-ToF is "not shown independent", and 2b does not count toward step 2's mark** (neither AGREE nor TOO NEAR). It is still run and reported as a labelled description.
  - Step 2's mark then rests on 2a alone. That also means a 2a TOO NEAR stands without a second reference: the two-reference rule binds only 2b.
- **Stated sensor bias.** The makers attribute table-top errors of the ToF sensors to light bouncing several times (multipath), which makes the sensor read farther. That gives ln(truth / sensor) < 0, toward TOO NEAR. This is why one sensor alone never decides.
- **Description, the same view:** the median of ln(makers' depth-view truth / D-ToF) per scene, in the sensor's own view, with no moving.

## 4. C4: does MoGe's copy carry the makers' metres? (code: `step2_readers.c4_frame`, `step2_run.py c4`)
- **Frames.** Benchmark id `<recording>/<frame>` against the release member `<recording>/l515_rgb/_gt/<frame>.png`. All 775 frames.
- **Reading.**
  - The copy's truth is read exactly as X22 and step 1 read it (pinned loader, DEPTH_GUARD).
  - The makers' truth: 16-bit, 1 step = 1 mm, 0 = no value.
  - The shapes must be equal (832 x 1856); otherwise the frame is not compared, and the reason is printed.
- **Statistic, per frame:** over pixels valid in both, the median of ln(makers / copy), its 5th and 95th percentile, and the share of pixels within ±.005.
  - Per scene: the median of the per-frame medians. Over all frames: the median, and the share of frames with |median| <= .01.
- **Diagnostics, per frame:**
  - the spread p95 − p5;
  - the slope of the ln ratio on ln(1/cos) of the pixel's ray (range against axis depth, review point 5);
  - the median with the makers' map moved by 1 px in each direction.
- **Negative control:** the copy of every tenth consecutive pair against the makers' truth of the *next* benchmark frame, which shows how a wrong frame looks (a lower share within .005).
- **Marks, read in this order** (review points 4 and 5):
  - **UNCLEAR:** fewer than 90% of the frames compared, or the mechanics below failed.
  - **UNIT DIFFERENCE:** the overall median lies within .01 of ±ln 4, ±ln 10 or ±ln 1000.
  - **MISMATCH:** any scene's median, or the overall median, is .02 or more in size. The scenes are named with their values.
    - It is labelled "scale" if the median spread p95 − p5 is at most .02, and "structured, not a scale" otherwise. Only a scale mismatch is read as a copy scale error.
  - **SAME METRES:** |median over all frames| <= .005, and at least 95% of frames have |median| <= .01. Both conditions must also hold within every scene, so that a scene with few frames cannot hide.
    - .005 is about 3 mm at .6 m: far above the copy's log coding (about .00005 ln) and the mm rounding of the makers' files (about .002 ln at .4 m, rounding both ways). It is far below the question's .08.
  - **UNCLEAR:** otherwise.
- **Mechanics (cannot fail for correct code).** On every compared frame, the makers' map x .95 moves the statistic by ln .95.
- **What it means for the paper.**
  - SAME METRES: MoGe's copy carries the makers' rendered metres frame by frame, which closes C4. Whatever is wrong with HAMMER's ruler is then in the makers' truth itself, which is what 2a and 2b test.
  - MISMATCH of size m in some scenes: the truth that DIMED and X22 scored is off by m there, against the makers' own truth. Every model's e there moves by −m when corrected.
    - If m is close to the offset (+.2 to +.4 in scene5 and scene10), the copy explains the offset outright, and the paper's HAMMER numbers carry a benchmark-copy error. That is for the main lead and the owner to word. It would also be a finding for the benchmark's makers, to be reported through the owner.
    - A MISMATCH of the other sign would deepen the offset.
- C4 is a description of the benchmark copy, not one of the brief's step-2 marks. It is read before 2a and 2b and reported beside them.

## 5. Order of the runs, and the final mark
1. Commit this file and the code (`step2_readers.py`, `step2_run.py`, `test_step2_readers.py`); then fetch.
2. Run C4, then 2a (control and run), then 2b, each once.
3. Step 2's mark comes from `step2_pnp.step2_mark`:
   - 2a's words (global, table), with the forward-backward check;
   - 2b's word (D-ToF), entered only as a description: it is not shown independent (section 3);
   - shares_scale = no (section 2).
4. Blind recount: one fresh agent, from the jsonl files and the rules. Per the token rule, one recounter.

## 6. Tests (made-up files only; `code/test_step2_readers.py` and `code/test_step2_run.py`, iLab)
All pass:
- Poses written world-to-camera in mm are read as "w2c" and "mm", and a convention with no rotation signal reads None.
- A made-up plane seen by both cameras: the direction test picks the given 4x4 (.0004 against .020 inverted), and a sensor 5% farther reads ln(truth / sensor) −.048 (expected −.049).
- C4's statistic and summary give SAME METRES, MISMATCH (scale; the review's case of one scene with 38 frames), MISMATCH (structured), UNIT DIFFERENCE and UNCLEAR on made-up rows.
- Pose checks: the OpenGL-axes case is recognised, and a transposed pose file is refused.
- **End to end on a fake release** built from the copy's own truth, so no makers' file is opened (review point 12). The runner reads:
  - C4: SAME METRES, with the 1-px shifts and the negative control printed;
  - 2b: the fake D-ToF x 1.05 as −.0488, through every gate;
  - the mark part: AGREE with shares_scale = no, and CANNOT SAY with yes.

## 7. Review of this amendment (one fresh reviewer, per the token rule; agent report kept in `reviews/review_step2_amendment.md`)
12 points: 7 major, 5 minor, none a blocker as written. All are taken, as marked above:
1. The OpenGL axes.
2. shares_scale follows RULES 3.1.
3. The order and the guards.
4. SAME METRES must also hold per scene.
5. Structure, unit and shift diagnostics, and a negative control.
6. The sensor unit gate.
7. The instance reading.
8. Pixel centres, and the eroded mask.
9. The extrinsic direction per scene, with each recording's own file.
10. Crash safety: every item is recorded, and rows are streamed.
11. Pose checks, the wider unit bands and ">=".
12. The end-to-end fake-release test, and the mark part.
