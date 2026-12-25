# X23: why the cut makes MoGe-2's map see KITTI wider than it is (content or frame shape)

Written 2026-12-24, before any photo of this test went through the model, by the research_ideas session. The team lead approved it as X23 (messages of 2026-12-24, about 22:40 EST and later), under the owner's "Yes, lead decides" for X23 and X24. Limits: step 0 on cluster CPU, step 1 at most 0.15 GPU hours (raised from 0.1 for the in-job reference of G2). This file and the programs are frozen by a commit before any run, and the sha256 goes to the team lead.
No internet. The photos are exposed [E], so the result describes a cause for these photos and this model only.
**Revised after two reviews** (`research_ideas/x23_crop_mechanism/review_r1/`, `review_r2/`). Their changes R1–R8 and RC1–RC9 are written in below. No photo had been run when they were made.

## 0. Background and the question
In MoGe-2 the network never sees the focal. `forward(image, num_tokens)` gives an affine point map, a mask, and a metric scale m from the CLS token. Afterwards a solve (`recover_focal_shift`) finds a z-shift s, and without the camera (U) also the focal, so that the map lines up with the image rays. Depth = (z_net + s) m. U and K (true camera) share one network pass.
X17 found that cutting KITTI photos to their middle 2:1 part makes MoGe-2's view guess in U too wide: 66.5 degrees assumed against 54.9 true, while the whole photo gives 84.4 against 81.4. In K the cut adds +2.09 m to every point, against +.37 m on the whole photo.
- **Step 0** checks that the metres added in K follow from the lens error in U by the solve's algebra. s_K - s_U is about (f_true / f_U - 1) x D_eff, where D_eff is a solve-weighted depth.
- **Step 1** asks one level down. Is the network's too-wide view on the cut photo caused by the missing side content, or by the shape of the frame it is given?

**Inputs from the separate online chat.** These come from the main lead's lookup route (`research_autonomy/context/online/ANSWERS.md`, "Q-X23" and "Q-X23b", committed in cbc5a19, one reader). They were not checked by a second reader.
- MoGe and MoGe-2 train on width/height from .5 to 2.0, drawn evenly, by cropping, never by padding. So the cut frame (750 x 375 = 2.0) sits on the upper edge of the training range. The whole photo (3.31) lies outside it, yet the whole photo's view guess is the better one. The range alone does not point to "shape".
- The same source reports a public MoGe issue in which cutting the height made the view come out too narrow, the opposite direction to our side cut. Hence the height-cut arm below.

**Prior evidence (X17's records, exposed).** X17's S36 is the middle strip, at the whole photo's shape and C's width. Its whole-frame U-mode v is -.187, against W36 -.041 and C36 -.220. S36 has more tokens per pixel. This speaks against an error set by the aspect alone.

## 1. Step 0 (CPU on the cluster, no model run, at most 1 hour): description only
**Inputs.**
- X17's stored records (`results/x17/records.jsonl`).
- X17's stored points (`results/x17/points/` on the cluster): the final depth at the truth pixels for each setting and camera, the mask, the truth and the pixel indices.
- R4.A's per-image records (`results/r4/lens`).

**(a) Identity, on X17's stored points, settings W36 and L36 (C36 and Lp described).**
- Per photo, rebuild the U-mode metric points at the stored pixels from the U depth and the U focal, with rays through the image centre, as MoGe's solve assumes.
- Solve the K shift on them with the true focal, by MoGe's own `solve_optimal_shift` (pinned copy). This gives the predicted added metres D_pred.
- The measured value is D_obs = d_K - d_U (constant per photo, X17).
- R = drive-equal mean D_obs / drive-equal mean D_pred, with its interval. This is printed as **description only**.
- Why only description: the stored points are the LiDAR truth pixels, which miss the top rows. On synthetic maps where the identity holds exactly, they gave R = 1.02 to 1.32. The mark is applied in step 1 on the full map (section 3).

**(b) R4.A, description only.** MoGe-2's own-focal error on full and half-angle photos, and the painted-border arm, per set. This states what step 1 adds. R4.A ran moge-2-vitl without normals, and its painted-border arm has only true-camera runs.

**Not done here.** The team lead offered a check outside KITTI as a description inside step 0: VOD-E003's `per_image.csv`, regressed per family. The reviewers did not ask for it, so it is not added.

## 2. Step 1 (cluster GPU, at most 0.15 GPU hours)
**Model.** `moge-2-vitl-normal`, sha256 280741fd..., as X17. Full precision. It is loaded through `models.load`, and the sha256 is checked at the start. Every map goes through `depth_guard.check`, and stored maps are read back through `require_saved` (DEPTH_GUARD).
**Photos.** X17's 40 KITTI photos (28 drives, 5 recording days), from the cluster's stored MoGe benchmark files. Nothing is downloaded.
**Frames.** They are built with the X23 frame code. T and L are X17's turned frames, so the optical axis sits in the middle and MoGe's centred-axis assumption holds.

| Arm | What the model sees | Tokens |
|---|---|---|
| T | whole photo, turned (X17's T) | 3,600 |
| L | turned and cut to the middle 2:1 part (the published feeding; X17's Lp) | about 2,174 (same tokens per pixel as T) |
| SW (same camera) | T with everything outside L's window replaced by the same region of another photo from the same camera. The donor is the next photo in cohort order from the same recording day and a different drive; if there is none, another day (flagged). The sides change scene but keep the camera's view cues, the perspective of receding edges at that field of view | 3,600 |
| MI (cues broken, primary) | T with the sides replaced by the window's own pixels mirrored at its left and right edges: natural texture, but side geometry that does not fit the field of view | 3,600 |
| GR (cues removed) | T with the sides set to the network's input mean (zero after normalisation). This input is unusual (R4.A), so it only backs up MI | 3,600 |
| ID (gate, input only) | SW built with the photo's own sides. It is not fed to the model: G3 compares its input with T's | none |
| HC (height cut) | T cut in height to its middle rows, full width, at the area nearest to L's (226 of 375 rows). Its shape is about 5.5:1, against L's 2:1 and T's 3.3:1 | same tokens per pixel as T |
| RL (gate G6) | T resampled onto L's exact 750 x 375 grid along L's rays (L's K, tokens and truth). The rows of L's view outside T take T's edge row. float32 | as L |
| RC (description) | T's 754 x 375 crop at L's window | same tokens per pixel as T |
| P2, P43 (description only) | T padded at top and bottom, by mirroring, to 2:1 (the training range's upper edge) and to 4:3 (inside it). They are fed at 14.6 and 17.9 pixels per token, against T's 11.3, so they mix padding with a change of resolution | 3,600 |

That is 10 frames per photo fed to the model. In the same job, X17's own code also reruns its reference rows T36 and Lp on each photo, with the same loaded network (gate G2): 12 passes per photo, 480 in all.
- U, K and the x1.10 control are computed in the same job, on the full-resolution outputs, and written to the records.
- The half-resolution float16 maps and the mask logits stay on the cluster for checks. Recomputed from them, the L-window v agrees within .005; the half-size grid alone moves v by up to .0023.
- `--verify` exits 5 if v moves by more than .005, or if a map has no record.

**Readings, made explicit.**
- v = ln(f_window / f_true). Both focals are in the frame's own pixels, and rays start from the frame's true principal point. v has no unit.
- L's window in T is L's view in T pixels, rounded with equal margins: 754 x 375 on 2011_09_26, 744 x 370 on the 1226 x 370 cameras.
- GPU time means the synchronised network pass plus MoGe's own `infer()` calls (U, K, x1.10), which reuse that one pass.
- G3 is judged on the input image. G5 uses the median photo.
- The reference rows go through X17's own `frames`, `settings`, `Model` call and `line`. They use the network already loaded, not a second copy.
- The 4 photos of 2011_09_28 and 2011_09_29 get SW donors from another day. These donors are resampled with PIL Lanczos and flagged. The photos stay in every estimate, and the shares are also printed without them.

**Estimands, per photo** (all on L's window pixels, identical in every arm):
- **Primary:** v_arm = ln(f_window,arm / f_true), the view that the network's map implies on the window. It comes from MoGe's focal solve run on the window pixels only of the arm's map (64 x 64 nearest-neighbour grid, mask p > .5, MoGe's least squares).
- **Secondary:** ln m per arm, and the window error e (median ln(pred/truth)) in U and in K. In K the shift is solved on the window pixels only.
- **Effects:** cut = v_L - v_T. For each fill F in {SW, MI, GR}, sides_F = v_F - v_T. **Share_F** = drive-equal mean of sides_F / drive-equal mean of cut.
- **Sign:** v < 0 means the map implies a wider view than true. X17's cut has v < 0.

**Height cut against width cut (description only; it never changes the answer).**
- D_W = v_L - v_T on L's window pixels, and D_H = v_HC - v_T on HC's pixels. rho = drive-equal mean D_H / drive-equal mean D_W.
- rho is also printed in the network's own units: g = ln(f_window / half diagonal of the frame fed), and D' = D + ln(f_true,arm / n_arm) - ln(f_true,T / n_T).
- The height cut changes the frame's shape, and it also removes the top and bottom rows (sky, near road), which may carry view cues of their own.
- So rho near -1 fits an error that follows ln(aspect), and it also fits content in the removed rows.
- rho near 0 fits content in the sides, a guess tied to the frame's size, or a constant focal in MoGe's half-diagonal unit.
- Expected values on the 2011_09_26 camera for a cut of -.16, rho in v | rho in g:

| Mechanism | rho in v | rho in g |
|---|---|---|
| aspect law in MoGe's units | +1.87 | -1.00 |
| v linear in ln(aspect) | -1.00 | +.69 |
| content in the sides only | 0 | +.10 |
| focal proportional to the frame width | 0 | -.40 |
| constant focal in MoGe's units | +.06 | not defined |

## 3. Hypotheses and marks, fixed now
The primary estimand is v. The same rules are printed for ln m and e as secondary.
Each hypothesis predicts the shares. A share near 0 means that fill leaves the view guess where the whole photo has it; a share near 1 means it moves it as far as the cut does.
- **H-content-camera** (leading, after the two lookups). The network reads the field of view from evidence in the sides that any photo of this camera carries: how edges recede at that view. It predicts Share_SW about 0, and Share_MI and Share_GR high.
- **H-content-scene.** It needs this photo's own sides. It predicts all three shares high.
- **H-shape.** The frame's shape or size, not what the sides show, sets the guess. It predicts Share_MI and Share_SW about 0, and Share_GR not high. Grey sides are unusual input and may move the guess somewhat.

**Marks** (CI = 95% drive-bootstrap interval):
- "high" = share >= .5 with CI lower > .3.
- "low" = |share| <= .2 with the whole CI inside (-.35, .35).
- Otherwise "middle". A share far below 0, where the fill moves v the opposite way to the cut, is "middle", never "low".

**Verdict 1 (the fills):**
- **content, camera level** = MI high, GR not low, SW low.
- **content, scene level** = MI high, GR not low, SW high.
- **shape** = MI low, SW low, and GR not high.
- If MI and SW are low but GR is high, the verdict is **not decided**. The text says that grey sides move the guess as far as the cut does.
- Any other pattern is **not decided**, with every share printed.
- No verdict if the cut effect's interval holds 0.

**Height against width (description).** No label if the interval of D_W holds 0. **opposite direction** if rho <= -.5 with CI upper < -.2. Otherwise **not opposite**. The label names a pattern, not a cause, and never changes the answer.

**Identity (step 0's question, marked on the full map in step 1).**
- Records `ident` of T and L give R = drive-equal mean D_obs / drive-equal mean D_pred.
- **Identity holds** if the 95% drive-bootstrap interval of R lies inside [.8, 1.2] for both T and L.
- It **does not hold** if the interval lies wholly outside [.8, 1.2] for either.
- Otherwise it is **not decided**.
- It is also printed on 2011_09_26 alone and with each recording day left out, and is day-dependent by the rule of section 5.
- T's D is small (X17: about +.37 m on the whole photo), so R_T's interval may be wide and "not decided" is more likely.

**Also printed as description:**
- P2 and P43: do they move v on the whole photo toward 0? The training aspect range comes from the online chat, not from the pinned code.
- The shares with T's mask applied on L's window in every fill arm.
- The pixels per token of every arm.
- The shares without the 4 photos whose SW donor comes from another day.
- RC against L.

## 4. Gates (any failure: no verdict, reported)
- **G1:** the 40 photos equal X17's, pixel for pixel (40/40).
- **G2 (needs no particular GPU; changed before the freeze at the team lead's request, because rlab7 is taken):**
  - On every photo, X23's T arm is compared with the in-job rerun of X17's T36, and X23's L arm with the rerun of X17's Lp.
  - `infer()`'s fov agrees within .05 degree, in U only (in K the fov is the input).
  - The frame-wide error, X17's "new" score by X17's own `line`, agrees within .0005, in U and in K.
  - Every photo must pass.
  - The same pairs give the determinism description: the same input through the same network twice.
  - **What G2 can and cannot see** (review of the change, `research_ideas/x23_crop_mechanism/review_g2_1/`):
    - X23's T and L and the reference use the same `frames` arrays, the same network and the same `line`. So G2 checks only two things: that X23's wrapper matches X17's `Model` call, and that the network is deterministic within the job.
    - A fault shared by both paths is covered elsewhere: the photos by G1, the weights by their SHA-256 assert, MoGe's code by its pinned copy.
  - **Cross-GPU description, not a gate.** The in-job rerun is set against X17's stored records from rlab7's A6000, per quantity (fov U, new U, new K). Printed: the middle and largest |difference|, and how many photos exceed .05 degree or .0005. The GPU name and the torch and CUDA versions are printed with it.
    - It never changes a gate or a verdict, because every comparison in X23 is made within this one job.
    - If many photos exceed the tolerances, RESULT says that X23's T and L do not equal X17's stored values on this GPU, and that X17's numbers are not repeated there.
- **G3:** ID's input equals T's bit for bit: the side-replacement code changes nothing when the sides are the photo's own.
- **G4:** on T, for every photo, the window solve run on the whole frame reproduces what MoGe's own `infer()` returned in the same pass. The focal, as `infer()`'s fov, agrees within .1 degree. The U and K depth maps, (z_net + shift) m from the window solve's shifts, agree with `infer()`'s within a largest relative difference of 1e-3. That difference is taken inside `infer()`'s own mask, that is, on the depth `infer()` gives with `apply_mask=True`. The largest difference over every finite positive pixel is printed.
- **G5 (positive control):** focal x1.10 in K moves the window error by +.04 to +.11, on T and on L, on the median photo. This is X17's control; expected .07 to .08.
- **G6 (planted case with a known answer):** RL, fed with L's tokens, gives an implied view (window solve) within .5 degree of the L arm's for every photo, and within .1 degree on the drive-equal mean. RC is printed as description.
- Without G5 and G6 both passing there is no verdict. The same holds for any other gate.

## 5. Counting
- Drives count equally, and photos equally within a drive.
- 95% intervals: the 28 drives are redrawn 10,000 times, seed 20261225 (X17's), with the same draws everywhere. All differences are paired by photo.
- Every estimate is also printed on the 31 photos of 2011_09_26 alone, and with each recording day left out in turn. Leaving out 2011_09_26 leaves 9 photos on 7 drives.
- A verdict is **day-dependent** only if the whole set gives a decided verdict and leaving out one day gives a *different decided* verdict. "Decided" means content at camera level, content at scene level, or shape.
- If leaving out a day only gives "not decided" or "no verdict", the whole-set verdict stands. The text names that day and gives the subset's shares.
- A subset's verdict is its verdict 1 by sections 3 and 4. Verdict 2 is description in every subset.

## 6. What the result may say
- **Answers it may give:** only "content, camera level", "content, scene level", "shape", "not decided" or "day-dependent", and the identity mark. Each is for this model, these 40 photos and this cut.
- It never says "alone". Nothing is carried over to other models or sets.
- X22 (whole against cut, 5 models, 6 sets) measures how far the cut's effect reaches. X23 only explains it for MoGe-2 on KITTI.
- The result is never cited as the cause of the whole-photo constant harm, or of the other models' shifts (team lead, 2026-12-24).
- **Seam.** SW, MI and GR all put a discontinuity exactly at the window's edge. If the network treats a strong seam like the frame's edge, all shares come out high and the answer is "content, scene level". The design cannot tell these apart, and the result text names this reading whenever the answer is "content, scene level".
- **Secondary quantities** get the same labels, but they are printed only and never change the answer.

**Expected by me, before the run.** Not blind: written after X17's numbers and the two lookups were known. Updated after the reviews and before any run.
- Identity holds on the full map: 75%.
- Step 1: content at camera level 45%, content at scene level 10%, shape 20%, not decided 25%.
- Height against width (description): opposite direction 30%, not opposite 45%, no label 25%.

The second lookup (Q-X23b, online chat, unreviewed) says that in MoGe-2's driving training sets a 2:1 frame at about 55 degrees is at the wide end: the median is about 41 degrees at shapes 1.9 to 2.0. So a driving-set habit would pull the guess narrower, not wider. A habit learned from all the training data together was not looked at.

## 7. Limits of the run
- **One run.** A repeat happens only after a program error, written down here with its reason.
- **Before the run.** The self-test runs once on the cluster with the real OpenCV. The Mac has only a stand-in.
- **Step 1 is one Slurm job with 1 GPU on ilab3** (the team lead's routing; rlab7 is taken).
  - Its time limit is 9 minutes, a cap of 0.15 GPU hours (the team lead raised it from 6 minutes for the in-job reference, 2026-12-24).
  - The program's own hard stop is 240 s of network passes, the reference passes included.
  - The expected use is about 175 s of passes, 75 s of CPU solves and 40 s of loading.
  - If either limit cuts the run, no verdict is given. The records written so far are kept, and the team lead decides on a second job.
  - The torch and CUDA versions and the GPU are logged.
  - It runs in Slurm. Lab desktops outside Slurm are used only if the owner allows it through the team lead.
  - Fallback estimate on a desktop RTX 4060 (measured by X24: about 0.78 s per ViT-L map at 3,600 tokens, including its scoring; 17 s per load). One X23 pass takes about 0.6 to 0.8 s, so 480 passes take about 290 to 380 s. That is above the 240 s hard stop, so X23 does not fit on a 4060 within these limits. It needs a Slurm card, or a new cap from the team lead (about 0.2 GPU h and a 400 s hard stop) before any start on a 4060.
- **Files.**
  - This folder: `research_autonomy/experiments/X23_crop_mechanism/`, holding `RULES.md`, the code `code/x23_*.py`, the records `records.jsonl`, `step0.out.txt`, `analyze.out.txt` and `RESULT.md`.
  - The maps stay on the cluster.
  - The history of the draft, the reviews and the repairs stays in `research_ideas/x23_crop_mechanism/`.
- **After the run.** A second fresh agent recounts from the records, and a skeptic tries to break the verdict. Then RESULT.md goes to the team lead. The main lead stays the only writer of DECISIONS.md and the paper.
