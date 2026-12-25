# X36: the largest Depth Pro 2 on the paper's protocol (rules, fixed before any number)

2026-12-25. **Allowed by:** the owner, typed in the team lead's chat at 11:51 EST: "1. Run the Depth Pro 2", in answer to "Whether to run the largest Depth Pro 2, which needs its licence accepted". This lifts the hold of D7. The owner's words were read in that chat's record, not only in the team lead's message. Caps by the team lead: 3 GPU hours on Slurm, one reviewer, a blind recount of the verdict row.

## R1. Licence and source
- **Model:** `apple/DepthPro2-H` on Hugging Face, revision 68426c78 (872 M parameters, `model.safetensors`, 3.49 GB, sha256 cfc53233…3b17) and the makers' focal estimator `apple/DepthPro2-focal`, revision 622659d4 (94 MB, sha256 8f567d1c…8c86). **Code:** `apple-aiml-research/ml-depth-pro-2`, commit aa389cbb.
- **How obtained:** plain download. No account, form or click-through; the page is not gated. Use counts as acceptance.
- **Terms:** Apple Machine Learning Research Model licence, whole text in `LICENSE_MODEL.txt` (sha256 343c5083…0c5b); the code's own licence in `LICENSE_CODE.txt`. Non-commercial scientific research only; revocable; a copy that is passed on must carry the licence and Apple's attribution line; Apple's name may not be used to endorse. **We pass on neither weights nor code.** They stay on the cluster.

## R2. Question
Table 5: with the true camera, none of 18 published runs is shown ahead of MoGe-2 (cut photos). X22 ran four of them again on whole photos: still none. X29 (D3) showed that the largest Depth Pro 2 would be ahead there, 14.4 [2.0, 25.2], if its errors did not move with the feeding, and that a move of only +.005 would undo it. **Does the run turn "none shown ahead with the true camera" into "one"?**

## R3. Run (`code/x36/run.py`)
- Photos, truth, frames, cameras and score are X22's own program, imported and checked by sha256, with X22's list: NYUv2 654, KITTI 652, ETH3D 373 (ten scenes; the locked three are refused by name), iBims-1 100, DDAD 1,000, HAMMER 775. DIODE keeps its published errors, as in X22: the loader changes nothing there.
- Frames **W** (the photo as the benchmark stores it) for all 3,554, **L** (the loader's cut) for every 20th photo (179). Cameras **U** none, **K** true, **X** focal length 1.10 times too long (W of the 179).
- The model as in the published runs (DIMED's `eval/baselines/depth_pro2.py`, preset depthpro2-h): stored size, padded to a multiple of 32, bfloat16, K as fx in pixels only, values above 1,000 m set to 1,000. The network runs once per photo; the camera enters afterwards.
- Stage 1: all of KITTI and every 20th photo of the rest. Stage 2 only if the controls hold.

## R4. Counting and verdict (`code/x36/judge.py`)
Counting as X22 and X29: e = median ln(pred/true) of a photo, raw; photos equal in a place, places equal in a set, seven sets equal; 10,000 redraws of places, seed 20261223, draws keyed by the set. The constant is .0407. Classes: ahead (lower end above 0), behind (upper end below 0), not shown.
**Edge rule (D163):** if fewer than 19 of the 20 other seeds (1000 to 1019) give the same class, the class is "on the edge".
- **Verdict: gain over MoGe-2 with the true camera for both, whole photos, seven sets.** "Yes, one" if ahead and not on the edge; "ahead, on the edge" if ahead and on the edge; otherwise "no, still none", with "(on the edge)" added if fewer than 19 seeds agree.
- **Second rows, same rule, no weight on the verdict:** without the camera over MoGe-2, and over MoGe-2 plus the constant.
- Beside them, always: the four other re-run models of Table 5, cut and whole; each set left out, with the sets the class hangs on; the six sets really run (without DIODE); the change from cut to whole; X29's no-move numbers against the measured ones.

## R5. Controls (a failure stops the run or voids the verdict)
- **C1:** on the 179 cut photos the published errors come back: middle difference at most .002, at most .005 in each set, U and K. The signed middle difference of each set is printed beside it, because a one-sided shift of .003 to .004 could still move the verdict.
- **C2:** camera X moves the depth by ln 1.10 = .0953 within .001 (the depth is proportional to the focal length, so this checks the wiring only).
- **C3:** every photo run; at most 1% of a set lost (no usable map, or under 99% of the measured points covered). A lost photo is left out for all models.
- **C4:** the same number of measured points, fed size and true angle of view per photo as in X22.
- Before the run: `judge.py --selfcheck` gives seven printed values of X22 and X29 back, ends within .05 (it does). `run.py --smoke` on made-up pictures must agree with the makers' own `infer()` within 1e-4 (relative, every pixel), else it stops.

## R6. What the paper gets, whatever comes out
- The sentence on cut photos ("none of 18") stays; it is about the published runs.
- **Yes:** "on whole photos one of the five models run again, the largest Depth Pro 2, is ahead with the true camera", with its interval and the sets it hangs on. **Ahead, on the edge:** the same with "on the edge". **No:** "none of the five models run again is shown ahead", also when that class is on the edge, which is then said in the section, not in the abstract. Never "one of 18" and never "only one": 13 of the 18 were not run again, and at least two of them (MoGe-2 with normals, MoGe-3) would also be ahead of whole-photo MoGe-2 if they did not move (X29 D3).
- If the class "ahead" (firm or on the edge) is lost when any single set is left out, all such sets are named in the section, and the abstract either says that it hangs on single sets or leaves the sentence out. DIODE's errors are the published ones, not run again, and this is said beside the verdict.
- The change between feedings is claimed only where its own interval excludes 0.

## R7. Limits
All photos were used before [E]: this can limit or widen a sentence, not prove a method. One model size. It is not checked here which of the seven sets the makers trained on. A lead may come from MoGe-2 getting worse on whole KITTI photos (.036 to .088 with the camera), not from Depth Pro 2 getting better; the signed moves are printed for that reason. The sets are fixed; with the sets as the sample (X29b) no lead over MoGe-2 holds.

## R8. Forecast, before any number
Verdict: yes 45%, on the edge 20%, no 35%. Without the camera ahead 85%; over the constant ahead 65%. C1 holds 90%.

## R9. Budget
Smoke at most 5 minutes, stage 1 at most 45, stage 2 at most 2 hours: under 3 GPU hours together. One run; repeated only for a named fault in the program. Then a blind recount of the three rows by a fresh agent with its own program.

## R10. Review
One fresh reviewer read rules and programs before any run: no fault that computes a wrong number; one fault in the wording of the edge case (it could have called a model ahead whose interval holds 0) and six smaller points. All seven were taken over above.

## Amendment 1 (proposed 2026-12-25, 12:35 EST; needs the team lead's yes; no whole-photo error has been read)
**What happened.** Stage 1 is done (798 photos). All controls hold but one: C1 without the camera, iBims-1, middle difference .0056 over 5 photos, limit .005 (all 179 photos .0017, limit .002). With the true camera C1 holds well: .0007, no set above .0011.

**Cause, looked for on the 179 cut control photos only** (`code/x36/diag_c1.py`, `diag_c1b.py`; `diag_c1*.jsonl`):
- The gap is in the makers' focal estimator, which is used only without the camera.
- First idea, 8-bit rounding of the cut photo: **wrong.** Unrounded photos leave iBims-1 at .0056.
- Weights of the estimator: identical to the makers' original file (0 of 200 tensors differ).
- Second idea, arithmetic of the machine: **half right.** Another number format moves the estimator by as much as the published runs differ from ours over all photos (middle .0014 and .0014) and to neither side, but on the five iBims-1 photos by only .0013 against .0055. So that set is not explained.

**Change.** R5 is read by camera. The limits stay as they are.
1. **The verdict (true camera) stands on C1 with K, C2, C3 and C4.** With the true camera the depth is fx times the network's output; the focal estimator is not used.
2. **C1 without the camera has failed and stays failed.** The two second rows (U over MoGe-2, U over the constant) lose their class: they are printed as description, with the failed control beside them, and the paper gives no verdict on the largest Depth Pro 2 without the camera on whole photos.
3. Stage 2 runs once, as frozen. No further look for the cause.

**Approved** by the team lead (for the owner, D146), 2026-12-25, before stage 2, with four conditions: (1) the verdict carries the label "after Amendment 1 (acafe75), written after a U-only control failure and before any whole-photo error was read"; (2) the rows without the camera are description only, with C1's failed value beside them; (3) stage 2 runs once, no more looking for the cause, the iBims-1 gap is reported as unexplained; (4) a blind recount of the verdict row.
