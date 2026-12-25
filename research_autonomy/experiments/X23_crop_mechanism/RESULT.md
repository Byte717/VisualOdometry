# X23, result: no verdict on content against shape. Gate G6 fails (.39 degree against .1 allowed), and the fills' pattern also reads "not decided" by the frozen marks. The step-0 identity holds on the full map, where it mainly checks that the map behaves as a pinhole at its own focal.

2026-12-25, about 00:40 EST. One fresh checker recounted every number from the records with its own script (`check/`); all agree, and its wording fixes are taken over.
- **Rules:** `RULES.md`, frozen in commit 30e3843 (sha256 9a3d0b34...) before any run.
- **Model and photos:** MoGe-2 (moge-2-vitl-normal, X17's file) on X17's 40 KITTI photos (28 drives, 5 days). [E]: a description for this model, these photos and this cut only. It is never the cause of the whole-photo constant harm or of the other models' shifts.
- **Self-test:** 158/158 on the Mac (OpenCV stand-in) and 157/157 on the cluster with real OpenCV (`code/selftest_cluster.out.txt`). The Mac-only check of the stand-in does not apply on the cluster.
- **Step 0:** cluster CPU (`step0.out.txt`), description only.
- **Step 1:** Slurm job 2108479 on ilab3, NVIDIA RTX 4500 Ada, torch 2.11.0+cu128. 480 passes, 135.7 s of network passes (hard stop 240), 256 s by the clock, 4 min 30 s allocated: .075 GPU h of the .15 cap.
- **Analysis:** `code/x23_analyze.py` run once on the records (`analyze.out.txt`, `analyze.json`). `records/records.jsonl` has the same SHA-256 (3c459363...) on the cluster. The maps (279 MB) stay on the cluster.

## Gates
| Gate | Result |
|---|---|
| G1, photos equal X17's | holds, 40 of 40 |
| G2, X23's T and L against the in-job rerun of X17's T36 and Lp | holds: largest differences 0.0000 degree and .00000 |
| G3, ID's input equals T's | holds, 40 of 40 |
| G4, the window solve on the whole of T against MoGe's own infer() | holds: fov 0.0000 degree; depth relative 1.2e-7 (U) |
| G5, focal x1.10 moves the window error by +.04 to +.11 | holds: T +.0857, L +.0891 |
| **G6, RL (T resampled onto L's grid, L's tokens) against L, implied view on L's window** | **FAILS**: largest 1.316 degrees (allowed .5), drive-equal mean -.385 (allowed .1) |

- By RULES §4, without G6 there is no verdict.
- **Size of the miss.** In v, RL - L is +.0074 [+.0048, +.0100], against a cut of -.1657. RL gives 63.43 degrees on L's window against L's 63.82, so it carries about 95% of the cut's 8.2 degrees.
- **Why the miss, a reading only, not tested.** The second review (`research_ideas/x23_crop_mechanism/review_r2/`) warned of exactly this: RL has one more bilinear resampling than L, and the .1-degree mean limit was not calibrated for the blur a real network may read. RC (no resampling) is closer, but it would also miss both limits (largest .918 degree, mean -.133; RC - L in v +.0026). So resampling may not be the whole explanation.
- **Cross-GPU description** (not a gate): the in-job reference against X17's stored A6000 values gives fov U at most .0049 degree and X17's score at most .00008. No photo is beyond the tolerances, so X17's numbers repeat on this card.

## Step-0 identity: the mark holds; on the full map it is a near-consistency check
- **Full map, step 1:** R = drive-equal mean D_obs / mean D_pred.
  - T: 1.000 [.999, 1.001], D = +.273 m. L: 1.000 [.999, 1.000], D = +1.826 m.
  - Identity holds overall, on 2011_09_26 alone, and with each day left out.
- **This is a near-consistency check, not a strong test.**
  - D_pred runs MoGe's shift solve with the true focal on points rebuilt as an exact pinhole at the U focal. infer() in K runs the same solve on the network's own x, y, z (moge v2.py l. 301).
  - R = 1.000 shows that the map's departure from that pinhole does not move the drive-equal shift.
  - So, for MoGe-2 on KITTI, the metres K adds over U are reproduced by MoGe's shift solve from the U focal error. The team lead asked RESULT to say "by construction"; the checker showed it is not quite that, so it is put this way instead.
- **Stored points, step 0, description:** R about 1.09 to 1.10. W36 is 1.094 [1.028, 1.266], so the [.8, 1.2] rule reads "not decided". L36 is 1.101 [1.061, 1.141]. Those points miss the top rows, which the reviews showed biases R upward.

## Description (no verdict; the frozen marks read "not decided" even apart from G6)
Implied view on L's window, drive-equal mean, in degrees (true 54.40):

| T | L (cut) | SW (same-camera sides) | MI (mirrored sides) | GR (grey sides) | HC (height cut) | RC | RL | P2 | P43 |
|---|---|---|---|---|---|---|---|---|---|
| 55.62 | 63.82 | 54.92 | 46.78 | 52.99 | (on HC's own pixels; see below) | 63.68 | 63.43 | 47.67 | 37.91 |

**Primary estimand v = ln(f_window/f_true).** The cut is -.1657 [-.1762, -.1555], a wider view.
- **SW:** share -.09 [-.16, -.01], "low". Same-camera sides keep the whole photo's view.
- **MI:** share -1.22 [-1.41, -1.03], "middle". Mirrored sides move the view the other way, much narrower (+.2016).
- **GR:** share -.35 [-.43, -.27], "middle". Grey sides move it slightly narrower (+.0572).
- **Verdict 1 by the frozen marks: not decided.**
  - H-shape predicts MI about 0, and MI moves strongly. Shape fails only on MI; its SW and GR predictions hold.
  - H-content-camera predicts MI and GR moving toward the cut, and both move the other way.
  - Taking the sides' content away (GR) does not widen the view as the cut does.
- **Height cut** (description, it never changes the answer): D_H +.1463 [+.1292, +.1646], rho -.88 [-1.02, -.76], label "opposite direction". In MoGe's own unit rho' is +.65 [+.59, +.73]. The table of predictions puts "v linear in ln(aspect)" at +.73, an aspect law in MoGe's unit at -1.00, and content in the sides only at +.10. The label names a pattern, not a cause: content in the rows the height cut removes fits it too.
- **P2 and P43** (mirror-padded to 2:1 and 4:3, description): they do not move v toward 0. They narrow the view strongly (+.18 and +.44), but their resolution also changes (14.6 and 17.9 pixels per token, against 11.4).
- **Secondary quantities** (ln m; e in U, K and the x1.10 control): printed in `analyze.out.txt`, all "not decided".

- **Secondary quantities do not repeat this pattern.** For ln m the SW share is +3.22 ("high"), for e in U +1.39, and for e in K -1.10.
- **The primary shares hardly change** on 2011_09_26 alone (-.08, -1.19, -.35), or without the 4 photos whose SW donor is from another day (-.09, -1.21, -.34).

**Not concluded.** The run gives no answer to content or shape for MoGe-2 on KITTI. The numbers above are a description: G6 failed, and the fills' pattern fits none of the three frozen hypotheses.
- **What the paper may use (team lead, 2026-12-25):** the five implied-view numbers on L's window (T 55.62, L 63.82, SW 54.92, MI 46.78, GR 52.99; true 54.40), as description only, labelled "untested, G6 failed".
- **One untested reading:** the view guess depends on what the frame holds and on its shape. X23 does not separate these. The height cut also removes rows, and MI, P2 and P43, which all narrow the view, all add mirrored pixels.

## What this means (the team lead and the main lead decide; I write no paper text)
- X23 does not explain the crop effect. The paper's wording stays as X22 and X17 put it: "the cut" for MoGe-2 on KITTI, "the feeding" elsewhere.
- For MoGe-2 on KITTI, on T and on L, the metres that K adds over U are reproduced by MoGe's shift solve from the U focal error (a near-consistency check).
- **The team lead closed X23 as NO VERDICT, with no retest.** The resampling floor (.39 degree) is the same size as the effects it would have to separate, and no paper sentence depends on the mechanism: the feeding flip itself is measured (X17, X22).

## Forecast against result
| Forecast | Result |
|---|---|
| Identity holds (75%) | holds (a near-consistency check on the full map) |
| Content, camera level (45%) | no verdict |
| Content, scene level (10%) | no verdict |
| Shape (20%) | no verdict |
| Not decided (25%) | no verdict; verdict 1 also reads "not decided" |
| Height against width: opposite direction (30%) | yes, as description |

## Departures from the plan
None in the run. The G2 rule was changed before the freeze, at the team lead's request, because rlab7 was taken.

## Files
- **Rules and programs:** `RULES.md`, `NOTES.md`, `code/` (the Mac self-test output is in `code/selftest_out_mac/`, the cluster's in `code/selftest_cluster.out.txt`).
- **Step 0:** `step0.out.txt`, `step0.jsonl`.
- **Step 1:** `job.out.txt` (the Slurm log), `records/records.jsonl`.
- **Analysis:** `analyze.out.txt`, `analyze.json`.
- **Elsewhere:** the drafts, three reviews and repairs are in `research_ideas/x23_crop_mechanism/`; the maps are on the cluster in `results/x23/step1/maps/`.
