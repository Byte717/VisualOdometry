# LENS-1 step 0: does mirror-padding the whole KITTI photo to 2:1 (P2) bring its window error with the true camera to the cut photo's? Rules written 2026-12-25 00:20 EST, before the number is computed

**Approved** by the team lead's triage of cycle 1 (2026-12-25): step 0 only, free, from X23's committed records. Step 1 (.25 GPU h) is held. The team lead is asked only if step 0 clears the floor.

**Where this lives.** Kept here in `research_ideas/` and not committed until the owner says the team lead's approval may cover work beyond X23 and X24. The owner's direct delegation in this chat covered only X23 and X24. The team lead asked for `research_autonomy/experiments/LENS1_wide_feed/`.

**Data.**
- X23's records, `research_autonomy/experiments/X23_crop_mechanism/records/records.jsonl` (commit 955dfc7).
- MoGe-2 (normals), X17's 40 KITTI photos, 28 drives. Arms: T (turned whole photo), L (cut to 2:1), P2 (T mirror-padded at top and bottom to 2:1, all content kept), RL and RC (G6's two re-crops of T).
- [E], one model, one camera.

**Already known before writing this.** X23's analysis printed v (the implied view) for P2: it does not move toward L, it moves the other way (P2 - T in v +.18, against L - T -.17). The window error with K for P2 has not been looked at.

**Quantity.**
- e_K is the window error with the true camera: the median of ln(pred/truth) on L's window, with the K shift solved on the window (`win.L.e_K`).
- Drive-equal mean over the 40 photos.
- 95% interval from 10,000 redraws of the 28 drives, seed 20261225, paired by photo, as in X23.
- **Description:** each arm's frame-wide error with K (`frame.e_K`, X17's score on the arm's own truth pixels). It covers other pixels, so it is not the mark.

**Effects.**
- cut = L - T.
- Δ_P2 = P2 - L.
- move = P2 - T.
- **Floor** F = the larger of |RL - L| and |RC - L|, in e_K (drive-equal means). These are the moves made by resampling or re-cropping alone; G6's .39 degree is the same floor in v.

**Marks, fixed now.**
- **Unreadable:** |cut| is at most 3F. Step 1 is not asked for.
- **Shape-like:** all of the following hold. Then the team lead is asked about step 1.
  - |Δ_P2| ≤ .015 (the filed rule);
  - move's interval excludes 0;
  - |move| > 3F.
- **Not shape-like:** |Δ_P2| > .015 and Δ_P2's interval excludes ±.015. Step 1 stays held, and its forecast drops.
- **Not decided:** anything else.

**Not concluded either way.**
- P2 is unusual input (padding, R4.A) and gets fewer tokens per pixel (14.6 against 11.4), so a resolution change rides along.
- RC already misses G6's limits, which counts against reading small differences as shape.

## Result (computed once, 2026-12-25 00:23 EST; `step0.py`, `step0.out.txt`)
**NOT SHAPE-LIKE: step 1 stays held.**

| e_K on L's window (drive-equal mean) | T (whole) | L (cut) | P2 (padded to 2:1) | RL | RC |
|---|---|---|---|---|---|
| | -.0820 | +.0063 | +.0735 | +.0058 | +.0032 |

- cut = L - T: +.0883 [+.0785, +.0981].
- Δ_P2 = P2 - L: +.0671 [+.0544, +.0803]. This is outside ±.015, and its whole interval lies beyond it.
- move = P2 - T: +.1555 [+.1433, +.1677].
- The floor F is .0032: RL - L -.0005, RC - L -.0032. So |cut| is 28 times F and readable.
- **Padding to 2:1 does not land on L; it overshoots.** It moves the K-mode window error 1.8 times as far as the cut and in the same direction, from too near (-.082) to too far (+.074).
- The 2:1 shape with all content kept does not reproduce the cut's error. Mirror padding is unusual input and lowers the resolution (14.6 against 11.4 pixels per token), so this says nothing clean about shape either way. That fits X23's view numbers, where P2 narrows the view (+.18 in v).
- **Description:** frame-wide e_K, each arm on its own truth pixels: T -.0849, L +.0063, P2 +.1164.
- **What it changes:** LENS-1's step 0 gives no reason to spend step 1's .25 GPU h on a pad arm. If step 1 were ever run, its forecast for "the feed makes the near bias" drops. The team lead decides.

**Closed by the team lead, 2026-12-25:** LENS-1 ends at step 0. Step 1 is not approved and no GPU is spent. The padding and resolution caveat above stands. This folder stays uncommitted until the owner answers the scope question; this chat commits only when the owner says so.
