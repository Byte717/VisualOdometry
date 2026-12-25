# X32 brief (relayed by the team lead, 2026-12-25; the owner's words verbatim)

"Owner reopened 2026-12-25: test "backward threading" compression. Ultracode OFF; lean (RULES §10–12).
Goal: show whether a frozen depth model can be compressed ≥25% (no quantization) with little loss, if per-layer gradient size ("where learning happened") decides what to keep and what to thread back onto other layers.
0. Read first, ≤15 min: the closed record of "backward threading" and "seed + low-rank" from 12-24 (grep research_ideas/, reasonedIdeas/, research_autonomy/DECISIONS.md). If the owner's mechanism differs from the arms below, follow the owner's and say how.
1. Model: MoGe-2 ViT-L, frozen. Calibration: 64 photos from a development split of an exposed set; held-out: 200 other photos from other places. Fix both before any number.
2. Signal per layer: Fisher score (mean squared gradient of the depth loss) on the calibration photos. Print the layer ranking.
3. Arms, all at the same parameter count (−25% of the encoder): A. Gradient-weighted: low-rank SVD, with rank given in proportion to the layer's score. B. Threading: layers with the lowest scores reuse (tie to) a higher-score neighbour's weights, with a cheap per-layer scale or low-rank delta. Controls: C uniform rank; D inverse allocation; E random allocation (3 seeds).
4. Metric: held-out AbsRel and mean |ln scale|, true camera given and not given. Protocol printed beside every number.
5. Pass: A or B beats C by ≥10% relative error at equal size, and D is worse than C (which shows the signal matters). Kill: A and B are within noise of E.
6. Only if 5 passes: ≤0.5 GPU h of distillation from the full model to the best arm. Report the recovery.
Caps: ≤1.5 GPU h on iLab, ≤5 GB, rules committed before the run, one fresh reviewer, a blind recount of the pass/kill numbers only.
Boundaries: never edit VO-Depth files (RULES §6b), but add one line to PROJECT_CONTEXT/FOR_VO_DEPTH.md, since this overlaps their goal of a 25%-smaller model. No online search; route novelty questions (Fisher-weighted SVD and layer tying are known) to the lookups chat. Report to the team lead in ≤8 lines."

Team-lead notes (same message, summarised):
1. Settle in step 0 whether the owner's words mean the feedback form (feeding a later layer's output back into an earlier one) or weight tying. If the feedback form, define B as that at equal parameters and keep weight tying as B′ if cheap.
2. The held-out 200 must come from real places other than the 64.
3. Fix "noise" for the kill before the run.
4. Folder: research_autonomy/experiments/X32_backward_threading/.
5. The lead added the FOR_VO_DEPTH line.
6. Ultracode off; team rules §10–12.
