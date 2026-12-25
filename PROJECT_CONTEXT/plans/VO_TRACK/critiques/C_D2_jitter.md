# Critique of D2 (VO -> depth, per-frame scale jitter)

Adversarial review, 2026-12-24. Design only. Nothing run. I read field names and counted IDs, drives and days in the X22 records. I read no outcome values. Literature is [MEMORY]. My numbers are [ESTIMATE] and use the draft's Gaussian model (E|x| = .80σ).

## Verdict
REVISE. Step 0's PASS rule brings back the reason vo4 was dropped. The GPU step cannot give the KILL it promises. "After the paper" is fine once these are fixed.

## Claims that held
- X18 P_whole, MoGe-2, K: R4c-LODO .0363, R7 +.0061 [.0029, .0100] (X18 RESULT.md l.39).
- 652 photos, 28 drives, 21 on 2011_09_26 (my count; X18 RULES.md §2.4).
- G2 numbers (G2_RESULT.md l.7-10). The vo1-vo4 reasons are quoted correctly.
- Owner asks are listed, not assumed. The VO-Depth boundary is kept. D131 sets are excluded.
- GPU arithmetic is plausible.

## FATAL
**F1. The step-0 PASS is read on the arm that truth noise inflates (vo4's drop reason).**
- A_w scores med_W e_s against T_t, so frame t's truth error τ_t drops out of A's score. T0 keeps it.
- At w = 100 most window members are more than 10 frames apart. Their τ terms are mostly independent if the truth is accumulated over nearby scans [MEMORY, Q-VO-5].
- [ESTIMATE] Inflation ≈ .80[(√(.045²+σ_τ²) − .045) + (√(.0284²+σ_τ²) − .0284)]. That gives σ_τ = .01 -> +.002 ln and σ_τ = .02 -> +.008 ln. The D bar is .010. Per-frame σ_τ is unmeasured (TB1).
- A^lo does not rescue this. It also takes out real shared model error, which is .38-.56 of photo error (COLLECTIVE_KNOWLEDGE.md l.113). The bracket can run from PASS to KILL. The decision uses A_100 alone.

**F2. The GPU decision table cannot be read as written.**
- Stored truth exists only at the 652 frames. So A_or over ±100 continuous frames is undefined, or it quietly uses raw Velodyne, a second truth. R = D(A1)/D(A_or) then compares different frames and different truths.
- The positive control (A1 removes ≥70% of a .04 plant) is itself a test of VO quality, and the KILL needs it to hold. [ESTIMATE, N_eff 8]: with σ_VO = .02 the control holds (.80) and D(A1) ≈ .0085. With σ_VO = .03 it fails (.58), so the result is "not shown". The draft's GPU KILL ("VO cannot carry scale") mostly reads "not shown".

## MAJOR
1. **Step 0 is largely answered, and its result depends on the drive mix.**
   - R2 A4: eight same-drive views cut the ensemble's |e| 28% on KITTI (U, P_cut, no constant; A_RESULT.md l.20). MoGe-2's entries already sit in `a_dimed.json`.
   - Nine drives have a median step of ≤8 frames (X18 RULES §2.4), so their windows are near-duplicates. [ESTIMATE]: (19×.0136 + 9×.0044)/28 ≈ .011 ln, at the .010 bar.
2. **The controls are weak.**
   - Power plants are iid within drives, so power is overstated.
   - "Null: residuals 0" gives G = 0 by construction. It is an implementation check (PA1).
   - The "per-drive D sd .012" behind the power claim has no source.
3. **Truth-derived scale is in the deployment arm.**
   - k_d is a laser-truth constant from 27 drives of the same car. X18 calls it "not a sensor-free constant" (RULES §5.5).
   - The draft says "uses no truth". Only the pooling step is truth-free.
   - K is primary, against the camera-unknown mission (part of why vo3 was dropped).
4. **There is no driving confirmation path.** SpatialArena is on foot, needs a click-through licence (owner), blacks out people and vehicles, and does not state its LiDAR accuracy (DATASET_CANDIDATES.md #27). ZOD and TruckDrive need forms. The odds of .05 look generous.
5. **Build and run risk is understated.**
   - iLab forbids Anaconda for non-course work (MACHINE_INVENTORY.md l.25). Conda is the usual route for Pangolin/OpenCV and for DPVO's CUDA extensions. No nvcc is recorded.
   - No rule covers ORB-SLAM3 start-up failure, tracking loss, standstill, or map resets (new scale) inside a window. Coverage reporting is missing too.
6. **Sampling mismatch.** c_s comes from sparse ORB points (textured, near, includes moving cars). e_t comes from LiDAR pixels. MoGe-2 error that changes with depth then looks like VO error.
7. **Wording.**
   - "Step-0 KILL closes jitter pooling on driving" claims too much. It covers about 11 stored frames, MoGe-2, K, one car.
   - The drafter printed one stored e, so someone else must build.
   - T1 applies +.0407 to a feeding it was not fitted on (X22).
   - MetricAnything (trained on Virtual KITTI) is in s_t.
   - DELEGATION.md already gives the team lead the VO scope yes.

## FIXES
1. PASS needs D ≥ .010 plus the inflation at σ_τ = .02 (≈ .018 [ESTIMATE]). Make A^lo a description. After the download, bound σ_τ with improved truth against raw Velodyne.
2. Primary estimand: X18's 19 metadata-kept drives. Give the 28 as a description.
3. Use AR(1) power plants (correlation lengths 0, 10, 30 frames). Rename the null an implementation check. Add a real null: windows from another drive of the same day. Source or tag .012.
4. Label k_d as a same-car truth calibration. Make T0' (+.0407, L6) co-primary.
5. GPU: score A1, A_or and R on stored frames, one truth. Plant known errors into the VO relative scales as the instrument control. Define a "VO-limited KILL" from σ_VO(100) against OXTS, with a threshold fixed in advance.
6. Pre-register window cuts at resets, a minimum number of VO points, and coverage counts.
7. Add a truth oracle at VO-point pixels to separate sampling error from VO error.
8. Before any owner ask, list the iLab toolchain and build ORB-SLAM3 once without conda (team lead's call).
9. Narrow the KILL sentence. State what step 0 adds beyond R2 A4.
10. Add lookups:
   - Q-VO-8: Does KITTI's annotated truth (Uhrig et al. 2017) cover most raw frames of the 28 drives? Size? Registration needed?
   - Q-VO-9: Do FrozenRecon, metric Video Depth Anything, MegaSaM or Metric3D v2 report per-frame metric scale error before and after scale sharing on KITTI?
   - Q-VO-10: What are ORB-SLAM3 mono's start-up and tracking-loss rates on short KITTI drives, and does it build on Ubuntu 24.04?

## Scores
Importance 4, decisiveness 3, feasibility 5, compliance 6, novelty 4.
