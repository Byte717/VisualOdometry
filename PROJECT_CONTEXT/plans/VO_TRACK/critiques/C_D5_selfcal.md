# C_D5: adversarial critique of D5 (VIO as a per-camera size calibration)

Critic agent, 2026-12-24. Read: the draft, `CONTEXT_BRIEF.md`, and the files D5 cites (X18 RESULT/SCOPE_MEMO/RULES, X22 RESULT, R2 G2_RESULT, `DATASET_CANDIDATES.md` #25, `knowledge/data_and_benchmarks.md`, COLLECTIVE_KNOWLEDGE, RULES, DELEGATION, the 12-24b judge file). Nothing run. Nothing computed from stored records. Literature is [MEMORY].

## Scores (1-10)
Importance 3 · Decisiveness 2 · Feasibility 7 · Compliance 6 · Novelty 2

## Fatal flaws
**F1. The label-free arm is already read, so the GPU step tests no VIO.**
- MuSHRoom poses are "COLMAP poses scaled to the device's own tracking". The only device-vs-laser link is the ICP scale: one per room and device, 20 in all (`DATASET_CANDIDATES.md` l.388-396).
- If Gate S0 passes, d^V ≈ D^laser / s_icp. Then e^V_i − e_i = ln s_icp(r,k) plus a sampling term (sparse triangulated pixels vs dense laser pixels).
- So c_V − c_T is, apart from that sampling term, a median of the other rooms' ln s_icp. Those values were read before any rule. Each is at most ln 1.0208 ≈ .021 (iPhone) or ln 1.0045 ≈ .0045 (Kinect).
- S = mean |e + c|, so |Δ| ≤ |c_V − c_T|. The KILL "Δ lower end > .020" can then fire only through pixel sampling, which is a depth-model effect, not a VIO effect. The PASS side of Δ is mostly fixed in advance too.
- Nothing about VIO is left to learn. The draft lists "not blind" as a risk. In fact it is the whole result. The [F] tag would mislead.

**F2. The G kills cannot be read at 10 rooms, and the controls are circular.**
- The draft gives power for Δ only, none for G.
- X18 Test A gains at 19 drives had half-widths of about 8-14 points (−9.0 [−23.3, +4.2], +52.8 [41.4, 62.4], +61.5 [52.3, 69.1]; [E, P_whole, K], `X18 RESULT.md`). At 10 rooms: × √(19/10) ≈ 1.4, so about 12-19 points [ESTIMATE].
- With a true G near 0, "upper end < 2%" (KILL) or "< 5%" (PREMISE KILL) needs a point estimate of roughly −10 or worse. A null world ends NOT SHOWN.
- PC1 plants a per-camera constant and checks that a per-camera constant recovers it. That is an implementation check, not power (PA1). PC2 does the same through the focal. The negative control moves Δ by the planted shift by construction (same bound as F1). No control tests A3 against a realistic unknown.

## Major flaws
- **M1. The "VIO" is probably not VIO alone [MEMORY].** Azure Kinect is a ToF RGB-D camera. Spectacular AI's Kinect mode may use that depth. The MuSHRoom iPhone may be a LiDAR model, with Polycam using it. If so, the metric source is an active depth sensor, and the claim about "devices that run VIO" does not follow. The trivial label-free baseline then becomes "fit the constant to the device's own depth". Missing (Q-VO-8, Q-VO-9).
- **M2. Camera vs set vs truth.** c_T is fitted on 9 rooms from the same set, scanner and pipeline. It absorbs any MuSHRoom-wide offset, including truth error (TB1; registration error "not stated", #25). With 2 devices, "per-camera" is not identified. Add a pooled-device constant arm. If it matches A2, the gain is set-level.
- **M3. Selective premise.** D5 cites +61.5% and the per-set ceiling +13.1 [E, P_whole, K]. It omits that five real labels per set gave −2.7 [−10.1, +3.2] over R4 on seven sets, and helped only on KITTI whole, +31.2 (`X18 RESULT.md` Test B, [E, P_whole, K]). og R18 puts camera families at 3-12% of variance. P(premise) ≈ .5 looks generous.
- **M4. The field's standard use of the same signal is "description only".** That use is per-frame scale (and shift) alignment to VIO points (VI-Depth [MEMORY]; phone depth-from-motion such as ARCore [MEMORY]). A per-camera constant uses the signal more weakly, so a PASS would not be news. By L6's spirit, per-frame alignment must be a scored competitor.
- **M5. Known camera.** The judge dropped vo3 partly because it needs "a known camera", "outside the camera-unknown mission" (`EVALUATION_2026-12-24b_judge.json`). D5's B\*, A2 and A3 all use K. §2 never answers this.
- **M6. Pseudo-replication.** s_icp is per room-device (20 values), not per walk (40). Gate S0's "36 of 40 walks" and the "other walk" arm count one scale twice. The two walks probably share one COLMAP model (Q-VO-10).
- **M7. Off-brief and costly.** No VO is run, and ATE/RPE/drift appear only in §6. RULES.md §3 says "MuSHRoom is kept fresh". Scoring three depth models on it exposes it, for a side question that assumes a known camera. Its better use needs no model: the truth-vs-truth audit (COLLECTIVE_KNOWLEDGE l.131, l.190).

## Minor
- Citation drift: COLLECTIVE_KNOWLEDGE "l.125" is l.131; DATASET_CANDIDATES "l.393" is l.396.
- Kinect colour has lens distortion. Whether frames are undistorted is unknown (Q-VO-11). A pinhole K on distorted whole frames is a feeding error.
- The weights of the "weighted median" are undefined. Ten clusters cover about .91 at nominal 95% (X18 RULES l.42). Widen the intervals or use t.
- FIORD (exposed) comes from the same group and scanner, so a shared truth pipeline is possible (#25).
- Rolling shutter: probably small for slow walks in static rooms. Say so.

## What holds
- GPU arithmetic checks: 35,540 / 1.84 ≈ 19,300 inferences per GPU h (X22 RESULT l.3, brief), so 20,000 inferences ≈ 1.0 GPU h.
- Sizes match #25: 3.85 + 2.66 ≈ 6.5 GB, plus 20.8 GB for Kinect.
- Owner asks are correctly limited to a live `ilab login`. The scope yes goes to the team lead (DELEGATION.md).
- VO-Depth folders are untouched. Gate S0 and PC3 are good cheap checks.

## Fixes
1. Drop the GPU step as a VIO test. Move Gate S0 (CPU, no depth model) into the TB1 truth-vs-truth audit. Report the s_icp closure bound as known and not blind.
2. If the premise matters, run it as what it is: a known-camera depth question on fresh rooms. Score a pooled-device arm, a device-depth baseline and per-frame alignment. Before the freeze, plant offsets with real room scatter and show that KILL is reachable at 10 rooms. Otherwise keep MuSHRoom fresh.
3. A real VIO calibration test needs four things: raw per-frame device tracks (not COLMAP-refined), no active depth in the tracker, independent laser truth, and enough places. The repo's own note says 71-502 places to read a 5% gain (COLLECTIVE_KNOWLEDGE l.124). No such set is known on disk or open.
4. Send Q-VO-8 to Q-VO-12 before any rules are written.

## Questions for the online chat
- **Q-VO-8:** Which iPhone model and Polycam mode did MuSHRoom use? Does its track scale come from LiDAR?
- **Q-VO-9:** Does Spectacular AI's Azure Kinect mode use the ToF depth in tracking?
- **Q-VO-10:** Is MuSHRoom's device scale one per room-device, shared by both walks? How was it moved onto the COLMAP poses? Which geometry was ICP-aligned to the Faro mesh?
- **Q-VO-11:** Are MuSHRoom's Kinect colour frames undistorted?
- **Q-VO-12:** Check CodeVIO (ICRA 2021), depth-from-motion for phone AR (Valentin et al., 2018) and GeoRefine (ECCV 2022) [MEMORY]. Does any of them fit a per-device constant to a metric depth model from VIO?

## Critic's recommendation
Not at all as written. Keep only CPU Gate S0, inside the TB1 audit.
