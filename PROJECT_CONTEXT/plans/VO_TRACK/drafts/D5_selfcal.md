# D5: test-time self-calibration of the per-camera size bias (VIO as a calibration signal only)

Planning draft, 2026-12-24. Design only: nothing run, downloaded or computed. Repo numbers cite their file; [ESTIMATE] marks mine; literature is [MEMORY] unless cited from ANSWERS.md.

## 1. The question
Can the scale from a device's own tracking (phone ARKit-type VIO, Kinect VIO), with no depth label, fix the per-camera log-scale offset of a frozen MoGe-2 given the true camera, on rooms that camera has not seen, as well as a laser-fitted same-camera constant and better than the tuned trivial baseline?

- **Field:** devices running metric depth usually run VIO already. One number per camera, instead of per-frame alignment to VIO points (VI-Depth [MEMORY]), keeps the model single-image. A fresh laser-truth test is unknown to me (Q-VO-3, Q-VO-5).
- **Fit with what we learned:**
  - **X18.** A same-drive anchor buys MoGe-2 +61.5% [52.3, 69.1] beyond a constant from other sets, ≤ +.0040 ln beyond a same-car one [E, P_whole, KITTI, K]: "a per-camera calibration" (`SCOPE_MEMO.md`).
  - **X22.** With K the paper's constant flips sign by set: KITTI +38.1, NYUv2 −10.8, DDAD −20.0, HAMMER −20.5 [E, whole, MoGe-2]. A global constant cannot serve a calibrated camera.
  - **R2 Gate 2.** The ensemble overestimates ARKit by 9%; views of one room share it, so pooling cannot remove it [E] (`G2_RESULT.md`). An outside metric source can; VIO devices also supply K.
  - **og R18.** Camera families hold only 3-12% of oracle log-scale variance [MEASURED] (`knowledge/older_generations.md` l.64). The prize is bounded; the test must first show an offset exists.
  - **L6.** Every claim is reported against the tuned trivial baseline (B\* in §5).

## 2. What is different
- **From vo1-vo4** (`EVALUATION_2026-12-24b_judge.json`): vo2 and vo4 anchored on KITTI's scoring truth (shared bias); vo1 re-read X18's per-drive part; vo3 needed rig height (overlaps VO-Depth E007/GPA-K). D5 uses tracking independent of the laser truth, targets the per-camera part, uses a fresh set and no rig height, and feeds the open OWNER_DECISIONS row 9.
- **From VO-Depth:** D5 trains nothing and touches none of their folders, cohorts or ground-plane work.
- **Scope (AGENTS.md §2):** the deliverable stays a single-image model plus one number per camera. Recorded tracking is used like a lens calibration; no SLAM or pose estimation is built; triangulation is Gate 2's in-scope pycolmap geometry. This eases §2, but row 9 lists "a metric source" as open, so D5 needs the team lead's scope yes (`DELEGATION.md`). Running our own VO later is X18's "different project".

## 3. Prior work [MEMORY] and lookups
- VI-Depth (Wofk et al., ICRA 2023): per-frame scale and shift to VIO points, then a learned scale map; data VOID (Wong et al., RA-L 2020).
- Video depth with poses (CVD 2020, RCVD 2021, MegaSaM 2025); metric depth inside SLAM (Metric3D v2; UniDepth with DROID-SLAM).
- Depth-sensor calibration through SLAM: Teichman et al., RSS 2013 (`ANSWERS.md` [R]). Phone tracking vs ground truth: ADVIO (ECCV 2018).

Questions for the online chat (what changes in brackets):
- **Q-VO-1:** Does MuSHRoom release raw device tracks or only COLMAP poses scaled to them; frames per walk? (Raw tracks allow a drift test.)
- **Q-VO-2:** Is MuSHRoom in the training data of MoGe-2, MetricAnything, FoundationGeo, UniDepthV2 or UniK3D? (If yes, the track stops.)
- **Q-VO-3:** Does VI-Depth compare a VIO-fitted per-device constant with a truth-fitted one across scenes? (If yes, D5 is a replication.)
- **Q-VO-4:** Published per-walk scale error of ARKit/ARCore (ADVIO tables)? (Above 3%, P(pass) falls.)
- **Q-VO-5:** Has anyone calibrated a metric foundation depth model per camera from SLAM/VIO? (Novelty.)
- **Q-VO-6:** VOID's licence and access; did our models train on it? (A second device set.)
- **Q-VO-7:** Are ARKitScenes `lowres_wide.traj` poses raw ARKit or refined against Faro? (Whether ARKit plumbing is label-free.)

## 4. Data
**(a) Usable now with no owner action.** Both sets are open with no click-through, so a download yes from the team lead suffices.

| Set | Status | Overlap | Truth / metric source | Places | Size |
|---|---|---|---|---|---|
| MuSHRoom (CC BY 4.0) | FRESH (`knowledge/data_and_benchmarks.md` l.180) | not named by the five model papers (`DATASET_CANDIDATES.md` #25); Q-VO-2 | Faro laser mesh at the device pose; iPhone Polycam (ARKit [MEMORY]) and Kinect Spectacular AI VIO | 10 rooms × 2 devices × 2 walks | 6.5 GB iPhone + reference; 20.8 GB Kinect (#25); **download** |
| ARKitScenes, 20 dev visits | [E]; all five trained on it (`code/train_overlap.md`) | listed | ARKit poses (Q-VO-7), LiDAR, Faro | 20 | on ilab3; plumbing only |

- **MuSHRoom scale.** Renders are in device scale; laser metres need the ICP scale (`data_and_benchmarks.md` l.135). Those scales were already read: iPhone .9990-1.0208, Kinect 1.0006-1.0045 (`DATASET_CANDIDATES.md` l.393). So the tracker's error is partly known (not blind). Registration error is not stated.
- **Competing use.** MuSHRoom is also the cheapest truth-vs-truth set (`COLLECTIVE_KNOWLEDGE.md` l.125); the team lead must assign it.

**(b) Needs the owner** (not for the first test):
- KITTI raw with OXTS (form; exposed).
- Aria Digital Twin (licence; ~2 spaces [MEMORY]).
- OverMaps-1K (gated; no independent truth, #8).

**(c) Excluded:** exposed (KITTI, TartanAir, ETH3D, TUM RGB-D, DDAD, NYUv2); trained on (ARKitScenes, Argoverse 2, ScanNet++); overlapping (CA-1M, LaMAR, KITTI-360; `data_and_benchmarks.md` l.78); grey cameras (EuRoC, TUM-VI, Hilti); closed or training-only (Wanderland, TruckScenes, Ropedia X2, OctoSense).

## 5. The decisive first test
Feeding: whole device frames, true device K. Tag: [F, MuSHRoom, whole, K, raw].

**CPU step 0** (after the rules freeze; no depth model):
1. Download and checksum. Commit a manifest of at most 100 frames per walk.
2. Triangulate points (pycolmap; given poses and K held fixed; reprojection < 1 px): depths d^V in device scale.
3. **Gate S0:** median ln(d^V / D^laser) must equal −ln s_icp within .005 on ≥ 36 of 40 walks; else stop at 0 GPU h. About 7 CPU h [ESTIMATE].

**GPU step** (one Slurm job, 2 GPUs, ilab3). MoGe-2 ViT-L is primary. UniDepthV2-L and MetricAnything are description only.

**Arms.**
- **B\*, tuned trivial baseline:** MoGe-2 with K and no constant, since +.0407 with K hurts, −6.7% [−9.7, −4.0] [E, whole] (X22), and a seven-set K constant is worse than none, .1029 vs .0980 [E, P_whole] (X18).
- **A2, ceiling with labels:** c_T, a laser-fitted constant for the same camera, fitted leave-one-room-out.
- **A3, the test without labels:** c_V, the same fit against d^V.
- **Description only:** c_V from the room's other walk; per-frame alignment.

**Estimand.**
- e_i = median over laser pixels of ln(D̂_i / D^laser_i), with D^laser = render × s_icp.
- e^V_i is the same, against d^V.
- c_T(r,k) = −(weighted median of e_i over camera k's other 9 rooms). c_V is fitted the same way from e^V.
- S = mean |e_i + c| over frames, then walks, rooms and cameras (each equal).
- G(A over B) = 100(1 − S_A/S_B). Δ = S(A3) − S(A2), in ln.

**Unit:** the room. Paired room bootstrap, 10,000 draws; cameras and walks move with their room. Ten clusters cover ≈ .91 at nominal 95% (X18 RULES §3).

**Marks.**
- **PASS:** G(A3 over B\*) ≥ 5% with lower end > 0, Δ upper end ≤ .010, and all controls hold.
- **KILL** (with the controls holding): G(A3 over B\*) upper end < 2%, or Δ lower end > .020.
- **PREMISE KILL** (PC1 holding): G(A2 over B\*) upper end < 5%: X18's per-camera gain is then KITTI-specific.
- **NOT SHOWN:** any other outcome.

**Controls.**
- **PC1:** add d = .03, .05 or .08 ln to one camera. G(A2 over B\*) must pass at .05, which is below KITTI's .086 [E, P_whole, K].
- **PC2:** focal × 1.15 through the model (X22 C3: × 1.10 moved depth .055-.080). G(A2 over B\*) must be ≥ 20%, lower end > 0.
- **PC3:** A3o, laser depth at the triangulated pixels, must reach Δ upper end ≤ .010; else NOT SHOWN (sampling), not KILL.
- **Negative control:** scale each room's tracking by exp(±.05 or ±.10); A3 must then fail Δ ≤ .010.
- **Circularity trap:** device-scale truth makes A3 ≈ A2 by construction; the program refuses truth without s_icp.

**Power [ESTIMATE].** Room SD of Δ ≈ .007-.02 (the iPhone ICP range, .022, alone gives ~.007). Half-width ≈ 2.26 × SD/√10 ≈ .005-.014, so Δ ≥ .035 is killable.

**GPU hours [ESTIMATE].** 4,000 frames (10 rooms × 2 devices × 2 walks × 100) × 5 runs (MoGe-2 K, U, focal × 1.15; UniDepthV2-L; MetricAnything) = 20,000 inferences. X22 ran ≈ 19,300 per GPU h (35,540 in 1.84), so ≈ 1.0 GPU h, ≈ 2 with margin. Cap 4; hard stop 8.

**Decides.** PASS: label-free calibration exists; add devices after the paper. KILL: close row 9's calibration form. PREMISE KILL: close the track. NOT SHOWN: stop.

## 6. Baselines and metrics
The first test runs no VO: the tracking is in the data. Later stages could run these on iLab (Ubuntu 24.04, Slurm); licences [MEMORY], to verify.

| Tool | Modes | Licence | Build risk |
|---|---|---|---|
| pycolmap | triangulation | BSD | low (Gate 2) |
| ORB-SLAM3 | mono, stereo, RGB-D, inertial | GPLv3 | medium |
| Basalt / OpenVINS | VIO | BSD-3 / GPLv3 | medium / high (ROS) |
| DROID-SLAM, DPVO | mono, stereo, RGB-D | BSD-3, MIT | medium; DROID trained on TartanAir [E] |
| MASt3R-SLAM | mono | CC BY-NC-SA | medium; trained on ARKitScenes [MEMORY] |

- **ATE** = sqrt(mean ‖p_t − (sRp̂_t + t)‖²) after an Umeyama fit. SE(3) fixes s = 1 and keeps the scale error; Sim(3) hides it.
- **Global scale error** = ln s from the Sim(3) fit.
- **RPE** at gap Δ = RMSE of the translation and rotation of (P_t⁻¹P_{t+Δ})⁻¹(P̂_t⁻¹P̂_{t+Δ}).
- **Scale drift** = slope of ln(estimated / true window length), per metre (per km outdoors).
- **Added:** ε_w = −ln s_icp; δ = mean |c_V − c_T|.

## 7. Risks, odds, asks
**Risks.** A weak premise (og R18: camera families 3-12%; X18's labels helped only on KITTI). Thin data: 10 rooms, 2 devices. Not blind: the ICP scales were read. COLMAP-refined poses, so only the per-walk scale is the device's. Unstated registration; wrong truth looks like model error (TB1). Novelty may be thin. It spends a fresh set.

**Odds [ESTIMATE].** P(premise) ≈ .5: offsets exist (per-set ceiling with K +13.1% [E, P_whole], X18), but leave-one-room-out is weaker. P(closure | premise) ≈ .75: Kinect ICP within .0045, iPhone up to .021. P(controls) ≈ .85. **P(first test passes) ≈ .32. P(paper-grade result in ~2 weeks) ≈ .1:** more devices are needed, and the other sets need forms, are exposed or were trained on.

**Owner:** nothing for the first test beyond a live `ilab login`; later the KITTI form, Aria licence, OverMaps terms.
**Team lead:** (1) scope yes for VIO as a calibration signal only; (2) assign MuSHRoom; (3) download yes, ~27.3 GB (or 6.5 GB iPhone-only); (4) GPU yes, ≤ 4 GPU h, one job, ≤ 4 GPUs; (5) route Q-VO-1 to Q-VO-7; (6) an X-number, two fresh reviews, freeze, blind recount.

## 8. Recommendation
**After the paper.** It is cheap (≈ 2 GPU h) and answers row 9 in its narrowest in-scope form. But it cannot change the paper, it rests on 10 rooms and 2 devices, and it spends MuSHRoom.
