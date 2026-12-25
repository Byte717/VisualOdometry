# X_novelty: novelty and prior-work critic across D1-D6

Critic agent, 2026-12-24. No internet; nothing run, downloaded or computed. All literature is [MEMORY] with my confidence (high / medium / low); §3 names the checks.

Local check: `research_autonomy/context/online/ANSWERS.md` holds no VO answers (nearest: l.83, l.88, l.126), so every question below is open.

## 1. Cross-cutting
- **The oracle scalar is already the field's baseline.** KITTI tables usually Sim(3)/7-DoF-align mono baselines to truth before t_rel or ATE [medium-high]. Depth-fed VO still beats them in t_rel (DVSO, D3VO, DF-VO, pseudo-RGB-D) [high]. So "per-frame depth removes drift beyond one scalar" is old on KITTI. Probably missing: a *deployable* one-number control (scale once from the depth model, plus a per-camera constant) and SE(3) reporting [medium].
- **Video depth** papers score per-sequence alignment; some score metric output unaligned [medium]. A camera / sequence / frame split of a foundation metric model's log-scale error after a tuned constant, I do not recall [low confidence it is absent].
- **Our edge** is the L6 lens (tuned trivial baseline) and feeding discipline (X22). Without it, a draft is a replication.
- **Name clash:** the "DROID" licence held for the owner (`PROJECT_CONTEXT/COLLECTIVE_KNOWLEDGE.md` l.218; D20 "K9") is most likely the DROID robot dataset, not DROID-SLAM [inference].
- **Novelty risk, lowest first:** D6, D2, D4, D5, D3, D1.

## 2. Per draft

**D1 drift (KITTI, DROID, DI-scale vs scale-once).**
- Published: Yin et al. ICCV 2017, CNN depth recovers mono VO scale on KITTI [medium]; DVSO ECCV 2018, D3VO CVPR 2020 [high]; CNN-SVO ICRA 2019 [medium]; DF-VO ICRA 2020, beats ORB-SLAM2 mono in t_rel [high]; pseudo-RGB-D ORB-SLAM, Tiwari et al. ECCV 2020 [medium-high]; Metric3D v1 (ICCV 2023) / v2 (TPAMI 2024), metric depth into DROID-SLAM cuts KITTI drift [medium]; XVO ICCV 2023 and ZeroVO CVPR 2025, unaligned metric mono VO on KITTI/nuScenes/AV2 [low-medium]; DPV-SLAM ECCV 2024 KITTI table [medium].
- Risk **HIGH**: G is likely shown already, against a stronger (oracle) scalar.
- Still new: the floor. How much of depth-fed VO's leftover segment scale error equals the model's own per-sequence bias, under SE(3), against a deployable scale-once + per-camera constant, K or U stated; and whether photo-level ranking carries to trajectory scale (C_D1 fix 1).

**D2 jitter (VO to per-frame depth scale, KITTI).**
- Published: CVD (Luo 2020), RCVD (Kopf 2021); FrozenRecon ICCV 2023, per-frame scale/shift of a frozen model fitted with poses [medium]; Tiwari 2020 and GeoRefine ECCV 2022, SLAM refines depth [medium]; MegaSaM CVPR 2025, DROID-style BA with UniDepth priors [medium-high]; Align3R CVPR 2025 [low-medium]; CUT3R, VGGT (CVPR 2025) video-depth tables with per-sequence vs "metric" alignment [medium-low].
- Risk **MEDIUM**: that shared scale cuts flicker is known; a number for a metric model after a tuned constant probably is not. Internal overlap is larger: R2 A4's n-view oracle (C_D2 M1).
- Still new: drive vs frame split of MoGe-2's post-constant error with a truth-noise bracket; the realised share R of real mono VO.

**D3 controls (ARKit; share of the gain from one number; protocol flips).**
- Published: Sturm 2012; Zhang & Scaramuzza IROS 2018, alignment by sensor and sub-trajectory lengths [high]; evo; KITTI devkit. Per-keyframe scale/shift of depth priors in SLAM: GlORIE-SLAM, Splat-SLAM 2024 [low-medium]. Depth prior at start-up only: CNN-SVO [medium].
- Risk **HIGH** for protocol flips (textbook); **MEDIUM** for the one-number share (overlaps D1).
- Still new: ρ with an engine-matched anchor arm (C_D3 M1). Better as a control arm inside D1 or D6 than as a track.

**D4 loops (cross-session scale, SE(3) merges).**
- Published: Strasdat 2010 [high]; ORB-SLAM3 Atlas T-RO 2021, SE(3) merges for stereo/RGB-D/inertial, Sim(3) for mono [high]; maplab 2.0, COVINS, LaMAR [medium]; Map-free ECCV 2022, MicKey CVPR 2024, MASt3R ECCV 2024, metric scale across sessions [high for Map-free, MASt3R]; MASt3R-SLAM CVPR 2025 keeps Sim(3) as pointmap scale is inconsistent [medium]; VGGT-SLAM SL(4), VGGT-Long Sim(3) chunks [medium].
- Risk **MEDIUM**: the exact measurement may be unpublished, but 2025 design choices already point to "no", and Map-free covers relocalisation.
- Still new: a cross-session scale error budget for a frozen metric model, with planted noise and a Sim(3)-merge comparator (C_D4 fixes 1, 4). Low importance: devices needing metric maps usually have an IMU.

**D5 selfcal (VIO fixes the per-camera offset).**
- Published: VI-Depth (Wofk et al., ICRA 2023), per-frame scale/shift to VIO points then a learned scale map, on VOID [medium-high]; VOID/KBNet (Wong 2020-21), depth from motion (Valentin 2018), CodeVIO ICRA 2021 [medium]; DynaDepth ECCV 2022 [low-medium]; Prompt Depth Anything CVPR 2025, iPhone LiDAR prompts metric depth [medium]; Teichman 2013 (verified, ANSWERS.md l.88).
- Risk **MEDIUM-HIGH**: a VIO-fitted per-camera constant may be unpublished only because per-frame alignment is stronger and standard; a PASS would not be news (C_D5 M4).
- Still new: label-free per-camera calibration of a frozen foundation model vs a laser-fitted constant on unseen rooms. Needs raw device tracks with no active depth (C_D5 fix 3); MuSHRoom as described lacks them.

**D6 skeptic (pooling ceiling, NYU raw, ARKit).**
- Published: DepthCrafter, Video Depth Anything (CVPR 2025; metric VDA later [low-medium]), MonST3R ICLR 2025, CUT3R, GeometryCrafter 2025: temporal consistency, per-sequence alignment [medium]. Metric-model flicker noted qualitatively [low].
- Risk **MEDIUM**: per-frame vs per-sequence gaps exist for relative models; not, I recall, for metric models after a tuned constant with a place-level variance share.
- Still new: the variance share V (C_D6 fix 1) and the ceiling G, both against T. Cheapest novel item; no VO code.

## 3. Final online-chat questions (replace all draft and critique numbering)
Route Q-VO-1, -2 and -4 first: they decide whether D1, D3, D6 and D2 are replications.

- **Q-VO-1. Metric3D's SLAM setup.** Find, in v1 (arXiv 2307.10984) and v2 (arXiv 2404.15506) tables, appendix and code: back end and mode, sequences, metrics, how the mono baseline was scaled (Sim(3) to truth, unaligned, or once from depth), and whether the depth-fed run's global scale error is shown. *If a Sim(3)-aligned baseline was beaten:* D1's G and D3's ρ are replications; only D1's floor survives.
- **Q-VO-2. Deployable control.** Find any depth-fed mono VO paper reporting a "scale once from the depth model" or per-camera-calibrated control, or unaligned per-segment scale error. Look in Yin 2017, CNN-SVO, DVSO, D3VO, DF-VO (and its 2021 journal version), Tiwari 2020, SC-SfMLearner, XVO, ZeroVO, GigaSLAM, VGGT-Long, MegaSaM, and 2024-26 citers of Metric3D v2 or UniDepth for scale. *If yes on ≥ 10 sequences:* D1 and D3 become "not at all".
- **Q-VO-3. Unaligned KITTI drift.** Find no-scale-fit drift on KITTI 00-10 (t_rel %, %/km, or window scale ratio over 100-200 m) for ORB-SLAM3 mono without loops, DSO, DROID-SLAM mono, DPVO, DPV-SLAM. Look in DPV-SLAM's KITTI table and supplement, DF-VO, VGGT-Long. *If ≥ 2-3% per 100-200 m:* D2 stops at step 0; a D1 PASS is foregone.
- **Q-VO-4. Metric models on video.** For Metric3D v2, UniDepth/V2, Depth Pro, MoGe-2, metric Video Depth Anything, MapAnything, CUT3R, VGGT: is video depth error reported unaligned, per-sequence-scaled and per-frame-scaled, or as a within/between-sequence variance split? Which sets, how many sequences? Look in the video-depth tables of CUT3R, VDA, DepthCrafter, MonST3R, Align3R, GeometryCrafter, MegaSaM, FrozenRecon, and the MoGe-2 paper. *If shown for a MoGe-2-class model on ≥ 30 places:* D6 VO-0 and D2 step 0 are replications; narrow to V or drop.
- **Q-VO-5. Cross-session scale.** Find any 2023-26 measurement of session-to-session or loop-end scale agreement for metric-depth mono SLAM, or an SE(3) vs Sim(3) merge comparison. Quote why MASt3R-SLAM, DPV-SLAM, VGGT-SLAM, VGGT-Long chose Sim(3)/SL(4). Map-free: places per split, truth-scale source, terms. *If agreement ≤ 2% is reported, or SE(3) failure is stated:* D4 narrows to an error budget or drops.
- **Q-VO-6. VIO as calibration.** Find any paper fitting one per-device constant to a frozen metric depth model from VIO/SLAM without depth labels, compared with a truth-fitted constant and per-frame VIO alignment on unseen scenes; also ARKit/ARCore per-walk scale error vs truth. Look in VI-Depth, CodeVIO, Valentin 2018, GeoRefine, CoMoDA (WACV 2021), CL-SLAM, Prompt Depth Anything, ADVIO (ECCV 2018). *If found:* D5 is a replication. *If per-walk error > 3%:* D5's odds fall.
- **Q-VO-7. Back ends.** For DROID-SLAM, DPVO/DPV-SLAM, ORB-SLAM3, MASt3R-SLAM, VGGT(-Long), evo: licence, weight hosting, conda-free build on Ubuntu 24.04 / Python 3.12 / CUDA 12, sm_86 and sm_89 (repos, issues, forks). DROID: pure VO mode? RGB-D scale follows input depth? DPVO: depth-prior input? *If DROID will not build:* ORB-SLAM3 or DPVO is primary; *no pure VO mode:* D1 uses DPVO.
- **Q-VO-8. KITTI odometry and raw.** Form, licence, sizes (odometry colour, calib, poses; raw `image_02` + `oxts` per drive; HTTP range reads); raw drive behind each of 00-10 (I recall 00 = 2011_10_03_drive_0027, 04-10 = 2011_09_30 drives 0016-0034 [medium]); overlap with Eigen/MoGe test drives and Virtual KITTI 2 clones; OXTS accuracy and GPS outages; raw-frame coverage and scans accumulated by Uhrig 2017's annotated depth. *Changes:* the exact owner ask, units seen twice (C_D1 M3), D2's truth lag.
- **Q-VO-9. ARKitScenes raw.** Are `lowres_wide.traj` poses raw ARKit VIO or Faro-refined? Does ARKit tracking use LiDAR? Is `lowres_depth` raw or fused? `vga_wide` fps, format, bytes per video; videos per venue and same-room coverage; validation venues with ≥ 2 videos ≥ 30 s; are raw files under the licence the owner accepted 2026-12-20 (COLLECTIVE_KNOWLEDGE.md l.218)? Look in arXiv 2111.08897 and the GitHub data docs. *If refined or LiDAR-fused:* truth is not independent for D3, D4, D6-ARKit; sizes set the download ask.
- **Q-VO-10. MuSHRoom and NYU raw.** MuSHRoom: iPhone model and Polycam mode (LiDAR?); does Spectacular AI's Kinect mode use ToF depth; raw tracks or COLMAP poses scaled to them; one scale per room-device or per walk; what was ICP'd to Faro; Kinect colour undistorted? NYU raw: per-scene download, click-through, RGB-depth sync. *If either tracker uses active depth:* D5 closes. NYU access sets D6's family.
- **Q-VO-11. Training lists.** Are TUM RGB-D, EuRoC, 7-Scenes, ScanNet, NYU raw, MuSHRoom, VOID, Bonn RGB-D, ETH3D SLAM, 4Seasons, NCLT, Map-free in the training data of MoGe-2, MetricAnything, FoundationGeo, UniDepthV2, UniK3D, DROID-SLAM, DPVO, MASt3R(-SLAM), VGGT? Look in data tables, appendices, dataset configs; extend `research_autonomy/code/train_overlap.md`. *Changes:* the fresh pool; MuSHRoom in training stops D5.
- **Q-VO-12. Fresh confirmation beds.** Find open colour video with independent metric pose truth, no owner form, ≥ 30 places, outside Q-VO-11's lists. Check VBR, Brno Urban, UrbanNav, FusionPortable v2, 4Seasons, Boreas, NCLT, Map-free, DDAD val, TUM RGB-D, EuRoC: licence/form, colour, truth and accuracy, places, km, size. *If none qualifies:* every PASS stays [E]; "after the paper" at best.
