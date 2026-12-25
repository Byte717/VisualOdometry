# D2: VO -> depth, per-frame scale jitter

Planning draft, 2026-12-24. Design only; nothing run, downloaded or committed. One stored line (one photo's e) was printed while checking field names; no aggregate was computed from stored records. Literature [MEMORY]; own numbers [ESTIMATE] with arithmetic.

## 1. The question
**Beyond one tuned constant, how much of MoGe-2's per-frame metric size error on driving video is frame-to-frame jitter that scale shared across frames by monocular VO removes: first with perfect relative scale on stored records, then with real VO?**
- Field: video and robot users see many frames of a place. If per-photo scale error is mostly jitter, cheap VO pooling makes any single-image model a steadier metric sensor; if it is shared within a place, VO cannot help.
- X18 bounded the per-drive offset, not the jitter. MoGe-2, true camera (K), whole photos (P_whole), KITTI, 19 drives: same-car constant R4c-LODO .0363 ln; a perfect per-drive offset (R7) buys .0061 [.0029, .0100] (X18 RESULT.md). So ~.030 ln (.0363 − .0061), 83% of the post-constant error, lies within drives, unbounded.
- og R18: 62-80% of per-image oracle log-scale variance lies between views of one scene; ICC within ARKit visits .13-.26 (research_reset/PREVIOUS_RESEARCH_REVIEW.md §2.5).
- R2 Gate 2, nearest precedent: SfM-shared size (L2), whole scene, no constant, ensemble, unknown camera (U), [E]: ARKit video .109 -> .111, ETH3D indoor .093 -> .066, AV2 .026 -> .134 (G2_RESULT.md). ARKit failed on a shared 9% bias, AV2 on SfM focals. A constant removes shared bias; pooling after it is untested (L6). X22: feeding changes verdicts, so every number names feeding and camera.

## 2. What is different from vo1-vo4 and VO-Depth
- vo1 quoted R7, which removes each drive's offset with that drive's truth. D2's estimator uses no truth: it averages the model's own per-frame scales, linked by relative scale. Deployable once VO exists; truth only scores.
- vo2 tested whiteness on 9 short drives, truth correlated at its lags. D2: 28 drives, fixed frame windows, a truth-noise bracket, power and null plants, one live decision (ask the owner for KITTI raw and a scope yes, or not).
- vo3: no ground plane, no rig height. vo4: no general "fusable" claim; one estimator, its ceiling, the share real VO realises.
- Gate 2 L2 had the same estimator (median r_j − r_i). D2: after the constant; sequential VO at fixed intrinsics, not SfM self-calibration; windows; MoGe-2 alone; ceiling first.
- VO-Depth trains a small single-image model. D2 trains nothing, reads none of their folders, plans no plane audit.
- Honest: no paper or mission decision waits on this today.

## 3. Prior work [MEMORY] and lookups
- Consistent video depth (Luo et al. 2020, Kopf et al. 2021, DepthCrafter, Video Depth Anything 2025): relative depth, consistency metrics. Depth in VO/SLAM: CNN-SLAM, DVSO, D3VO, DF-VO, pseudo-RGB-D SLAM; Metric3D v2 (DROID-SLAM + metric depth cuts KITTI scale drift); MegaSaM; MASt3R-SLAM; VGGT-based SLAM. The reverse, VO -> per-frame depth scale scored against a calibrated baseline, I do not recall [unsure].
- Q-VO-1: Find per-frame metric depth error of a zero-shot metric model before/after VO/SLAM scale sharing, against per-dataset calibration (Metric3D v2, MegaSaM, metric Video Depth Anything, their citers). A gain ≥10% beyond calibration makes D2 a replication: drop or reframe.
- Q-VO-2: KITTI raw: registration needed? Zip sizes of the 28 drives; image_02 alone by HTTP range? Sets the owner ask and cap check.
- Q-VO-3: Published mono relative-scale drift over 100-200 m on KITTI (ORB-SLAM3 without loop closure, DPVO, DROID-SLAM). At ≥2-3%, stop after step 0.
- Q-VO-4: Licences and builds of ORB-SLAM3, DPVO, DROID-SLAM, VGGT weights, evo. Picks the primary VO.
- Q-VO-5: KITTI improved truth (Uhrig et al. 2017): scans accumulated per frame, at which offsets? Sets the lag where truth error is shared.
- Q-VO-6: DDAD: val-only download, size, licence, click-through, front camera at 10 Hz with LiDAR? An owner-free set where MoGe-2 is test only.
- Q-VO-7: Any open post-2025 continuous video set with laser/LiDAR depth and poses, outside the five models' training, no form? The only fresh confirmation path.

## 4. Data
**(a) Usable now, no owner action**
- research_autonomy/results/x22/records.jsonl.gz (committed, sha256 ea51f211..., X18 RESULT.md): KITTI 652 whole photos, 28 drives (Eigen test split [MEMORY]), U and K, five models; fields e, fov, fov_true, id (frame number), place [E]. MoGe-2 test only (code/train_overlap.md). Truth: accumulated Velodyne LiDAR [MEMORY]. Counted from IDs: 12-25 frames per drive; pairs within 10/30/100 frames: 431/1,435/3,517; spans 11-4,354 frames, sum 17,269. Same file: HAMMER, 775 trajectory frames in 7 scenes [E], description only. errors_44runs.npz gives P_cut.
- R2 A4 holds a no-constant, random-subset n-view oracle (a_dimed.json "views"; U, P_cut); ensemble, 8 views: KITTI −28% (A_RESULT.md). MoGe-2 values not read.
- iLab, survival [OPEN]: Gate 2 per-frame labels.jsonl (ARKit video 20 x 40 frames over 20 s; AV2 20 x 40) [E, trained on].
- Download, team-lead yes suffices: full front-camera streams of the 20 AV2 dev logs (open S3, as prep_video.py did), ~8 GB [ESTIMATE: (300 frames x .5 MB + 150 sweeps x 1.5 MB) x 20]. [E], trained on: VO rehearsal only.

**(b) Needs the owner**
- KITTI raw for the 28 drives, with OXTS GPS/IMU (RTK [MEMORY]): registration form. Matched to stored truth: the decisive set. ~21,000 frames, 20-90 GB [ESTIMATE: span 17,269 + drive ends; ~.9 MB/frame image_02 only, ~4 MB/frame whole zips].
- Fresh confirmation, after a pass only: SpatialArena VideoDepth (HF agreement; LiDAR depth, LiDAR-SLAM poses, ~14 sites, 49.7 GB; DATASET_CANDIDATES.md); ZOD or TruckDrive (forms).

**(c) Excluded:** TartanAir (exposed, synthetic, MoGe-2 and DROID-SLAM training); Virtual KITTI 2; KITTI-360 (KITTI's city); TruckScenes, Wanderland (D131); Newer College, Hilti-Oxford (reserved places); SANPO (D31); OctoSense; the stored DDAD copy (mixed cameras). All usable data is [E]: D2 can reject or limit, never establish.

## 5. The decisive first test
Model: e_t = median ln(pred/truth) = b_cam + b_d + n_t − τ_t (camera, drive, frame jitter, truth error).

**CPU step 0** (stored records; minutes of CPU; ~1 agent-day with rules, two reviews, blind recount)
- Gate: reproduce X18 P_whole MoGe-2 K: R4c-LODO .0363 and R7 drop .0061 on its 19 drives (±.0005).
- Arms (KITTI, MoGe-2, K, P_whole primary; P_cut, U, four peers described):
  - T0, tuned trivial baseline: ε_t = e_t + k_d, k_d = weighted median of −e over the other 27 drives; T0' uses the paper's +.0407.
  - A_w, oracle pooling: ε_t = median_{s∈W_w(t)} e_s + k_d; W_w(t) = stored frames of t's drive with |f_s − f_t| ≤ w; w = 100 primary; 10, 30, whole drive, past-only described.
  - A_w^lo, truth bracket: add back s_t − median_W s, s_t = five-model mean of (e_t − drive median); shared jitter is treated as truth error.
- Estimand: S = (1/28) Σ_d (1/n_d) Σ_t |ε_t| (ln); G = 100(1 − S(A)/S(T0)); D = S(T0) − S(A). Unit: drive; 10,000 paired drive draws; by day as sensitivity (21 drives on 2011_09_26).
- **PASS:** A_100: G ≥ 15, lower end > 0, D ≥ .010 ln (KITTI truth doubt). **KILL:** G upper end < 10 or D upper end < .010, power control holding. Else not shown: stop.
- **Power control:** residuals replaced by iid N(0, σ_p²), σ_p set so expected D = .015 on the counted windows; ≥160 of 200 plants pass. **Null:** residuals 0, offsets kept: |G| ≤ 1. Described: residual semivariogram by lag (≤10, 11-30, 31-100, >100 frames).
- Expectation [ESTIMATE, Gaussian, E|x| = .80σ]: σ_n ≈ .030/.80 = .038; total .0363/.80 = .045, so σ_b ≈ √(.045² − .038²) ≈ .025. Eight effective frames per window: .80√(.025² + .038²/8) = .023, D ≈ .014, G ≈ 37%; two: D ≈ .007. Power: per-drive D sd .012 gives SE ≈ .0023; D = .005 reads KILL, .015 PASS.

**GPU step** (after a step-0 PASS and the owner's KITTI raw; one ilab3 job, 4 GPUs, ≤ 8 GPU h)
- Parity gate: MoGe-2 on raw frames reproduces X22's e at the 652 frames (median |Δe| ≤ .001).
- Arms, scored on the 652 frames, VO on all raw frames: T0; A1 = T0 + real-VO pooling: c_s = median over VO points of ln(P_s/z_VO), P'_t = P_t exp(median_W c_s − c_t), W = ±100 frames, MoGe-2 on every 2nd frame; A_or = same windows, truth relative scale; realised share R = D(A1)/D(A_or). Camera-unknown chain, co-reported: T1 = MoGe-2 at its window-pooled own focal + .0407; A1U = T1 + VO at that focal.
- **PASS:** A1 over T0: G ≥ 10, lower end > 0, D ≥ .010, controls hold. **KILL:** G upper end < 10 or D upper end < .010, positive control holding. Else not shown.
- **Positive control:** plant η_t ~ N(0, .04²) in each frame's scale (shifts e_t and c_t alike; CPU only); A1 must remove ≥70% of what A_or removes. **Negative:** VO ratios taken 50 frames off; G upper end < 5.
- GPU h [ESTIMATE]: (17,269 + 28 x 200) ≈ 22,900 frames / 2 x 3 settings (K, U, U pooled focal) = 34,400 runs; X22 did 35,540 in 1.84 GPU h; at half speed for ViT-L, 3.6; DPVO ~.3; ORB-SLAM3 on CPU. Plan 5, cap 8.
- Decides: step-0 KILL closes jitter pooling on driving (a bounding sentence for the paper). GPU PASS [E] justifies a fresh confirmation and a VO-track request. GPU KILL: the jitter exists but mono VO cannot carry scale precisely enough.

## 6. Baselines and metrics
| VO | Licence [MEMORY] | iLab build risk |
|---|---|---|
| ORB-SLAM3 mono (primary) | GPL-3.0 | medium: Pangolin, OpenCV, Eigen in user space |
| DPVO (fallback) | MIT | medium-high: CUDA extensions |
| DROID-SLAM | BSD-3 | high: CUDA build, memory |
| pycolmap sequential | BSD | low: ran in Gate 2; slow |

- ATE: RMSE of ‖q_i − (sRp_i + t)‖ after Umeyama; SE(3) (s = 1) keeps scale error, Sim(3) hides it; both reported.
- RPE(Δ): E_i = (Q_i⁻¹Q_{i+Δ})⁻¹(P_i⁻¹P_{i+Δ}); translation RMSE, mean rotation; Δ = 1 s and 100 m. KITTI t_err (%), r_err (deg/100 m) on 100-800 m segments where drives allow.
- Scale drift: ln(‖Δp_VO‖/‖Δp_GT‖) per segment, slope per 100 m (most drives < 1 km). Global scale error: |ln s| of the Sim(3) fit after metric scaling.
- Added: window scale noise σ_VO(w) = sd of ln(s_w/s_drive) against OXTS; pooling helps roughly when σ_VO² + σ_n²/N_eff < σ_n².

## 7. Risks, odds, asks
- Risks: truth noise inflates the oracle (bracketed); sparse stored frames; VO scale noise near the jitter (σ_VO = .02 turns D .014 into ~.008 [ESTIMATE]); ORB-SLAM3 start-up failures on short drives; 21 of 28 drives from one day; all [E]; no fresh continuous-video set open.
- Odds [ESTIMATE]: step 0 PASS .45; GPU PASS given that .35, so .16; paper-grade (fresh) result within ~2 weeks .05.
- Owner: KITTI raw registration (after a step-0 PASS only); iLab login; any confirmation-set form; the scope yes if the team lead reads OWNER_DECISIONS row 9 as owner-only.
- Team lead: yes for step 0; route Q-VO-1 to 7; after a PASS, scope yes for VO as a measuring instrument (AGENTS.md §2), ≤ 8 GPU h, the KITTI download once the form is done, user-space VO builds.

## 8. Recommendation
**After the paper.** Step 0 is cheap, but no live decision needs it, the real-VO test needs the owner's KITTI form and a scope yes, and any pass stays [E] until a fresh continuous-video set exists.
