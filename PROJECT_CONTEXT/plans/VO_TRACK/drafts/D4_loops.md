# D4: relocalisation and loop closure. Does metric depth make monocular maps SE(3)-consistent?

Planning draft, 2026-12-24. Design only: nothing was run, downloaded or computed from records. [MEMORY] = my recollection, not checked. [ESTIMATE] = my arithmetic, shown.

## 1. The question
**When monocular SLAM takes per-frame depth from frozen MoGe-2 (true camera), do two sessions of one place agree in scale to |Δ ln s| ≤ .02, so they can be joined in SE(3) instead of Sim(3), and better than a tuned no-depth scale prior?**
- **Why the field cares.** Monocular SLAM closes loops and merges maps in Sim(3) because its scale drifts [MEMORY: Strasdat 2010; ORB-SLAM3]. Stereo, RGB-D and VIO merge in SE(3). One RGB camera doing the same would give metric multi-session maps without IMU or GPS.
- **Why it fits what we learned.** Write the per-frame log error as e_t = b_cam + b_place + n_t. For two sessions of one place on one device, b_cam and b_place cancel, and n_t averages out.
  - og R18: 62–80% of oracle log-scale variance lies between views of one scene, 19–28% between scenes, 3–12% between camera families [MEASURED, U] (`knowledge/older_generations.md` l.64). Within ARKit visits the intraclass correlation is .13–.26 (`research_reset/PREVIOUS_RESEARCH_REVIEW.md` l.52). So most of it is per-view jitter.
  - R2 Gate 2: views of one room share the ensemble's +9% bias, so pooling cannot fix absolute size [E, U] (`R2/G2_RESULT.md`). Between two sessions of that room, the shared bias cancels.
  - X18: a perfect per-drive offset buys only +.0061 [.0029, .0100] ln beyond a same-car constant (MoGe-2, [E, whole], `X18/SCOPE_MEMO.md`). So sessions on one camera should agree.
  - L6: a constant cancels in Δ. The tuned trivial baseline is therefore a no-depth scale prior (T0), not MoGe-2 + .0407.
- **Budget [ESTIMATE].** σ_n = .06 ln (the upper end of the within-scene sd .044–.063, `R2/A_RESULT.md`, [E, U]). N = 300 frames, AR(1) correlation ρ, N_eff = N(1−ρ)/(1+ρ).
  - ρ = .9: N_eff = 15.8; sd(Δ) = .06·√(2/15.8) = .021; median |Δ| ≈ .014.
  - ρ = .98: N_eff = 3.0; median |Δ| ≈ .033.
  - The correlation of n_t over time is [OPEN] (CONTEXT_BRIEF §1). This test reads its effect.

## 2. What is different from the dropped vo1–vo4 and from VO-Depth
- **vo1 and vo4** asked whether a drive anchor improves one photo's size, on 28 KITTI drives. D4 asks whether sessions agree with each other. Constants, per-camera bias and a constant truth bias cancel in Δ by construction. About 40 venues, with a planted positive control.
- **vo2** was scored with each drive's own correlated depth truth. D4 is scored on trajectory truth (ARKit VIO).
- **vo3:** D4 uses no ground plane or rig height, so it does not overlap VO-Depth's E007 or GPA-K.
- **The decision it serves** is the VO-track plan. D4 changes no sentence in the paper.
- **Camera:** VO needs K, so D4 belongs to the separate calibrated track (X18 SCOPE_MEMO).
- **VO-Depth** trains a small depth model. D4 trains nothing and touches none of its folders.

## 3. Prior work [MEMORY] and questions for the online chat
- **Sim(3) and scale drift:** Strasdat 2010; ORB-SLAM 2015; ORB-SLAM3 2021 (Atlas merges SE(3) for stereo, RGB-D and inertial, Sim(3) for monocular; reports multi-session EuRoC).
- **Learned SLAM:** DROID-SLAM 2021 (has an RGB-D mode); DPV-SLAM 2024 and MASt3R-SLAM 2025 (both Sim(3)); VGGT-SLAM 2025 (SL(4)); VGGT-Long 2025.
- **Depth priors for scale:** CNN-SLAM, DVSO, D3VO, DF-VO, and Metric3D v2 (less KITTI drift in DROID-SLAM with metric depth).
- **Metric relocalisation:** Map-free (ECCV 2022), MicKey, MASt3R, Reloc3r.
- **Multi-session with an IMU:** maplab, CCM-SLAM, COVINS; LaMAR.
- **Metrics:** Sturm 2012; Umeyama 1991; Geiger 2012; Zhang & Scaramuzza 2018.

**Questions:**
- **Q-VO-1:** Has any 2023–2026 paper measured session-to-session or loop-end scale agreement for monocular SLAM with metric depth, or compared SE(3) and Sim(3) closure? If yes, at ≤2%: narrow D4 to the error budget, or drop it.
- **Q-VO-2:** Why do MASt3R-SLAM, DPV-SLAM, VGGT-SLAM and VGGT-Long use Sim(3) or SL(4)? Quote them. A stated SE(3) failure would be a prior answer.
- **Q-VO-3:** Metric3D v2's DROID-SLAM results: sequences, metrics, code? This sets our prior.
- **Q-VO-4:** Map-free: terms, ground-truth scale source, best metric-depth result. This decides where relocalisation goes.
- **Q-VO-5:** ARKitScenes raw data: videos per visit, length, `vga_wide` fps, size per video, Faro registration of poses, per-asset download. This sizes step 0.
- **Q-VO-6:** Do MoGe-2, its peers or DROID-SLAM train on TUM RGB-D, EuRoC, 7-Scenes, NCLT, 4Seasons or MuSHRoom? This decides which sets are fresh.
- **Q-VO-7:** TUM RGB-D and EuRoC licences. Do fr1/fr2/fr3, and MH01–05, share one truth frame? This decides whether they give multi-session truth.
- **Q-VO-8:** NCLT, 4Seasons, RobotCar: form, camera, truth, size. This picks the outdoor fresh set.
- **Q-VO-9:** DROID-SLAM: licence, and does its RGB-D trajectory scale follow the input depth? This sets the instrument.
- **Q-VO-10:** Published ARKit trajectory scale error against laser or motion capture. This sets the truth floor.

## 4. Data

| Set | Exposure / MoGe-2 overlap | Truth | Places | Size | Access |
|---|---|---|---|---|---|
| **(a) ARKitScenes raw video** | [E]; in training, 449K frames (`code/train_overlap.md`) | ARKit VIO poses, iPad LiDAR, Faro | ~1,661 venues, ~3 videos each [MEMORY] | on ilab1 only 1,798 frames, 4.2 GB (`knowledge/data_and_benchmarks.md` l.158); ~0.4 GB/video [ESTIMATE] | team-lead yes, if the owner's earlier acceptance covers raw video |
| (a) MuSHRoom | fresh; none by name | COLMAP + device tracking, ICP to Faro laser | 10 rooms × Kinect/iPhone × long/short walk | 6.5 GB (+20.8 GB Kinect) | CC BY 4.0, open (`DATASET_CANDIDATES.md` #25); group ruling needed |
| (a) TUM RGB-D | partly [E] (TUM-Ref, 215 photos, `reports/PAPER_DRAFT.md` l.144) / [OPEN] | motion capture, Kinect depth | 3 environments | ~10 GB [ESTIMATE] | open [MEMORY] |
| (a) EuRoC | not listed / [OPEN] | laser tracker, Vicon [MEMORY] | 3 places, grey images | ~20 GB [ESTIMATE] | open [MEMORY] |

- **(b) Owner:**
  - KITTI odometry: loops in 00, 02, 05–09; OXTS RTK truth; [E]; form.
  - ScanNet rescans: signed forms; models trained on it (`data_and_benchmarks.md` l.78).
  - 4Seasons and RobotCar: registration [MEMORY]. Map-free and 7-Scenes: terms [MEMORY].
- **(c) Excluded:**
  - TartanAir: [E], and in the training data of MoGe-2 and DROID-SLAM.
  - KITTI-360, Newer College, Hilti-Oxford 2022, LaMAR: same city, or places of the closed Oxford Spires, or Zurich (`DATASET_CANDIDATES.md` l.2365–2367).
  - Hilti 2023: 568 GB for about 10 places (l.2390).
  - Closed sets; ETH3D SLAM ([E]); CA-1M (ARKitScenes rooms).
  - Argoverse 2: [E], and every ensemble member trained on it; only a few frames per log are on disk.
  - NCLT: [OPEN], see Q-VO-8.
- **Downloads:** the first test needs ARKitScenes only: 80 videos or fewer, 60 GB cap, on ilab3. The per-set cap is 300 GB (`RULES.md` §3).

## 5. The decisive first test
This is a kill-first test on exposed data that MoGe-2 trained on. A KILL is robust, because the data favour MoGe-2. A PASS only permits a fresh step 2.

**Step 0 (CPU, ≤4 h):**
1. From the metadata, fix 40 venues by rule: validation split, sorted by ID, at least 2 videos of at least 30 s each. Counts only.
2. Build DROID-SLAM in a venv; if that fails, fall back to Open3D RGB-D odometry.
3. Test the scorer on synthetic planted trajectories.
4. Freeze the rules, get two reviews, commit.

**GPU step (≤8 GPU h, ilab3, 2 jobs × 4 GPUs).**
- **Protocol:** K, raw, whole `vga_wide` frames, MoGe-2 ViT-L, [E]. At most 300 frames per session, at 5 fps.
- **Arms.** All use DROID-SLAM.
  - **T0, the tuned trivial baseline:** monocular, scaled so that the median keyframe depth equals D0. D0 is the LiDAR median depth averaged over the other venues (leave one venue out).
  - **T1:** monocular, scaled by MoGe-2 on the first keyframe.
  - **A2:** monocular, with one post-hoc scale: the median ln(MoGe-2/DROID depth).
  - **A1, the main arm:** RGB-D mode with MoGe-2 depth on every frame.
  - **A1c:** A1 plus a leave-one-venue-out constant. Absolute scale only.
  - **S, the floor:** RGB-D mode with iPad LiDAR depth.
- **Estimand.**
  - Per session: s_k = argmin over (s, R, t) of Σ‖q_i − (sRp_i + t)‖²; g_k = ln s_k.
  - Per venue (its two longest videos): Δ_v = g_A − g_B.
  - M = median over venues of |Δ_v|. G = 1 − M_A1/M_T0.
  - **Unit:** the venue. **Bootstrap:** 2,000 draws over venues.
  - A tracking failure (under 80% of frames posed) counts as |Δ| = ∞, and the count is reported.
- **PASS:** M_A1 ≤ .020 (upper bound ≤ .030), **and** G ≥ 30% (lower bound > 0).
- **KILL:** M_A1 lower bound ≥ .035, **or** G upper bound < 10%.
- **Otherwise: NOT SHOWN.**
- **Positive control (run first):** multiply session B's depth by e^.03. The recovered paired shift must lie in [.024, .036]. This proves that a depth-scale difference between the pass and kill marks reaches the trajectory.
- **Floor gate:** M_S ≤ .015. If not, the result is NOT READ, which is not a kill (D92).
- **Negative control (no GPU):** pair sessions across different venues. For A1, same-venue |Δ| must be smaller.
- **Descriptive only:** the loop jump (first half against second half, before the global bundle adjustment), drift per metre, ATE, and |g_k|.
- **Power [ESTIMATE].**
  - Assume |Δ| is half-normal with σ = .028. Then SE(median) ≈ 1.25·.017/√40 = .0034, so the 95% half-width is about .007.
  - The pass and kill marks are .015 apart, so both can be read at n = 40.
- **GPU arithmetic [ESTIMATE].**
  - Frames: 40 × 2 × 300 = 24,000.
  - MoGe-2 at 5.37 passes/s: X22 ran 3,554 photos × 5 models × 2 cameras = 35,540 passes in 1.84 GPU h (`X22/RESULT.md`, CONTEXT_BRIEF §2). That gives 1.24 GPU h.
  - DROID-SLAM: 260 runs × ~60 s = 4.33 GPU h.
  - Build and smoke tests: 0.5 GPU h.
  - **Total ≈ 6.1 GPU h.** Stop after 10 venues if a control fails.
- **What each outcome decides.**
  - **PASS:** go to fresh step 2. It covers same-device and cross-device merges on MuSHRoom (where b_cam no longer cancels), real SE(3) relocalisation, and KITTI loops [E] once the owner has filed the form.
  - **KILL:** close D4. Record that the scale error is too correlated for SE(3) merging.
  - **NOT SHOWN:** write it up; no more GPU.

## 6. Baselines and metrics

| System | Licence [MEMORY] | Use | Build risk |
|---|---|---|---|
| DROID-SLAM | BSD-3 | monocular and RGB-D | medium (CUDA extensions; no Anaconda on iLab) |
| DPV-SLAM | MIT | monocular, Sim(3) loops | medium |
| ORB-SLAM3 | GPL-3.0 | step 2: Sim(3) Atlas against SE(3) Atlas | medium-high |
| MASt3R-SLAM | CC BY-NC-SA | its own metric prior | medium |
| Open3D, evo | MIT, GPL-3.0 | fallback; metrics | low |

**Definitions.** p_i is the estimated position and q_i the true one, matched within 20 ms.
- **ATE_SE3** = √(mean‖q_i − (Rp_i + t)‖²), with (R, t) from Umeyama in SE(3). It keeps the scale error.
- **ATE_Sim3:** the same with (s, R, t). It hides the global scale error.
- **RPE at path length d** (1 m indoors, 100 m on roads): E_ij = (Q_i⁻¹Q_j)⁻¹(P_i⁻¹P_j); report the translation RMSE and the mean rotation angle. On KITTI: t_rel in % and r_rel in °/100 m, over 100–800 m.
- **Global scale error:** |ln s_k|.
- **Scale drift:** over windows of true length L, σ_w = ln(true length / estimated length). Drift is the OLS slope of σ_w against distance (%/m, or %/km).
- **Loop jump:** σ_w at the revisit minus σ_w at the first visit.
- **Merge error:** RMSE in metres after SE(3) relocalisation.

## 7. Risks, honest odds and asks
**Risks:**
- **Novelty:** see Q-VO-1 and Q-VO-2.
- **Instrument:** DROID-SLAM may ignore the scale of the input depth. The positive control catches this.
- **Truth floor:** iPhone tracking scale is off by up to about 2% (MuSHRoom factors .9990–1.0208, `DATASET_CANDIDATES.md` #25). The floor gate catches this.
- **Easy case only:** the first test covers the same day and the same device.
- **MuSHRoom is needed twice:** it is also the cheapest truth audit, and scoring MoGe-2 on it exposes it.
- **Modest payoff:** Sim(3) already works, so a result would be a measurement paper.

**Odds [ESTIMATE]:**
- **P(first test passes) = .30.** This is .75 (the instrument reads) × .5 (M ≤ .02) × .8 (beats T0).
- **Forecast of the outcome:** PASS .30, KILL .20, NOT SHOWN .30, NOT READ .20.
- **P(paper-grade result within ~2 weeks) = .12.**

**Asks of the team lead:**
1. A scope yes (`DELEGATION.md` l.9).
2. A download yes: ARKitScenes, 60 GB or less.
3. GPU: 8 GPU h or less.
4. A ruling on MuSHRoom: truth audit or D4.
5. Route the Q-VO questions to the online lookups chat.

**Asks of the owner:**
1. The `ilab` login.
2. Confirm that the earlier ARKitScenes acceptance covers raw video.
3. Later: the KITTI odometry form, 4Seasons or RobotCar registration, and Map-free terms.

## 8. Recommendation
**After the paper.** A cheap kill-first test exists and uses our error decomposition. But it changes no sentence in the paper, needs scope and data rulings, and its novelty is unchecked.
