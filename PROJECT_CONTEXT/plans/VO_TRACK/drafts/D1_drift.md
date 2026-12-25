# D1 draft: do metric depth priors fix monocular VO scale drift beyond one scalar?

Design only, 2026-12-24: nothing run, downloaded or searched. [MEMORY] = my recollection, unchecked. [ESTIMATE] = my arithmetic. Paths start at `research_autonomy/` unless marked `PC/` (= `PROJECT_CONTEXT/`).

## 1. The question
**Against independent trajectory truth, how much of a learned monocular VO's metric scale error does continuous MoGe-2 depth remove beyond the tuned trivial anchor (one MoGe-2 scalar at the start, times one per-camera constant fitted on other sequences of that camera)?**

- *Field:* depth-fed VO is usually compared with Sim(3)-aligned or unscaled mono runs [MEMORY]; I know no report splitting global scale (one number) from drift (Q-VO-1).
- *L6* (PC/COLLECTIVE_KNOWLEDGE.md §3): tuned trivial baselines erased gains in three tracks. In VO, "one constant" is one scalar.
- *X18 Test A* (experiments/X18_information_ladder/RESULT.md): beyond a same-car constant, a perfect per-drive offset buys MoGe-2 only +.0073 [.0035, .0115] ln [E, KITTI, K, cut] / +.0061 [.0029, .0100] [whole]. So the anchor should start near-metric and the test isolates drift. Its memo left per-frame metric sources unbounded.
- *og R18* (PC/knowledge/older_generations.md): 62-80% of per-image log-scale variance lies between views of one scene [MEASURED]. VO averages only unshared jitter; R2 Gate 2 found a 9% overestimate shared by an ARKit room's views [E, U] (experiments/R2/G2_RESULT.md). The depth-fed floor measures that shared bias with a ruler (RTK/INS, mocap) that is not the laser truth TB1 doubts.
- *X22*: feeding changes verdicts. Here: whole rectified frames, true K (VO needs K).

## 2. What is different from vo1-vo4 and from VO-Depth
- vo1-vo4 (PC/evaluations/EVALUATION_2026-12-24b_judge.json) asked whether an anchor helps single-photo depth, on KITTI frames 1-181 apart, scored with the drive's own laser truth (vo2, vo4) or a rig height (vo3, duplicating VO-Depth E007/GPA-K). No decision hung on them.
- D1 runs depth → trajectory on continuous sequences, against truth from another sensor, without rig height, and decides whether a VO track opens (PC/OWNER_DECISIONS.md row 9). Like vo3 it needs a known camera: outside the camera-unknown mission.
- VO-Depth (PC/knowledge/vo_depth.md) builds a smaller single-image model; its "VO" is not odometry. D1 trains nothing and touches none of its folders.

## 3. Prior work [MEMORY] and lookups
- Drift: Strasdat 2010; ORB-SLAM 1-3; DSO, TUM monoVO (Engel 2016). Depth priors: CNN-SLAM, DVSO, D3VO, DF-VO; Metric3D v2 fed metric depth to DROID-SLAM on KITTI, less drift.
- Back ends: DROID-SLAM (TartanAir-trained), DPVO, DPV-SLAM (its KITTI table: DROID and DPVO mono Sim(3) ATE tens to hundreds of metres), MASt3R-SLAM, VGGT-Long, MegaSaM. Metrics: Sturm 2012, Geiger 2012, Umeyama 1991, evo.

- **Q-VO-1:** Does any paper compare depth-fed mono VO/SLAM with a one-shot depth scale plus per-camera calibration, drift apart from global scale? (Metric3D v2 arXiv 2404.15506, UniDepthV2, MoGe-2, VGGT-Long, MASt3R-SLAM, MegaSaM, 2024-26 pseudo-RGB-D SLAM.) Yes → "not at all".
- **Q-VO-2:** Metric3D v2's KITTI SLAM setup and numbers. Sets the expected effect.
- **Q-VO-3:** DPV-SLAM's KITTI 00-10 table; DROID-SLAM VO-only mode, memory, frame rate; licences of DROID-SLAM, DPVO, ORB-SLAM3. Sets back end and budget.
- **Q-VO-4:** KITTI odometry licence, form, zip sizes, frames and km of 00-10, truth accuracy. Fixes the owner ask and §5.
- **Q-VO-5:** TUM RGB-D and EuRoC licence, form-free access, size, truth accuracy. Indoor fallback.
- **Q-VO-6:** Open outdoor colour video with RTK/INS or survey truth (VBR, Brno Urban, UrbanNav, FusionPortable v2, 4Seasons, Boreas, NCLT): licence, access, km, routes, camera-only size. Picks the fresh confirmation set.
- **Q-VO-7:** Are these sets in the training lists of the five models (extend code/train_overlap.md)?
- **Q-VO-8:** Published frame-to-frame scale consistency of metric depth models on video, and its autocorrelation. Sets the window and floor (vo2's whiteness question).

## 4. Data
A set used here stays "VO development" or "VO test" for good. All but the iLab row need downloading.

| Set | Access | Exposure; model overlap | Truth | Places / sequences | Size |
|---|---|---|---|---|---|
| TUM RGB-D | (a) lead's yes [MEMORY] | treat [E]: TUM-Ref exposed (DATASET_PROVENANCE.md), "seen" (DATASET_CANDIDATES.md l.1436); overlap [OPEN] | mocap | ~3-4 rooms, ~40 short seqs [MEMORY] | tens of GB [ESTIMATE] |
| EuRoC MAV | (a) [MEMORY] | fresh; overlap [OPEN]; grey images | Vicon, laser tracker | 3 spaces, 11 seqs [MEMORY] | ~20 GB [ESTIMATE] |
| Boreas | (a) if form-free [MEMORY] | [E] (PC/knowledge/data_and_benchmarks.md App. A) | RTK/INS [MEMORY] | 1 route repeated | ~100 GB/seq camera [ESTIMATE] |
| ARKitScenes, AV2 (on iLab) | (a) | [E], in all members' training (code/train_overlap.md) | ARKit / vehicle poses | AV2 logs ~15 s [MEMORY] | 4.2 GB each (data_and_benchmarks.md) |
| KITTI odometry | (b) owner form | [E]; MoGe-2 test-only; MetricAnything trained on Virtual KITTI (train_overlap.md) | OXTS RTK/INS | 11 seqs (00-10), 23,201 frames, ~22 km [MEMORY] | colour 65 GB, grey 22 GB [MEMORY] |
| 4Seasons, KITTI-360 | (b) forms [MEMORY] | fresh; KITTI-360 is KITTI's city (DATASET_CANDIDATES.md l.2365) | RTK-fused; OXTS + lidar | [OPEN] | [OPEN] |

(c) Excluded: TartanAir (exposed; trained DROID, DPVO, MoGe-2). ARKitScenes, AV2 as tests (trained on; smoke only). TUM monoVO (grey fisheye; truth aligns only start and end, the same place, so mid-route errors of a depth-fed arm are invisible). Newer College/Hilti-Oxford (l.2367) and, my inference, Oxford RobotCar: Oxford Spires' places. MCD: reserved fresh depth test (l.665). Wanderland, TruckScenes: closed (D131). DDAD: MetricAnything's training (X18 SCOPE_MEMO.md). Ford AV: AV2/DDAD city (l.2370).

(a) needs only the lead's download yes. KITTI needs the owner's form; whether agents may then use the link is the owner's call.

## 5. The decisive first test
**Step 0 (CPU):** Q-VO answers; owner's form; build DROID-SLAM and DPVO on iLab (code + weights < 1 GB [ESTIMATE]); list ARKit/AV2 video and poses on disk; unscored smoke on one AV2 log (units, intrinsics, evo); depth via code/DEPTH_GUARD.md; RULES.md, two reviews, commit.

**GPU step (≤ 8 GPU h), KITTI odometry 00-10 [E, K, whole frames, raw].** Back end DROID-SLAM: one network runs mono, stereo and RGB-D, so all arms share it. r_t = median over a keyframe's pixels of ln(D_MoGe-2 / D_DROID). k_cam = −median over all keyframes of the other 10 sequences of (r_t − ln s*_t), s*_t = truth chord / DROID chord over ±50 m.

| Arm | Run | Scale |
|---|---|---|
| **TA, tuned trivial baseline** | DROID mono, local BA, no loop closure | fixed: exp(median r_t, first 15 keyframes, + k_cam) |
| TA-global (secondary, offline) | same | median r_t, all keyframes, + k_cam |
| **DI-scale (primary)** | same | increments after keyframe t × exp(median of last 15 r + k_cam) |
| DI-dense (secondary) | DROID RGB-D, depth D_MoGe-2·e^k_cam | dense depth factor in BA |
| DPVO DI-scale (secondary) | DPVO mono | as DI-scale |
| P1 (positive control) | DROID stereo | metric |

Per-frame scale is primary: TA and DI-scale share one run, so only scale differs; DI-dense also moves rotation, and DROID is not bit-reproducible [MEMORY].

**Estimand.** σ_{j,k} = ln(ĉ_{j,k}/c_{j,k}), c = truth chord of non-overlapping 100 m segment k of sequence j, ĉ = the arm's chord on the same frames. M_j = mean_k |σ_{j,k}|. **G = 1 − Σ_j M_j(DI-scale) / Σ_j M_j(TA).** Unit: sequence (n = 11, one place each; overlap [OPEN]). Sequence bootstrap, 2,000 draws, 95%.

**Marks.** PASS: G ≥ .30, lower end > .10, P1 and P2 hold. KILL: upper end < .10, P1-P3 hold. NO ROOM: P1 fails; one scalar suffices; close. Else UNCLEAR; a failed control = NOT READ, never a kill (PA1, D92).

**Controls.** P1: stereo over TA meets the PASS mark. P2: truth-built arms with per-sequence gains around .45 (spread from P1) PASS in ≥ 80% of 1,000 plants. P3: the same around 0 KILL in ≥ 80%. N1: DI-scale with its scale series shifted by half a sequence must not PASS.

**Power [ESTIMATE].** Gain spread τ = .15 → half-width 1.96 × .15/√11 ≈ .09: .45 passes, a true 0 just kills. τ = .25 → .15: KILL unreadable, P3 flags it.

**GPU hours [ESTIMATE].** MoGe-2: X22 ran 3,554 photos × 5 models × 2 cameras in 1.84 GPU h ≈ 19,300 per GPU h (PC/plans/VO_TRACK/CONTEXT_BRIEF.md §2; X22 RESULT.md); 23,201 frames → 1.2 h. DROID at ~10 frames/s → 0.64 h per pass; mono × 2, RGB-D × 1, stereo ≈ 2 → 3.2 h. DPVO ~30 frames/s → 0.2 h. Total ≈ 4.6 h; if sequence 00 projects > 7 h, drop the mono repeat and DPVO. One node, ≤ 4 GPUs per job; rlab7 A6000 48 GB.

**Decides.** PASS gates (never establishes) a fresh RTK confirmation (Q-VO-6), then: is the floor the shared place bias; does model ranking carry over to drift? KILL: one scalar + constant suffices; close D1, offer the paper one sentence. Other outcomes: close, no rerun without a new hypothesis.

## 6. Baselines and metrics
| Back end | Licence [MEMORY] | Modes | Build risk on iLab |
|---|---|---|---|
| DROID-SLAM | BSD-3 | mono, stereo, RGB-D | medium: CUDA extension, lietorch vs PyTorch 2/CUDA 12; global-BA memory |
| DPVO / DPV-SLAM | MIT | mono | low-medium; loop closure needs C++ libraries |
| ORB-SLAM3 | GPL-3.0 | mono, stereo, pseudo-RGB-D | medium: Pangolin build; CPU; mono init failures |

Metrics (truth p_t, P_t; estimate p̂_t, Q_t):
- **ATE SE(3)** = RMSE_t ‖R p̂_t + T − p_t‖ after Umeyama with scale 1 (keeps scale error); **ATE Sim(3)** adds scale s (hides it). Both reported.
- **RPE** (translation, rotation) at Δ = 100 m of path, or 1 m indoors: RMSE_i of the gap between P_i⁻¹P_{i+Δ} and Q_i⁻¹Q_{i+Δ}.
- **t_rel** (%), **r_rel** (deg/100 m): KITTI devkit, 100-800 m subsequences, no scale fit.
- **Scale drift per km:** Theil-Sen slope of σ_{j,k} on distance, ln/km (×100 ≈ %/km); per metre indoors.
- **Global scale error:** signed ln s of the Sim(3) fit. Plus σ, M_j (§5) and failures (counted, never dropped).

## 7. Risks, odds and asks
- Novelty may be gone (Q-VO-1); a PASS mostly confirms the literature (DROID mono drifts badly on KITTI [MEMORY]).
- KITTI only rejects; no fresh colour RTK set is confirmed (Q-VO-6/7). DROID may not build on Ada/Blackwell.
- KITTI calibration: a recalibration cut three programs' distance errors ~30% [literature, context/online/ANSWERS.md l.83]; hits stereo P1.
- KILL may be unreadable at n = 11. Paper first (PC/README.md, Priorities).

**Odds [ESTIMATE].** First test: PASS .6, KILL .1, NO ROOM .05, UNCLEAR/NOT READ/build failure .25. Paper-grade result within ~2 weeks of agent time: .15.

**Asks.** Owner: the KITTI odometry form and licence, and whether agents may use the link; ilab login if it lapses. Team lead: (1) VO scope yes under PC/DELEGATION.md (AGENTS §2), logged in NUDGES_LOG.md; (2) route Q-VO-1..8 now; (3) download yes for DROID-SLAM/DPVO code and weights and KITTI odometry colour, calib, poses (~65 GB [MEMORY]); (4) ≤ 8 GPU h; (5) record KITTI odometry as VO development [E], fresh VO sets as VO test.

## 8. Recommendation
**After the paper.** Cheap (≈ 4.6 GPU h [ESTIMATE]), but it needs the owner's KITTI form, most likely confirms known results, changes the paper only on a KILL (≈ .1), and its paper-grade version needs a fresh RTK set not yet found; send Q-VO-1..8 now.
