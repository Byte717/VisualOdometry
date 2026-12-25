# D6, skeptic and feasibility: should a VO track start at all?

Design only (2026-12-24/25). Nothing run, downloaded, or computed from stored records. [MEMORY] = unchecked recollection; [ESTIMATE] = my arithmetic, shown.

## 1. The question
On continuous video, how much of a metric depth model's scale error changes from frame to frame (the only part VO/SLAM scale sharing can remove), beyond what one constant plus one pooled focal per video already removes?

- **Field:** metric VO with depth priors assumes per-frame metric errors average out along a trajectory. If the error is shared per sequence, no back end removes it: trajectory scale error equals the per-sequence bias, and "scale once" is the honest baseline.
- **Fit:** og R18: 62-80% of per-image oracle log-scale variance lies between views of one scene [MEASURED, exposed benchmark photos, oracle = diagnostic]: headroom, if it holds inside a video. R2 Gate 2 [E]: SfM pooling of one size over 40 video frames gave nothing on ARKit (L1 .109 → L2 .111, mean |ln|, ensemble); "views of one room share this". X18 [E, P_whole, KITTI, K]: a perfect per-drive offset buys +.0061 ln beyond a same-car constant; the per-frame part is "not bounded" (SCOPE_MEMO). X22: whole frames only. L6: compare with the tuned trivial baseline.
- **Skeptic's reading:** with e_t = b_cam + b_seq + n_t, two team measurements say "shared". Only n_t is open: X18 cannot see it, and Gate 2 saw it through an SfM that registered 418/800 ARKit frames.

## 2. What is different
- **vo1:** this measures n_t, which X18 cannot see.
- **vo2:** a live decision exists (the lead's VO go/no-go); truth is one capture per frame, not KITTI scans shared by neighbours [MEMORY]; 100 places, not 9 short drives; a ceiling, not a lag correlation.
- **vo3:** no ground plane, rig height or known camera; nothing of E007/GPA-K.
- **vo4:** shared truth error lowers this estimand (biases toward KILL, not "fusable"); power is checked by plants at the real n.
- **VO-Depth** (a smaller single-image model): no folder, model or bar touched.
- **Unchanged:** every set usable now is [E]: it can kill or gate, never establish.

## 3. Prior work [MEMORY] and lookups
Strasdat 2010 (scale drift, Sim(3)); ORB-SLAM3; DSO; VINS-Mono. CNN-SLAM, DVSO, D3VO, DF-VO (depth sets scale). DROID-SLAM, DPVO/DPV-SLAM (trained on TartanAir). Metric3D v2 (metric depth in DROID cuts KITTI drift). MASt3R-SLAM, VGGT(-SLAM/-Long), MegaSaM, CUT3R, MapAnything; Video Depth Anything, DepthCrafter. Crowded; our only edge is the trivial-baseline lens and protocol discipline.

- **Q-VO-1:** Has anyone reported unaligned per-frame metric depth error of video/VO-pooled depth against a constant or "scale once" baseline (Video Depth Anything metric, MegaSaM, MapAnything, VGGT, Metric3D v2)? Yes on ≥ 30 places → "not at all".
- **Q-VO-2:** Metric3D v2's SLAM table: sequences, metrics; was mono DROID scaled once as a baseline? If not, our lens is new.
- **Q-VO-3:** Do MASt3R-SLAM, VGGT-Long, MegaSaM, DPV-SLAM report SE(3) ATE or global scale error; on which sets; trained on what?
- **Q-VO-4:** Licences and Ubuntu 24.04/Python 3.12/CUDA build reports: DROID-SLAM, DPVO, MASt3R-SLAM, VGGT, ORB-SLAM3, DSO, evo.
- **Q-VO-5:** NYU Depth V2 raw: any form or click-through; per-scene sizes; scene list; a Python raw-depth-to-RGB projection? Decides whether VO-0 needs the owner.
- **Q-VO-6:** ARKitScenes raw: are `lowres_wide.traj` poses ARKit VIO or laser-registered; is `lowres_depth` one capture per frame?
- **Q-VO-7:** Are TUM RGB-D, EuRoC, 7-Scenes, ScanNet, MuSHRoom, NYU raw in the training lists of the five depth models and of DROID/DPVO/MASt3R/VGGT? Fixes the fresh confirmation pool.
- **Q-VO-8:** KITTI odometry/raw terms and truth source (OXTS RTK/INS)?

## 4. Data
| Set | Group; overlap | Truth | Places | Size | Action |
|---|---|---|---|---|---|
| **(a) NYUv2 raw video** | [E]; MoGe-2 test only (train_overlap.md) | Kinect v1 per frame | 464 scenes, 3 cities [MEMORY] | 428 GB total [MEMORY]; 60 scenes ≈ 55 GB [ESTIMATE 428/464×60] | download; lead yes if Q-VO-5 finds no click-through |
| (a) ARKitScenes raw video | [E], training of all five models | iPad LiDAR per frame (Gate 2 Am. 3); ARKit poses [MEMORY] | ~1,600 rooms [MEMORY] | partial zip reads < 5 GB [ESTIMATE] | owner accepted licence 12-20; lead yes to fetch |
| (a) Argoverse 2 | [E], training of all five | lidar, map poses [MEMORY] | 20 dev + 396 train logs, subsampled, on disk | on disk | not used: ensemble at .026; SfM focal failed (Gate 2) |
| (a) TUM RGB-D / EuRoC / 7-Scenes | TUM partly [E] (TUM-Ref); others not checked [OPEN] | mocap / Vicon+laser tracker / KinectFusion [MEMORY] | few / 2-3 / 7 [MEMORY] | ~10-20 GB each [ESTIMATE] | confirmation only |
| (a) MuSHRoom | FRESH (kept) | Faro laser + device poses | 10 rooms | 3.85 GB | spend only on a confirmation |
| **(b) owner** | KITTI odometry/raw + OXTS ([E], MoGe-2 test only; 1 city, 11 truth sequences [MEMORY]); ScanNet/++ (training), nuScenes, Waymo, RobotCar [MEMORY] | | | | forms |
| **(c) excluded** | TartanAir ([E]; MoGe-2 and DROID/DPVO training); Newer College/Hilti-Oxford (Oxford Spires places, REJECT); Hilti 2021/23, Wanderland, TruckScenes (D131), ETH3D SLAM, DDAD, VKITTI2, KITTI-360 | | | | |

**The binding limit is places, not GPUs.** Fresh open VO sets with metric truth total about 20 places (MuSHRoom 10, 7-Scenes 7, EuRoC 2-3). At 20 places the 90% half-width is ≈ 1.645 × 20/√20 ≈ 7.4 points [ESTIMATE, per-place SD 20 points], the size of the whole one-constant effect (7.9% [5.4, 10.7], U).

## 5. The decisive first test (VO-0: pooling ceiling)
**Step 0, CPU** (≤ 2 CPU h, after rules are frozen and reviewed): (a) Q-VO-1, -5, -7 answered; Q-VO-1 positive → stop, "not at all". (b) iLab listing of surviving Gate 2 per-frame files (names only). (c) Estimator and plants on synthetic records only. (d) NYU projection vs the toolbox's `rawDepths` on labelled frames: |median ln ratio| ≤ .002 on ≥ 95%.

**GPU step:** one Slurm job, 4 GPUs, ilab3, hard stop 3 GPU h.
- **Places:** 60 NYU raw base scenes (re-recordings merged, per the running place-unit ruling) and 40 ARKitScenes venues, by fixed hash; clip = middle 20 s, 40 frames (Gate 2 rule); short places dropped by frame count only.
- **Arms** (MoGe-2 ViT-L, whole frames, no recentring): **U**, own per-frame focal (description). **T, tuned trivial baseline** (deployable, no VO): rerun with the clip's median U focal, plus the frozen .0407 ln. **P\*, ceiling** (diagnostic): every frame gets T's clip-mean error ē_p, i.e. a perfect VO sharing one scale per clip. Descriptions: P\* over ±2.5 s windows; K (true camera); MetricAnything U/T/P\*.
- **Estimand:** e_{p,t} = median over valid truth pixels of ln(pred/truth); A(arm) = (1/|P|) Σ_p (1/n_p) Σ_t |e_{p,t}|; **G = 1 − A(P\*)/A(T)**, per family.
- **Unit:** place; bootstrap over places, 2,000 draws, 90% percentile interval.
- **PASS:** NYU G ≥ 20%, lower end ≥ 10%; ARKit lower end ≥ 5%; truth guard holds. **KILL:** upper end < 10% on both families. Else UNCLEAR. A failed control = NOT READ, never a kill (PA1).
- **Why these bars:** real VO realizes part of a ceiling (Gate 2 registered 418/800 ARKit frames); a 10% ceiling gives ≤ 5-7% [ESTIMATE ×.5-.7], below what few-place sets resolve (data_and_benchmarks.md).
- **Positive control** (same frozen run): real ē_p, place counts and 40 frames, plus iid N(0, σ²) per frame, σ solved for expected G = 25%, 200 draws: PASS must fire on ≥ 80%. **Negative control:** same at G = 3%: KILL on ≥ 80%, PASS on ≤ 5%. Implementation check: e_t ≡ ē_p gives G = 0.
- **Truth guard:** per-frame truth noise inflates G, shared sensor bias deflates it. Recompute G with truth limited to each sensor's best range (Kinect .8-3.5 m, iPad .3-3 m [ESTIMATE]); if G halves, label "truth noise suspected" and the PASS does not flip the recommendation.
- **Power [ESTIMATE]:** zero-mean errors give G = 1 − 1/√(1 + r²), r = SD within clip / SD between places; G = 20% needs r = .75, G = 10% needs r ≈ .48. At per-place SD 20 points, half-widths ≈ 1.645 × 20/√60 ≈ 4.2 (NYU) and 5.2 (ARKit): true G ≤ 5% reads KILL, ≥ 25% reads PASS. The plants replace this guess at the real n.
- **GPU hours:** 4,000 frames × (3 MoGe-2 + 2 MetricAnything passes) = 20,000 inferences; X22 ran 3,554 × 5 × 2 = 35,540 in 1.84 GPU h (≈ 19,300/GPU h) → ≈ 1.0 GPU h; cap 3.
- **Decides:** KILL → "not at all", plus one [E, P_whole] limit sentence offered to the main lead. UNCLEAR → "after the paper". PASS → "start now" only with §8's conditions. Mean |ē_p| also gives a perfect depth-scaled VO's global trajectory-scale error, in ln units.

## 6. Baselines and metrics (for a track after a PASS; VO-0 needs no VO code)
Licence [MEMORY]; build risk: ORB-SLAM3 (GPLv3; medium, Pangolin on 24.04); DSO (GPLv3; medium, no photometric calibration); DROID-SLAM (BSD-3; high, lietorch/CUDA extensions); DPVO/DPV-SLAM (MIT; medium-high); MASt3R-SLAM (CC BY-NC-SA; medium); VGGT/-Long (non-commercial weights; low-medium); pycolmap (BSD; low, Gate 2). Each with the depth prior as pseudo-RGB-D, plus "mono + scale once" (clip-median depth-prior ratio, + .0407). Use ilab3 (Ada), not Blackwell ilab4 [MEMORY: needs newest CUDA].

- **ATE_SE3** = RMSE_t ‖p_gt(t) − (R p(t) + τ)‖ after Umeyama with scale fixed at 1 (keeps scale error). **ATE_Sim3:** scale free (hides it). Report both.
- **RPE** at fixed Δ (1 s; KITTI 100-800 m segments for driving): E_ij = (Q_i⁻¹Q_j)⁻¹(P_i⁻¹P_j); RMSE of translation, mean rotation angle.
- **Global scale error** g = ln(L_est/L_gt), L = path length at fixed stride (≈ −ln s\* of Sim(3)); ln units, like |e|.
- **Scale drift:** r_w = ln(L_est,w/L_gt,w) over consecutive windows (10 m indoors, 100 m driving); drift = least-squares slope of r_w on distance (ln per m or km), plus SD of r_w.
- **Added:** per-frame depth |e| of VO-pooled depth vs T (P_whole, U/K); coverage (failed frames keep T, never dropped).

## 7. Risks, odds and asks
**Risks:** all first-test data [E] (a PASS only gates); truth noise vs shared sensor bias; ceiling ≠ realized gain; novelty (Q-VO-1); underpowered fresh confirmation (§4); back-end builds; owner attention shared with the paper.

**Odds [ESTIMATE]:** P(VO-0 passes) ≈ .20 (KILL ≈ .45, UNCLEAR ≈ .35): PASS needs r ≥ .75; og R18's diverse views argue for, Gate 2's L2 null and focal pooling inside T argue against. P(paper-grade positive within ~2 weeks of agent time) ≈ .08 (.2 × ~.4 that novelty, realization and a powered fresh confirmation all hold). P(a usable [E] limit sentence) ≈ .45.

**Owner:** VO-0 needs nothing, unless Q-VO-5 finds a click-through (then only the owner may accept). A track (after a PASS): confirm whether OWNER_DECISIONS row 9 scope is delegated (D146) or decide it; KITTI odometry/raw form only if driving becomes a target; iLab login when it lapses.

**Team lead:** approve VO-0 (≤ 2 CPU h; ≤ 3 GPU h, ≤ 4 GPUs, one job; ≤ 70 GB: NYU raw subset, labelled file, ARKit clips); route Q-VO-1..8; rule NYU raw = NYUv2 exposed group; two fresh reviews and a blind recount; schedule only when no paper job waits for a GPU.

## 8. Recommendation
**after the paper**: our own X18 and Gate 2 point to shared, not per-frame, error, the field is crowded, and every set usable now can only kill; run VO-0 (≤ 3 GPU h) when a slot is free.

"Start now" is right only if all hold: VO-0 PASS on NYU (G ≥ 20%, lower end ≥ 10%) with ARKit lower end ≥ 5%; controls and truth guard hold; Q-VO-1 finds no prior measurement; Q-VO-7 leaves ≥ 20 fresh places for a confirmation; the team lead gives the scope yes.
