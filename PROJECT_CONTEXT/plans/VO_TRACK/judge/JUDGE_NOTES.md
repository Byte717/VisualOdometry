# VO track: judge notes (2026-12-25)

Design only. I ran, downloaded and searched nothing, and computed nothing from stored records. [MEMORY] = unchecked literature. [ESTIMATE] = my arithmetic, shown. Paths start at `research_autonomy/` unless marked `PC/` (= `PROJECT_CONTEXT/`).

**Verdict.** Merge D6's depth-only gate with D2's error split and C_D6's fixes into one test, "VO-0*". It needs no VO code, ≈ 2 GPU h, and nothing from the owner if NYU raw is form-free. Run it **after the paper**. Real VO waits for a VO-0* PASS.

## 1. Scores and ranking
Each score is 1-10, higher is better. Nov. = room left for something new. Weights: importance .20, fit .15, decisiveness .25, feasibility .15, compliance .10, novelty .15.

| Draft | Imp. | Fit | Decis. | Feas. | Compl. | Nov. | **Total** | Main reason |
|---|---|---|---|---|---|---|---|---|
| **D6 skeptic** | 4 | 7 | 4 | 7 | 8 | 6 | **5.60** | The only gate that comes before any build. Its flaws (uncentred G, ARKit, statistics-only control) are cheap to fix |
| D2 jitter | 4 | 7 | 3 | 6 | 5 | 5 | 4.75 | Right error split, but the oracle is inflated by truth noise (C_D2 F1). Mostly pre-answered by X18 and R2 A4. The drafter saw a stored e |
| D1 drift | 4 | 5 | 3 | 4 | 7 | 3 | 4.05 | G measures DROID-mono drift (C_D1 F1). Needs the owner's form. High novelty risk |
| D3 controls | 5 | 6 | 2 | 3 | 6 | 3 | 3.90 | Calibration goes to one side only (C_D3 F1). ≈10.5 GPU h at the corrected speed, over the cap (X_compliance) |
| D4 loops | 3 | 5 | 2 | 3 | 6 | 4 | 3.50 | The control cannot fail. The sd is mis-cited. ≈8.1 GPU h corrected |
| D5 selfcal | 2 | 4 | 2 | 7 | 4 | 2 | 3.25 | The "VIO" arm is the 20 ICP scales already read. It spends MuSHRoom, which is kept fresh |

D6 total: .2·4 + .15·7 + .25·4 + .15·7 + .1·8 + .15·6 = 5.60.

**Speed correction (accepted, checked).** X22's MoGe-2 jobs took 383 s for 798 photos and 1,164 s for 2,756 photos, on an A6000 at 3,600 tokens (`results/x22/log.txt`). That is ≈ .435 s per frame, not the 19,300 per GPU h the drafts used.

## 2. The chosen question
**On continuous video with per-frame depth truth, what share of a frozen metric depth model's per-frame log-scale error, after the best one-number-per-camera calibration and net of truth noise, varies within a sequence? That share is the most VO/SLAM scale sharing could ever remove. Is it large enough (a pooling ceiling ≥ 20% in L1) to justify building a depth-fed VO pipeline?**

- Every depth-prior VO claim in D1-D4 assumes this headroom. It is the quantity this team is placed to measure (C_D1 F1).
- X18 left it unbounded (SCOPE_MEMO). It carries the lowest novelty risk (X_novelty).
- **Evidence for headroom (driving):** X18 [E, K, P_whole, KITTI, MoGe-2]: R4c-LODO .0363 ln; a perfect per-drive offset buys only +.0061 [.0029, .0100] (`experiments/X18_information_ladder/RESULT.md`). D2 reads this as σ_n ≈ .038, σ_b ≈ .025 [ESTIMATE, D2 §5], partly truth noise.
- **Evidence against (handheld):** Gate 2 [E, U, ensemble]: ARKit L1 .109 → L2 .111 (`R2/G2_RESULT.md`). That reading is uncentred and carries a shared 9% bias.

**What is taken from where:**
- **D6:** the depth-only ceiling before VO code; NYU raw; the place unit; the reason for the 10% bar; GPU frugality.
- **D2:** e_t = b_cam + b_seq + n_t − τ_t; the KITTI stored-record reading, as a description (C_D2 fixes 2-4); the realisation rule σ_VO² + σ_n²/N_eff < σ_n² for stage 2.
- **C_D6:** the centred estimand; a calibrated baseline; ARKit out; depth-map AR(1) plants; two-sided truth checks; MetricAnything as a robustness check; a narrowed KILL; clip-length windows.
- **D1/C_D1 (stage 2):** the floor F; a pipeline positive control (SGBM or sensor depth through the same code); pinned pure-VO mode; day clusters.
- **D3/C_D3 (stage 2):** engine-matched scale-once vs per-frame arms; the same calibration on both sides; PASS must beat the no-depth T0.
- **D4, D5:** nothing in stage 1. D5's Gate S0 goes to the TB1 truth audit.

## 3. The decisive first test: VO-0*

### CPU step 0 (iLab CPU, ~1 agent-day)
1. **Lookups gate.** If Q-VO-3 finds this split already published for a MoGe-2-class metric model on ≥ 30 places → stop, "not at all". If Q-VO-4 shows NYU raw is form-gated → owner ask.
2. **Projection check.** On the labelled .mat that ML-2 is fetching (2.8 GB, approved 23:50, `PC/NUDGES_LOG.md`), our raw-to-RGB projection must match the toolbox's `rawDepths`: |median ln ratio| ≤ .002 on ≥ 95% of frames. Test one raw scene before hashing the 60.
3. **KITTI reading (description, plus a KILL-only branch).** Use the X22 records (`results/x22/records.jsonl.gz`; MoGe-2, K, P_whole; the 19 X18 drives). Compute V_hi, then V with an assumed σ_τ of .010 and .020 ln subtracted. There are no twins there, so there is no PASS branch. A fresh agent builds it, not D2's drafter.
4. **Plants on synthetic records.** Fix n and the marks.
5. **Freeze.** RULES.md, two fresh reviews, commit, `code_identity()`, DEPTH_GUARD.

### GPU step (one Slurm job, ≤ 4 GPUs; plan 2.0 GPU h, cap 3, hard stop 4)
- **Data.** NYUv2 raw, 60 base scenes [E; MoGe-2 test only, `code/train_overlap.md` l.33], picked by sha256 of the scene name.
  - Per place: 40 frames evenly spaced over up to 60 s (scenes under 15 s are dropped by frame count only).
  - Each frame gets a **twin**: the next synced RGB-depth pair, ≤ 70 ms later.
  - Feeding: whole, undistorted frames; true K; MoGe-2 ViT-L at 3,600 tokens. MetricAnything as the second model.
- **Per-frame error.** e_{p,t} = median over valid truth pixels (0.5-10 m) of ln(D̂/D).
- **Arms:**
  - **T** (deployable tuned trivial, description): MoGe-2 with the clip-median own focal (U) + .0407.
  - **T_c** (decision baseline): MoGe-2 with K + c_f, a family constant fitted leaving one place out on the other NYU places. Label: [calibration, same-family truth], as RULES §2 allows.
  - **P\*_c** (diagnostic ceiling): every frame of place p gets T_c's place-mean error.
  - The U against K contrast (the focal channel) is a description.
- **Estimand.** Take ε = e + c_f.
  - σ²_w = pooled within-place variance; σ²_b = variance of the place means.
  - σ̂²_τ = ½ · mean over twins of (e_t − e_t′)². This is an upper bound on truth noise, because the model barely changes in 70 ms.
  - **V_hi** = σ²_w / (σ²_w + σ²_b). **V_lo** = (σ²_w − σ̂²_τ) / (σ²_w − σ̂²_τ + σ²_b).
  - Also printed: G_hi = 1 − A(P\*_c)/A(T_c), with A = place mean of the frame-mean |ε|.
  - For zero-mean errors G = 1 − √(1−V), so G 20% ↔ V .36 and G 10% ↔ V .19 [ESTIMATE: 1 − .8², 1 − .9²].
- **Unit:** the place. 2,000-draw place bootstrap, 90% intervals. Sensitivity: blocks by scene type, plus PU1's ruling if it is committed before the freeze. Windows of 5 s, 15 s and the full clip; the decision uses the full clip.

**PASS** [MoGe-2, NYU, E, K, whole, raw]: V_lo ≥ .36 with its lower end ≥ .19. All controls hold, and ≥ 80% of places have twins.

**KILL:** the upper end of V_hi < .19 for **both** MoGe-2 and MetricAnything, with the controls holding. This means the ceiling is under 10% even if truth noise counts as removable.

**Otherwise UNCLEAR.** A failed control means NOT READ, never a kill (PA1, D92).

**Positive control.** Multiply the saved predicted maps by exp(η_t), with η an AR(1) process, σ = .05 ln, ρ ∈ {0, .5, .9}. Each twin shares its partner's η. Over 200 draws, PASS must fire on ≥ 80% at ρ = 0 and at ρ = .5; ρ = .9 is printed only.
**Instrument check:** focal × exp(N(0, .07²)) through the real camera path must raise V_hi (X22 C3: a ×1.10 focal moves depth .055-.080).

**Negative control.** Rescale the predictions so that e_{p,t} = ē_p plus the observed twin noise. KILL must fire on ≥ 80% and PASS on ≤ 5%. Implementation check: e ≡ ē_p gives V = G = 0.

**Truth-floor control.** Plant exp(N(0, .02²)) into the truth maps. σ̂_τ must rise by .02 in quadrature, ± .005.
**Flag:** if V_lo halves when the truth is limited to 1-3 m, label it "truth suspected". Stage 2 then needs the lead's review.

**Power [ESTIMATE].** SE of σ²_b from 60 places ≈ √(2/59) ≈ .18 relative, so SE(V) ≈ V(1−V)·.18.
- At V = .50: SE .046, lower end ≈ .42 → PASS readable.
- At V = .10: SE .017, upper end ≈ .13 < .19 → KILL readable.
- The plants replace this guess.

**GPU hours [ESTIMATE].**
- 60 × 80 = 4,800 frames × .435 s = .58 h (MoGe-2).
- MetricAnything: speed not measured; ≤ 2× assumed → ≤ 1.16 h.
- Smoke test .25 h. **Total ≈ 2.0 h.**
- U, K and focal variants cost nothing extra: the network runs once per picture (`code/x22/run.py`, class Model).
- Saved maps: 4,800 × 2 × 640 × 480 × 2 B ≈ 5.9 GB on /freespace.

**Data.**
- NYU raw subset ≤ 70 GB, with the lead's yes: 60 scenes ≈ 55 GB [D6 ESTIMATE, 428/464 × 60; the 428 GB is MEMORY].
- KITTI records are committed.
- ARKitScenes is dropped from stage 1: trained on, part of .0407's fit, and Gate 2 already seen (C_D6 M1).
- A click-through, or only one 428 GB archive (over the 300 GB per-set cap), means an owner ask or stop.

**What each outcome decides.**
- **PASS:** stage 2 becomes eligible after the paper. It stays [E].
- **KILL:** depth-prior scale pooling is closed indoors → "not at all". Offer the main lead one [E, K, whole] limit sentence. This does not bound IMU/VIO or trajectory claims (C_D6 F2). Driving stays only as a KITTI-raw truth-floor question that needs the owner's form; the default is to close.
- **UNCLEAR:** stop.
- **NOT READ:** fix the instrument once, or stop.

### Critic points rejected
- **C_D2 fix 1 (PASS at D ≥ .018):** replaced by the measured twin nugget. KITTI gets no PASS branch.
- **C_D6 M4 (freeze PU1 first):** a pre-registered block sensitivity check is used instead of waiting on an uncommitted ruling.
- **C_D6 M9 as a reason to drop:** the within/between share for a calibrated metric model is unknown (X_novelty). Q-VO-3 checks this.
- **C_D1 "not at all":** accepted for D1 as written. Its parts live on in stage 2.

## 4. Baselines and metrics (stage 2, only after a PASS)
**Bed:** TUM RGB-D or KITTI raw/odometry (owner's form); [E] case studies.
**Back end:** DPVO, or the DROID front end in pinned pure-VO mode, built without conda inside Slurm (Q-VO-6).

**Arms:**
- TA: mono, scaled once by MoGe-2 over the first k keyframes, + a per-camera constant [calibration].
- DI-scale: windowed MoGe-2 scale, from the same run.
- DI-dense: RGB-D mode with MoGe-2 × the same constant.
- T0: a no-depth scale prior.
- Pipeline control: the same code fed SGBM stereo (KITTI) or Kinect depth (TUM).

**Metrics.** Truth p_t, P_t; estimate q_t, Q_t.
- **ATE SE(3)** = √(mean‖p_t − (Rq_t + τ)‖²), with Umeyama and s = 1. It keeps scale error.
- **ATE Sim(3):** the same with s free. It hides global scale. Report both.
- **RPE(Δ):** E_i = (P_i⁻¹P_{i+Δ})⁻¹(Q_i⁻¹Q_{i+Δ}); translation RMSE and mean rotation. Δ = 1 m indoors, 100 m on roads. KITTI t_rel (%) and r_rel (°/100 m) over 100-800 m, with no scale fit.
- **Segment scale error:** σ_k = ln(estimated chord / true chord) over non-overlapping segments (2 m indoors, 100 m on roads).
- **Scale drift** = the Theil-Sen slope of σ_k against distance, in ln per m or per km (×100 ≈ % per km).
- **Global scale error** = signed ln s of the Sim(3) fit.
- **Floor** F = Σ_j M_j(DI) / Σ_j M_j(pipeline control), with M_j = mean_k |σ_k|.
- **Realised share** R = gain(DI over TA) / VO-0* ceiling.
- Failures are counted, never dropped.

## 5. Risks and odds
**Risks:**
- NYU raw access, size, sync and distortion.
- Slow Kinect bias that the twins cannot see (TB1).
- Places clustered by home.
- Novelty (Q-VO-3).
- A ceiling is not a realised gain.
- Everything is [E], and no fresh bed with ≥ 30 places is known. A confirmation needs 70-500 places for 5% (`PC/COLLECTIVE_KNOWLEDGE.md` l.128).
- The GPU account is full of paper jobs (NUDGES_LOG 23:39).
- The token setting: 3,600 is fixed; 1,200 tokens (VO-Depth E003) is a description.

**Odds [ESTIMATE]:**
- First test: PASS .35, KILL .25, UNCLEAR or NOT READ (access included) .40. Why: the ARKit ICC of .13-.26 implies 74-87% of centred variance lies within a visit (`research_reset/PREVIOUS_RESEARCH_REVIEW.md` l.52), and Gate 2's null was uncentred.
- P(paper-grade positive VO result within ~2 weeks) ≈ .35 × .45 (realised in stage 2) × .5 (no prior art, a usable bed) ≈ .08.
- P(a clean, citable limit) ≈ .30.

## 6. Recommendation: **after the paper**
- No paper claim waits on this (RULES §7).
- The GPU account is full of paper jobs.
- VO-0* is the cheapest test that can close the line cleanly or earn the owner's KITTI form.
- **"Start now" if** the lead wants the row-9 scope decision before submission, Q-VO-3 is clean, and a GPU slot is idle with no paper job queued.
- **"Not at all" if** Q-VO-3 finds the split published on ≥ 30 places; or NYU raw is a single 428 GB archive or a click-through the owner declines; or the owner closes VO scope.

**Owner asks (owner only):**
1. `ilab login` for each GPU step. The end time is unknown after the lapse around 22:58.
2. Any NYU raw click-through.
3. Stage 2: the KITTI odometry/raw form, and whether agents may use the link; terms for TUM, 4Seasons or Map-free if any.
4. Stage 2: confirm that the 12-20 ARKitScenes acceptance covers raw video, depth and poses.

**Team-lead asks:**
1. A scope yes for VO-0* as a depth-only measurement (DELEGATION.md l.9), logged in NUDGES_LOG; the main lead records it in DECISIONS.md under an X-number ≥ X31 (X_compliance B1-B2).
2. Route Q-VO-1..10, Q-VO-3 and Q-VO-4 first.
3. Download yes for ≤ 70 GB, logged in the DOWNLOAD LEDGER.
4. ≤ 3 GPU h (hard stop 4), one job, only when no paper job waits.
5. Two fresh reviewers and a blind recount. D2's drafter does not build.
6. A ruling that NYU raw belongs to the NYUv2 exposed group.

## 7. Online-chat questions (final; replaces every earlier numbering)
- **Q-VO-1:** Metric3D v1/v2 (arXiv 2307.10984, 2404.15506) SLAM tables: back end, mode, sequences, metrics; how the mono baseline was scaled; is global scale error shown?
- **Q-VO-2:** Does any depth-fed mono VO paper report a deployable scale-once or per-camera-calibrated control, or unaligned per-segment scale error? (Yin 2017, CNN-SVO, DVSO, D3VO, DF-VO, Tiwari 2020, XVO, ZeroVO, VGGT-Long, MegaSaM, citers of Metric3D v2.)
- **Q-VO-3:** For metric models (Metric3D v2, UniDepthV2, Depth Pro, MoGe-2, metric VDA, MapAnything, CUT3R, VGGT): is video depth error reported unaligned and per-sequence-scaled, or as a within/between-sequence variance split? On which sets, with how many sequences?
- **Q-VO-4:** NYUv2 raw: per-scene download or one archive; click-through; size per scene; durations and fps; RGB-depth sync; a Python projection matching the toolbox; scene-to-home mapping.
- **Q-VO-5:** Unaligned KITTI 00-10 drift for ORB-SLAM3 mono (no loops), DSO, DROID-SLAM mono, DPVO, DPV-SLAM.
- **Q-VO-6:** DROID-SLAM, DPVO/DPV-SLAM, ORB-SLAM3: licences; weight hosting; a conda-free build on Ubuntu 24.04 / Python 3.12 / CUDA 12 for sm_86 and sm_89; a pure VO mode; does RGB-D scale follow the input depth; a depth-prior input for DPVO; peak memory on KITTI 00.
- **Q-VO-7:** KITTI odometry and raw: form, licence, sizes; the raw drive behind each of 00-10; overlap with the Eigen/MoGe test drives and Virtual KITTI 2; OXTS accuracy and GPS outages; coverage of Uhrig 2017's depth.
- **Q-VO-8:** Are TUM RGB-D, EuRoC, 7-Scenes, ScanNet, NYU raw, MuSHRoom, VOID, Bonn, ETH3D SLAM, 4Seasons, NCLT or Map-free in the training data of MoGe-2, MetricAnything, FoundationGeo, UniDepthV2, UniK3D, DROID-SLAM, DPVO, MASt3R or VGGT?
- **Q-VO-9:** Fresh beds: open colour video with independent pose truth and per-frame depth, no form, ≥ 30 places, outside Q-VO-8's lists. Check VBR, Brno Urban, UrbanNav, FusionPortable v2, 4Seasons, Boreas, NCLT, Map-free, DDAD val, TUM RGB-D, EuRoC.
- **Q-VO-10:** TUM RGB-D: licence, number of distinct rooms, sync; was DIMED's TUM-Ref drawn from it? ARKitScenes raw: are the poses VIO or Faro-refined; is `lowres_depth` raw or fused; does the 12-20 acceptance cover raw files; bytes per video?

## Plan outline for PLAN.md
1. **Question:** §2. Why it matters: every depth-prior VO claim assumes per-frame headroom; our L6 lens asks it against a calibrated one-number baseline. What it is not: VO-Depth; vo1-vo4 (no per-drive truth anchor, no rig height, a live row-9 decision).
2. **Prior work [MEMORY]:**
   - Drift: Strasdat 2010, ORB-SLAM3, DSO.
   - Depth-prior VO: CNN-SLAM, DVSO, D3VO, DF-VO, Metric3D v2 with DROID.
   - Back ends: DROID-SLAM, DPVO/DPV-SLAM, MASt3R-SLAM, VGGT-Long, MegaSaM.
   - Video depth: DepthCrafter, VDA, CUT3R.
   - The gap: no deployable scale-once control, and no within/between split for metric models.
   - Q-VO-1..10 verbatim.
3. **Data:** NYU raw (stage 1, [E], ≤ 70 GB); X22 KITTI records (description); stage 2: TUM RGB-D, KITTI raw (owner). Excluded: ARKitScenes in stage 1, TartanAir, MuSHRoom, the D131 and Oxford Spires sets.
4. **VO-0*:** step 0 items 1-5; arms; V formulas; unit; marks; the four controls; power; 2.0 GPU h; the decision table.
5. **Stage 2 sketch (gated):** §4.
6. **Metrics box:** §4.
7. **Risks and odds:** §5.
8. **Asks:** owner 1-4, lead 1-6.
9. **Recommendation:** after the paper, with the triggers (§6).
