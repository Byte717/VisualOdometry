# VO track: plan (design only; nothing run, downloaded or searched)

2026-12-25, VO-plan session, for the team lead. Built from six drafts, each with an adversarial critique, plus novelty and compliance checks and one judge. `judge/JUDGE_NOTES.md` holds the formulas and the rejected points. [MEMORY] = unchecked literature; [ESTIMATE] = our arithmetic; every set named is exposed [E].

**Recommendation: after the paper.** Route the 10 lookups now: they cost no GPU and can close the line by themselves (triggers in §7).

## 1. Question
**On continuous video, what share of a frozen metric depth model's per-frame log-scale error varies within a sequence?** It is measured after the best one-number-per-camera calibration and net of truth noise.

- **Why it matters:** this share is the most any VO/SLAM scale sharing can remove from depth. How fast it varies sets the drift floor of depth-fed monocular VO: white error averages out, slow error becomes drift.
- **The gate:** build VO only if the ceiling is ≥ 20%.
- **Why this team:** depth-prior VO assumes this headroom, and no work we recall measures it against a calibrated one-number baseline (rule L6).

What we already know:
- X18 bounded only the per-drive offset: +.0061 ln [K, whole, KITTI].
- **For headroom:** og R18 puts 62-80% of per-image scale variance between views of one scene. In R2 A4, eight views cut ensemble |e| by 21-29%.
- **Against:** in Gate 2, ARKit pooling went .109 → .111, but that was uncentred, with a shared 9% bias.

**Not chosen:**
- D1, KITTI drift: it mostly measures the engine's own drift, is likely published (Metric3D v2 [MEMORY]) and needs a form. It becomes stage 2.
- D3, controls: these become stage-2 arms.
- D4, loop closure: low importance, and its control cannot fail.
- D5, VIO calibration: it reuses scales already read and spends fresh MuSHRoom.

**Not a repeat:** unlike vo1-vo4 there is no truth anchor and no rig height, it uses 60 places, and a live row-9 decision depends on it. VO-Depth is untouched.

## 2. Prior work [MEMORY] and lookups
- **Drift:** Strasdat 2010, ORB-SLAM3, DSO.
- **Depth priors:** CNN-SLAM, DVSO, D3VO, DF-VO, Metric3D v2 + DROID-SLAM.
- **Back ends:** DROID-SLAM and DPVO (both trained on TartanAir), MASt3R-SLAM, VGGT-Long, MegaSaM.
- **Video depth:** DepthCrafter, Video Depth Anything, CUT3R.

The questions are in `ONLINE_QUESTIONS.md`. Q-VO-3 (is the split already published?) and Q-VO-4 (NYU raw access) go first.

## 3. Data
| Set | Status | Truth | Use |
|---|---|---|---|
| NYUv2 raw, 60 scenes, ≤ 70 GB [ESTIMATE] | [E]; MoGe-2 test only | Kinect v1 | stage 1; lead yes if no form |
| TUM RGB-D | open? [MEMORY]; partly [E] | mocap + Kinect | stage 2, few rooms |
| KITTI odometry/raw | [E]; **owner's form** | OXTS, LiDAR | stage 2, 11 sequences |
| EuRoC | terms and overlap unknown (Q-VO-8, -10) | Vicon/tracker; no depth [MEMORY] | stage 2 paths; grey |
| ScanNet | owner's form; ScanNet++ in FoundationGeo | RGB-D fusion | not planned |

**Excluded:**
- ARKitScenes and Argoverse 2: training data of all five models, in the .0407 fit, and seen in Gate 2.
- TartanAir: trains the back ends.
- MuSHRoom: kept fresh.
- KITTI-360: the scout rejected it.
- D131 sets and Oxford Spires.

No fresh open set with ≥ 30 places is known (Q-VO-9), so results gate or limit; they never establish.

## 4. First test: VO-0* (depth only, no VO code, ≈ 2 GPU h)
**Step 0 (iLab CPU, ~1 agent-day):**
1. Stop if Q-VO-3 finds the split on ≥ 30 places.
2. Check the NYU projection against the toolbox on the labelled .mat that ML-2 is fetching: |median ln ratio| ≤ .002 on ≥ 95% of frames.
3. Run plants on synthetic records.
4. Cite X18-S1's split rather than repeat it. D2's drafter saw one stored e, so they build nothing.
5. Freeze: two fresh reviews, commit, `code_identity()`, DEPTH_GUARD.

**GPU step (one Slurm job, ≤ 4 GPUs):**
- **Frames:** 60 scenes by hash, 40 frames over ≤ 60 s each. Every frame gets a twin ≤ 70 ms later: 4,800 frames.
- **Feeding:** whole, undistorted frames. MoGe-2 ViT-L at 3,600 tokens with K; MetricAnything as the second model.

**Arms:**
- **T_c, the decision baseline:** K plus a family constant c_f, fitted leaving one place out [calibration].
- **T, deployable, description only:** clip-median own focal (U) + .0407.
- **P\*_c, the ceiling:** every frame gets its place-mean error.

**Estimand:**
- e = median ln(D̂/D) over pixels at 0.5-10 m; ε = e + c_f.
- σ²_w = within-place variance; σ²_b = variance of place means.
- σ̂²_τ = ½·mean over twins of (e_t − e_t′)², an upper bound on truth noise.
- **V_hi** = σ²_w/(σ²_w+σ²_b). **V_lo** = (σ²_w−σ̂²_τ)/(σ²_w−σ̂²_τ+σ²_b).
- Ceiling G = 1−√(1−V): G 20% ↔ V .36; G 10% ↔ V .19.
- Lag autocorrelation at 1, 5 and 15 s is described.
- **Unit:** place; 2,000 bootstrap draws, 90% intervals, home-grouping check.

**Marks:**
- **PASS:** V_lo ≥ .36 with lower end ≥ .19 (MoGe-2), and twins at ≥ 80% of places.
- **KILL:** upper end of V_hi < .19 for both models.
- **Otherwise UNCLEAR.** A failed control means NOT READ, never a kill.

**Controls:**
- **Positive:** AR(1) scale plants in the saved maps (σ .05; ρ 0, .5, .9) must PASS on ≥ 80% at ρ 0 and .5.
- **Negative:** frame error = place mean + twin noise must KILL on ≥ 80% and PASS on ≤ 5%.
- **Instrument:** focal jitter must raise V_hi.
- **Truth floor:** a planted .02 must be recovered to ±.005.
- **Flag:** if V_lo halves at 1-3 m, label the result "truth suspected".

**Power [ESTIMATE]:** SE(V) ≈ V(1−V)·.18 at 60 places, so V = .5 reads PASS (lower end ≈ .42) and V = .1 reads KILL (upper end ≈ .13).

**Cost:** MoGe-2 .435 s/frame (A6000, `results/x22/log.txt`) × 4,800 = .58 h. MetricAnything ≤ 1.16 h, smoke test .25 h. Total ≈ 2.0 GPU h (cap 3, hard stop 4), 5.9 GB of maps.

**What each outcome decides:**
- **PASS:** stage 2 becomes eligible.
- **KILL:** depth-prior scale pooling is closed indoors, and the paper gets one [E] limit sentence. IMU and trajectory claims stay open.
- **UNCLEAR:** stop.
- **NOT READ:** fix once, or stop.

## 5. Stage 2 (after a PASS only): baselines and metrics
**Back ends:** DPVO/DPV-SLAM, DROID-SLAM in pinned pure-VO mode, ORB-SLAM3. Built without conda (iLab rule) in one ≤ 1 GPU h Slurm job, which is the go/no-go.

**Arms:**
- **T0:** mono, no depth.
- **TA:** scale set once from MoGe-2 + a per-camera constant.
- **DI-scale:** windowed MoGe-2 scale.
- **DI-dense:** RGB-D mode.
- **Control:** the same code with sensor depth (Kinect, or SGBM on KITTI). It must pass.

**Metrics:**
- **ATE SE(3)** (Umeyama, s = 1; keeps scale error) and **ATE Sim(3)** (hides it).
- **RPE:** at 1 m indoors and 100 m on roads. KITTI t_rel % and r_rel °/100 m, with no scale fit.
- **Segment scale:** σ_k = ln(estimated chord / true chord).
- **Scale drift:** Theil-Sen slope of σ_k against distance, in ln/km (×100 ≈ %/km).
- **Global scale:** signed ln s of the Sim(3) fit.
- **Floor:** F = ΣM(DI)/ΣM(control).
- **Realised share:** R = gain over TA / ceiling.

Failures are counted, never dropped. KITTI 00-10 ≈ 6.2 GPU h [ESTIMATE].

## 6. Risks, odds, asks
**Risks:**
- NYU raw access, sync and distortion.
- Slow Kinect bias the twins cannot see (TB1).
- Places clustered by home.
- Prior art.
- A ceiling is not a realised gain.
- [E] sets only.
- A full GPU queue and ticket lapses.

**Odds [ESTIMATE]:**
- First test: PASS .40 (the judge said .35; R2 A4 points higher), KILL .25, UNCLEAR or NOT READ .35.
- A paper-grade positive VO result in ~2 weeks: ≈ .08.
- A clean, citable limit: ≈ .30.

**Owner only:**
- `ilab login` for the GPU step.
- Any NYU click-through.
- For stage 2: the KITTI form, and confirmation that the 12-20 ARKitScenes acceptance covers raw video, depth and poses.

**Team lead:**
1. Route Q-VO-1..10 now.
2. At the trigger, approve VO-0* in NUDGES_LOG; the main lead records a D-number and an X-number ≥ X31.
3. A download yes for ≤ 70 GB.
4. ≤ 3 GPU h, run when no paper job waits.
5. Two reviewers and a blind recount.
6. Rule that NYU raw sits in NYUv2's exposed group.
7. Stage 2 only: the VO scope yes (DELEGATION.md).

## 7. Recommendation: after the paper
**Why:**
- No paper claim waits on this.
- The GPU queue is full.
- VO-0* is the cheapest test that can close the line or earn the KITTI form.

**Start now instead if** all three hold:
- the lead wants the row-9 decision before submission;
- Q-VO-3 comes back clean;
- a GPU is idle.

**Not at all if** any one holds:
- Q-VO-3 finds the split for a MoGe-2-class model on ≥ 30 places;
- NYU raw is one 428 GB archive, or its click-through is declined;
- the owner closes VO scope.

Files: `CONTEXT_BRIEF.md`, `drafts/`, `critiques/`, `judge/JUDGE_NOTES.md`, `ONLINE_QUESTIONS.md`.

---
**Lookups added by the team lead, 2026-12-25 (research_autonomy/context/online/VO_LOOKUPS.md, 87a5e0f)**
- **Q-VO-3:** no paper gives the within/between-sequence split as a number for a single-image metric model.
  - "What the Averages Hide" (arXiv 2611.20518, Fig. J.3) PLOTS both parts for 12 models, MoGe-2 included, on 8 TUM sequences. Read off the plot, about 92% of MoGe-2's variance is between sequences, but those sequences were filmed to differ.
  - With 8 places (fewer than 30), VO-0* narrows rather than closes. Cite it, and frame VO-0* as the many-place, truth-noise-netted version.
- **Q-VO-4:** NYU raw comes as 37 zip parts by room type, 407.6 GB in total, largest part 27.05 GB; no form, no licence line.
  - RGB and depth are unsynchronised, and no scene-to-home map was found.
  - So 60 scenes means picking 2–3 parts (re-check the ≤ 70 GB cap against the actual part sizes) plus a sync step.
  - A projection script with the official constants exists (GPL-3.0; not run; read its constants, don't copy code).
