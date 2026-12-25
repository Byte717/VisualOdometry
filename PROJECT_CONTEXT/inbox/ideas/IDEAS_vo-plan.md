# Ideas of the VO-plan session (lens: visual odometry and multi-frame metric depth)

## Cycle 1, filed 2026-12-25 00:25 EST
- **Method.** Four specialists, one sub-angle each: lens from motion, multi-frame scale without VO, ground truth through motion, and VO protocol science. They proposed 6 ideas, and one adversarial filter kept 2.
- **Checks.** Nothing has run. Only committed results, field names and counts were read.
- **The bar.** `PROJECT_CONTEXT/plans/VO_TRACK/PLAN.md`. Its VO-0* (within-sequence share of the error) and stage 2 are not re-proposed here.

### VO-1. Clip focal from video, behind a frozen reliability gate
- **Question:** on camera-unknown handheld clips, does a shared-intrinsics SfM focal recover most of MoGe-2's focal channel? It is used only when its own confidence is tight, and it must beat the deployable video baseline T (clip-median own focal + .0407).
- **Why new:**
  - The focal is 58% of MoGe-2's squared size error [cut, 7 DIMED sets] (`knowledge/depth_ideas_tested.md` l.43). The true camera buys +19.5 [13.1, 26.5] over U + .0407 [E, P_whole] (X18 RESULT l.89).
  - VO-0* uses K in its baseline, so it cannot see this channel (critique C_D6 F2(a): "the only VO-like gain with prior evidence").
  - This is a pre-registered test of R2 Gate 2's post hoc line, ARKit 10.1% [3.5, 17.9] with a gate (`R2/G2_RESULT.md`). It is not a student rescue: MoGe-2 stays frozen, the gate is frozen on dev, the bed is new and the baseline is stronger.
  - It is not a PA1 reopen: R3.cam1A and R3.tt1 read the focal from images, not from motion.
- **Decision it would change:**
  - Scope, row 9: a PASS makes "clip calibration + frozen MoGe-2" a camera-unknown VO-track deliverable that needs no VO back end, beside or before VO-0*. A KILL closes C_D6 F2(a).
  - Paper: one [E] sentence either way.
- **Cheapest decisive test:**
  - **Step 0 (CPU minutes, on X22's whole-photo records).** Stop if K beats U + .0407 by less than 5% on NYUv2, ETH3D and iBims-1. Also stop if the median place-mean |ln(f_model/f_true)| is below .03.
  - **Step 1 (dev).** On the R3 devpack, use Gate 2's pycolmap recipe and freeze a gate: at least 50% of frames registered and σ(ln f) ≤ .015. The gate must reject the AV2 clips where SfM fails.
  - **Step 2 (decision, TUM RGB-D [E]).** Unit: rooms. c_X = median ln(D_X/D_K), which needs no depth truth.
    - **PASS:** coverage ≥ .5, median |ln(f_V/f_true)| ≤ .03, and R = 1 − Σ|c_V|/Σ|c_T| ≥ .7 with its lower end ≥ .5.
    - **KILL:** coverage < .2, or the upper end of R < .3.
    - **Positive control:** a 1.15 centre crop must return ln 1.15 ± .02 in at least 80% of accepted clips.
    - **Motion controls:** pure-translation (xyz) clips rejected; pure-rotation (rpy) clips accepted.
- **Cost:** about .7 GPU h (cap 1.5, ≤ 2 GPUs), about 8 CPU h, ≤ 15 GB of TUM (needs its own download yes) and 10-12 agent h.
  - Owner: `ilab login`, plus any TUM click-through.
  - Team lead: a multi-frame scope yes, a download yes and an X-number.
- **Odds:** step 0 stops it .25; PASS .30; KILL .20; UNCLEAR or NOT READ .45. For under 1 GPU h, it settles whether ordinary video can reach the model's largest error channel.
- ONLINE: Has a video self-calibrated focal (COLMAP, AnyCam, VGGT, MegaSaM, multi-image GeoCalib) been fed to a frozen metric depth model and scored against known K and a calibrated constant? On how many places? What focal accuracy does self-calibration reach on casual video, by motion type? Is TUM RGB-D in MoGe-2's or MetricAnything's training data?

### VO-3. A truth-free jitter meter: per-frame scale from ratios of 3D distances between matched points
- **Question:** can the within-clip part of a frozen model's scale error be measured with no depth truth and no poses, and how much of VO-0*'s ceiling does pooling on that signal alone realise?
  - The measurement uses ratios of 3D distances between matched keypoints across frames. In a rigid scene, the median of ln(‖X_i^t − X_j^t‖ / ‖X_i^t′ − X_j^t′‖) ≈ n_t − n_t′.
- **Why new:**
  - VO-0* reads the within-place variance against Kinect truth, and its twins bound only fast truth noise; "slow Kinect bias" is PLAN §6's top risk. The meter needs no truth. Run on the Kinect maps themselves, it measures that slow truth drift on the real bed.
  - X12's test-time views were augmentations of one photo. This uses distinct real frames.
  - R2 Gate 2 pooled size through global SfM, uncentred, on the U ensemble. This needs no registration and is centred.
  - Neither X18-S1 nor LS2 measures within-clip consistency without truth.
- **Decision it would change:**
  - VO-0*'s rules before the freeze: V_model becomes co-primary, so a PASS cannot come from Kinect noise.
  - Stage 2: if pose-free pooling realises at least .7 of the ceiling, no VO back end is needed for depth scale. Pose-free pooling then becomes stage 2's tuned trivial baseline.
  - A route to a fresh [F] jitter reading on video with no depth truth.
- **Cheapest decisive test:**
  - **Step A (CPU, R3 devpack ARKit video, description only).** The meter is READY only if all four hold:
    - AR(1) plants are recovered within ±.01 in at least 80% of draws;
    - a focal-jitter plant moves the meter within ±25% of the truth-based rise;
    - an "every frame = place mean" null reads within .01 of the floor;
    - the pair-level slope against truth is in [.8, 1.2].
    Otherwise the result is NOT READ: drop the meter, which is never a kill.
  - **Step B (CPU, on VO-0*'s saved NYU maps, no extra GPU).** Use VO-0*'s PASS and KILL bars on V_model. Variances must add up: σ²_w(e) ≈ σ²_w(model) + σ²_w(truth), within ±25%.
- **Cost:** ≤ 2.5 CPU h, 0 GPU h for steps A and B, 0 GB, about 8 agent h. An optional fresh step C would take about .7 GPU h and ≤ 30 GB.
  - Team lead: a scope ruling, because keypoint matching touches "tracking" in AGENTS.md §2.
- **Odds:** the instrument is READY .6. It changes at least one written decision .45. A fresh paper-grade jitter sentence .18.
- ONLINE: Is pose-free relative scale from pairwise-distance ratios (as in TEASER++ scale estimation [MEMORY]) used to measure single-image depth flicker? How large is Kinect v1's structured scale error at 1-4 m, and does it change along a sweep?

### Killed or merged (one line each)
- **VO-2, a parallax-pinned shift on driving:** on KITTI the error is the crop plus a per-camera scale, not the focal. Its neighbour frames need the owner's form. Its step 0 is folded into VO-1.
- **VO-4, Kinect vs mocap on TUM:** largely answered (DIMED p.44 finds scale 1.00, ANSWERS.md l.126). TUM's Kinect is not NYU's. X21 and ML-2 hold this lens.
- **VO-P1, rescoring stored frames with VO-style scores:** stored KITTI frames are 1-181 apart, so it reduces to X18 Test A's split.
- **VO-P2, a protocol ledger of published depth-prior VO tables:** this is a literature task. Its columns were added to Q-VO-1 and Q-VO-2 in `plans/VO_TRACK/ONLINE_QUESTIONS.md`.

---
**Team lead triage (2026-12-25 00:25 EST):** VO-1 and VO-3 are DEFERRED behind the owner's VO-track decision (the plan recommends after the paper). Rerank both when the track opens; VO-3 (CPU only) goes first then. Kill list: accepted.
