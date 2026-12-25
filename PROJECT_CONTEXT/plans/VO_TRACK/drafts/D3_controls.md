# D3 draft: protocol and controls for metric depth priors in monocular VO

Planning agent, angle D3, 2026-12-24. Design only; nothing was run, downloaded or computed. Repo numbers cite their file. [ESTIMATE] marks my own arithmetic. [MEMORY] marks unchecked literature.

## 1. The question
**How much of the metric-scale gain that a metric depth prior gives monocular VO comes from one number per sequence (an init-only anchor plus a per-camera constant)? And do alignment, segment length, frame subset, intrinsics or feeding flip that verdict?**
- **Field.** Metric depth models are fed into DROID-style VO as "pseudo RGB-D" and credited with metric scale and less drift [MEMORY]. Sim(3) alignment hides global scale; SE(3) is dominated by it. I recall no paper that separates the anchor's share from the per-frame share (Q-VO-1).
- **Fit with this team:**
  - **L6** (COLLECTIVE_KNOWLEDGE l.174): the tuned trivial baseline erased the gain in three tracks.
  - **og R18** (knowledge/older_generations.md l.64): 62-80% of the per-image log-scale variance lies between views of one scene [MEASURED].
  - **R2 Gate 2** (G2_RESULT.md): on ARKit video the ensemble's 9% overestimate is shared by the views of one room. Pooling views cannot remove it [E].
  - **X18** (SCOPE_MEMO.md): beyond a same-car constant, a perfect per-drive offset buys MoGe-2 only +.0061 [.0029, .0100] ln [E, whole, K]. It leaves "a per-frame metric source" unbounded; D3 is that test, in trajectory space.
  - **X17**: on KITTI with K, the constant gives +38.4% [30.7, 45.1] whole but −50.2% [−88.1, −20.6] cut [E].
  - **PA1**: 14 of 43 kills were clean; kills need a positive control.
- **Prediction, written before any run.** The prior's per-frame log error is e_t = b_cam + b_seq + n_t.
  - The anchor plus the per-camera constant removes b_cam.
  - b_seq hits the anchor and per-frame use alike (Gate 2).
  - So per-frame use wins only where VO's own drift exceeds the jitter n_t that the prior injects.

## 2. What is different from vo1-vo4 and from VO-Depth
- **vo1/vo2** (wording fix; drive's own depth truth, 9 short drives): D3 scores real VO trajectories on continuous video, against pose truth, over 60 venues, and decides whether a track opens.
- **vo3** (camera height, duplicating VO-Depth's E007/GPA-K): left out.
- **vo4** (shared truth bias, no power): step 0 checks truth against truth and fixes n by plants before any GPU.
- **Scope:** DELEGATION.md now makes "whether visual odometry enters the goal" the lead's call. D3 trains nothing and touches no VO-Depth folder.

## 3. Prior work [MEMORY] and lookups
**Prior work:**
- Scale drift: Strasdat 2010; DSO 2018 with TUM monoVO; ORB-SLAM3.
- Protocol: Sturm 2012 (ATE, RPE); KITTI t_rel (Geiger 2012); Zhang & Scaramuzza 2018 (Sim(3) for mono, SE(3) for RGB-D); evo. Repo-sourced: recalibrating KITTI's cameras cut three VO programs' errors by about 30% (ANSWERS.md l.83).
- Priors in VO: CNN-SLAM, DVSO, D3VO, DF-VO, MegaSaM; Metric3D v2 (metric depth into DROID-SLAM, less KITTI drift). Engines: DROID-SLAM, DPVO, MASt3R-SLAM, VGGT-SLAM.

**Lookups:**
- **Q-VO-1:** Which papers feed metric depth into mono VO? For each: data, SE(3) or Sim(3), and whether an anchor or per-sequence-scale control is reported. *If such a control exists, D3 shrinks to protocol flips or closes.*
- **Q-VO-2:** Metric3D v2 (arXiv 2404.15506): its VO table, sequences, alignment and baseline mode. *This names the claim that step 2 retests.*
- **Q-VO-3:** ARKitScenes raw: frame rate, duration, pose source (ARKit alone or Faro-refined), raw-data terms. *Sets the truth floor and clip length, and whether the owner's acceptance covers raw video.*
- **Q-VO-4:** Does ARKit tracking use the iPad's LiDAR? *If yes, step 0's truth check is not independent.*
- **Q-VO-5:** TUM RGB-D: licence, click-through, size, number of rooms, and use in model training. *Decides whether the lead's yes suffices.*
- **Q-VO-6:** DROID-SLAM and DPVO: licences, weight hosting (a Drive quota stopped X21, fb866de), forks that build on PyTorch 2.x and CUDA 12. *Sets the build risk.*
- **Q-VO-7:** Papers where SE(3) vs Sim(3), segment length or frame subset reverses VO rankings. *Novelty of the protocol half.*
- **Q-VO-8:** KITTI odometry: which form, and how large? *Sets the exact owner ask.*

## 4. Data
**(a) No owner action.** The lead's download yes suffices if Q-VO-3 and Q-VO-5 confirm the terms.
- **ARKitScenes raw video** (terms accepted earlier, DATASET_PROVENANCE.md). [E] (Gate 2, Block D); in the training of MoGe-2 (449K frames) and four other models (train_overlap.md). Truth: ARKit VIO poses; iPad LiDAR for the positive control. ~1,600 venues [MEMORY]: tune on the 20 Gate 2 dev visits, score 60 new venues. 80 × 450 frames × ~.5 MB ≈ 18 GB [ESTIMATE]. Nothing continuous is on disk (R2 PROTOCOL.md, Amendments 3-4); code/prep_video.py already streams frames.
- **TUM RGB-D**, step 2. Exposure: partly [E] (DIMED TUM-Ref, 215 images). Training: not checked [OPEN]. Truth: motion capture. Places: ~4 rooms [MEMORY]. Size: ~10 GB [ESTIMATE].
- **Argoverse 2 logs**, step 2. Exposure: [E], in all five models' training. Truth: LiDAR map localisation [MEMORY]. Logs are ~15 s [MEMORY].

**(b) Needs the owner.**
KITTI odometry and raw (registration form): [E]; test-only for MoGe-2, but MetricAnything trained on Virtual KITTI; OXTS RTK/INS truth; ~22 km [MEMORY]; the bed of the published claim. Also any click-through licence the lookups find.

**(c) Excluded:** TartanAir ([E]; DROID-SLAM's training set [MEMORY]); closed sets plus Newer College and Hilti-Oxford (DATASET_CANDIDATES.md l.2367); MuSHRoom and other fresh sets (would spend them); EgoWalk (ZED poses are not independent truth); ScanNet (trained on; forms); ETH3D SLAM test (public submission).

## 5. The decisive first test
**CPU step 0** (≤ 1 day, no model):
1. Pick venues by sha256 of the venue id. Use the middle 45 s of each visit at 10 fps.
2. **Truth floor.** Per visit, fit the scale λ that best aligns LiDAR depth of frame pairs 0.5 s apart under ARKit's relative poses. If median |ln λ| > .02, or more than 20% of visits exceed .05, switch to TUM.
3. **Power plant P1.** Build synthetic trajectories from the true poses with a planted offset, drift and anchor noise. At n = 60 the marks must read PASS at G = 0 and KILL at G = 25% in ≥ 80% of 200 plants each. Otherwise raise n or stop.
4. Build DROID-SLAM on ilab3 and smoke-test one dev visit. Stop if the projection exceeds 7 GPU h.

**GPU step:** ≤ 4 GPUs in one Slurm job, hard cap 8 GPU h. Protocol for every arm: [E, K given to VO and prior, whole frames].

**Arms:**
| Arm | What it is |
|---|---|
| T0, constant | mono DROID scaled so its initial depth equals the median of the other venues (no depth model) |
| T1, anchor | mono DROID scaled by the median ln(MoGe-2 / DROID) depth over the first k keyframes |
| **T1c, tuned trivial** | T1 plus a per-camera log offset fitted leaving one venue out; k tuned on dev |
| A2 | mono DROID rescaled per 2 m window by MoGe-2 (description) |
| **A1, published recipe** | DROID RGB-D fed MoGe-2 depth; depth weight tuned on dev |
| P2, positive control | A1 fed LiDAR × exp(N(0, .05²)) noise, no bias |
| Placebo | T1c from a second mono seed |
| O1, O2 | the true scale per sequence / per window (diagnostic only) |

**Estimand.**
- Per visit j: M_a(j) = sqrt(mean_w (ln s_{a,j,w})²), where s is the Sim(3) scale of window w (2 m of true path).
- G = 1 − mean_j M_A1(j) / mean_j M_T1c(j).
- Unit: the venue. Bootstrap over venues, 2,000 draws.
- Also printed: ρ = (M̄_T0 − M̄_T1c) / (M̄_T0 − M̄_A1).

**Marks:**
- **PASS** (one number reproduces the gain): the upper end of G < 15%, P2 holds, and the placebo has |G| < 5 with its interval spanning 0.
- **KILL:** G ≥ 15% with a lower end above 0.
- **Positive control:** P2 over its own T1c gives ≥ 15% with a lower end above 0. If P2 fails, a small G is VOID, not a PASS.
- **Negative controls:** the placebo. Also, A2 fed raw LiDAR must come within .005 ln of O2.
- **Readouts, not verdicts:**
  - F1: ATE_SE3 against ATE_Sim3.
  - F2: windows of 1, 2 and 4 m.
  - F3: keyframes against all frames.
  - F4: prior U against K (GPU rerun on keyframes).
  - F5: cut against whole frames (GPU rerun on keyframes).
  - A flip means both intervals exclude 0 with opposite signs.

**Power [ESTIMATE].** With a per-venue SD of .35-.5, the half-width is 1.96 × SD/√60 = 8.9-12.7 points. At G = 0 the upper end is 9-13 < 15, so a PASS is readable. At G = 25% the lower end is 12-16 > 0, so a KILL is readable. P1 replaces this guess.

**GPU hours [ESTIMATE].** 80 visits × 450 frames = 36,000 frames.
- MoGe-2 at 5.4 img/s (X22: 35,540 inferences in 1.84 GPU h): 1.85 h.
- DROID at ~15 fps [MEMORY]:
  - mono seed a, .67 h
  - seed b, .50 h
  - A1 with dev tuning, .83 h
  - P2, .50 h
- F4/F5 reruns of ~12,000 keyframes: .62 h.
- Sum 4.97 h; × 1.4 overhead ≈ 7.0 h. F4/F5 go first if the smoke test projects more than 7 h.

**Integrity:** rules, two fresh reviews, a freeze, one run, a blind recount with separate code.

**Decisions:**
- **PASS:** repeat on TUM (motion capture), then on KITTI with the owner's form.
- **KILL:** the anchor story is dead indoors. Keep F1-F5, and close the track if none flips.
- **VOID:** no drift to fix. Retry once with longer clips, or close.

## 6. Baselines and metrics
**Engines** [licences from MEMORY]:
- DROID-SLAM (BSD-3): medium build risk (CUDA extensions, Drive weights).
- DPVO (MIT): medium; second engine.
- ORB-SLAM3 (GPLv3): CPU only.
- MASt3R-SLAM (CC BY-NC-SA): description only.
- evo (GPL-3): the recount uses separate code.

**Metrics** (truth p_t, estimate q_t):
- **Alignment:** Umeyama, (s, R, τ) = argmin Σ‖p_t − (sRq_t + τ)‖². SE(3) fixes s = 1.
- **ATE_X** = sqrt(mean_t ‖p_t − (sRq_t + τ)‖²), also divided by the path length.
- **Global scale error** g = |ln s_Sim(3)|.
- **RPE_trans** at true path distances of .5 to 4 m. For driving: KITTI t_rel (%) over 100-800 m.
- **Windowed scale** M = sqrt(bias² + variance). The bias is the global part; the variance is drift.
- **Scale drift rate:** |slope| of ln s_w per 10 m indoors, per km for driving.
- **Failures:** frames without a pose are printed per arm. A visit counts only if every arm poses ≥ 90% of its frames.

## 7. Risks, odds, asks
**Risks:** ARKit truth is VIO, and its shared error pushes ρ toward 1 (step 0 and TUM guard). Exposed, in-training data can only limit a claim. Novelty is unchecked; "Sim(3) hides scale" is textbook. DROID build and Drive quota. GPU slots held by X23-X25 (NUDGES_LOG, 23:13-23:18). No effect on the paper.

**Odds [ESTIMATE]:**
- Step 0 .6 × P2 holds .6 × PASS .55 ≈ .2 for the first test.
- Clean KILL ≈ .1 (.6 × .6 × .3; it needs drift, so ≈ 0 when P2 fails). VOID, unclear or stopped ≈ .7.
- P(paper-grade result within ~2 weeks) ≈ .15.

**Owner:**
- Nothing for the first test, if the accepted ARKitScenes terms cover raw video (Q-VO-3).
- Later: the KITTI form, any licence, and ilab login renewal.

**Team lead:** a scope yes (NUDGES_LOG); routing of Q-VO-1 to Q-VO-8; a download yes (≤ 25 GB plus DROID code and weights); ≤ 8 GPU h after X23-X25; an X-number, two reviewers and a recount agent.

## 8. Recommendation
**After the paper.** The test is cheap and controlled, but it changes no paper claim, needs a scope yes, has unchecked novelty, and has about a 1-in-5 chance of a clean PASS. Send Q-VO-1 to Q-VO-3 now.
