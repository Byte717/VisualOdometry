# Critique of D3 (controls), adversarial

Critic agent, 2026-12-24. Design review only; nothing run, downloaded or computed from stored records. [ESTIMATE] = my arithmetic. [MEMORY] = unchecked literature.

**Checks that held:** X17 (RESULT l.15), X18 (RESULT l.39, l.43), Gate 2's 9% (G2_RESULT l.18), ANSWERS.md l.83, fb866de, DELEGATION.md l.9 (lead decides VO scope), and D3's arithmetic (GPU sum, half-widths, odds). Nit: L6 is now COLLECTIVE_KNOWLEDGE l.180.

## Scores
Importance 5 · Decisiveness 3 · Feasibility 5 · Compliance 7 · Novelty 4

## FATAL
**F1. The main contrast gives a truth-fitted calibration to one side only.**
- T1c gets a per-camera log offset fitted on the truth of other venues. A1 gets raw MoGe-2.
- That offset is the big lever. In X18 a same-camera calibration bought MoGe-2 +61.5% [52.3, 69.1] (whole, K, [E]); MoGe-2 was ".086 too near" on KITTI (X18 RESULT l.44).
- Gate 2 saw a 9% overestimate on ARKit, shared by the views of one room (ensemble, [E]).
- If drift is small, M_A1 carries that bias (|ln 1.09| ≈ .086 [ESTIMATE]) and T1c does not. G then goes negative and D3 prints PASS ("one number reproduces the gain") when the cause is calibration.
- PASS also never requires a gain to exist (A1 beating T0).
- **Fix:** add A1c, which is A1 fed MoGe-2 × exp(c_LOVO). Score G on A1c against T1c and keep A1 as a readout. Add to PASS: A1c beats T0, with the lower end of its interval above 0.

## MAJOR
**M1. The engine differs, and the engine is SLAM, not VO.**
- A1 runs DROID in RGB-D mode and T1c runs it mono. So G mixes in what depth does for shape and tracking, not only scale.
- Over 45 s in one room, DROID's global bundle adjustment and proximity edges likely erase most drift [MEMORY]. P2 then fails and the result is VOID. D3's own odds already put P2's failure at .4.
- **Fix:** an engine-matched anchor arm, RGB-D mode with MoGe-2 depth on the first k keyframes only (see Q-VO-10). Run in VO mode: DPVO, or the DROID frontend with no loop closure. Pre-register a minimum drift: the dev spread of O2 against O1.

**M2. The truth and the positive control share the iPad.**
- Step 0 checks LiDAR against ARKit poses. If ARKit fuses LiDAR (Q-VO-4), that check passes by construction.
- P2 is fed the same LiDAR, so it can pass through shared error, while A1 alone pays for ARKit's scale error. This is TB1.
- The fallback "switch to TUM" cannot reach n = 60: TUM has about 4 rooms [MEMORY] and is marked "seen" (DATASET_CANDIDATES l.1436).
- **Fix:** check truth against the Faro scans (DATASET_CANDIDATES l.2232; see Q-VO-9). Write in the rules what happens if Q-VO-4 comes back yes.

**M3. The power plant is circular.**
- The per-venue SD of .35-.5 has no source.
- P1 plants values the planner chooses, so it only confirms the planner's guess.
- **Fix:** run every arm on the 20 dev visits first (tuning only). Measure the paired SD and the drift. Then freeze n and the marks before reading any scored venue.

**M4. The controls guard one verdict only.**
- The placebo gates PASS. A KILL needs neither the placebo nor P2, so seed noise could produce one.
- The DROID seed spread may be near zero, which would leave the placebo empty.
- "A2-LiDAR within .005 ln of O2" is stricter than step 0's .02 floor, and no consequence is stated.
- **Fix:** make the placebo and P2 gate both verdicts. Tie the tolerance to the measured truth floor.

**M5. Training overlap pushes the test toward KILL.**
- MoGe-2 trained on 449K ARKitScenes frames, and train_overlap.md says to "assume our sites were seen".
- So a KILL cannot read "anchor story dead indoors". Only a PASS is a conservative limit.
- A venue is not a place: "homes unknown" (DATASET_CANDIDATES l.2291).
- **Fix:** write this asymmetry into the decision table, and cluster venues by home where possible.

**M6. The bed is far from the field's claim, and the follow-ups lack power.**
- The published claim is about km-scale driving drift [MEMORY].
- The chain ARKit → TUM (~4 rooms) → KITTI (11 sequences with truth [MEMORY]; owner form) never reaches n = 60, and none of it is fresh.
- **Fix:** label the follow-ups as case studies, or find a fresh VO bed counted by places (a new lookup).

**M7. Owner steps are hidden, step 0 is mislabelled, and the build risk is high.**
- The Kerberos ticket lasts about 24 h and runs to 2026-12-25 18:52 (DELEGATION.md). A test after the paper needs the owner's login, which D3 lists only under "Later".
- "CPU step 0, no model" contains an ~18 GB download, a DROID build and a GPU smoke test.
- The build:
  - iLab runs Ubuntu 24.04 with Python 3.12, and its rules say "Do not use Anaconda" (MACHINE_INVENTORY.md).
  - GPUs are visible only inside Slurm, and nvcc is not inventoried [OPEN].
  - DROID ships a conda environment with old PyTorch and CUDA pins [MEMORY].
  - Its weights are on Google Drive (fb866de).
- prep_video.py reads no ARKit poses, so fetching poses is new code.

**M8. Possible truth leak.**
- If A2's "2 m windows" are cut on the true path, A2 uses truth.
- **Fix:** cut them on A2's own estimated path, or by time.

## MINOR
- **F4/F5 cost:** .62 h is one 12,000-frame MoGe-2 pass. Two prior reruns plus two A1 DROID reruns ≈ 1.24 + .44 = 1.68 h, so the total ≈ (4.35 + 1.68) × 1.4 ≈ 8.4 GPU h, over the cap [ESTIMATE].
- 5.4 img/s is X22's average over 5 models, not MoGe-2's own speed.
- F5 "cut" is undefined for ARKit video. ρ is unstable when M̄_T0 − M̄_A1 ≈ 0. The ≥90%-posed filter selects easy visits; add an intention-to-treat reading. The 15% margin has no stated reason.
- ARKitScenes and AV2 are VO-Depth's home cohort (EVALUATION_2026-12-24b_judge.json). Send a note via the owner to FOR_VO_DEPTH.md.

## New lookups
- **Q-VO-9:** Are ARKitScenes raw poses registered to, or refined against, the Faro scans?
- **Q-VO-10:** Does DROID's RGB-D mode accept frames with no depth? Does DPVO take a depth prior?
- **Q-VO-11:** Has any paper compared a deployable first-frame metric-scale initialisation with per-frame metric depth in mono VO?

## Verdict
Careful and honest about its odds, and "after the paper" stands. Before any yes, fix F1 (add A1c) and M1-M4. As written, a PASS can come from calibration alone, a KILL from seed noise, and VOID is the likeliest outcome.
