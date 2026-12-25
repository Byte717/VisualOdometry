# Critique of D4 (multi-session scale, loops): adversarial pass

Critic agent, 2026-12-24. Design only; nothing run, downloaded or computed from records. [MEMORY] = unverified. [ESTIMATE] = my arithmetic, shown.

**Scores (1-10):** importance 4, decisiveness 3, feasibility 5, compliance 6, novelty 4.

## Claims checked
- These citations are correct: og R18 (`knowledge/older_generations.md` l.64), the ARKit ICC (`PREVIOUS_RESEARCH_REVIEW.md` l.52), R2's +9% (`G2_RESULT.md` l.18) and X22's 1.84 GPU h (`X22/RESULT.md` l.3).
- **σ_n = .06 is mis-cited.** `R2/A_RESULT.md` l.19 gives .063/.044 for KITTI only (MetricAnything/ensemble, U, outdoor). The same line gives DIODE .175/.155, HAMMER .233/.178 and ETH3D .107/.112. It has no MoGe-2, ARKit or K value.
- **X18 is overstated.** Its marks "miss one of ±.03 or less" (`X18/RESULT.md` l.45), which is exactly D4's range.
- The MuSHRoom factors .9990-1.0208 are per room and device (`DATASET_CANDIDATES.md` #25). They are not ARKit's per-session scale.

## FATAL
1. **The test cannot show it sees its bars** (PA1; RULES §2).
   - The e^.03 control cannot fail. In RGB-D mode, input depth is DROID's only metric source, and bundle adjustment is scale-equivariant. So any correct code returns .03: this is an identity check, not a power check.
   - With the indoor sd values from the same line [U values on a K test], σ_n = .11-.23 and ρ = .9 give sd(Δ) = σ_n·√(2/15.8) = .039-.082. Then median |Δ| = .674·sd = .026-.055 [ESTIMATE], which falls in the NOT SHOWN or KILL zone.
   - The draft itself forecasts NOT SHOWN .30 plus NOT READ .20.
   - R2 suggests ρ ≈ 1: pooling 40 frames over 20 s gained nothing on ARKit (L1 .109, L2 .111, `G2_RESULT.md` l.9, [E, U]).
2. **Δ does not measure the question.**
   - (a) No rule makes the two sessions see the same space. b_place cancels only if they do, and between-view variance (62-80%) follows viewpoint, not time. A venue may span several rooms [MEMORY]. A KILL could simply mean "different coverage".
   - (b) Contrary to §2, the truth error does not cancel: ARKit's trajectory scale error is per session.
   - (c) Arm S uses iPad `lowres_depth` (`R2/PROTOCOL.md` l.53). If the released poses were fitted with it, the floor passes by construction (TB1).
   - (d) No arm merges sessions, and there is no Sim(3)-merge comparator. So the .02 bar is tied to no merge error.

## MAJOR
- **Straw-man baseline.** The L6 analogue in Δ is A2, one MoGe-2 scale per session, not T0. T0 uses no depth, so G ≥ 30% is near-certain and the G kill is near-impossible. What A1 ≈ A2 would mean is undefined.
- **A PASS has no route to a claim.** ARKitScenes is [E] and in MoGe-2's training (`code/train_overlap.md` l.15, 26). MuSHRoom has 10 rooms and is kept fresh (RULES §3 l.42); at n = 10 the half-width is .007·√4 = .014 [ESTIMATE]. KITTI is [E] and needs the owner's form. Map-free is not considered.
- **Camera protocol mismatch.** All variance evidence is U, but the test is K. vo3 was dropped partly for needing K.
- **Build risk.** iLab has Ubuntu 24.04, Python 3.12 and no Anaconda; GPUs are visible only in Slurm, and /tmp is 3 GB (`MACHINE_INVENTORY.md`). DROID-SLAM's CUDA extensions target older torch [MEMORY], and the RTX 4500 Ada is sm_89. MoGe-3 was already skipped over a source build (`A_RESULT.md`). The Open3D fallback has no monocular mode, so T0, T1, A2 and G would vanish: it is a different test.
- **Thin GPU margin.** I count 280 runs (80 mono, 80 A1, 80 S, 40 control), not 260. At 60 s each: 4.7 + 1.24 + 0.5 = 6.4 h. The 8 h cap breaks at (8 − 1.74)·3600/280 ≈ 80 s/run [ESTIMATE]. "~60 s" has no source.
- **Download size unsupported.** "~0.4 GB/video" shows no arithmetic. If `vga_wide` is stored as frames at 30-60 fps [MEMORY], a 1-2 min video is 1,800-7,200 frames × 0.4-0.6 MB ≈ 0.7-4.3 GB. For 80 videos that is 58-350 GB [ESTIMATE], above the 60 GB ask and possibly above the 300 GB per-set cap.
- **Odds not derived.** The forecast product .75 × .5 × .8 is stated without arithmetic.
- **Modest importance and novelty.** Devices that need metric maps usually carry an IMU. Map-free, MicKey and MASt3R already measure cross-session metric scale [MEMORY]. D4 changes no paper sentence, which is the reason vo2 was dropped.
- **Minor.**
  - Set a minimum path extent, because Umeyama scale is ill-conditioned on short paths.
  - The cross-venue negative control cannot fail.
  - The scope yes must name SLAM and map merging (AGENTS §2).
  - Missing owner asks: the ilab ticket ends 2026-12-25 18:52 (`DELEGATION.md`), and Map-free has terms.
  - The draft places the data on ilab1; the brief says ilab3.

## FIXES
1. **Planted-noise control.** Multiply arm S depth by exp(n_t) with known σ and ρ, or with MoGe-2 residuals moved from another venue. Plant a pass world (M = .015) and a kill world (.045). The rules must read each correctly in ≥ 80% of plants.
2. **Pilot for n.** Freeze an 8-venue pilot outside the 40 to estimate σ_n and ρ under K. Set n so the 95% half-width is ≤ (kill − pass)/3.
3. **Overlap gate.** Define it from truth poses only, before scoring (e.g. shared frusta ≥ 50%), and report Δ against overlap.
4. **Real baselines.** Make A2 the baseline that a PASS must beat. Add a Sim(3)-merge arm and tie the .02 bar to its error.
5. **U arm.** Feed MoGe-2's own focal to DROID.
6. **Step 0 before any ask.** Measure bytes per video from the raw `vga_wide` that R2 already fetched. Build DROID inside Slurm with TMPDIR on /freespace. Freeze the fallback as its own design.
7. **Fresh confirmation set before GPU.** Name one with ≥ 30 places (Map-free validation? Its terms are owner-only).

## Questions (after D4's Q-VO-1 to Q-VO-10)
- **Q-VO-11:** Do the ARKitScenes videos of one venue cover the same room? How many validation venues have ≥ 2 videos of ≥ 30 s?
- **Q-VO-12:** Are the ARKitScenes poses raw VIO, or refined to the Faro scan or the LiDAR? Does ARKit tracking use the LiDAR?
- **Q-VO-13:** What are `vga_wide`'s fps and format, and how many bytes is one video?
- **Q-VO-14:** Map-free: how many places per split, what is the source of truth scale, does it overlap MoGe-2's training, and what are the terms?
- **Q-VO-15:** Is there a DROID-SLAM build for Python 3.12, torch 2.x and sm_89?
- **Q-VO-16:** Why does MASt3R-SLAM use Sim(3)? Quote its reason [MEMORY: per-frame scale is inconsistent].

## Verdict
**Not decision-ready.** A kill-first test on an exposed set is a sound idea, and every arm is deployment-legal. But four things sink it as written:
- the control cannot fail;
- the power estimate rests on a KITTI ensemble sd;
- Δ ignores coverage and per-session truth error;
- a PASS has no fresh route to a claim.

Treat it as an after-the-paper candidate only after fixes 1-4 and 7.
