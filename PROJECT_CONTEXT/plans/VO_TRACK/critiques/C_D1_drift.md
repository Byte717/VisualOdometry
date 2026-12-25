# C_D1: adversarial critique of drafts/D1_drift.md (2026-12-24)

Design review only. I ran, downloaded and searched nothing. [MEMORY] = my recollection, unchecked. Paths start at `research_autonomy/` unless marked `PC/`.

**Scores (1-10):** importance 4, decisiveness 3, feasibility 5, compliance 7, novelty 3.

**Verdict:** Good bookkeeping, wrong estimand. G mostly measures DROID-mono's own drift. The KILL is the only branch that could change the paper, and no pipeline control protects it.

## FATAL
**F1. The primary contrast is close to foregone, and neither outcome moves a decision.** TA (DROID mono, no loop closure, scaled once at the start) mostly carries back-end scale drift. The draft agrees: "a PASS mostly confirms the literature", with PASS .6 against KILL .1 (§7). So G measures DROID, not MoGe-2. The quantity this team is placed to measure is n_t: MoGe-2's per-frame error, its size and whether it is independent across frames (CONTEXT_BRIEF §1, [OPEN]). It is not in the readout. A PASS only gates a fresh RTK set that does not exist yet (Q-VO-6), and the recommendation is "after the paper" either way. That fails RULES §7: no test that cannot change a claim.

**F2. The KILL has no pipeline positive control (PA1's failure mode).** P1 is a separate stereo run, so it only checks that there is room. P2 and P3 are statistical plants. None passes through the DI-scale code: r_t from 1/8-resolution DROID inverse depth, sky and far pixels, keyframe-to-frame mapping, the sign of k_cam. A bug there lowers G and gives a "clean" KILL with P1-P3 holding. Yet the KILL is the only branch the draft says changes the paper (§8).

## MAJOR
1. **The feeding is unstated: K or U for MoGe-2, resolution, masks.**
   - On KITTI whole photos with K, MoGe-2 is .086 too near (X18 RESULT.md, [E, K, whole]).
   - The constant helps there +38.1 [34.0, 42.4] (X22 RESULT.md l.22).
   - K against U can flip the floor.
2. **n = 11 is weaker than it looks.**
   - The 11 sequences come from 3 recording days, 7 of them from 2011_09_30 [MEMORY].
   - vo4 was dropped as underpowered with 28 drives (EVALUATION_2026-12-24b_judge.json).
   - τ = .15 has no source.
   - G is a ratio of sums, so one catastrophic sequence (01, highway [MEMORY]) can dominate it.
   - A percentile bootstrap at n = 11 under-covers.
   - The rule for lost tracking inside G is undefined.
3. **KITTI is doubly seen.** X18's files name 2011_09_30_drive_0016/0018/0027 and 2011_10_03_drive_0027, which I recall as odometry 04/05/07/00 [MEMORY]. Per-drive MoGe-2 offsets on about 4 of the 11 units were already looked at.
4. **k_cam is a scale taken from same-car truth.** It is allowed as an offset-calibrated baseline (RULES §2, like X18's R4c-LODO), but it must carry that label. There is no sensor-free arm, so the camera-unknown mission is untested. Rectification and image size differ by day [MEMORY], so k_cam pools unlike cameras.
5. **"No loop closure" is not defined for DROID-SLAM.** I recall its back end and final global BA add proximity edges, which act as loop closure [MEMORY]. Fix the mode for every arm, P1 included.
6. **The TB1 benefit is overstated.**
   - TB1 is open on DDAD and NYUv2 (PC/COLLECTIVE_KNOWLEDGE.md l.54), not on KITTI.
   - A k_cam fitted with RTK absorbs the camera-level bias.
   - The reported floor is therefore per-sequence bias only.
7. **P2 sets its plant spread "from P1"**, an outcome of the run. Fix the spread before the run.
8. **Hidden feasibility risks:**
   - MACHINE_INVENTORY.md says "Do not use Anaconda for non-course work", while the DROID and DPVO installs use conda [MEMORY].
   - GPUs are visible only inside Slurm, so the "CPU" build needs a GPU job. No nvcc is recorded.
   - lietorch on Blackwell is risky.
   - The ilab ticket ends 2026-12-25 18:52 (PC/DELEGATION.md).
   - Gate 2 stored 40 evenly spaced frames per AV2 log (R2/PROTOCOL.md l.27), so the AV2 smoke test may have no continuous video.
   - Full-resolution MoGe-2 maps need about 1241×376×4 B × 23,201 ≈ 43 GB [ESTIMATE, float32].
9. **Minor:** R2's shared 9% is the ensemble's, not MoGe-2's (G2_RESULT.md l.18). No code digest is recorded.

**What holds up:** 100 m chords, shared TA/DI-scale run, the N1 control, the exclusions (D131, closed sets), the owner's KITTI form, no VO-Depth contact, and DELEGATION.md letting the lead approve VO scope.

## FIXES
1. **Make the floor the primary estimand.**
   - Primary: F = Σ_j M_j(DI-scale) / Σ_j M_j(P1 stereo).
   - Add a decomposition of e_t (OXTS chords minus MoGe-2 scale) into sequence, segment and frame parts, with its autocorrelation at lags 1-30.
   - Demote G to a room check.
   - Pre-register what each F decides, for example "within 1.5× of stereo".
2. **Add a pipeline positive control.** Run the same mono run and the same DI-scale code, but with OpenCV SGBM stereo depth (CPU, calibrated baseline) in place of MoGe-2. It must PASS. Add an injected scale ramp on P1, which DI-scale must recover.
3. **Fix the feeding:** whole rectified frames; MoGe-2 with K as primary and U as secondary; valid mask, 1-80 m, DROID confidence; DEPTH_GUARD.
4. **Pin DROID's pure VO mode** for all arms: no back end, no final global BA.
5. **Bootstrap by day cluster** and report leave-one-day-out. Show a power curve for τ ∈ {.10, .20, .30}. Pre-register the rule for lost tracking, applied to TA and DI-scale alike.
6. **Label k_cam "[E, K, same-rig RTK calibration]"** and add two sensor-free arms: k = 0, and k fitted on other sets.
7. **Map sequences to raw drives before freezing,** and flag the ones that overlap X18.
8. **Make Step 0 a capped go/no-go:** a pip/venv build inside one ≤ 1 GPU h Slurm job on ilab3 or rlab7, with no Anaconda and no Blackwell.
9. **Recommendation: "not at all" as written.** It becomes "after the paper" only with fixes 1-2 and answers to Q-VO-1 and Q-VO-12.

**Owner asks (none hidden):**
- The KITTI odometry form, its licence, and whether agents may use the link.
- `ilab login` after 2026-12-25 18:52.

## New lookups
- **Q-VO-9:** Raw drives and days behind odometry 00-10; overlap with each other, the Eigen/MoGe KITTI test drives and Virtual KITTI 2's clones?
- **Q-VO-10:** DROID-SLAM and DPVO: install without conda; PyTorch/CUDA needs; sm_89 and sm_120; pure VO mode?
- **Q-VO-11:** KITTI odometry pose accuracy per sequence; documented GPS outages?
- **Q-VO-12:** Published unaligned scale drift (%/km, or t_rel without scale fit) of DROID mono and DPVO on KITTI 00-10? Decides whether a PASS is foregone.
- **Q-VO-13:** Does Boreas need an account or terms?
