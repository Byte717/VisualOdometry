# Critique of D6 (skeptic): adversarial review

Written 2026-12-25 by a critic agent. Design review only. Nothing run, downloaded or computed from stored records. [MEMORY] = unchecked recollection.

**Verdict.** D6 is cheap and honest about exposure. It has the right shape: one depth-only gate before any VO build. As written, though, its decision rule can return KILL → "not at all" for reasons other than per-frame error. Both fatal flaws are cheap to fix.

**Checked and correct:**
- Gate 2 ARKit-video L1 .109 → L2 .111, with 418/800 frames registered (`R2/G2_RESULT.md`).
- X18 R7 +.0061 ln, measured with K on P_whole (`X18/RESULT.md` l.39).
- The owner accepted the ARKitScenes licence on 12-20 (`COLLECTIVE_KNOWLEDGE.md` l.213).
- The GPU arithmetic uses the X22 rate (1.84 GPU h, `X22/RESULT.md` l.3).
- No VO-Depth folder and no D131 set is used.

## FATAL
**F1. The estimand does not measure the question.**
- §1 asks how much of the error changes from frame to frame. But G = 1 − A(P\*)/A(T) is a ratio of uncentred mean |e|.
- Inside one place, if |b_p| ≥ |n_t| on every frame, then mean_t|b_p+n_t| = |ē_p| exactly. So G = 0, however large n_t is.
- The power formula G = 1 − 1/√(1+r²) assumes zero-mean errors, so it hides this.

The repo predicts this artefact on ARKit:
- The ensemble overestimates there by 9% in the mean (G2_RESULT).
- Yet "ICC within ARKit visits 0.13–0.26" (`research_reset/PREVIOUS_RESEARCH_REVIEW.md` l.52; V-era model, frames not stated) means 74-87% of the centred variance lies *within* a visit. D6 does not cite this.
- On raw NYU frames, the bias that +.0407 leaves is unknown. X22 shows that the feeding alone moves NYUv2 by .018-.033.

So a KILL can come from T's leftover family bias. A per-family offset removes that bias; VO cannot.

**F2. KILL → "not at all" reaches beyond G.** G bounds only mono-VO pooling of the depth model's scale at T's focal. It does not bound:
- (a) **The focal channel.** This is the only VO-like gain with prior evidence: Gate 2 post hoc ARKit L3 10.1% [3.5, 17.9] ([P], dev). The K arm is run but is not used in the decision.
- (b) **IMU/VIO metric sources.** X18 left these explicitly open (SCOPE_MEMO l.15, RESULT l.126).
- (c) **Trajectory ATE and drift** (§6).

## MAJOR
**M1. ARKit is not blind and is contaminated three ways, yet PASS needs ARKit's lower end ≥ 5%.**
- Step 0(b) reuses Gate 2 visits, where L2 ≈ 0 is already known. `gate2_arkv.json` stores per-family `bias` and `sd` (key names read only).
- MoGe-2 trained on 449K ARKitScenes frames (`train_overlap.md` l.15).
- The constant was fitted on C1 stop places that include ARKitScenes (`COLLECTIVE_KNOWLEDGE.md` l.26).

**M2. The positive control only tests the statistics.** Noise is iid Gaussian, added in e-space after scoring. So it cannot catch faults in projection, sync, undistortion or masks, and it ignores frame autocorrelation.

**M3. The truth guard is confounded and one-sided.**
- Limiting the depth range also changes the model's error.
- Shared truth bias pushes G toward KILL, and nothing guards against it (TB1 is open). The vo4 drop names this bias as a flaw.
- ARKit `lowres_depth` may be Apple's RGB-guided fused depth [MEMORY], so its errors could track the model's.

**M4. The place unit is unsettled.**
- NYU rooms cluster by home.
- PU1 is still running and uncommitted (`reasonedIdeas/other_directions_checks/place_units/RULES.md`). It cites related neighbouring NYUv2 places: η² .82-.86 against .55 for random pairs.
- Frozen rules cannot depend on an uncommitted ruling.

**M5. NYU raw is risky.**
- If it comes only as one archive, 428 GB [MEMORY] exceeds the 300 GB per-set cap.
- RGB and depth are unsynced, the frames are distorted, and the projection must be ported from MATLAB [MEMORY].
- There are no poses, so this family cannot carry any later VO metric.

**M6. The PASS branch has no confirmation path.** The "≈20 fresh places" is too high:
- EuRoC is grey and has no per-frame dense depth truth [MEMORY].
- 7-Scenes truth comes from the same Kinect, possibly in one building [MEMORY].
- MuSHRoom may share a campus with FIORD (`DATASET_CANDIDATES.md` #25).

Even at 20 places, ±7.4 points resolves only G ≳ 17% [ESTIMATE: 10 + 7.4].

**M7. The verdict rests on MoGe-2 only.** X22: MetricAnything is ahead of MoGe-2 + constant on whole U photos, +7.7 [2.9, 12.4].

**M8. G depends on clip length.** With 20 s clips, slow parts of n_t count as shared. A VO track would pool over minutes.

**M9. Importance is modest.** Per-frame scale flicker is already the premise of video-depth work (DepthCrafter, Video Depth Anything, MegaSaM [MEMORY]).

**Minor:**
- Some [ESTIMATE]s show no arithmetic ("< 5 GB", "per-place SD 20 points").
- "True G ≤ 5% reads KILL" fails on ARKit: 5 + 5.2 = 10.2 ≥ 10, which reads UNCLEAR.
- No minimum fraction of valid truth pixels is set.
- 35% of outcomes are UNCLEAR by D6's own odds.

## Fixes
1. **Add a co-primary estimand:** the family-centred variance share V = σ²_within/(σ²_within+σ²_between) of e after T. KILL only if both G and V read low. Report the family bias.
2. **Add G_K = 1 − A(P\*_K)/A(T)** (the focal channel). A KILL closes only "mono pooling at T's focal". VIO and trajectory questions stay open.
3. **ARKit becomes description only,** unless new visits outside Gate 2 and the C1 stop places are hashed in. Record who has seen what.
4. **Add an instrument-level positive control:**
   - per-frame focal jitter through the real model (X22 C3: 10% → .055-.080 ln);
   - plants on the depth maps before the scorer;
   - AR(1) plants with ρ ∈ {0, .5, .9}.
5. **Add two-sided truth checks:** ARKit iPad vs Faro (`COLLECTIVE_KNOWLEDGE.md` l.129, 188), and an NYU truth floor from frames 33 ms apart. Both gate PASS and KILL.
6. **Freeze PU1 first,** or pre-register a home or coarse-block sensitivity check that must agree.
7. **Step 0:** fetch one NYU scene and pass check (d) before the 60 scenes are hashed. Set a minimum fraction of valid pixels.
8. **The verdict must also hold for MetricAnything-T.** Report windows of 2.5 s, 20 s and the whole scene, and decide on the longest.
9. **On PASS, the plan becomes "after the paper, with a data plan"**, not "start now".

## Lookups to add
- **Q-VO-9:** Do video-depth benchmarks report unaligned metric error per frame vs per sequence for single-image models?
- **Q-VO-10:** Is ARKitScenes `lowres_depth` raw LiDAR or fused? Do the video frames have Faro-rendered depth?
- **Q-VO-11:** Is NYU raw split per scene? Is the RGB-depth sync done in hardware?
- **Q-VO-12:** Are the 7-Scenes in one building? Does EuRoC have per-frame depth truth?

## Asks
- **Owner:** iLab login when it lapses. Any NYU click-through.
- **Team lead:**
  - a scope ruling (row 9 / D146);
  - the VO-0 budget;
  - routing of Q-VO-1..12;
  - a GPU slot (the cap is currently full: X25, X30, X23/X24, `NUDGES_LOG.md` l.52).

## Scores
| Importance | Decisiveness | Feasibility | Compliance | Novelty |
|---|---|---|---|---|
| 4 | 3 | 7 | 7 | 3 |
