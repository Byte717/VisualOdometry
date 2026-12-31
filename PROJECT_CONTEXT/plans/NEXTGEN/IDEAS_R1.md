# IDEAS_R1: five directions beside PCED (ideation lead I1, 2026-12-28)

This is desk work only: no model was run, nothing downloaded, no web search, no cluster command. Numbers are copied from the cited `file:line`. Unless marked otherwise they come from exposed [E] data, so they can reject an idea but never establish one. Odds are my guesses.

Three helper lenses (geometry, learning, evaluation) proposed 11 ideas, and 5 survive here. Protocol unless stated: camera unknown (U), raw, size error = mean |median ln(pred/true)|.

**File keys used in citations:**
- CK = `PROJECT_CONTEXT/COLLECTIVE_KNOWLEDGE.md`
- DI = `PROJECT_CONTEXT/knowledge/depth_ideas_tested.md`
- FH = `research_autonomy/FAILED_HYPOTHESES.md`
- SC = `research_autonomy/context/online/SOTA_SCAN_2026-12-28.md`
- X37 = `research_autonomy/experiments/X37_teacher_ceiling/RESULT.md`
- B = `research_autonomy/experiments/R4_final/B_sources/RESULT.md`
- E020 = `research_reset/E020_AUDIT_REPORT.md`
- S7 = `research_reset/architecture_v1/s7/SESSION7_REPORT.md`
- OG = `PROJECT_CONTEXT/knowledge/older_generations.md`
- RV = `PROJECT_CONTEXT/plans/NEXTGEN/REVIEW_PLAN_v1.md`
- DS = `PROJECT_CONTEXT/plans/NEXTGEN/DATA_SUPPLY.md`

## The lens: depth = focal × camera-free size
- **The split.** Take a structure of physical size S (m) parallel to the image plane at axial depth Z (m). At focal f (px) it spans s = f·S/Z pixels. So ln Z = ln f + ln g, where g ≡ Z/f = S/s is the part that content alone can tell. A model's log error then splits as e = ε_f + ε_g.
- **Rulers cannot see ε_f.** People, objects and camera height above level ground (g = h/(v − v_horizon)) all measure g. B3 failed because "the ensemble's focal and depth errors move together (.70), so object sizes look right although depth is wrong" (B:18).
- **ε_f differs between models, ε_g is shared.** With the true focal, an average of six models is no better than the best one (.074 vs .071, X37:9-11,17). In U it leads by 21-29% (X37:10-11).
- **The true-camera paradox has at least three set-specific causes:**
  - KITTI: the crop (CK:47-48);
  - HAMMER: the models' g-bias on empty tables (CK:283-286);
  - RELLIS-3D: unexplained (`research_autonomy/reports/PAPER_DRAFT.md`:312). Direction 1 tests a cause.
- **What PCED leaves open.** PCED fixes ε_f (EXIF focal, X39). It copies the teachers' ε_g, their broken invariances, and their way of applying a focal.

## Ranked by expected value per GPU-hour
| # | Direction | Stage 0 | Stage 1 | P(Stage 0 pass) | P(real gain) |
|---|---|---|---|---|---|
| 1 | Apply a focal as a rescale, not a shift (true-camera paradox) | CPU (+≤0.2 GPU-h) | none (a rule for PCED) | 35% | 15-20% |
| 2 | Training-only context labels: invariance transport (+ same-camera focal pooling) | ~1 GPU-h | +8-16 GPU-h | 50% | 20-25% |
| 3 | Rulers as training labels for g | ~1.5 GPU-h | +10 GPU-h | 35% | 10% |
| 4 | Owner's S(q,x) as a mode-seeking compatibility scale head | CPU | +8 GPU-h | 30% | 8-10% |
| 5 | Teacher-independent targets where all teachers fail together | ~3 GPU-h | +24 GPU-h | 25% | 8-10% |

Each Stage 1 is one arm on the X38a scale-path bed (RV:110-119): same photos, cached features, 2 seeds, an unseen-family dev split for ranking. GPU-h are for A4500/A6000-class cards. Claims wait for the fresh final test.

### 1. The true-camera paradox as shift overshoot: apply a focal as a rescale
**Mechanism.**
- MoGe-type models (MoGe-2, MetricAnything, FoundationGeo) use a given focal only to re-solve the depth shift c. A true focal against none moves MoGe-2 by .040-.048; one additive shift absorbs all but .0002-.0003, and one global scale only down to .009-.034 (`research_autonomy/experiments/R3_explore/shift-crossing/RESULT.md`:12).
- If lateral sizes are right (the lens above), the correct fix is a pure rescale, Z_K = Z_U·f_true/f̂. Its slope β = Δe / ln(f_true/f̂) equals 1.
- A shift instead gives Δln Z(p) = ln(1 + c/Z_U(p)). This can overshoot (β ≫ 1) in scenes with a wide depth range.

**Evidence.**
- On RELLIS-3D the true camera takes MoGe-2 from .234 to .479, with the cause unknown (PAPER_DRAFT:312).
- There, MoGe-type models end up +.46 to +.48 too far, against +.17/+.23 for the ray-conditioned Uni models (`research_autonomy/context/driver/R3_directive.md`:26).
- A true K lowers *aligned* δ1 for MoGe-solver models (SC:155): the shift distorts shape.
- **Against:** "architecture-3: stretch instead of shift" was never read, because its test was invalid (DI:77). The HAMMER and KITTI parts have other causes (above).

**What it buys PCED.** H2's K-mode teacher targets and the student's EXIF focal both inherit the overshoot if the focal is applied as a shift (RV:83).

**Cheapest decisive test (CPU).** Since a rescale moves every pixel equally, e_rescale = e_U − ln(f̂/f_true) exactly. It can be computed from X37's signed per-photo focal errors (X37:19) for 6 models × 6 sets, and from the Gate-1 records for RELLIS-3D. If MoGe-2's own f̂ is not stored there, rerun MoGe-2 U on 200 RELLIS photos (≤0.2 GPU-h).
- **Positive controls:** reproduce the stored K errors (MoGe-2 .092, X37:16), and X17's focal ×1.10 response (.074/.089 against a rescale's .095; CK:50).
- **Pass:** RELLIS β ≥ 2, β within 1 ± .3 on the sets where K helps, and rescale-K no worse than U on RELLIS while keeping ≥80% of K's gain elsewhere.
- **Kill:** RELLIS β ≤ 1.3.
- **Side product:** rescale-K error is a clean per-photo ε_g for every model, which Direction 3 needs.

**Odds.** 35% that it explains RELLIS; 15-20% that it becomes a rule PCED adopts.

### 2. Training-only context labels: better than any teacher's answer, still one photo at test time
**(a) Invariance transport.**
- A centred crop c plus a resize is an exact virtual camera: f′ = c·f, with Z unchanged on the kept pixels. A resize r gives f′ = r·f, with Z unchanged.
- Train on x′ = T_c(x) with the teachers' *full-photo* answer carried through the transform: D(x′) = T_c[D̂_ens(x)] and ln f(x′) = ln f̂_ens(x) + ln c.
- The student then learns E[full-context answer | crop], while each teacher only gives its own answer from the crop.

**(b) Same-camera focal pooling.**
- Write φ̂_i − φ_i = b_g + ε_i for photos i of one camera group g (a clip, or a fixed-lens model).
- The label is φ̃_i = median_{j∈g}(φ̂_j − ln r_j) + ln r_i. Its variance is σ_b² + σ_ε²/N.
- Pool focal only, never scale: pooling scale over views failed (FH:16).

**For.**
- At a 1.5× zoom, depth on identical pixels moves .10-.22 ln and the error rises 45-69% (E020:60).
- The focal follows only 37-89% of the zoom (E020:64).
- MoGe-2's scale moves with the token count (CK:49; −11% in-domain at 3,600 vs 1,728 tokens, all of it scale, S7:154).
- Focal-diverse training lifts DIODE δ1 from .552 to .697 (SC:186).
- "The lens guess jumps from photo to photo although the camera is the same." Pooling it over 10 photos cuts size error 12.0% (`research_autonomy/context/driver/X10_fresh_ideas.md`:104,224).

**Against.**
- Part of the under-following may be Bayes-correct ambiguity (E020:64).
- A consistency *loss* on 140 images gained nothing (FH:7; E020:68). That was self-consistency on small data, not label transport.
- Where EXIF focal exists, it beats pooling.

**New vs scan.** Feature-level invariance losses exist (`research_reset/NOVELTY_REVIEW.md`:12). Transported metric multi-teacher labels, pooling at training time, and a camera-shift curve as a claim axis are not in the scan.

**Test.**
- **Stage 0 (~1 GPU-h).** Run 5 teachers on ~600 GT photos from families no teacher trained on (Infinigen2, CARLA, ORAD-3D, OctoSense; DS:45-48), at c ∈ {1.5, 2} (centred and off-centre) and at 1,200 and 3,600 tokens. Measure G_c = 1 − E|e(T_c[D̂_ens(x)])| / E|e(D̂_ens(T_c x))|.
  - Pass: G_1.5 ≥ 10%, CI > 0. Kill: <3%.
  - Positive control: reproduce E020's .10-.22 shift on its 191 photos.
  - Pooling (b) Stage 0 is CPU-only on groups with true K (ARKitScenes visits, AV2 logs, OctoSense). Pass if label error falls ≥15%; kill below 5%.
- **Stage 1 (+8 GPU-h for (a), +8 for (b)).**
  - Pass for (a): ≥10% below the best teacher at c = 1.5 and 2, and ≤1% worse at c = 1.
  - Pass for (b): ≥4%, CI > 0, against a GT-focal ceiling arm.
- **Risk.** A large G_c can also mean context the crop lacks, which no student recovers; only Stage 1 separates the two. The camera-shift axis counts only if the final test pre-registers it.

**Odds.** 50% Stage 0; 20-25% for a camera-shift win with no loss on whole photos.

### 3. Rulers as training labels for g, not as test-time estimators
**Mechanism.** Build g-labels that need no depth map and no focal:
- **Ground:** a horizon row v_h from a gravity/horizon estimator, plus a camera-height prior h per capture type (about 1.5 m at eye level, 1.6 m on cars), gives g = h/(v − v_h) for small pitch.
- **Objects:** an open-vocabulary detector plus a class-size table gives g = S_class/s_px.
- **Loss:** add λ·|ln ĝ − ln g_ruler| (median over the rulers in a photo) to the consensus loss.

**Why this differs from the failed rulers.** Ruler noise (about .1-.3 ln per object) averages out over 10⁵ training photos but not within one test photo. That is why rulers failed as estimators (B1: .24 ln even with true depth and focal, B:16) yet may work as labels. Their failure modes are not the teachers' shared ε_g.

**For.** Consensus cannot remove its own shared ε_g, and that is what survives averaging in K mode (X37:17). Models give pasted objects 3-10% of their due weight (DI:51).

**Against.**
- With the true focal, B3 still had spread 1.31 and correlation .57 (B:18), plus confident wrong sizes. Rulers may share the teachers' semantic misreadings.
- Empty tables have no rulers.

**New vs scan.** Size priors appear only at test time (UniMetric, Metric from Human; SC:191,193). Rulers as teacher-independent training targets: [not found].

**Test.**
- **Stage 1 (~1.5 GPU-h).** Detectors and K-mode teachers on ~2,000 unseen-family GT photos with true K.
  - Pass: coverage ≥30%, median |ln g_ruler − ln g_true| ≤ .12, and |corr| with the ensemble's ε_g (Direction 1's rescale-K error) ≤ .3.
  - Kill: corr ≥ .5 or error ≥ .25.
  - Positive controls: CARLA's exact camera height is recovered within .05; a planted f×1.2 moves Z = f·g by .18 and leaves g_ruler unchanged.
- **Stage 2 (+10 GPU-h).** Pass: ≥4% over consensus alone, CI > 0.

**Risks.** Regional bias in the size tables. Height priors fail for drones and robots. The detector is a hidden teacher.

**Odds.** 35% Stage 1; 10% student gain.

### 4. The owner's S(q,x), fair form: a mode-seeking compatibility head for the photo's scale
**Mechanism.**
- K = 8-16 queries u_k (log-scale hypotheses) enter the scale tower by FiLM.
- The output c_k is trained toward S_k = [(1/T)Σ_t exp(−|u_k − u_t|)]^β, where u_t are the teachers' log-scales. β = 1 is the owner's min(q/s, s/q).
- It is decoded by a tent fit: û = argmin_u Σ_k (ln c_k + β|u_k − u|)².
- This is a **compatibility score**: unnormalised, query-conditioned, read out by a curve fit. A 48-bin softmax is the **probability** control (RV:159).
- With β ≫ 1 the target peaks at the teachers' *mode*, whereas regression learns their mean (RV:88). So the head can differ in *what* it learns, not just how.

**For.**
- Required by AGENTS §5 and never compared with regression (OG:18,80).
- It is trained end to end and read out once per photo, so it avoids S7's correlated cells (S7:143-146) and the frozen-feature proxy (DI:58).
- Selection beat averaging in Distill Any Depth (SC:127). The per-image oracle fails on 0.2% of photos vs 7.7% (SC:65).

**Against.**
- Global probability heads gave no decision gain (CK:176), and CLS regression was S7's best head (S7:83).
- A mode cannot fix photos where at least 6 models agree on the wrong answer.

**Test.**
- **CPU pre-check.** On X37's per-photo teacher errors (3,554 photos), compare the mode estimate argmax_u Σ_t exp(−β|u − e_t|), for β ∈ {1, 4}, with the equal-log mean. Kill β = 4 if it is >5% worse.
- **Stage 1 (+8 GPU-h).** Regression vs probability vs compatibility, equal parameters, 2 seeds.
  - Unit check: noiseless u is recovered within .005.
  - Pass: ≥3% over regression, CI > 0. Kill: within ±2%.
  - Positive control: the bed reproduces "retrained CLS head beats a constant" (+5.5% [1.9, 9.0], S7:114).

**Odds.** 30% for the pre-check; 8-10% that it wins; about 60% a tie. A tie still meets the AGENTS §5 duty fairly.

### 5. Teacher-independent targets where all teachers fail together
**Mechanism.**
- Let F = {photos where at least 4 teachers err in the same direction with |e| > .2}.
- Up-weight GT photos in F (w_i = 1 + β·1[i ∈ F]) from families no teacher saw (Infinigen2, 4,000 rooms, DS:46).
- Add close-range physical sources where licences allow:
  - real RGB-D robot or tabletop data (DROID is held for the owner, CK:221);
  - EXIF focus distance at the autofocus point. This was only ever simulated: sd .0796 against a .08 limit (DI:109).

**For.** Shared failures are 7.3-7.8% of photos but carry 34-47% of the top models' 1−δ1 error, in the same direction on 92% of them (SC:65). No consensus target can move them (`PROJECT_CONTEXT/plans/NEXTGEN/PLAN.md`:55).

**Against.**
- C1 memorised places, PanoInfinigen included (DS:106).
- Synthetic-to-real transfer has failed before.
- Renders may lack empty, glossy, close-range tables.

**Test.**
- **Stage 0 (~3 GPU-h).** Run the teachers on 8k Infinigen2 renders.
  - Pass: |F| ≥ 4%, leaning close-range and low-texture.
  - Kill: below 2%. Real close-range data then needs the owner.
- **Stage 1 (+24 GPU-h).** F-weighted vs random-GT vs consensus-only arms, at equal counts.
  - Positive control: ≥20% gain on F photos of held-out rooms.
  - The decisive read is on EgoDepth-Bench (fresh, 37 sites, 0.25-2 m, DS:70), designated in writing.

**Odds.** 25% Stage 0; 8-10% real-world gain.

## Considered, not proposed
- **Focal from image geometry alone.** A focal from vanishing points, used only where the fit is good (f² = −(v1−p)·(v2−p)), and a focal from how ground texture flattens toward the horizon (ε ≈ (v − v_h)/f). Both are candidate X39 arms on CPU (odds 12% and 8%). A line-based solver failed before (FH:15).
- **Dolly-zoom pairs rendered from PanoInfinigen.** A diagnostic of whether teachers use perspective at all (60% that they under-use it, 8% for a gain).
- **Native-resolution texture ruler** (DI:83). **Defocus** (DI:102).
- **Test-time de-shrink** (DI:67,92). **Teacher router** (DI:44,53).
- **Scale-token feature distillation.** One X38a arm.
- **Human reader** (`reasonedIdeas/OTHER_DIRECTIONS_2026-12-24.md` #4). A gate on whether the 8% can be resolved at all.
