# Driver round 2 directive (verbatim, received 2026-12-22)

## 1. ASSESSMENT

I read the R1 protocol, result note, both adversarial reviews, your `r10b`/`r10c` scripts, and the three JSONs (the end of `r10_dimed.json` was cut off). I reran nothing.

**Supported (on exposed sets)**
- Some of MoGe-2's scale error is reducible from RGB. The strong form of H0, "all of it is ambiguity", is rejected there. I accept that.
- The reducible part is mainly the camera part. For MoGe-2, averaging only camera gives .146→.113, and only size gives .125.

**Not supported yet**
1. **"22.7% better than the best single model" depends on the comparator.** It is the registered result and stands as such. Against fixed models the five-model average (.0973) gains 15.6% over MetricAnything (.1153) and 12.8% over Depth Pro 2 H (.1116).
2. **Consensus on *size* is barely shown.** With true K, the five-model average is .0855 and Depth Pro 2 H alone is .0858. That is no practical gain.
3. **"Lineage independence, not count or size" is untested.** Your same-lineage averages mix small, weak siblings with the best one, so accuracy and lineage are confounded. The gain follows from the members' errors and their covariance; lineage may only be a proxy.
4. **.48 does not refute .84.** The .84 was measured on HAMMER, where DIMED gives .78. The two roughly agree; I over-generalized the older figure.
5. **My H1 and H2 remain open.** With 8 views, consensus passes my 25% bar on ETH3D and HAMMER and misses on DIODE and KITTI. Predictability of the view term was not tested.
6. **No measured raw AbsRel exists for the average.** You have only an upper bound (.150, against MoGe-2's measured .157).

**Attack on your proposal**
- **It cannot win as stated.** Inference cost is not a constraint here, so the bar is the *ensemble*, not each teacher. A single-image ensemble is a fixed function of the image, so a student trained on it is aiming to copy it. That is compression. To beat it on principle, labels must contain something the single image's teachers lack.
- **Multi-view evidence can supply that.** Video can constrain focal length by self-calibration, and many views can average the size estimate.
- **"Geometry frozen, so aligned error cannot degrade" is only true for a pure scalar.** Changing focal changes MoGe's shift solve, and so the depth shape. Score both variants.
- **Low dispersion is not correctness.** HAMMER errors are highly shared, so dispersion weighting could favour confident shared mistakes.

**What would be new if it survives**
- *Not new:* ensembling, multi-teacher distillation, a separate scale backbone, or better focal estimation.
- *Useful finding, modest novelty:* a camera/size split of reducible scale error, replicated on fresh families.
- *The one claim worth pursuing:* **a single-image model trained without metric ground truth, using multi-view-measured focal and cross-model, cross-view size consensus, beats the full ensemble of its own single-image teachers on unseen families.** Novelty is provisional until searched.

## 2. PROMPT: Round 2, "Does the gain survive, and can a label beat the ensemble?"

Commit the protocol before scoring. Do not train the consensus student this round.

### Block A: finish the DIMED analysis (no inference, do first)
1. **Freeze the deployable ensemble.** Use one model per available lineage, chosen by DIMED no-K error, equal log weights. I expect MetricAnything, FoundationGeo-1.1, UniDepthV2 and UniK3D. Report its DIMED score, then do not change it.
2. **Two-model control.** MetricAnything's size part plus UniK3D's camera part, and the same with MoGe-2's size part.
3. **Lineage test.** Over all checkpoint pairs, compare same- and cross-lineage gain over the better member, controlling for both members' errors. Then add error correlation. If lineage adds nothing beyond correlation, drop the lineage claim.
4. **Models × views grid.** |e| for 1 model or the ensemble, at 1, 2, 4 and 8 views per scene. Also report whether averaging models shrinks the *within-scene* term.

### Block B: Gate 1, fresh families (GPU inference; prep parallel to A)
- **Parity first.** For each model, reproduce DIMED per-image results on a small exposed subset. Fix mismatches before continuing.
- **Families.** ZEDD validation, FIORD indoor/outdoor, and RELLIS-3D with the corrected calibration. FIORD counts as one provider.
- **Reserve, unscored:** Oxford Spires, plus the frozen RealX3D/ZüriPano and Holo360D inputs. Locked groups stay excluded.
- **Exposure.** Check each family against every ensemble member's training list. Say "not listed", not "unseen".
- **Before scoring,** validate depth convention, undistortion and registration on a few audit frames that are then excluded. State projected download sizes.
- **Arms, no K:** every single model; the frozen ensemble; the two-model control; MoGe-2. Give K results in a separate table.
- **Depth outputs for the ensemble and two-model control:**
  - (i) Base geometry times one scalar.
  - (ii) Consensus focal, re-solved shift, then consensus size.
- **Metrics:** mean |e| (gate), raw AbsRel, bias and spread separately, aligned AbsRel, and boundary F1 where truth is dense. Bootstrap by physical site, and report site counts.

### Block C: Gate 2, can a training label beat the ensemble? (parallel to B)
- **Data:** multi-view sequences with metric truth, indoor and outdoor, already exposed (for example TUM, ARKitScenes development groups, Argoverse 2 development logs). Diagnostic only.
- **Labels to score:**
  - L1: single-image ensemble.
  - L2: ensemble size, median over views registered by up-to-scale geometry.
  - L3: L2 plus one focal per video from multi-view self-calibration.
  - L4: L2 plus true focal, as an oracle ceiling.
- **Leak rule:** the label pipeline must not receive metric poses, sensor depth or true K, except L4's focal.
- **Report:** |e| for the resulting depth scale, focal error, coverage, and failures. Forward driving motion can make self-calibration ill-conditioned, so report it separately. Score L1–L3 on identical frames, and count uncovered frames as falling back to L1.

### Block D: the mandatory control (prepare now; run if GPUs are free)
Build the separate scale backbone trained on existing real metric data, with geometry frozen (MAGE's ablation). Start with a small overfit test and a throughput measurement. Then do one bounded run with 3 seeds, scored on DIMED-type exposed sets only. Any later method must beat this. Report site and camera counts, not just frames.

### Pre-committed kill criteria
- **Gate 1 fails** if the frozen ensemble does not beat MetricAnything by ≥8% in mean |e| across the fresh families, with the site-bootstrap interval above 0, *or* if it is more than 5% worse in any family. A favourable point estimate with an interval crossing 0 is **inconclusive**: add sites, do not train.
- **Camera-only verdict:** if the two-model control captures ≥80% of the ensemble's gain over MetricAnything, the result is "use a better camera estimator". Drop the size-consensus claim.
- **Gate 2 fails** if neither L2 nor L3 cuts |e| by ≥15% against L1, with a scene-bootstrap interval above 0, in at least one indoor and one outdoor family.
- **KILL:** if Gate 1 or Gate 2 fails, the cross-lineage consensus student is dropped. No rescue by reweighting, new teacher subsets or dispersion thresholds.
- **If both pass, the later student is killed** unless, over 3 seeds on held families, it beats the *full teacher ensemble* by ≥3% raw AbsRel with an interval above 0. It must also beat the Block D control and a student trained on L1.

These thresholds are my judgement calls. Object before scoring if you think one is wrong.

### Report back
1. Block A tables, including the lineage verdict.
2. Parity per model, then the Gate 1 table by family with site counts and intervals.
3. Gate 2 label table with coverage and focal error.
4. Block D status: throughput, and results if run.
5. PASS / FAIL / INCONCLUSIVE for each gate, and all protocol deviations.
6. A targeted novelty search on the surviving claim: multi-view-calibrated focal or cross-view consensus used as labels for single-image *metric* scale, and any student reported to beat its teacher ensemble.
7. Correct the `R1_0_RESULT.md` wording on points 1–4 above. Append the corrections; do not rewrite the registered result.
8. Compute, storage, commit IDs, and anything needing the user.

## 3. QUEUE
1. **Both gates pass:** consensus-label student, with arms for best single teacher, same-lineage teachers, L1, L2/L3, and the ground-truth-trained scale backbone.
2. **Camera-only verdict:** study the camera path. Predict focal with uncertainty and condition the scale on the focal actually used. Compare with simply plugging in the best camera model.
3. **Gate 2 fails, Block D works:** the sites-not-frames test, with a fixed frame budget over roughly 200, 2,000 and 20,000 sites.
4. **Gate 1 fails:** treat the DIMED gain as benchmark-specific. Return to the direct test of view-term predictability (Round 1, Block D).
5. **Independent physical labels:** a small feasibility check of gravity-timed video scale. It is the most distinct source in the reviews, but narrow and risky.
6. **HAMMER-type shared error:** test lens blur on ZEDD with a known aperture first. By then ZEDD is spent as fresh data.

## 4. STOP?
**CONTINUE.** The DIMED result is a real lead, but it is an ensemble on exposed data and not yet a contribution. No user action is needed for this round. Accepting Apple's research licence for Depth Pro 2 would be useful, because it is the strongest missing single-model comparator. It is the user's choice and does not block anything here. If they accept, add it as a comparator only and leave the frozen ensemble unchanged.
