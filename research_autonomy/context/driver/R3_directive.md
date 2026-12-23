# Prompt driver, round 3 directive (verbatim, received 2026-12-23)

## 1. ASSESSMENT

I read `GATE1_RESULT.md`, `gate1.json`, `gate1_post.json`, `D_RESULT.md`, `RESULTS.md`, the R2 protocol and panel, and the distillation-2 check. I reran nothing.

### Rulings
**a. Gate 2: NOT PASSED. The consensus student is dropped.**
- Your protocol said, before scoring, that ETH3D cannot carry the outdoor claim alone. Five scenes from one dataset did exactly that. ETH3D indoor and outdoor are two halves of one source.
- Both 20-scene families missed the bar, and Argoverse 2 got about five times worse.
- My KILL rule applies. No rescue by registration filters, focal checks or label subsets. The post hoc ARKit result (10.1%) stays development evidence only.

**b. Block D: leave it as a failed control. Do not patch it or quote it as evidence against MAGE.** Any trained method needs a working control, so Block C below registers a replacement. One likely cause to test: Block D used encoder learning rate 1e-5 at batch 8. MAGE reports 1.12e-6 at effective batch 192. Three quarters of Block D's views were also random zooms.

**c. Gate 1: PASS stands.** Raw AbsRel agrees: .223→.190, 15.2% [7.7, 22.5]. It replicates a known technique. The gain over UniK3D, the best single model on these images, is not established.

### What the evidence now says
- **Closed:** recombining, reweighting or rescaling existing predictions.
- **Dropped:** distillation-2. A constant shift beat it on its own judge half (21.3% against 10.3%), and its novelty is weak.
- **"True focal hurts" is overstated.** The −28% comes from RELLIS-3D alone: one campus, one camera. ZEDD (+18%, interval crosses 0) and FIORD (+23%) point the other way. Write it as "true focal can hurt badly", not as a reversal of the exposed-set result.
- **Still open:** whether an RGB-only source with different errors exists, and whether scale training on broader data transfers. My Round 1 information-source test (C5) was never run.

### d. The narrow-lens candidate: not a method block
- **It is partly a restatement.** With the true focal supplied, depth error *is* size error, because `Z = f × size / pixels`. "Size too large" and "too far with true focal" are the same measurement.
- **The simple explanation predicts it.** If a model guesses too wide a view but keeps a plausible distance, it must guess too large a size. The two errors are then opposite by construction.
- **Architecture fits that account.** On RELLIS-3D, MoGe-type models, whose scale head never sees the focal, are off by +.46 to +.48. UniDepthV2 and UniK3D, which use camera rays, are off by +.17 and +.23. Camera-conditioned scale is already published.
- **Two families cannot separate lens from scene.** One is off-road vegetation, the other a single 50 mm camera.
- **Crops do not isolate the lens.** They also remove context, and Zsoldos already splits zoom response into camera and content terms.
- **It offers little without intrinsics.** Most of these models do not notice the lens is narrow, and camera-2, camera-3 and driver-5 all failed.

It earns one cheap diagnostic (Block A), because it affects how the true-focal results are explained.

## 2. PROMPT: Round 3, "Is there any new scale information left to use?"

This is a **bounded final search round**. Commit the protocol before scoring. Blocks A, B and C run in parallel.

**Data rules**
- *Exposed, usable for development:* the seven benchmark sets (unlocked images only), ARKitScenes and Argoverse 2 development groups, TUM, and now ZEDD, RELLIS-3D and FIORD.
- *Never train on* any set used for scoring.
- *Reserved, untouched:* Oxford Spires, RealX3D/ZüriPano, Holo360D. Locked groups stay excluded.
- The bar is always the **frozen ensemble**, not MoGe-2. Report raw |e|, raw AbsRel, bias, spread and aligned AbsRel.

### Block A: close the open threads (cheap)
1. **Finish the GPU sweep** under its registered rules. No new variants. A pass there is a lead for the queue, not a Round 3 candidate.
2. **Narrow-lens diagnostic.** Use the benchmark sets and controlled crops of wide images. Do not use ZEDD or RELLIS-3D.
   - *Ambiguity prediction:* within sets, true-focal error rises as the model's own focal guess gets too short. The effect is strong in MoGe-type models and weak in ray-conditioned ones.
   - *Lens-specific prediction:* true view angle still matters after accounting for the model's focal error.
   - *Context control:* compare each crop with the same wide image whose border is masked, so visible content matches but the canvas does not.
   - **Kill the lens-specific claim** unless halving the view angle raises true-focal error by ≥.10 with an interval above 0, in at least 4 of 5 models, both across images and in crops, and beyond the masked control.
   - Even if it survives, it goes to the separate known-intrinsics track. It does not become an RGB-only method.

### Block B: new information at inference (highest priority)
**Question:** does any RGB-only source give scale errors different enough from the ensemble's to help?

**Sources, one frozen recipe each**
- **B1. Imagined ruler.** An image editor adds a standard object with no size given. Measure it in the frozen relative geometry.
- **B2. Comparisons.** A vision-language model says which of two scenes is farther, against reference images from other families.
- **B3. Real ruler.** A vision-language model names visible objects and size ranges, measured in the same geometry. This is a known-work reference (MAGE, UniMetric), not a novelty candidate.

**Panel:** about 300 images over ETH3D, DIODE, iBims-1, HAMMER, ZEDD, RELLIS-3D and FIORD, balanced by site. Split sites into development and judge halves. Use open weights that need no new licence acceptance; list any that do.

**Stage 1, about 100 development images.** Stop a source if, on the images it covers:
- its error spread exceeds 1.5× the ensemble's, or
- its error correlation with the ensemble exceeds .3, or
- it covers under 50% of images (30% for B3).

These are stricter than my earlier .30 and .5. By the fusion formula, a source at those old limits could add only about 2% when the ensemble's spread is .20.

**Stage 2, judge half, one look.** Fuse with one fixed weight fitted on development data. Uncovered images keep the ensemble. Controls:
- the same estimates shuffled between images of the same family;
- a constant shift fitted on development data;
- for B1, the inserted object's height replaced by a fixed fraction of the image.

**Pass:** ≥5% lower |e| than the ensemble over *all* judge images, interval above 0 at 98.3% (three sources), better than every control, and no family more than 5% worse. **Otherwise the source is killed.** No prompt retuning after Stage 2.

### Block C: a training control that works, then one data question
**C1. Recipe gate.** Separate MoGe-2 scale branch, geometry frozen.
- At least five training families, including ARKitScenes, Argoverse 2, Taskonomy, Hypersim and TartanAir if storage allows. Aim for 2,000+ sites and report the real number.
- Mostly ordinary full views (≥75%). Learning rate and batch close to MAGE's published recipe. Early stopping on held-out sites of the training families.
- Measure throughput and state projected GPU time before launching.
- At most **three pre-listed configurations**, one seed each, chosen only on held-out training-family sites. Then 3 seeds of the winner.
- **Pass:** beats MoGe-2 on unseen sites in at least 4 of 5 training families, *and* by ≥8% on the seven-set macro |e| with an interval above 0.
- **Fail: no further training this round, and no fourth configuration.**

**C2. Only if C1 passes: what kind of variety transfers?** Same frame count, steps and architecture. Two factors:
- few sites against many sites;
- native cameras against randomized focal, pitch, roll and framing.

Run 3 seeds per cell. A main effect counts only if it is ≥5% on the exposed macro with an interval above 0.

**Candidate test:** add the best cell's model to the ensemble at equal weight. Choose that cell on held-out training-family sites, not on benchmark scores. **Pass** needs ≥5% over the frozen ensemble with an interval above 0. It must also beat adding untouched MoGe-2 and adding the C1 model.

### Opening the reserved data
Only a source that passes Block B, or a model that passes the C2 candidate test, may use it, once, with one frozen method. First compute from development data whether the available sites can detect the expected gain. **If they cannot, do not open them.** Report the need for more sites instead.

### Pre-committed end rule
- **If no Block B source passes and Block C produces no passing candidate, STOP the search for a new RGB-only method.** Do not start a fourth round of ideas.
- Then write the final report as a negative and diagnostic study.
- If exactly one candidate passes, the next round is only its replication, novelty check and confirmation.

### Report back
1. Block A: sweep verdicts and the narrow-lens verdict.
2. Block B: for each source, coverage, spread, correlation, fused gain and controls, plus example failures.
3. Block C: throughput, sites and cameras per family, C1 verdict, and C2 if reached.
4. A power estimate for the reserved panels.
5. For any survivor: a search for the closest work, reading the full papers for the top three.
6. Corrected wording for Gate 1's true-focal section and Gate 2's ruling, appended rather than rewritten.
7. All deviations, number of ideas tried, compute, storage, commit IDs, and anything needing the user.

## 3. QUEUE
1. **A Block B source passes:** replicate it on new exposed images, then confirm. After that, consider using it as a training label.
2. **C2 passes:** replicate the site or camera-variety effect with a second base model.
3. **Both fail:** the final report. Main findings: some scale error is reducible by averaging, true focal can expose cancelling size errors, view pooling keeps shared bias, and recombination is exhausted.
4. **True-size tabletop rendering** (driver-4): only if C1 passes, since it needs a working recipe.
5. **Cue-restricted experts** (driver-1), formerly my main bet: downgraded. The shape-only test failed (−8.1%) and Block D overfit. Revisit only if C1 passes.
6. **Inertial or gravity labels:** the most independent source, but it needs new data and probably user licence decisions.

## 4. STOP?
**CONTINUE, for this one bounded round.**

Plainly: the evidence supports stopping three lines now, namely recombination of existing models, the consensus student, and RGB-only focal correction. It does not yet support stopping altogether, because two direct questions remain unanswered: is there a source with different errors, and does properly run scale training transfer? I think it is more likely than not that both fail. If they do, the end rule applies and the honest result is a negative one.

Nothing here needs the user yet. If a chosen editing or vision-language model requires licence acceptance, use another model or bring that choice to the user.
